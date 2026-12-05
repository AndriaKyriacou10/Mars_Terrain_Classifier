from datasets import load_dataset
import numpy as np
import matplotlib.pyplot as plt
import cv2
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import v2
import segmentation_models_pytorch as smp
from dataset import CustomDataset, prepare
from tqdm import tqdm
from torch.amp.grad_scaler import GradScaler
import csv
import argparse
# -------------------------------------------------------------------------------------------- #
CLASSES = ["soil", "bedrock", "sand", "big rock"] # pixel values 0 to 3
IGNORE = 255 
device = 'cuda' if torch.cuda.is_available() else 'cpu'


def get_train_test():
    train = load_dataset("hassanjbara/AI4MARS", split='train')
    keep_train = np.array(np.where(train['has_labels']), dtype=np.int64) # contains as indices the rows where has_labels=True
    keep_train = np.where(train['has_labels'])[0]
    new_train = train.select(keep_train)
    train = train.select(keep_train)
    return train

def get_valid_idx(ds):
    valid_idx = []
    for idx, row in enumerate(ds):
        _, label = prepare(row)
        if (label != IGNORE).any():
            valid_idx.append(idx)
    return valid_idx

def update_cm(preds, labels, cm, n=4):
    # preds: (B, 4, H, W) -> For each pixel need to get the class with largest logit
    # each (h, w) pixel contains the index of largest logit, i.e the class number
    valid = labels != IGNORE
    targets = labels[valid]
    pred_classes = preds.argmax(dim=1) # (B, H, W)
    pred_classes = pred_classes[valid]
    for i in range(n):
        for j in range(n):
            cm[i,j] += ((targets == i)&(pred_classes == j)).sum()
    return cm 

def compute_iou(cm):
    '''Measure Intersection over Union using the confusion matrix (cm) '''
    iou = torch.diagonal(cm) / (cm.sum(dim=1) + cm.sum(dim=0) - torch.diagonal(cm))
    m_iou = torch.nanmean(iou)
    return iou, m_iou

@torch.no_grad()
def evaluate(model, val_loader, loss_fn, device):
    model.eval()
    loss_total = 0
    n = 0
    cm = torch.zeros((4, 4), dtype=torch.int64, device=device)
    for i, (images, labels) in enumerate(val_loader):
        images, labels = images.to(device), labels.to(device)
        with torch.autocast(device):
            preds = model(images)   
            loss = loss_fn(preds, labels)
        loss_total += loss.item()
        n += 1
        cm = update_cm(preds, labels, cm)
    iou, m_iou =  compute_iou(cm)
    return loss_total/n , iou, m_iou.item()   

# Define Datasets and Model
def main(args):
    print(f"Using Device: {device} on {torch.cuda.get_device_name(device)}")
    np.random.seed(42)
    torch.manual_seed(42)
    
    train = get_train_test()
    
    # Split train dataset into 90% training and 10% validation
    if args.mode == 'resize':
        train_idx = np.load('train_idx_resize.npy')
        val_idx = np.load('val_idx_resize.npy')
        size = (512,512)
        save_dir = 'resize'
    else:
        train_idx = np.load('train_idx_crop.npy')
        val_idx = np.load('val_idx_crop.npy')
        size = None
        save_dir = 'crop'

    train_dataset = CustomDataset(train, train_idx, augment=True, size=size)
    val_dataset = CustomDataset(train, val_idx, augment=False)
    train_loader = DataLoader(train_dataset, batch_size=12, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=4, num_workers=4, pin_memory=True)

    model = smp.DeepLabV3Plus(encoder_name="resnet50", encoder_weights="imagenet", classes=4)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)

    scaler = GradScaler(device)

    weights = np.load('weights.npy')
    weights = torch.tensor(weights, dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weights, ignore_index=IGNORE)

    fieldnames = ["epoch", "train_loss", "val_loss", "m_iou",
              "iou_soil", "iou_bedrock", "iou_sand", "iou_big_rock"]
    with open(f"results_{save_dir}.csv", "w", newline="") as file:
        csv.DictWriter(file, fieldnames=fieldnames).writeheader()
    
    print("======== Starting Training ========")
    epochs = 10
    m_iou_best = 0.0
    for epoch in range(epochs):
        pbar = tqdm(train_loader, desc=f"epoch {epoch+1}")
        loss_total = 0
        n = 0
        model.train()
        for i, (images, labels) in enumerate(pbar):
            images, labels = images.to(device), labels.to(device)
            with torch.autocast(device):
                preds = model(images)
                loss = loss_fn(preds, labels)
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_total += loss.item()
            n += 1
            pbar.set_postfix(loss=f"{loss_total / n:.3f}")
        loss_epoch = loss_total / n
        loss_val, iou_val, m_iou_val = evaluate(model, val_loader, loss_fn, device)
        if m_iou_val > m_iou_best:
            m_iou_best = m_iou_val
            print(f"New Best mean IoU Achieved: Epoch {epoch + 1} | Mean IoU: {m_iou_val:.2f}")
            torch.save(model.state_dict(), f'best_model_{save_dir}.pt')
        results_dict = {
            "epoch": epoch + 1,
            "train_loss": loss_epoch,
            "val_loss": loss_val,
            "m_iou": m_iou_val,
            **{f"iou_{c}": v.item() for c, v in zip(["soil", "bedrock", "sand", "big_rock"], iou_val)},
        }
        with open(f"results_{save_dir}.csv", "a", newline="") as file:
            csv.DictWriter(file, fieldnames=fieldnames).writerow(results_dict)
        print(f"Epoch {epoch+1} | Training Loss: {loss_epoch:.2f} | Evaluation Loss: {loss_val:.2f} | m_IoU:{m_iou_val:.2f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', default='resize', choices=['resize', 'crop'])
    args = parser.parse_args()
    main(args)