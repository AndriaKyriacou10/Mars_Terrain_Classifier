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
import pandas as pd
import csv
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import argparse
import os
# -------------------------------------------------------------------------------------------- #
CLASSES = ["soil", "bedrock", "sand", "big rock"] # pixel values 0 to 3
IGNORE = 255 
device = 'cuda' if torch.cuda.is_available() else 'cpu'
params = smp.encoders.get_preprocessing_params("resnet50", "imagenet")
mean = np.array(params['mean'], dtype=np.float32)
std = np.array(params['std'], dtype=np.float32)
colors = ['sienna', 'blue', 'gold', 'red']
cmap = ListedColormap(colors) # soil, bedrock, sand, big rock
handles = [Patch(color=c, label=name) for c, name in zip(colors, CLASSES)]

def get_test_set(split = 'test_min3'):
    test = load_dataset("hassanjbara/AI4MARS", split=split)
    keep_test_idx = np.where(test['has_labels'])[0]
    test = test.select(keep_test_idx)
    valid_test_idx = []
    for idx, row in enumerate(test):
        _, label = prepare(row)
        if (label != IGNORE).any():
            valid_test_idx.append(idx)
    return test, valid_test_idx

def update_cm(pred_classes, labels, cm, n=4):
    valid = labels != IGNORE
    targets = labels[valid]
    pred_classes = pred_classes[valid] # (B, H, W)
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
def evaluate(model, val_loader, loss_fn, device, baseline=False, input_size=None):
    model.eval()
    loss_total = 0
    n = 0
    cm = torch.zeros((4, 4), dtype=torch.int64, device=device)
    for i, (images, labels) in enumerate(val_loader):
        images, labels = images.to(device), labels.to(device)
        if baseline:
            # All classes are predicted as 'soil' -> class=0
            pred_classes = torch.zeros_like(labels)
        else:
            # preds: (B, 4, H, W) -> For each pixel need to get the class with largest logit
            # each (h, w) pixel contains the index of largest logit, i.e the class number
            images = F.interpolate(images, size=(input_size, input_size), mode="area") if input_size is not None else images
            with torch.autocast(device):
                preds = model(images)   
                preds = F.interpolate(preds, size=labels.shape[-2:], mode="bilinear") if input_size is not None else preds
                loss = loss_fn(preds, labels)
            loss_total += loss.item()
            n += 1
            pred_classes = preds.argmax(dim=1) # (B, H, C)
        cm = update_cm(pred_classes, labels, cm)
    iou, m_iou =  compute_iou(cm)
    return loss_total/n if not baseline else float('nan') , iou, m_iou.item(), cm   

def analyze_cm(cm):
    cm = cm.detach().cpu()
    cm = cm / cm.sum(dim=1, keepdim=True)
    confusion_matrix = pd.DataFrame(cm.numpy(), index=CLASSES, columns=CLASSES)
    confusion_matrix.index.name = 'TRUE'
    confusion_matrix.columns.name = 'PREDICTED'
    print(confusion_matrix.round(3))

@torch.no_grad()
def show_example(index, model, dataset, device, src):
    model.eval()
    image, label = dataset[index]
    image = image.to(device)
    pred = model(image.unsqueeze(0)) # (1, 4, H, W)
    pred = pred.squeeze(dim=0).argmax(dim=0) # (H, W)
    fig, axes = plt.subplots(1, 3, figsize=(16, 8))
    fig.suptitle(f'Example Index: {index}')
    fig.legend(handles=handles, loc='lower center', ncol=4)
    img = image.cpu().permute(1, 2, 0).numpy()
    img = ((img * std + mean) * 255).clip(0, 255).astype(np.uint8)
    axes[0].imshow(img)
    axes[0].set_title('Image')
    
    label_true = np.ma.masked_equal(label.numpy(), 255)  # hide unlabelled pixels
    label_pred = np.ma.masked_equal(pred.cpu().numpy(), 255)
    
    axes[1].imshow(img)
    axes[1].imshow(label_true, alpha=0.4, cmap=cmap, vmin=0, vmax=3)
    axes[1].set_title('True')
    axes[2].imshow(img)
    axes[2].imshow(label_pred, alpha=0.4, cmap=cmap, vmin=0, vmax=3)
    axes[2].set_title('Predicted')
    
    for ax in axes:
        ax.axis('off')
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    plt.savefig(f'{src}/img_{str(index).zfill(3)}.png')
    # plt.show()
    plt.close(fig)

@torch.no_grad()
def find_sand_failures(model, dataset, device):
    model.eval()
    stats = []
    for index in range(len(dataset)):
        image, label = dataset[index]
        image, label = image.to(device), label.to(device)
        pred = model(image.unsqueeze(0)) # (1, 4, H, W)
        pred_classes = pred.squeeze(dim=0).argmax(dim=0) # (H, W)
        cm = torch.zeros((4, 4), dtype=torch.int64, device=device)
        cm = update_cm(pred_classes, label, cm)
        total_sand = cm[2].sum()
        missed_sand = total_sand - cm[2, 2]
        stats.append({'idx':index, 'total':total_sand.item(), 'missed': missed_sand.item()})
    failed_stats = sorted(stats, key=lambda x: x['missed'], reverse=True)
    good_stats = sorted(stats, key=lambda x: x['missed'])
    return failed_stats, good_stats

def evaluate_model(model, test_split, fieldnames, mode):
    print(f"Using Test Split: {test_split}")
    print(f"Using Device: {device} on {torch.cuda.get_device_name(device)}")
    np.random.seed(42)
    torch.manual_seed(42)
    
    test, valid_test_idx = get_test_set(test_split)
    
    test_dataset = CustomDataset(test, valid_test_idx, augment=False)
    test_loader = DataLoader(test_dataset, batch_size=12, shuffle=False, pin_memory=True, num_workers=4)

    weights = np.load('weights.npy')
    weights = torch.tensor(weights, dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weights, ignore_index=IGNORE)

    loss_baseline, iou_baseline, m_iou_baseline, _ = evaluate(model, test_loader, loss_fn, device, baseline=True)
    print(f"Baseline m_IoU:{m_iou_baseline:.2f}")
    results_dict = {
                "run": f'Baseline:{test_split}',
                "test_loss": loss_baseline,
                "m_iou": m_iou_baseline,
                **{f"iou_{c}": v.item() for c, v in zip(["soil", "bedrock", "sand", "big_rock"], iou_baseline)},
            }
    with open(f"test_results_{mode}_{test_split}.csv", "a", newline="") as file:
                csv.DictWriter(file, fieldnames=fieldnames).writerow(results_dict)

    input_size = 512 if mode=='resize' else None
    loss_test, iou_test, m_iou_test, cm = evaluate(model, test_loader, loss_fn, device, baseline=False, input_size=input_size)
    analyze_cm(cm)
    results_dict = {
                "run": test_split,
                "test_loss": loss_test,
                "m_iou": m_iou_test,
                **{f"iou_{c}": v.item() for c, v in zip(["soil", "bedrock", "sand", "big_rock"], iou_test)},
            }
    with open(f"test_results_{mode}_{test_split}.csv", "a", newline="") as file:
                csv.DictWriter(file, fieldnames=fieldnames).writerow(results_dict)
    print(f"Evaluation Loss: {loss_test:.2f} | m_IoU:{m_iou_test:.2f}")


def main(args, model):
    if args.examples:
        test, valid_test_idx = get_test_set(args.split)
        test_dataset = CustomDataset(test, valid_test_idx, augment=False)
        failed_stats, good_stats = find_sand_failures(model, test_dataset, device)
        failed_examples = failed_stats[:args.top]
        good_examples = good_stats[:args.top]
        
        os.makedirs(f'./example_images/fail/{args.mode}/{args.split}', exist_ok=True)
        src_fail = f'./example_images/fail/{args.mode}/{args.split}'
        print('==== Failed Examples ====')
        for ex in failed_examples:
            print(f"Index: {ex['idx']} | missed/total = {(ex['missed']/ex['total']):.3f}")
            show_example(ex['idx'], model, test_dataset, device, src_fail)
        
        os.makedirs(f'./example_images/good/{args.mode}/{args.split}', exist_ok=True)
        src_good = f'./example_images/good/{args.mode}/{args.split}'
        print('==== Good Examples ====')
        for ex in good_examples:
            try:
                ratio = f"{ex['missed']/ex['total']:.3f}"
            except:
                ratio = 'NaN'
            else:
                ratio = f"{ex['missed']/ex['total']:.3f}"
            print(f"Index: {ex['idx']} | missed/total = {ratio}")
            show_example(ex['idx'], model, test_dataset, device, src_good)
        
    else:
        fieldnames = ["run", "test_loss", "m_iou",
              "iou_soil", "iou_bedrock", "iou_sand", "iou_big_rock"]
        with open(f"test_results_{args.mode}_{args.split}.csv", "w", newline="") as file:
            csv.DictWriter(file, fieldnames=fieldnames).writeheader()
        evaluate_model(model, args.split, fieldnames, args.mode)
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--examples', action='store_true')
    parser.add_argument('--split', default='test_min3', choices=['test_min1', 'test_min3'])
    parser.add_argument('--top', type=int, default=5) # how many failure classes to show
    parser.add_argument('--mode', default='resize', choices=['resize', 'crop'])
    args = parser.parse_args()
    
    model = smp.DeepLabV3Plus(encoder_name="resnet50", encoder_weights=None, classes=4)
    if args.mode == 'resize':
        model.load_state_dict(torch.load('best_model_resize.pt', weights_only=True))
    else:
        model.load_state_dict(torch.load('best_model_crop.pt', weights_only=True))
    
    model.to(device)
    model.eval()
    main(args, model)    
    

    
