import torch
from torch.utils.data import Dataset
import segmentation_models_pytorch as smp
import numpy as np
import cv2
IGNORE = 255

class CustomDataset(Dataset):
    def __init__(self, ds, indices, augment=False, size=None):
        self.ds = ds.select(indices)
        self.indices = indices
        self.augment = augment
        self.params = smp.encoders.get_preprocessing_params("resnet50", "imagenet")
        self.mean = np.array(self.params['mean'], dtype=np.float32)
        self.std = np.array(self.params['std'], dtype=np.float32)
        self.size = size
    def __getitem__(self, index):
        image, label = prepare(self.ds[index], self.size)
        if self.augment:
            H, W = image.shape[0], image.shape[1]
            y = np.random.randint(0, H - 512 + 1)
            x = np.random.randint(0, W - 512 + 1)
            image = image[y:y+512, x:x+512, :]
            label = label[y:y+512, x:x+512]
            if np.random.rand() < 0.5: 
                image = np.flip(image, axis=1) # Horizontal Flip
                label = np.flip(label, axis=1).copy()
            brightness_factor = np.random.uniform(low=0.8, high=1.2, size=1)
            image = (image * brightness_factor).clip(0, 255) # brightness change
        norm_img = ((image/255.0) - self.mean)/self.std
        image = torch.tensor(norm_img, dtype=torch.float32).permute(2, 0, 1)
        label = torch.tensor(label, dtype=torch.long)
        return image, label
    def __len__(self):
        return len(self.ds)

def prepare(row, size=None):
    image = np.array(row['image'].convert('RGB'))
    label = np.array(row['label_mask'])
    label = label[..., 0] if label.ndim == 3 else label
    for key in ['rover_mask', 'range_mask']:
        if row[key] is not None:
            mask = np.array(row[key])
            mask = mask[...,0] if mask.ndim == 3 else mask
            label[mask > 0] = IGNORE
    if size is None:
        return image, label
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA), cv2.resize(label, size, interpolation=cv2.INTER_NEAREST)