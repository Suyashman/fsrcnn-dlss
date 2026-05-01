"""
Dataset utilities for Super Resolution training.

Supports:
  - DIV2K dataset (primary, 800 training images)
  - BSD500 dataset (alternative)
  - Custom image folders

Data pipeline:
  1. Load high-res (HR) patch from dataset
  2. Bicubic downscale to get low-res (LR) pair
  3. Random augmentations (flip, rotate)
  4. Convert to tensors
"""

import os
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.transforms import functional as TF
from PIL import Image
import numpy as np


class SRDataset(Dataset):
    """
    Super Resolution dataset that creates LR/HR pairs on-the-fly.

    Args:
        hr_dir (str): Directory containing high-resolution images
        scale_factor (int): Downscaling factor to create LR images
        patch_size (int): HR patch size to crop (LR will be patch_size // scale)
        augment (bool): Apply random flips and rotations during training
        mode (str): 'Y' for luminance-only (FSRCNN), 'RGB' for full color (EDSR)
    """

    def __init__(self, hr_dir, scale_factor=2, patch_size=96, augment=True, mode='Y'):
        super().__init__()
        self.hr_dir = Path(hr_dir)
        self.scale_factor = scale_factor
        self.patch_size = patch_size
        self.lr_patch = patch_size // scale_factor
        self.augment = augment
        self.mode = mode

        # Collect all image files
        exts = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff'}
        self.image_paths = [
            p for p in self.hr_dir.rglob('*')
            if p.suffix.lower() in exts
        ]

        if len(self.image_paths) == 0:
            raise RuntimeError(f"No images found in {hr_dir}. "
                               f"Download DIV2K from https://data.vision.ee.ethz.ch/cvl/DIV2K/")

        print(f"[Dataset] Found {len(self.image_paths)} images in {hr_dir}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # Load HR image
        img = Image.open(self.image_paths[idx]).convert('RGB')

        # Ensure image is large enough to crop
        w, h = img.size
        if w < self.patch_size or h < self.patch_size:
            img = img.resize(
                (max(w, self.patch_size), max(h, self.patch_size)),
                Image.BICUBIC
            )

        # Random HR crop
        hr_patch = transforms.RandomCrop(self.patch_size)(img)

        # Augmentation
        if self.augment:
            if random.random() > 0.5:
                hr_patch = TF.hflip(hr_patch)
            if random.random() > 0.5:
                hr_patch = TF.vflip(hr_patch)
            if random.random() > 0.5:
                angle = random.choice([90, 180, 270])
                hr_patch = TF.rotate(hr_patch, angle)

        # Create LR by bicubic downscaling
        lr_size = self.patch_size // self.scale_factor
        lr_patch = hr_patch.resize((lr_size, lr_size), Image.BICUBIC)

        # Convert based on mode
        if self.mode == 'Y':
            # Convert to YCbCr and extract Y channel (luminance)
            hr_y = self._rgb_to_y(hr_patch)
            lr_y = self._rgb_to_y(lr_patch)
            return lr_y, hr_y
        else:
            # Full RGB
            to_tensor = transforms.ToTensor()
            return to_tensor(lr_patch), to_tensor(hr_patch)

    def _rgb_to_y(self, pil_img):
        """Convert PIL RGB image to Y-channel tensor [0, 1]."""
        img_np = np.array(pil_img, dtype=np.float32) / 255.0
        y = (16.0 + 65.481 * img_np[:, :, 0]
                  + 128.553 * img_np[:, :, 1]
                  + 24.966 * img_np[:, :, 2]) / 255.0
        return torch.from_numpy(y).unsqueeze(0).float()  # [1, H, W]


class EvalDataset(Dataset):
    """
    Evaluation dataset. Returns full images (not patches) for benchmarking.
    Standard eval sets: Set5, Set14, BSD100
    """

    def __init__(self, hr_dir, scale_factor=2, mode='Y'):
        self.hr_dir = Path(hr_dir)
        self.scale_factor = scale_factor
        self.mode = mode

        exts = {'.png', '.jpg', '.jpeg', '.bmp'}
        self.image_paths = sorted([
            p for p in self.hr_dir.iterdir()
            if p.suffix.lower() in exts
        ])
        print(f"[EvalDataset] {len(self.image_paths)} images for evaluation")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert('RGB')
        w, h = img.size

        # Crop to be divisible by scale_factor
        w = w - (w % self.scale_factor)
        h = h - (h % self.scale_factor)
        hr = img.crop((0, 0, w, h))
        lr = hr.resize((w // self.scale_factor, h // self.scale_factor), Image.BICUBIC)

        if self.mode == 'Y':
            hr_y = self._rgb_to_y(hr)
            lr_y = self._rgb_to_y(lr)
            return lr_y, hr_y, self.image_paths[idx].name
        else:
            to_tensor = transforms.ToTensor()
            return to_tensor(lr), to_tensor(hr), self.image_paths[idx].name

    def _rgb_to_y(self, pil_img):
        img_np = np.array(pil_img, dtype=np.float32) / 255.0
        y = (16.0 + 65.481 * img_np[:, :, 0]
                  + 128.553 * img_np[:, :, 1]
                  + 24.966 * img_np[:, :, 2]) / 255.0
        return torch.from_numpy(y).unsqueeze(0).float()


def get_dataloaders(train_dir, val_dir=None, scale_factor=2, patch_size=96,
                    batch_size=64, num_workers=4, mode='Y'):
    """
    Convenience function to build train and (optionally) val DataLoaders.

    Usage:
        train_loader, val_loader = get_dataloaders(
            train_dir='data/DIV2K/train_HR',
            val_dir='data/Set5',
            scale_factor=2,
            batch_size=64
        )
    """
    train_ds = SRDataset(train_dir, scale_factor=scale_factor,
                         patch_size=patch_size, augment=True, mode=mode)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )

    val_loader = None
    if val_dir and os.path.exists(val_dir):
        val_ds = EvalDataset(val_dir, scale_factor=scale_factor, mode=mode)
        val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2)

    return train_loader, val_loader
