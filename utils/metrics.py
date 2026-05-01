"""
Loss functions and image quality metrics for Super Resolution.

Losses:
  - PixelLoss     : L1 / MSE pixel-wise reconstruction loss
  - PerceptualLoss: VGG feature-space loss (perceptual similarity)
  - CombinedLoss  : Weighted combination of pixel + perceptual

Metrics:
  - psnr()  : Peak Signal-to-Noise Ratio (dB) — higher is better
  - ssim()  : Structural Similarity Index   — higher is better (max 1.0)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


# ─────────────────────────────────────────────
#  Loss functions
# ─────────────────────────────────────────────

class PixelLoss(nn.Module):
    """Simple pixel-wise loss. L1 is preferred for SR (sharper results than MSE)."""

    def __init__(self, loss_type='l1'):
        super().__init__()
        if loss_type == 'l1':
            self.loss = nn.L1Loss()
        elif loss_type == 'mse':
            self.loss = nn.MSELoss()
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")

    def forward(self, sr, hr):
        return self.loss(sr, hr)


class PerceptualLoss(nn.Module):
    """
    VGG-based perceptual loss.
    Measures feature-space distance instead of pixel distance,
    producing more visually pleasing results with sharper textures.

    Uses VGG19 features up to relu3_3 by default.
    """

    def __init__(self, layer_idx=18):
        super().__init__()
        vgg = models.vgg19(weights=models.VGG19_Weights.DEFAULT)
        self.features = nn.Sequential(*list(vgg.features.children())[:layer_idx])

        # Freeze VGG — we only use it as a fixed feature extractor
        for param in self.features.parameters():
            param.requires_grad = False

        # ImageNet normalization
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std',  torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, sr, hr):
        # Normalize inputs for VGG
        sr_norm = (sr - self.mean) / self.std
        hr_norm = (hr - self.mean) / self.std

        sr_feat = self.features(sr_norm)
        hr_feat = self.features(hr_norm)

        return F.l1_loss(sr_feat, hr_feat)


class CombinedLoss(nn.Module):
    """
    Weighted combination: pixel_loss + lambda * perceptual_loss

    For early training: use only pixel loss (lambda=0)
    For fine-tuning:    add perceptual loss (lambda=0.006 is a common choice)
    """

    def __init__(self, pixel_weight=1.0, perceptual_weight=0.006, device='cpu'):
        super().__init__()
        self.pixel_loss = PixelLoss('l1')
        self.perceptual_loss = PerceptualLoss().to(device)
        self.pixel_weight = pixel_weight
        self.perceptual_weight = perceptual_weight

    def forward(self, sr, hr):
        p_loss = self.pixel_weight * self.pixel_loss(sr, hr)
        v_loss = self.perceptual_weight * self.perceptual_loss(sr, hr)
        return p_loss + v_loss, {'pixel': p_loss.item(), 'perceptual': v_loss.item()}


# ─────────────────────────────────────────────
#  Metrics
# ─────────────────────────────────────────────

def psnr(sr: torch.Tensor, hr: torch.Tensor, max_val: float = 1.0) -> float:
    """
    Peak Signal-to-Noise Ratio.

    Args:
        sr, hr: tensors in [0, max_val], shape [B, C, H, W] or [C, H, W]
        max_val: maximum pixel value (1.0 for float, 255 for uint8)

    Returns:
        PSNR in dB (higher = better). Typical SR values: 28-38 dB.
    """
    mse = F.mse_loss(sr, hr)
    if mse == 0:
        return float('inf')
    return 10.0 * torch.log10(torch.tensor(max_val ** 2) / mse).item()


def ssim(sr: torch.Tensor, hr: torch.Tensor,
         window_size: int = 11, max_val: float = 1.0) -> float:
    """
    Structural Similarity Index (SSIM).

    Args:
        sr, hr: tensors in [0, max_val], shape [B, C, H, W]
        window_size: Gaussian window size
        max_val: maximum pixel value

    Returns:
        SSIM in [0, 1] (higher = better). Values above 0.9 are very good.
    """
    C1 = (0.01 * max_val) ** 2
    C2 = (0.03 * max_val) ** 2

    # Create Gaussian window
    kernel = _gaussian_kernel(window_size, sigma=1.5).to(sr.device)
    kernel = kernel.unsqueeze(0).unsqueeze(0)

    B, C, H, W = sr.shape
    kernel = kernel.expand(C, 1, window_size, window_size)

    pad = window_size // 2

    mu1 = F.conv2d(sr, kernel, padding=pad, groups=C)
    mu2 = F.conv2d(hr, kernel, padding=pad, groups=C)

    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(sr * sr, kernel, padding=pad, groups=C) - mu1_sq
    sigma2_sq = F.conv2d(hr * hr, kernel, padding=pad, groups=C) - mu2_sq
    sigma12   = F.conv2d(sr * hr, kernel, padding=pad, groups=C) - mu1_mu2

    numerator   = (2 * mu1_mu2 + C1) * (2 * sigma12 + C2)
    denominator = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)

    return numerator.div(denominator).mean().item()


def _gaussian_kernel(size: int, sigma: float) -> torch.Tensor:
    coords = torch.arange(size, dtype=torch.float32) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g /= g.sum()
    return g.outer(g)


def evaluate_batch(sr, hr):
    """Return PSNR and SSIM for a batch of SR/HR image pairs."""
    with torch.no_grad():
        sr_clamped = sr.clamp(0.0, 1.0)
        return {
            'psnr': psnr(sr_clamped, hr),
            'ssim': ssim(sr_clamped, hr)
        }
