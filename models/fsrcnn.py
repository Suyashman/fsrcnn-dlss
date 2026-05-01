"""
FSRCNN - Fast Super-Resolution Convolutional Neural Network
Based on: "Accelerating the Super-Resolution Convolutional Neural Network" (Dong et al., 2016)

Architecture:
  1. Feature extraction   - extract LR feature maps
  2. Shrinking            - reduce feature dimensions
  3. Non-linear mapping   - multiple residual conv blocks
  4. Expanding            - restore feature dimensions
  5. Deconvolution        - upsample to HR space
"""

import torch
import torch.nn as nn


class FSRCNN(nn.Module):
    """
    FSRCNN for x2 or x4 upscaling.

    Args:
        scale_factor (int): Upscaling factor (2 or 4)
        d (int): Feature dimension (default 56)
        s (int): Shrunk feature dimension (default 12)
        m (int): Number of mapping layers (default 4)
        in_channels (int): Input channels (1 for Y-channel, 3 for RGB)
    """

    def __init__(self, scale_factor=2, d=56, s=12, m=4, in_channels=1):
        super(FSRCNN, self).__init__()
        self.scale_factor = scale_factor

        # --- 1. Feature Extraction ---
        self.feature_extraction = nn.Sequential(
            nn.Conv2d(in_channels, d, kernel_size=5, padding=2),
            nn.PReLU(d)
        )

        # --- 2. Shrinking ---
        self.shrinking = nn.Sequential(
            nn.Conv2d(d, s, kernel_size=1),
            nn.PReLU(s)
        )

        # --- 3. Non-linear Mapping (residual blocks) ---
        mapping_layers = []
        for _ in range(m):
            mapping_layers += [
                nn.Conv2d(s, s, kernel_size=3, padding=1),
                nn.PReLU(s)
            ]
        self.mapping = nn.Sequential(*mapping_layers)

        # --- 4. Expanding ---
        self.expanding = nn.Sequential(
            nn.Conv2d(s, d, kernel_size=1),
            nn.PReLU(d)
        )

        # --- 5. Sub-pixel Deconvolution (upsampling) ---
        self.deconv = nn.ConvTranspose2d(
            d, in_channels,
            kernel_size=9,
            stride=scale_factor,
            padding=4,
            output_padding=scale_factor - 1
        )

        # Weight initialization
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.feature_extraction(x)
        x = self.shrinking(x)
        x = self.mapping(x)
        x = self.expanding(x)
        x = self.deconv(x)
        return x


class EDSR_Small(nn.Module):
    """
    EDSR-Small - Enhanced Deep Super Resolution (lightweight variant)
    Based on: "Enhanced Deep Residual Networks for Single Image Super-Resolution" (Lim et al., 2017)

    Uses residual scaling and removes batch normalization for better SR performance.

    Args:
        scale_factor (int): Upscaling factor (2 or 4)
        n_feats (int): Number of feature channels (default 64)
        n_resblocks (int): Number of residual blocks (default 8)
        res_scale (float): Residual scaling factor (default 0.1)
    """

    def __init__(self, scale_factor=2, n_feats=64, n_resblocks=8, res_scale=0.1):
        super(EDSR_Small, self).__init__()
        self.scale_factor = scale_factor

        # Head: initial feature extraction
        self.head = nn.Conv2d(3, n_feats, kernel_size=3, padding=1)

        # Body: residual blocks (no BN, with residual scaling)
        body = [ResBlock(n_feats, res_scale) for _ in range(n_resblocks)]
        body.append(nn.Conv2d(n_feats, n_feats, kernel_size=3, padding=1))
        self.body = nn.Sequential(*body)

        # Tail: upsample + reconstruct
        self.tail = nn.Sequential(
            Upsampler(scale_factor, n_feats),
            nn.Conv2d(n_feats, 3, kernel_size=3, padding=1)
        )

    def forward(self, x):
        head = self.head(x)
        body = self.body(head)
        res = head + body           # global residual connection
        return self.tail(res)


class ResBlock(nn.Module):
    """Residual block without batch normalization."""
    def __init__(self, n_feats, res_scale=0.1):
        super(ResBlock, self).__init__()
        self.res_scale = res_scale
        self.block = nn.Sequential(
            nn.Conv2d(n_feats, n_feats, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(n_feats, n_feats, kernel_size=3, padding=1)
        )

    def forward(self, x):
        return x + self.block(x) * self.res_scale


class Upsampler(nn.Sequential):
    """Sub-pixel convolution upsampler."""
    def __init__(self, scale, n_feats):
        layers = []
        if scale in [2, 4]:
            for _ in range(int(scale / 2)):
                layers += [
                    nn.Conv2d(n_feats, 4 * n_feats, kernel_size=3, padding=1),
                    nn.PixelShuffle(2)
                ]
        elif scale == 3:
            layers += [
                nn.Conv2d(n_feats, 9 * n_feats, kernel_size=3, padding=1),
                nn.PixelShuffle(3)
            ]
        super(Upsampler, self).__init__(*layers)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Quick sanity check
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Test FSRCNN
    model_f = FSRCNN(scale_factor=2, in_channels=1).to(device)
    x = torch.randn(1, 1, 64, 64).to(device)
    y = model_f(x)
    print(f"FSRCNN x2:   input {tuple(x.shape)} → output {tuple(y.shape)} | params: {count_parameters(model_f):,}")

    # Test EDSR-Small
    model_e = EDSR_Small(scale_factor=2).to(device)
    x3 = torch.randn(1, 3, 64, 64).to(device)
    y3 = model_e(x3)
    print(f"EDSR-Small x2: input {tuple(x3.shape)} → output {tuple(y3.shape)} | params: {count_parameters(model_e):,}")
