"""
Training script for FSRCNN / EDSR-Small Super Resolution

Usage:
    # Train FSRCNN (fast, recommended first):
    python train.py --model fsrcnn --scale 2 --train_dir data/DIV2K/train_HR --val_dir data/Set5

    # Train EDSR-Small (higher quality):
    python train.py --model edsr --scale 2 --train_dir data/DIV2K/train_HR --val_dir data/Set5

    # Resume from checkpoint:
    python train.py --model fsrcnn --scale 2 --resume checkpoints/fsrcnn_x2_best.pth

Dataset setup:
    1. Download DIV2K: https://data.vision.ee.ethz.ch/cvl/DIV2K/
       → extract to data/DIV2K/train_HR/  (800 images)
    2. Download Set5:  https://uofi.box.com/shared/static/kfahv87nfe8ax910l85dksyl2q212voc.zip
       → extract to data/Set5/
"""

import os
import time
import argparse
import json
from pathlib import Path

import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.cuda.amp import GradScaler, autocast

# Local imports
import sys
sys.path.insert(0, str(Path(__file__).parent))
from models.fsrcnn import FSRCNN, EDSR_Small, count_parameters
from data.dataset import get_dataloaders
from utils.metrics import PixelLoss, evaluate_batch


# ─────────────────────────────────────────────
#  Config
# ─────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description='Super Resolution Training')
    parser.add_argument('--model',      type=str,   default='fsrcnn',
                        choices=['fsrcnn', 'edsr'],  help='Model architecture')
    parser.add_argument('--scale',      type=int,   default=2,
                        choices=[2, 4],              help='Upscaling factor')
    parser.add_argument('--train_dir',  type=str,   default='data/DIV2K/train_HR')
    parser.add_argument('--val_dir',    type=str,   default='data/Set5')
    parser.add_argument('--epochs',     type=int,   default=100)
    parser.add_argument('--batch_size', type=int,   default=64)
    parser.add_argument('--lr',         type=float, default=1e-3)
    parser.add_argument('--patch_size', type=int,   default=96,
                        help='HR patch size for training')
    parser.add_argument('--num_workers',type=int,   default=4)
    parser.add_argument('--save_dir',   type=str,   default='checkpoints')
    parser.add_argument('--log_dir',    type=str,   default='results')
    parser.add_argument('--resume',     type=str,   default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--amp',        action='store_true', default=True,
                        help='Use Automatic Mixed Precision (faster on RTX cards)')
    parser.add_argument('--log_every',  type=int,   default=50,
                        help='Log training metrics every N batches')
    return parser.parse_args()


# ─────────────────────────────────────────────
#  Training loop
# ─────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, scaler, device, args, epoch):
    model.train()
    total_loss = 0.0
    t_start = time.time()

    for batch_idx, (lr, hr) in enumerate(loader):
        lr, hr = lr.to(device, non_blocking=True), hr.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=args.amp):
            sr = model(lr)
            loss = criterion(sr, hr)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()

        if (batch_idx + 1) % args.log_every == 0:
            elapsed = time.time() - t_start
            avg_loss = total_loss / (batch_idx + 1)
            iters_per_sec = (batch_idx + 1) / elapsed
            print(f"  Epoch [{epoch}] Batch [{batch_idx+1}/{len(loader)}] "
                  f"Loss: {avg_loss:.4f}  "
                  f"Speed: {iters_per_sec:.1f} it/s")

    return total_loss / len(loader)


@torch.no_grad()
def validate(model, loader, device, mode='Y'):
    """Evaluate on validation set. Returns average PSNR and SSIM."""
    model.eval()
    total_psnr = total_ssim = 0.0
    n = 0

    for lr, hr, name in loader:
        lr, hr = lr.to(device), hr.to(device)
        sr = model(lr).clamp(0.0, 1.0)

        metrics = evaluate_batch(sr, hr)
        total_psnr += metrics['psnr']
        total_ssim += metrics['ssim']
        n += 1

    return total_psnr / n, total_ssim / n


# ─────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────

def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*60}")
    print(f"  Super Resolution Training")
    print(f"  Model: {args.model.upper()}  |  Scale: x{args.scale}  |  Device: {device}")
    if device.type == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  AMP: {'enabled' if args.amp else 'disabled'}")
    print(f"{'='*60}\n")

    # ── Model ──
    mode = 'Y' if args.model == 'fsrcnn' else 'RGB'

    if args.model == 'fsrcnn':
        model = FSRCNN(scale_factor=args.scale, in_channels=1).to(device)
    else:
        model = EDSR_Small(scale_factor=args.scale).to(device)

    print(f"  Trainable parameters: {count_parameters(model):,}")

    # ── Data ──
    train_loader, val_loader = get_dataloaders(
        train_dir=args.train_dir,
        val_dir=args.val_dir if os.path.exists(args.val_dir) else None,
        scale_factor=args.scale,
        patch_size=args.patch_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        mode=mode
    )
    print(f"  Training batches: {len(train_loader)}  |  Batch size: {args.batch_size}")

    # ── Optimizer ──
    criterion = PixelLoss('l1')
    optimizer = optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999))
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler    = GradScaler(enabled=args.amp)

    # ── Resume ──
    start_epoch = 1
    best_psnr   = 0.0
    history     = []

    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        start_epoch = ckpt['epoch'] + 1
        best_psnr   = ckpt.get('best_psnr', 0.0)
        history     = ckpt.get('history', [])
        print(f"  Resumed from epoch {ckpt['epoch']} (best PSNR: {best_psnr:.2f} dB)")

    # ── Training ──
    print(f"\n  Starting training for {args.epochs} epochs...\n")
    model_tag = f"{args.model}_x{args.scale}"

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()

        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, args, epoch)
        scheduler.step()

        epoch_info = {
            'epoch': epoch,
            'train_loss': round(train_loss, 6),
            'lr': scheduler.get_last_lr()[0]
        }

        # Validation
        if val_loader is not None:
            val_psnr, val_ssim = validate(model, val_loader, device, mode)
            epoch_info.update({'val_psnr': round(val_psnr, 4),
                               'val_ssim': round(val_ssim, 4)})

            print(f"\nEpoch [{epoch}/{args.epochs}] "
                  f"Loss: {train_loss:.4f}  "
                  f"PSNR: {val_psnr:.2f} dB  "
                  f"SSIM: {val_ssim:.4f}  "
                  f"LR: {scheduler.get_last_lr()[0]:.2e}  "
                  f"({time.time()-t0:.0f}s)\n")

            # Save best checkpoint
            if val_psnr > best_psnr:
                best_psnr = val_psnr
                save_path = os.path.join(args.save_dir, f"{model_tag}_best.pth")
                torch.save({
                    'epoch': epoch,
                    'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'best_psnr': best_psnr,
                    'history': history,
                    'args': vars(args)
                }, save_path)
                print(f"  ★ New best PSNR: {best_psnr:.2f} dB → saved to {save_path}")
        else:
            print(f"Epoch [{epoch}/{args.epochs}] Loss: {train_loss:.4f}  "
                  f"LR: {scheduler.get_last_lr()[0]:.2e}  ({time.time()-t0:.0f}s)")

        # Periodic checkpoint (every 10 epochs)
        if epoch % 10 == 0:
            ckpt_path = os.path.join(args.save_dir, f"{model_tag}_epoch{epoch}.pth")
            torch.save({'epoch': epoch, 'model': model.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'best_psnr': best_psnr, 'history': history,
                        'args': vars(args)}, ckpt_path)

        history.append(epoch_info)

    # Save training history
    log_path = os.path.join(args.log_dir, f"{model_tag}_history.json")
    with open(log_path, 'w') as f:
        json.dump(history, f, indent=2)

    print(f"\n{'='*60}")
    print(f"  Training complete!")
    print(f"  Best PSNR: {best_psnr:.2f} dB")
    print(f"  History saved to: {log_path}")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()
