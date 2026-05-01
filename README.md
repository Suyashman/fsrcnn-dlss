# Deep Learning Super Resolution
### University Project · FSRCNN + EDSR-Small · PyTorch · RTX 4070

A from-scratch implementation of image and video super resolution using deep learning —
demonstrating the core concepts behind NVIDIA's proprietary DLSS technology.

---

## Project structure

```
super_resolution/
├── models/
│   ├── fsrcnn.py          # FSRCNN and EDSR-Small architectures
│   └── __init__.py
├── data/
│   ├── dataset.py         # SRDataset, EvalDataset, DataLoaders
│   └── __init__.py
├── utils/
│   └── metrics.py         # PSNR, SSIM, loss functions
├── train.py               # Full training loop with AMP, checkpointing
├── infer.py               # Image + real-time video inference
├── ablation.py            # Ablation study runner
├── demo.html              # Interactive visual demo dashboard
└── requirements.txt
```

## Quick start

```bash
# 1. Install
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

# 2. Download data
#    DIV2K training: https://data.vision.ee.ethz.ch/cvl/DIV2K/
#    Set5 eval:      https://uofi.box.com/shared/static/kfahv87nfe8ax910l85dksyl2q212voc.zip

# 3. Train FSRCNN
python train.py --model fsrcnn --scale 2 \
  --train_dir data/DIV2K/train_HR \
  --val_dir data/Set5

# 4. Run real-time demo
python infer.py --model fsrcnn --scale 2 \
  --model_path checkpoints/fsrcnn_x2_best.pth --webcam

# 5. Run ablation study
python ablation.py --study model_comparison --val_dir data/Set5
```

## Expected results (Set5, x2 upscaling)

| Model       | PSNR (dB) | SSIM   | Params | FPS (RTX 4070) |
|-------------|-----------|--------|--------|----------------|
| Bicubic     | 33.66     | 0.9299 | —      | —              |
| FSRCNN      | ~37.00    | ~0.956 | 24K    | ~60            |
| EDSR-Small  | ~37.90    | ~0.960 | 1.5M   | ~22            |

## Key papers

- FSRCNN: "Accelerating the Super-Resolution CNN" — Dong et al., 2016
- EDSR:   "Enhanced Deep Residual Networks for SR" — Lim et al., 2017
- SRCNN:  "Learning a Deep CNN for Image SR" — Dong et al., 2014

## Open the demo dashboard

Open `demo.html` in any browser for an interactive visual explanation of the architecture,
comparison slider, and results dashboard.
