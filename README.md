# NC-Init with Perturbation Injection

This repository contains our NC-Init + Perturbation Injection code only. The
Proxy Anchor repository is used as an external baseline dependency and should be
downloaded separately.

## Setup

Clone the Proxy Anchor baseline next to this code:

```bash
git clone https://github.com/sung-yeon-kim/Proxy-Anchor-CVPR2020.git
```

Expected local layout:

```text
NC_init_PI/
├── README.md
├── train_nc_init_pi.py
├── nc_init_pi/
│   ├── __init__.py
│   └── method.py
└── Proxy-Anchor-CVPR2020/      # external baseline, not committed here
```

Install the same dependencies required by Proxy Anchor, including PyTorch,
torchvision, NumPy, tqdm, wandb, scipy, scikit-learn, and
pytorch-metric-learning.

## Data

Prepare datasets in a separate folder and pass that path with `--data-root`.
The Proxy Anchor dataset loaders expect these directory names:

```text
datasets/
├── CUB_200_2011/
├── cars196/
├── Stanford_Online_Products/
└── Inshop_Clothes/
```

## Training

Example for CUB:

```bash
python train_nc_init_pi.py \
  --proxy-anchor-dir ./Proxy-Anchor-CVPR2020 \
  --data-root /path/to/datasets \
  --gpu-id 0 \
  --model resnet50 \
  --embedding-size 512 \
  --batch-size 120 \
  --lr 1e-4 \
  --dataset cub \
  --warm 5 \
  --warm-lr 0.001 \
  --pi-sigma 0.01 \
  --nc-init 1 \
  --bn-freeze 1 \
  --lr-decay-step 5
```

Paper hyperparameters:

- CUB: `--warm-lr 0.001 --pi-sigma 0.01`
- Cars: `--warm-lr 0.005 --pi-sigma 0.0001`
- SOP: `--warm-lr 0.005 --pi-sigma 0.0001`
- Inshop/ISC: `--warm-lr 0.005 --pi-sigma 0.001`

## What This Code Adds

- `ProxyAnchorNCPI`: Proxy Anchor loss with perturbation injection.
- `compute_nc_proxy_init`: class-wise PCA direction extraction for NC-Init.
- `proxy_drift`: drift monitoring from the NC-initialized proxy directions.
- `train_nc_init_pi.py`: a training entrypoint that imports Proxy Anchor
  datasets, backbones, samplers, and evaluation utilities without modifying the
  baseline repository.

