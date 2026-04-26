# Ablation: SOTA Denoising Models on ICVL

Benchmark of SOTA RGB / HSI restoration models on ICVL (31-band, 400–700nm)
under GoodHSI's **12-degradation composite pipeline** (noise + spatial + HSI-specific).

## Protocol

- **Data**: `data/cleaned/icvl/` — 201 scenes, shape `(31, 1392, 1300)` float32 ∈ [0,1]
- **Split**: random 8:2 (seed=42) → ~160 train / 41 test (see `data/splits/icvl_train.txt`)
- **Degradations**: `code/data/degradations.CompositeDegradation` with `n_cascade=[1,3]`, all 12 ops
  (gaussian_blur / downscale / illumination / gaussian_noise / poisson_noise / dead_pixels /
   stripe_noise / impulse_noise / band_dropout / spectral_smooth / smile / keystone)
- **Training**: from scratch on ICVL train set, AdamW + cosine, 50 epochs, patch 128×128
- **Evaluation**: full-image tiling on test set, compute PSNR / SSIM / SAM

## Baselines — all use OFFICIAL code from `third_party/`

Each model file under `models/rgb|hsi/<name>.py` is a **thin wrapper** around the
official GitHub implementation (cloned into `third_party/<repo>/`).  The wrappers
only (a) adapt channel count 3 → 31 for RGB archs, (b) handle input-size padding
when the arch requires a multiple, and (c) for MP-HSIR / HIR-Diff bridge the
training-signature differences.  No architecture changes.

| Group | Model    | Upstream repo (`third_party/<dir>`)     | Arch file                                              |
|-------|----------|-----------------------------------------|--------------------------------------------------------|
| RGB   | SwinIR   | [JingyunLiang/SwinIR](https://github.com/JingyunLiang/SwinIR) → `swinir/`     | `models/network_swinir.py`                             |
| RGB   | NAFNet   | [megvii-research/NAFNet](https://github.com/megvii-research/NAFNet) → `nafnet/` | `basicsr/models/archs/NAFNet_arch.py`                  |
| RGB   | SCUNet   | [cszn/SCUNet](https://github.com/cszn/SCUNet) → `scunet/`                   | `models/network_scunet.py`                             |
| RGB   | PromptIR | [va1shn9v/PromptIR](https://github.com/va1shn9v/PromptIR) → `promptir/`     | `net/model.py`                                         |
| HSI   | SST      | [MyuLi/SERT](https://github.com/MyuLi/SERT) → `sert/`                       | `models/competing_methods/SST.py`                      |
| HSI   | MP-HSIR  | [ZhehuiWu/MP-HSIR](https://github.com/ZhehuiWu/MP-HSIR) → `mphsir/`         | `net/MP_HSIR.py` (+ CLIP ViT-B/32 text encoder)        |
| HSI   | HIR-Diff | [LiPang/HIRDiff](https://github.com/LiPang/HIRDiff) → `hirdiff/`            | `guided_diffusion/sr3_modules/unet.py`                 |

### Wrapper notes (deviations from the official protocol, if any)

- **RGB models (SwinIR / NAFNet / SCUNet / PromptIR)**: only the first and last
  convs see the channel change (3 → 31); all transformer / conv blocks inside are
  unchanged.  For archs with a fixed divisibility constraint we pad with reflect
  and crop back on output (SwinIR: window size 8; PromptIR: 8).
- **MP-HSIR**: the official model requires a ``task_id`` (one of 6 task classes
  the paper trained on: Gaussian / complex / blur / SR / compression / missing
  bands).  Our 12-op composite is multi-task by construction, so we feed the
  uniform 6-class prior ``[0,1,2,3,4,5]`` for every sample.  This makes the CLIP
  text prompt degenerate to the mean of the 6 template embeddings — documented
  deviation.  CLIP ViT-B/32 weights are downloaded automatically.
- **HIR-Diff**: the original is *zero-shot* (needs a pre-trained unconditional
  HSI diffusion prior).  Since our protocol trains from scratch on ICVL, we
  re-use HIR-Diff's official **SR3 UNet backbone** but train it as a
  **conditional DDPM** (concat ``[x_t, degraded]`` → predict ``epsilon``;
  50-step DDIM at inference).  Labelled `HIR-Diff (conditional variant)` in
  result tables.  One upstream bug was patched: `FeatureWiseAffine.forward`
  hardcoded ``batch = 1`` (breaks any ``B > 1`` forward) — we override it.
- **SCUNet / SST**: DDP prints a harmless "Grad strides" warning — upstream uses
  transposed tensor layouts; no correctness impact.
- **PromptIR / MP-HSIR**: have unused / task-gated parameters in their graph
  (e.g. dead ``chnl_reduce`` convs in PromptIR decoder path); DDP is launched
  with ``find_unused_parameters=True`` for these (see
  `models/__init__.py::NEEDS_FIND_UNUSED`).

## Layout

```
ablation_sota/
├── configs/              # per-model YAML configs
├── data/
│   ├── split_icvl.py     # generate 8:2 split
│   ├── splits/           # fixed train/test id lists
│   ├── dataset.py        # ICVLTrainPatchSet / ICVLTestFullSet
│   └── noise.py          # reuse code/data/degradations.CompositeDegradation
├── models/
│   ├── __init__.py       # build_model(name) + registries
│   ├── _thirdparty.py    # helpers to import from third_party/
│   ├── rgb/{swinir,nafnet,scunet,promptir}.py  # thin wrappers
│   └── hsi/{sst,mphsir,hirdiff}.py             # thin wrappers
├── third_party/          # git clones of the official repos (untouched)
│   ├── swinir/  nafnet/  scunet/  promptir/
│   └── sert/    mphsir/  hirdiff/
├── utils/
│   ├── metrics.py        # psnr / ssim / sam
│   ├── tile.py           # tiled inference for big HSI
│   └── ddp.py
├── train.py              # unified DDP training entry
├── evaluate.py           # eval + dump per-image metrics
├── aggregate.py          # build comparison markdown
└── scripts/
    ├── run_one.sh
    └── run_all.sh
```

## Usage

```bash
source activate /hpc2hdd/home/ywen196/anaconda3/envs/spectral

# 1. generate split (once)
python ablation_sota/data/split_icvl.py

# 2. smoke test one model on 1 gpu
python ablation_sota/train.py --model swinir --epochs 1 --dry_run --gpu 0

# 3. full 4-GPU DDP training
cd ablation_sota
bash scripts/run_one.sh swinir
bash scripts/run_all.sh   # all baselines sequentially

# 4. evaluate + aggregate
python evaluate.py --model swinir
python aggregate.py > results.md
```
