# GoodHSI Classification Benchmark

用**当前最强的几个分类 / HSI / IQA 网络**在 GoodHSI v3 的 **13-类退化分类**任务上做对照实验。
复用 v3 的数据管线 (`HSIPatchDataset` + `CompositeDegradation`) 和评估口径 (per-class F1 + 宏平均)。

## 候选模型 (10 个)

### A. 通用 RGB Backbone
| 名字 | 年份 | 官方仓库 |
|---|---|---|
| `resnet50` | 2015 | torchvision |
| `convnextv2_t` | 2023 | [facebookresearch/ConvNeXt-V2](https://github.com/facebookresearch/ConvNeXt-V2) |
| `swinv2_t` | CVPR 2022 | timm (官方实现) |
| `transnext_t` | CVPR 2024 | [DaiShiResearch/TransNeXt](https://github.com/DaiShiResearch/TransNeXt) |

### B. HSI 专用
| 名字 | 年份 | 官方仓库 |
|---|---|---|
| `hybridsn` | GRSL 2020 | 按原论文复现 (Roy et al.) |
| `spectralformer` | TGRS 2022 | [danfenghong/IEEE_TGRS_SpectralFormer](https://github.com/danfenghong/IEEE_TGRS_SpectralFormer) |
| `mambahsi` | TGRS 2024 | [li-yapeng/MambaHSI](https://github.com/li-yapeng/MambaHSI) |
| `mambahsi_plus` | TGRS 2025 | [RockAilab/MambaHSI_Plus](https://github.com/RockAilab/MambaHSI_Plus) |

### C. IQA / 失真专用
| 名字 | 年份 | 官方仓库 |
|---|---|---|
| `maniqa` | CVPRW 2022 | [IIGROUP/MANIQA](https://github.com/IIGROUP/MANIQA) |
| `loda` | CVPR 2024 | [NeosXu/LoDa](https://github.com/NeosXu/LoDa) |

## 统一对照口径

**核心思路**: 所有网络前面接 v3 的 `DualSpectralAdapter (CWPE)`, 把 `[B, C_in(16~204), H, W]`
→ `[B, 64, H, W]`. 这保证每个 backbone 吃到相同的"已归一化通道"输入, 变量只是 backbone 本身.

- `via_adapter=True` (默认, 公平对照): 走共享 adapter
- `via_adapter=False` (实验性): 原生 HSI 模型直接吃 `[B, C_in, H, W]`

IQA 模型 (MANIQA/LoDa) 依赖 ImageNet 预训练的 ViT, 因此额外加一个 `HSIToImageStem`
(64 → 3 通道 + 双线性上采至 224×224) 让它们能接住.

## 目录结构

```
GoodHSI_cls_benchmark/
├── models/
│   ├── adapter.py          # 复用 v3 的 DualSpectralAdapter
│   ├── registry.py         # build_model(name, ...)
│   ├── baselines_rgb.py    # ResNet-50 / ConvNeXt-V2 / Swin-V2 / TransNeXt
│   ├── hsi_baselines.py    # HybridSN / SpectralFormer / MambaHSI / MambaHSI+
│   └── iqa_baselines.py    # MANIQA / LoDa
├── data/                   # symlink → ../GoodHSI_v3/data (HSIPatchDataset + degradations)
├── third_party/            # 官方仓库 (只读)
│   ├── ConvNeXt-V2/
│   ├── IEEE_TGRS_SpectralFormer/
│   ├── LoDa/
│   ├── MANIQA/
│   ├── MambaHSI/
│   ├── MambaHSI_Plus/
│   └── TransNeXt/
├── scripts/
│   ├── run_one.sh          # 跑单个模型
│   └── run_benchmark.sh    # 全量 sweep
├── train.py                # 统一训练入口
├── smoke_test.py           # 对每个模型跑一次 forward 验证
└── experiments/            # 输出 (history.json + best.pth)
```

## 使用

### 安装依赖

基础环境 (conda env `goodhsi`) 已有: torch 2.1.0+cu118, timm 0.9.7, einops, scipy.

MambaHSI / MambaHSI+ 额外需要:

```bash
# mamba-ssm 1.1.3 需要 transformers < 4.49 (老版本才有 GreedySearchDecoderOnlyOutput)
pip install --no-build-isolation --index-url https://pypi.org/simple/ \
    causal-conv1d==1.1.3.post1 mamba-ssm==1.1.3.post1
pip install "transformers<4.49"
```

本地 (goodhsi env) 已完成安装: `causal-conv1d==1.1.3.post1`, `mamba-ssm==1.1.3.post1`,
`transformers==4.48.3`.

## 当前状态 (smoke test 全通过)

```
✓  resnet50            23.61 M   RGB baseline
✓  convnextv2_t        27.94 M   RGB modern CNN
✓  swinv2_t            27.71 M   RGB Transformer
✓  transnext_t         27.95 M   RGB (CVPR 2024)
✓  hybridsn             1.08 M   HSI 3D+2D
✓  spectralformer       0.95 M   HSI Transformer (TGRS 2022)
✓  mambahsi             0.17 M   HSI Mamba (TGRS 2024)
✓  mambahsi_plus        0.51 M   HSI Mamba+ (TGRS 2025)
✓  maniqa             135.80 M   IQA (CVPRW 2022)
✓  loda               118.29 M   IQA (CVPR 2024)
```

ResNet-50 已跑通 1 epoch 端到端训练 (2240 train patches / 896 val, 160s, F1=0.089).

> MANIQA 首次运行会下载 `vit_base_patch8_224` 预训练权重 (~300 MB).
> LoDa 会下载 `vit_base_patch16_224` + `resnet50` 的 timm 预训练权重.

### 冒烟测试

跑一遍所有模型的 forward, 只检查接口与形状:

```bash
python smoke_test.py
python smoke_test.py --only resnet50,transnext_t       # 指定几个
```

### 三种并行模式 (根据显卡 / 模型数量选)

项目根 = `/hpc2hdd/home/ywen196/code1/GoodHSI_cls_benchmark/`.

#### Mode 1: 并行跑多个模型 (**推荐用于 benchmark sweep**)

每个模型独占 1 张 GPU, 最多 `N_GPU` 个同时跑. 适合 4×A800 同时推进 10 个模型.

```bash
cd /hpc2hdd/home/ywen196/code1/GoodHSI_cls_benchmark/

# 默认: 所有 4 张卡并行, 跑 stage1 (6 个模型, 约 3 轮)
GPUS=0,1,2,3 bash scripts/run_parallel.sh stage1 bench

# 全部 10 个模型 (约 3 轮)
GPUS=0,1,2,3 bash scripts/run_parallel.sh all bench

# 只用 2 张卡
GPUS=0,1 bash scripts/run_parallel.sh stage1 quick
```

每个模型独立日志: `logs/<exp_name>.log`. 结束时自动生成
`logs/summary_<suffix>.csv` (包含 best_F1, params, wallclock 对照).

#### Mode 2: 单模型 DDP 多卡 (适合跑 1 个大模型想加速)

把 4 张卡都喂给 1 个模型, 每 epoch 变短. 适合 MANIQA / LoDa 这类参数大的模型.

```bash
GPUS=0,1,2,3 bash scripts/run_ddp.sh maniqa ddp4
GPUS=0,1 bash scripts/run_ddp.sh transnext_t ddp2
```

#### Mode 3: 单模型单 GPU (默认, 最轻)

```bash
GPU=0 bash scripts/run_single.sh resnet50 run1
# 或
python train.py --model resnet50 --exp_name resnet50_run1
```

每个实验输出: `experiments/<exp_name>/history.json` + `best.pth`.

### 吞吐量对比 (10 个模型跑完的墙钟时间估算)

假设每个小模型 ≈ 4 min, 每个大模型 ≈ 15 min (20 epoch, 2240 patches):

| 方案 | 4×A800 | 配置 |
|---|---|---|
| 纯串行 (原 run_benchmark.sh) | 10×M min | 1 GPU, 1 模型 |
| **并行 4 路 (run_parallel.sh)** | **~ M×⌈10/4⌉ = 3M min** | 1 GPU × 4 模型 |
| 全 DDP (run_ddp.sh) + 串行 | ~ 10×M/3 min | 4 GPU × 1 模型 |

并行 4 路比纯串行**快 ~3.3×**, 且编排简单; DDP 需要 model 做 `find_unused_parameters`
等兼容性处理, 单 GPU 路径更稳.

### 看结果

```bash
# 看单个模型的 per-epoch 曲线
cat experiments/<exp_name>/history.json | python -m json.tool | less

# 看对照汇总
cat logs/summary_bench.csv | column -t -s ','
```

## 评估口径 (与 GoodHSI v3 对齐)

- **任务**: 13-类多标签分类 (degradation 类别数 = `N_DEGRADATION_OPS`)
- **损失**: `F.binary_cross_entropy_with_logits`, `pos_weight=4.0`
- **指标**: per-class F1 (阈值 0.5) + 宏平均 (v3 的 compute_f1 完全相同公式)
- **数据**: 默认 ntire (31 波段, `max_samples=200, val=40`)
- **超参**: `lr=1e-3, AdamW, CosineAnnealing, 20 epochs, batch_size=8, patch_size=64`

## 对标目标

GoodHSI v3 的 3D ClsEncoder baseline (Exp 2) 达到 F1 **0.658** / PSNR 33.22 dB. 本 benchmark
是**分类专项**对照, 无重建任务, 专看各种网络的**退化识别能力上限**.

Per-class F1 参考 (v3 Exp 2 最强项 → 短板):

```
band_dropout=0.96  poisson=0.96    stripe=0.90   impulse=0.89
gaussian_noise=0.83  spectral_smooth=0.79  dead_pixels=0.73
illumination=0.65   gaussian_blur=0.61   downscale=0.54
smile=0.37  keystone=0.35   clean=0.00  (训练无正样本)
```

Smile/Keystone 是主要 target —— 看哪个新 backbone 能把它打上去.
