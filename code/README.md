# DPP v2 (Dense Physical Prompting)

**连续退化建模 + SS-DiT + 噪声类型头 | Continuous Degradation Modeling for HSI Quality Assessment**

---

## 核心思想

借鉴 OT-CFM 连续路径监督，将 DPP 从单点退化建模推广为**连续退化谱建模**。

模型在特征空间中学习"给定退化程度 t 时，离干净图像的修正量"，推理时 `||corr_pred||` 直接作为退化分数。

## 架构总览

```
输入 HSI [B, C_in, H, W]    (C_in 可变: 16~204 波段, 350~1100nm)
       ↓
┌──────────────────────────────┐
│  SpectralAdapter (t-agnostic)│  CWPE + CrossAttention
│  C_in → 256                  │  非均匀锚点 (vis 60% + NIR 40%)
└──────────────────────────────┘
       ↓  [B, 256, H, W]
┌──────────────────────────────┐
│  SS-DiT Backbone (4× Block) │  ← t_emb 通过 AdaLN-Zero 注入
│  ┌──────────────────────┐    │
│  │ ① Window Spatial Attn│    │  Swin 风格, 检测空间退化
│  │ ② Channel Spec Attn  │    │  Restormer 风格, 检测光谱退化
│  │ ③ Gated FFN          │    │  SimpleGate (NAFNet)
│  │ + AdaLN-Zero(t)      │    │  DiT 风格时间条件
│  └──────────────────────┘    │
└──────────────────────────────┘
       ↓  [B, 256, H, W]
  ┌────┴────┬──────────┐
  ▼         ▼          ▼
G_space   G_spec   NoiseHead
[B,256,   [B,256,   [B,11]
 H,W]      H,W]
  └────┬────┘
 corr_pred = g_space + g_spec
       ↓
  SpectralDecoder (可选, 反向交叉注意力)
  [B, 256, H, W] → [B, C_in, H, W]
```

## 目录结构

```
code/
├── configs/
│   └── default.yaml              # 全局配置
├── models/
│   ├── ssdit.py                  # ⭐ SS-DiT 骨干 (Window SA + Channel SA + AdaLN-Zero)
│   ├── spectral_adapter.py       # CWPE 交叉注意力编码器 (C_in → 256)
│   ├── spectral_decoder.py       # 反向交叉注意力解码器 (256 → C_in)
│   ├── cwpe.py                   # 连续波长位置编码 (350-1100nm)
│   ├── timestep_embed.py         # 正弦时间步编码 + MLP
│   ├── noise_head.py             # 11 种退化类型预测头
│   ├── flow_matching.py          # 连续退化路径调度器
│   ├── heads.py                  # 双轨预测头 (G_space / G_spec)
│   ├── dpp_model.py              # DPP v2 完整模型组装
│   └── backbone.py               # (旧) PIE 骨干
├── data/
│   ├── degradations.py           # 11 种退化算子 + 随机级联
│   └── dataset.py                # HSIPatchDataset + DualBandDataset
├── losses/
│   └── equivariant_loss.py       # (旧) v1 等变 Loss
├── utils/
│   ├── metrics.py                # SRCC, PLCC, SAM 评估指标
│   └── visualization.py          # 热力图 / 训练曲线
├── train_v2.py                   # ⭐ v2 训练入口 (DDP 多卡, 损失预热)
├── train.py                      # (旧) v1 训练入口
├── test.py                       # 推理与评估
└── README.md                     # 本文件
```

## 环境

```bash
conda activate /hpc2hdd/home/ywen196/anaconda3/envs/spectral
```

依赖: PyTorch >= 2.0, einops, numpy, pyyaml

## 数据集 (5 个)

| 组 | 数据集 | 波段 | 波长范围 | 分辨率 | 文件数 |
|:--|:--|:--|:--|:--|:--|
| **vis** | NTIRE | 31 | 400-700nm | 10nm | 949 |
| **vis** | Tokyo Tech | 31 | 420-720nm | 10nm | 35 |
| **vis** | Harvard | 31 | 420-720nm | 10nm | 77 |
| **visnir** | HyTexiLa | 186 | 405-996nm | 3.2nm | 112 |
| **visnir** | LibHSI | 204 | 397-1004nm | 3.0nm | 513 |

数据路径: `../data/cleaned/{dataset}/`

## 训练

### 单卡

```bash
# 默认训练 (损失预热自动调度)
python code/train_v2.py --gpu 0

# 自定义预热区间
python code/train_v2.py --gpu 0 --noise_warmup 0.15 0.25 --ortho_warmup 0.35 0.45
```

### 多卡 (DDP)

```bash
# 4 卡
torchrun --nproc_per_node=4 code/train_v2.py

# 指定 GPU
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 code/train_v2.py

# 2 卡 + 恢复训练
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 code/train_v2.py \
    --resume experiments/checkpoints/best_model.pth
```

### Dry-run

```bash
python code/train_v2.py --dry_run --gpu -1
```

### 常用参数

```bash
python code/train_v2.py --gpu 0 --epochs 100 --lr 5e-5

# 自定义预热区间 (epoch 比例)
python code/train_v2.py --gpu 0 --noise_warmup 0.1 0.2 --ortho_warmup 0.3 0.4
```

### SLURM 提交示例

```bash
#!/bin/bash
#SBATCH --job-name=dpp_v2
#SBATCH --gres=gpu:4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8

srun torchrun --nproc_per_node=4 code/train_v2.py
```

## 推理

```python
import torch
from models.dpp_model import DPPModel

model = DPPModel.from_config(config)
model.load_state_dict(torch.load("best_model.pth")["model_state_dict"])
model.eval()

with torch.no_grad():
    # 质量评估 (t=0)
    out = model(test_img, wavelengths, t=torch.zeros(B))
    quality_score = out["quality_score"]         # [B]   退化程度
    spatial_map   = out["spatial_heatmap"]       # [B,H,W] 空间热力图
    spectral_map  = out["spectral_heatmap"]      # [B,H,W] 光谱热力图
    noise_types   = torch.sigmoid(out["noise_logits"])  # [B,11]

    # 图像恢复 (可选)
    corr_img   = model.decode(out["corr_pred"], wavelengths)  # [B,C_in,H,W]
    clean_pred = test_img + corr_img
```

## 损失函数 (Loss Warmup)

```
L = L_main + α·w_noise·L_noise + β·w_ortho·L_ortho
```

其中 `w_noise` 和 `w_ortho` 是基于 epoch 的预热权重，从 0 线性增到 1：

| 损失 | 公式 | 预热区间 | 作用 |
|:--|:--|:--|:--|
| **L_main** | `MSE(corr_pred, feat_clean - feat_xt)` | 始终启用 | 特征空间修正量回归 |
| **L_noise** | `mask(t<0.5) × BCE(logits, y)` | epoch 20%~30% 渐入 | 11 种退化类型判别 |
| **L_ortho** | `mask(τ) × |cos(g_space, g_spec)|` | epoch 40%~50% 渐入 | 双轨解耦约束 |

**预热权重计算**:
```
w = 0                     当 epoch < start_ratio × total_epochs
w = 线性插值 [0, 1]       当 start_ratio ≤ epoch/total ≤ end_ratio
w = 1                     当 epoch ≥ end_ratio × total_epochs
```

**为什么用预热代替分阶段**:
- 一次训练完成，无需手动切换阶段和恢复 checkpoint
- 损失权重平滑过渡，避免阶段切换时的梯度突变
- 通过 `--noise_warmup` 和 `--ortho_warmup` 参数灵活调整预热节奏

## 模型参数量

```
DPPModel 总参数: 6.19M
  Adapter           21K    CWPE 交叉注意力
  TimeEmbed        132K    正弦编码 + MLP
  Backbone (SS-DiT) 5.41M  4× SSDiTBlock
  SpatialHead      476K    2D Conv 空间退化头
  SpectralHead      83K    1D Conv 光谱退化头
  NoiseHead         51K    MLP 退化类型分类
  Decoder           21K    反向交叉注意力
```

## 配置 (`configs/default.yaml`)

| 配置段 | 关键参数 | 说明 |
|:--|:--|:--|
| `model` | `c_anchor=256`, `wav_min/max=350/1100` | 锚点维度, 波长覆盖范围 |
| `model.backbone` | `n_blocks=4`, `n_heads=8`, `window_size=8` | SS-DiT 骨干 |
| `data.groups` | `vis` / `visnir` | 5 个数据集分两组 |
| `flow_matching` | `t_sampling=beta`, `beta_a=0.5` | t 偏向低值采样 |
| `training` | `alpha=1.0`, `beta=0.01` | 损失权重 |
| `training.loss_warmup` | `noise_start/end`, `ortho_start/end` | 预热区间 (epoch 比例) |

## 消融实验变量

| 消融项 | 配置 | 选项 |
|:--|:--|:--|
| SS-DiT 层数 | `backbone.n_blocks` | 2 / 4 / 6 |
| 窗口大小 | `backbone.window_size` | 4 / 8 / 16 |
| t 采样策略 | `flow_matching.t_sampling` | `beta` / `uniform` |
| L_noise 权重 | `training.alpha` | 0 / 0.1 / 1.0 |
| L_ortho 权重 | `training.beta` | 0 / 0.01 / 0.1 |
| L_noise 预热区间 | `training.loss_warmup.noise_*` | 0.1~0.2 / 0.2~0.3 / 0.3~0.4 |
| L_ortho 预热区间 | `training.loss_warmup.ortho_*` | 0.3~0.4 / 0.4~0.5 / 0.5~0.6 |
| 去掉 Channel SA | 代码修改 | 仅 Window SA |
| 去掉 Window SA | 代码修改 | 仅 Channel SA |

## 设计文档

详见 [`../docs/dpp_otcfm_noise_head_design.md`](../docs/dpp_otcfm_noise_head_design.md)
