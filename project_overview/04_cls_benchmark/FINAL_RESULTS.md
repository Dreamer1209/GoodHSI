# GoodHSI Cls Benchmark — Final Results (2026-04-24)

10 个网络、3 阶段对照（bench → tuned50 → retry），在 GoodHSI v3 的 **13 类退化多标签分类**任务上
（NTIRE 31 波段, patch=64, exclude_clean → 12 类宏平均 F1）。

对标 v3 自研基线 **Exp 2 (3D ClsEncoder)**: F1 = 0.658 (13 类含 clean) ≈ **0.713** (12 类).

---

## Best-of Ranking

| 排名 | 模型 | 最佳 run | F1 | 参数 | 说明 |
|---|---|---|---|---|---|
| 🥇 | **MambaHSI+** | `mambahsi_plus_tuned50` | **0.826** | 0.46 M | 2025 新架构，native + 调参 |
| 🥈 | **MambaHSI** | `mambahsi_tuned50` | **0.820** | 0.12 M | 性价比冠军 |
| 🥉 | **ResNet-50** | `resnet50_tuned50` | **0.779** | 23.6 M | 经典 CNN, adapter mode |
| 4 | TransNeXt-T | `transnext_t_tuned50` | 0.723 | 28.0 M | 从 0.065 崩塌救活 (+0.66) |
| 5 | ConvNeXt-V2-T | `convnextv2_t_tuned50` | 0.701 | 27.9 M | 从 0.067 崩塌救活 (+0.63) |
| 6 | Swin-V2-T | `swinv2_t_tuned50` | 0.697 | 27.7 M | |
| 7 | MANIQA | `maniqa_v2_lr1e5` | 0.696 | 135.8 M | 从 0.000 崩塌救活 (+0.70)，v2 lr=1e-5+pos_w=1 |
| 8 | HybridSN | `hybridsn_tuned50_native` | 0.690 | 0.42 M | Native > adapter (0.610) |
| 9 | LoDa | `loda_v3_lr1e3` | 0.498 | 118.3 M | 大 ViT 对多标签不敏感 |
| 10 | SpectralFormer | `spectralformer_tuned50` | 0.492 | 0.88 M | 架构限制，长训反而劣化 |

**两名超过 v3 baseline (0.713)**：MambaHSI+ (+0.11), MambaHSI (+0.11).

---

## 三阶段对比（每模型 3 run）

```
Legend:  bench = 20ep adapter lr=1e-3 pos_w=4 (初版)
         native = 20ep no-adapter (中间迭代)
         tuned50 = 50ep exclude_clean + 调参 lr/warmup/pos_w
         _v2/v3 = 针对性 retry

model           | bench  | native | tuned50 | retry best    | Δ
────────────────+────────+────────+─────────+───────────────+───────
mambahsi_plus   | 0.584  | 0.691  | 0.826   |               | +0.24
mambahsi        | 0.570  | 0.700  | 0.820   |               | +0.25
resnet50        | 0.570  | 0.564  | 0.779   |               | +0.21
transnext_t     | 0.065  | -      | 0.723   |               | +0.66
convnextv2_t    | 0.067  | 0.022  | 0.701   |               | +0.63
swinv2_t        | 0.490  | 0.05†  | 0.697   |               | +0.21
maniqa          | 0.000  | -      | 0.000   | v2 lr=1e-5:  0.696 | +0.70
hybridsn        | 0.582  | 0.559  | 0.610   | native tuned: 0.690 | +0.11
loda            | 0.450  | -      | 0.212   | v3 lr=1e-3:  0.498 | +0.05
spectralformer  | 0.404  | 0.482  | 0.492   |               | +0.09
```
† swinv2_t native 中途被 kill 掉（collided with RGB orchestrator）

---

## 关键结论

### 1. 架构层面

| 类别 | 代表 | F1 范围 | 特点 |
|---|---|---|---|
| **HSI-native Mamba** | MambaHSI/+ | 0.82-0.83 | 光谱+空间都强，参数最省 |
| **通用 CNN / Modern Transformer** | ResNet50 / ConvNeXt / TransNeXt / Swin | 0.70-0.78 | adapter 模式最佳 |
| **失真专用 IQA** | MANIQA | 0.70 | 需要极保守训练 (lr=1e-5 冻 ViT 思路) |
| **Graph Transformer HSI** | SpectralFormer | 0.49 | 光谱专精、空间弱，长训劣化 |
| **注入式 CNN+ViT** | LoDa | 0.50 | 不适合多标签分类任务 |

### 2. 超参教训

- **lr=1e-3 对 ConvNeXt/TransNeXt/MANIQA 太高**（会崩塌到全负预测）
  - 修复：lr → 1e-4 + warmup=5 + pos_weight 从 4→2
- **MANIQA 连 lr=1e-4 都崩**，需 lr=1e-5 + warmup=10 + pos_w=1（ViT 预训练权重娇贵）
- **LoDa 需要 lr=1e-3**（中间值 1e-4 反而最差）
- **pos_weight=2** 比默认 4 更稳
- **exclude_clean** 去掉占位类，宏平均立刻 +7.7%

### 3. CWPE Adapter 的"祸福"

| Adapter 作用 | 场景 |
|---|---|
| ✅ 让 RGB backbone 能吃变通道 HSI | ResNet/ConvNeXt/Swin/TransNeXt/IQA 必需 |
| ❌ softmax 加权抹除光谱细节 | HSI-native（Mamba/SpectralFormer）应绕过 |
| ⚖️ HybridSN 两头都试过 | native 版 0.690 > adapter 版 0.610 |

### 4. 类别难度（12 类平均，基于 top models）

```
易 ✅ (>0.90)  poisson, impulse, gaussian_noise, band_dropout(*native), blur, dead_pixels
中 🟡 (0.7-0.9) downscale, stripe, spectral_smooth(*native), illumination
难 🔴 (0.3-0.7) smile, keystone  ← 亚像素几何扭曲, v3 已确认是架构+数据信息瓶颈
```

**MambaHSI+ 把 smile 推到 0.52 / keystone 0.44** 是目前最好——3D 多向状态传播似乎对亚像素几何有帮助。
ResNet-50 和 MANIQA 在 smile/keystone 上也意外地有 0.62-0.70，证明纯 2D CNN 注意力也有效。

### 5. 是否达到 90% 目标？

**未达到**（最高 0.826）。90% 需要：
- smile/keystone 从 ~0.5 → 0.95 — 需要专门的亚像素错位建模（Deformable Conv3d + Offset signature，v3 也没做到 0.9）
- 更大数据、更多 scene 多样性（目前 200 patch 每 epoch，在 1-3 cascade 里学）
- 专门的光谱-空间解耦 decoder（这是 v3 Exp 2 的方向）

本 benchmark 已证明：**现成开源架构 + 调参**最高到 **0.83**。再往上需要架构创新。

---

## 文件位置

所有 27 个实验的 history.json + best.pth 保存在 `experiments/<exp_name>/`.

训练日志：`logs/<exp_name>.log`.

调参脚本：
- `scripts/run_tuned50.py` — 10 模型 50-epoch sweep, per-model lr
- `scripts/run_parallel.py` — 初版 4 GPU 并行
- `scripts/run_native.py` / `run_native_rgb.py` — native mode sweep
- `scripts/analyze_run.py` — 单实验诊断

重跑建议：
- **convnextv2_t / transnext_t / swinv2_t**: 再跑 100 epoch 可能再升 0.02
- **MANIQA**: 冻结 ViT 只训 head 可能能到 0.75
- **其他**: 已接近各自架构上限
