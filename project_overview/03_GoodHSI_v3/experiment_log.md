# GoodHSI v3 实验记录

> 版本: 2026-04-22
> 项目位置: `code1/GoodHSI_v3/`
> 环境: `/hpc2hdd/home/ywen196/anaconda3/envs/spectral/bin/python` (torch 2.4.0, torchvision 0.19.0)
> 硬件: 4× NVIDIA A800-SXM4-80GB

## 目标

在 v2 的基础上测试**方案 B**: 并行分类 encoder + 多尺度 FiLM 注入 backbone decoder，目标是
提升 13 类退化分类性能（特别是光谱类退化 spectral_smooth / smile / keystone / band_dropout），
同时不牺牲重建质量。

v3 **不含 IQA head**（训练阶段保持纯净）。

## 架构演进

```
输入 x (degraded HSI)
    │
    ├─► DualSpectralAdapter (from v2) → feat_main [B, 64, H, W]
    │         ↓
    │   SSUNetBackboneDual (encoder + bottleneck + decoder, FiLM-conditioned)
    │         ↓
    │   SpectralDecoder → reconstructed [B, C_in, H, W]
    │
    └─► Cls encoder (2D or 3D) → multi-scale features + cls_logits [B, 13]
              ↑ 多尺度特征通过 FiLM 注入到 backbone 的 bottleneck 和每一级 decoder
```

## 实验时间线

### Exp 1 — 2D cls encoder 双模式对比 (早停)
**配置**: 2D Conv on adapter feature, patch=64, bs=4 per-GPU × 2 GPU (global 16), lr=1e-3

| 变体 | epoch | F1 | PSNR | 备注 |
|---|---|---|---|---|
| dual_shared (共享 adapter) | 5/20 | 0.394 | 30.44 | 早停归档 |
| dual_indep (独立 adapter) | 5/20 | 0.426 | 31.39 | 早停归档 |

**结论**: 两种 adapter 配置差异不大。2D cls encoder 在 adapter 之后做分类, 光谱类退化
signature 已被 adapter 的 softmax 加权抹除, 是根本性的设计瓶颈。

### Exp 2 — 3D cls encoder on raw x (主 baseline)
**配置**: Conv3d consumes raw `[B, 1, C_in, H, W]`, 空间下采、光谱维保留, patch=64,
bs=16 per-GPU × 4 GPU (global 64), lr=2e-3, 25 epoch

**关键设计**: cls encoder 直接吃原始 HSI, 不走 adapter。

**Final**:
- F1 = **0.658** (best 0.658)
- PSNR = **33.22 dB** (best 33.22)
- SAM = 4.90°
- 参数量: 9.29M (cls encoder 2.4M, 3D Conv)

**Per-class Final**:

| class | F1 | 备注 |
|---|---|---|
| band_dropout | 0.96 | 3D 优势最显著 (2D 版几乎为 0) |
| poisson | 0.96 | |
| stripe | 0.90 | |
| impulse | 0.89 | |
| gaussian_noise | 0.83 | |
| spectral_smooth | 0.79 | 3D 解决的光谱低频退化 |
| dead_pixels | 0.73 | |
| illumination | 0.65 | |
| gaussian_blur | 0.61 | |
| downscale | 0.54 | |
| smile | **0.37** | 短板 |
| keystone | **0.35** | 短板 |
| clean | 0.00 | 训练集无正样本, 恒 0 |

**结论**:
- 3D cls encoder 大幅优于 2D 版本 (F1 +0.23, PSNR +2.8 dB)。
- 12 有效类均值 = 0.713。
- smile/keystone 是唯一的短板, 这是亚像素跨波段空间错位, 普通 3×3 Conv 空间感受野不足。

### Exp 3 — 3D + Deformable Conv3d (首次尝试, 失败)
**配置**: patch=128, bs=8, Deformable Conv3d 替换最深 block, 6 epoch 后停掉

**发现设计陷阱**: Deformable conv 的 offset 会把 smile/keystone 的错位**对齐**掉,
cls head 在 deformable 之后看到的是已对齐的特征, 自己把要检测的信号抹除了。

| class | 前 3D p64 baseline ep5 | Deform p128 ep5 | Δ |
|---|---|---|---|
| smile | 0.32 | 0.14 | **−0.18** |
| keystone | 0.30 | **0.00** | **−0.30** |

### Exp 4 — A 方案: 3D + Deformable + OffsetSignature (修复)
**配置**: patch=128, bs=8, lr=1.5e-3, 25 epoch

**核心修复**: 把 Deformable 的 offset tensor 本身作为分类线索 (late fusion)。
cls head 看两个信号:
1. GAP(deep_feat) — 主通路 (原本就有)
2. OffsetSignatureHead(offset_3d) — 从 offset 挖 smile/keystone signature
   - Conv3d(18 → 32, spec kernel 5) + GAP → [B, 32]
   - 加上 |offset| 的 per-channel mean + std 统计 → [B, 36]
   - → MLP → [B, 64]
3. Concat + cls MLP → logits [B, 13]

**Final**:
- F1 = **0.545** (best 0.547)
- PSNR = **30.21 dB** (best 30.39)
- SAM = 5.63°

**Per-class final vs baseline**:

| class | A-plan p128 | p64 baseline | Δ |
|---|---|---|---|
| smile | 0.25 | 0.37 | −0.12 |
| keystone | **0.20** | 0.35 | −0.15 |
| band_dropout | 0.98 | 0.96 | +0.02 |
| 其他 10 类 | 全线落后 | | 平均 −0.15 |

**关键发现**:
- A 方案**设计验证成功**: keystone 从前次的 0.00 解冻到 0.20, smile 从 0.14 → 0.25。
- **但 patch=128 + Deformable 的整体代价未被收益抵消**: 总 F1 0.545 vs p64 baseline 0.658。
- OffsetSignature 的 global mean/std pool 可能还丢失了 keystone 的径向空间结构。

## 最终对比表

| 实验 | F1 | PSNR | SAM° | smile | keystone | 备注 |
|---|---|---|---|---|---|---|
| 2D shared bs=4 (ep 5) | 0.394 | 30.44 | — | — | — | 早停 |
| 2D indep bs=4 (ep 5) | 0.426 | 31.39 | — | — | — | 早停 |
| **3D bs=16 (ep 25) ⭐** | **0.658** | **33.22** | 4.90 | 0.37 | 0.35 | 最佳 baseline |
| 3D+Deform p128 (ep 6) | 0.399 | 29.07 | 7.05 | 0.14 | 0.00 | 早停, smile/keystone 崩 |
| 3D+Deform+OffSig p128 (ep 25) | 0.545 | 30.21 | 5.63 | 0.25 | 0.20 | A 方案, 设计对但 p128 拖累 |

## 关键技术要点

1. **Conv3d cls encoder 必须吃原始 x** (不走 adapter): adapter 的 softmax 加权会抹除
   光谱维的精细结构, cls 之前不应该有信息压缩。

2. **FiLM 注入方向单向**: cls encoder 的多尺度特征 → 调制 backbone decoder,
   但 cls encoder 不接收 backbone 的反向反馈。避免分类-重建梯度冲突。

3. **Clean 类的天花板效应**: DEGRADATION_OPS 第 13 类是 clean, 训练时 cascade ≥ 1
   所以永远没正样本, F1 恒 0。macro F1 理论上限 = 12/13 ≈ 0.92。未来可考虑从 loss
   和 eval 中 mask 掉这一类。

4. **大 batch 起跑看起来差实际能追上**: bs=16 ep1 F1=0.28 vs bs=4 ep1 F1=0.43,
   但 bs=16 每 epoch 只有 1/4 的 optimizer step。到 ep 4-5 会追平, 最终远超 bs=4。

5. **Deformable conv 放在 cls 链路前的陷阱**: alignment 模块会抹除其要检测的
   signature。修复方法是把 alignment 的**参数** (offset tensor) 作为分类特征。

## 未解决问题 / 下一步方向

1. **在 p64 上验证 A 方案** (控制变量): 如果 keystone 能在 p64 + 3D + deformable + OffSig
   上涨到 0.45+, 就是全面胜利。
2. **OffsetSignatureHead 保留空间结构**: 当前 global pool 抹掉了 keystone 的径向
   (中心小边缘大) 模式, 可考虑 4-象限 pool 或把 offset 当 spatial map 喂下游。
3. **Mask clean 类**: 从 BCE loss 和 macro F1 eval 里去掉 clean, 立即 +0.05 上限。
4. **更大 patch 和更小 smile 偏移**: 当前 smile 偏移范围 [0, 1] 像素, 信号弱; 可考虑
   在 p=64 下把偏移范围加大到 [0, 3] 验证模型极限能力。

## 文件清单 (v3 自己的文件)

```
GoodHSI_v3/
├── models/
│   ├── __init__.py
│   ├── backbone_dual.py       # SSUNetBackbone + FiLM injection
│   ├── cls_encoder.py         # 2D cls encoder (from adapter feat)
│   ├── cls_encoder_3d.py      # 3D cls encoder (from raw x) + OffsetSignatureHead
│   ├── deform_conv3d.py       # DeformableConv3dBlock
│   ├── trihsi_dual.py         # 整体组装, 所有 flags 入口
│   └── [symlinks → v2]: spectral_adapter.py, spectral_decoder.py, ssdit.py, cwpe.py
├── data/  → 软链接到 v2/data
├── train_dual.py              # 训练脚本 (DDP, per-class F1 打印)
├── scripts/
│   ├── run_dual_exp.sh        # Exp 1: 2D 双模式
│   ├── run_3d_exp.sh          # Exp 2: 3D baseline
│   ├── run_3d_deform_exp.sh   # Exp 3: Deformable (设计有缺陷)
│   └── run_3d_deform_A_exp.sh # Exp 4: Deformable + OffsetSignature
├── experiments/
│   ├── dual_shared/ + dual_indep/         (Exp 1)
│   ├── dual_3d_shared/                    (Exp 2, 主 baseline)
│   ├── dual_3d_shared_bs4_run1_old.log    (Exp 2 前置归档)
│   ├── dual_3d_deform_p128/               (Exp 3)
│   └── dual_3d_deform_A_p128/             (Exp 4)
└── docs/experiment_log.md                 # 本文件
```
