---
name: GoodHSI Progressive Multi-Scale 分类方案
description: 2026-04-22 验证的 UNet 多尺度逐层 tap + inject 架构,4 种 fusion (A/B/C/D) 实验结果。重要发现:与 subspace3d 互补
type: project
originSessionId: a54bc868-e7dd-411e-b1a0-caa66433b045
---
# 核心架构

**动机**:UNet 本身就是多尺度的,不同尺度的特征天然对应不同噪声类型。每层 tap 特征 → 分类 logits + inject condition 回 t_emb → 逐层细化。

**实现**:[phase0_icvl.py](code1/GoodHSI/phase0_icvl.py) 的 `progressive_forward()` 和 `ScaleModule`。

```
adapter(C_in→64) → ScaleModule_0 → logits_0, z_0 (zero-init inject)
              ↓ t_emb += z_0
UNet input_proj (64→96) + stem
              ↓
enc_blocks[0] (96×H×W) → ScaleModule_1 → logits_1, z_1
              ↓ t_emb += z_1, downsample
enc_blocks[1] (192×H/2) → ScaleModule_2 → logits_2, z_2
              ↓ t_emb += z_2, downsample
bottleneck (384×H/4) → ScaleModule_3 → logits_3 (无 inject)
              ↓ decoder → corr_pred → recon

Final logits = fusion(logits_0..3)
```

**ScaleModule** ≈ 26K 参/层 × 4 层 ≈ 100K 总分类头参数。

**Zero-init 在 inject.weight**: 训练开始时 z_i=0,不干扰 backbone 去噪。

# 4 种 Fusion 方案

| Fusion | 公式 | Loss |
|:--|:--|:--|
| A | `sum(logits_i)` | `BCE(final, labels)` |
| B | `sum(logits_i) / L` | `BCE(final, labels)` |
| C | `LogSumExp(stacked) - log(L)` | `BCE(final, labels)` |
| D | 同 C | `BCE(final) + 0.3 · mean(per_layer positive_recall_loss)` |

`positive_recall_loss = -L_pos/n_pos + 0.1 · L_neg/n_neg`:只重罚 miss positive,轻罚 false positive。

# Phase 0 结果(ICVL, 30 ep, 50 train + 10 val)

```
═══════════════════════════════════════════════════════════════
Fusion                 PSNR     SSIM    SAM°    F1
───────────────────────────────────────────────────────────────
A  (sum)              26.251   0.8545  6.863  0.4102
B  (avg)              26.237   0.8546  6.819  0.3427
C  (LSE)              26.122   0.8492  6.880  0.3350
D  (LSE+aux)          25.983   0.8458  6.706  0.4517 ⭐
───────────────────────────────────────────────────────────────
subspace3d (ref)      26.099   0.8499  6.873  0.4376
baseline              25.859   0.8448  6.905    —
═══════════════════════════════════════════════════════════════
```

**关键观察**:
1. **A (简单 sum) 意外最佳 PSNR 26.25**,比我之前预言的"梯度分散会坏事"要好得多 —— Zero-init injector + GroupNorm 已经自动稳住幅值
2. **D (LSE+aux) 最高 F1 0.452**,也是唯一让 smile 突破 0 → 0.24 的方案
3. B/C 表现一般,LSE 可能需要更长训练才能 converge 到层特化

# ⭐ 最重磅发现:**Progressive 和 Subspace3d 互补**

Per-op F1 显示两种方法的 **inductive bias 正好互补**:

```
类型                    subspace3d   progA   progD   谁赢
─────────────────────────────────────────────────────────
【空间类】Progressive 压制
gaussian_blur             0.000    0.667   0.595   Prog 🎯
downscale                 0.000    0.789   0.766   Prog 🎯
dead_pixels               0.296    0.850   0.789   Prog 🎯
impulse_noise             0.733    0.966   1.000   Prog 🎯
gaussian_noise            0.818    0.762   0.833   ≈
poisson_noise             0.889    0.889   0.800   ≈

【光谱类】Subspace 压制
band_dropout              0.970    0.000   0.000   Sub ❗
spectral_smooth           0.800    0.000   0.000   Sub ❗
stripe_noise              0.444    0.000   0.286   Sub
illumination              0.300    0.000   0.111   Sub

【硬核】
smile                     0.000    0.000   0.240   D 小突破
keystone                  0.000    0.000   0.000   全失败
```

**物理直觉**:
- Subspace = HSI **光谱低秩**先验 → 捕获秩改变/光谱失真
- Progressive UNet = **空间多尺度感受野** → 捕获空间频率结构

# Phase 1 推荐:**组合这两种方法**

直接融合方案:**subspace3d + progressive_ms 的 logits 双路融合**。

两种实现路径:
1. **简单加和**: `final_logits = subspace_logits + progressive_logits` → BCE
   - 低成本,可直接跑
2. **Gated fusion**: 学习一个 gate 决定各类用哪一路
   - 更灵活,接近 SOTA-级别实现

**预期 F1 上限** ≈ 0.55-0.60(取两者 max):
- 空间 6 类 ~0.7-0.9 (from progressive)
- 光谱 4 类 ~0.6-0.9 (from subspace)
- smile/keystone 仍然难(但 D 已开始有信号)

# How to apply(下次接续)

1. **所有 Phase 0 progressive 结果**: `experiments/phase0/progressive_{A,B,C,D}/phase0_progressive_ms.json`
2. **Checkpoint**: `phase0_progressive_ms_ckpt.pt` in same dirs
3. **下一步实验**:
   - [P1.1] **Combined Head**:subspace3d + progressive_D 的双路 logits 融合,看能否到 F1=0.55+
   - [P1.2] **Extend D 训练**到 50 ep,看 smile 是否继续提升
   - [P1.3] 多 seed 方差测试
4. **未动的代码**: [phase0_icvl.py](code1/GoodHSI/phase0_icvl.py) 已完备实现 progressive_ms;若要加 combined,需要新变体
