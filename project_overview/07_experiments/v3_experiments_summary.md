# GoodHSI v3 实验结果汇总

> 数据来源：`code1/GoodHSI_v3/experiments/`
> 版本：v3 (TriHSIDual + 3D ClsEncoder + FiLM)
> 涵盖：5 个核心实验（2D 双模式 / 3D baseline / 3D+Deform / 3D+Deform+OffSig）

> 详细记录已收录在 `docs/03_GoodHSI_v3/experiment_log.md`，本文档仅做实验文件目录与速查表。

---

## 一、实验目录索引

```
GoodHSI_v3/experiments/
├── dual_shared/                    # Exp 1A: 2D shared adapter (早停 ep5)
├── dual_indep/                     # Exp 1B: 2D independent adapter (早停 ep5)
├── dual_3d_shared_bs16_run1_old/   # Exp 2 前置归档 (bs=4, 不收敛)
├── dual_3d_shared/                 # Exp 2 ⭐ 主 baseline (3D bs=16, ep25)
├── dual_3d_deform_p128/            # Exp 3: 3D+Deformable (失败, ep6)
└── dual_3d_deform_A_p128/          # Exp 4: 3D+Deformable+OffsetSig (修复, ep25)
```

每个目录包含 `history.json`（完整训练曲线 + per-class F1）。
日志文件 `dual_*.log` 与目录同级存放。

---

## 二、最终对比表

| 实验 | 架构 | patch | bs | epoch | F1 | PSNR (dB) | SAM (°) | smile | keystone | 备注 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Exp 1A | 2D shared | 64 | 4 | 5/20 | 0.394 | 30.44 | — | — | — | 早停归档 |
| Exp 1B | 2D indep | 64 | 4 | 5/20 | 0.426 | 31.39 | — | — | — | 早停归档 |
| **Exp 2** ⭐ | **3D baseline** | **64** | **16** | **25** | **0.658** | **33.22** | **4.90** | **0.37** | **0.35** | **主 baseline** |
| Exp 3 | 3D + Deform | 128 | 8 | 6 | 0.399 | 29.07 | 7.05 | 0.14 | 0.00 | 早停, 设计陷阱 |
| Exp 4 | 3D + Deform + OffSig | 128 | 8 | 25 | 0.545 | 30.21 | 5.63 | 0.25 | 0.20 | A 方案修复 |

---

## 三、Exp 2 主 baseline 完整曲线

**配置**（`dual_3d_shared/history.json` 头部）：
- `data`: ntire (200 samples / 40 val), patch=64
- `model`: c_anchor=64, encoder_blocks=[2,4], bottleneck_blocks=4, n_heads=8
- `cls`: `share_adapter=True`, `use_3d_cls=True`, `spec_kernel_stem=5`
- `train`: epochs=25, lr=2e-3, batch_size=16, AdamW + cosine, world_size=4
- `loss`: lam_rec=1.0, lam_sam=0.1, lam_cls=0.3, cls_pos_weight=4.0
- 总参数：**9.29 M** | 训练耗时：**2320 s (≈ 38.7 min)**

**Per-epoch 关键指标**：

| Ep | total | rec | sam | cls | val_F1 | PSNR | SAM° |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.335 | 0.042 | 0.234 | 0.899 | 0.282 | 29.21 | 7.85 |
| 5 | 0.238 | 0.029 | 0.119 | 0.657 | 0.520 | 31.55 | 5.59 |
| 10 | 0.202 | 0.027 | 0.111 | 0.547 | 0.579 | 32.60 | 5.16 |
| 15 | 0.184 | 0.026 | 0.108 | 0.493 | 0.629 | 32.67 | 5.08 |
| 20 | 0.174 | 0.026 | 0.106 | 0.458 | 0.644 | 33.19 | 4.97 |
| **25** | **0.168** | **0.026** | **0.104** | **0.439** | **0.658** | **33.22** | **4.90** |

**Final per-class F1**（13 类，按 F1 降序）：

| 类别 | F1 | 类别 | F1 |
|---|---:|---|---:|
| poisson_noise | **0.956** | spectral_smooth | 0.726 |
| band_dropout | 0.957 | impulse_noise | 0.888 |
| stripe_noise | 0.895 | dead_pixels | 0.726 |
| gaussian_noise | 0.834 | gaussian_blur | 0.610 |
| illumination | 0.636 | downscale | 0.544 |
| smile | **0.373** | keystone | **0.346** |
| **clean** | **0.000** | (训练集 cascade ≥ 1, 永远无正样本) | |

**12 有效类宏平均 F1 = 0.713**（去掉 clean 占位类）

---

## 四、关键技术 take-away（详见 experiment_log.md）

1. **3D ClsEncoder 必须吃原始 x**（不走 adapter）—— adapter 的 softmax 加权抹除光谱细节
2. **FiLM 注入方向严格单向** —— cls 多尺度特征调制 backbone decoder，不接收反向反馈
3. **Clean 类天花板** —— 训练时 cascade ≥ 1，clean 永无正样本，macro F1 上限 = 12/13 ≈ 0.92
4. **Deformable Conv 陷阱** —— 把 smile/keystone 对齐掉，破坏分类信号；修复方法是把 offset tensor 本身作为分类特征
5. **大 batch 起跑慢但终点高** —— bs=16 ep1 F1=0.28 vs bs=4 ep1 F1=0.43，最终 bs=16 远超

---

## 五、未解决问题（详见 §experiment_log.md §下一步方向）

1. **smile / keystone 短板** ≤ 0.4，已在 cls_benchmark 反复验证为各架构上限
2. **Mask clean 类**（从 BCE/eval 去掉）立即可让 macro F1 +0.05
3. **OffsetSignatureHead 全局 pool 抹平了空间结构**，可考虑 4-象限 pool 保留径向模式
4. **大 patch 下 3D + Deformable 综合代价**未被收益抵消，需要在 patch=64 上重新验证 A 方案
