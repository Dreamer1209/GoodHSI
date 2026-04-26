# GoodHSI v1 实验结果汇总

> 数据来源：`code1/GoodHSI/experiments/`
> 版本：v1 (DPP / NRG 框架)
> 涵盖：4 组消融实验 + 1 组主训练 + 1 组隔离 NRG 验证

`code1/GoodHSI/experiments/` 目录下没有原始 Markdown 总结，本文档基于 `metrics.csv` / `args.json` / `*.log` 提取并汇总。

---

## 一、实验目录索引

```
GoodHSI/experiments/
├── nrg_v1/                         # 主训练（被中途叫停, ep 13）
│   ├── checkpoints/
│   ├── config.yaml
│   └── logs/
├── ablation_noise_head/            # NoiseHead V1 BCE vs V2 Regression 对比
│   ├── bce/                        # 30 epoch
│   └── regression/                 # 30 epoch
├── ablation_arch_sweep/            # 架构消融 (4 变体, 各 2 epoch)
│   ├── A_baseline / B_posdyn / C_specstats / D_combo
├── ablation_v2_alpha_sweep/        # V2 IAW-L1 α sweep (4 值, 各 30 epoch)
│   ├── alpha1 / alpha2 / alpha4 / alpha8
└── nrg_isolated/                   # NRG 隔离训练 (15 epoch, 收敛性验证)
```

---

## 二、`nrg_v1` 主训练（被中途叫停）

**配置**（`experiments/nrg_v1/config.yaml`）：
- 8×GPU DDP (`torchrun --nproc_per_node=8`)
- 数据：5 个数据集（vis: ntire+tokyotech+harvard / visnir: hytexila+libhsi）
- 退化：12 个算子，cascade 1-3，patch 256×256
- batch=2 per GPU, grad_accum=4 → 全局 batch 64
- backbone: SS-UNet (encoder=[2,3], bottleneck=4, dims=[96,192,384])
- NRG: n_ops=12, p_clean=0.05, p_uncond=0.2
- 训练目标：100 epoch, AdamW lr=1e-4, cosine, warmup=5
- NRG progressive: epoch 10→30，alpha 1.0→0.0（exact noise → estimated noise）

**训练记录**（`progress_2026-04-17.md` 详细记录）：
- 启动 2026-04-17 14:07，~12 min/epoch，预计 19 h
- 截至 epoch 13，F1 仅 0.389 → 怀疑 NoiseHead 设计有问题，**暂停训练**
- checkpoint 保留：`experiments/nrg_v1/checkpoint_epoch_13.pt`

| Epoch | L_recon | L_sam | L_noise | val PSNR(rand_t) | F1 | val PSNR(t=0) | SAM(t=0) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.039 | 0.187 | 0.953 | — | — | — | — |
| 5 | 0.026 | 0.153 | 0.841 | 32.00 | 0.362 | 28.09 | 15.47° |
| 8 | 0.025 | 0.111 | 0.832 | — | — | — | — |
| 12 | — | — | — | — | **0.389** | — | — |

**问题**：L_noise 持续上升、F1 上不去 → 决定拆出 NoiseHead 做独立消融。

---

## 三、`ablation_noise_head` — V1 BCE vs V2 Regression（关键对照）

**目的**：在 4 路径合成数据集（clean/pure-known/mixed/pure-OOD）上独立验证 NoiseHead 设计。

| 变体 | epoch 30 train_loss | val_loss | F1_macro | F1_micro | OOD-AUC | F1_known | F1_mixed |
|---|---|---|---|---|---|---|---|
| **bce (V1)** | 0.356 | 0.291 | **0.695** | 0.700 | 0.821 | **0.786** | 0.594 |
| **regression (V2)** | 0.065 | 0.052 | 0.000 | 0.000 | **0.935** | 0.000 | 0.000 |

> ⚠️ V2 F1=0 是 metric 假象：默认阈值 0.5 不适用于回归输出。修正后用 **F1_best**（扫 10 阈值）+ **AP**（无阈值）评估，详见 §四。

**关键观察**：
- V1 BCE F1=0.695（POC 最佳 0.71，ablation 隔离 0.86）证明 NoiseHead 架构本身没问题
- V2 Regression 在 OOD-AUC 上 +0.11，证明"residual 维"对 OOD 探测有效

---

## 四、`ablation_v2_alpha_sweep` — IAW-L1 正样本权重消融

**配置**：V2 regression, 200 样本, 30 epoch, 4 路并行 × 每路 2 GPU

| α | train_loss | val_loss | F1@0.05 | **F1_best** | **AP** | **OOD-AUC** | MAE |
|---|---|---|---|---|---|---|---|
| 1 | 0.07 | 0.06 | 0.00 | 0.00 | 0.17 | 0.75 | 0.064 |
| 2 | 0.12 | 0.10 | 0.00 | 0.00 | 0.08 | **0.94** | 0.051 |
| 4 | 0.22 | 0.18 | 0.18 | 0.19 | 0.25 | 0.90 | 0.053 |
| **8** | 0.31 | 0.26 | **0.41** | **0.48** | **0.49** | 0.79 | 0.078 |

**核心结论**（详见 `01_GoodHSI_v1/v2_regression_ablation_2026-04-17.md`）：
1. **正样本加权是必要的** — α=1 朴素 L1 完全学不到 multi-label 检测（最优策略 = 全预测 0）
2. **检测 vs OOD 的 trade-off** — α 越大，AP 越高但 OOD-AUC 下降（α=4 是甜点）
3. **per-op 阈值差异巨大** — smile=0.07 vs downscale=0.49 → 全局阈值低估了模型能力

---

## 五、`ablation_arch_sweep` — 架构组件消融（早停, 各 2 epoch）

**目的**：测试 PosDyn / SpecStats / Combo 三个新组件对 V1 BCE 的提升。

| 变体 | epoch 2 train_loss | val_loss | F1_macro | F1_micro | OOD-AUC | F1_known | F1_mixed |
|---|---|---|---|---|---|---|---|
| A_baseline | 0.572 | 0.431 | 0.461 | 0.456 | 0.862 | 0.563 | 0.422 |
| B_posdyn | 0.364 | 0.443 | 0.446 | 0.504 | 0.854 | 0.573 | 0.426 |
| C_specstats | 0.513 | 0.377 | 0.565 | 0.527 | 0.865 | 0.628 | 0.536 |
| **D_combo** | **0.320** | **0.387** | 0.551 | **0.575** | 0.861 | **0.643** | 0.532 |

> ⚠️ 仅训练 2 epoch（被打断），结果只能作为初步指示。
> SpecStats（光谱统计 branch）和 Combo（PosDyn+SpecStats）领先明显。

---

## 六、`nrg_isolated` — NRG 隔离训练（最终验证）

**目的**：把 NRG（NoiseSpatialEncoder + Classifier）单独拉出来训练，确认其在不被 backbone 任务"分心"时能达到的上限。

**配置**：
- 8 GPU DDP, 100 张 ntire 图 → 5600 patch / 1120 val patch
- 模型参数 1.548 M（仅 NRG 部分）
- 15 epoch，总耗时 181.8s

**收敛轨迹**：

| Epoch | L_noise | train_F1 | **val_F1** | 最强 3 类 | 最弱 3 类 |
|---:|---:|---:|---:|---|---|
| 1 | 0.815 | 0.380 | 0.461 | impulse 0.84, band_dropout 0.68 | smile 0.23, clean 0.00 |
| 5 | 0.616 | 0.526 | 0.548 | impulse 0.92, poisson 0.75 | spectral_smooth 0.37, clean 0.00 |
| 10 | 0.549 | 0.573 | 0.587 | impulse 0.94, poisson 0.88 | spectral_smooth 0.33, clean 0.00 |
| **15** | **0.510** | **0.594** | **0.603** | impulse 0.93, poisson 0.88 | keystone 0.47, spectral 0.38, clean 0.00 |

**结论**：
- NRG 在 15 epoch 内达到 **F1 = 0.603**，证明架构没有根本缺陷
- 核心瓶颈一致与全项目结论：keystone / spectral_smooth / smile 是短板
- **接力到 v2/v3** 时这个能力被进一步提升到 0.658（v3 Exp 2）

---

## 七、关键 take-away

1. **NoiseHead V1 BCE 架构没问题**（POC 0.71, ablation 0.70, isolated 0.60+），主训练 F1=0.39 的瓶颈在 backbone 集成（z_n 注入污染了主任务，详见 `06_memory_backup/goodhsi_shallow_cls_deep_denoise.md`）
2. **V2 Regression 不是替代而是互补** — 它带来了 MAE / OOD-AUC 两个 V1 没有的能力
3. **smile / keystone / spectral_smooth / clean 是反复出现的硬骨头**，从 v1 的 nrg_isolated 一直到 v3、cls_benchmark 都是
4. **数据生成参数本身需要重新设计** — `smile_shift_pixels=[0.0, 1.0]` 让 p_true 太接近负样本噪声地板（详见 v2_regression_ablation §4）

---

## 八、相关文档交叉引用

- 主训练详情：`docs/01_GoodHSI_v1/progress_2026-04-17.md`
- V2 回归消融：`docs/01_GoodHSI_v1/v2_regression_ablation_2026-04-17.md`
- NoiseHead 演进史：`docs/01_GoodHSI_v1/noise_classification_evolution.md`
- 架构方法论：`docs/01_GoodHSI_v1/method_overview.md`
