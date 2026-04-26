---
name: GoodHSI PPUG 快速验证 — 假设未通过
description: 2026-04-24 快速验证"物理参数化生成器 (PPUG) 能突破 smile/keystone F1 天花板"假设。4 模型 × 3 seeds × 20 ep @ 2000 patches，结论：PPUG 不优于朴素 baseline CNN；诊断出三个真正的设计瓶颈 + 推荐的下一步方向。
type: project
---

# 背景

来源：文档 `GoodHSI_cls_benchmark/docs/PROBLEM_AND_SOLUTIONS.md` §4.5 的 AbS 方向。
用户假设：**12 类各自的可微物理算子 G_k**（smile/keystone 用 `F.grid_sample`），通过 `logit_k = -MSE(G_k(x̂), y)` 做 AbS 分类，能破 smile F1 ≤ 0.52 / keystone ≤ 0.38 的现有天花板。

# 实验设置（rapid_validation/）

- 位置：`/hpc2hdd/home/ywen196/code1/GoodHSI_cls_benchmark/rapid_validation/`
- 数据：100 HSI × 20 patches = 2000 samples（1600 train / 400 val），cascade 1-3，完整 12 类
- 训练：20 epoch, AdamW lr=1e-3, batch=16, warmup+cosine
- 4 模型对照：baseline_cls / abs_residual / ppug_learned / ppug_physics
- 3 seeds × 4 configs = 12 runs，4 GPU 并行，总墙钟约 5 min
- 代码自洽：`physics_ops.py` 与 scipy 参考到 5 位小数一致，无 NaN，全部 seed 完成

# 结果（3 seeds 均值）

| 模型 | macro F1 | smile | keystone | blur |
|---|---|---|---|---|
| baseline_cls（朴素 CNN + GAP） | **0.520±0.008** | 0.309±0.015 | 0.239±0.009 | 0.557 |
| abs_residual（v4-like） | 0.516±0.010 | **0.313±0.017** | **0.246±0.020** | 0.534 |
| ppug_learned（12 CNN G_k） | 0.433±0.007 | 0.249±0.052 | 0.264±0.042 | 0.366 |
| **ppug_physics**（主实验） | 0.495±0.013 | 0.301±0.007 | 0.182±0.130 | 0.341 |
| ppug_physics + oracle x̂ | 0.480±0.028 | 0.29±0.01 | 0.30±0.01 | — |

- **H1**（smile ≥ 0.70）：FAIL（0.30）
- **H2**（物理 > 学习式 ≥ 0.15）：FAIL（sum = -0.03，物理反而略差）
- **H3**（macro 不崩）：PASS（-0.025）

# 诊断出的三个真正瓶颈（重要）

## 1. per-sample z-score 会淹没小信号（已修复）

初始实现：`logits = scale * (mse_mean - mse) / mse_std + bias`，std 跨类计算。
问题：gaussian_noise MSE ~ O(1)，smile ~ O(0.001)，噪声类方差主导 std，smile 的正确排序被稀释到 0。
**修复**：改为 **per-class BatchNorm(log1p(mse))**，每类用自己的跨 batch 统计归一化。
效果：ppug_physics macro 从 0.37 → 0.50。

## 2. param predictor 塌缩到人口均值（未修复，根本瓶颈）

诊断（训练好的 ppug_physics_s0）：

| 类 | 预测 μ±σ | 真值 μ±σ | per-sample 误差 |
|---|---|---|---|
| smile δ | **0.571 ± 0.021** | 0.541 ± **0.334** | 0.30 |
| keystone δ | 0.507 ± 0.019 | 0.471 ± 0.294 | 0.27 |
| blur σ | 2.706 ± 0.212 | 2.657 ± 1.221 | 1.14 |

预测器只学会了**人口均值**（预测 std ~0.02 vs 真值 std ~0.33）。
**根因**：`g = mean(deg_feat)` 做了 GAP，丢掉了估计 shift 所需的**空间信息**。没有空间信息就无法逐样本估计 sub-pixel shift，只能平均预测。
这个机制不改，PPUG 无法真正区分样本。

## 3. AbS 的 MSE 信号方向上是对的，只是幅度太小

| 类 | MSE(active) | MSE(inactive) | 比例 |
|---|---|---|---|
| smile | 0.00013 | 0.00091 | **7×** |
| keystone | 0.00016 | 0.00096 | **6×** |
| noise | 0.026 | 3.66 | 140× |

11/12 类 MSE 排序正确（active < inactive）。**概念上 AbS 是 work 的**，但 smile/keystone 的绝对差（~0.0008）太小，即使 per-class BN 也无法转化为足够的 logit 差异。

# 为什么假设失败（我的判断）

PPUG 要三个条件同时满足才能 work：
1. 去噪器给出 x̂ ≈ clean（让 G_k 从正确基底出发）
2. 预测器逐样本输出正确的 θ_k
3. MSE 归一化把小信号放大

**只有 (3) 成立**。(1) 近似恒等（x_hat RMSE(clean)=0.118 vs RMSE(y)=0.024）。(2) 塌缩均值。没有 (2)，逐样本区分就没了。

本质：要让 predictor 逐样本估计 sub-pixel shift，它本身就得是一个亚像素 shift 回归网络——而那个网络本身已经解决了大部分分类问题，物理算子反而变成累赘（尾巴摇狗）。

# 行动项（推荐下一步）

**不推荐做**：
- ❌ PPUG as-designed（3 seeds + oracle 都验证了，不 work）
- ❌ 纯学习式 grouped-conv generators（最差，macro 0.43）

**推荐优先级**：
1. **跨波段差分输入 `Δ_λ y = y[:, λ+1] - y[:, λ]`**：smile/keystone 的定义就是"波长依赖的空间位移"，Δ_λ y 直接暴露其签名，不需要 AbS 框架。成本极低。
2. **CoordConv + Fourier feature**：打破 CNN 平移等变性，让架构对亚像素敏感。
3. **专用亚像素 shift 回归头**：小网络直接回归 `(δ̂_smile, δ̂_keystone)`，用数据 pipeline 里已有的 ground-truth δ 做强监督。作为辅助特征送进标准分类器。
4. **Diffusion Classifier**：理论上优雅，但工程代价大、未证 HSI 领域可行性，不优先。

# 产出物位置

- 代码：`/hpc2hdd/home/ywen196/code1/GoodHSI_cls_benchmark/rapid_validation/code/`
  - `data.py`(200)、`models.py`(341)、`physics_ops.py`(173)、`train.py`(302)、`run_all.py`、`analyze.py`、`diagnose.py`、`smoke_test.py`
- 实验结果：`rapid_validation/experiments/{config}_s{seed}/history.json`
- 汇总表：`rapid_validation/experiments/summary.csv`
- 数据缓存：`cache_samples.npz`（2000×31×64×64, cascade 1-3）, `cache_cascade1.npz`
- 最终报告：`rapid_validation/RESULTS.md`

# How to apply

下次关心 smile/keystone 或 AbS 时：
- **不要再试 PPUG 变体**。此次实验已经在 oracle 条件下证伪。
- 如果想继续 AbS 方向，**先解决 predictor 塌缩问题**——需要 spatially-aware（非 GAP-pooled）的参数预测器，本质上是一个 sub-pixel 回归网络。
- 如果想绕开 AbS，**跨波段差分输入**是成本最低、物理上最直接的方向。
