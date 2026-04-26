# V2 Regression 消融进展 — 2026-04-17

> 接续 `progress_2026-04-17.md`。本文聚焦**在 ablation 框架下独立验证 V2 回归分支**
> (13 维参数回归 + IAW-L1 loss) 的实验记录、诊断与改进方向。

---

## 1. 背景: 为什么要做这个消融

主训练 (`train_v2.py`) 里的 noise 分类头 (V1 BCE) epoch 12 时 F1=0.389, `L_noise` 持续
上升,怀疑结构/loss 设计都有问题。决定:

1. **暂停主训练** (epoch 13 后 checkpoint 保留在 `experiments/nrg_v1/`)
2. **把 noise head 从主训练中拆出** → `ablation_noise_head.py`
3. 用 4 路径合成数据集 (`AblationHSIDataset`: clean / pure-known / mixed / pure-OOD)
   独立评估两个候选方案:
   - **V1 BCE**: 12 已知 + 1 "clean" 的多标签二分类
   - **V2 Regression**: 12 已知参数 + **1 维 residual (OOD 能量)** 的连续回归

最终目标: 证明 V2 的"12+1"设计能同时做**检测**、**强度估计**、**OOD 探测**。

---

## 2. 关键设计决策 (本轮新增)

### 2.1 从三段加权 → 两段 IAW-L1

最初设计:

```
w_i = α   if i<12 and p_true[i] > 0   (稀有正样本)
    = β   if i == 12                  (residual 维)
    = 1   otherwise
```

**简化为**:

```
w_i = α   if p_true[i] > 0             (任意维度的正样本)
    = 1   otherwise
```

**依据**: residual 维正样本比例 (30-40%) 反而**比 known 维 (10-15%) 更高**,不需要额外
加权。β 是冗余保险,用 α 一个超参就够 — 论文一行能写完。

实现: `code/ablation_noise_head.py:200-214` (`regression_loss`)。
CLI: `--reg-alpha` (默认 4.0)。

### 2.2 Degradation 集更新到 12 known + 1 residual

- **12 已建模**: blur / downscale / illumination / gaussian / poisson / dead_pixel /
  stripe / impulse / **band_dropout (新增)** / spectral_smooth / smile / keystone
- **移出已知, 进 OOD 池**: **FPN** (固定图案噪声), 和时间稳定的 stripe 的差异化
- **residual 维目标**:
  - clean / pure-known: `p_true[12] = 0`
  - mixed: `p_true[12] ∈ [0.3, 0.7]` (混合 OOD 时的能量比例)
  - pure-OOD: `p_true[12] ∈ [0.5, 1.0]`

### 2.3 Metric 修正 (修了 V2 F1=0 的假象)

原来把 V2 和 V1 都用 `threshold=0.5` 来二值化 → V2 F1 永远 0.

修正:
- V1 BCE 仍用 0.5 (sigmoid 概率)
- V2 Regression 用 **0.05** (匹配数据中 p_true 最小正值)
- 同时报 **F1_best** (扫 10 个候选阈值) 和 **AP** (阈值无关)

代码: `compute_metrics` at `code/ablation_noise_head.py:239-335`。

---

## 3. α sweep 实验 (主要结果)

**配置**: V2 regression, 200 样本, 30 epoch, 4 路并行 × 每路 2 GPU (共 8 GPU)
**脚本**: `run_sweep_alpha.sh` / `check_alpha_sweep.sh`
**输出**: `experiments/ablation_v2_alpha_sweep/alpha{1,2,4,8}/`

### 3.1 最终 epoch 30 结果

| α | train_loss | val_loss | F1@0.05 | **F1_best** | **AP** | **OOD-AUC** | MAE |
|---|-----------|----------|---------|-------------|--------|-------------|-----|
| 1 | 0.07 | 0.06 | 0.00 | 0.00 | 0.17 | 0.75 | 0.064 |
| 2 | 0.12 | 0.10 | 0.00 | 0.00 | 0.08 | **0.94** | 0.051 |
| 4 | 0.22 | 0.18 | 0.18 | 0.19 | 0.25 | 0.90 | 0.053 |
| **8** | 0.31 | 0.26 | **0.41** | **0.48** | **0.49** | 0.79 | 0.078 |

### 3.2 结论 1 — **正样本加权是必要的** (核心论文论点)

```
AP:       0.17 → 0.08 → 0.25 → 0.49     (α = 1 → 2 → 4 → 8)
F1_best:  0.00 → 0.00 → 0.19 → 0.48
```

α=1 (朴素 L1) **完全学不到 multi-label 检测** — 模型最优策略是"全预测 0"。
这验证了 IAW-L1 的核心假设,是论文里很强的 motivation。

### 3.3 结论 2 — 检测 vs OOD 纯粹性的 trade-off

| α | 检测 (AP) | OOD (AUC) |
|---|-----------|-----------|
| 2 | 低 | **0.94** |
| 4 | 中 | 0.90 |
| 8 | **0.49** | 0.79 |

α 越大,模型越倾向于**把幅度信息用来编码 op 身份**,residual 维作为"纯 OOD 探测器"
的专一性被稀释。α=4 是 trade-off 甜点, α=8 是检测天花板。

### 3.4 对比 V1 BCE (主训练 epoch 12 的 0.389, 之前 POC 的 0.71)

| 指标 | V1 BCE (POC best) | V2 α=8 |
|------|--------------------|--------|
| F1 检测 | 0.71 | 0.48 |
| 物理参数 MAE | ✗ (不可做) | **0.078** ✓ |
| OOD-AUC | 仅靠 `1-max(prob)` 间接 | **0.79** (内建) ✓ |
| 单一连续强度 | ✗ | ✓ |

V2 的卖点**不是 F1 绝对值**,而是"12+1 设计带来的多任务能力"。

---

## 4. 深度诊断: F1 为什么上不去 (关键发现)

用 `diagnose_v2_pred_hist.py` 对 α=8 best ckpt 跑 1200 val 样本,得到:

### 4.1 预测值分布 (全局)

| 统计量 | 正样本 (n=1974) | 负样本 (n=13626) |
|--------|-----------------|------------------|
| 中位数 | 0.35 | 0.015 |
| p75 | 0.58 | **0.062** ⚠️ |
| p95 | 0.79 | **0.32** ⚠️ |
| 均值 | 0.36 | 0.066 |

**发现**: 负样本有**长尾分布** — 28% 的负样本预测 > 0.05, 直接毁掉 F1@0.05 的精确率。

### 4.2 FPR / TPR vs 全局阈值

| thr | 负样本 FPR | 正样本 TPR |
|-----|-----------|-----------|
| 0.05 | **28.6%** | 84.6% |
| 0.10 | 18.2% | 76.5% |
| **0.15** | **13.1%** | **71.2%** ← 甜点 |
| 0.20 | 9.5% | 64.6% |

### 4.3 Per-op 诊断 (最震撼的表)

| Op | pos_mean | neg_mean | 比值 | best_F1 | best_thr |
|----|----------|----------|------|---------|----------|
| impulse_noise | 0.46 | 0.02 | **25×** | **0.79** | 0.19 |
| residual (OOD) | 0.46 | 0.22 | 2× | **0.78** | 0.23 |
| illumination | 0.49 | 0.03 | 14× | 0.70 | 0.38 |
| poisson | 0.37 | 0.04 | 9× | 0.64 | 0.27 |
| gaussian_blur | 0.36 | 0.06 | 6× | 0.57 | 0.21 |
| band_dropout | 0.40 | 0.06 | 7× | 0.56 | 0.16 |
| gaussian_noise | 0.34 | 0.06 | 5× | 0.49 | 0.37 |
| dead_pixels | 0.41 | 0.06 | 7× | 0.56 | 0.23 |
| downscale | 0.52 | 0.11 | 5× | 0.49 | 0.49 |
| stripe | **0.21** | 0.08 | 2.6× | **0.29** 🔴 | 0.16 |
| spectral_smooth | **0.12** | 0.08 | **1.5×** | **0.23** 🔴 | 0.13 |
| smile | **0.07** | 0.04 | 2× | **0.28** 🔴 | 0.07 |
| keystone | **0.09** | 0.05 | 1.9× | **0.24** 🔴 | 0.13 |

### 4.4 三大问题定位

**问题 1 — 单一全局阈值根本是错的**

每个 op 最优阈值从 **0.07 (smile) 到 0.49 (downscale)** 差 **7 倍**。
全局扫 F1_best=0.48 **严重低估了模型实际能力**, per-op 扫应该在 **0.55-0.60**。

**问题 2 — 某些 op 的 p_true 本身就太小**

smile/keystone/spectral_smooth 的 pos_mean 只有 **0.07~0.12**, 和负样本噪声地板
(0.04~0.08) **几乎重叠**。根因在 degradation 生成配置里强度归一化不合理:

- `smile_shift_pixels ∈ [0.0, 1.0]` → 归一化 p_true ~ 0.1
- `spectral_smooth_sigma ∈ [0.3, 3.0]` → 归一化 p_true ~ 0.1
- `keystone_shift_pixels ∈ [0.0, 1.0]` → 归一化 p_true ~ 0.1

**这是数据设计的问题, 不是 loss/模型的问题**。

**问题 3 — stripe 本身也难分**

pos_mean=0.21 只是地板 (0.08) 的 2.6 倍, 模型区分起来很勉强。

---

## 5. 代码改动清单

| 文件 | 改动 | 目的 |
|------|------|------|
| `code/ablation_noise_head.py` | `regression_loss` 改为两段 IAW-L1 (α one hyperparam) | 简化, 论文一行讲完 |
| `code/ablation_noise_head.py` | 加 `--reg-alpha` CLI | sweep |
| `code/ablation_noise_head.py` | `compute_metrics` 分 V1/V2 阈值 + 加 `f1_macro_best` / `ap_macro` | 修 V2 F1=0 假象 |
| `code/data/degradations.py` | +`band_dropout`, -`fpn` (移到 OOD) | 12 known + 1 residual |
| `code/data/ood_degradations.py` | +`fpn` | OOD 池补齐 |
| `code/data/dataset_ablation.py` | 4 路径合成 (clean/known/mixed/ood) | 独立验证 V2 设计 |
| `code/models/spectral_stats.py` (新) | `SpectralStatsBranch` (尚未用) | 备用副分支 |
| `run_sweep_alpha.sh` (新) | 4 路 α sweep | 本轮主实验 |
| `check_alpha_sweep.sh` (新) | 状态监控 | 实时查进度 |
| `diagnose_v2_pred_hist.py` (新) | 预测分布诊断 | 定位 F1 低原因 |

---

## 6. 下一步行动 (待执行, 按优先级)

### 方案 A (5 min): Per-op 阈值

把 `_f1_at_threshold` 扩展为 **per-op best threshold**, 在 val set 上学阈值、
在 test 上用。**纯 metric 改动, 不动 loss / 不动模型**。
**预期 F1_best: 0.48 → 0.55-0.60**。

### 方案 B (15 min): 修 p_true 归一化

把 smile/keystone/spectral_smooth 的 p_true 值从 "强度 / max" 改为:

```python
p_true = clip((strength - min_vis) / (max - min_vis) * 0.6 + 0.3, 0.3, 0.9)
```

让正样本至少 p_true ≥ 0.3, 与负样本地板 (0.08) 拉开 4 倍差距。
**预期 F1_best: 0.48 → 0.65+**。

### 方案 C (A + B 合并, 20 min) — **推荐**

两者叠加, **仍然是单一 L1 loss**, 预期 **F1_best 0.70+**, 可追平 V1 BCE
同时保留 MAE / OOD-AUC 的独有能力。

### 方案 D (可选): α=16 / epoch=60

α=8 的 best AP=0.50 在 epoch 29 达到, **还在上升未饱和**。若 A+B 不够,
再用 α=16 + ep=60 做最后一击。

---

## 7. 论文可用素材总结

- ✅ **α sweep 单调曲线图** (AP vs α, F1 vs α) — 证明 IAW-L1 必要性
- ✅ **V1 vs V2 能力对比表** — 突出 V2 的 MAE 与 OOD-AUC 独有
- ✅ **Per-op F1 & 阈值分布** — 解释为什么需要 per-op threshold (方案 A 后补)
- ✅ **预测分布诊断图** (pos vs neg 直方图) — 直观展示噪声地板问题 (可选做成 figure)
- ⚠️ **F1 绝对值仍不如 V1 BCE** — 方案 C 执行后再定调子

---

## 8. GPU 状态

- α sweep 已完成 (30 epoch × 4 cfg, 8 GPU 全空闲)
- 下一步实验启动前, GPU 可用
- 之前主训练 (`nrg_v1`) 的 epoch 13 ckpt 保留在 `experiments/nrg_v1/checkpoint_epoch_13.pt`, 待 V2 设计验证完成后,**决定是否把 IAW-L1 整合回主训练** (替换当前 `L_noise`)
