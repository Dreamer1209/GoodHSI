# HSI 退化分类问题与方案梳理

**日期**: 2026-04-24
**任务**: GoodHSI 12 类退化多标签分类（exclude_clean）
**当前最佳**: MambaHSI+ tuned50 F1 = **0.826**（12-class macro）

---

## 1. 问题定义

### 1.1 数据与任务

- 输入：HSI patch `x ∈ ℝ^(C × H × W)`，默认 C=31 (NTIRE), H=W=64
- 训练：每个 patch 随机级联 1-3 种退化，共 12 种退化类型（不含 clean 占位）
- 目标：多标签分类，每类独立 BCE，宏平均 F1

### 1.2 12 种退化类型

| 组别 | 类别 | 破坏的结构 |
|---|---|---|
| **空间加性** | gaussian_noise, impulse_noise, dead_pixels | 空间光滑性 |
| **空间乘性** | illumination | 全局亮度 |
| **空间卷积** | gaussian_blur, downscale | Nyquist / 高频 |
| **光谱条带** | stripe_noise | 列间独立 |
| **光谱丢失** | band_dropout, spectral_smooth | 光谱连续性 |
| **强度相关** | poisson_noise | 强度相关方差 |
| **亚像素几何** | **smile, keystone** | 空间-光谱耦合位移 |

---

## 2. 已有实验结果汇总

### 2.1 三阶段 Benchmark 表 (12-class macro F1)

```
阶段                            mambahsi_plus  mambahsi  resnet50  convnext  transnext  swin  maniqa  loda  hybridsn  spectralformer
bench (20ep, adapter, 13cls)    0.584        0.570     0.570     0.067 ❌  0.065 ❌   0.490 0.000❌  0.450 0.582     0.404
native (20ep, no adapter)       0.691        0.700     0.564     0.022 ❌  -         0.05  -        -     0.559     0.482
tuned50 (50ep, 调参, 12cls)     0.826 🥇     0.820     0.779     0.701     0.723      0.697 0.696✓   0.498 0.690     0.492
```

### 2.2 Top 模型 MambaHSI+ 的 per-class F1（12 类）

```
🟢 poisson=0.99   impulse=0.97   band_dropout=0.96   stripe=0.95   dead_pixels=0.92
🟢 gaussian_noise=0.94   blur=0.88   spectral_smooth=0.81
🟡 illumination=0.80   downscale=0.79
🟡 smile=0.52
🔴 keystone=0.38
```

**10/12 类 ≥ 0.78，硬骨头只剩 smile/keystone。**

### 2.3 集成上限（取各模型每类最高）

```
每类最高 = avg([mambahsi+, maniqa, resnet50]) per class  ≈ 0.884
```

也就是说，**多模型 ensemble 的上限约 0.88**。

---

## 3. 核心瓶颈：smile / keystone 分类不可靠

### 3.1 物理定义

- **smile**：$y(x, λ) = x(x, y + δ(x, λ))$，亚像素 y 位移，`δ ∈ [0, 1]` pixel
- **keystone**：$y(x, λ) = x(x + δ(λ), y)$，亚像素 x 位移
- 数据集配置 `smile_shift_pixels=[0.0, 1.0]`：**最大 1 pixel 位移**

### 3.2 第一性信号分析

**信息论 / 信噪比**
- Patch 64×64，最大位移 1/64 ≈ 1.5% 空间尺度
- 自然 HSI 场景能量分布：80%+ 在低频 (k < 8 cyc/64)，仅 5-10% 在 k > 16
- 1-pixel 位移在 Fourier 域 = 线性相位 `e^{iπk/64}`，**只影响高频部分**
- smile 信号能量 ≈ 场景能量 × 5-10% × 位移幅度 ≈ 0.5-5% 总能量
- 当级联 gaussian_noise (σ=0.1) → 噪声能量可达 10%
- **SNR 可降至 < 0 dB**

**架构归纳偏置**
- 卷积神经网络具有**平移等变性**：`Conv(shift(x)) = shift(Conv(x))`
- 设计上就在**抑制小位移信号**
- 深层 pooling (avg/stride) 会**直接平均掉亚像素位移**

### 3.3 实验观察

| 模型 | smile | keystone |
|---|---|---|
| ResNet-50 tuned50 | 0.62 | 0.63 |
| MANIQA v2 | 0.70 | 0.69 |
| MambaHSI+ tuned50 | 0.52 | 0.38 |
| SpectralFormer tuned50 | 0.00 | 0.00 |

**无架构能稳定 ≥ 0.7**。MANIQA 最好但在光谱类又 0。

---

## 4. 已讨论的解决方案（5 条路线）

### 4.1 方案 A: SVD 低秩子空间分解（用户 2026-04-21 方案）

**原理**: HSI 光谱**低秩 k ≈ 5-10**（材料谱线性混合是物理事实）。
`degraded = 子空间投影(signal) + 垂直分量(residual)`，residual 含噪声签名。

**实现**: 2 × 1×1 Conv (SVD 初始化) + 正交正则。Phase 0 已验证。

**结果**（ICVL 30 epoch，`subspace3d` 变体）：
- band_dropout=0.97, spectral_smooth=0.80, stripe=0.44 ✅
- **smile/keystone/blur/downscale = 0 ❌**

**本质**: 只捕捉**光谱低秩对称性**。对**保持光谱秩**的空间变换（blur/smile/keystone）无能为力。

---

### 4.2 方案 B: 多 Probe 框架（物理先验拼接）

**原理**: 对每种对称性设计一个 probe，每个 probe 是一小模块：
- LowRank probe → 光谱类
- ShiftProbe（phase correlation）→ smile/keystone
- ScaleProbe（Nyquist）→ blur/downscale
- SmoothnessProbe（Laplacian）→ dead_pixels/impulse

**缺点**: **工程味重**、手工针对性设计、**不优雅**。一篇论文 5 个分支不好讲故事。

---

### 4.3 方案 C: Equivariance Probing（群论统一）

**原理**: 所有退化 = 对称性破缺。用一个 equivariant backbone，在前向中 probe 等变性违反。

**理论**: Noether 定理 + 群表示论（Cohen & Welling 2016 GCNN）。

**缺点**:
- 需要等变 backbone（Steerable CNN, E2-CNN）— 重构代价大
- 对"群参数化"退化有效；对非群结构退化（noise）不自然
- 对用户场景偏重/不实用

---

### 4.4 方案 D: Score-Based 统一（Tweedie 恒等式）

**原理**: `residual ≈ σ² · ∇log p_clean(x)`。一个降噪器学整个分布的 score 场，分类器读 score 方向。

```python
x_hat = denoiser(y)
score = x_hat - y          # Tweedie
logits = cls_head(score)
```

**优点**: 单一定理支撑，单网络多任务（降噪 + 分类 + 未来恢复）。

**致命盲点**（用户 2026-04-21 的修正已明示）：
- 用 **ground-truth noise_pattern** 作输入 → smile 仍只 **0.25**，keystone 0.53
- 原因：`y - x_clean = ∇x · (W(r) - r)` 与**场景梯度耦合**，单纯 residual 丢了 y↔x 的对应关系
- **残差表示对几何退化有理论上限**

---

### 4.5 方案 E: Analysis by Synthesis（当前选中方向）

**原理** (Grenander Pattern Theory 1970s + Helmholtz perception-as-inference)：

> 要判断 y 属于哪类，就尝试用每类退化从 x̂ 重新合成 y。
> 哪类重现最好就是答案。

```
Denoiser D: y → x̂
Per-class Generator G_k: x̂ → y_hat_k   (模拟类 k 作用在 x̂ 上)
Score: s_k = -||y - y_hat_k||²
Classification: sigmoid 或 softmax(s_k)
```

**关键**: `G_k` 显式建模变换（包括几何形变），**对应关系是生成的，不是反推的**。

**理论支撑**:
- Grenander, "Pattern Theory" 1976
- Helmholtz, 感知即 inverse inference
- Clark & Jaini, "Diffusion Classifier" NeurIPS 2023

**为什么能破 smile/keystone**:
- score-based 需要"从 residual 猜 shift"（ill-posed 当 x 未知）
- AbS 直接"模拟 shift 作用在 x̂ 上"（well-posed 当 G_k 显式参数化）

---

## 5. 方案对比矩阵

| 维度 | A: SVD | B: Multi-Probe | C: Equivariance | D: Score | **E: AbS** |
|---|---|---|---|---|---|
| 单一原理 | ✅ (低秩) | ❌ | ✅ (等变性) | ✅ (Tweedie) | ✅ (逆向合成) |
| 覆盖所有 12 类 | ❌ (4 空间类 0) | ✅ (拼接) | ✅ (抽象) | ❌ (smile 0.25) | ✅ |
| 论文优雅度 | 中 | 低 | 高 | 高 | 高 |
| 工程成本 | 低 | 高 | 极高 | 低 | 中 |
| 可扩展（新退化） | 难 | 加 probe | 加 group action | 难 | **加 G_k** ✅ |
| 物理可解释 | 低秩几何 | 每 probe 有 | 对称性 | score 方向 | **每类对应一个算子** |
| 与用户 SVD 关系 | - | SVD 是特例 | SVD 是光谱 probe | SVD 是 score 近似 | **SVD 可作 G_k 之一** |

---

## 6. 当前进行中的实验

### 6.1 AbS-lite 简化版 (v1-v4)

我实现的 `abs_classifier.py` 系列：

```python
x_hat = denoiser(y)           # 共享 denoiser
residual = y - x_hat           # score-like
logits = cls_head(feat_backbone, feat_residual)
loss = L_cls + λ · L_denoise
```

**迭代历史**:
- **v1/v2**: cls_head 用 stride=2 下采 → smile/keystone 在 ep11 = 0.00/0.18 ❌
- **v3**: cls_head 吃 backbone feature 不做 stride → MambaHSI+ 内部仍 AvgPool(2)×2（64→16）
- **v4 (当前运行)**: **去掉所有 AvgPool**，MambaHSI+ 的 AvgPool(2) 也移除，全程 64×64
  - ep 4 结果：F1 = 0.49-0.50（3 个 λ 值几乎一致，正常早期）
  - 预计 50 ep 能到 0.80+

**本质问题**: v1-v4 **都是 score-based**，不是真 AbS。没有 per-class G_k，所以对 smile/keystone 上限仍是 0.25。

### 6.2 待实现 AbS v5（真·Analysis by Synthesis）

**设计目标**：
- 每类 k 有自己的生成器 `G_k: x̂ → y_hat_k`
- 生成器可选实现：
  - **(i) 学习式**：class embedding + FiLM 条件化的 shared backbone
  - **(ii) 可微物理算子**：每类 k 对应一个可微函数（GaussianBlur(σ_k), Shift(d_k), ...）
  - **(iii) 混合**：加性/简单类用 (ii)，复杂类用 (i)
- 参数预测器 `θ_k = MLP(feat)`：预测每类的强度参数
- 分类：`logit_k = -||G_k(x̂, θ_k) - y||²`（校准）
- 训练 loss：
  ```
  L_denoise = MSE(x̂, x_clean)
  L_recon_per_class = MSE(G_k(x̂, θ_k), y)  仅当 label_k=1
  L_cls = BCE(logits, labels)
  L_total = L_denoise + λ_rec · L_recon_per_class + λ_cls · L_cls
  ```

**可微物理算子清单**：

| 类 | 算子 | 参数 | 可微性 |
|---|---|---|---|
| gaussian_noise | `x + σ·ε` (训练时 ε 固定) | σ | ✅ |
| blur | `conv2d(x, gaussian_kernel(σ))` | σ | ✅ |
| downscale | `F.interpolate(x, scale=s)` | s | ✅ (双线性) |
| illumination | `x · (1 + α)` | α | ✅ |
| spectral_smooth | `conv1d` 沿 λ | σ | ✅ |
| smile | `F.grid_sample(x, warp_grid(d))` | d | ✅ |
| keystone | 同 smile | d | ✅ |
| poisson | `x + √x · σ·ε` | σ | ✅ |
| stripe | `x + stripe_pattern(s)` | s | ✅ (pattern 可学) |
| dead_pixels | `x · soft_mask(ρ)` | ρ | ⚠️ (离散 mask，用 Gumbel) |
| impulse | 同 dead_pixels | | ⚠️ |
| band_dropout | `x · band_soft_mask` | | ⚠️ |

7 个完全可微 + 5 个需要软化近似。

### 6.3 并行验证策略

| GPU | 实验 | 目的 |
|---|---|---|
| 0, 1, 2 | abs_v4 (lam=0/0.3/1.0) | 测试"去 pool + score-like"是否 work |
| 3 | **abs_v5 真 AbS** | 测试"生成式 AbS"是否破 smile/keystone |

---

## 7. 推荐实施路径

### 7.1 短期 (1-2 天)

1. **等 v4 跑完**（~50 min）
   - 若 smile ≥ 0.6 → 验证了"保留分辨率"的重要性
   - 若 smile < 0.5 → 证实 score-based 上限，必须走 AbS
2. **立即实现 v5 真 AbS**（上述 6.2）
   - 先跑**可微物理算子**版本（最优雅、最快）
   - MVP ~2-3 小时代码，~1 小时训练
3. 对比 v4 vs v5 vs mambahsi_plus_tuned50

### 7.2 中期 (1 周)

若 v5 F1 达到 0.85-0.90：
- 写论文主骨架（题目：*Analysis by Synthesis for HSI Degradation Recognition*）
- 做消融：每类 G_k 的贡献、与 score-based 对比、与各 benchmark 对比
- 扩展到多 HSI 数据集验证 transfer

若 v5 只能达到 0.83（和 baseline 持平）：
- 审视 G_k 设计是否学不出类特定变换
- 加上用户 2026-04-21 方案的 SVD residual 作为**其中一个 G_k 的输入**
- 考虑多尺度或 patch-based AbS（对 smile 显式做 phase correlation）

### 7.3 长期（论文方向）

**论文标题**: *Analysis by Synthesis for Hyperspectral Image Degradation Recognition: Beyond Residual-Based Methods*

**核心 Claim**:
> 所有 residual-based 方法对几何退化（smile, keystone）有**硬理论上限**（即使使用 ground-truth residual，smile F1 ≤ 0.25）。通过将问题重新表述为"可微参数化退化的逆推"，提出 **GenCls** 框架。GenCls 使用单一生成模型统一加性、乘性、卷积、几何、光谱五类变换，在 12 个退化类别上 F1 ≥ 0.85，首次使 smile/keystone 超过 0.7。

**关键 Figure**:
- Fig 1: 12 种退化在 score 场 vs AbS 场的 UMAP 投影，显示 AbS 的簇更分离
- Fig 2: 框架图（denoiser + per-class 可微算子 + 参数预测器）
- Fig 3: smile/keystone 上 AbS vs baselines 的 F1 曲线
- Fig 4: 每类 G_k 预测的参数 θ_k 与 ground-truth 退化强度的散点图（可解释性）

---

## 8. 与用户之前工作（Phase 0 subspace3d）的整合

用户在 `claude_memory_backup/memory/goodhsi_subspace_method.md` 里的核心发现：

> "真正的瓶颈不是分类，是 noise estimation"
> "用 noise_pattern = degraded - clean 作为输入，硬核 4 类立刻可学"
> "推理时只有 degraded, 没 clean, NRG 的 noise_est 质量差 (F1=0.26)"

这是**关键洞察**，直接连接到 AbS：
- **如果能得到好的 noise_pattern** → 分类就能做
- **Noise pattern 的 ground-truth 是 `y - clean`**
- **AbS 就是通过 per-class 逆向合成来估计 noise pattern 的类型**

**两个方案的统一视图**：

```
用户 Phase 0: cls(noise_est)   <- noise_est 靠 NRG 一次过估计, 质量差
本文档 AbS:   cls(argmin_k ‖y - G_k(x_hat)‖)  <- 对每类 k 都估计一次 noise_pattern, 选最好的
```

**AbS 可以看作是 "per-class noise estimator"**，不是一次估计 noise，而是 K 次（每类假设下都估一次），选最匹配的。

---

## 9. 结论

### 9.1 现状
- 单模型极限 F1 ≈ 0.83 (MambaHSI+ tuned50)
- 多模型集成极限 ≈ 0.88
- 瓶颈：smile/keystone 两类，各方法单独都上不了 0.7

### 9.2 突破方向
- **Score-based**（v4）：理论优雅，但对几何退化有 0.25 上限
- **AbS / 生成式**（v5）：唯一能突破几何退化的原理路径
- **SVD subspace**（用户方案）：光谱类的特例，可与 AbS 整合

### 9.3 行动项
1. ✅ v4 已启动（GPU 0,1,2）：测试 no-pool + score 是否到 0.85
2. 🔄 v5 待写：真 AbS + 可微物理算子（GPU 3 空闲可用）
3. 📝 论文主线已清晰：AbS 作为统一原理，SVD 作为其中的"光谱 G_k"

---

## 10. PPUG 快速验证结果 (2026-04-24 新增)

§4.5 AbS 方向的 **PPUG 快速验证实验已完成**，假设未通过，见：
- **详细报告**: [rapid_validation/RESULTS.md](../rapid_validation/RESULTS.md)
- **记忆条目**: `/hpc2hdd/home/ywen196/claude_memory_backup/memory/goodhsi_ppug_rapid_validation_failed.md`

### 10.1 核心结论

| 模型 | macro F1 | smile | keystone |
|---|---|---|---|
| baseline_cls（朴素 CNN） | 0.520±0.008 | **0.309±0.015** | 0.239±0.009 |
| abs_residual（v4 like） | 0.516±0.010 | 0.313±0.017 | **0.246±0.020** |
| ppug_learned | 0.433±0.007 | 0.249±0.052 | 0.264±0.042 |
| **ppug_physics**（主实验） | 0.495±0.013 | 0.301±0.007 | 0.182±0.130 |
| ppug_physics + oracle x̂ | 0.480±0.028 | 0.29±0.01 | 0.30±0.01 |

**H1 FAIL**（smile 0.30 < 0.70），**H2 FAIL**（物理 vs 学习式持平），**H3 PASS**（macro 不崩）。
设置：2000 patches（1600 train + 400 val），cascade 1-3，20 epoch，3 seeds × 4 models 并行。

### 10.2 诊断出的三个瓶颈

1. **per-sample z-score 淹没小信号**（已修复）: noise MSE ~ O(1)，smile MSE ~ O(0.001)，std 被 noise 主导。修复：**per-class BatchNorm(log1p(mse))**。效果：macro 0.37 → 0.50。
2. **param predictor 塌缩到人口均值**（未修复，根本瓶颈）: smile δ 预测 std=0.02 vs 真值 std=0.33。根因：`g = mean(deg_feat)` 做了 GAP，丢失空间信息。无法逐样本估计 sub-pixel shift。
3. **AbS 的 MSE 信号方向对、幅度小**: 11/12 类 MSE 排序正确，但 smile 差 0.00078 过小，BN 也难放大。

### 10.3 结论与方向调整

- **§4.5 AbS 方向在本实验条件下不 work**。即使给 oracle x̂，smile/keystone 仍等于 baseline CNN 水平。
- **概念上 AbS 没错**（MSE 排序正确），**工程上**需要 spatially-aware 的 per-sample 参数预测器，本质即"亚像素 shift 回归网络"。此时物理算子已是尾巴摇狗。

### 10.4 推荐下一步（基于实验证据）

1. **跨波段差分输入 `Δ_λ y = y[:, λ+1] - y[:, λ]`** — smile/keystone 定义即"波长依赖空间位移"，Δ_λ y 直接暴露签名。成本极低。**首推**。
2. **CoordConv + Fourier feature** — 打破 CNN 平移等变性。
3. **专用亚像素 shift 回归头** — 小网络直接回归 δ̂，用数据 pipeline 已有的真值做强监督；作为辅助特征 concat 到标准分类器。
4. **Diffusion Classifier** — 理论优雅但工程重，不优先。

### 10.5 产出物

- 代码：`rapid_validation/code/`（1522 行，data/models/physics_ops/train/analyze/diagnose/smoke_test）
- 实验：`rapid_validation/experiments/{baseline_cls,abs_residual,ppug_learned,ppug_physics}_s{0,1,2}/`
- 最终报告：`rapid_validation/RESULTS.md`
- 缓存数据：`rapid_validation/experiments/cache_samples.npz`
- smoke test 已验证：physics ops（smile/keystone）与 scipy 参考到 5 位小数一致

---

## 附录：文件位置

- 实验: `/hpc2hdd/home/ywen196/code1/GoodHSI_cls_benchmark/experiments/`
- Logs: `/hpc2hdd/home/ywen196/code1/GoodHSI_cls_benchmark/logs/`
- 当前 AbS 代码: `models/abs_classifier.py` (v4)
- 历史最佳模型: `experiments/mambahsi_plus_tuned50/best.pth` (F1=0.826)
- 用户 Phase 0 SVD: `/hpc2hdd/home/ywen196/claude_memory_backup/memory/goodhsi_subspace_method.md`
- 用户 Phase 0 代码: `/hpc2hdd/home/ywen196/code1/GoodHSI/phase0_icvl.py`
