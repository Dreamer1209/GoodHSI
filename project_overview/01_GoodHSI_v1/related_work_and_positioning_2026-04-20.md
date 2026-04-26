# HSI 多任务端到端框架 — 相关工作调研与论文定位

> **日期**: 2026-04-20
> **作者**: GoodHSI Project
> **目的**: 为当前 GoodHSI (HSI 恢复 + 退化分类 + 质量评价) 三任务框架的投稿决策提供文献支撑与差异化定位。

---

## 0. 背景

GoodHSI 的设计目标是在**同一个端到端框架**内同时完成三件事:

1. **退化分类** (degradation classification) — 识别 HSI 被什么退化损坏 (高斯模糊 / 高斯噪声 / 死像元 / 条纹 / smile / keystone / spectral smooth 等 12 类)
2. **恢复 / 去噪** (restoration) — 恢复干净 HSI
3. **质量评价** (blind IQA / NR-IQA) — 给出质量分

**关键诉求**: 三任务互相帮助 — 分类结果指导恢复，恢复残差反馈到质量评价。

本文档调研同领域已有工作，评估这个 niche 是否被占据，给出投稿定位建议。

---

## 1. HSI All-in-One / Universal Restoration (已拥挤分支)

2024–2026 年出现了 4 篇强 all-in-one HSI 恢复工作，全部用 prompt / embedding / metric 方式**隐式**注入退化信息。

| 论文 | 年份/会议 | 核心方法 | 退化覆盖 | 三任务覆盖 |
|---|---|---|---|---|
| **PromptHSI** ([arXiv 2411.15922](https://arxiv.org/abs/2411.15922)) | 2024-11 arXiv | VLM (CLIP) 文本 prompt → intensity/bias 调制频域 | 4 类 (cloud, blur, AWGN, band-missing) | 仅恢复 |
| **MP-HSIR** ([arXiv 2503.09131](https://arxiv.org/abs/2503.09131), [GitHub](https://github.com/ZhehuiWu/MP-HSIR)) | ICCV 2025 | 谱/文/视觉三种 prompt + 双分支 spectral self-attention | 9 个 HSI 恢复任务 | 仅恢复 |
| **DAMP** ([arXiv 2512.20251](https://arxiv.org/html/2512.20251)) | 2025-12 arXiv | 6 个物理可解释度量 (HFER/STU/SCM/SCSD/GSD/SCC) 作为连续 DP + MoE | 5 主退化 | 仅恢复 |
| **HSI-VAR** ([arXiv 2602.00749](https://arxiv.org/html/2602.00749)) | 2026-02 arXiv | 视觉自回归 + DAG，退化编码成 embedding 线性组合 | 6 类 | 仅恢复 |
| HIR-Diff (CVPR 2024), VolFormer (CVPR 2025), Latent-Diff Rectangle Transformer (TPAMI 2025) | — | 扩散/Transformer 型 HSI 恢复 | 任务特定 | 非 all-in-one |

**观察**: 退化信息隐式注入 (prompt / metric)，**没有显式输出退化类别，也不带 IQA 头**。

---

## 2. HSI Degradation Classification (近乎空白)

- **独立的"HSI 退化类型分类"工作几乎没有**。
- 最相关:
  - [Blind HSI Denoising with Degradation Information Learning (RS 2023)](https://www.mdpi.com/2072-4292/15/2/490) — 学退化**表示**，不输出类别标签。
  - [Unsupervised HSI Noise Estimation via Interband-Invariant Representation (JAG 2024)](https://www.sciencedirect.com/science/article/pii/S1569843224006514) — 噪声估计，非分类。
  - [HyperTTA (arXiv 2509.08436)](https://arxiv.org/html/2509.08436) — 构造 9 种退化 benchmark，但目标是 test-time adaptation for **semantic classification**。
- PromptHSI/MP-HSIR 的 prompt 学习与退化分类相关，但作为条件输入，非预测任务。

**结论**: **显式"HSI 退化类型分类器 + 监督标签"是个空白**。

---

## 3. HSI Blind IQA (独立于恢复)

| 论文 | 年份 | 方法 |
|---|---|---|
| QSFL (Yang et al., RS 2017) | 2017 | 质量敏感特征学习 |
| **R-NHSIQA** ([RS 2024](https://www.mdpi.com/2072-4292/16/10/1657)) | 2024 | S-Transformer + 排序预训练 + Wasserstein 距离 |
| Benford's Law-based NR-QA ([RS 2024](https://www.mdpi.com/2072-4292/16/7/1167)) | 2024 | 融合失真的首位数分布 |
| Prophet-based band QA ([CAAI 2025](https://ietresearch.onlinelibrary.wiley.com/doi/abs/10.1049/cit2.12373)) | 2025 | 波段质量预测 + 重建 |
| NSIQ benchmark (Sci Rep 2026) | 2026 | 近空间干涉成像专用 |

**结论**: HSI NR-IQA 存在但**独立于恢复网络**，没有一篇把 HSI IQA 与 all-in-one 恢复端到端联合训练，更没有"残差反馈 IQA"的设计。

---

## 4. HSI Multi-task Learning (恢复 + 语义理解, 非三任务)

- [End-to-End Framework for Joint Denoising and Classification of HSI (IEEE 2023)](https://ieeexplore.ieee.org/document/10101853/) — **denoising + land-cover classification** (语义分类, 非退化分类)
- [JointNet (RS 2024)](https://www.mdpi.com/2072-4292/16/14/2619) — **denoising + anomaly detection**
- MTLSC-Diff (KBS 2024) — SR + land-cover classification
- Hipandas (arXiv 2412.04201) — denoising + SR + pan-sharpening，无分类无 IQA

**结论**: HSI 多任务普遍是"恢复 + 语义理解"，**没有"恢复 + 退化分类 + IQA"三件套**。

---

## 5. RGB 对标工作 (可迁移参考)

| 论文 | 年份 | 特性 | 与 GoodHSI 差异 |
|---|---|---|---|
| **PromptIR** | NeurIPS 2023 | 可学 prompt → condition restoration | 无显式分类, 无 IQA |
| **AirNet** | CVPR 2022 | 对比学习学退化表示 | 不预测退化类别 |
| **InstructIR** | ECCV 2024 | 自然语言指令驱动恢复 | 不预测退化 |
| **DA-CLIP** ([arXiv 2504.09973](https://arxiv.org/html/2504.09973v1)) | 2025 | Contrastive prompt learning, RGB 最接近"识别+恢复" | 仍无 IQA |

RGB 端 NR-IQA (MUSIQ, MANIQA, CLIP-IQA) 大量存在，但**未与 all-in-one 恢复端到端联合**。

**InstructIR 的 HSI 版尚未出现。**

---

## 6. Niche 评估: 是否被占据?

| 组合 | 状态 |
|---|---|
| Restoration 单任务 | ⚠️ **已拥挤** (PromptHSI / MP-HSIR / DAMP / HSI-VAR) |
| Restoration + 显式退化分类 (监督标签) | ✅ **空白** |
| Restoration + IQA 联合训练 | ✅ **空白** |
| Restoration + 退化分类 + IQA (三任务互助) | ✅ **完全空白** |

**结论**: GoodHSI 的三任务 niche 完全未被占据。

---

## 7. 四大 Novelty 点 (按强度排序)

### ⭐⭐⭐ 1. 三任务端到端互助 (分类 + 恢复 + IQA)
- 完全空白 niche，可直接定义为 contribution #1
- 论文叙事: "首个 HSI 三任务联合框架"

### ⭐⭐⭐ 2. "残差 → IQA" 反馈回路
- `||degraded − recon||` + 分类 entropy 作为 IQA 输入
- RGB 和 HSI 领域都没有这个设计
- 不需要额外 IQA 标注, 天然可解释

### ⭐⭐ 3. 显式退化分类 vs 隐式 prompt 的对比
- DAMP (2025-12) 明确论证过连续 metric 优于离散类别
- **必须反驳或互补**: 把"显式分类"定位为"人可解释接口 + 可监督信号"，不与连续 prompt 对立而是互补

### ⭐⭐ 4. 光谱专属退化覆盖
- 现有 all-in-one HSI 偏空间域退化
- GoodHSI 覆盖 12 种退化含光谱专属 (smile / keystone / spectral_smooth)
- 超越 MP-HSIR (9) 和 DAMP (5)

---

## 8. 关键风险与应对

### 风险 1: DAMP 对离散分类的反驳
DAMP 的核心论点是"连续物理度量优于离散类别"。
**应对**: 把分类头定位为**人机接口 + 监督辅助信号**，不替代 DAMP 的连续 metric 思想，而是**额外加一个可解释层**。论文中明确承认连续表示的优势，把我们的贡献限定为"分类 + IQA 的联合端到端"而非"分类 vs prompt 之争"。

### 风险 2: IQA 分支没有 GT 怎么训
- 方案 A: 自监督 — 用退化强度 (从 degradation params) 作为伪标签
- 方案 B: 残差驱动 — `Q = f(||degraded−recon||, classification_entropy, SAM)` 作为可解释质量分，无需标注
- 方案 C: Benchmark 用已有 HSI IQA 数据集 (R-NHSIQA 等) fine-tune

### 风险 3: 被视为 PromptHSI 的增量
如果只做"分类 + 恢复"双任务，容易被审稿人定性为 PromptHSI 增量。
**应对**: **IQA 分支是差异化关键**，必须保留且做好。

---

## 9. 投稿定位 (草稿)

### 论文 Title 候选
1. **"Degradation-Aware Triple-Task Framework for Universal Hyperspectral Image Restoration with Joint Classification and No-Reference Quality Assessment"**
2. **"TriHSI: End-to-End Joint Restoration, Degradation Classification, and Quality Assessment for Hyperspectral Images"**
3. **"HSI-United: A Unified Framework for Hyperspectral Restoration, Identification, and Assessment"**

### Contributions 清单
1. 首个 HSI 三任务 (分类 / 恢复 / IQA) 端到端互助框架
2. Residual-driven IQA head: 用恢复残差驱动质量评价，无需额外 IQA 标注
3. 硬条件注入 (AdaLN) + PCGrad 解决多任务梯度冲突的工程贡献
4. 覆盖 12 种退化含光谱专属，超越 MP-HSIR (9) 和 DAMP (5)

### 目标会议 (按优先级)
1. **CVPR 2027** (2026-11 截稿) — 最佳主战场
2. **AAAI 2027** (2026-08 截稿) — 次优, 时间紧但可行
3. **TPAMI / TIP** (rolling) — 期刊路线
4. **TGRS** (rolling) — HSI 社区首选期刊

### 必须对比的 Baseline
- **MP-HSIR** (ICCV 2025) — 最强当前 SOTA
- **DAMP** (arXiv 2025-12) — 连续 metric 路线
- **PromptHSI** (2024-11) — VLM prompt 路线
- **HSI-VAR** (2026-02) — 视觉自回归
- **Restormer / PromptIR / AirNet** (RGB 迁移对照)

---

## 10. 下一步行动

基于本调研，建议按优先级执行:

### 近期 (4 月底前)
1. **修复主模型集成问题** (backbone z_n skip + adapter 独立 MLP + AdaLN 硬注入)
2. **确认分类 F1 恢复到 >0.7** (当前隔离已验证架构能达 0.70)
3. **新增 residual-driven IQA head** (小模块, 基于重建残差 + 分类 entropy)

### 中期 (5-6 月)
1. 补 **MP-HSIR + DAMP + PromptHSI + HSI-VAR** 4 个基线对比
2. 跑满 5 个数据集 + 12 退化 benchmark
3. 消融三任务互助效果 (单任务 vs 双任务 vs 三任务 F1/PSNR/IQA)

### 投稿 (7-11 月)
1. 7 月写初稿 + arXiv 预印
2. 8 月 AAAI 2027 投稿 (备选)
3. 9-10 月打磨
4. 11 月 CVPR 2027 主投

---

## 11. 参考资源

### 必读 (核心基线)
- [MP-HSIR (ICCV 2025)](https://arxiv.org/abs/2503.09131) / [GitHub](https://github.com/ZhehuiWu/MP-HSIR)
- [MP-HSIR ICCV paper](https://openaccess.thecvf.com/content/ICCV2025/html/Wu_MP-HSIR_A_Multi-Prompt_Framework_for_Universal_Hyperspectral_Image_Restoration_ICCV_2025_paper.html)
- [PromptHSI](https://arxiv.org/abs/2411.15922) / [html](https://arxiv.org/html/2411.15922v3)
- [DAMP](https://arxiv.org/html/2512.20251)
- [HSI-VAR](https://arxiv.org/html/2602.00749)

### HSI IQA
- [R-NHSIQA (RS 2024)](https://www.mdpi.com/2072-4292/16/10/1657)
- [Benford's Law NR-QA (RS 2024)](https://www.mdpi.com/2072-4292/16/7/1167)
- [Prophet-based band QA (CAAI 2025)](https://ietresearch.onlinelibrary.wiley.com/doi/abs/10.1049/cit2.12373)

### HSI Denoising/Multi-task
- [Joint Denoising+Classification IEEE 2023](https://ieeexplore.ieee.org/document/10101853/)
- [JointNet denoising+anomaly (RS 2024)](https://www.mdpi.com/2072-4292/16/14/2619)
- [Blind HSI Denoising with Degradation Info (RS 2023)](https://www.mdpi.com/2072-4292/15/2/490)
- [HyperTTA 9-degradation benchmark](https://arxiv.org/html/2509.08436)

### RGB 对标
- [PromptIR NeurIPS 2023](https://openreview.net/forum?id=KAlSIL4tXU)
- [Contrastive Prompt Learning for All-in-One (2025)](https://arxiv.org/html/2504.09973v1)
- [All-in-One Restoration Survey (TPAMI 2025)](https://github.com/Harbinzzy/All-in-One-Image-Restoration-Survey)
