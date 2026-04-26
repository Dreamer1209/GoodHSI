# GoodHSI 项目文档汇总

> 目录：`/hpc2hdd/home/ywen196/code1/`
> 汇总日期：2026-04-26
> 版本范围：`GoodHSI` (v1) / `GoodHSI_v2` / `GoodHSI_v3` / `GoodHSI_cls_benchmark`

本目录是对 `code1/` 下 4 个项目文件夹中**所有文档、记忆信息、实验结果**的统一归档。
有原始文档的直接复制，无文档的根据代码与实验产物总结生成。

---

## 一、目录结构

```
docs/
├── README.md                      # 本文件 — 全局索引 + 项目总览
├── 01_GoodHSI_v1/                 # GoodHSI 一代 (NR-IQA / DPP / SS-DiT)
├── 02_GoodHSI_v2/                 # GoodHSI 二代 (TriHSI 三任务)
├── 03_GoodHSI_v3/                 # GoodHSI 三代 (TriHSIDual + 3D ClsEncoder)
├── 04_cls_benchmark/              # 分类专项基准 (10 模型对照)
├── 05_ablation_sota/              # ICVL SOTA 恢复对照 (7 baseline)
├── 06_memory_backup/              # claude_memory_backup 长期记忆条目
└── 07_experiments/                # 各版本实验结果汇总
```

---

## 二、项目概述

**GoodHSI** 是面向**高光谱图像 (Hyperspectral Image, HSI)** 的深度学习框架，覆盖：

1. **无参考质量评估 (No-Reference IQA)** —— 像素级退化诊断
2. **图像恢复 (Restoration)** —— 修复多种退化的 HSI
3. **退化分类 (Degradation Classification)** —— 13 类多标签

### 数据规模
- **5 个数据集**：NTIRE (31 波段)、Tokyo Tech (31)、Harvard (31)、HyTexiLa (186)、LibHSI (204)
- **12 种退化算子**：gaussian_blur / downscale / illumination / gaussian_noise / poisson_noise / dead_pixels / stripe_noise / impulse_noise / band_dropout / spectral_smooth / smile / keystone（+ clean 占位类）
- 训练时随机级联 1–3 种退化，模拟复合场景。

---

## 三、四个版本演进关系

| 维度 | GoodHSI (v1) | GoodHSI_v2 | GoodHSI_v3 | cls_benchmark |
|---|---|---|---|---|
| **目标任务** | 质量评估 + 退化诊断 | 三任务 (恢复+分类+IQA) | 双任务 (恢复+分类) | 分类专项对照 |
| **主模型** | DPP v2 (SS-DiT) | TriHSI | TriHSIDual | 10 个 baseline |
| **分类头** | NoiseHead (11 类) | ShallowClsHead (13 类) | ClsEncoder 2D/3D (13 类) | 各模型自带 head |
| **IQA** | 双轨 L2 退化分数 | IQAHead 单分数 | 无 | 无 |
| **骨干** | SS-DiT (4 block) | SS-UNet | SS-UNet Dual + FiLM | 各 SOTA 网络 |
| **参数量** | 6.19 M ~ 20.4 M | 7–9 M | 9.29 M (3D 版) | 0.12 M ~ 135.8 M |
| **训练规模** | 2–8×A800 DDP | 8×A800 DDP | 2–4 GPU DDP | 4×A800 并行 |
| **最佳 F1** | — | — | **0.658** (13 类) | **0.826** (12 类, MambaHSI+) |
| **最佳 PSNR** | — | — | **33.22 dB** | — (无重建任务) |

---

## 四、关键技术要点

1. **CWPE（连续波长位置编码）**：统一支持 16–204 波段异构输入，无需固定通道数。
2. **SS-DiT / SS-UNet**：Swin 空间注意力 + Channel 光谱注意力的混合骨干。
3. **双轨解耦**：空间 / 光谱退化独立预测，提升可解释性。
4. **Loss Warmup**：线性渐入辅助损失，避免阶段切换梯度突变。
5. **3D 分类编码器**：直接在原始 HSI 上做 3D Conv，保留光谱维细节（v3 核心突破）。
6. **FiLM 多尺度注入**：分类特征通过仿射变换调制重建骨干多层特征，信息流严格单向。
7. **退化生成管线**：12 种算子随机级联 1–3 种，模拟真实复合退化。

---

## 五、各版本最佳成绩快览

### v3 主 baseline (Exp 2 — 3D ClsEncoder)
- F1 = **0.658**（13 类宏平均）/ ≈ 0.713（12 有效类均值）
- PSNR = **33.22 dB** / SAM = 4.90°
- 12 有效类 F1：band_dropout 0.96 → keystone 0.35
- **短板**：smile (0.37) / keystone (0.35) — 亚像素几何

### cls_benchmark 三阶段 sweep (NTIRE, 12 类宏 F1)
- 🥇 MambaHSI+ tuned50 = **0.826**（首次破 v3 baseline）
- 🥈 MambaHSI tuned50 = 0.820
- 🥉 ResNet-50 tuned50 = 0.779

### ablation_sota (ICVL 恢复, 40 测试场景)
- 🥇 SwinIR (RGB) = 38.74 dB / SSIM 0.927 / SAM 3.75°
- 🥈 PromptIR (RGB) = 38.32 dB
- 🥉 MP-HSIR (HSI 专用) = 37.86 dB

---

## 六、文档分布速查

| 文档 | 位置 | 类型 |
|---|---|---|
| 项目原始总结 | `code1/GoodHSI_总结.md` | 原始 |
| v1 方法论与设计 | `01_GoodHSI_v1/method_overview.md` 等 10 篇 | 直接复制 |
| v2 架构概要 | `02_GoodHSI_v2/README.md` | **总结生成** |
| v3 实验记录 | `03_GoodHSI_v3/experiment_log.md` | 直接复制 |
| 分类基准最终结果 | `04_cls_benchmark/FINAL_RESULTS.md` | 直接复制 |
| 问题与方案分析 | `04_cls_benchmark/PROBLEM_AND_SOLUTIONS.md` | 直接复制 |
| PPUG 快速验证 | `04_cls_benchmark/rapid_validation_RESULTS.md` | 直接复制 |
| SOTA 恢复对照 | `05_ablation_sota/README.md` + `results.md` | 直接复制 |
| 长期记忆 (6 篇) | `06_memory_backup/goodhsi_*.md` | 直接复制 |
| 实验结果汇总 | `07_experiments/*.md` | **总结生成** |

---

## 七、推荐阅读路径

**第一次读**（按顺序）：
1. 本 README（你正在读）
2. `01_GoodHSI_v1/goodhsi_project_summary.md`（项目最早愿景）
3. `01_GoodHSI_v1/method_overview.md`（v1 完整架构图）
4. `03_GoodHSI_v3/experiment_log.md`（v3 五个 Exp 进展）
5. `04_cls_benchmark/FINAL_RESULTS.md`（最终基准对照）
6. `04_cls_benchmark/PROBLEM_AND_SOLUTIONS.md`（核心瓶颈 smile/keystone 与解决方案路线）

**论文写作背景**：
- `01_GoodHSI_v1/related_work_and_positioning_2026-04-20.md`（投稿定位）
- `06_memory_backup/goodhsi_competitors.md`（IDR/AirNet/PromptIR 对比）
- `06_memory_backup/goodhsi_research_target.md`（三任务路线图）

**核心方法论**：
- `06_memory_backup/goodhsi_subspace_method.md`（HSI 低秩子空间分解，论文 claim）
- `06_memory_backup/goodhsi_shallow_cls_deep_denoise.md`（浅分类/深去噪结构性解耦）
- `06_memory_backup/goodhsi_progressive_ms.md`（多尺度逐层 tap + inject）
- `06_memory_backup/goodhsi_ppug_rapid_validation_failed.md`（AbS 假设证伪记录）

**短板攻关**（smile / keystone）：
- `04_cls_benchmark/PROBLEM_AND_SOLUTIONS.md` §3-§7
- `04_cls_benchmark/rapid_validation_RESULTS.md`

---

## 八、版本演进总结

项目代表了一个完整的科研迭代周期：

- **v1** 聚焦单一 NR-IQA 任务，建立 SS-DiT 基础架构与 CWPE 光谱适配能力
- **v2** 扩展为三任务端到端，提出单向信息流避免梯度冲突
- **v3** 反思 adapter 对光谱细节的损伤，用 3D Conv 直接处理原始 HSI，在分类与重建上均取得显著提升
- **cls_benchmark** 用 10 个开源 SOTA 网络做横向对照，证明 v3 baseline 的合理性，同时识别出"smile / keystone 亚像素几何"是当前所有方法的共同上限

每个版本针对前一版本的具体瓶颈：
- v1 → v2：解决"任务间梯度冲突"
- v2 → v3：解决"adapter softmax 抹除光谱细节"
- v3 → benchmark：横向验证 + 识别共性瓶颈
- 当前未解决：smile / keystone 亚像素位移的逐样本估计（GAP-pooled 预测器塌缩到人口均值）
