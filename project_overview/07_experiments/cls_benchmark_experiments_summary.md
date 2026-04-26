# GoodHSI cls_benchmark 实验目录速查

> 数据来源：`code1/GoodHSI_cls_benchmark/experiments/` (45 个实验 + 4 个 abs/focus 系列)
> 完整结果分析见：`docs/04_cls_benchmark/FINAL_RESULTS.md`
> 详细问题与方案：`docs/04_cls_benchmark/PROBLEM_AND_SOLUTIONS.md`

---

## 一、实验命名规则

| 后缀 | 配置 | 备注 |
|---|---|---|
| `*_bench` | 20 epoch, adapter mode, lr=1e-3, pos_w=4, 13 类 | 初版基准 |
| `*_native` | 20 epoch, no adapter, 13 类 | 中间迭代 |
| `*_tuned50` | 50 epoch, exclude_clean (12 类), per-model lr/warmup/pos_w | 最终调参 |
| `*_v2/v3` / `*_lr*` | 针对性 retry | 针对崩塌的救援 |
| `*_paratest` | 单 epoch 参数测试 | 验证 forward 通过 |

---

## 二、10 个对照模型实验列表（按最佳 F1 降序）

| 模型 | 最佳 run 目录 | F1 | 参数 | 三阶段 |
|---|---|---:|---:|---|
| 🥇 MambaHSI+ | `mambahsi_plus_tuned50/` | **0.826** | 0.46 M | bench / native / **tuned50** |
| 🥈 MambaHSI | `mambahsi_tuned50/` | **0.820** | 0.12 M | bench / native / **tuned50** |
| 🥉 ResNet-50 | `resnet50_tuned50/` | **0.779** | 23.6 M | bench / native / **tuned50** |
| 4 | TransNeXt-T | `transnext_t_tuned50/` | 0.723 | 28.0 M | bench (崩 0.065) / **tuned50** |
| 5 | ConvNeXt-V2-T | `convnextv2_t_tuned50/` | 0.701 | 27.9 M | bench / native / **tuned50** |
| 6 | Swin-V2-T | `swinv2_t_tuned50/` | 0.697 | 27.7 M | bench / native (kill) / **tuned50** |
| 7 | MANIQA | `maniqa_v2_lr1e5/` | 0.696 | 135.8 M | bench (崩 0.0) / **v2 lr=1e-5** |
| 8 | HybridSN | `hybridsn_tuned50_native/` | 0.690 | 0.42 M | bench / native / tuned50 / **tuned50_native** |
| 9 | LoDa | `loda_v3_lr1e3/` | 0.498 | 118.3 M | bench / tuned50 / v2 / **v3** |
| 10 | SpectralFormer | `spectralformer_tuned50/` | 0.492 | 0.88 M | bench / native / **tuned50** |

每个目录内：`history.json` (per-epoch metrics) + `best.pth` (model weights)。

---

## 三、AbS / PPUG 探索实验

§4.5 AbS 方向的迭代探索（详见 `04_cls_benchmark/PROBLEM_AND_SOLUTIONS.md`）：

| 系列 | 设计 | 结果 |
|---|---|---|
| `abs_v3_lam{00,03,10}` | cls_head 吃 backbone feature, λ_denoise sweep | 缩水, smile 0.18 |
| `abs_v4_lam{00,03,10}` | 去掉所有 AvgPool, 全程 64×64 | F1 ~0.50, smile 0.31 |
| `abs_v5_full` | 真 AbS + 可微物理算子 (12 类各自的 G_k) | 0.495 (FAIL) |
| `focus_absv5` | AbS v5 fine-tune | 持平 baseline |
| `focus_phasecorr` | 跨波段差分 + phase correlation | 探索 smile/keystone 物理直觉 |
| `focus_mambahsiplus` | 当前最强 backbone 的 deeper 训练 | 接近上限 |

→ AbS 假设 H1 (smile ≥ 0.70) **未通过**。详见 `04_cls_benchmark/rapid_validation_RESULTS.md`。

---

## 四、`rapid_validation/` PPUG 子项目

**位置**：`code1/GoodHSI_cls_benchmark/rapid_validation/`
**目的**：快速验证"物理参数化生成器 (PPUG) 能突破 smile/keystone F1 天花板"

```
rapid_validation/
├── RESULTS.md          # → docs/04_cls_benchmark/rapid_validation_RESULTS.md
├── code/
│   ├── data.py
│   ├── physics_ops.py  # 12 类可微物理算子 (smile=grid_sample, blur=gaussian_kernel...)
│   ├── models.py       # baseline_cls / abs_residual / ppug_learned / ppug_physics
│   ├── train.py
│   ├── run_all.py
│   ├── analyze.py
│   ├── diagnose.py
│   └── smoke_test.py   # 与 scipy 参考到 5 位小数一致
├── experiments/        # 4 cfg × 3 seeds = 12 runs (history.json each)
│   ├── cache_samples.npz       # 2000 × 31 × 64 × 64
│   ├── cache_cascade1.npz
│   └── summary.csv
└── logs/
```

**4 模型 × 3 seeds 结果**：

| 模型 | macro F1 | smile | keystone | params |
|---|---:|---:|---:|---:|
| baseline_cls | **0.520 ± 0.008** | 0.309 | 0.239 | 0.35 M |
| abs_residual (v4-like) | 0.516 ± 0.010 | **0.313** | **0.246** | 0.44 M |
| ppug_learned | 0.433 ± 0.007 | 0.249 | 0.264 | 0.84 M |
| ppug_physics | 0.495 ± 0.013 | 0.301 | 0.182 | 0.69 M |
| ppug_physics + oracle x̂ | 0.480 | 0.29 | 0.30 | — |

**判定**：H1 (smile ≥ 0.70) **FAIL**, H2 (物理 > 学习式) **FAIL**, H3 (macro 不崩) PASS。

---

## 五、产出物索引

| 文件 | 内容 |
|---|---|
| `experiments/<exp_name>/history.json` | 每个实验的 per-epoch metrics + per-class F1 |
| `experiments/<exp_name>/best.pth` | 最佳 epoch 模型权重 |
| `logs/<exp_name>.log` | 训练 stdout |
| `logs/summary_<suffix>.csv` | 自动生成的对照表（含 best_F1, params, wallclock） |
| `rapid_validation/experiments/summary.csv` | PPUG 4 cfg × 3 seeds 汇总 |
| `rapid_validation/experiments/cache_*.npz` | 2000 patch × 31 波段缓存（cascade 1-3） |

---

## 六、相关文档交叉引用

- **基准最终结果**：`docs/04_cls_benchmark/FINAL_RESULTS.md`
- **问题与方案路线**：`docs/04_cls_benchmark/PROBLEM_AND_SOLUTIONS.md`
- **PPUG 假设证伪**：`docs/04_cls_benchmark/rapid_validation_RESULTS.md`
- **cls_benchmark 项目说明**：`docs/04_cls_benchmark/00_README.md`
- **长期记忆**：`docs/06_memory_backup/goodhsi_ppug_rapid_validation_failed.md`
