# GoodHSI v2 (TriHSI) — 三任务端到端

> 目录：`code1/GoodHSI_v2/`
> 状态：v2 文件夹**没有 docs/ 子目录**，本文档基于源码 (`train.py`, `models/*`, `scripts/*`) 总结生成。
> 时间：2026-04-20 ~ 2026-04-22 (后被 v3 接替)

---

## 一、定位

v2 是 v1 → v3 之间的过渡版本，**首次把三任务（恢复 + 分类 + IQA）整合到单一端到端框架**。
v2 的核心理念是 **"单向信息流"**：classifier 提取 z_d → 通过 AdaLN 单向注入 backbone（不回流），
backbone 输出供 IQA 消费，从结构上切断任务间梯度冲突。

---

## 二、架构

```
DualSpectralAdapter ┬─► ShallowClsHead ──► z_d (退化嵌入) + cls_logits
                    │         │
                    │         └── AdaLN 单向注入 ──► SSUNetBackbone ──► IQAHead
                    └──────────────────────────────►       │
                                                      重建输出 (SpectralDecoder)
```

### 模块清单
| 模块 | 文件 | 说明 |
|---|---|---|
| `DualSpectralAdapter` | `models/spectral_adapter.py` (从 v1 复用) | CWPE + 双头 (image / noise) 路由 |
| `ShallowClsHead` | `models/cls_head.py` | 浅层分类头 (13 类多标签) |
| `IQAHead` | `models/iqa_head.py` | 单分数质量评估头 |
| `TriHSIModel` | `models/trihsi.py` | 整体组装 |
| 训练入口 | `train.py` | DDP, 8×A800 |
| Sweep 脚本 | `scripts/run_sweep.sh` | 4 配置 × 2 GPU 并行 |

---

## 三、核心设计

### 1. 单向信息流（核心理念）
- 分类支用浅层 adapter feature 提取 `z_d`
- `z_d` 通过 AdaLN 单向调制 backbone（**zero-init gate** → 训练初期不干扰去噪）
- IQA 消费 backbone 输出（不引入新特征提取支路）
- **目的**：切断任务间梯度冲突，独立训练三路

### 2. DualSpectralAdapter (复用 v1)
- 新增 `encode_image_only` / `encode_noise_only` 接口
- 用于 Classifier-Free Guidance（推理时双路并行）

### 3. 多任务损失
```
L = λ_rec·L_rec + λ_sam·L_sam + λ_cls·L_cls + λ_int·L_int + λ_iqa·L_iqa
```

| 损失 | 权重 | 形式 |
|---|---|---|
| `L_rec` (Charbonnier) | 1.0 | reconstructed vs clean |
| `L_sam` | 0.1 | 光谱角余弦差 |
| `L_cls` (BCE) | 0.3 / 1.0 (sweep) | 13 类多标签, pos_weight=4 |
| `L_int` (IAW-L1) | 0.1 | 连续强度回归 |
| `L_iqa` (MSE) | 0.1 | quality target = 1 − mean(deg_labels) |

### 4. 推理路径（`train.py`）
- 训练时：`out = model(x=degraded, wavelengths=wav, clean=clean)` 三路同时
- 验证时：`out = model(x=degraded, wavelengths=wav)`（不需 clean）

---

## 四、Sweep 实验设计

`scripts/run_sweep.sh` 启动 4 路并行：

| Config | 样本数 | λ_cls | GPU |
|---|---|---|---|
| A_cls0.3_s200 | 200 | 0.3 | 0,1 |
| B_cls1.0_s200 | 200 | 1.0 | 2,3 |
| C_cls0.3_s100 | 100 | 0.3 | 4,5 |
| D_cls1.0_s100 | 100 | 1.0 | 6,7 |

**统一超参**：`epochs=20`, `batch=16`, `lr=1e-3`, `patch=64`, AdamW + Cosine

> ⚠️ `experiments/` 目录在归档时为空，sweep 结果未保留——v2 的训练在 v3 接手前未充分迭代。

---

## 五、与 v1 / v3 的关系

| 维度 | v1 | **v2** | v3 |
|---|---|---|---|
| 任务数 | 2 (IQA + 退化诊断) | **3 (恢复 + 分类 + IQA)** | 2 (恢复 + 分类) |
| Classifier 输入 | bottleneck deep feat (失败) | adapter shallow feat | **原始 x，3D Conv** |
| Backbone | SS-DiT | SS-UNet | SS-UNet Dual + FiLM |
| 损失项 | L_recon + L_sam + L_noise | L_rec + L_sam + L_cls + L_int + L_iqa | L_rec + L_sam + L_cls |
| 信息流 | 全连接 (有梯度冲突) | **单向 z_d → AdaLN** | 单向多尺度 FiLM |

**v2 → v3 的关键反思**：
- v2 的 ShallowClsHead 仍走 adapter，但 adapter 的 **softmax 加权抹除了光谱维细节**
- v3 把 cls encoder 改为 **直接吃原始 x、用 3D Conv**，绕过 adapter 的"光谱压缩"

---

## 六、文件清单

```
GoodHSI_v2/
├── data/                     # NTIRE 数据 (训练管线)
├── models/
│   ├── trihsi.py            # 整体模型
│   ├── cls_head.py          # 浅层分类头
│   ├── iqa_head.py          # 单分数 IQA 头
│   ├── spectral_adapter.py  # 复用 v1 的 DualSpectralAdapter
│   └── ssunet.py            # 骨干
├── experiments/              # (空，已被 v3 接管)
├── scripts/
│   └── run_sweep.sh         # 4 配置并行 sweep
└── train.py                  # DDP 训练入口
```

---

## 七、未解决问题（已被 v3 接续）

1. **adapter 抹除光谱细节** → v3 改用 3D Conv 在原始 x 上做分类
2. **IQA 自监督信号过弱** → v3 直接放弃 IQA，专注分类 + 重建
3. **三任务联合训练时方差大** → v3 用 FiLM 多尺度注入做更细粒度的耦合控制
