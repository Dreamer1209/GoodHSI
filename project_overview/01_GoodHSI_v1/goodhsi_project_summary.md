# GoodHSI 项目总结 — DPP (Dense Physical Prompting)

## 一句话概括

一个 **无参考高光谱图像质量评估 (NR-IQA)** 框架，能给出像素级诊断热力图（哪个位置、哪个波段、什么类型的退化），而非传统方法的"黑盒全局分数"。

---

## 核心创新点

| 创新 | 描述 |
|:--|:--|
| **物理几何建模** | 将退化建模为隐空间中的几何位移，而非端到端黑盒回归 |
| **双轨解耦** | `G_space`（空间退化）和 `G_spec`（光谱退化）分离预测，输出可解释的诊断热力图 |
| **PIEBlock 三路探针** | 光谱微分卷积 + Involution + 波段自注意力，各有物理依据 |
| **连续波长适配 (CWPE)** | 将 16~128 波段的异构输入统一到 256 维特征空间，支持跨相机泛化 |
| **等变训练** | 自监督式训练：干净图 + 在线随机退化 → 学习退化位移 → 无需人工标注 |

---

## 架构流水线

```mermaid
graph LR
    A["HSI 输入<br/>[B, C_in, H, W]"] --> B["SpectralAdapter<br/>CWPE + CrossAttention"]
    B --> C["PIE Backbone<br/>4× PIEBlock"]
    C --> D["G_space<br/>(2D Conv)"]
    C --> E["G_spec<br/>(1D Conv)"]
    D --> F["空间退化热力图<br/>‖G_space‖₂"]
    E --> G["光谱退化热力图<br/>‖G_spec‖₂"]
    F --> H["全局质量分数"]
    G --> H
```

### 各模块详解

#### 1. SpectralAdapter — [spectral_adapter.py](file:///hpc2hdd/home/ywen196/code1/GoodHSI/code/models/spectral_adapter.py)

- **输入**: `[B, C_in, H, W]` + 波长向量 `[C_in]`
- **输出**: `[B, 256, H, W]`
- 用 CWPE 对锚点波长和输入波长做位置编码，再通过交叉注意力完成光谱重采样
- 注意力权重仅依赖波长（与像素值无关），可缓存加速推理
- 锚点波长可学习

#### 2. PIE Backbone — [backbone.py](file:///hpc2hdd/home/ywen196/code1/GoodHSI/code/models/backbone.py)

4 层 PIEBlock 堆叠，每层包含三路探针 + 门控融合 + FFN：

| 探针 | 算子 | 物理依据 |
|:--|:--|:--|
| ① 光谱完整性 | 可学习微分卷积（物理初始化 [-0.5, 0, 0.5]） | 求导 = 卷积，与 ∇λ Loss 闭环 |
| ② 空间完整性 | Involution（内容自适应核） | 退化非均匀 → 位置自适应 |
| ③ 跨维度一致性 | 波段自注意力 | 比较波段间空间特征"谁不合群" |

- **无全局池化 (GAP)**，保留全部空间光谱维度
- 提供 CNN3D 消融基线（0.66M 参数 vs PIE 2.53M）

#### 3. 双轨预测头 — [heads.py](file:///hpc2hdd/home/ywen196/code1/GoodHSI/code/models/heads.py)

- `SpatialHead`: 2D Conv → 空间退化位移 `[B, D, H, W]`
- `SpectralHead`: 1D Conv 沿光谱维 → 光谱退化位移 `[B, D, H, W]`（分块避免 OOM）
- `DegradationClassifier`: 从双轨输出预测退化类型（multi-label）

---

## 损失函数 — [equivariant_loss.py](file:///hpc2hdd/home/ywen196/code1/GoodHSI/code/losses/equivariant_loss.py)

$$\mathcal{L}_{total} = \underbrace{\|z^{clean} - (z^{deg} - g_{space} - g_{spec})\|^2}_{\text{等变 MSE}} + \beta \underbrace{|\cos(g_{space}, g_{spec})|}_{\text{正交正则化}} + \gamma \underbrace{BCE(logits, labels)}_{\text{退化分类}}$$

> [!IMPORTANT]
> 训练逻辑：干净图和退化图**分别**过同一编码器 → 退化图的特征减去预测的位移应等于干净图的特征。自监督，无需人工质量标注。

---

## 数据管线 — [dataset.py](file:///hpc2hdd/home/ywen196/code1/GoodHSI/code/data/dataset.py)

- **9 种退化算子**：高斯模糊、下采样、光照偏移、高斯/泊松噪声、死像元、条纹噪声、光谱串扰、Smile 畸变、脉冲噪声、Keystone 畸变
- **随机级联控制器**：每次 `__getitem__` 施加 1~3 种随机退化组合
- **双波段均衡** (`DualBandDataset`)：vis (400-700nm) 和 visnir (400-1000nm) 均衡采样
- Memory-mapped 加载 + 128×128 patch 裁剪 + 空间增强

### 支持的数据集

| 数据集 | 波段数 | 波长范围 |
|:--|:--|:--|
| NTIRE | ~31 | 400-700nm |
| Tokyo Tech | 61/128 | 360-1046nm |
| Harvard | ~31 | 400-700nm |
| HyTexiLa | ~186 | 400-1000nm |
| LibHSI | ~204 | 400-1000nm |

---

## 项目进度

项目按 5 阶段规划（见 [plan.md](file:///hpc2hdd/home/ywen196/code1/GoodHSI/plan.md)）：

| 阶段 | 内容 | 状态 |
|:--|:--|:--|
| Phase 1 | 数据基座与工程底座 | 代码已完成，数据待下载 |
| Phase 2 | 核心引擎与数学算子 | ✅ 代码已完成 |
| Phase 3 | 模型训练与可视化验证 | 待启动 |
| Phase 4 | 基线对比与下游验证 | 待启动 |
| Phase 5 | 论文撰写 | 待启动 |

### 已识别的高危风险

1. **CWPE 物理幻觉** — 交叉注意力可能"抹平"尖锐吸收峰
2. **∇λ 梯度爆炸** — 离散差分放大噪声导致 NaN
3. **双轨特征纠缠** — 空间/光谱解耦可能失败

> [!NOTE]
> 已设计了 3 个 PoC 验证方案（在 `POC/` 目录），用于逐一排除风险。

---

## 配置要点 — [default.yaml](file:///hpc2hdd/home/ywen196/code1/GoodHSI/code/configs/default.yaml)

| 参数 | 值 | 说明 |
|:--|:--|:--|
| `c_anchor` | 256 | 统一的光谱特征维度 |
| `backbone.type` | `pie` | 主模型（消融用 `cnn3d`） |
| `backbone.n_blocks` | 4 | PIEBlock 层数 |
| `patch_size` | 128 | 训练 patch 大小 |
| `batch_size` | 2 | 每组 2 个 patch |
| `epochs` | 200 | 总训练轮数 |
| `lr` | 1e-4 | 学习率 |
| `beta` | 0.01 | 正交约束权重 |
| `grad_clip` | 1.0 | 梯度裁剪 |

---

## 文件结构速查

```
GoodHSI/
├── code/
│   ├── models/
│   │   ├── cwpe.py              # 连续波长位置编码
│   │   ├── spectral_adapter.py  # 光谱适配器 (CWPE + CrossAttn)
│   │   ├── backbone.py          # PIE 骨干 + CNN3D 基线
│   │   ├── heads.py             # 双轨预测头
│   │   └── dpp_model.py         # 完整模型组装
│   ├── data/
│   │   ├── degradations.py      # 9 种退化算子
│   │   └── dataset.py           # 数据加载器
│   ├── losses/
│   │   └── equivariant_loss.py  # 等变损失函数
│   ├── utils/                   # 评估指标 + 可视化
│   ├── configs/default.yaml     # 全局配置
│   ├── train.py                 # 训练入口
│   └── test.py                  # 推理入口
├── plan.md                      # 5 阶段项目计划
├── POC/                         # 可行性验证实验
├── clean_data.py                # 数据清洗脚本
└── data/                        # 数据目录
```
