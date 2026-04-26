# DPP v2: 连续退化建模 + 图像空间重建 + 噪声类型预测

## 1. 核心思想

将 DPP 从单点退化建模推广到**连续退化谱建模**，借鉴 OT-CFM 连续路径监督：

```
任意退化程度 x_t → 图像空间重建 + 退化类型判别 + 空间/光谱双分量解释
```

> [!IMPORTANT]
> 这**不是 DDPM**。没有 beta-schedule、不预测 epsilon、不需要多步反向采样。
> 核心是：在退化-干净连续路径上，学习**图像空间残差重建**。

---

## 2. 路径构造与重建目标

### 2.1 连续退化路径 (OT-CFM 线性插值)

```python
x_t = (1 - t) * degraded + t * clean      # t=0: 完全退化, t=1: 完全干净
```

### 2.2 t 的采样策略

使用 **Beta(0.5, 1.0)** 偏向低 t 采样，让模型在推理点 t=0 附近获得更多训练样本。

```python
t = torch.distributions.Beta(0.5, 1.0).sample((B,))
# 期望值 E[t] ≈ 0.333, 偏向低 t
```

### 2.3 图像空间残差重建

模型学习目标是**从 x_t 重建 clean**（在图像空间），通过**残差 skip connection**：

```python
reconstructed = x_t + residual
# 理想的 residual = clean - x_t = (1-t) * (clean - degraded)
```

残差架构的优势：
- 模型只需学"如何修正退化"，不需从零生成整张图
- 初始 residual ≈ 0 时，reconstructed ≈ x_t，是安全的起点
- 与 ResNet 残差学习理念一致

---

## 3. 模型结构

### 3.1 完整数据流

```
(x_t, wavelengths, t)
        │
   ① SpectralAdapter (t-agnostic, 纯波长重采样)
   [B, C_in, H, W] ──→ adapter_feat [B, 128, H, W]
        │
   ② SS-DiT Backbone (8× SSDiTBlock, t 通过 AdaLN-Zero 注入)
   adapter_feat ──→ backbone_out [B, 128, H, W]
        │
        ├───────────────┬───────────────┐
        ▼               ▼               ▼
   ③ SpatialHead   SpectralHead    NoiseHead
   (2D Conv 3×3)   (1D Conv k=5)   (GAP+MLP)
        │               │               │
     g_space         g_spec        noise_logits
   [B,128,H,W]    [B,128,H,W]      [B,11]
        │               │
        └───────┬───────┘
                ▼
         corr_pred = g_space + g_spec    ← 零初始化, 从0开始
         [B, 128, H, W]
                │
                ▼
   ④ feat_clean_pred = adapter_feat + corr_pred
                │
   ⑤ SpectralDecoder (反向交叉注意力)  ← 输出零初始化
   [B, 128, H, W] ──→ residual [B, C_in, H, W]
                │
   ⑥ reconstructed = x_t + residual     ← 残差 skip connection
   [B, C_in, H, W]
```

### 3.2 关键设计决策

#### 为什么 t 不进 SpectralAdapter

SpectralAdapter 的职责是波长空间的几何重采样（C_in → C_anchor=128），与退化程度无关。如果 Adapter 能看到 t，会学到捷径：按 (1-t) 缩放输出来逃避真正理解退化。

#### 零初始化原则（AdaLN-Zero 扩展）

| 组件 | 零初始化 | 效果 |
|:----:|:-------:|:----:|
| SSDiTBlock 的 AdaLN gate | ✅ | Block 初始 ≈ identity |
| SpatialHead 最后一层 Conv2d | ✅ | g_space 初始 = 0 |
| SpectralHead 最后一层 Conv1d | ✅ | g_spec 初始 = 0 |
| Decoder output_mlp 最后一层 | ✅ | residual 初始 = 0 |

初始状态：corr_pred=0 → feat_clean_pred=adapter_feat → residual≈0 → reconstructed≈x_t。
模型从安全基线开始，逐步学习有意义的修正。

---

## 4. 各模块详细设计

### 4.1 SpectralAdapter（光谱适配器）

**文件**: `code/models/spectral_adapter.py`

将异构相机的不同波段数 (16~204 维) 统一映射到 C_anchor=128 维。

```
输入波长 [C_in] ──→ CWPE编码 ──→ K [C_in, d_model=64]
锚点波长 [128]  ──→ CWPE编码 ──→ Q [128, d_model=64]
像素光谱 [C_in] ──→ value_proj ──→ V [C_in, d_model=64]

attn = softmax(Q @ K^T / √d)     # [128, C_in] 仅依赖波长, 可复用
output = attn @ V → LayerNorm → MLP → [128]
```

特点：
- 注意力权重只依赖波长，与像素值无关 → 同一波长可缓存
- 锚点波长是可学习参数，非均匀初始化（VIS 60%, NIR 40%）
- 分块处理 (chunk_size=4096) + gradient checkpointing 控制显存

### 4.2 SS-DiT Backbone

**文件**: `code/models/ssdit.py`

```
adapter_feat
    │
    ├──→ Stem (depthwise 3×3 + pointwise 1×1) ──→ + 残差连接
    │
    ▼
    SSDiTBlock × 8 (交替 regular/shifted window)
    │
    每个 Block 内部:
    │  ├── GroupNorm → AdaLN(t) → WindowSpatialAttn(w=8) → ×gate → +残差
    │  ├── GroupNorm → AdaLN(t) → ChannelSpectralAttn → ×gate → +残差
    │  └── GroupNorm → GatedFFN (SimpleGate) → +残差
    │
    ▼
    final_norm → backbone_out
```

核心因式分解：
- **WindowSpatialAttention** — 检测局部空间退化 (模糊/噪声), O(w²·N)
- **ChannelSpectralAttention** — 检测光谱退化 (smile/条纹), O(C²)
- **AdaLN-Zero** — 时间步 t 通过 6 个调制参数注入 (shift, scale, gate) × 2
- **Stem 残差连接** — 保持 backbone 输出与 adapter_feat 在同一特征空间

### 4.3 双轨预测头

**文件**: `code/models/heads.py`

| 头 | 结构 | 敏感退化类型 |
|:--:|:----:|:----------:|
| SpatialHead (G_space) | 2D Conv3×3 ×2 + Conv1×1 | 模糊/死像元/下采样 |
| SpectralHead (G_spec) | 1D Conv k=5 ×2 + Conv1×1 | 光谱串扰/smile/keystone |

```python
corr_pred = g_space + g_spec   # 特征空间修正量
```

- 最后一层零初始化，确保 corr_pred 从零开始
- SpectralHead 将空间维度折叠为 batch，沿 C_anchor 维度做 1D 卷积

### 4.4 噪声类型预测头

**文件**: `code/models/noise_head.py`

```python
backbone_out → AdaptiveAvgPool2d(1) → MLP(128→128→128→11) → logits
```

预测 11 种退化类型的 multi-label logits。

### 4.5 SpectralDecoder（光谱解码器）

**文件**: `code/models/spectral_decoder.py`

与 SpectralAdapter **Q/K 对调**的反向交叉注意力：

| | Encoder (Adapter) | Decoder |
|:--|:--|:--|
| Q | CWPE(anchor_wav) [128, d] | CWPE(input_wav) [C_in, d] |
| K | CWPE(input_wav) [C_in, d] | CWPE(anchor_wav) [128, d] |
| V | value_proj(pixels) | value_proj(features) |
| 输出 | [128, H, W] | [C_in, H, W] |

- 共享 CWPE 和 anchor_wavelengths（detach，防止 decoder 梯度污染 adapter）
- 输出层零初始化 → 初始 residual ≈ 0
- 分块处理 + gradient checkpointing

---

## 5. 损失函数 (3 项)

```python
total = L_recon + α · noise_w · L_noise + β · ortho_w · L_ortho
```

### 5.1 各项定义

| 损失 | 公式 | 空间 | 作用 |
|:----:|:----:|:----:|:----:|
| **L_recon** | Charbonnier(reconstructed, clean) | 图像空间 | 端到端重建（主 Loss） |
| **L_noise** | (1-t)·BCE(noise_logits, y) | 分类空间 | 退化类型判别（辅助） |
| **L_ortho** | \|cos(g_space, g_spec)\| | 特征空间 | 双轨解耦约束（辅助） |

### 5.2 Charbonnier Loss

```python
L_recon = √((reconstructed - clean)² + ε).mean()    # ε = 1e-6
```

比 MSE 更鲁棒：对大误差梯度有界（不会爆），对小误差梯度不消失。

### 5.3 Loss Warmup（渐进式启用）

取代分阶段训练，通过权重线性渐入平滑引入辅助 loss：

| Epoch 区间 | L_recon | L_noise (α=0.1) | L_ortho (β=0.01) |
|:----------:|:-------:|:----------------:|:-----------------:|
| 1 ~ 14 | ✅ 全权重 | ❌ weight=0 | ❌ weight=0 |
| 15 ~ 29 | ✅ | 🔺 0→1 线性渐入 | ❌ (epoch 20 开始) |
| 20 ~ 34 | ✅ | 🔺 继续 | 🔺 0→1 线性渐入 |
| 35+ | ✅ | ✅ 满权重 | ✅ 满权重 |

> [!IMPORTANT]
> 即使 weight=0，L_noise 和 L_ortho 仍然被计算（前向传播），确保 DDP 下所有参数参与计算图，避免 allreduce hang。

---

## 6. 退化算子设计 (11 种)

训练数据通过 `CompositeDegradation` 在线生成：每次随机抽取 1~3 种算子级联施加，自动产生 multi-hot 标签 `y ∈ {0,1}^11`。

| 类别 | 索引 | 算子名 | 物理含义 | 参数范围 |
|:-----|:-----|:-------|:---------|:---------|
| **P_optics** | 0 | gaussian_blur | 离焦/运动模糊 | σ ∈ [0.5, 5.0] |
| | 1 | downscale | 分辨率损失 | scale ∈ {2, 3, 4} |
| | 2 | illumination | 全局光照偏移 | shift ∈ [-0.2, 0.2] |
| **P_sensor** | 3 | gaussian_noise | 加性读出噪声 | σ ∈ [0.01, 0.1] |
| | 4 | poisson_noise | 光子散粒噪声 | scale ∈ [0.5, 5.0] |
| | 5 | dead_pixels | 死像元 | ratio ∈ [0, 0.5%] |
| | 6 | stripe_noise | 条纹噪声 | intensity ∈ [0.05, 0.3] |
| | 7 | impulse_noise | 椒盐脉冲噪声 | ratio ∈ [0.1%, 2%] |
| **P_hsi** | 8 | spectral_smooth | 光谱串扰 | σ ∈ [0.3, 3.0] |
| | 9 | smile | Smile 畸变 | shift ∈ [0, 2.0] px |
| | 10 | keystone | Keystone 畸变 | shift ∈ [0, 2.0] px |

### 与双轨头的对应关系

| 退化类别 | 主要影响 | 期望响应头 |
|:---------|:---------|:----------|
| P_optics (blur/downscale/illumination) | 空间结构 | g_space |
| P_sensor (noise/dead_pixels/stripe) | 空间+光谱 | g_space + g_spec |
| P_hsi (spectral_smooth/smile/keystone) | 光谱结构 | g_spec |

---

## 7. 训练配置

### 7.1 当前参数 (`configs/default.yaml`)

```yaml
model:
  c_anchor: 128
  d_model: 64
  n_heads: 4              # Adapter CrossAttention
  backbone:
    n_blocks: 8            # 8 层 SSDiTBlock
    n_heads: 8             # Backbone Attention
    window_size: 8
    ffn_expansion: 2

training:
  epochs: 100
  lr: 1e-4                 # effective = lr × world_size = 4e-4
  alpha: 0.1               # L_noise 权重
  beta: 0.01               # L_ortho 权重
  grad_clip: 1.0
  warmup_epochs: 5         # LR 线性 warmup

data:
  batch_size: 4            # per GPU
  gradient_accumulation_steps: 2   # 等效 batch=8 per GPU, 全局=32
  patch_size: 128
```

### 7.2 模型参数量

| 模块 | 参数量 |
|:----:|:-----:|
| SpectralAdapter | 21K |
| TimeEmbedding | 33K |
| SS-DiT Backbone (8 blocks) | 2,744K |
| SpatialHead | 312K |
| SpectralHead | 83K |
| NoiseHead | 34K |
| SpectralDecoder | 17K |
| **总计** | **3.24M** |

### 7.3 训练循环伪代码

```python
for epoch in range(1, 101):
    for batch in train_loader:
        for group in batch["groups"]:    # 按 C_in 分组
            # 1. 采样 t, 构造 x_t
            t = Beta(0.5, 1.0).sample((B,))
            x_t = (1 - t) * degraded + t * clean

            # 2. 端到端前向
            output = model(x=x_t, wavelengths=wav, t=t, return_recon=True)

            # 3. 计算 loss
            L_recon = charbonnier(output["reconstructed"], clean)
            L_noise = weighted_bce(output["noise_logits"], labels, t)
            L_ortho = cosine_orthogonality(output["g_space"], output["g_spec"])

            noise_w = warmup_weight(epoch, noise_start=0.15, noise_end=0.30)
            ortho_w = warmup_weight(epoch, ortho_start=0.20, ortho_end=0.35)
            total = L_recon + 0.1 * noise_w * L_noise + 0.01 * ortho_w * L_ortho

        # 梯度累积 + AMP + grad_clip
        scaler.scale(total).backward()
        if is_update_step:
            clip_grad_norm_(1.0)
            optimizer.step()
```

---

## 8. 推理流程

### 输入

```python
t = 0, x_t = test_image, wavelengths
```

### 输出 (双模式)

| 输出 | 形状 | 含义 |
|:-----|:-----|:-----|
| quality_score | [B] | 全局退化分数 = ‖corr_pred‖₂ 均值 |
| spatial_heatmap | [B, H, W] | 空间退化强度 = ‖g_space‖₂ |
| spectral_heatmap | [B, H, W] | 光谱退化强度 = ‖g_spec‖₂ |
| noise_logits | [B, 11] | 11 种退化类型概率 |
| reconstructed | [B, C_in, H, W] | 恢复图像 (可选) |

**质量评估模式** — 特征空间取范数：
```python
quality_score = corr_pred.norm(dim=1).mean()
```

**图像恢复模式** — 通过 Decoder 解码：
```python
reconstructed = x_t + decoder(adapter_feat + corr_pred, wavelengths)
```

---

## 9. 跨光谱范围适配

### 9.1 数据集异构性

| 数据集 | 波段数 | 波长范围 | 组 |
|:-------|:------:|:-------:|:--:|
| NTIRE/Harvard | ~31 | 400-700nm | VIS |
| Tokyo Tech | 31 | 360-1046nm | VIS |
| HyTexiLa | 186 | 400-1000nm | VISNIR |
| LibHSI | 204 | 400-1000nm | VISNIR |

### 9.2 适配机制

| 层级 | 机制 | 解决什么问题 |
|:-----|:-----|:------------|
| 输入层 | CWPE 连续编码 (350-1100nm) | 接受任意波长 |
| 适配层 | CrossAttention + 非均匀锚点 | 任意 C_in → 统一 C_anchor=128 |
| 数据层 | 光谱随机裁剪增强 (prob=0.5) | 模拟不同光谱配置 |
| Batch 层 | 按 C_in 分组 collate | 同一 batch 内混合异构数据 |

---

## 10. 训练问题修复记录

### v1 训练问题（已修复）

| 问题 | 症状 | 根因 | 修复 |
|:-----|:-----|:-----|:-----|
| L_recon 卡在 ~0.040 | Decoder 输出 residual ≈ 0 | Heads 默认初始化污染 decoder 输入 | 零初始化 heads 最后一层 |
| Decoder 不学习 | PSNR 不提升 | Decoder output_mlp 默认初始化 | 零初始化 output_mlp 最后一层 |
| NaN 爆炸 (epoch 12) | 训练崩溃 | alpha=1.0 使 L_noise 占 80% 梯度 | alpha 降至 0.1 + 推迟 warmup |
| 特征空间不匹配 | corr_pred 加到 adapter_feat 无效 | Backbone stem 无残差连接 | stem 加残差 |
| Backbone 容量不足 | 感受野有限 | 只有 4 层 block | 增加到 8 层 |

---

## 11. 论文表述建议

> 我们借鉴 OT-CFM 的连续路径监督思想，将 DPP 从单点退化建模推广到连续退化谱建模。
> 模型采用图像空间残差重建架构，通过 SpectralAdapter 统一异构光谱输入，
> SS-DiT Backbone 因式分解空间-光谱注意力并注入退化程度条件，
> 双轨预测头分离空间/光谱退化分量并约束正交性，
> 噪声类型预测头实现细粒度退化成因解释。
> 通过连续波长位置编码与光谱随机裁剪增强，模型可用同一套权重适配
> 350-1100nm 范围内任意光谱配置的异构高光谱数据。
