# Noise Classification — 调研、诊断与架构演进记录

> **文档目的**: 记录 NoiseHead/NoiseEncoder/DegradationEncoder 从设计到落地的完整过程，
> 包括失败的尝试、关键发现、实验数据和最终方案的设计动机。

---

## 1. 初始设计: NoiseHead (exp_v5)

### 1.1 设计思路

- 在 SS-UNet backbone 的 **bottleneck** 层提取特征
- 用 Query Attention 做多标签分类（11 类退化算子）
- 目标: 分类噪声类型 → 辅助修复

### 1.2 失败现象

| 指标 | 值 | 备注 |
|------|-----|------|
| Noise-F1 | **0.0000** | 始终为 0，全预测负类 |
| PSNR | ~29 dB | 修复能力正常 |
| SAM | 正常下降 | backbone 正常训练 |

### 1.3 诊断发现

1. **Bottleneck 特征缺乏退化区分度**
   - cosine 相似度 = 1.0 (所有样本方向完全相同)
   - L2 范数差异 < 0.1%
   - 原因: backbone 的 L_recon 驱动特征提取 → 深层特征编码"内容"而非"退化"

2. **隔离实验**: NoiseHead 单独用合成有区分度的特征训练 → F1=1.0 ✅
   - 证明 NoiseHead 架构本身没问题，问题在输入特征

---

## 2. 第二版: NoiseEncoder + AdaLN 注入 (exp_v6)

### 2.1 改进

- 将 NoiseHead 替换为独立的 **NoiseEncoder** (轻量 CNN)
- 输入改为 **adapter_feat** (浅层特征，而非 bottleneck 深层特征)
- noise_emb 通过 **AdaLN** 注入 backbone 每一层
- emb_proj 零初始化，避免训练初期干扰

### 2.2 失败现象

| 指标 | 值 | 备注 |
|------|-----|------|
| Noise-F1 | **0.0000** | 依然为 0 |
| PSNR | 正常上升 | backbone 不受影响 |

### 2.3 诊断发现

**Adapter 特征同样缺乏退化区分度！**

```
实验: 从未训练的 adapter 提取 30 个样本的 GAP 特征
  L2 范数: [162.70, 162.70]  ← 所有样本完全相同!
  std: 0.025
  sklearn 线性分类 F1: 0.0000
  MLP 分类 F1: 0.0000
  MLP + pos_weight=4 F1: 0.2535 (勉强预测，但很差)
```

**根本原因**: SpectralAdapter 的设计目标是"波段对齐"（任意波段 → 64 通道），
它在映射过程中抹平了退化细节。所有图像被映射到几乎相同的表征。

---

## 3. 关键实验: 原始像素 vs Adapter 特征

### 3.1 实验设计

直接用原始退化图像像素训练简单 CNN 分类器，跳过 adapter:

```python
# 80 个 32×32 patch, 31 波段, 随机退化
SimpleCNN(31→64→128→GAP→MLP→11)
```

### 3.2 结果

| 方案 | Ep100 | Ep200 | Ep300 |
|------|-------|-------|-------|
| CNN on raw pixels | 0.07 | 0.19 | **0.39** |
| CNN on raw + pos_weight=4 | **0.39** | 0.37 | **0.43** |

**结论: 从原始像素可以学到噪声分类！**
Adapter 特征 F1=0 vs 原始像素 F1=0.43 → 问题确认在 adapter 层。

---

## 4. 多波段处理: Spectral Projection

### 4.1 问题

HSI 数据波段数不固定 (31, 186, 204...)，CNN 需要固定输入通道数。

### 4.2 解决方案: Pool(16) + Stats(5) = 21 固定通道

```python
def spectral_project(x):
    # x: [B, C_in, H, W], C_in 任意
    
    # 光谱池化: 任意 C_in → 16 通道
    pooled = adaptive_avg_pool1d(x_spectral, 16)
    
    # 光谱统计量: 任意 C_in → 5 通道
    stats = cat([
        mean(dim=C),      # 光谱均值
        std(dim=C),       # 光谱方差 → 噪声强度
        max(dim=C),       # 最大值 → 脉冲噪声
        min(dim=C),       # 最小值 → 死像元
        spectral_grad,    # 相邻波段差异 → smile/keystone
    ])
    
    return cat([pooled, stats])  # [B, 21, H, W]
```

### 4.3 为什么有效

| 统计量 | 捕获的退化信息 |
|--------|--------------|
| `std` | 噪声强度 (gaussian/poisson) |
| `max` | 脉冲噪声 (impulse) 的极端值 |
| `min` | 死像元 (dead_pixels) 的异常低值 |
| `spectral_gradient` | 波段偏移 (smile/keystone)、光谱异常 |
| `pooled` | 保留波段分布的整体形状 |

### 4.4 多数据集验证 (GPU)

从 5 个数据集 (ntire/harvard/tokyotech/hytexila/libhsi) 各取样本:

```
总样本: 720 (30 files × 5 datasets × ~5 patches)
输入: [B, 21, 32, 32] (spectral projected)
模型: CNN 3层 + BatchNorm + SE Channel Attention
```

**结果 (overfit test, 282 样本):**

| 退化类型 | F1 |
|---------|-----|
| dead_pixels | **1.0000** |
| poisson_noise | **0.9907** |
| illumination | **0.9899** |
| gaussian_noise | **0.9828** |
| stripe_noise | **0.9818** |
| smile | **0.9730** |
| gaussian_blur | **0.9709** |
| spectral_smooth | **0.9703** |
| impulse_noise | **0.9703** |
| downscale | **0.9550** |
| keystone | **0.9495** |
| **Macro F1** | **0.9758** |

---

## 5. 最终方案: DegradationEncoder (exp_v7)

### 5.1 架构

```
原始退化 HSI [B, C_in, H, W]  (C_in = 31/186/204)
         ↓
  Spectral Projection (无参数)
    ├── AdaptiveAvgPool → [B, 16, H, W]
    └── Statistics      → [B, 5, H, W]
         ↓
  Concat → [B, 21, H, W]
         ↓
  Residual Conv Encoder (ConvBlock × 3)
    ConvBlock(21→64, ↓2)
    ConvBlock(64→128, ↓4)
    ConvBlock(128→128, ↓8)
    + AdaptiveAvgPool2d(1)
         ↓
  [B, 128]
         ↓
  Channel Attention (SE)
    Linear(128→32) → GELU → Linear(32→128) → Sigmoid
         ↓
     ┌────┴────┐
     ↓         ↓
 Classifier  Emb Proj (零初始化)
  → [B, 11]  → [B, 192]
  noise_logits  noise_emb → 注入 backbone AdaLN
```

### 5.2 设计动机

| 组件 | 设计选择 | 物理动机 |
|------|---------|---------
| Spectral Projection | Pool + Statistics | 波段无关，任意 C_in 都能处理 |
| ConvBlock + Residual | Conv3×3 + GN + GELU + Skip | 残差学习聚焦退化残差 |
| Channel Attention (SE) | 4x reduction ratio | 学习 21 个通道的重要性权重 |
| 零初始化 emb_proj | 训练初期 noise_emb=0 | 渐进式注入，不干扰 backbone 收敛 |
| pos_weight=4 | BCE loss 中正类权重 4× | 平衡类别不平衡 (~20% 正类) |

### 5.3 关键改进 vs v6

| 维度 | v6 (NoiseEncoder) | v7 (DegradationEncoder) |
|------|-------------------|------------------------|
| 输入来源 | adapter_feat (64ch) | **原始像素** (任意 ch) |
| 波段处理 | 依赖 adapter | **Spectral Projection** |
| 训练输入 | x_t (混合图) | **degraded 原图** |
| 损失函数 | BCE (无 pos_weight) | **BCE + pos_weight=4** |
| t 加权 | soft_weight = (1-t) | **移除** (因为输入是纯 degraded) |

### 5.4 参数量

```
DegradationEncoder: ~277K 参数 (vs backbone 18M, 仅 1.5%)
```

### 5.5 训练与推理一致性

```
训练: model(x_t, wav, t, degraded_input=degraded_g)
  → NoiseEncoder 看 degraded_g (纯退化图)
  → Backbone 看 x_t (混合图)

推理: model(input_image, wav, t=0)
  → NoiseEncoder 看 input_image (就是退化图, t=0 时 x = degraded)
  → Backbone 看 input_image (同上)

✅ 训练和推理完全一致
```

### 5.6 梯度流

```
L_noise ──→ classifier → SE → encoder → 准确分类
L_recon ──→ backbone → AdaLN → t_emb + noise_emb → emb_proj → encoder → 有用嵌入
```

两条梯度路径共同优化 DegradationEncoder:
- L_noise: 让分类准确
- L_recon: 让 noise_emb 对修复有用

---

## 6. 双通道高通滤波改进 (v3 → 预训练)

### 6.1 发现: spectral_project 信号被内容淹没

诊断实验发现，spectral_project 输出中:
- **低频内容 (图像纹理)** 占 98%+
- **退化信号 (噪声/条纹)** 仅占 1-2%

CNN 无法从如此微弱的信号中区分退化类型。

### 6.2 改进: 高通滤波 + 双通道输入

将 spectral_project 重构为 **双通道**:

```
输入 [B, C_in, H, W]
    ├── 低频通道: spectral_project(x)          → [B, 13, H, W]  (均值/方差/池化等)
    └── 高频通道: spectral_project(x - blur(x)) → [B, 13, H, W]  (空间高通滤波)
                                                → concat → [B, 26, H, W]
```

| 通道 | 目标退化 | 原理 |
|------|---------|------|
| 低频 | illumination, keystone, downscale | 光照不均匀、波段偏移是低频信号 |
| 高频 | gaussian_noise, stripe, dead_pixels, impulse | 噪声/条纹是高频信号 |

### 6.3 预训练结果 (5000 步独立预训练)

```
Best F1: 0.61 (from 0.1)
```

| 退化类型 | F1 | 类别 |
|---------|-----|------|
| gaussian_noise | **0.93** | 高频 ✅ |
| stripe_noise | **0.89** | 高频 ✅ |
| dead_pixels | **0.85** | 高频 ✅ |
| impulse_noise | **0.82** | 高频 ✅ |
| poisson_noise | **0.81** | 高频 ✅ |
| gaussian_blur | **0.77** | 低频 ✅ |
| spectral_smooth | **0.72** | 低频 ✅ |
| illumination | **0.61** | 低频 ⚠️ |
| downscale | 0.15 | 低频 ❌ |
| smile | 0.05 | 亚像素 ❌ |
| keystone | 0.03 | 亚像素 ❌ |

**结论**: 高频退化 F1 > 0.8，但 smile/keystone/downscale 检测困难。
手工 spectral_project 的信息上限已达到。

---

## 7. CWPE-based DegradationEncoder (exp_v10)

### 7.1 核心问题: 为什么 spectral_project 不够

1. **手工设计**: `adaptive_avg_pool1d` + 统计量是非学习的，无法自适应不同退化
2. **信息丢失**: 从 C_in=204 压缩到 26 通道，大量区分性信息丢失
3. **波长无感**: 不知道每个波段对应什么物理波长，无法检测"光谱偏移"类退化

### 7.2 思路: 借鉴 SpectralAdapter 的 CWPE 机制

SpectralAdapter 使用 **CWPE (连续波长位置编码) + 交叉注意力**:
- CWPE 将物理波长映射为位置编码
- Q/K 投影计算波长间关系 (纯几何)
- `value_proj` 从像素提取特征

这套机制可以复用于噪声分类，但需要**独立的 value_proj**:

### 7.3 关键洞察: 共享 CWPE，分离投影

| 组件 | 共享? | 理由 |
|------|-------|------|
| **CWPE** | ✅ 共享 | 波长物理编码，两个任务一致 |
| **anchor_wavelengths** | ❌ 独立 | 噪声编码器用更少锚点 (32 vs 64) |
| **Q/K projections** | ✅ 共享 | "哪些波段相关"是物理属性 |
| **value_proj** | ❌ 独立 | 主 adapter "看内容"，噪声编码器 "看退化" |
| **output_mlp** | ❌ 独立 | 输出维度和目标不同 |

### 7.4 为什么不直接用 adapter_feat?

| | 主 Adapter | 噪声分类需要 |
|--|-----------|------------|
| 训练目标 | L_recon → 去噪 | L_noise → 识别噪声 |
| 特征倾向 | **压制**退化信号 | **放大**退化信号 |
| 梯度方向 | 相反 ↕ | 相反 ↕ |

Adapter 被 L_recon 训练，学到的是"如何去噪"的特征 → 会主动压制噪声信号。
用它来分类噪声 = 让"擦除噪声"的模型去"识别噪声"，方向相反。

### 7.5 架构

```
degraded_input [B, C_in, H, W]  +  wavelengths [C_in]
        │
 ┌──────┤───── 共享 CWPE + Q/K → attn_weights [n_heads, 32, C_in] (仅波长几何)
 │      │
 │      └── noise_value_proj(pixel)  [独立，专注退化特征]
 │                    ↓
 │           attn_weights @ V_noise → noise_output_mlp
 │                    ↓
 │           noise_feat [B, 32, H, W]
 │                    ↓
 │           CNN classifier → SE attention → fc
 │                    ↓
 │           noise_logits [B, 11] + noise_emb [B, 192]
 │
 └── main_value_proj(pixel)  [主 adapter，专注内容特征]
                  ↓
          adapter_feat [B, 64, H, W] → backbone → 去噪
```

### 7.6 梯度流

```
L_noise ──→ CNN ──→ noise_value_proj ──→ CWPE (共享)
L_recon ──→ backbone ──→ main_value_proj ──→ CWPE (共享)
```

CWPE 同时受两个 loss 训练（合理：波长编码对两个任务都有用）。
分歧点在 value_proj（怎么看像素），各自独立。

### 7.7 优化器改进

从双优化器改为 **单一优化器 + 参数分组**:

```python
optimizer = AdamW([
    {"params": main_params, "lr": 2e-4},           # backbone/adapter/decoder + 共享 CWPE
    {"params": noise_only_params, "lr": 1e-3},      # noise 独有参数 (value_proj/classifier)
])
```

避免了共享参数在两个优化器中冲突的问题。

### 7.8 参数量

```
NoiseEncoder 总参数: 469K (含共享 CWPE/Q/K)
NoiseEncoder 独有参数: ~350K (noise_value_proj + classifier + emb_proj)
Total model: 15.7M
```

---

## 8. NRG (Noise Residual Guidance) 框架 (2026-04-06)

### 8.1 核心思想

> **从 "退化图像" 分类转向 "噪声残差" 分类**

所有之前的方案 (v5-v10) 都从退化图像 (degraded) 或 adapter_feat 做分类。
NRG 的关键创新是：输入改为 **noise_pattern = degraded - clean**（噪声残差），
这是纯退化信号，不含图像内容：

```
旧方案: degraded [B, C_in, H, W] → 分类器
NRG:   (degraded - clean) [B, C_in, H, W] → 分类器
```

### 8.2 为什么用噪声残差

| | 退化图像 (旧方案) | 噪声残差 (NRG) |
|--|------------------|----------------|
| 内容 | 图像内容 + 退化信号 | **纯退化信号** |
| 信噪比 | 退化信号被内容淹没 | **退化信号 = 100%** |
| 分类难度 | 高 (需从内容中分离退化) | **低** (直接看噪声模式) |

### 8.3 NRG 架构

```
noise_pattern = degraded - clean  [B, C_in, H, W]
         ↓
  NoiseSpectralAdapter (共享 CWPE + Q/K, 独立 V)  → [B, C_anchor, H, W]
         ↓
  NoiseSpatialEncoder (CNN + 全局注意力)           → z_n [B, t_dim]
         ↓
  ┌──────┤
  ↓      ↓
  DegradationClassifier → noise_logits [B, 11]
  z_n → 注入 backbone (t_emb + z_n)
```

### 8.4 CFG (Classifier-Free Guidance)

训练时以 p=0.2 对 z_n 随机置零，推理时使用两路预测：

```python
# 推理
cond_pred = backbone(x, t_emb + z_n)       # 条件预测
uncond_pred = backbone(x, t_emb + 0)       # 无条件预测
final = uncond_pred + w * (cond_pred - uncond_pred)  # guidance
```

### 8.5 训练失败: L_noise 不降

**现象**: 3 个 epoch 后 L_noise 始终卡在 ~1.07（随机基线水平）

```
Epoch 1: L_recon=0.041  L_noise=1.079  (LR=4e-5, warmup)
Epoch 2: L_recon=0.037  L_noise=1.069
Epoch 3: L_recon=0.036  L_noise=1.072  ← L_noise 不降
```

### 8.6 大规模孤立测试 (关键实验)

**实验设计**: 完全脱离 backbone，只测试 noise_pattern → 分类器 的能力：

- 数据: 15 个文件, 3840 patches, patch_size=64
- 训练: 20 epochs × 200 steps/epoch, lr=1e-3, batch=8
- 指标: BCE Loss (pos_weight=4) + F1 score

**结果**:

| 方法 | E1 L_noise | E20 L_noise | E20 F1 | 结论 |
|:-----|:----------:|:-----------:|:------:|:-----|
| **A1: NRG pipeline (zero-init)** | 1.071 | 1.062 | 0.16 | ❌ 完全不学 |
| **A2: NRG pipeline (no zero-init)** | 1.070 | 1.059 | 0.16 | ❌ 完全不学 |
| **B: Direct CNN** | 0.985 | **0.499** | **0.68** | ✅ 快速收敛 |
| **C: Stats MLP** | 1.196 | 0.864 | 0.43 | ⚠️ 缓慢收敛 |

### 8.7 根因分析

**NoiseSpectralAdapter 是瓶颈**

NRG pipeline 的 `NoiseSpectralAdapter` 共享了主 adapter 的 Q/K 权重。
这些 Q/K 参数是为干净图像特征学习的 attention 模式，
用在噪声残差（mean≈0, 小幅度, 完全不同的分布）上时，attention pattern 完全不合适。

```
主 Adapter Q/K 学到的: "哪些波段的图像内容相关" → 适合图像特征
噪声残差需要的:       "哪些波段的噪声模式相关" → 完全不同的 attention
```

**关键证据**:
- Direct CNN（绕过 SpectralAdapter，直接在 noise_pattern 上卷积）→ F1=0.68 ✅
- NRG pipeline（经过 NoiseSpectralAdapter）→ F1=0.16 ❌
- 去掉 zero-init 也没帮助 → 证明 zero-init 不是原因

### 8.8 结论

1. ✅ **噪声残差是可分类的** — Direct CNN 证明 noise_pattern 包含足够的退化类型信息
2. ❌ **共享 Q/K 的 SpectralAdapter 破坏了噪声特征** — 不适合处理噪声残差
3. ❌ **zero-init 不是主要问题** — A1 vs A2 几乎无差别
4. ⚠️ **纯统计特征 (Stats MLP) 能力有限** — F1=0.43，缺乏空间结构信息

### 8.9 修复方向 (pending)

**方案: 独立 SpectralAdapter + Direct CNN 空间编码器**

```
noise_pattern [B, C_in, H, W]
  → 独立 SpectralAdapter (不共享 Q/K 权重)  → [B, 32, H, W]  // 正确处理变长光谱
  → Strided CNN (3层, 保留空间结构)          → [B, 256, 1, 1] // Direct CNN 已验证有效
  → MLP → z_n [B, 192]
  → Classifier → logits [B, 11]
```

核心改动:
- SpectralAdapter 的 CWPE 仍可共享（波长物理编码对两个任务一致）
- **Q/K 投影完全独立** — 噪声需要自己的 attention 模式
- 空间编码用 Direct CNN 替换 NoiseSpatialEncoder（已验证有效）

---

## 9. 实验时间线 (更新)

| 日期 | 实验 | 改动 | Noise-F1 |
|------|------|------|----------|
| 04-03 | exp_v5 | NoiseHead (bottleneck) | 0.0000 |
| 04-03 | 诊断 | 发现 bottleneck 无区分度 | — |
| 04-04 | exp_v6 | NoiseEncoder (adapter_feat) | 0.0000 |
| 04-04 | 诊断 | 发现 adapter_feat 也无区分度 | — |
| 04-04 | 隔离实验 | 原始像素 CNN 分类 | 0.43 |
| 04-04 | 验证 | Pool+Stats 多数据集 | **0.976** |
| 04-04 | exp_v7 | DegradationEncoder (spectral_project) | 0.61 (pretrain) |
| 04-04 | exp_v8 | 双通道 (低频+高频) | 0.61 (pretrain best) |
| 04-04 | exp_v9 | 独立优化器 | ~0.61 |
| 04-05 | exp_v10 | CWPE-based DegradationEncoder | 训练中 |
| 04-06 | **NRG v1** | **噪声残差 + 共享 SpectralAdapter** | **0.16 ❌** |
| 04-06 | **孤立测试** | **Direct CNN on noise_pattern** | **0.68 ✅** |

### 关键里程碑

1. **v5→v6**: 从 bottleneck 移到 adapter → 失败 (adapter 也压制退化信号)
2. **v6→v7**: 从 adapter_feat 移到原始像素 → **突破** (F1: 0→0.43)
3. **v7→v8**: 加高通滤波 → 高频 F1 > 0.8 (噪声类)
4. **v8→v10**: spectral_project → CWPE 交叉注意力 → 学习到的波长感知投影
5. **v10→NRG**: 输入改为噪声残差 (degraded - clean) → 物理更干净
6. **NRG 诊断**: 共享 Q/K 的 SpectralAdapter 在噪声残差上失效 → **需独立 Q/K**

### 核心教训

> **退化分类的输入选择比模型架构更重要。**
>
> - bottleneck feat → ❌ (无区分度)
> - adapter_feat → ❌ (方向相反)
> - degraded 原图 → ⚠️ (信号弱)
> - noise_pattern (degraded - clean) → ✅ (纯信号, Direct CNN F1=0.68)
>
> 但光谱压缩方式也至关重要:
> - 共享 Q/K 的 SpectralAdapter → ❌ (attention 模式不匹配)
> - 独立 CNN (zero-pad + 1x1 conv) → ✅ (保留空间结构)
> - 需要: **独立 Q/K 的 SpectralAdapter** (物理正确 + 空间保真)

---

## 10. 相关文件

| 文件 | 说明 |
|------|------|
| `code/models/noise_encoder.py` | NRG 版 NoiseSpectralAdapter + NoiseSpatialEncoder + DegradationClassifier |
| `code/models/spectral_adapter.py` | SpectralAdapter (CWPE, 当前共享 Q/K) |
| `code/models/dpp_model.py` | 模型集成 (NRG forward + CFG dropout + two-pass inference) |
| `code/train_v2.py` | 训练循环 (NRG loss, 独立 LR, phase switching) |
| `code/configs/default.yaml` | 配置 (nrg 参数, nrg_switch_epoch) |
| `/tmp/test_large_scale.py` | 孤立测试脚本 (4 方法对比) |

---

## 11. POC4: DualSpectralAdapter v2 — 多尺度 + Head 路由 (2026-04-14)

> **核心突破**: 彻底解决了噪声分类与图像重建的梯度冲突问题。
> 不再用两个独立的 SpectralAdapter，而是一个统一的双头适配器，
> 通过**多尺度注意力温度 + 任务自适应 Head 路由**实现特征分离。

### 11.1 设计思想

**问题**: NRG v1 中，共享 Q/K 导致噪声通道和图像通道的 attention 模式完全一样 → 噪声分类失败。
独立 Q/K 虽然可行 (Direct CNN F1=0.68)，但丧失了共享波长几何的优势。

**洞察**: 如果每个 attention head 有不同的**温度 (temperature)**，那么:
- τ 小 → 尖锐 softmax → 近似 one-hot → 保留高频光谱细节 (噪声检测需要)
- τ 大 → 平滑 softmax → 均匀混合 → 获得干净的空间特征 (图像重建需要)

两个任务不需要完全不同的 attention，只需要从**不同尺度的 head** 中选择即可。

### 11.2 架构: DualSpectralAdapter v2

```
输入 HSI [B, C_in, H, W]  +  noise_residual [B, C_in, H, W]  +  wavelengths [C_in]
         │
         ├── 共享 CWPE + Q/K + anchor_wavelengths
         │         ↓
         │   compute_mixing_matrix()  ← 每个 head 有独立 temperature τ_h
         │         ↓
         │   M: [n_heads, C_anchor, C_in]  (多尺度混合矩阵)
         │
    ┌────┤────────────────────────────────┐
    │    │                                │
   Image Path                        Noise Path
    │                                     │
  spectral_mix_routed(degraded, M,      spectral_mix_routed(noise_res, M,
    image_head_logits)                    noise_head_logits)
    │                                     │
  image_conv (1×1 MLP)                 noise_conv (1×1 MLP)
    │                                     │
  image_feat [B, C_anchor, H, W]       noise_feat [B, C_anchor, H, W]
    ↓                                     ↓
  Backbone → 去噪                      NoiseSpatEncoder → z_n → Classifier
```

关键组件:
| 组件 | 参数 | 角色 |
|------|------|------|
| `head_log_temps` | [n_heads] | 每个 head 的 log-温度，从尖锐到平滑 |
| `image_head_logits` | [n_heads] | Image 路径对 head 的偏好权重 |
| `noise_head_logits` | [n_heads] | Noise 路径对 head 的偏好权重 |
| `image_conv` | 1×1 Conv MLP | 图像特征变换 |
| `noise_conv` | 1×1 Conv MLP | 噪声特征变换 |

### 11.3 WaveMixer: einsum 替代逐像素 Value MLP

旧 SpectralAdapter 对每个像素做 `value_proj` (线性层) → O(B×H×W×C_in) 次线性推理，非常慢。

新方案用 **einsum 批量光谱混合**:
```python
# M: [n_heads, C_anchor, C_in]  ← 仅依赖波长，与像素无关
# x: [B, C_in, H*W]
mixed = torch.einsum('hac,bcn->bhan', M, x)  # 一次得到所有 head 的输出
```

好处:
- 无像素循环，完全 GPU 并行
- 无 chunk_size 分块，无 gradient_checkpointing 需求 (adapter 层)
- 参数量 46K，计算效率提升数倍

### 11.4 POC 验证结果 (小规模快速验证)

**环境**: 100→300 样本, 50 epochs, 单 GPU

| 阶段 | 样本 | Epoch | Macro F1 | PSNR | spectral_smooth |
|:-----|:----:|:-----:|:--------:|:----:|:---------------:|
| 100 样本 | 100 | 30 | 0.736 | 23.94 | 0.308 |
| **300 样本** | 300 | 30 | **0.829** | **23.72** | **0.454** |
| **300 样本** | 300 | 40 | **0.857** | **24.55** | **0.625** |
| **300 样本** | 300 | 50 | **0.863** | **25.01** | **0.629** |

**Per-Class F1 (Epoch 50 最终):**

| 退化类型 | F1 | 评级 |
|:---------|:--:|:-----|
| poisson_noise | 0.983 | 🟢 极优 |
| impulse_noise | 0.960 | 🟢 极优 |
| illumination | 0.953 | 🟢 极优 |
| gaussian_noise | 0.922 | 🟢 极优 |
| gaussian_blur | 0.899 | 🟢 极优 |
| dead_pixels | 0.880 | 🟢 极优 |
| downscale | 0.864 | 🟢 极优 |
| smile | 0.825 | 🟢 优秀 |
| keystone | 0.785 | 🟢 优秀 |
| stripe_noise | 0.780 | 🟢 优秀 |
| spectral_smooth | 0.629 | 🟡 良好 |

**关键发现**: spectral_smooth 是慢热型 (0.277→0.454→0.625)，需要大量数据和 epoch 才能学到微弱的光谱平滑模式。

---

## 12. 正式集成: DualSpectralAdapter v2 → 主模型 (2026-04-14)

### 12.1 改动文件

| 文件 | 改动 |
|:-----|:-----|
| `code/models/spectral_adapter.py` | 完全重写 → DualSpectralAdapter v2 (WaveMixer + 多尺度 + Head 路由) |
| `code/models/noise_encoder.py` | 删除 NoiseSpectralAdapter; 保留 NoiseSpatialEncoder + DegradationClassifier |
| `code/models/spectral_decoder.py` | 1 行 fix: `self.scale = adapter.head_dim ** -0.5` |
| `code/models/dpp_model.py` | 重写: DualSpectralAdapter 双头接口, 移除 NoiseSpectralAdapter 依赖 |
| `code/train_v2.py` | 更新 NRG 参数收集, find_unused_parameters=False |

### 12.2 参数量对比

| 组件 | 旧 (SpectralAdapter + NoiseSpectralAdapter) | 新 (DualSpectralAdapter) |
|:-----|:--:|:--:|
| Adapter | ~7K | **46K** |
| NoiseSpectralAdapter | ~7K | **0** (合并到 Adapter) |
| 净变化 | 14K | **46K** (+32K) |
| 总模型 | 20.5M | **20.6M** (+0.15%) |

### 12.3 全量训练配置

```yaml
# 2×A800 80GB DDP
GPU: 2× NVIDIA A800-SXM4-80GB
DDP: torchrun --nproc_per_node=2
Batch: 4/GPU × 2 accum = 8 effective, 全局=16
Data: 1686 images → 7390 patches (5 datasets)
  VIS:    ntire(949) + tokyotech(35) + harvard(77) = 1061 images, 3546 patches
  VISNIR: hytexila(112) + libhsi(513) = 625 images, 3844 patches
Epochs: 100
显存: ~65GB/80GB per GPU
ETA: ~53 小时 (每 epoch ~32 分钟)
```

### 12.4 训练状态 (Epoch 1 完成)

```
Epoch 1/100:
  L_recon = 0.041014  ✅ (正常)
  L_sam   = 0.192185  ✅ (光谱角 ~11°)
  L_noise = 1.002430  ✅ (11类 BCE 初始值合理)
  total   = 0.360961  ✅
```

验证指标将在 Epoch 5 首次输出 (val_every=5)。

---

## 13. 实验时间线 (更新)

| 日期 | 实验 | 改动 | Noise-F1 |
|------|------|------|----------|
| 04-03 | exp_v5 | NoiseHead (bottleneck) | 0.0000 |
| 04-03 | 诊断 | 发现 bottleneck 无区分度 | — |
| 04-04 | exp_v6 | NoiseEncoder (adapter_feat) | 0.0000 |
| 04-04 | 隔离实验 | 原始像素 CNN | 0.43 |
| 04-04 | exp_v7 | DegradationEncoder (spectral_project) | 0.61 |
| 04-05 | exp_v10 | CWPE-based DegradationEncoder | — |
| 04-06 | NRG v1 | 噪声残差 + 共享 Q/K | 0.16 ❌ |
| 04-06 | 孤立测试 | Direct CNN on noise_pattern | 0.68 |
| **04-14** | **POC4** | **DualSpectralAdapter v2 (多尺度+路由)** | **0.863 ✅** |
| **04-14** | **集成** | **v2 → 主模型 + 2×A800 DDP 全量训练** | **训练中** |

### 核心突破历程

```
F1: 0.000 → 0.43  → 0.68  → 0.863
     ↑        ↑       ↑       ↑
  bottleneck  原始像素  噪声残差  多尺度Head路由
  无区分度    信号弱    共享Q/K   ✅ 双头分离
```

---

## 14. 相关文件 (最终版)

| 文件 | 说明 |
|------|------|
| `code/models/spectral_adapter.py` | **DualSpectralAdapter v2** (多尺度温度 + Head 路由 + WaveMixer) |
| `code/models/noise_encoder.py` | NoiseSpatialEncoder v4 (光谱-空间双分支 + 双输出) |
| `code/models/dpp_model.py` | DPPModel (v2: 双头 adapter, cls_feat 分类) |
| `code/models/spectral_decoder.py` | SpectralDecoder (独立 cross-attention 解码) |
| `code/train_v2.py` | 训练循环 (DDP + NRG + 双头 adapter) |
| `code/configs/default.yaml` | 配置 (c_anchor=64, ssunet, nrg) |
| `POC/poc4_noise_classification/` | DualSpectralAdapter v2 原型验证代码 |
| `experiments/dual_adapter_v2/` | 全量训练实验目录 |
| `experiments/test_noise_module.py` | NoiseSpatialEncoder 隔离测试脚本 |

---

## 15. NoiseSpatialEncoder 重构: L_noise 不降诊断与修复 (2026-04-14)

### 15.1 问题

DualSpectralAdapter v2 集成到主模型后，全量训练 (2×A800 DDP) 启动后发现：
- L_recon, L_sam 正常下降 ✅
- **L_noise 卡在 ~1.0, 不下降 ❌** — 与之前 NRG v1 的失败模式相同

### 15.2 根因: 零初始化阻断分类梯度

NoiseSpatialEncoder v2 的数据流：

```
noise_feat → 3级CNN → MHA → pool → proj(零初始化) → z_n ≈ 0 → Classifier
                                     ↑
                                  ★ 问题在这里
```

`proj` 零初始化的设计意图是训练初期 z_n ≈ 0, 不干扰 backbone。
但 z_n 同时也是分类器的输入 → 分类器收到全零输入 → L_noise 不降。

**POC 没有这个问题**，因为 POC 的 noise_feat 直接过简单线性层，没有零初始化瓶颈。

### 15.3 修复: 双输出路径

核心修复: 分离 backbone 注入路径和分类路径。

```
                        x_pool [B, 256]
                           │
              ┌────────────┤────────────┐
              ↓                         ↓
        self.proj (零初始化)       self.cls_proj (正常初始化)
              ↓                         ↓
        z_n ≈ 0 (初期)            cls_feat ≠ 0 (初期)
              ↓                         ↓
        注入 backbone AdaLN       DegradationClassifier
        (不干扰重建 ✅)            (立即能学 ✅)
```

### 15.4 进一步重构: 光谱-空间双分支

在修复零初始化问题的同时，重新设计了 NoiseSpatialEncoder 的特征提取：

**旧 v2**: 3 级 CNN + MultiheadAttention (1.57M params)
**新 v4**: 双分支 (551K params)

```
noise_feat [B, 64, H, W]
      │
  ┌───┤──────────────────┐
  │ SpatialBranch         │ SpectralStatsBranch
  │ (2级 CNN + SE attn)   │ (per-channel stats + 1D conv)
  │ ↓ 空间模式:           │ ↓ 光谱模式:
  │   条纹方向/死像素      │   band noise / spectral_smooth
  │ → [B, 96]             │ → [B, 96]
  └───┤──────────────────┘
      │
  fusion → [B, 192]
      │
  ┌───┤──────┐
  proj       cls_proj
  (零初始化)  (正常初始化)
  → backbone  → Classifier
```

**SpectralStatsBranch** 是 HSI 特有设计:
- 计算每通道 mean, std → 哪些波段噪声大
- 计算光谱梯度 → 检测 spectral_smooth (最难分类的退化类型, POC F1=0.629)
- 用 1D 卷积沿光谱维度提取模式

### 15.5 中间尝试: SSDiTBlock 分支 (已放弃)

曾尝试将 backbone 的 SSDiTBlock (SCA + STA) 作为空间分支，与 backbone 形成"互补体系"。

**结果**: L_noise 下降太慢 (epoch 9 才到 0.505)。

**原因**: SSDiTBlock 内部 `spectral_kernel_proj`, `spatial_kernel_proj`, `adaLN_modulation` 全部零初始化，造成严重冷启动问题。
这些组件是为 backbone 稳定性设计的，在 noise encoder 里反而成了收敛瓶颈。

**结论**: 改回 POC 验证过的 CNN+SE 设计。

### 15.6 隔离测试结果 (50 张图, 30 epochs)

用 `experiments/test_noise_module.py` 单独测试 noise 路径:
`DualSpectralAdapter(noise) → NoiseSpatialEncoder → DegradationClassifier`

| Epoch | L_noise | Val F1 | 趋势 |
|:-----:|:-------:|:------:|:----:|
| 1 | 0.650 | 0.373 | - |
| 2 | 0.588 | - | ↓ |
| 5 | 0.549 | **0.517** | ↓ |
| 9 | 0.525 | - | ↓ |

**关键结论**:
1. ✅ L_noise 持续下降 — 模块本身能学
2. ✅ F1 从 0.37 → 0.52 (9 epochs) — 收敛方向正确
3. ⚠️ 收敛速度中等 — 预计需要 30+ epochs 达到 0.8+

### 15.7 待做

1. **修复测试脚本 bug**: `DEGRADATION_OPS` 是 list 不是 dict, per-class F1 输出报错
2. **跑完 30 epochs**: 确认最终 F1 是否达到 0.7+
3. **集成到主模型重新训练**: 确认 L_noise 在主模型中也能正常下降
4. **全量训练**: 2×A800 DDP, 全部 1686 张图

---

## 16. 实验时间线 (更新至 2026-04-14)

| 日期 | 实验 | 改动 | Noise-F1 |
|------|------|------|----------|
| 04-03 | exp_v5 | NoiseHead (bottleneck) | 0.0000 |
| 04-04 | exp_v6 | NoiseEncoder (adapter_feat) | 0.0000 |
| 04-04 | 隔离实验 | 原始像素 CNN | 0.43 |
| 04-04 | exp_v7 | DegradationEncoder (spectral_project) | 0.61 |
| 04-06 | NRG v1 | 噪声残差 + 共享 Q/K | 0.16 ❌ |
| 04-06 | 孤立测试 | Direct CNN on noise_pattern | 0.68 |
| **04-14** | **POC4** | **DualSpectralAdapter v2 (多尺度+路由)** | **0.863 ✅** |
| **04-14** | **集成** | **v2 → 主模型, 发现 L_noise 不降** | **—** |
| **04-14** | **诊断** | **零初始化阻断分类梯度** | **—** |
| **04-14** | **v4 encoder** | **双分支 + 双输出修复** | **0.52 (ep5, 隔离)** |

### 核心教训

> **零初始化是把双刃剑。**
>
> - 对 backbone 注入: 必须零初始化 (不干扰重建)
> - 对分类器输入: 绝不能零初始化 (杀死梯度)
>
> 解决方案: **双输出路径** — 同一个特征池, 两条独立投影,
> 各自的初始化策略互不干扰。


