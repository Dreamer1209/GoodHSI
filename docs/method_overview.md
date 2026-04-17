# GoodHSI: Dense Physical Prompting for Hyperspectral Image Quality Assessment & Restoration

## 1. 问题定义

高光谱图像 (HSI) 来自不同传感器（波段数从 16 到 204 不等，波长范围 350-1100nm），面临多种退化：
- **光学退化**：模糊、降采样、光照偏移
- **传感器退化**：高斯噪声、泊松噪声、死像素、条纹噪声、脉冲噪声
- **HSI 特有退化**：光谱平滑、Smile 效应、Keystone 效应

**核心挑战**：设计一个统一模型，能够同时处理不同波段数的 HSI，并完成质量评估（IQA）+ 图像复原（Restoration）。

---

## 2. 整体架构

```
Input HSI [B, C_in, H, W]        (C_in = 16~204, 因传感器而异)
         │
    ┌────▼─────────────────┐
    │  SpectralAdapter     │  ← 波长感知交叉注意力，统一异构波段
    │  C_in → C_anchor=64  │
    └────┬─────────────────┘
         │ [B, 64, H, W]
    ┌────▼─────────────────┐
    │  Flow Matching       │  ← 连续退化建模 (OT-CFM)
    │  x_t = lerp(clean,   │     t∈[0,1], t=0 为干净, t=1 为退化
    │         degraded, t)  │
    └────┬─────────────────┘
         │
    ┌────▼─────────────────┐
    │  PromptIR v2         │  ← 空间自适应退化感知提示
    │  global + spatial     │     告诉 backbone "哪里退化、退化多严重"
    └────┬─────────────────┘
         │
    ┌────▼─────────────────┐
    │  SS-UNet Backbone     │  ← 沙漏形 Transformer (19M params)
    │  (SCA + STA + AdaLN)  │     因式分解的空间-光谱注意力
    └────┬──────┬──────────┘
         │      │
    ┌────▼──┐ ┌─▼──────────┐
    │Noise  │ │ Spectral   │
    │Head   │ │ Decoder    │  ← U-Net² 多尺度光谱解码
    │(DETR) │ │ (v3)       │
    └───┬───┘ └─────┬──────┘
        │           │
   noise_logits  reconstructed
   [B, 11]       [B, C_in, H, W]
```

---

## 3. 核心模块详解

### 3.1 SpectralAdapter — 异构光谱统一

**问题**：不同传感器波段数不同 (NTIRE=31, LibHSI=204)，无法直接输入固定维度网络。

**方案**：利用**物理波长**作为桥梁，通过交叉注意力将任意 C_in 维光谱映射到统一的 C_anchor=64 维空间。

```
核心公式:
    Q = CWPE(anchor_wavelengths)     # [C_anchor, d_model], 可学习的锚点波长
    K = CWPE(input_wavelengths)      # [C_in, d_model], 物理波长编码
    V = MLP(pixel_spectrum)          # [C_in, d_model], 像素光谱值

    attn = softmax(Q·K^T / √d)      # [C_anchor, C_in] — 仅依赖波长，可缓存!
    output = attn · V                # [C_anchor, d_model] → MLP → [C_anchor]
```

**关键设计**：
- **CWPE (Continuous Wavelength Position Encoding)**：正弦编码 + MLP，将波长 (nm) 编码为连续特征
- **锚点波长可学习**：60% VIS + 40% NIR 初始化，训练中自适应调整
- **注意力权重缓存**：同一组波长的 QK^T 只算一次，复用于所有像素

### 3.2 SS-UNet Backbone — 沙漏形空间-光谱 Transformer

**架构**：U-Net 形状的多尺度 Transformer，每层使用 Dual-Kernel Attention。

```
Input [B, 64, 256, 256]
  │
  InputProj (64 → 96)
  │
  Encoder Level 0: SSDiTBlock × 2 @ 256×256, dim=96,  w=8   → skip0
  ↓ Downsample (stride=2)
  Encoder Level 1: SSDiTBlock × 3 @ 128×128, dim=192, w=16  → skip1
  ↓ Downsample (stride=2)
  Bottleneck:      SSDiTBlock × 4 @ 64×64,   dim=384, w=32
  ↑ Upsample + skip1
  Decoder Level 1: SSDiTBlock × 3 @ 128×128, dim=192, w=16
  ↑ Upsample + skip0
  Decoder Level 0: SSDiTBlock × 2 @ 256×256, dim=96,  w=8
  │
  OutputProj (96 → 64)
  │
Output [B, 64, 256, 256]
```

**总计 14 blocks, 19.01M 参数**

#### 3.2.1 SSDiTBlock — 因式分解双核注意力

每个 block 包含两个并行注意力分支 + 交叉门控融合：

**① SCA (Spectral Correlation Attention) — 光谱核增强的空间注意力**

```
核心: Window Attention + Learned Spectral Kernel

标准 Window Attention:
    attn = QK^T/√d + position_bias

SCA 增强:
    attn = QK^T/√d + position_bias + spectral_bias

    spectral_bias[i,j] = τ · cos_sim(φ(x_i), φ(x_j))
    其中 φ 是可学习投影，τ 是 per-head 温度

物理含义:
    同材质像素 → 光谱相似 → spectral_bias 大 → 互相关注
    不同材质像素 → 光谱不同 → spectral_bias 小 → 降权
    → 材质感知的空间特征聚合 (Material-Aware Aggregation)
```

**② STA (Spectral Transposed Attention) — 空间核增强的光谱注意力**

```
核心: Restormer 风格的转置注意力 + Spatial Co-occurrence Kernel

标准转置注意力:
    attn[c,d] = normalize(q_c) · normalize(k_d)^T · τ    # O(C²)

STA 增强:
    attn[c,d] += ψ(spatial_stats_c) · ψ(spatial_stats_d)

物理含义:
    空间分布相似的通道 → 同材质特征 → 光谱上互相关注
    SCA 的对偶: SCA 用光谱帮空间，STA 用空间帮光谱
```

**③ AdaLN-Zero — 时间步条件注入**

来自 DiT (Peebles & Xie, ICCV 2023)，通过 t_emb 生成 shift/scale/gate 参数：
```
h = gate · Attention(modulate(Norm(x), shift, scale))
x = x + h
```
零初始化 gate → 训练初期 block 近似 identity → 稳定训练。

### 3.3 PromptIR v2 — 空间自适应退化感知提示

**动机**：退化是空间不均匀的（条纹只在某些列，死像素在某些位置）。

```
adapter_feat [B, C, H, W]
       │
  ┌────┼────────────────┐
  │    │                │
  ▼    ▼                ▼
 GAP  Conv3×3→Conv3×3→Conv1×1
  │                     │
  ▼                     ▼
global_prompt         spatial_prompt
[B, t_dim]            [B, C, H, W]
  │                     │
  ▼                     ▼
t_emb += global       feat += spatial
```

- **全局提示**：融入 t_emb，控制 AdaLN-Zero（"整体退化多严重"）
- **空间提示**：逐像素调制 backbone 输入（"哪里需要重点修复"）
- 零初始化 → 渐进学习

### 3.4 NoiseTypeHead — DETR 风格退化类型识别

**问题**：GAP 丢弃空间信息 → 看不到条纹噪声等局部退化。

**方案**：每种退化类型对应一个**可学习查询 token**，通过交叉注意力从空间特征中"主动搜索"退化模式。

```
11 个退化查询 (可学习):
    [blur_query, downscale_query, illumination_query,
     gaussian_query, poisson_query, dead_pixel_query,
     stripe_query, impulse_query, spectral_smooth_query,
     smile_query, keystone_query]

pipeline:
    queries [11, hidden] ──→ CrossAttn ×2 ──→ MLP ──→ logits [11]
                   ↑
    backbone_feat [H×W, hidden]  (空间特征作为 KV)
```

### 3.5 SpectralDecoder (v3) — U-Net² 多尺度光谱解码

将 C_anchor 维特征空间解码回任意 C_in 的图像空间。

```
feat_clean [B, 64, H, W]
     │
     ├─ Cross-Attention 解码 (anchor → C_in)
     │   Q = CWPE(input_wavelengths)
     │   K = CWPE(anchor_wavelengths)
     │   V = MLP(feat_per_pixel)
     │   → coarse [B, C_in, H, W]
     │
     ├─ 多尺度特征投影 (U-Net²)
     │   encoder_features → 投影+上采样 → ms_feat
     │
     ├─ Skip Fusion (3路融合)
     │   [coarse, skip_x, ms_feat] → Conv → fused
     │
     ├─ Spectral Self-Attention (波段间交互)
     │   保证相邻波段语义一致 + 光谱连续性
     │
     └─ 3D Spectral Refinement
         利用 HSI 相邻波段高相关性 → Conv3D 修正
         → residual [B, C_in, H, W]

最终: reconstructed = input + residual
```

---

## 4. 训练策略

### 4.1 连续退化建模 (Flow Matching / OT-CFM)

不同于传统"干净/退化二分类"，使用**连续时间步**建模退化程度：

```
x_t = (1-t) · clean + t · degraded      t ∈ [0, 1]

t=0: 完全干净 → 模型应预测零修正
t=1: 完全退化 → 模型预测最大修正
t=0.5: 中等退化 → 模型预测中等修正

t 采样: Beta(0.5, 1.0) 分布 → 偏向低 t（更关注轻度退化）
```

### 4.2 Loss 函数

```
L_total = L_recon + β·L_sam + α·w(epoch)·L_noise

L_recon = Charbonnier(reconstructed, clean)     # 主 Loss
L_sam   = arccos(cos_sim(reconstructed, clean))  # 光谱角
L_noise = BCE(noise_logits, degradation_labels)  # 退化分类

参数: α=0.03, β=0.1 (SAM), ε=1e-6 (Charbonnier)
```

### 4.3 Loss Warmup（渐进式损失激活）

替代传统多阶段训练，所有组件同时训练但 loss 权重渐变：

```
Epoch  1-5:   L_recon + L_sam                      (LR warmup)
Epoch  5-15:  L_recon(渐入) + L_sam                 (重建渐入)
Epoch 15-30:  L_recon + L_sam + L_noise(渐入)       (噪声分类渐入)
Epoch 30-100: L_recon + L_sam + L_noise(全权重)     (全损失收敛)
```

### 4.4 数据增强

- **合成退化管线**：11 种退化算子随机级联 (1-3 个)
- **光谱裁剪增强**：50% 概率随机裁剪波段子集（最少 16 波段）
- **双波段组训练**：VIS (31 波段) + VISNIR (186-204 波段) 交替采样

---

## 5. 数据集

| 数据集 | 波段组 | 波段数 | 图像数 | Patch数 |
|--------|--------|--------|--------|---------|
| NTIRE | VIS | 31 | 949 | - |
| TokyoTech | VIS | 31 | 35 | - |
| Harvard | VIS | 31 | 77 | - |
| HyTexiLa | VISNIR | 186 | 112 | - |
| LibHSI | VISNIR | 204 | 513 | - |
| **VIS 总计** | | | 1061 | 3546 |
| **VISNIR 总计** | | | 625 | 3844 |

Patch 大小: 256×256, 训练/验证: 3460 / 384

---

## 6. 模型规模

| 组件 | 参数量 |
|------|--------|
| SpectralAdapter | 21,185 |
| TimeEmbedding | 74,112 |
| SS-UNet Backbone | 18,684,704 |
| NoiseTypeHead | 78,465 |
| SpectralDecoder | 75,613 |
| PromptIR v2 | ~74,000 |
| **总计** | **19.01M** |

---

## 7. 推理流程

```python
# 质量评估 (IQA)
t = 0
output = model(test_image, wavelengths, t=0)
quality_score = output["quality_score"]         # 标量, 越大退化越严重
noise_types = sigmoid(output["noise_logits"])    # 11维, 每种退化的概率
heatmap = output["degradation_heatmap"]          # [H, W], 退化热力图

# 图像复原
output = model(test_image, wavelengths, t=0, return_recon=True)
clean_pred = output["reconstructed"]             # [B, C_in, H, W]
```

---

## 8. 关键创新点

1. **SpectralAdapter + CWPE**：首次实现基于物理波长的异构 HSI 统一编码，一个模型处理所有传感器
2. **Dual-Kernel Attention (SCA + STA)**：HSI 专属的因式分解注意力，显式利用光谱相关性和空间共现性
3. **连续退化建模 (Flow Matching)**：用 OT-CFM 建模退化连续体，统一 IQA + Restoration
4. **PromptIR v2**：空间自适应退化感知提示，告诉模型"在哪里修复"
5. **DETR 风格 NoiseHead**：可学习查询 token 主动搜索退化模式，保留空间信息
6. **U-Net² SpectralDecoder**：多尺度融合 + 波段间自注意力 + 3D 光谱精修

---

## 9. 训练配置

```yaml
# 当前训练设置
GPU: 8× NVIDIA A800-SXM4-80GB
Batch: 8 per GPU × 8 GPU = 64 全局
Epochs: 100
LR: 1e-4 (linear warmup 5 epochs → cosine decay)
Optimizer: AdamW (weight_decay=1e-5)
AMP: 混合精度训练 (FP16)
Gradient Checkpointing: adapter + backbone + decoder
```
