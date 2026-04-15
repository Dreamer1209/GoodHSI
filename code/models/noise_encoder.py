"""
noise_encoder.py — NRG v5: 3D Factorized CNN + Dual Cross-Attention Query
==========================================================================

设计理念:
    HSI 噪声残差 (经 SpectralAdapter 映射后) 是一个 [B, C_anchor, H, W] 的
    光谱-空间 3D 体数据。不同退化类型在不同域有不同表现:
    - spectral_smooth / smile / keystone → 光谱域特征
    - gaussian_blur / stripe_noise → 空间域特征
    - dead_pixels → 稀疏空间特征

    标准 2D CNN 将通道当作 feature channels，丢失了光谱顺序信息。
    本模块将通道维视为光谱维，用可分离 3D 卷积联合提取光谱-空间特征,
    再用双 Query Cross-Attention 分别聚合修复表征和分类表征。

POC 验证结果 (20 张图, 30 epoch):
    - 纯 2D CNN:           Macro F1 = 0.874 (5/11 ≥ 0.9)
    - 2D CNN + locality:   Macro F1 = 0.911 (7/11 ≥ 0.9)
    - 3D Factorized + DQ:  Macro F1 = 0.931 (8/11 ≥ 0.9)  ← 本架构

架构:
    noise_feat [B, C_anchor, H, W]
         │
    unsqueeze → [B, 1, C_anchor, H, W]      (3D体数据: D=光谱, H,W=空间)
         │
    Stem: Conv3D(1→ch0, k×3×3)              (初始特征提取)
         │
    SepConv3D×3: SpectralConv(k,1,1) + SpatialConv(1,3,3) + 残差
         │       - Block 0: spec_s=1, spat_s=2   (光谱保持, 空间下采样)
         │       - Block 1: spec_s=2, spat_s=2   (同步下采样)
         │       - Block 2: spec_s=2, spat_s=2   (同步下采样)
         │
    [B, ch3, D', H', W'] → flatten → [B, N, ch3]
         │
    DualCrossAttentionQuery:
         │  query_0 (修复) → z_n [B, d_noise]     → backbone NRG 条件化
         │  query_1 (诊断) → cls_feat [B, d_noise] → 分类器
         │
    双输出各自投影
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


# ===== Separable 3D Conv Block =====

class SepConv3DBlock(nn.Module):
    """可分离 3D 卷积块: SpectralConv(k,1,1) + SpatialConv(1,3,3) + 残差。

    将标准 3D 卷积分解为光谱方向和空间方向的两步操作:
    - SpectralConv: 沿光谱轴卷积，感知相邻波段的退化模式
    - SpatialConv: 沿空间轴卷积，提取空间退化特征
    - Shortcut: 维度不匹配时用 1×1×1 投影

    Args:
        in_ch: 输入通道数
        out_ch: 输出通道数
        spec_kernel: 光谱卷积核大小 (沿 D 轴)
        spatial_stride: 空间下采样步长
        spectral_stride: 光谱下采样步长
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        spec_kernel: int = 5,
        spatial_stride: int = 1,
        spectral_stride: int = 1,
    ):
        super().__init__()

        # 光谱卷积: 沿 D 轴
        self.spec_conv = nn.Conv3d(
            in_ch, out_ch,
            kernel_size=(spec_kernel, 1, 1),
            stride=(spectral_stride, 1, 1),
            padding=(spec_kernel // 2, 0, 0),
            bias=False,
        )
        self.spec_norm = nn.GroupNorm(min(8, out_ch), out_ch)

        # 空间卷积: 沿 H, W 轴
        self.spat_conv = nn.Conv3d(
            out_ch, out_ch,
            kernel_size=(1, 3, 3),
            stride=(1, spatial_stride, spatial_stride),
            padding=(0, 1, 1),
            bias=False,
        )
        self.spat_norm = nn.GroupNorm(min(8, out_ch), out_ch)
        self.act = nn.GELU()

        # 残差 shortcut
        need_shortcut = (in_ch != out_ch or spatial_stride > 1 or spectral_stride > 1)
        self.shortcut = nn.Sequential(
            nn.Conv3d(
                in_ch, out_ch, 1,
                stride=(spectral_stride, spatial_stride, spatial_stride),
                bias=False,
            ),
            nn.GroupNorm(min(8, out_ch), out_ch),
        ) if need_shortcut else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, C, D, H, W]
        Returns:
            [B, C_out, D', H', W']
        """
        out = self.act(self.spec_norm(self.spec_conv(x)))
        out = self.act(self.spat_norm(self.spat_conv(out)))
        return out + self.shortcut(x)


# ===== Dual Cross-Attention Query =====

class DualCrossAttentionQuery(nn.Module):
    """双 Query Cross-Attention 聚合模块。

    用两个可学习的 query 通过 cross-attention 从 3D 特征中
    分别提取面向修复和面向诊断的退化表征:
    - query_0 → z_noise: 注入 backbone NRG 条件化 (零初始化输出)
    - query_1 → cls_feat: 送分类器 (正常初始化输出)

    Args:
        dim: 特征维度 (= 3D CNN 最后一层通道数)
        d_out: 输出维度 (= d_noise)
        n_heads: 多头注意力头数
        dropout: dropout 率
    """

    def __init__(
        self,
        dim: int,
        d_out: int,
        n_heads: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.dim = dim
        self.d_out = d_out
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        assert dim % n_heads == 0, f"dim({dim}) 必须能被 n_heads({n_heads}) 整除"

        # 2 个可学习 query
        self.queries = nn.Parameter(torch.randn(1, 2, dim) * 0.02)

        # Q/K/V 投影
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

        # LayerNorm
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

        # 输出投影到 d_out
        # z_noise: 零初始化 (训练初期不干扰 backbone)
        self.z_proj = nn.Linear(dim, d_out)
        nn.init.zeros_(self.z_proj.weight)
        nn.init.zeros_(self.z_proj.bias)

        # cls_feat: 正常初始化 (从 epoch 1 就有有效梯度)
        self.cls_proj = nn.Linear(dim, d_out)

    def forward(self, feature_volume: torch.Tensor) -> tuple:
        """
        Args:
            feature_volume: [B, C, D, H, W]

        Returns:
            z_n: [B, d_out] — 零初始化, 注入 backbone
            cls_feat: [B, d_out] — 正常初始化, 送分类器
        """
        B, C, D, H, W = feature_volume.shape
        N = D * H * W  # token 数

        # Flatten: [B, C, D, H, W] → [B, N, C]
        kv = feature_volume.flatten(2).transpose(1, 2)
        kv = self.norm_kv(kv)

        # Queries: [1, 2, dim] → [B, 2, dim]
        q = self.queries.expand(B, -1, -1)
        q = self.norm_q(q)

        # 投影 + multi-head reshape
        q = self.q_proj(q).view(B, 2, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)

        # Scaled Dot-Product Attention
        out = F.scaled_dot_product_attention(q, k, v)  # [B, heads, 2, head_dim]

        # 合并 heads: [B, 2, dim]
        out = out.transpose(1, 2).reshape(B, 2, self.dim)
        out = self.out_proj(out)
        out = self.dropout(out)

        # 双路输出
        z_n = self.z_proj(out[:, 0])       # [B, d_out]
        cls_feat = self.cls_proj(out[:, 1])  # [B, d_out]

        return z_n, cls_feat


# ===== 完整噪声编码器 =====

class NoiseSpatialEncoder(nn.Module):
    """3D Factorized CNN + Dual Cross-Attention Query 噪声编码器。

    将 SpectralAdapter 输出的 noise_feat [B, C_anchor, H, W] 视为
    3D 光谱-空间体数据，用可分离 3D 卷积联合提取特征,
    再用双 Query 分别聚合修复表征和分类表征。

    数据流:
        noise_feat [B, C_anchor, H, W]
        → unsqueeze → [B, 1, C_anchor, H, W]
        → Stem Conv3D
        → SepConv3D ×3 (渐进下采样)
        → DualCrossAttentionQuery
        → z_n [B, d_noise], cls_feat [B, d_noise]

    Args:
        c_in: 输入通道数 (= C_anchor, 默认 64)
        d_noise: 噪声嵌入维度 (应与 backbone t_dim 匹配)
        channels: 3D CNN 各层通道数
        spec_kernel: 光谱卷积核大小
        n_heads: Cross-Attention Query 头数
        dropout: dropout 率
    """

    def __init__(
        self,
        c_in: int = 64,
        d_noise: int = 192,
        channels: tuple = (32, 64, 128, 256),
        spec_kernel: int = 5,
        n_heads: int = 4,
        dropout: float = 0.1,
        **kwargs,  # 兼容旧接口
    ):
        super().__init__()

        # 3D Conv Stem: 1 → channels[0]
        self.stem = nn.Sequential(
            nn.Conv3d(
                1, channels[0],
                kernel_size=(spec_kernel, 3, 3),
                padding=(spec_kernel // 2, 1, 1),
                bias=False,
            ),
            nn.GroupNorm(min(8, channels[0]), channels[0]),
            nn.GELU(),
        )

        # 3 层 SepConv3D (渐进下采样)
        stride_plan = [
            (1, 2),  # Block 0: 光谱保持, 空间下采样 → 先在全分辨率学光谱特征
            (2, 2),  # Block 1: 光谱+空间同步下采样
            (2, 2),  # Block 2: 光谱+空间同步下采样
        ]
        self.blocks = nn.ModuleList()
        for i, (spec_s, spat_s) in enumerate(stride_plan):
            self.blocks.append(SepConv3DBlock(
                channels[i], channels[i + 1],
                spec_kernel=spec_kernel,
                spatial_stride=spat_s,
                spectral_stride=spec_s,
            ))

        # Dual Cross-Attention Query
        self.dual_query = DualCrossAttentionQuery(
            dim=channels[-1],
            d_out=d_noise,
            n_heads=n_heads,
            dropout=dropout,
        )

        self.gradient_checkpointing = False

    def forward(self, noise_feat: torch.Tensor) -> tuple:
        """
        Args:
            noise_feat: [B, C_anchor, H, W]

        Returns:
            z_n: [B, d_noise] — 零初始化, 注入 backbone
            cls_feat: [B, d_noise] — 正常初始化, 送分类器
        """
        # [B, C_anchor, H, W] → [B, 1, D=C_anchor, H, W]
        x = noise_feat.unsqueeze(1)

        # Stem + SepConv3D blocks
        if self.training and self.gradient_checkpointing:
            x = checkpoint(self.stem, x, use_reentrant=False)
            for blk in self.blocks:
                x = checkpoint(blk, x, use_reentrant=False)
        else:
            x = self.stem(x)
            for blk in self.blocks:
                x = blk(x)

        # Dual Query: [B, C, D', H', W'] → z_n, cls_feat
        z_n, cls_feat = self.dual_query(x)

        return z_n, cls_feat


class DegradationClassifier(nn.Module):
    """轻量退化类型分类器。

    Args:
        d_noise: 噪声嵌入维度
        n_ops: 退化类型数
    """

    def __init__(self, d_noise: int = 192, n_ops: int = 11):
        super().__init__()
        self.cls_head = nn.Sequential(
            nn.LayerNorm(d_noise),
            nn.Linear(d_noise, d_noise),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_noise, n_ops),
        )

    def forward(self, z_n: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z_n: [B, d_noise]

        Returns:
            noise_logits: [B, n_ops]
        """
        return self.cls_head(z_n)
