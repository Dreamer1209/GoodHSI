"""
spectral_adapter.py — DualSpectralAdapter v2 (Multi-Scale + Head Routing)
==========================================================================
将异构相机的不同波段数 (16~128 维) 统一映射到 C_anchor 的学习特征空间，
同时输出图像特征和噪声特征两路。

核心创新:
    1. Multi-Scale Head Temperature: 每个 head 有可学习的 temperature τ_h
       - τ 小 → 尖锐注意力 (接近 one-hot) → 保留高频光谱
       - τ 大 → 平滑注意力 (均匀混合)   → 好的图像特征
    2. Wavelength Locality Bias: 可学习的波长距离偏置 α
       - bias[i,j] = -α * (anchor_wav_i - input_wav_j)² / bandwidth²
       - 约束每个锚点优先关注邻近波段，保留光谱细节
       - α 可学习 (per-head)，模型自适应局部性强度
    3. Task-Adaptive Head Routing: 每个路径有独立的 head 权重
       - image 路径: 偏好平滑 head → 干净的空间特征
       - noise 路径: 偏好尖锐 head → 检测 spectral_smooth
    4. WaveMixer Spectral Mixing: 使用 einsum 代替逐像素 Value MLP
       - 无像素循环，GPU 友好
       - 混合矩阵 M 仅依赖波长几何 (任务无关)
       - 两个路径用不同的 1×1 Conv 做任务特定变换

硬约束:
    Q = CWPE(anchor_wavelengths)  — 位置几何
    K = CWPE(input_wavelengths)   — 位置几何
    M = softmax(Q @ K^T * scale)  — 多尺度混合矩阵 (共享)
    image_feat = image_conv(M @ degraded)   — 图像特征
    noise_feat = noise_conv(M @ noise_residual) — 噪声特征

Tensor Shape:
    输入: degraded [B, C_in, H, W]
          noise_residual [B, C_in, H, W]
          wavelengths [C_in]
    输出: image_feat [B, C_anchor, H, W]
          noise_feat [B, C_anchor, H, W]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cwpe import CWPE


class DualSpectralAdapter(nn.Module):
    """双头光谱适配器 v2 — 多尺度 + Head 路由。

    Args:
        c_anchor: 目标锚点维度 (默认 64)
        d_model: CWPE 编码维度
        n_heads: 多头注意力头数
        wav_min: 波长范围下界 (nm)
        wav_max: 波长范围上界 (nm)
    """

    def __init__(
        self,
        c_anchor: int = 64,
        d_model: int = 64,
        n_heads: int = 4,
        wav_min: float = 350.0,
        wav_max: float = 1100.0,
        locality_alpha_init: float = 0.01,
    ) -> None:
        super().__init__()

        self.c_anchor = c_anchor
        self.d_model = d_model
        self.n_heads = n_heads
        assert d_model % n_heads == 0, f"d_model({d_model}) 必须能被 n_heads({n_heads}) 整除"
        self.head_dim = d_model // n_heads

        # 共享 CWPE 编码器
        self.cwpe = CWPE(d_model=d_model, wav_min=wav_min, wav_max=wav_max)

        # 可学习的锚点波长 (非均匀初始化: vis 区间 60% + NIR 区间 40%)
        n_vis = int(c_anchor * 0.6)
        n_nir = c_anchor - n_vis
        anchor_init = torch.cat([
            torch.linspace(wav_min, 700.0, n_vis),
            torch.linspace(700.0, wav_max, n_nir),
        ])
        self.anchor_wavelengths = nn.Parameter(anchor_init, requires_grad=True)

        # Q, K 投影 (仅用于计算 softmax(QK^T * scale))
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)

        # ---- 多尺度: 每个 head 有自己的 log-temperature ----
        # 初始化: 从尖锐到平滑的梯度 [sharp → smooth]
        init_log_temps = torch.linspace(-1.0, 1.0, n_heads)  # e^-1=0.37 到 e^1=2.72
        self.head_log_temps = nn.Parameter(init_log_temps)

        # ---- Head 路由: 每个路径对 head 的偏好权重 ----
        self.image_head_logits = nn.Parameter(torch.zeros(n_heads))
        self.noise_head_logits = nn.Parameter(torch.zeros(n_heads))

        # Image 路径: 1×1 Conv MLP
        self.image_conv = nn.Sequential(
            nn.Conv2d(c_anchor, c_anchor * 2, 1, bias=False),
            nn.GroupNorm(min(8, c_anchor), c_anchor * 2), nn.GELU(),
            nn.Conv2d(c_anchor * 2, c_anchor, 1, bias=False),
            nn.GroupNorm(min(8, c_anchor), c_anchor),
        )

        # Noise 路径: 1×1 Conv MLP
        self.noise_conv = nn.Sequential(
            nn.Conv2d(c_anchor, c_anchor * 2, 1, bias=False),
            nn.GroupNorm(min(8, c_anchor), c_anchor * 2), nn.GELU(),
            nn.Conv2d(c_anchor * 2, c_anchor, 1, bias=False),
            nn.GroupNorm(min(8, c_anchor), c_anchor),
        )

        # ---- 波长局部性偏置 ----
        # log_alpha: per-head 可学习, exp(log_alpha) = α ≥ 0
        import numpy as np
        self.log_alpha = nn.Parameter(
            torch.full((n_heads,), float(np.log(locality_alpha_init + 1e-8)))
        )
        self.bandwidth = wav_max - wav_min  # 归一化波长距离

        # 内存优化
        self.gradient_checkpointing = False

    def compute_mixing_matrix(self, input_wavelengths: torch.Tensor) -> torch.Tensor:
        """计算多尺度混合矩阵: 每个 head 不同 temperature。

        Args:
            input_wavelengths: [C_in] (nm)

        Returns:
            M: [n_heads, C_anchor, C_in]
        """
        # CWPE 编码
        anchor_feat = self.cwpe(self.anchor_wavelengths.unsqueeze(0))  # [1, C_anchor, d_model]
        input_feat = self.cwpe(input_wavelengths.unsqueeze(0))          # [1, C_in, d_model]

        # Q, K 投影
        Q = self.q_proj(anchor_feat).squeeze(0)  # [C_anchor, d_model]
        K = self.k_proj(input_feat).squeeze(0)    # [C_in, d_model]

        # 多头 reshape → [n_heads, N, head_dim]
        Q = Q.view(self.c_anchor, self.n_heads, self.head_dim).permute(1, 0, 2)
        K = K.view(-1, self.n_heads, self.head_dim).permute(1, 0, 2)

        # 原始注意力 logits: [n_heads, C_anchor, C_in]
        attn_logits = torch.matmul(Q, K.transpose(-2, -1))

        # 每个 head 用自己的 temperature 缩放
        temps = self.head_log_temps.exp()  # [n_heads]
        # temps 越小 → softmax 越尖锐 (接近 argmax)
        # temps 越大 → softmax 越平滑 (接近 uniform)
        scale = (1.0 / (self.head_dim ** 0.5)) / temps  # [n_heads]
        attn_logits = attn_logits * scale.view(-1, 1, 1)

        # ---- 波长局部性偏置 ----
        # 约束每个锚点优先关注邻近波段
        anchor_wav = self.anchor_wavelengths       # [C_anchor]
        input_wav = input_wavelengths               # [C_in]
        dist_sq = ((anchor_wav[:, None] - input_wav[None, :]) / self.bandwidth) ** 2
        alpha = self.log_alpha.exp()                # [n_heads], ≥ 0
        locality_bias = -alpha[:, None, None] * dist_sq[None, :, :]  # [n_heads, C_anchor, C_in]
        attn_logits = attn_logits + locality_bias

        M = F.softmax(attn_logits, dim=-1)  # [n_heads, C_anchor, C_in]
        return M

    def spectral_mix_routed(
        self,
        x: torch.Tensor,
        M: torch.Tensor,
        head_logits: torch.Tensor,
    ) -> torch.Tensor:
        """带 head 路由的光谱混合。

        不同于简单的 mean(heads)，每个路径对 head 有不同的偏好权重。

        Args:
            x: [B, C_in, H, W]
            M: [n_heads, C_anchor, C_in]
            head_logits: [n_heads] — 该路径的 head 偏好权重

        Returns:
            [B, C_anchor, H, W]
        """
        B, C_in, H, W = x.shape
        x_flat = x.view(B, C_in, H * W)  # [B, C_in, HW]

        # einsum: [n_heads, C_anchor, C_in] × [B, C_in, HW] → [B, n_heads, C_anchor, HW]
        mixed = torch.einsum('hac,bcn->bhan', M, x_flat)

        # Head 路由: 加权平均而非简单平均
        head_weights = F.softmax(head_logits, dim=0)  # [n_heads]
        mixed = (mixed * head_weights.view(1, -1, 1, 1)).sum(dim=1)  # [B, C_anchor, HW]

        return mixed.view(B, self.c_anchor, H, W)

    def forward(
        self,
        degraded: torch.Tensor,
        noise_residual: torch.Tensor,
        input_wavelengths: torch.Tensor,
    ) -> tuple:
        """前向传播: 双头光谱适配。

        Args:
            degraded: [B, C_in, H, W] — 退化图像
            noise_residual: [B, C_in, H, W] — 噪声残差 (degraded - clean 或 degraded - recon)
            input_wavelengths: [C_in] (nm)

        Returns:
            image_feat: [B, C_anchor, H, W] — 图像特征 (送 backbone)
            noise_feat: [B, C_anchor, H, W] — 噪声特征 (送 noise encoder)
        """
        # 共享的多尺度混合矩阵
        M = self.compute_mixing_matrix(input_wavelengths)

        # 两个路径用不同的 head 权重做光谱混合
        image_mixed = self.spectral_mix_routed(degraded, M, self.image_head_logits)
        noise_mixed = self.spectral_mix_routed(noise_residual, M, self.noise_head_logits)

        # 任务特定的 1×1 Conv 变换
        image_feat = self.image_conv(image_mixed)
        noise_feat = self.noise_conv(noise_mixed)

        return image_feat, noise_feat

    def encode_image_only(
        self,
        x: torch.Tensor,
        input_wavelengths: torch.Tensor,
    ) -> torch.Tensor:
        """仅编码图像特征 (推理 Stage 1 用, 无噪声输入时)。

        Args:
            x: [B, C_in, H, W]
            input_wavelengths: [C_in]

        Returns:
            image_feat: [B, C_anchor, H, W]
        """
        M = self.compute_mixing_matrix(input_wavelengths)
        image_mixed = self.spectral_mix_routed(x, M, self.image_head_logits)
        image_feat = self.image_conv(image_mixed)
        return image_feat

    def encode_noise_only(
        self,
        noise_residual: torch.Tensor,
        input_wavelengths: torch.Tensor,
    ) -> torch.Tensor:
        """仅编码噪声特征 (推理 Stage 2 用)。

        Args:
            noise_residual: [B, C_in, H, W]
            input_wavelengths: [C_in]

        Returns:
            noise_feat: [B, C_anchor, H, W]
        """
        M = self.compute_mixing_matrix(input_wavelengths)
        noise_mixed = self.spectral_mix_routed(noise_residual, M, self.noise_head_logits)
        noise_feat = self.noise_conv(noise_mixed)
        return noise_feat


# 兼容旧接口: SpectralAdapter 作为 DualSpectralAdapter 的别名
SpectralAdapter = DualSpectralAdapter
