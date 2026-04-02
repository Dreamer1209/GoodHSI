"""
spectral_adapter.py — 交叉注意力光谱适配器 (C_anchor=256)
==========================================================
将异构相机的不同波段数 (16~128 维) 统一映射到 C_anchor=256 的学习特征空间。

核心优化:
    注意力权重 attn = softmax(Q @ K^T / √d) 仅依赖波长位置编码，
    与像素值无关。因此对同一组波长，注意力权重可预计算并复用，
    避免 B×H×W 次冗余计算。

硬约束:
    Q = CWPE(anchor_wavelengths)  — 位置几何
    K = CWPE(input_wavelengths)   — 位置几何
    V = value_proj(pixel_spectra) — 能量强度
    禁止 Q 与 Attention 输出做残差 (几何 ≠ 能量)

Tensor Shape:
    输入: [B, C_in, H, W] + wavelengths [C_in]
    输出: [B, C_anchor, H, W]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .cwpe import CWPE


class SpectralAdapter(nn.Module):
    """交叉注意力光谱适配器。

    Args:
        c_anchor: 目标锚点维度 (默认 256)
        d_model: CWPE 编码维度
        n_heads: 多头注意力头数
        wav_min: 波长范围下界 (nm)
        wav_max: 波长范围上界 (nm)
        dropout: Attention dropout
    """

    def __init__(
        self,
        c_anchor: int = 256,
        d_model: int = 64,
        n_heads: int = 4,
        wav_min: float = 350.0,
        wav_max: float = 1100.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.c_anchor = c_anchor
        self.d_model = d_model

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

        # Value 投影: 将光谱强度 [1] → [d_model]
        self.value_proj = nn.Sequential(
            nn.Linear(1, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        # 多头注意力 (仅用于计算 softmax(QK^T/√d))
        # 手动实现以利用注意力权重共享优化
        assert d_model % n_heads == 0, f"d_model({d_model}) 必须能被 n_heads({n_heads}) 整除"
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)

        # 输出: LayerNorm + MLP → [d_model] → [1]
        self.layer_norm = nn.LayerNorm(d_model)
        self.output_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

        # 缓存: 上一次的波长 & 注意力权重
        self._cached_input_wav = None
        self._cached_attn_weights = None

        # 内存优化
        self.gradient_checkpointing = False
        self.chunk_size = 4096

    def _compute_attn_weights(self, input_wavelengths: torch.Tensor) -> torch.Tensor:
        """计算注意力权重 (仅依赖波长位置，可缓存)。

        Returns:
            attn_weights: [n_heads, C_anchor, C_in]
        """
        # CWPE 编码
        anchor_feat = self.cwpe(self.anchor_wavelengths.unsqueeze(0))  # [1, C_anchor, d_model]
        input_feat = self.cwpe(input_wavelengths.unsqueeze(0))          # [1, C_in, d_model]

        # Q, K 投影
        Q = self.q_proj(anchor_feat)  # [1, C_anchor, d_model]
        K = self.k_proj(input_feat)   # [1, C_in, d_model]

        # 多头 reshape
        # [1, N, d_model] → [1, N, n_heads, head_dim] → [n_heads, N, head_dim]
        Q = Q.view(1, self.c_anchor, self.n_heads, self.head_dim).permute(2, 0, 1, 3).squeeze(1)
        K = K.view(1, -1, self.n_heads, self.head_dim).permute(2, 0, 1, 3).squeeze(1)

        # 注意力权重: [n_heads, C_anchor, C_in]
        attn = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        return attn

    def _process_pixels(
        self,
        x_flat: torch.Tensor,
        attn_weights: torch.Tensor,
    ) -> torch.Tensor:
        """处理一批像素的 Value 投影 + 注意力。

        Args:
            x_flat: [N, C_in, 1]
            attn_weights: [n_heads, C_anchor, C_in]

        Returns:
            [N, C_anchor]
        """
        N = x_flat.shape[0]
        C_in = x_flat.shape[1]

        # Value 投影
        V = self.value_proj(x_flat)  # [N, C_in, d_model]

        # 多头 reshape: [N, C_in, n_heads, head_dim] → [N, n_heads, C_in, head_dim]
        V = V.view(N, C_in, self.n_heads, self.head_dim).permute(0, 2, 1, 3)

        # 注意力输出: [N, n_heads, C_anchor, head_dim]
        attn_out = torch.matmul(
            attn_weights.unsqueeze(0),  # [1, n_heads, C_anchor, C_in]
            V,                           # [N, n_heads, C_in, head_dim]
        )

        # 合并多头: [N, n_heads, C_anchor, head_dim] → [N, C_anchor, d_model]
        attn_out = attn_out.permute(0, 2, 1, 3).reshape(N, self.c_anchor, self.d_model)

        # LayerNorm + MLP → 光谱强度标量
        normed = self.layer_norm(attn_out)          # [N, C_anchor, d_model]
        output = self.output_mlp(normed).squeeze(-1) # [N, C_anchor]

        return output

    def forward(
        self,
        x: torch.Tensor,
        input_wavelengths: torch.Tensor,
    ) -> torch.Tensor:
        """前向传播 (分块 + gradient checkpointing)。

        Args:
            x: HSI 图像块, [B, C_in, H, W]
            input_wavelengths: 输入波长向量, [C_in] (nm)

        Returns:
            统一后的光谱特征, [B, C_anchor, H, W]
        """
        B, C_in, H, W = x.shape
        N = B * H * W

        # Step 1: 计算注意力权重 (波长相关, 像素无关)
        attn_weights = self._compute_attn_weights(input_wavelengths)

        # Step 2: 展平像素 [B, C_in, H, W] → [B*H*W, C_in, 1]
        x_flat = x.permute(0, 2, 3, 1).reshape(N, C_in, 1)

        # Step 3: 分块 + gradient checkpointing
        cs = self.chunk_size
        use_ckpt = self.training and self.gradient_checkpointing

        if N <= cs:
            if use_ckpt:
                output = checkpoint(self._process_pixels, x_flat, attn_weights,
                                    use_reentrant=False)
            else:
                output = self._process_pixels(x_flat, attn_weights)
        else:
            chunks = []
            for i in range(0, N, cs):
                chunk = x_flat[i:i + cs]
                if use_ckpt:
                    out = checkpoint(self._process_pixels, chunk, attn_weights,
                                    use_reentrant=False)
                else:
                    out = self._process_pixels(chunk, attn_weights)
                chunks.append(out)
            output = torch.cat(chunks, dim=0)

        # Step 4: Reshape [N, C_anchor] → [B, C_anchor, H, W]
        output = output.view(B, H, W, self.c_anchor).permute(0, 3, 1, 2)
        return output
