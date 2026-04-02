"""
timestep_embed.py — 时间步嵌入模块
====================================
为连续退化建模提供时间步 t 的高维编码。

Pipeline:
    t (scalar [B]) → SinusoidalTimeEmbedding → [B, d_emb]
                    → TimeMLP                 → [B, channels]

用于 SS-DiT 的 AdaLN-Zero 条件注入。
"""

import math

import torch
import torch.nn as nn


class SinusoidalTimeEmbedding(nn.Module):
    """正弦时间步编码 (Transformer 风格)。

    将标量 t ∈ [0, 1] 编码为高维向量。

    Args:
        d_emb: 编码维度 (必须为偶数)
    """

    def __init__(self, d_emb: int = 256) -> None:
        super().__init__()
        assert d_emb % 2 == 0, f"d_emb 必须为偶数, 当前: {d_emb}"
        self.d_emb = d_emb

        # 预计算频率因子 (不可学习)
        half_dim = d_emb // 2
        freq_exp = torch.arange(0, half_dim, dtype=torch.float32) / half_dim
        inv_freq = 1.0 / (10000.0 ** freq_exp)
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: 时间步, [B] 或 [B, 1], 范围 [0, 1]

        Returns:
            编码向量, [B, d_emb]
        """
        if t.dim() == 0:
            t = t.unsqueeze(0)
        if t.dim() == 2:
            t = t.squeeze(-1)

        # [B, 1] × [half_dim] → [B, half_dim]
        angles = t.unsqueeze(-1) * self.inv_freq.unsqueeze(0) * 1000.0

        # 拼接 sin/cos → [B, d_emb]
        emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        return emb


class TimeMLP(nn.Module):
    """时间步 MLP — 将编码映射到模型维度。

    Args:
        d_emb: 输入编码维度
        channels: 输出维度 (= backbone 通道数)
    """

    def __init__(self, d_emb: int = 256, channels: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_emb, channels),
            nn.SiLU(),
            nn.Linear(channels, channels),
        )

    def forward(self, emb: torch.Tensor) -> torch.Tensor:
        """[B, d_emb] → [B, channels]"""
        return self.net(emb)


class TimeEmbedding(nn.Module):
    """组合模块: SinusoidalTimeEmbedding + TimeMLP。

    Args:
        d_emb: 正弦编码维度
        channels: 输出维度
    """

    def __init__(self, d_emb: int = 256, channels: int = 256) -> None:
        super().__init__()
        self.sinusoidal = SinusoidalTimeEmbedding(d_emb)
        self.mlp = TimeMLP(d_emb, channels)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """t [B] → [B, channels]"""
        return self.mlp(self.sinusoidal(t))
