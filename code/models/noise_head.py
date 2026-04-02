"""
noise_head.py — 噪声类型预测头
=================================
从共享特征中预测 11 种退化类型 (multi-label)。

设计:
    V1 (默认): shared_feature → GAP → MLP → [B, 11]
    V2 (可选): 融合 g_space + g_spec → MLP → [B, 11]

训练时仅在 t < 0.5 时启用 (高 t 退化信号微弱, 分类无意义)。
"""

import torch
import torch.nn as nn


class NoiseTypeHead(nn.Module):
    """噪声类型预测头。

    从骨干共享特征中预测退化类型 (11 种, multi-label)。

    Args:
        channels: 输入特征维度
        n_ops: 退化算子数量
        hidden_dim: 隐层维度
    """

    def __init__(
        self,
        channels: int = 256,
        n_ops: int = 11,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.net = nn.Sequential(
            nn.Linear(channels, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, n_ops),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            feat: [B, D, H, W] — 骨干共享特征

        Returns:
            logits: [B, n_ops] — 退化类型 logits (未过 sigmoid)
        """
        # Global Average Pooling: [B, D, H, W] → [B, D]
        pooled = self.pool(feat).flatten(1)
        return self.net(pooled)
