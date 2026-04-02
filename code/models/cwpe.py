"""
cwpe.py — 连续波长位置编码 (Continuous Wavelength Position Encoding)
===================================================================
将离散物理波长标量映射为连续高维特征向量。

核心硬约束：
    1. 物理波长必须先归一化到 [-1, 1]，再编码
    2. 使用 Transformer 风格的对数间隔频率因子
    3. 最终通过可学习线性投影映射到 d_model 维

Tensor Shape:
    输入: [*, N] (任意前导维度 + N 个波长)
    输出: [*, N, d_model]

来源: POC1 验证通过，适配为支持任意维度输入。
"""

import math
from typing import Optional

import torch
import torch.nn as nn


class CWPE(nn.Module):
    """连续波长位置编码。

    将物理波长 (nm) 映射为 d_model 维的位置编码向量。

    Args:
        d_model: 最终输出的特征维度
        d_pe: sin/cos 编码的内部维度（必须为偶数）
        wav_min: 波长归一化下界 (nm)
        wav_max: 波长归一化上界 (nm)
    """

    def __init__(
        self,
        d_model: int = 64,
        d_pe: Optional[int] = None,
        wav_min: float = 350.0,
        wav_max: float = 1100.0,
    ) -> None:
        super().__init__()

        self.d_model = d_model
        self.d_pe = d_pe if d_pe is not None else d_model
        self.wav_min = wav_min
        self.wav_max = wav_max

        assert self.d_pe % 2 == 0, f"d_pe 必须为偶数, 当前: {self.d_pe}"
        assert self.wav_max > self.wav_min, "wav_max 必须大于 wav_min"

        # 频率因子 (不可学习)
        half_dim = self.d_pe // 2
        freq_exp = torch.arange(0, half_dim, dtype=torch.float32) / half_dim
        inv_freq = 1.0 / (10000.0 ** freq_exp)
        self.register_buffer("inv_freq", inv_freq)

        # 可学习线性投影
        self.projection = nn.Linear(self.d_pe, self.d_model)

    def _normalize(self, wavelength: torch.Tensor) -> torch.Tensor:
        """波长归一化到 [-1, 1]。"""
        return 2.0 * (wavelength - self.wav_min) / (self.wav_max - self.wav_min) - 1.0

    def forward(self, wavelength: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            wavelength: 物理波长, Shape [*, N], 单位 nm

        Returns:
            位置编码, Shape [*, N, d_model]
        """
        wav_norm = self._normalize(wavelength)

        # [*, N, 1] × [d_pe//2] → [*, N, d_pe//2]
        angles = wav_norm.unsqueeze(-1) * self.inv_freq

        # 拼接 sin/cos → [*, N, d_pe]
        pe = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)

        # 线性投影 → [*, N, d_model]
        return self.projection(pe)
