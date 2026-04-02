"""
flow_matching.py — 连续退化路径调度器
=======================================
实现 OT-CFM 风格的连续退化路径构造。

核心:
    x_t = (1 - t) * degraded + t * clean

t 采样策略:
    - 'beta': Beta(0.5, 1.0) 偏向低 t (推荐)
    - 'uniform': U(0, 1) (基线)
"""

import torch
from torch.distributions import Beta


class ContinuousDegradationScheduler:
    """连续退化路径调度器。

    Args:
        t_sampling: t 采样策略 ('beta' | 'uniform')
        beta_a: Beta 分布参数 a (偏向低 t)
        beta_b: Beta 分布参数 b
    """

    def __init__(
        self,
        t_sampling: str = "beta",
        beta_a: float = 0.5,
        beta_b: float = 1.0,
    ) -> None:
        self.t_sampling = t_sampling
        self.beta_a = beta_a
        self.beta_b = beta_b

    def sample_t(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """采样时间步 t ∈ [0, 1]。

        Args:
            batch_size: 批大小
            device: 目标设备

        Returns:
            t: [B] 时间步
        """
        if self.t_sampling == "beta":
            t = Beta(self.beta_a, self.beta_b).sample((batch_size,))
        else:
            t = torch.rand(batch_size)
        return t.to(device)

    def interpolate(
        self,
        clean: torch.Tensor,
        degraded: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """图像空间线性插值。

        Args:
            clean: [B, C, H, W]
            degraded: [B, C, H, W]
            t: [B]

        Returns:
            x_t: [B, C, H, W]
        """
        t = t[:, None, None, None]
        return (1 - t) * degraded + t * clean
