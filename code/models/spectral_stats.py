"""SpectralStatsBranch — 光谱一阶/二阶统计的 1D CNN 分支.

动机 (from POC4 结果):
    一些退化 (spectral_smooth / impulse_noise / stripe / dead_pixels)
    在空间平均后信号很弱, 但沿 **波段方向** 的 mean / std / 一阶差分
    呈现独特 pattern. 空间 CNN encoder 看不到这种全空间聚合信号,
    所以加一条轻量的 1D CNN 分支专门看 "沿 C 方向的曲线形状".

输入:
    noise_pattern [B, C, H, W]  (C 可变, 如 vis 31 / visnir 79)

输出:
    z_spec [B, d_out]  (d_out=64 by default)

参数量: ~0.05M (相对于 encoder 的 1.4M 可忽略)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralStatsBranch(nn.Module):
    """对变长 C 维做 (mean, std, diff_mean, diff_std) → 1D CNN → 固定维向量."""

    def __init__(self, d_out: int = 64, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(4, hidden, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(4, hidden), hidden),
            nn.GELU(),
            nn.Conv1d(hidden, hidden * 2, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(4, hidden * 2), hidden * 2),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(hidden * 2, d_out),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, C, H, W] → [B, d_out]."""
        B, C, _, _ = x.shape
        f = x.view(B, C, -1)                # [B, C, H*W]
        m = f.mean(dim=-1)                  # [B, C]
        s = f.std(dim=-1)                   # [B, C]
        dm = F.pad(torch.diff(m, dim=-1), (0, 1))  # [B, C]
        ds = F.pad(torch.diff(s, dim=-1), (0, 1))  # [B, C]
        feat = torch.stack([m, s, dm, ds], dim=1)  # [B, 4, C]
        return self.net(feat)               # [B, d_out]
