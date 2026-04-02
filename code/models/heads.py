"""
heads.py — 双轨退化预测头 (G_space / G_spec)
===============================================
核心贡献：从稠密特征中分离空间退化与光谱退化。

训练时:
    z_deg = backbone(degraded)
    d_space = G_space(z_deg)  → 空间退化位移
    d_spec  = G_spec(z_deg)   → 光谱退化位移
    z_clean_pred = z_deg - d_space - d_spec
    Loss = ||z_clean - z_clean_pred||²

推理时 (NR-IQA):
    z_test = backbone(test_img)
    spatial_heatmap  = ||G_space(z_test)||₂ (逐位置)
    spectral_heatmap = ||G_spec(z_test)||₂  (逐位置)
    global_score     = mean(heatmaps)

设计原则:
    G_space 聚焦空间维度 (2D Conv) — 对空间退化敏感
    G_spec  聚焦光谱维度 (1D Conv) — 对光谱退化敏感
"""

import torch
import torch.nn as nn


class SpatialHead(nn.Module):
    """空间退化预测头 (G_space)。

    用 2D 卷积聚焦空间维度，检测空间退化位移。

    输入: [B, D, H, W]
    输出: [B, D, H, W] — 空间退化位移向量场
    """

    def __init__(self, channels: int, hidden_dim: int = 128) -> None:
        super().__init__()

        self.net = nn.Sequential(
            # 空间卷积: 聚焦空间维度的退化特征
            nn.Conv2d(channels, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(32, hidden_dim), hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(32, hidden_dim), hidden_dim),
            nn.GELU(),
            # 投影回 channels
            nn.Conv2d(hidden_dim, channels, kernel_size=1, bias=False),
        )
        # 近零初始化: 初始输出≈0 保持稳定, 但 std=1e-2 允许梯度回传
        # 注意: 不能用 zeros_ ! W=0 会阻断梯度 (d/d(input)=W=0)
        nn.init.normal_(self.net[-1].weight, std=1e-2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SpectralHead(nn.Module):
    """光谱退化预测头 (G_spec)。

    用 1D 卷积沿光谱维度操作，检测光谱退化位移。
    空间维度作为 batch 维度处理 → 纯光谱分析。

    输入: [B, D, H, W]
    输出: [B, D, H, W] — 光谱退化位移向量场
    """

    def __init__(self, channels: int, hidden_dim: int = 128) -> None:
        super().__init__()

        # 1D 卷积沿光谱维度
        self.spec_net = nn.Sequential(
            nn.Conv1d(1, hidden_dim, kernel_size=5, padding=2, bias=False),
            nn.GroupNorm(min(32, hidden_dim), hidden_dim),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2, bias=False),
            nn.GroupNorm(min(32, hidden_dim), hidden_dim),
            nn.GELU(),
            nn.Conv1d(hidden_dim, 1, kernel_size=1, bias=False),
        )
        # 近零初始化: 允许梯度回传 (std=1e-2 给 backbone 100× 更大梯度)
        nn.init.normal_(self.spec_net[-1].weight, std=1e-2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, D, H, W = x.shape
        N = B * H * W  # 总像素数

        # [B, D, H, W] → [N, 1, D]
        x_flat = x.permute(0, 2, 3, 1).reshape(N, 1, D)

        # 分块处理避免 OOM (每块最多 4096 个像素)
        chunk_size = 4096
        if N <= chunk_size:
            out = self.spec_net(x_flat)
        else:
            chunks = []
            for i in range(0, N, chunk_size):
                chunks.append(self.spec_net(x_flat[i:i + chunk_size]))
            out = torch.cat(chunks, dim=0)

        # 恢复空间维度 [N, 1, D] → [B, D, H, W]
        out = out.squeeze(1).reshape(B, H, W, D).permute(0, 3, 1, 2)
        return out


class DegradationClassifier(nn.Module):
    """退化类型分类器。

    从 g_space 和 g_spec 中预测施加了哪些退化算子 (multi-label)。

    输入: g_space [B, D, H, W] + g_spec [B, D, H, W]
    输出: logits [B, n_ops] — 每种退化的 logit
    """

    def __init__(self, channels: int = 256, n_ops: int = 11, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(channels * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, n_ops),
        )

    def forward(self, g_space: torch.Tensor, g_spec: torch.Tensor) -> torch.Tensor:
        # Global Average Pooling: [B, D, H, W] → [B, D]
        gs_pool = g_space.mean(dim=[2, 3])    # [B, D]
        gp_pool = g_spec.mean(dim=[2, 3])     # [B, D]
        # Concat → classify
        feat = torch.cat([gs_pool, gp_pool], dim=1)  # [B, 2D]
        return self.net(feat)  # [B, n_ops]


class DualTrackHeads(nn.Module):
    """双轨退化预测头组合模块。

    Args:
        channels: 特征维度 (= D = C_anchor)
        hidden_dim: 隐层维度
        n_ops: 退化算子数量 (用于分类器)
    """

    def __init__(self, channels: int = 256, hidden_dim: int = 128, n_ops: int = 11) -> None:
        super().__init__()

        self.head_space = SpatialHead(channels, hidden_dim)
        self.head_spec = SpectralHead(channels, hidden_dim)
        self.classifier = DegradationClassifier(channels, n_ops, hidden_dim)

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: [B, D, H, W] — backbone 特征

        Returns:
            g_space: [B, D, H, W] — 空间退化位移
            g_spec:  [B, D, H, W] — 光谱退化位移
            deg_logits: [B, n_ops] — 退化类型预测
        """
        g_space = self.head_space(x)
        g_spec = self.head_spec(x)
        deg_logits = self.classifier(g_space, g_spec)
        return g_space, g_spec, deg_logits

