"""
equivariant_loss.py — 等变损失函数 [已弃用]
===================================
⚠️ 此文件已弃用 (DEPRECATED)。
实际训练使用的损失函数在 train_v2.py 中的 compute_losses() 函数。
保留此文件仅供参考。
核心 Loss:
    L_total = L_equiv + β * L_ortho + γ * L_cls

    L_equiv: 稠密逐位置 MSE
        ||z_clean - (z_deg - g_space - g_spec)||²

    L_ortho: 正交性正则化 (鼓励 G_space 和 G_spec 的输出解耦)
        |cos_sim(g_space, g_spec)|

    L_cls: 退化类型分类 (multi-label BCE)
        BCE(deg_logits, deg_labels)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class EquivariantLoss(nn.Module):
    """等变损失函数。

    Args:
        beta: 正交性正则化权重
        gamma: 退化分类损失权重
    """

    def __init__(self, beta: float = 0.01, gamma: float = 0.1) -> None:
        super().__init__()
        self.beta = beta
        self.gamma = gamma

    def forward(
        self,
        z_clean: torch.Tensor,
        z_deg: torch.Tensor,
        g_space: torch.Tensor,
        g_spec: torch.Tensor,
        deg_logits: torch.Tensor = None,
        deg_labels: torch.Tensor = None,
    ) -> dict:
        """计算等变损失。

        Args:
            z_clean: 干净图像的骨干特征, [B, D, H, W]
            z_deg:   退化图像的骨干特征, [B, D, H, W]
            g_space: 空间退化位移预测, [B, D, H, W]
            g_spec:  光谱退化位移预测, [B, D, H, W]
            deg_logits: 退化类型预测 logits, [B, n_ops] (可选)
            deg_labels: 退化类型真值标签, [B, n_ops] (可选)

        Returns:
            dict: {total, equiv, ortho, cls}
        """
        # ===== 预测的干净特征 =====
        z_clean_pred = z_deg - g_space - g_spec

        # ===== L_equiv: 逐位置 MSE =====
        loss_equiv = F.mse_loss(z_clean_pred, z_clean)

        # ===== L_ortho: 正交性正则化 =====
        g_space_flat = g_space.reshape(g_space.size(0), -1)
        g_spec_flat = g_spec.reshape(g_spec.size(0), -1)
        cos_sim = F.cosine_similarity(g_space_flat, g_spec_flat, dim=1)
        loss_ortho = cos_sim.abs().mean()

        # ===== L_cls: 退化类型分类 (multi-label BCE) =====
        loss_cls = torch.tensor(0.0, device=z_clean.device)
        if deg_logits is not None and deg_labels is not None:
            loss_cls = F.binary_cross_entropy_with_logits(deg_logits, deg_labels)

        # ===== 总损失 =====
        total = loss_equiv + self.beta * loss_ortho + self.gamma * loss_cls

        return {
            "total": total,
            "equiv": loss_equiv.detach(),
            "ortho": loss_ortho.detach(),
            "cls": loss_cls.detach(),
        }

