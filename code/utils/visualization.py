"""
visualization.py — 诊断可视化工具
===================================
渲染双轨 3D 诊断热力图：
    - 空间退化热力图 (||G_space||₂)
    - 光谱退化热力图 (||G_spec||₂)
    - 逐波段诊断图
    - 训练曲线
"""

import numpy as np
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from typing import Optional


def render_heatmaps(
    spatial_map: np.ndarray,
    spectral_map: np.ndarray,
    save_path: str,
    rgb_preview: Optional[np.ndarray] = None,
    title: str = "",
) -> None:
    """渲染双轨诊断热力图。

    Args:
        spatial_map:  空间退化热力图, [H, W]
        spectral_map: 光谱退化热力图, [H, W]
        save_path:    保存路径
        rgb_preview:  可选的 RGB 预览图, [H, W, 3]
        title:        标题
    """
    n_cols = 3 if rgb_preview is not None else 2
    fig, axes = plt.subplots(1, n_cols, figsize=(6 * n_cols, 5))

    idx = 0
    if rgb_preview is not None:
        axes[idx].imshow(rgb_preview)
        axes[idx].set_title("RGB Preview", fontsize=12)
        axes[idx].axis("off")
        idx += 1

    # 空间热力图
    im1 = axes[idx].imshow(spatial_map, cmap="hot", interpolation="bilinear")
    axes[idx].set_title(f"Spatial Degradation\n(mean={spatial_map.mean():.4f})", fontsize=12)
    axes[idx].axis("off")
    plt.colorbar(im1, ax=axes[idx], fraction=0.046)
    idx += 1

    # 光谱热力图
    im2 = axes[idx].imshow(spectral_map, cmap="cool", interpolation="bilinear")
    axes[idx].set_title(f"Spectral Degradation\n(mean={spectral_map.mean():.4f})", fontsize=12)
    axes[idx].axis("off")
    plt.colorbar(im2, ax=axes[idx], fraction=0.046)

    if title:
        plt.suptitle(title, fontsize=14, y=1.02)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(
    losses: dict,
    save_path: str,
) -> None:
    """绘制训练曲线。

    Args:
        losses: {"total": [...], "equiv": [...], "deriv": [...], "ortho": [...]}
        save_path: 保存路径
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    names = ["total", "L_main", "L_noise", "L_ortho"]
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0"]

    for ax, name, color in zip(axes.flat, names, colors):
        if name in losses and len(losses[name]) > 0:
            ax.plot(losses[name], color=color, linewidth=1.5)
            ax.set_title(f"L_{name}", fontsize=12)
            ax.set_xlabel("Step")
            ax.set_ylabel("Loss")
            ax.grid(True, alpha=0.3)

    plt.suptitle("Training Loss Curves", fontsize=14)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_band_diagnosis(
    hsi: np.ndarray,
    spatial_map: np.ndarray,
    spectral_map: np.ndarray,
    band_indices: list = None,
    save_path: str = "band_diagnosis.png",
) -> None:
    """逐波段诊断可视化。

    Args:
        hsi: 输入图像, [C, H, W]
        spatial_map: 空间热力图, [H, W]
        spectral_map: 光谱热力图, [H, W]
        band_indices: 要可视化的波段索引列表
        save_path: 保存路径
    """
    C = hsi.shape[0]
    if band_indices is None:
        band_indices = np.linspace(0, C - 1, min(6, C), dtype=int).tolist()

    n = len(band_indices)
    fig, axes = plt.subplots(2, n, figsize=(3 * n, 6))
    if n == 1:
        axes = axes[:, np.newaxis]

    for i, band_idx in enumerate(band_indices):
        # 上排: 原始波段图像
        axes[0, i].imshow(hsi[band_idx], cmap="gray")
        axes[0, i].set_title(f"Band {band_idx}", fontsize=10)
        axes[0, i].axis("off")

        # 下排: 热力图叠加
        axes[1, i].imshow(hsi[band_idx], cmap="gray", alpha=0.5)
        axes[1, i].imshow(spatial_map, cmap="hot", alpha=0.5)
        axes[1, i].set_title("+ Spatial Heat", fontsize=10)
        axes[1, i].axis("off")

    plt.suptitle("Per-Band Diagnostic", fontsize=13)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
