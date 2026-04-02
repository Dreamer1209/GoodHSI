"""
metrics.py — 评估指标
======================
SRCC: Spearman 秩相关系数 (衡量模型排序能力)
PLCC: Pearson 线性相关系数 (衡量线性一致性)
SAM:  光谱角映射 (Spectral Angle Mapper, 衡量光谱形状相似度)
"""

import numpy as np
from scipy import stats
from typing import Tuple


def compute_srcc(pred: np.ndarray, gt: np.ndarray) -> float:
    """计算 Spearman 秩相关系数 (SRCC)。

    Args:
        pred: 模型预测分数, Shape [N]
        gt:   标准参考分数, Shape [N]

    Returns:
        SRCC 值 ∈ [-1, 1]，越接近 ±1 越好
    """
    srcc, _ = stats.spearmanr(pred, gt)
    return float(srcc)


def compute_plcc(pred: np.ndarray, gt: np.ndarray) -> float:
    """计算 Pearson 线性相关系数 (PLCC)。

    Args:
        pred: 模型预测分数, Shape [N]
        gt:   标准参考分数, Shape [N]

    Returns:
        PLCC 值 ∈ [-1, 1]
    """
    plcc, _ = stats.pearsonr(pred, gt)
    return float(plcc)


def compute_sam(
    pred: np.ndarray,
    target: np.ndarray,
) -> np.ndarray:
    """计算光谱角映射 (SAM)。

    SAM = arccos( (x · x̂) / (‖x‖₂ · ‖x̂‖₂) )

    Args:
        pred:   预测光谱, Shape [N, C] 或 [C]
        target: 参考光谱, Shape [N, C] 或 [C]

    Returns:
        每个像素/样本的 SAM (弧度), Shape [N] 或标量
    """
    if pred.ndim == 1:
        pred = pred[np.newaxis, :]
        target = target[np.newaxis, :]
        squeeze = True
    else:
        squeeze = False

    dot = np.sum(pred * target, axis=-1)
    norm_pred = np.linalg.norm(pred, axis=-1)
    norm_target = np.linalg.norm(target, axis=-1)

    cos_angle = dot / (norm_pred * norm_target + 1e-8)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    sam = np.arccos(cos_angle)

    if squeeze:
        return float(sam[0])
    return sam
