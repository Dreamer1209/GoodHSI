"""
ablation_noise_head.py — Isolated ablation for the noise-head design.

对比两个 variant (仅在 head + loss 上差异, 前端共享):
    V1 (BCE):
        head   = DegradationClassifier (13-dim logits = 12 ops + clean)
        loss   = BCE with pos_weight=4.0
        target = deg_labels ∈ {0, 1}^13

    V2 (Regression):
        head   = DegradationRegressor (13-dim sigmoid = 12 params + residual)
        loss   = weighted L1 (residual 维权重 ×2)
        target = p_true ∈ [0, 1]^13

共享架构:
    noise_pattern [B, C_in, H, W]
        → DualSpectralAdapter.encode_noise_only → [B, C_anchor, H, W]
        → NoiseSpatialEncoder → z_n, cls_feat ∈ [B, d_noise]
        → {BCE head | L1 head}

评估指标:
    Noise-F1     — 对 12 个已建模 op 算 multi-label F1
    MAE          — 仅 V2 可计算, 对 p_true 的 L1 距离
    OOD-AUC      — 区分 pure-known vs {mixed, pure-OOD};
                   V1 用 1 − max(sigmoid(logits[:12])), V2 用 p_hat[12]

用法:
    torchrun --nproc_per_node=4 --master_port=29510 \
        GoodHSI/code/ablation_noise_head.py \
        --variant bce \
        --epochs 30 \
        --output-dir GoodHSI/experiments/ablation_noise_head/bce

    torchrun --nproc_per_node=4 --master_port=29520 \
        GoodHSI/code/ablation_noise_head.py \
        --variant regression \
        --epochs 30 \
        --output-dir GoodHSI/experiments/ablation_noise_head/regression
"""

import argparse
import os
import sys
import time
import math
import csv
import json
from pathlib import Path

# 让 python 找到 code/ 下的包
_code_dir = os.path.dirname(os.path.abspath(__file__))
if _code_dir not in sys.path:
    sys.path.insert(0, _code_dir)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from data.dataset_ablation import AblationHSIDataset, ablation_collate_fn
from data.degradations import DEGRADATION_OPS, N_DEGRADATION_OPS, N_KNOWN_OPS
from models.spectral_adapter import DualSpectralAdapter
from models.noise_encoder import NoiseSpatialEncoder
from models.spectral_stats import SpectralStatsBranch


# =========================================================================== #
# Heads
# =========================================================================== #

class BceHead(nn.Module):
    """V1: N-dim multi-label classifier (baseline), N = N_DEGRADATION_OPS."""

    def __init__(self, d_in: int = 192, n_ops: int = N_DEGRADATION_OPS):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, d_in),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_in, n_ops),
        )

    def forward(self, z):
        return self.net(z)  # logits


class RegressionHead(nn.Module):
    """V2: N-dim continuous parameter regressor, N = N_DEGRADATION_OPS."""

    def __init__(self, d_in: int = 192, n_params: int = N_DEGRADATION_OPS):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, d_in),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_in, n_params),
        )

    def forward(self, z):
        return torch.sigmoid(self.net(z))


# =========================================================================== #
# Full pipeline (shared frontend + variant head)
# =========================================================================== #

SIZE_PRESETS = {
    # (channels, d_noise)
    "tiny":   ((16, 32, 64, 128),  96),
    "small":  ((24, 48, 96, 192),  144),
    "medium": ((32, 64, 128, 256), 192),   # 当前默认
    "large":  ((48, 96, 192, 384), 288),
    "xlarge": ((64, 128, 256, 512), 384),
}


class NoiseHeadPipeline(nn.Module):
    """Shared frontend + variant head.

    Args:
        variant: "bce" or "regression"
        size: 容量档位 (tiny / small / medium / large / xlarge)
        use_spec_stats: 是否启用 SpectralStatsBranch 副分支
        d_spec_stats: SpectralStatsBranch 输出维度
        spec_on_raw: True 时对 raw noise_pattern 做统计
    """
    def __init__(self, variant: str, size: str = "medium",
                 c_anchor=64, d_model=64, n_heads=4,
                 wav_min=350., wav_max=1100., n_dim=N_DEGRADATION_OPS,
                 use_spec_stats: bool = False, d_spec_stats: int = 64,
                 spec_on_raw: bool = True):
        super().__init__()
        assert variant in ("bce", "regression")
        assert size in SIZE_PRESETS, f"size must be one of {list(SIZE_PRESETS.keys())}"
        channels, d_noise = SIZE_PRESETS[size]
        self.variant = variant
        self.size = size
        self.use_spec_stats = use_spec_stats
        self.spec_on_raw = spec_on_raw

        self.adapter = DualSpectralAdapter(
            c_anchor=c_anchor, d_model=d_model, n_heads=n_heads,
            wav_min=wav_min, wav_max=wav_max,
        )
        self.encoder = NoiseSpatialEncoder(
            c_in=c_anchor, d_noise=d_noise,
            channels=channels,
            spec_kernel=5, n_heads=n_heads, dropout=0.1,
        )

        d_head_in = d_noise
        if use_spec_stats:
            self.spec_stats = SpectralStatsBranch(d_out=d_spec_stats)
            d_head_in = d_noise + d_spec_stats

        if variant == "bce":
            self.head = BceHead(d_in=d_head_in, n_ops=n_dim)
        else:
            self.head = RegressionHead(d_in=d_head_in, n_params=n_dim)

    def forward(self, noise_pattern, wavelengths):
        noise_feat = self.adapter.encode_noise_only(noise_pattern, wavelengths)
        z_n, cls_feat = self.encoder(noise_feat)
        if self.use_spec_stats:
            z_spec = self.spec_stats(noise_pattern if self.spec_on_raw else noise_feat)
            cls_feat = torch.cat([cls_feat, z_spec], dim=-1)
        return self.head(cls_feat)


# =========================================================================== #
# Losses
# =========================================================================== #

def bce_loss(logits, deg_labels, pos_weight_mode: str = "fixed", pos_weight_val: float = 4.0):
    """
    pos_weight_mode:
        "none"    — 纯 BCE (与 POC A_baseline 最接近的下限)
        "fixed"   — pos_weight = pos_weight_val * ones (原实现)
        "dynamic" — 按 batch 内每类正负样本比例动态计算 (POC 胜出配置)
    """
    if pos_weight_mode == "none":
        return F.binary_cross_entropy_with_logits(logits, deg_labels)
    if pos_weight_mode == "fixed":
        pw = torch.full((logits.shape[1],), pos_weight_val, device=logits.device)
    elif pos_weight_mode == "dynamic":
        # POC 公式: (N - sum_pos) / (sum_pos + 1), clamp 到 [1, 10]
        n = deg_labels.shape[0]
        pos = deg_labels.sum(dim=0)
        pw = ((n - pos) / (pos + 1)).clamp(1.0, 10.0)
    else:
        raise ValueError(f"Unknown pos_weight_mode: {pos_weight_mode}")
    return F.binary_cross_entropy_with_logits(logits, deg_labels, pos_weight=pw)


def regression_loss(p_hat, p_true, alpha: float = 4.0):
    """Intensity-Aware Weighted L1 (IAW-L1), 两段式:

        w[b, i] = alpha   if p_true[b, i] > 0   (任何正样本, 包括 residual 维)
                = 1.0     otherwise

    单一超参 alpha. Residual 维不作特殊对待: 它就是第 13 个"广义 op",
    有 OOD 时自然获得 alpha 权重, 无 OOD 时和其他零目标维度一样用基础权重.

    解决朴素 L1 在稀疏 multi-label 回归下的"预测全 0 摆烂"问题: 正样本的
    错误被放大 alpha 倍, 迫使模型学检测. 类比 BCE 的 pos_weight, 是"回归
    版的类别不均衡补偿".
    """
    pos_mask = (p_true > 0).float()
    w = 1.0 + (alpha - 1.0) * pos_mask     # {1.0, alpha} 二值权重
    return (w * (p_hat - p_true).abs()).mean()


# =========================================================================== #
# Metrics
# =========================================================================== #

def _f1_at_threshold(probs, tgt_binary, threshold):
    """返回 (macro_f1, micro_f1, f1_per_op [n_ops])."""
    pred_binary = (probs > threshold).float()
    tp = (pred_binary * tgt_binary).sum(dim=0)
    fp = (pred_binary * (1 - tgt_binary)).sum(dim=0)
    fn = ((1 - pred_binary) * tgt_binary).sum(dim=0)
    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    f1_per = 2 * precision * recall / (precision + recall + 1e-6)
    total_tp, total_fp, total_fn = tp.sum(), fp.sum(), fn.sum()
    mp = total_tp / (total_tp + total_fp + 1e-6)
    mr = total_tp / (total_tp + total_fn + 1e-6)
    micro = 2 * mp * mr / (mp + mr + 1e-6)
    return float(f1_per.mean()), float(micro), f1_per


@torch.no_grad()
def compute_metrics(preds_dict, targets_dict, variant):
    """返回 dict: {f1, ap, mae (v2), ood_auc, per_path_f1, ...}.

    Metric 设计原则 (修 V2 F1 bug):
      V1 (BCE): probs = sigmoid(logits) ∈ [0,1] 本质是 "应用概率"
                → 用 threshold=0.5 二值化合理, F1 直接算
      V2 (Reg): p_hat ∈ [0,1] 是 "归一化强度" (连续)
                → threshold=0.5 太高 (很多 op 的最低正强度 < 0.1)
                → 改用 threshold=0.05 (匹配数据中 p_true 的最小正值)
                → 同时报 "best threshold F1" 作为 V2 理论上限

    加入 AP (Average Precision, threshold-free):
      对 V1/V2 都适用, 是论文标准 multi-label ranking 指标.
      由于 V1/V2 的 probs 语义不同 (概率 vs 强度), AP 仍然公平
      因为 AP 只依赖"每个 op 上预测值对正负样本的排序能力",
      强度越大 → 模型越自信该 op 施加了 → 排序前位.
    """
    logits_or_phat = preds_dict["output"]  # [N, N_DEGRADATION_OPS]
    deg_labels = targets_dict["deg_labels"]  # [N, N_DEGRADATION_OPS]
    p_true = targets_dict["p_true"]  # [N, N_DEGRADATION_OPS]
    path_type = targets_dict["path_type"]  # [N]

    metrics = {}

    # 计算 probs (V1 经 sigmoid; V2 已经是 sigmoid)
    if variant == "bce":
        probs_full = torch.sigmoid(logits_or_phat)
    else:
        probs_full = logits_or_phat

    probs = probs_full[:, :N_KNOWN_OPS]
    tgt_binary = deg_labels[:, :N_KNOWN_OPS]

    # ---- F1 at standard threshold ----
    # V1: 0.5 (概率), V2: 0.05 (匹配数据中 p_true 最小正强度)
    std_thr = 0.5 if variant == "bce" else 0.05
    macro, micro, f1_per_op = _f1_at_threshold(probs, tgt_binary, std_thr)
    metrics["f1_macro"] = macro
    metrics["f1_micro"] = micro
    metrics["f1_threshold"] = std_thr

    # ---- Best threshold F1 (V2 理论上限, V1 也报以验证是否 0.5 最优) ----
    best_macro, best_thr = 0.0, std_thr
    for thr in [0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]:
        m, _, _ = _f1_at_threshold(probs, tgt_binary, thr)
        if m > best_macro:
            best_macro, best_thr = m, thr
    metrics["f1_macro_best"] = best_macro
    metrics["f1_best_threshold"] = best_thr

    # ---- AP (Average Precision, threshold-free) ----
    try:
        from sklearn.metrics import average_precision_score
        probs_np = probs.cpu().numpy()
        tgt_np = tgt_binary.cpu().numpy()
        ap_per_op = []
        for i in range(N_KNOWN_OPS):
            if tgt_np[:, i].sum() > 0 and (1 - tgt_np[:, i]).sum() > 0:
                ap_per_op.append(average_precision_score(tgt_np[:, i], probs_np[:, i]))
        metrics["ap_macro"] = float(np.mean(ap_per_op)) if ap_per_op else 0.0
    except Exception:
        metrics["ap_macro"] = 0.0

    # ---- MAE (V2 only) ----
    if variant == "regression":
        mae_full = (logits_or_phat - p_true).abs().mean().item()
        mae_known = (logits_or_phat[:, :N_KNOWN_OPS] - p_true[:, :N_KNOWN_OPS]).abs().mean().item()
        mae_resid = (logits_or_phat[:, -1] - p_true[:, -1]).abs().mean().item()
        metrics["mae_full"] = float(mae_full)
        metrics["mae_known"] = float(mae_known)
        metrics["mae_resid"] = float(mae_resid)

    # ---- OOD AUC: 区分 pure_known (path=1) vs {mixed (2), pure_ood (3)} ----
    mask_in = (path_type == 1)
    mask_out = (path_type == 2) | (path_type == 3)
    if mask_in.sum() > 5 and mask_out.sum() > 5:
        if variant == "bce":
            # OOD 样本应该让分类器 "困惑" → max prob 低
            ood_score = 1.0 - probs.max(dim=1).values
        else:
            # 显式第 13 维 = residual/OOD 强度
            ood_score = logits_or_phat[:, -1]
        from sklearn.metrics import roc_auc_score
        y = np.concatenate([
            np.zeros(mask_in.sum().item()),
            np.ones(mask_out.sum().item()),
        ])
        s = np.concatenate([
            ood_score[mask_in].cpu().numpy(),
            ood_score[mask_out].cpu().numpy(),
        ])
        try:
            metrics["ood_auc"] = float(roc_auc_score(y, s))
        except Exception:
            metrics["ood_auc"] = 0.5
    else:
        metrics["ood_auc"] = 0.5

    # ---- Per-path F1 (诊断) — 使用 standard threshold 的 pred_binary ----
    pred_binary_std = (probs > std_thr).float()
    for pid, name in [(0, "clean"), (1, "known"), (2, "mixed"), (3, "ood")]:
        m = (path_type == pid)
        if m.sum() > 5:
            pb = pred_binary_std[m]
            tb = tgt_binary[m]
            tp_i = (pb * tb).sum()
            fp_i = (pb * (1 - tb)).sum()
            fn_i = ((1 - pb) * tb).sum()
            p_i = tp_i / (tp_i + fp_i + 1e-6)
            r_i = tp_i / (tp_i + fn_i + 1e-6)
            f1_i = 2 * p_i * r_i / (p_i + r_i + 1e-6)
            metrics[f"f1_{name}"] = float(f1_i.item())

    return metrics


# =========================================================================== #
# Training / Validation
# =========================================================================== #

def train_one_epoch(model, loader, optimizer, scaler, device, variant, epoch,
                    log_every=20, local_rank=0, scheduler=None,
                    pos_weight_mode="fixed",
                    reg_alpha: float = 4.0):
    model.train()
    running_loss = 0.0
    seen = 0
    t0 = time.time()

    for step, batch in enumerate(loader):
        groups = batch["groups"]
        # 每 step 只处理一组 (vis 或 visnir), 跨 step 交替
        # 原因: 同一 iteration 做两次 forward 会触发 autograd 版本号冲突
        # (autocast 参数缓存 + DDP 的 reduction hooks 联合导致)
        group = groups[step % len(groups)]
        optimizer.zero_grad(set_to_none=True)

        noise_pattern = group["noise_pattern"].to(device, non_blocking=True)
        wavelengths = group["wavelengths"].to(device, non_blocking=True)
        deg_labels = group["deg_labels"].to(device, non_blocking=True)
        p_true = group["p_true"].to(device, non_blocking=True)

        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            out = model(noise_pattern, wavelengths)
            if variant == "bce":
                loss = bce_loss(out, deg_labels, pos_weight_mode=pos_weight_mode)
            else:
                loss = regression_loss(out, p_true, alpha=reg_alpha)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        if scheduler is not None:
            scheduler.step()

        running_loss += float(loss.item())
        seen += 1

        if local_rank == 0 and step % log_every == 0:
            lr_now = optimizer.param_groups[0]["lr"]
            print(f"[Train] Ep{epoch:3d} St{step:4d}/{len(loader)}  "
                  f"loss={loss.item():.4f}  lr={lr_now:.2e}  "
                  f"elapsed={time.time()-t0:.1f}s", flush=True)

    return running_loss / max(seen, 1)


@torch.no_grad()
def validate(model, loader, device, variant, local_rank=0, max_batches=None,
             reg_alpha: float = 4.0):
    model.eval()
    all_out = []
    all_labels = []
    all_ptrue = []
    all_path = []
    total_loss = 0.0
    n_batches = 0

    for step, batch in enumerate(loader):
        if max_batches is not None and step >= max_batches:
            break
        groups = batch["groups"]
        for group in groups:
            noise_pattern = group["noise_pattern"].to(device, non_blocking=True)
            wavelengths = group["wavelengths"].to(device, non_blocking=True)
            deg_labels = group["deg_labels"].to(device, non_blocking=True)
            p_true = group["p_true"].to(device, non_blocking=True)
            path_type = group["path_type"].to(device, non_blocking=True)

            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                out = model(noise_pattern, wavelengths)
                if variant == "bce":
                    loss = bce_loss(out, deg_labels)
                else:
                    loss = regression_loss(out, p_true, alpha=reg_alpha)
            total_loss += loss.item()
            n_batches += 1

            all_out.append(out.float().cpu())
            all_labels.append(deg_labels.cpu())
            all_ptrue.append(p_true.cpu())
            all_path.append(path_type.cpu())

    all_out = torch.cat(all_out)
    all_labels = torch.cat(all_labels)
    all_ptrue = torch.cat(all_ptrue)
    all_path = torch.cat(all_path)

    # Gather across DDP
    if dist.is_initialized():
        world_size = dist.get_world_size()
        gathered_out = [torch.zeros_like(all_out) for _ in range(world_size)] \
            if all_out.numel() > 0 else None
        # 简化: 不同 rank 样本数可能不同, 改用 all_gather_object
        payload = {
            "out": all_out.numpy(),
            "labels": all_labels.numpy(),
            "ptrue": all_ptrue.numpy(),
            "path": all_path.numpy(),
        }
        payloads = [None] * world_size
        dist.all_gather_object(payloads, payload)
        all_out = torch.from_numpy(np.concatenate([p["out"] for p in payloads]))
        all_labels = torch.from_numpy(np.concatenate([p["labels"] for p in payloads]))
        all_ptrue = torch.from_numpy(np.concatenate([p["ptrue"] for p in payloads]))
        all_path = torch.from_numpy(np.concatenate([p["path"] for p in payloads]))

    metrics = compute_metrics(
        {"output": all_out},
        {"deg_labels": all_labels, "p_true": all_ptrue, "path_type": all_path},
        variant,
    )
    metrics["val_loss"] = total_loss / max(n_batches, 1)
    return metrics


# =========================================================================== #
# Main
# =========================================================================== #

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["bce", "regression"], required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--patch-size", type=int, default=128)
    ap.add_argument("--output-dir", type=str, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--val-every", type=int, default=1)
    # === 架构 / loss 开关 (sweep 用) ===
    ap.add_argument("--pos-weight-mode", choices=["none", "fixed", "dynamic"],
                    default="fixed",
                    help="BCE pos_weight 策略 (仅 V1 生效)")
    ap.add_argument("--pos-weight-val", type=float, default=4.0,
                    help="fixed 模式的 pos_weight 值")
    # V2 IAW-L1 专属 (两段式, 仅 alpha 一个超参)
    ap.add_argument("--reg-alpha", type=float, default=4.0,
                    help="[V2 IAW-L1] 正样本 (p_true>0) 的权重 α. 1.0 = 回到朴素 L1 (无不均衡补偿).")
    ap.add_argument("--use-spec-stats", action="store_true",
                    help="启用 SpectralStatsBranch 副分支")
    ap.add_argument("--size", choices=list(SIZE_PRESETS.keys()), default="medium",
                    help="模型容量档位")
    ap.add_argument("--tag", type=str, default="",
                    help="实验标签 (打印日志用)")
    return ap.parse_args()


def main():
    args = parse_args()

    # DDP setup
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if world_size > 1:
        dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    is_main = local_rank == 0

    # Seed
    torch.manual_seed(args.seed + local_rank)
    np.random.seed(args.seed + local_rank)

    out_dir = Path(args.output_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "args.json", "w") as f:
            json.dump(vars(args), f, indent=2)

    # Data config (minimal, just for the degradation pipeline)
    deg_config = {
        "n_cascade": [1, 3],
        "blur_sigma_range": [0.5, 5.0],
        "downscale_range": [2, 4],
        "illumination_shift": 0.2,
        "gaussian_noise_sigma": [0.01, 0.1],
        "poisson_scale": [0.5, 5.0],
        "dead_pixel_ratio": [0.001, 0.02],
        "dead_pixel_cluster": True,
        "stripe_prob": 0.5,
        "stripe_intensity": [0.05, 0.3],
        "impulse_noise_ratio": [0.001, 0.02],
        "spectral_smooth_sigma": [0.3, 3.0],
        "smile_shift_pixels": [0.0, 1.0],
        "keystone_shift_pixels": [0.0, 1.0],
        "band_dropout_ratio": [0.02, 0.25],
    }

    # Data dirs (both groups: we shuffle them together for diversity)
    data_dirs = [
        "./data/cleaned/ntire",
        "./data/cleaned/tokyotech",
        "./data/cleaned/harvard",
        "./data/cleaned/hytexila",
        "./data/cleaned/libhsi",
    ]

    # 只用存在的目录
    data_dirs = [d for d in data_dirs if os.path.isdir(d)]
    if is_main:
        print(f"[Data] Using dirs: {data_dirs}", flush=True)

    # 分 train / val: 同一 dataset, 但 val 用不同 seed + path_probs 更均衡
    train_ds = AblationHSIDataset(
        data_dirs=data_dirs, patch_size=args.patch_size, augment=True,
        degradation_config=deg_config, max_samples=args.max_samples,
        seed=args.seed + 100 * local_rank, verbose=is_main,
        path_probs=(0.10, 0.50, 0.25, 0.15),
    )
    val_ds = AblationHSIDataset(
        data_dirs=data_dirs, patch_size=args.patch_size, augment=False,
        degradation_config=deg_config, max_samples=args.max_samples,
        seed=args.seed + 9999, verbose=False,
        # 验证集使用均衡采样, 每条路径都有代表性
        path_probs=(0.15, 0.35, 0.25, 0.25),
    )

    train_sampler = DistributedSampler(train_ds, shuffle=True) if world_size > 1 else None
    val_sampler = DistributedSampler(val_ds, shuffle=False) if world_size > 1 else None

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, sampler=train_sampler,
        shuffle=(train_sampler is None), num_workers=args.num_workers,
        collate_fn=ablation_collate_fn, pin_memory=True, drop_last=True,
        persistent_workers=(args.num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, sampler=val_sampler,
        shuffle=False, num_workers=args.num_workers,
        collate_fn=ablation_collate_fn, pin_memory=True, drop_last=False,
        persistent_workers=(args.num_workers > 0),
    )

    if is_main:
        # 用一个较少的 batch 数来限制验证耗时
        print(f"[Data] Train batches (per GPU): {len(train_loader)}  "
              f"Val batches: {len(val_loader)}", flush=True)

    # Model
    model = NoiseHeadPipeline(
        variant=args.variant,
        use_spec_stats=args.use_spec_stats,
    ).to(device)
    if is_main:
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        tag_s = f"  [tag={args.tag}]" if args.tag else ""
        print(f"[Model]{tag_s} variant={args.variant}  "
              f"pos_weight_mode={args.pos_weight_mode}  "
              f"use_spec_stats={args.use_spec_stats}  "
              f"params={n_params/1e6:.2f}M", flush=True)

    if world_size > 1:
        # find_unused_parameters=True: adapter.image_conv / image_head_logits 在
        # encode_noise_only 路径不参与; 这里不用 DDP 同步它们的梯度.
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)

    # Optimizer / Scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * 0.05)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler('cuda')

    # Log CSV
    csv_path = out_dir / "metrics.csv"
    csv_fields = [
        "epoch", "train_loss", "val_loss",
        "f1_macro", "f1_micro", "f1_macro_best", "f1_best_thr",
        "ap_macro", "ood_auc",
        "f1_clean", "f1_known", "f1_mixed", "f1_ood",
        "mae_full", "mae_known", "mae_resid",
        "epoch_time_s",
    ]
    if is_main and not csv_path.exists():
        with open(csv_path, "w", newline="") as f:
            csv.writer(f).writerow(csv_fields)

    best_f1 = 0.0
    best_auc = 0.5

    for epoch in range(1, args.epochs + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        t_ep = time.time()

        train_loss = train_one_epoch(
            model, train_loader, optimizer, scaler, device,
            args.variant, epoch, log_every=50, local_rank=local_rank,
            scheduler=scheduler,
            pos_weight_mode=args.pos_weight_mode,
            reg_alpha=args.reg_alpha,
        )

        if epoch % args.val_every == 0 or epoch == args.epochs:
            # 限制验证量: 100 batches × 12 (batch) × 4 (rank) = 4800 样本, 已足够稳定
            metrics = validate(model, val_loader, device, args.variant, local_rank,
                               max_batches=100,
                               reg_alpha=args.reg_alpha)
            elapsed = time.time() - t_ep

            if is_main:
                row = [
                    epoch, f"{train_loss:.4f}",
                    f"{metrics.get('val_loss', 0):.4f}",
                    f"{metrics.get('f1_macro', 0):.4f}",
                    f"{metrics.get('f1_micro', 0):.4f}",
                    f"{metrics.get('f1_macro_best', 0):.4f}",
                    f"{metrics.get('f1_best_threshold', 0):.3f}",
                    f"{metrics.get('ap_macro', 0):.4f}",
                    f"{metrics.get('ood_auc', 0.5):.4f}",
                    f"{metrics.get('f1_clean', 0):.4f}",
                    f"{metrics.get('f1_known', 0):.4f}",
                    f"{metrics.get('f1_mixed', 0):.4f}",
                    f"{metrics.get('f1_ood', 0):.4f}",
                    f"{metrics.get('mae_full', -1):.4f}",
                    f"{metrics.get('mae_known', -1):.4f}",
                    f"{metrics.get('mae_resid', -1):.4f}",
                    f"{elapsed:.1f}",
                ]
                with open(csv_path, "a", newline="") as f:
                    csv.writer(f).writerow(row)

                print(f"\n[Epoch {epoch:3d}] time={elapsed:.1f}s  "
                      f"train_loss={train_loss:.4f}  val_loss={metrics['val_loss']:.4f}  "
                      f"F1@{metrics.get('f1_threshold', 0.5):.2f}={metrics['f1_macro']:.4f}  "
                      f"F1_best@{metrics['f1_best_threshold']:.2f}={metrics['f1_macro_best']:.4f}  "
                      f"AP={metrics['ap_macro']:.4f}  "
                      f"OOD-AUC={metrics['ood_auc']:.4f}", flush=True)
                if args.variant == "regression":
                    print(f"           MAE(full)={metrics['mae_full']:.4f}  "
                          f"MAE(known12)={metrics['mae_known']:.4f}  "
                          f"MAE(resid)={metrics['mae_resid']:.4f}", flush=True)
                print(f"           Per-path F1: "
                      f"clean={metrics.get('f1_clean', 0):.3f}  "
                      f"known={metrics.get('f1_known', 0):.3f}  "
                      f"mixed={metrics.get('f1_mixed', 0):.3f}  "
                      f"ood={metrics.get('f1_ood', 0):.3f}\n", flush=True)

                # Save best (metric = f1_macro + ood_auc, 均衡两个目标)
                combined = metrics["f1_macro"] + metrics["ood_auc"]
                if combined > best_f1 + best_auc:
                    best_f1 = metrics["f1_macro"]
                    best_auc = metrics["ood_auc"]
                    torch.save({
                        "epoch": epoch,
                        "model": (model.module if world_size > 1 else model).state_dict(),
                        "metrics": metrics,
                        "args": vars(args),
                    }, out_dir / "best.pt")

    if is_main:
        print(f"\n[Done] variant={args.variant}  best_F1_macro={best_f1:.4f}  "
              f"best_OOD_AUC={best_auc:.4f}", flush=True)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
