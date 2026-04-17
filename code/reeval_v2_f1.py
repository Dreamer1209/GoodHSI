"""
reeval_v2_f1.py — 用正确阈值重新评估 V2 regression 的 F1.

核心问题: 原 compute_metrics 用 p_hat > 0.5 判 "op applied", 但 V2 预测的是
连续归一化强度 (p_true ∈ [0, 1]). 当退化较轻 (p_true < 0.5) 时被误判为 "未施加".

解决: 用更低阈值 (0.05 / 0.10 / 0.15) 扫一遍, 找最佳 F1.
"""

import argparse
import json
import os
import sys
from pathlib import Path

_code_dir = os.path.dirname(os.path.abspath(__file__))
if _code_dir not in sys.path:
    sys.path.insert(0, _code_dir)

import numpy as np
import torch
from torch.utils.data import DataLoader, DistributedSampler

from data.dataset_ablation import AblationHSIDataset, ablation_collate_fn
from data.degradations import N_DEGRADATION_OPS, N_KNOWN_OPS, DEGRADATION_OPS
from ablation_noise_head import NoiseHeadPipeline


def compute_f1_at_threshold(probs, deg_labels, threshold):
    """Multi-label F1 with given threshold on first N_KNOWN_OPS."""
    pred = (probs[:, :N_KNOWN_OPS] > threshold).float()
    tgt = deg_labels[:, :N_KNOWN_OPS]
    tp = (pred * tgt).sum(dim=0)
    fp = (pred * (1 - tgt)).sum(dim=0)
    fn = ((1 - pred) * tgt).sum(dim=0)
    prec = tp / (tp + fp + 1e-6)
    rec = tp / (tp + fn + 1e-6)
    f1 = 2 * prec * rec / (prec + rec + 1e-6)

    # Micro
    ttp, tfp, tfn = tp.sum(), fp.sum(), fn.sum()
    mp = ttp / (ttp + tfp + 1e-6)
    mr = ttp / (ttp + tfn + 1e-6)
    micro = 2 * mp * mr / (mp + mr + 1e-6)

    return {
        "macro": float(f1.mean()),
        "micro": float(micro),
        "per_op": {DEGRADATION_OPS[i]: float(f1[i]) for i in range(N_KNOWN_OPS)},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="experiments/ablation_noise_head/regression/best.pt")
    ap.add_argument("--patch-size", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--n-val-batches", type=int, default=200)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    dev = torch.device(args.device)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = NoiseHeadPipeline(variant="regression").to(dev)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"[Loaded] {args.ckpt}")
    print(f"[Ckpt metrics] epoch={ckpt['epoch']}  metrics={ckpt['metrics']}")

    deg_cfg = {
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

    data_dirs = [
        "./data/cleaned/ntire", "./data/cleaned/tokyotech", "./data/cleaned/harvard",
        "./data/cleaned/hytexila", "./data/cleaned/libhsi",
    ]
    data_dirs = [d for d in data_dirs if os.path.isdir(d)]

    val_ds = AblationHSIDataset(
        data_dirs=data_dirs, patch_size=args.patch_size, augment=False,
        degradation_config=deg_cfg, seed=99999, verbose=True,
        path_probs=(0.15, 0.35, 0.25, 0.25),
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=ablation_collate_fn,
        pin_memory=True, drop_last=False,
    )

    all_probs = []
    all_labels = []
    all_ptrue = []
    all_path = []
    print(f"[Eval] Running inference on {args.n_val_batches} val batches...")

    with torch.no_grad():
        for step, batch in enumerate(val_loader):
            if step >= args.n_val_batches:
                break
            for group in batch["groups"]:
                noise_pattern = group["noise_pattern"].to(dev, non_blocking=True)
                wav = group["wavelengths"].to(dev, non_blocking=True)
                deg_labels = group["deg_labels"].to(dev, non_blocking=True)
                p_true = group["p_true"].to(dev, non_blocking=True)
                path = group["path_type"].to(dev, non_blocking=True)

                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    out = model(noise_pattern, wav)  # sigmoid output for V2

                all_probs.append(out.float().cpu())
                all_labels.append(deg_labels.cpu())
                all_ptrue.append(p_true.cpu())
                all_path.append(path.cpu())

    all_probs = torch.cat(all_probs)
    all_labels = torch.cat(all_labels)
    all_ptrue = torch.cat(all_ptrue)
    all_path = torch.cat(all_path)
    print(f"[Eval] Gathered {all_probs.shape[0]} samples")

    # Sweep thresholds
    print("\n=== F1 Sweep (V2 Regression, re-evaluated) ===")
    print(f"{'threshold':<12s}{'F1_macro':<12s}{'F1_micro':<12s}")
    print("-" * 36)
    for t in [0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.50]:
        m = compute_f1_at_threshold(all_probs, all_labels, t)
        print(f"  {t:<10.2f}{m['macro']:<12.4f}{m['micro']:<12.4f}")

    # Best threshold (by macro F1)
    best_t, best_f1 = 0.05, 0
    for t in np.arange(0.01, 0.3, 0.01):
        m = compute_f1_at_threshold(all_probs, all_labels, float(t))
        if m["macro"] > best_f1:
            best_f1 = m["macro"]
            best_t = float(t)
    m_best = compute_f1_at_threshold(all_probs, all_labels, best_t)
    print(f"\n=== Best threshold = {best_t:.2f} ===")
    print(f"F1_macro = {m_best['macro']:.4f}")
    print(f"F1_micro = {m_best['micro']:.4f}")
    print("Per-op F1:")
    for op, f1 in m_best['per_op'].items():
        print(f"  {op:<20s} {f1:.4f}")

    # Per-path F1 at best threshold
    pred_binary = (all_probs[:, :N_KNOWN_OPS] > best_t).float()
    tgt_binary = all_labels[:, :N_KNOWN_OPS]
    print("\n=== Per-path F1 (at best threshold) ===")
    for pid, name in [(0, "clean"), (1, "known"), (2, "mixed"), (3, "ood")]:
        mask = (all_path == pid)
        if mask.sum() < 5: continue
        pb, tb = pred_binary[mask], tgt_binary[mask]
        tp = (pb * tb).sum()
        fp = (pb * (1 - tb)).sum()
        fn = ((1 - pb) * tb).sum()
        p = tp / (tp + fp + 1e-6)
        r = tp / (tp + fn + 1e-6)
        f1 = 2 * p * r / (p + r + 1e-6)
        print(f"  {name:<10s} (n={int(mask.sum())})  F1={f1:.4f}  P={p:.3f}  R={r:.3f}")

    # MAE summary
    print("\n=== MAE Summary ===")
    mae_full = (all_probs - all_ptrue).abs().mean().item()
    mae_known = (all_probs[:, :N_KNOWN_OPS] - all_ptrue[:, :N_KNOWN_OPS]).abs().mean().item()
    mae_resid = (all_probs[:, -1] - all_ptrue[:, -1]).abs().mean().item()
    print(f"  MAE full       = {mae_full:.4f}")
    print(f"  MAE known 12   = {mae_known:.4f}")
    print(f"  MAE residual   = {mae_resid:.4f}")

    # Same evaluation for V1 BCE for comparison (if ckpt exists)
    v1_ckpt_path = args.ckpt.replace("/regression/", "/bce/")
    if os.path.exists(v1_ckpt_path):
        print("\n" + "=" * 50)
        print("=== V1 BCE Baseline (standard threshold 0.5) ===")
        print("=" * 50)
        v1_ckpt = torch.load(v1_ckpt_path, map_location="cpu", weights_only=False)
        m1 = NoiseHeadPipeline(variant="bce").to(dev)
        m1.load_state_dict(v1_ckpt["model"])
        m1.eval()

        all_probs_v1 = []
        all_labels_v1 = []
        all_ptrue_v1 = []
        all_path_v1 = []

        val_ds.rng = np.random.RandomState(99999)  # reset same seed
        val_loader2 = DataLoader(
            val_ds, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, collate_fn=ablation_collate_fn,
            pin_memory=True,
        )
        with torch.no_grad():
            for step, batch in enumerate(val_loader2):
                if step >= args.n_val_batches: break
                for group in batch["groups"]:
                    noise_pattern = group["noise_pattern"].to(dev, non_blocking=True)
                    wav = group["wavelengths"].to(dev, non_blocking=True)
                    deg_labels = group["deg_labels"].to(dev, non_blocking=True)
                    p_true = group["p_true"].to(dev, non_blocking=True)
                    path = group["path_type"].to(dev, non_blocking=True)
                    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                        out = torch.sigmoid(m1(noise_pattern, wav))
                    all_probs_v1.append(out.float().cpu())
                    all_labels_v1.append(deg_labels.cpu())
                    all_ptrue_v1.append(p_true.cpu())
                    all_path_v1.append(path.cpu())

        all_probs_v1 = torch.cat(all_probs_v1)
        all_labels_v1 = torch.cat(all_labels_v1)
        all_path_v1 = torch.cat(all_path_v1)
        m_v1 = compute_f1_at_threshold(all_probs_v1, all_labels_v1, 0.5)
        print(f"F1_macro (t=0.5) = {m_v1['macro']:.4f}")
        print(f"F1_micro (t=0.5) = {m_v1['micro']:.4f}")

        # Also sweep for V1
        print("\n--- V1 threshold sweep ---")
        print(f"{'threshold':<12s}{'F1_macro':<12s}")
        for t in [0.10, 0.20, 0.30, 0.40, 0.50, 0.60]:
            m_v1_t = compute_f1_at_threshold(all_probs_v1, all_labels_v1, t)
            print(f"  {t:<10.2f}{m_v1_t['macro']:<12.4f}")


if __name__ == "__main__":
    main()
