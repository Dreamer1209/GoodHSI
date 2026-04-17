"""reeval_both.py — 用修复后的 metric 同时重评 V1 BCE + V2 Regression best ckpts.

输出:
    - 标准阈值 F1 (V1=0.5, V2=0.05)
    - best-threshold F1
    - AP (threshold-free)
    - OOD-AUC
    - V2 的 MAE
"""
import argparse, os, sys
_code_dir = os.path.dirname(os.path.abspath(__file__))
if _code_dir not in sys.path: sys.path.insert(0, _code_dir)

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.dataset_ablation import AblationHSIDataset, ablation_collate_fn
from data.degradations import N_DEGRADATION_OPS, N_KNOWN_OPS, DEGRADATION_OPS
from ablation_noise_head import NoiseHeadPipeline, compute_metrics


def build_val_loader(patch_size=128, batch_size=16, n_workers=2):
    deg_cfg = {
        "n_cascade": [1, 3], "blur_sigma_range": [0.5, 5.0], "downscale_range": [2, 4],
        "illumination_shift": 0.2, "gaussian_noise_sigma": [0.01, 0.1],
        "poisson_scale": [0.5, 5.0], "dead_pixel_ratio": [0.001, 0.02], "dead_pixel_cluster": True,
        "stripe_prob": 0.5, "stripe_intensity": [0.05, 0.3], "impulse_noise_ratio": [0.001, 0.02],
        "spectral_smooth_sigma": [0.3, 3.0], "smile_shift_pixels": [0.0, 1.0],
        "keystone_shift_pixels": [0.0, 1.0], "band_dropout_ratio": [0.02, 0.25],
    }
    dirs = [f"./data/cleaned/{d}" for d in
            ["ntire", "tokyotech", "harvard", "hytexila", "libhsi"]]
    dirs = [d for d in dirs if os.path.isdir(d)]
    ds = AblationHSIDataset(
        data_dirs=dirs, patch_size=patch_size, augment=False,
        degradation_config=deg_cfg, seed=99999, verbose=True,
        path_probs=(0.15, 0.35, 0.25, 0.25),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=False,
                      num_workers=n_workers, collate_fn=ablation_collate_fn,
                      pin_memory=True)


def evaluate(ckpt_path, variant, val_loader, n_val_batches, dev):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m = NoiseHeadPipeline(variant=variant).to(dev)
    m.load_state_dict(ckpt["model"])
    m.eval()

    all_out, all_lab, all_pt, all_pth = [], [], [], []
    with torch.no_grad():
        for step, batch in enumerate(val_loader):
            if step >= n_val_batches: break
            for g in batch["groups"]:
                x = g["noise_pattern"].to(dev)
                w = g["wavelengths"].to(dev)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    out = m(x, w)
                all_out.append(out.float().cpu())
                all_lab.append(g["deg_labels"])
                all_pt.append(g["p_true"])
                all_pth.append(g["path_type"])
    out = torch.cat(all_out); lab = torch.cat(all_lab)
    pt = torch.cat(all_pt); pth = torch.cat(all_pth)
    print(f"\n[{variant}] Eval on {out.shape[0]} samples  (from {ckpt_path})")
    print(f"   ckpt epoch={ckpt['epoch']}")
    metrics = compute_metrics(
        {"output": out},
        {"deg_labels": lab, "p_true": pt, "path_type": pth},
        variant,
    )
    return metrics


def print_side_by_side(m1, m2):
    print("\n" + "="*75)
    print(f"{'Metric':<26s}{'V1 BCE':>14s}{'V2 Regression':>18s}{'Δ (V2-V1)':>14s}")
    print("-"*75)

    def row(name, k, fmt="{:.4f}", v1_only=False, v2_only=False):
        v1 = m1.get(k, None); v2 = m2.get(k, None)
        s1 = fmt.format(v1) if (v1 is not None and not v2_only) else "—"
        s2 = fmt.format(v2) if (v2 is not None and not v1_only) else "—"
        d  = f"{v2-v1:+.4f}" if (v1 is not None and v2 is not None) else "—"
        print(f"{name:<26s}{s1:>14s}{s2:>18s}{d:>14s}")

    row("F1 (std threshold)", "f1_macro")
    row("F1 (best threshold)", "f1_macro_best")
    row("  best threshold", "f1_best_threshold", "{:.3f}")
    row("F1_micro", "f1_micro")
    row("AP (threshold-free)", "ap_macro")
    row("OOD-AUC", "ood_auc")
    print("-"*75)
    print("  Per-path F1 (standard threshold):")
    for n in ["clean", "known", "mixed", "ood"]:
        row(f"  f1_{n}", f"f1_{n}")
    print("-"*75)
    row("MAE (full 13-dim)", "mae_full", v2_only=True)
    row("MAE (known 12-dim)", "mae_known", v2_only=True)
    row("MAE (residual dim 13)", "mae_resid", v2_only=True)
    print("="*75)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bce-ckpt", default="experiments/ablation_noise_head/bce/best.pt")
    ap.add_argument("--reg-ckpt", default="experiments/ablation_noise_head/regression/best.pt")
    ap.add_argument("--n-batches", type=int, default=200)
    ap.add_argument("--patch-size", type=int, default=128)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    val_loader = build_val_loader(patch_size=args.patch_size)
    m1 = evaluate(args.bce_ckpt, "bce", val_loader, args.n_batches, dev)
    m2 = evaluate(args.reg_ckpt, "regression", val_loader, args.n_batches, dev)
    print_side_by_side(m1, m2)


if __name__ == "__main__":
    main()
