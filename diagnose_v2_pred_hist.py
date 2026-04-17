"""快速诊断 V2 regression 模型的预测分布.

从 experiments/ablation_v2_alpha_sweep/alpha8/ckpt_latest.pt 或类似路径加载,
在 val 集上 forward 一遍, 打印:
  1. 正样本 (p_true > 0) 的预测值分布 (min, p25, p50, p75, max, mean)
  2. 负样本 (p_true == 0) 的预测值分布
  3. "噪声地板" 量化: 负样本预测 > 0.05 的比例
  4. 最优 per-op threshold
"""
import sys
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).parent / "code"))

from data.degradations import N_DEGRADATION_OPS, N_KNOWN_OPS, DEGRADATION_OPS
from data.dataset_ablation import AblationHSIDataset
from ablation_noise_head import NoiseHeadPipeline, SIZE_PRESETS
from torch.utils.data import DataLoader


def ddp_init_single():
    """单卡跑诊断, 避开 DDP."""
    import os
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29999"
    os.environ["RANK"] = "0"
    os.environ["WORLD_SIZE"] = "1"
    os.environ["LOCAL_RANK"] = "0"


def main():
    ckpt_path = Path("experiments/ablation_v2_alpha_sweep/alpha8/best.pt")
    print(f"[load] {ckpt_path}")

    device = torch.device("cuda:0")
    torch.cuda.set_device(0)

    # build model (must match sweep args: size=medium default)
    model = NoiseHeadPipeline(variant="regression", size="medium").to(device)

    # load weights (DDP-stripped)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt)
    new_state = {}
    for k, v in state.items():
        k = k.replace("module.", "", 1) if k.startswith("module.") else k
        new_state[k] = v
    missing, unexpected = model.load_state_dict(new_state, strict=False)
    print(f"[load] missing={len(missing)} unexpected={len(unexpected)}")
    model.eval()

    from data.dataset_ablation import ablation_collate_fn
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
    data_dirs = [d for d in ["./data/cleaned/ntire", "./data/cleaned/tokyotech", "./data/cleaned/harvard"] if Path(d).is_dir()]
    val_ds = AblationHSIDataset(
        data_dirs=data_dirs, patch_size=128, augment=False,
        degradation_config=deg_config, max_samples=100, seed=99999, verbose=True,
        path_probs=(0.15, 0.35, 0.25, 0.25),
    )
    loader = DataLoader(val_ds, batch_size=8, num_workers=2, shuffle=False,
                        collate_fn=ablation_collate_fn)
    print(f"[data] {len(val_ds)} val samples")

    all_pred = []
    all_true = []
    with torch.no_grad():
        for batch in loader:
            for g in batch["groups"]:
                np_ = g["noise_pattern"].to(device, non_blocking=True)
                wv = g["wavelengths"].to(device, non_blocking=True)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    out = model(np_, wv)
                all_pred.append(out.float().cpu())
                all_true.append(g["p_true"])
    pred = torch.cat(all_pred).numpy()   # [N, 13]
    true = torch.cat(all_true).numpy()
    print(f"[eval] pred {pred.shape} true {true.shape}")

    def quantiles(a):
        return {
            "n": len(a),
            "min": float(np.min(a)),
            "p25": float(np.percentile(a, 25)),
            "p50": float(np.percentile(a, 50)),
            "p75": float(np.percentile(a, 75)),
            "p95": float(np.percentile(a, 95)),
            "max": float(np.max(a)),
            "mean": float(np.mean(a)),
        }

    # 1. 正/负样本预测分布 (flatten across dims and samples)
    pos_pred = pred[true > 0]
    neg_pred = pred[true == 0]
    print("\n===== 预测值分布 =====")
    print(f"  正样本 (n={len(pos_pred)}): {quantiles(pos_pred)}")
    print(f"  负样本 (n={len(neg_pred)}): {quantiles(neg_pred)}")

    # 2. 噪声地板量化
    for thr in [0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20]:
        neg_over = (neg_pred > thr).mean()
        pos_over = (pos_pred > thr).mean()
        print(f"  thr={thr:.2f}: 负样本超阈比 (FPR)={neg_over:.3f}  "
              f"正样本超阈比 (TPR)={pos_over:.3f}")

    # 3. 每维 per-op 的分布 + 最优阈值
    print("\n===== Per-op 诊断 =====")
    for i in range(N_DEGRADATION_OPS):
        name = DEGRADATION_OPS[i] if i < len(DEGRADATION_OPS) else "residual"
        col_pred = pred[:, i]
        col_true = true[:, i]
        is_pos = col_true > 0
        n_pos, n_neg = int(is_pos.sum()), int((~is_pos).sum())
        # per-op best F1
        best_f1, best_thr = 0.0, 0.05
        for thr in np.arange(0.01, 0.5, 0.01):
            tp = ((col_pred > thr) & is_pos).sum()
            fp = ((col_pred > thr) & (~is_pos)).sum()
            fn = ((col_pred <= thr) & is_pos).sum()
            if tp == 0:
                continue
            p = tp / (tp + fp + 1e-8)
            r = tp / (tp + fn + 1e-8)
            f = 2 * p * r / (p + r + 1e-8)
            if f > best_f1:
                best_f1, best_thr = f, float(thr)
        neg_mean = float(col_pred[~is_pos].mean()) if n_neg > 0 else 0.0
        pos_mean = float(col_pred[is_pos].mean()) if n_pos > 0 else 0.0
        print(f"  [{i:2d}] {name:18s} n_pos={n_pos:4d} n_neg={n_neg:4d}  "
              f"neg_mean={neg_mean:.3f}  pos_mean={pos_mean:.3f}  "
              f"best_F1={best_f1:.3f}@thr={best_thr:.2f}")


if __name__ == "__main__":
    main()
