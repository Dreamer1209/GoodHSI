"""Debug V2 predictions."""
import os, sys
_code_dir = os.path.dirname(os.path.abspath(__file__))
if _code_dir not in sys.path: sys.path.insert(0, _code_dir)
import torch
from torch.utils.data import DataLoader
from data.dataset_ablation import AblationHSIDataset, ablation_collate_fn
from data.degradations import N_KNOWN_OPS, N_DEGRADATION_OPS, DEGRADATION_OPS
from ablation_noise_head import NoiseHeadPipeline

dev = torch.device("cuda:0")

deg_cfg = {
    "n_cascade": [1, 3], "blur_sigma_range": [0.5, 5.0], "downscale_range": [2, 4],
    "illumination_shift": 0.2, "gaussian_noise_sigma": [0.01, 0.1],
    "poisson_scale": [0.5, 5.0], "dead_pixel_ratio": [0.001, 0.02], "dead_pixel_cluster": True,
    "stripe_prob": 0.5, "stripe_intensity": [0.05, 0.3], "impulse_noise_ratio": [0.001, 0.02],
    "spectral_smooth_sigma": [0.3, 3.0], "smile_shift_pixels": [0.0, 1.0],
    "keystone_shift_pixels": [0.0, 1.0], "band_dropout_ratio": [0.02, 0.25],
}

ds = AblationHSIDataset(
    data_dirs=["./data/cleaned/ntire", "./data/cleaned/tokyotech", "./data/cleaned/harvard",
               "./data/cleaned/hytexila", "./data/cleaned/libhsi"],
    patch_size=128, augment=False, degradation_config=deg_cfg, seed=99999,
    path_probs=(0.0, 1.0, 0.0, 0.0),  # all known path
)
dl = DataLoader(ds, batch_size=4, shuffle=False, num_workers=0, collate_fn=ablation_collate_fn)

ckpt = torch.load("experiments/ablation_noise_head/regression/best.pt", map_location="cpu", weights_only=False)
model = NoiseHeadPipeline(variant="regression").to(dev)
model.load_state_dict(ckpt["model"])
model.eval()
print(f"Loaded epoch={ckpt['epoch']}")

for bi, batch in enumerate(dl):
    if bi >= 3: break
    for gi, g in enumerate(batch["groups"]):
        np_inp = g["noise_pattern"].to(dev)
        wav = g["wavelengths"].to(dev)
        tgt = g["p_true"].to(dev)
        lab = g["deg_labels"].to(dev)
        with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
            p = model(np_inp, wav).float()

        print(f"\n--- Batch {bi} Group {gi} (n={p.size(0)}) ---")
        for s in range(p.size(0)):
            print(f"  Sample {s}:")
            print(f"    tgt_label = {lab[s].cpu().numpy().round(0).astype(int).tolist()}")
            print(f"    tgt_param = {[f'{v:.2f}' for v in tgt[s].cpu().numpy()]}")
            print(f"    pred      = {[f'{v:.3f}' for v in p[s].cpu().numpy()]}")

print("\n=== Aggregate stats ===")
all_p, all_t, all_l = [], [], []
for bi, batch in enumerate(dl):
    if bi >= 20: break
    for g in batch["groups"]:
        np_inp = g["noise_pattern"].to(dev); wav = g["wavelengths"].to(dev)
        with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
            pr = model(np_inp, wav).float()
        all_p.append(pr.cpu()); all_t.append(g["p_true"]); all_l.append(g["deg_labels"])

all_p = torch.cat(all_p); all_t = torch.cat(all_t); all_l = torch.cat(all_l)
print(f"N samples: {all_p.size(0)}")
for i, op in enumerate(DEGRADATION_OPS[:N_DEGRADATION_OPS]):
    p_i, t_i, l_i = all_p[:, i], all_t[:, i], all_l[:, i]
    print(f"  {op:<18s}  pred[min/max/mean]=[{p_i.min():.3f}/{p_i.max():.3f}/{p_i.mean():.3f}]  "
          f"tgt_p[min/max/mean]=[{t_i.min():.3f}/{t_i.max():.3f}/{t_i.mean():.3f}]  "
          f"label_pos={int(l_i.sum())}/{l_i.size(0)}")
