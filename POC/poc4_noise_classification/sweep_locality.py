"""
POC4 Spectral Locality Bias 实验
==================================
对比测试 SpectralMixer 加 wavelength locality bias 的效果。
分类器用已验证最优的 D_large (纯 CNN)。

4组对比:
  - M: 无 bias (baseline, 重跑 D_large)
  - N: bias α_init=0.001 (弱局部性)
  - O: bias α_init=0.01  (中局部性)
  - P: bias α_init=0.1   (强局部性)
"""

import os, sys, time, json, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
import types
_code_pkg = types.ModuleType("code")
_code_pkg.__path__ = [os.path.join(_PROJECT_ROOT, "code")]
_code_pkg.__package__ = "code"
sys.modules["code"] = _code_pkg
sys.path.insert(0, _PROJECT_ROOT)

from code.data.dataset import DualBandDataset, dual_band_collate_fn
from code.data.degradations import DEGRADATION_OPS, N_DEGRADATION_OPS
from code.models.cwpe import CWPE


# ===== SpectralMixer with Locality Bias =====

class SpectralMixer(nn.Module):
    """光谱混合器 (带可选 wavelength locality bias)

    locality bias 公式:
        attn_biased = attn + locality_bias
        locality_bias[i,j] = -α * (anchor_wav_i - input_wav_j)² / bandwidth²

    α 可学习, α > 0 时近波段权重更高, α → 0 退化为原始无 bias 版本。
    bandwidth 归一化波长距离到 [0, 1] 量级。
    """
    def __init__(self, c_anchor=32, d_model=64, n_heads=4,
                 wav_min=350.0, wav_max=1100.0,
                 use_locality_bias=False, alpha_init=0.01):
        super().__init__()
        self.c_anchor, self.d_model, self.n_heads = c_anchor, d_model, n_heads
        self.head_dim = d_model // n_heads
        self.use_locality_bias = use_locality_bias

        self.cwpe = CWPE(d_model=d_model, wav_min=wav_min, wav_max=wav_max)
        n_vis = int(c_anchor * 0.6); n_nir = c_anchor - n_vis
        self.anchor_wavelengths = nn.Parameter(torch.cat([
            torch.linspace(wav_min, 700.0, n_vis),
            torch.linspace(700.0, wav_max, n_nir),
        ]), requires_grad=True)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.head_log_temps = nn.Parameter(torch.linspace(-1.0, 1.0, n_heads))
        self.head_logits = nn.Parameter(torch.zeros(n_heads))
        self.conv = nn.Sequential(
            nn.Conv2d(c_anchor, c_anchor * 2, 1, bias=False),
            nn.GroupNorm(min(8, c_anchor), c_anchor * 2), nn.GELU(),
            nn.Conv2d(c_anchor * 2, c_anchor, 1, bias=False),
            nn.GroupNorm(min(8, c_anchor), c_anchor),
        )

        # Locality bias: 每个 head 一个可学习的 log_alpha
        if use_locality_bias:
            # log_alpha: 可学习, exp(log_alpha) = α ≥ 0
            self.log_alpha = nn.Parameter(
                torch.full((n_heads,), float(np.log(alpha_init + 1e-8)))
            )
            self.bandwidth = wav_max - wav_min  # 归一化用

    def forward(self, x, wavelengths):
        anchor_feat = self.cwpe(self.anchor_wavelengths.unsqueeze(0))
        input_feat = self.cwpe(wavelengths.unsqueeze(0))
        Q = self.q_proj(anchor_feat).squeeze(0).view(self.c_anchor, self.n_heads, self.head_dim).permute(1, 0, 2)
        K = self.k_proj(input_feat).squeeze(0).view(-1, self.n_heads, self.head_dim).permute(1, 0, 2)
        attn = torch.matmul(Q, K.transpose(-2, -1))
        temps = self.head_log_temps.exp()
        attn = attn * ((1.0 / (self.head_dim ** 0.5)) / temps).view(-1, 1, 1)

        # === Locality Bias ===
        if self.use_locality_bias:
            # 计算波长距离矩阵: [c_anchor, C_in]
            anchor_wav = self.anchor_wavelengths  # [c_anchor]
            input_wav = wavelengths                # [C_in]
            # 归一化距离平方
            dist_sq = ((anchor_wav[:, None] - input_wav[None, :]) / self.bandwidth) ** 2
            # [c_anchor, C_in] → [1, c_anchor, C_in] (broadcast to heads)
            alpha = self.log_alpha.exp()  # [n_heads], ≥ 0
            # bias: [n_heads, c_anchor, C_in]
            locality_bias = -alpha[:, None, None] * dist_sq[None, :, :]
            attn = attn + locality_bias

        M = F.softmax(attn, dim=-1)
        B, C_in, H, W = x.shape
        x_flat = x.view(B, C_in, H * W)
        mixed = torch.einsum('hac,bcn->bhan', M, x_flat)
        hw = F.softmax(self.head_logits, dim=0)
        mixed = (mixed * hw.view(1, -1, 1, 1)).sum(dim=1)
        return self.conv(mixed.view(B, self.c_anchor, H, W))


# ===== D_large 分类器 (已验证最优) =====

class SpectralStats(nn.Module):
    def __init__(self, d_out=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(4, 32, 3, padding=1, bias=False), nn.GroupNorm(4, 32), nn.GELU(),
            nn.Conv1d(32, 64, 3, padding=1, bias=False), nn.GroupNorm(4, 64), nn.GELU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Linear(64, d_out), nn.GELU(),
        )
    def forward(self, x):
        B, C, H, W = x.shape
        f = x.view(B, C, -1)
        m, s = f.mean(-1), f.std(-1)
        g = F.pad(torch.diff(m, dim=-1), (0,1))
        gs = F.pad(torch.diff(s, dim=-1), (0,1))
        return self.net(torch.stack([m, s, g, gs], 1))


class NoiseClassifier(nn.Module):
    def __init__(self, config):
        super().__init__()
        c_anchor = config["c_anchor"]
        hidden = config["hidden"]
        depth = config["depth"]
        d_cls = config["d_cls"]
        dropout = config.get("dropout", 0.1)

        # SpectralMixer with optional locality bias
        self.mixer = SpectralMixer(
            c_anchor=c_anchor,
            d_model=config.get("d_model", 128),
            use_locality_bias=config.get("use_locality_bias", False),
            alpha_init=config.get("alpha_init", 0.01),
        )

        # CNN encoder
        layers = []
        ch = c_anchor
        for i in range(depth):
            out_ch = min(hidden * (2 ** i), 512)
            layers.extend([
                nn.Conv2d(ch, out_ch, 3, stride=2, padding=1, bias=False),
                nn.GroupNorm(8, out_ch), nn.GELU(),
            ])
            ch = out_ch
        layers.extend([nn.AdaptiveAvgPool2d(1), nn.Flatten()])
        self.encoder = nn.Sequential(*layers)

        # SpectralStats + Classifier
        self.spec_branch = SpectralStats(64)
        self.cls_head = nn.Sequential(
            nn.LayerNorm(ch + 64),
            nn.Linear(ch + 64, d_cls), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_cls, N_DEGRADATION_OPS),
        )

    def forward(self, x, wav):
        feat = self.mixer(x, wav)
        z = self.encoder(feat)
        s = self.spec_branch(feat)
        z = torch.cat([z, s], dim=-1)
        return self.cls_head(z)


# ===== 4 组配置 =====
CONFIGS = {
    # M: 无 bias (D_large baseline)
    "M_no_bias": {
        "c_anchor": 64, "hidden": 256, "depth": 4, "d_cls": 512,
        "lr": 5e-4, "dropout": 0.2, "d_model": 128,
        "use_locality_bias": False,
        "label": "D_large (无 locality bias)",
    },
    # N: 弱 bias (α=0.001)
    "N_weak": {
        "c_anchor": 64, "hidden": 256, "depth": 4, "d_cls": 512,
        "lr": 5e-4, "dropout": 0.2, "d_model": 128,
        "use_locality_bias": True, "alpha_init": 0.001,
        "label": "D_large + locality bias (α=0.001, 弱)",
    },
    # O: 中 bias (α=0.01)
    "O_medium": {
        "c_anchor": 64, "hidden": 256, "depth": 4, "d_cls": 512,
        "lr": 5e-4, "dropout": 0.2, "d_model": 128,
        "use_locality_bias": True, "alpha_init": 0.01,
        "label": "D_large + locality bias (α=0.01, 中)",
    },
    # P: 强 bias (α=0.1)
    "P_strong": {
        "c_anchor": 64, "hidden": 256, "depth": 4, "d_cls": 512,
        "lr": 5e-4, "dropout": 0.2, "d_model": 128,
        "use_locality_bias": True, "alpha_init": 0.1,
        "label": "D_large + locality bias (α=0.1, 强)",
    },
}


def compute_metrics(preds, targets):
    preds_b = (preds > 0.5).float()
    per_class = {}
    for i, name in enumerate(DEGRADATION_OPS):
        tp = (preds_b[:, i] * targets[:, i]).sum().item()
        fp = (preds_b[:, i] * (1 - targets[:, i])).sum().item()
        fn = ((1 - preds_b[:, i]) * targets[:, i]).sum().item()
        p = tp / (tp + fp + 1e-8); r = tp / (tp + fn + 1e-8)
        per_class[name] = 2 * p * r / (p + r + 1e-8)
    return np.mean(list(per_class.values())), per_class


def train_config(config_name, config, train_loader, val_loader, device, epochs):
    model = NoiseClassifier(config).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n  [{config_name}] {config['label']}", flush=True)
    print(f"  [{config_name}] params={n_params:,} ({n_params/1e6:.2f}M), GPU={device}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_f1 = 0; best_pc = {}; history = []

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        all_p, all_t = [], []
        for batch in train_loader:
            for g in batch["groups"]:
                c, d, lb, w = (g["clean"].to(device), g["degraded"].to(device),
                               g["deg_labels"].to(device), g["wavelengths"].to(device))
                logits = model(d - c, w)
                pw = ((lb.shape[0] - lb.sum(0)) / (lb.sum(0) + 1)).clamp(1, 10)
                loss = F.binary_cross_entropy_with_logits(logits, lb, pos_weight=pw)
                optimizer.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                all_p.append(torch.sigmoid(logits).detach().cpu())
                all_t.append(lb.cpu())
        tr_f1, _ = compute_metrics(torch.cat(all_p), torch.cat(all_t))

        model.eval()
        all_p, all_t = [], []
        with torch.no_grad():
            for batch in val_loader:
                for g in batch["groups"]:
                    c, d, lb, w = (g["clean"].to(device), g["degraded"].to(device),
                                   g["deg_labels"].to(device), g["wavelengths"].to(device))
                    logits = model(d - c, w)
                    all_p.append(torch.sigmoid(logits).cpu())
                    all_t.append(lb.cpu())
        va_f1, pc = compute_metrics(torch.cat(all_p), torch.cat(all_t))
        scheduler.step()
        dt = time.time() - t0

        mk = ""
        if va_f1 > best_f1:
            best_f1 = va_f1; best_pc = pc; mk = " ✅"
        history.append({"epoch": epoch, "tr_f1": tr_f1, "va_f1": va_f1})

        # 打印 log_alpha 学到的值
        alpha_str = ""
        if config.get("use_locality_bias", False):
            alphas = model.mixer.log_alpha.exp().detach().cpu().tolist()
            alpha_str = f" α=[{', '.join(f'{a:.4f}' for a in alphas[:4])}]"

        if epoch % 10 == 0 or epoch <= 3 or epoch == epochs:
            weak = [f"{k}:{v:.2f}" for k, v in pc.items() if v < 0.9]
            weak_str = f" weak=[{', '.join(weak[:3])}]" if weak else " ALL>0.9! 🎉"
            print(f"  [{config_name}] Ep{epoch:>3d} TrF1={tr_f1:.3f} VaF1={va_f1:.3f}{mk} |{weak_str}{alpha_str} | {dt:.0f}s",
                  flush=True)

    print(f"\n  [{config_name}] === FINAL: Best Val F1 = {best_f1:.4f} ===", flush=True)
    above90 = sum(1 for v in best_pc.values() if v >= 0.9)
    print(f"  [{config_name}] {above90}/{len(best_pc)} 类 ≥ 0.9", flush=True)
    for name in DEGRADATION_OPS:
        v = best_pc.get(name, 0)
        mark = "✅" if v >= 0.9 else "❌"
        print(f"    {mark} {name:20s}: {v:.3f}", flush=True)

    if config.get("use_locality_bias", False):
        alphas = model.mixer.log_alpha.exp().detach().cpu().tolist()
        print(f"  [{config_name}] 最终 α (per head): {alphas}", flush=True)

    return best_f1, best_pc, history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, choices=list(CONFIGS.keys()))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--max_samples", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    config = CONFIGS[args.config]

    base = os.path.join(_PROJECT_ROOT, "data", "cleaned")
    dataset = DualBandDataset(
        vis_dirs=[os.path.join(base, "ntire"), os.path.join(base, "harvard")],
        visnir_dirs=[os.path.join(base, "hytexila"), os.path.join(base, "libhsi")],
        patch_size=64, augment=True, max_samples=args.max_samples, seed=42,
    )
    n_val = max(1, int(len(dataset) * 0.1))
    n_train = len(dataset) - n_val
    train_ds, val_ds = random_split(dataset, [n_train, n_val],
                                     generator=torch.Generator().manual_seed(42))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=4, collate_fn=dual_band_collate_fn, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=4, collate_fn=dual_band_collate_fn, pin_memory=True)
    print(f"  数据: 训练 {n_train}, 验证 {n_val}", flush=True)

    f1, pc, hist = train_config(args.config, config, train_loader, val_loader, device, args.epochs)

    out_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(out_dir, exist_ok=True)
    result = {"config": args.config, "label": config["label"], "best_f1": f1,
              "per_class": pc, "history": hist, "params": config}
    with open(os.path.join(out_dir, f"sweep_{args.config}.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n  结果已保存: results/sweep_{args.config}.json", flush=True)


if __name__ == "__main__":
    main()
