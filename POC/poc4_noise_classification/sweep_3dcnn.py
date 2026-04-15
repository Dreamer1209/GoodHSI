"""
POC4 Factorized 3D CNN 实验
=============================
直接把噪声残差当 3D 体数据 [C, H, W] 处理。
不需要 SpectralMixer / CWPE / 锚点 — 光谱维用线性插值统一。

核心: Factorized 3D Conv = SpectralConv(k,1,1) + SpatialConv(1,k,k)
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


# ===== Factorized 3D Conv Block =====

class SepConv3DBlock(nn.Module):
    """可分离 3D 卷积块: SpectralConv + SpatialConv + 残差

    数据格式: [B, C, D, H, W]  (D=光谱维, H,W=空间维)

    SpectralConv: Conv3d(k, 1, 1) → 沿光谱轴卷积
    SpatialConv:  Conv3d(1, k, k) → 沿空间轴卷积
    """
    def __init__(self, in_ch, out_ch, spec_kernel=3,
                 spatial_stride=1, spectral_stride=1):
        super().__init__()
        # 光谱卷积 (沿 D 轴)
        self.spec_conv = nn.Conv3d(
            in_ch, out_ch,
            kernel_size=(spec_kernel, 1, 1),
            stride=(spectral_stride, 1, 1),
            padding=(spec_kernel // 2, 0, 0),
            bias=False,
        )
        self.spec_norm = nn.GroupNorm(min(8, out_ch), out_ch)

        # 空间卷积 (沿 H, W 轴)
        self.spat_conv = nn.Conv3d(
            out_ch, out_ch,
            kernel_size=(1, 3, 3),
            stride=(1, spatial_stride, spatial_stride),
            padding=(0, 1, 1),
            bias=False,
        )
        self.spat_norm = nn.GroupNorm(min(8, out_ch), out_ch)
        self.act = nn.GELU()

        # 残差连接 (维度不匹配时用 1×1×1 投影)
        self.use_residual = (in_ch == out_ch and
                             spatial_stride == 1 and spectral_stride == 1)
        if not self.use_residual and (spatial_stride > 1 or spectral_stride > 1 or in_ch != out_ch):
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_ch, out_ch, 1,
                          stride=(spectral_stride, spatial_stride, spatial_stride),
                          bias=False),
                nn.GroupNorm(min(8, out_ch), out_ch),
            )
        else:
            self.shortcut = None

    def forward(self, x):
        identity = x

        # Spectral → Spatial (factorized)
        out = self.act(self.spec_norm(self.spec_conv(x)))
        out = self.act(self.spat_norm(self.spat_conv(out)))

        # 残差
        if self.use_residual:
            out = out + identity
        elif self.shortcut is not None:
            out = out + self.shortcut(identity)

        return out


# ===== 完整 3D CNN 分类器 =====

class FactorizedConv3DClassifier(nn.Module):
    """可分离 3D CNN 噪声分类器

    数据流:
        noise_residual [B, C_in, H, W]  (C_in 可变)
        → spectral_interpolate → [B, D_fixed, H, W]
        → unsqueeze → [B, 1, D, H, W]
        → SepConv3D ×N (逐步下采样光谱+空间)
        → spectral_pool → squeeze → [B, C_last, h, w]
        → spatial_pool → [B, C_last]
        → Linear → [B, 11]
    """
    def __init__(self, config):
        super().__init__()
        self.d_spectral = config["d_spectral"]  # 统一光谱维度
        channels = config["channels"]           # e.g. [32, 64, 128, 256]
        spec_kernel = config.get("spec_kernel", 3)

        # 3D Conv stem: 1 → channels[0]
        self.stem = nn.Sequential(
            nn.Conv3d(1, channels[0], kernel_size=(spec_kernel, 3, 3),
                      padding=(spec_kernel // 2, 1, 1), bias=False),
            nn.GroupNorm(min(8, channels[0]), channels[0]),
            nn.GELU(),
        )

        # 逐层下采样
        self.blocks = nn.ModuleList()
        for i in range(len(channels) - 1):
            # 奇数层: 空间下采样 (stride H,W=2)
            # 偶数层: 空间+光谱同时下采样
            if i % 2 == 0:
                self.blocks.append(SepConv3DBlock(
                    channels[i], channels[i + 1], spec_kernel=spec_kernel,
                    spatial_stride=2, spectral_stride=1,
                ))
            else:
                self.blocks.append(SepConv3DBlock(
                    channels[i], channels[i + 1], spec_kernel=spec_kernel,
                    spatial_stride=2, spectral_stride=2,
                ))

        # 光谱 pool: [B, C, D', H', W'] → [B, C, 1, H', W']
        self.spec_pool = nn.AdaptiveAvgPool3d((1, None, None))

        # 空间 pool
        self.spatial_pool = nn.AdaptiveAvgPool2d(1)

        # 分类头
        self.head = nn.Sequential(
            nn.LayerNorm(channels[-1]),
            nn.Linear(channels[-1], config.get("d_cls", 256)),
            nn.GELU(),
            nn.Dropout(config.get("dropout", 0.1)),
            nn.Linear(config.get("d_cls", 256), N_DEGRADATION_OPS),
        )

    def forward(self, x, wav=None):
        """
        Args:
            x: noise residual [B, C_in, H, W], C_in varies
            wav: wavelengths [C_in] (unused, kept for interface compatibility)
        """
        B, C_in, H, W = x.shape

        # 1. 光谱维插值到固定大小
        # F.interpolate 作用于最后一维, 所以把光谱维移到最后
        if C_in != self.d_spectral:
            # [B, C_in, H, W] → [B*H*W, 1, C_in] → interpolate → [B, D_fixed, H, W]
            x = x.permute(0, 2, 3, 1).reshape(B * H * W, 1, C_in)
            x = F.interpolate(x, size=self.d_spectral,
                              mode='linear', align_corners=True)
            x = x.reshape(B, H, W, self.d_spectral).permute(0, 3, 1, 2)

        # 2. 升维为 3D: [B, 1, D, H, W]
        x = x.unsqueeze(1)

        # 3. 3D Conv stem + blocks
        x = self.stem(x)
        for blk in self.blocks:
            x = blk(x)

        # 4. 光谱 pool: [B, C, D', H', W'] → [B, C, H', W']
        x = self.spec_pool(x).squeeze(2)

        # 5. 空间 pool: [B, C, H', W'] → [B, C]
        x = self.spatial_pool(x).flatten(1)

        # 6. 分类
        return self.head(x)


# ===== 4 组配置 =====
CONFIGS = {
    # Q: 浅窄 (轻量)
    "Q_light": {
        "d_spectral": 64, "channels": [32, 64, 128], "spec_kernel": 3,
        "d_cls": 256, "lr": 2e-3, "dropout": 0.1,
        "label": "3D-Light (32→64→128, k=3, D=64)",
    },
    # R: 标准
    "R_std": {
        "d_spectral": 64, "channels": [32, 64, 128, 256], "spec_kernel": 3,
        "d_cls": 256, "lr": 1e-3, "dropout": 0.1,
        "label": "3D-Std (32→64→128→256, k=3, D=64)",
    },
    # S: 宽光谱核
    "S_wide_spec": {
        "d_spectral": 64, "channels": [32, 64, 128, 256], "spec_kernel": 5,
        "d_cls": 256, "lr": 1e-3, "dropout": 0.1,
        "label": "3D-WideSpec (32→64→128→256, k=5, D=64)",
    },
    # T: 更密光谱采样
    "T_dense": {
        "d_spectral": 128, "channels": [32, 64, 128, 256], "spec_kernel": 5,
        "d_cls": 256, "lr": 1e-3, "dropout": 0.15,
        "label": "3D-Dense (32→64→128→256, k=5, D=128)",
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
    model = FactorizedConv3DClassifier(config).to(device)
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

        if epoch % 10 == 0 or epoch <= 3 or epoch == epochs:
            weak = [f"{k}:{v:.2f}" for k, v in pc.items() if v < 0.9]
            weak_str = f" weak=[{', '.join(weak[:3])}]" if weak else " ALL>0.9! 🎉"
            print(f"  [{config_name}] Ep{epoch:>3d} TrF1={tr_f1:.3f} VaF1={va_f1:.3f}{mk} |{weak_str} | {dt:.0f}s",
                  flush=True)

    print(f"\n  [{config_name}] === FINAL: Best Val F1 = {best_f1:.4f} ===", flush=True)
    above90 = sum(1 for v in best_pc.values() if v >= 0.9)
    print(f"  [{config_name}] {above90}/{len(best_pc)} 类 ≥ 0.9", flush=True)
    for name in DEGRADATION_OPS:
        v = best_pc.get(name, 0)
        mark = "✅" if v >= 0.9 else "❌"
        print(f"    {mark} {name:20s}: {v:.3f}", flush=True)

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
