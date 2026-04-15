"""
POC4 方案D: 3D Factorized CNN + Dual Cross-Attention Query
============================================================
架构: 光谱插值 → Stem → SepConv3D ×3 → flatten → DualQuery → z_noise + cls

4 组参数对比测试。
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


# ===== SepConv3D Block =====

class SepConv3DBlock(nn.Module):
    """可分离 3D 卷积: SpectralConv(k,1,1) + SpatialConv(1,3,3) + 残差"""
    def __init__(self, in_ch, out_ch, spec_kernel=3,
                 spatial_stride=1, spectral_stride=1):
        super().__init__()
        self.spec_conv = nn.Conv3d(
            in_ch, out_ch, kernel_size=(spec_kernel, 1, 1),
            stride=(spectral_stride, 1, 1),
            padding=(spec_kernel // 2, 0, 0), bias=False,
        )
        self.spec_norm = nn.GroupNorm(min(8, out_ch), out_ch)

        self.spat_conv = nn.Conv3d(
            out_ch, out_ch, kernel_size=(1, 3, 3),
            stride=(1, spatial_stride, spatial_stride),
            padding=(0, 1, 1), bias=False,
        )
        self.spat_norm = nn.GroupNorm(min(8, out_ch), out_ch)
        self.act = nn.GELU()

        need_shortcut = (in_ch != out_ch or spatial_stride > 1 or spectral_stride > 1)
        self.shortcut = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 1,
                      stride=(spectral_stride, spatial_stride, spatial_stride),
                      bias=False),
            nn.GroupNorm(min(8, out_ch), out_ch),
        ) if need_shortcut else nn.Identity()

    def forward(self, x):
        out = self.act(self.spec_norm(self.spec_conv(x)))
        out = self.act(self.spat_norm(self.spat_conv(out)))
        return out + self.shortcut(x)


# ===== Cross-Attention Dual Query =====

class DualCrossAttentionQuery(nn.Module):
    """双 Query Cross-Attention

    query_0 → z_noise (噪声表征, 用于 NRG conditioning)
    query_1 → cls_feat (分类特征, 用于辅助分类 loss)
    """
    def __init__(self, dim, n_heads=4, dropout=0.0):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads

        # 2 个可学习 query
        self.queries = nn.Parameter(torch.randn(1, 2, dim) * 0.02)

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, feature_volume):
        """
        Args:
            feature_volume: [B, C, D, H, W]
        Returns:
            z_noise: [B, dim]   (query 0 输出)
            cls_feat: [B, dim]  (query 1 输出)
        """
        B, C, D, H, W = feature_volume.shape
        N = D * H * W  # token 数

        # Flatten: [B, C, D, H, W] → [B, N, C]
        kv = feature_volume.flatten(2).transpose(1, 2)
        kv = self.norm_kv(kv)

        # Queries: [1, 2, dim] → [B, 2, dim]
        q = self.queries.expand(B, -1, -1)
        q = self.norm_q(q)

        # 投影 + reshape for multi-head
        q = self.q_proj(q).view(B, 2, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)

        # Scaled Dot-Product Attention
        out = F.scaled_dot_product_attention(q, k, v)  # [B, heads, 2, head_dim]

        # 合并 heads: [B, 2, dim]
        out = out.transpose(1, 2).reshape(B, 2, self.dim)
        out = self.out_proj(out)
        out = self.dropout(out)

        z_noise = out[:, 0]   # [B, dim]
        cls_feat = out[:, 1]  # [B, dim]
        return z_noise, cls_feat


# ===== 完整方案 D 分类器 =====

class VariantD_Classifier(nn.Module):
    """方案 D: 3D Factorized CNN + Dual Cross-Attention Query

    数据流:
        noise_residual [B, C_in, H, W]
        → spectral_interpolate → [B, D_fixed, H, W]
        → unsqueeze → [B, 1, D, H, W]
        → Stem Conv3D → [B, ch0, D, H, W]
        → SepConv3D (spec_s=1, spat_s=2) → [B, ch1, D, H/2, W/2]
        → SepConv3D (spec_s=2, spat_s=2) → [B, ch2, D/2, H/4, W/4]
        → SepConv3D (spec_s=2, spat_s=2) → [B, ch3, D/4, H/8, W/8]
        → DualCrossAttentionQuery → z_noise [B, dim] + cls_feat [B, dim]
        → Linear(cls_feat) → logits [B, 11]
    """
    def __init__(self, config):
        super().__init__()
        self.d_spectral = config["d_spectral"]
        channels = config["channels"]  # e.g. [32, 64, 128, 256]
        spec_kernel = config.get("spec_kernel", 3)
        n_heads = config.get("n_heads", 4)
        dropout = config.get("dropout", 0.1)

        # Stem
        self.stem = nn.Sequential(
            nn.Conv3d(1, channels[0], kernel_size=(spec_kernel, 3, 3),
                      padding=(spec_kernel // 2, 1, 1), bias=False),
            nn.GroupNorm(min(8, channels[0]), channels[0]),
            nn.GELU(),
        )

        # 3 层 SepConv3D
        self.blocks = nn.ModuleList()
        stride_plan = config.get("stride_plan", [
            (1, 2),  # Block 0: spec 保持, spat 下采样
            (2, 2),  # Block 1: spec+spat 同时下采样
            (2, 2),  # Block 2: spec+spat 同时下采样
        ])
        for i, (spec_s, spat_s) in enumerate(stride_plan):
            self.blocks.append(SepConv3DBlock(
                channels[i], channels[i + 1], spec_kernel=spec_kernel,
                spatial_stride=spat_s, spectral_stride=spec_s,
            ))

        # Dual Cross-Attention Query
        self.dual_query = DualCrossAttentionQuery(
            dim=channels[-1], n_heads=n_heads, dropout=dropout,
        )

        # 分类头 (从 cls_feat)
        self.cls_head = nn.Sequential(
            nn.LayerNorm(channels[-1]),
            nn.Linear(channels[-1], N_DEGRADATION_OPS),
        )

    def forward(self, x, wav=None):
        B, C_in, H, W = x.shape

        # 光谱插值
        if C_in != self.d_spectral:
            x = x.permute(0, 2, 3, 1).reshape(B * H * W, 1, C_in)
            x = F.interpolate(x, size=self.d_spectral,
                              mode='linear', align_corners=True)
            x = x.reshape(B, H, W, self.d_spectral).permute(0, 3, 1, 2)

        # [B, 1, D, H, W]
        x = x.unsqueeze(1)

        # Stem + Blocks
        x = self.stem(x)
        for blk in self.blocks:
            x = blk(x)

        # Dual Query: [B, C, D', H', W'] → z_noise, cls_feat
        z_noise, cls_feat = self.dual_query(x)

        # 分类
        logits = self.cls_head(cls_feat)
        return logits


# ===== 4 组配置 =====
CONFIGS = {
    # Q: 轻量 (窄通道)
    "Q_light": {
        "d_spectral": 64, "channels": [32, 64, 128, 256],
        "spec_kernel": 3, "n_heads": 4,
        "lr": 2e-3, "dropout": 0.1,
        "label": "D-Light (32→256, k=3, h4)",
    },
    # R: 宽光谱核
    "R_wide": {
        "d_spectral": 64, "channels": [32, 64, 128, 256],
        "spec_kernel": 5, "n_heads": 4,
        "lr": 1e-3, "dropout": 0.1,
        "label": "D-WideSpec (32→256, k=5, h4)",
    },
    # S: 多头 Query
    "S_mhead": {
        "d_spectral": 64, "channels": [32, 64, 128, 256],
        "spec_kernel": 5, "n_heads": 8,
        "lr": 1e-3, "dropout": 0.1,
        "label": "D-MultiHead (32→256, k=5, h8)",
    },
    # T: 高分辨率光谱
    "T_hires": {
        "d_spectral": 128, "channels": [32, 64, 128, 256],
        "spec_kernel": 5, "n_heads": 8,
        "lr": 8e-4, "dropout": 0.15,
        "label": "D-HiRes (32→256, k=5, h8, D=128)",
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
    model = VariantD_Classifier(config).to(device)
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
