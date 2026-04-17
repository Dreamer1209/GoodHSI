"""
train_v2.py — DPP v2 训练入口 (支持多 GPU DDP)
=================================================
连续退化建模 + SS-DiT + 噪声类型头

用法:
    # 单卡
    python code/train_v2.py --gpu 0

    # 多卡 DDP (推荐)
    torchrun --nproc_per_node=4 code/train_v2.py

    # 指定 GPU
    CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 code/train_v2.py

    # 恢复训练
    torchrun --nproc_per_node=4 code/train_v2.py --resume experiments/checkpoints/best_model.pth

    # Dry-run
    python code/train_v2.py --dry_run --gpu -1

训练流程 (v2):
    1. 采样 t ~ Beta(0.5, 1.0)
    2. x_t = (1-t)*degraded + t*clean  (图像空间插值)
    3. output = model(x_t, wav, t, return_recon=True)  (端到端前向)
    4. L = L_recon + α_w·L_noise

损失预热 (Loss Warmup):
    - L_recon: 从 epoch 1 开始, 始终启用
    - L_noise: 在 [noise_warmup_start, noise_warmup_end] 区间线性渐入
"""

import argparse
import csv
import os
import sys
import time
import yaml

import contextlib
import warnings

# 抑制 DDP 的 stride 不匹配警告和 AMP 弃用警告 (不影响正确性)
warnings.filterwarnings("ignore", message="Grad strides do not match bucket view strides")
warnings.filterwarnings("ignore", category=FutureWarning, module="torch")

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import numpy as np
from torch.utils.data import DataLoader, random_split
from torch.utils.data.distributed import DistributedSampler

# 确保 code/ 在 import 路径上
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.dpp_model import DPPModel
from models.flow_matching import ContinuousDegradationScheduler
from data.dataset import DualBandDataset, dual_band_collate_fn


# ==============================================================================
# DDP 辅助函数
# ==============================================================================

def setup_ddp():
    """初始化 DDP。由 torchrun 自动设置环境变量。"""
    if "RANK" not in os.environ:
        return False, 0, 0, 1

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = dist.get_world_size()
    torch.cuda.set_device(local_rank)
    return True, rank, local_rank, world_size


def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank: int) -> bool:
    return rank == 0


def log(msg: str, rank: int = 0):
    """只在 rank 0 打印。"""
    if is_main_process(rank):
        print(msg, flush=True)


def log_progress(msg: str, rank: int = 0):
    """进度条式打印 (覆盖行)。"""
    if is_main_process(rank):
        print(f"\r{msg}", end="", flush=True)


# ==============================================================================
# Config
# ==============================================================================

def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# ==============================================================================
# Loss 计算
# ==============================================================================

def _warmup_weight(epoch: int, total_epochs: int, start_ratio: float, end_ratio: float) -> float:
    """计算损失预热权重, 在 [start_ratio, end_ratio] 区间从 0 线性增到 1。"""
    start_epoch = start_ratio * total_epochs
    end_epoch = end_ratio * total_epochs
    if epoch < start_epoch:
        return 0.0
    if epoch >= end_epoch:
        return 1.0
    return (epoch - start_epoch) / max(end_epoch - start_epoch, 1.0)


def compute_losses(
    noise_logits: torch.Tensor,
    noise_labels: torch.Tensor,
    t: torch.Tensor,
    alpha: float = 0.3,
    reconstructed: torch.Tensor = None,
    clean_image: torch.Tensor = None,
    sam_weight: float = 0.1,
    **kwargs,  # 兼容旧参数
) -> dict:
    """计算 DPP v2 + NRG 损失函数。

    Loss 结构:
        total = L_recon + β·L_sam + α·L_noise

        - L_recon: 主 Loss — 图像空间重建 Charbonnier
        - L_sam:   光谱角 — 保证光谱分布一致性 (SAM)
        - L_noise: 退化分类 — BCE (无 warmup, 因为噪声分类器输入是精确噪声)
    """
    device = noise_logits.device
    eps = 1e-6

    # L_recon: 图像空间重建 (主 Loss)
    L_recon = torch.tensor(0.0, device=device)
    L_sam = torch.tensor(0.0, device=device)
    if reconstructed is not None and clean_image is not None:
        L_recon = torch.sqrt((reconstructed - clean_image) ** 2 + eps).mean()

        # L_sam: Spectral Angle Mapper Loss
        pred_norm = F.normalize(reconstructed, p=2, dim=1)
        clean_norm = F.normalize(clean_image, p=2, dim=1)
        cos_sim = (pred_norm * clean_norm).sum(dim=1).clamp(-1 + eps, 1 - eps)
        L_sam = torch.acos(cos_sim).mean()

    # L_noise: 退化类型分类 (NRG: 无需 warmup)
    pos_weight = torch.tensor([4.0] * noise_logits.size(-1),
                              device=noise_logits.device)
    bce = F.binary_cross_entropy_with_logits(
        noise_logits, noise_labels, reduction='none', pos_weight=pos_weight
    ).mean(dim=-1)
    L_noise = bce.mean()

    total = L_recon + sam_weight * L_sam + alpha * L_noise

    return {
        "total": total,
        "L_recon": L_recon,
        "L_sam": L_sam,
        "L_noise": L_noise,
        "noise_w": 1.0,
    }


# ==============================================================================
# Epoch 可视化
# ==============================================================================

def epoch_visualize(
    model,
    raw_model,
    val_loader,
    scheduler_fm,
    device,
    epoch: int,
    vis_dir: str,
    n_samples: int = 10,
):
    """每个 epoch 结束后可视化随机验证样本。

    生成一张大图, 每行一个样本:
        [退化输入 Band] [干净参考 Band] [重建] [差值] [退化热力图] [噪声预测]
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from data.degradations import DEGRADATION_OPS

    model.eval()
    os.makedirs(vis_dir, exist_ok=True)

    # 收集样本
    samples = []
    with torch.no_grad():
        for batch in val_loader:
            for group in batch["groups"]:
                clean_g = group["clean"].to(device, non_blocking=True)
                degraded_g = group["degraded"].to(device, non_blocking=True)
                wav_g = group["wavelengths"].to(device, non_blocking=True)
                noise_labels = group["deg_labels"].to(device, non_blocking=True)
                B = clean_g.size(0)

                t = scheduler_fm.sample_t(B, device)
                x_t = scheduler_fm.interpolate(clean_g, degraded_g, t)

                feat_xt = raw_model.encode(x_t, wav_g)
                noise_pattern = degraded_g - clean_g
                output = raw_model(x=x_t, wavelengths=wav_g, t=t,
                                   pre_encoded=feat_xt, return_recon=True,
                                   noise_pattern=noise_pattern)
                reconstructed = output.get("reconstructed", None)

                for i in range(B):
                    sample = {
                        "clean": clean_g[i].cpu(),
                        "degraded": degraded_g[i].cpu(),
                        "x_t": x_t[i].cpu(),
                        "t": t[i].item(),
                        "degradation_hm": output["degradation_heatmap"][i].cpu(),
                        "noise_logits": output["noise_logits"][i].cpu(),
                        "noise_labels": noise_labels[i].cpu(),
                        "reconstructed": reconstructed[i].cpu() if reconstructed is not None else None,
                    }
                    samples.append(sample)
                    if len(samples) >= n_samples:
                        break
                if len(samples) >= n_samples:
                    break
            if len(samples) >= n_samples:
                break

    if not samples:
        return

    # 绘图
    has_recon = samples[0]["reconstructed"] is not None
    n_cols = 6 if has_recon else 5
    n = len(samples)
    fig, axes = plt.subplots(n, n_cols, figsize=(5 * n_cols, 4 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    for row, s in enumerate(samples):
        C = s["clean"].shape[0]
        band_r, band_g, band_b = C * 3 // 4, C // 2, C // 4

        def to_rgb(tensor):
            """[C, H, W] → [H, W, 3] pseudo-RGB"""
            rgb = torch.stack([tensor[band_r], tensor[band_g], tensor[band_b]], dim=-1)
            rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-8)
            return rgb.numpy()

        col = 0

        # Col 0: 退化输入
        axes[row, col].imshow(to_rgb(s["degraded"]))
        axes[row, col].set_title(f"Degraded (t={s['t']:.2f})", fontsize=9)
        axes[row, col].axis("off")
        col += 1

        # Col 1: 干净参考
        axes[row, col].imshow(to_rgb(s["clean"]))
        axes[row, col].set_title("Clean (GT)", fontsize=9)
        axes[row, col].axis("off")
        col += 1

        # Col 2: 模型重建结果
        if has_recon:
            recon_rgb = to_rgb(s["reconstructed"].clamp(0, 1))
            axes[row, col].imshow(recon_rgb)
            # 计算重建质量 (PSNR)
            mse_val = ((s["reconstructed"] - s["clean"]) ** 2).mean().item()
            psnr = -10 * np.log10(mse_val + 1e-10)
            axes[row, col].set_title(f"Recon (PSNR={psnr:.1f}dB)", fontsize=9)
            axes[row, col].axis("off")
            col += 1

        # Col 3: 差值 (退化 - 干净)
        diff = (s["degraded"] - s["clean"]).abs()
        diff_vis = diff.mean(dim=0).numpy()
        axes[row, col].imshow(diff_vis, cmap="magma")
        axes[row, col].set_title(f"Diff ({diff_vis.mean():.4f})", fontsize=9)
        axes[row, col].axis("off")
        col += 1

        # Col 4: 退化热力图
        axes[row, col].imshow(s["degradation_hm"].numpy(), cmap="hot")
        axes[row, col].set_title(f"Degradation ({s['degradation_hm'].mean():.4f})", fontsize=9)
        axes[row, col].axis("off")
        col += 1

        # Col 6: 噪声类型预测 vs 真值
        probs = torch.sigmoid(s["noise_logits"]).numpy()
        gt = s["noise_labels"].numpy()
        n_ops = len(probs)
        x_pos = np.arange(n_ops)
        axes[row, col].bar(x_pos - 0.15, gt, 0.3, label="GT", color="#4CAF50", alpha=0.7)
        axes[row, col].bar(x_pos + 0.15, probs, 0.3, label="Pred", color="#2196F3", alpha=0.7)
        axes[row, col].set_ylim(0, 1.1)
        axes[row, col].set_xticks(x_pos)
        op_short = [op[:4] for op in DEGRADATION_OPS]
        axes[row, col].set_xticklabels(op_short, fontsize=6, rotation=45)
        if row == 0:
            axes[row, col].legend(fontsize=7)
        axes[row, col].set_title("Noise Type", fontsize=9)

    plt.suptitle(f"Epoch {epoch} — Validation Samples", fontsize=14, y=1.01)
    plt.tight_layout()
    save_path = os.path.join(vis_dir, f"epoch_{epoch:03d}.png")
    plt.savefig(save_path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return save_path


# ==============================================================================
# 训练函数
# ==============================================================================

def train(
    config: dict,
    device: torch.device,
    dry_run: bool = False,
    ddp: bool = False,
    rank: int = 0,
    local_rank: int = 0,
    world_size: int = 1,
    use_amp: bool = True,
    max_samples: int = None,
) -> str:
    """主训练函数 (支持单卡和 DDP 多卡)。"""

    # 随机种子 (可复现)
    seed = config.get("seed", 42)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model_cfg = config.get("model", {})
    data_cfg = config.get("data", {})
    train_cfg = config.get("training", {})
    path_cfg = config.get("paths", {})
    fm_cfg = config.get("flow_matching", {})

    epochs = train_cfg.get("epochs", 200)
    lr = train_cfg.get("lr", 1e-4)
    weight_decay = train_cfg.get("weight_decay", 1e-5)
    alpha = train_cfg.get("alpha", 1.0)

    gamma_loss = train_cfg.get("gamma", 0.1)
    grad_clip = train_cfg.get("grad_clip", 1.0)
    save_every = train_cfg.get("save_every", 10)
    log_every = train_cfg.get("log_every", 10)
    accum_steps = data_cfg.get("gradient_accumulation_steps", 1)
    resume_path = config.get("_resume_path", None)

    # 损失预热参数
    warmup_cfg = train_cfg.get("loss_warmup", {})
    noise_warmup_start = warmup_cfg.get("noise_start", 0.2)
    noise_warmup_end = warmup_cfg.get("noise_end", 0.3)

    recon_warmup_start = warmup_cfg.get("recon_start", 0.05)
    recon_warmup_end = warmup_cfg.get("recon_end", 0.15)

    ckpt_dir = path_cfg.get("checkpoint_dir", "./experiments/checkpoints")
    log_dir = path_cfg.get("log_dir", "./experiments/logs")
    exp_name = config.get("_exp_name", "default")
    exp_dir = config.get("_exp_dir", "./experiments")
    if is_main_process(rank):
        os.makedirs(ckpt_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)

        # 保存冻结配置到实验目录
        config_save_path = os.path.join(exp_dir, "config.yaml")
        if not os.path.exists(config_save_path):
            # 过滤掉内部字段 (_开头)
            save_cfg = {k: v for k, v in config.items() if not k.startswith("_")}
            with open(config_save_path, "w") as f:
                yaml.dump(save_cfg, f, default_flow_style=False, allow_unicode=True)

        # 创建 latest 软链接
        base_dir = os.path.dirname(exp_dir)
        latest_link = os.path.join(base_dir, "latest")
        try:
            if os.path.islink(latest_link):
                os.unlink(latest_link)
            os.symlink(os.path.abspath(exp_dir), latest_link)
        except OSError:
            pass

    if dry_run:
        epochs = 1

    # ==================== 打印配置 ====================
    log("[DRY-RUN] 模式: 1 epoch, 小数据验证流程" if dry_run else "", rank)
    log("=" * 70, rank)
    log("DPP v2 (Dense Physical Prompting) — 连续退化建模训练", rank)
    log("=" * 70, rank)
    log(f"  实验名称:     {exp_name}", rank)
    log(f"  实验目录:     {exp_dir}", rank)
    log(f"  设备:         {device}", rank)
    log(f"  DDP:          {'✅ ' + str(world_size) + ' GPUs' if ddp else '❌ 单卡'}", rank)
    bb_cfg = model_cfg.get('backbone', {})
    bb_type = bb_cfg.get('type', 'ssdit')
    if bb_type == 'ssunet':
        enc_blks = bb_cfg.get('encoder_blocks', [2, 4])
        bn_blks = bb_cfg.get('bottleneck_blocks', 8)
        total_blks = sum(enc_blks) * 2 + bn_blks
        log(f"  骨干网络:     SS-UNet ({total_blks} blocks, enc={enc_blks}, bottleneck={bn_blks})", rank)
    else:
        log(f"  骨干网络:     SS-DiT ({bb_cfg.get('n_blocks', 4)} blocks)", rank)
    log(f"  C_anchor:     {model_cfg.get('c_anchor', 256)}", rank)
    log(f"  Epochs:       {epochs}", rank)
    log(f"  LR:           {lr} (effective: {lr * world_size:.2e} with {world_size} GPUs)", rank)
    log(f"  梯度累积:     {accum_steps} 步 (等效 per-GPU batch={data_cfg.get('batch_size', 2) * accum_steps})", rank)
    nrg_cfg = model_cfg.get('nrg', model_cfg.get('noise_encoder', {}))
    p_uncond = nrg_cfg.get('p_uncond', 0.2)
    p_clean = nrg_cfg.get('p_clean', 0.05)
    prog_cfg = train_cfg.get('nrg_progressive', {})
    prog_start = prog_cfg.get('start_epoch', 10)
    prog_end = prog_cfg.get('end_epoch', 30)
    log(f"  α (noise):    {alpha}", rank)
    log(f"  NRG p_uncond: {p_uncond}", rank)
    log(f"  NRG p_clean:  {p_clean} (clean sample injection)", rank)
    log(f"  NRG LR:       1e-3 (independent, no warmup)", rank)
    log(f"  NRG schedule: epoch {prog_start}→{prog_end} (exact→estimated, progressive)", rank)
    log(f"  t_sampling:   {fm_cfg.get('t_sampling', 'beta')}", rank)
    groups_cfg = data_cfg.get("groups", {})
    vis_names = [d.get("path", "").split("/")[-1] for d in groups_cfg.get("vis", {}).get("datasets", [])]
    nir_names = [d.get("path", "").split("/")[-1] for d in groups_cfg.get("visnir", {}).get("datasets", [])]
    log(f"  VIS 组:       {vis_names}", rank)
    log(f"  VISNIR 组:    {nir_names}", rank)
    log("=" * 70, rank)

    # ==================== 数据 ====================
    log("\n[1/4] 加载数据...", rank)

    vis_dirs = [ds.get("path", "") for ds in groups_cfg.get("vis", {}).get("datasets", [])]
    visnir_dirs = [ds.get("path", "") for ds in groups_cfg.get("visnir", {}).get("datasets", [])]

    dataset = DualBandDataset(
        vis_dirs=vis_dirs,
        visnir_dirs=visnir_dirs,
        patch_size=data_cfg.get("patch_size", 128),
        degradation_config=data_cfg.get("degradation", {}),
        max_samples=3 if dry_run else max_samples,
        verbose=is_main_process(rank),
    )

    val_ratio = 0.1
    val_size = max(1, int(len(dataset) * val_ratio))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )

    batch_size = data_cfg.get("batch_size", 2)
    if dry_run:
        batch_size = min(batch_size, 1)

    # DDP: 使用 DistributedSampler
    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True) if ddp else None
    val_sampler = DistributedSampler(val_ds, num_replicas=world_size, rank=rank, shuffle=False) if ddp else None

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=0 if dry_run else data_cfg.get("num_workers", 4),
        pin_memory=True,
        drop_last=True,
        collate_fn=dual_band_collate_fn,
        persistent_workers=not dry_run and data_cfg.get("num_workers", 4) > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=0,
        pin_memory=True,
        collate_fn=dual_band_collate_fn,
    )
    log(f"  训练集: {train_size} pairs, 验证集: {val_size} pairs", rank)
    eff_batch = batch_size * accum_steps
    log(f"  Per-GPU batch: {batch_size}×{accum_steps}={eff_batch}, 全局 batch: {eff_batch * world_size}", rank)

    # ==================== 模型 ====================
    log("\n[2/4] 初始化模型...", rank)
    model = DPPModel.from_config(config).to(device)

    # Backbone + NRG 启用 gradient checkpointing (省显存)
    # Adapter: 不启用 — 内部无 checkpoint 调用点
    # Decoder: 不启用 — 内部使用 detach() 与 use_reentrant=False 不兼容
    model.backbone.gradient_checkpointing = True
    model.noise_spatial_encoder.gradient_checkpointing = True
    log("  [MEM] Gradient checkpointing: backbone + NRG (decoder excluded)", rank)

    # DDP 包装 (所有参数都在 forward 内使用, 无需 find_unused)
    if ddp:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank,
                     find_unused_parameters=False, broadcast_buffers=False)
        raw_model = model.module
    else:
        raw_model = model

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"  总参数量:      {total_params:,} ({total_params/1e6:.2f}M)", rank)
    log(f"  可训练参数:    {trainable_params:,}", rank)

    if is_main_process(rank):
        for name, module in [
            ("DualAdapter", raw_model.adapter),
            ("TimeEmbed", raw_model.time_embed),
            ("Backbone", raw_model.backbone),
            ("NoiseSpatEncoder", raw_model.noise_spatial_encoder),
            ("NoiseClassifier", raw_model.noise_classifier),
        ]:
            n = sum(p.numel() for p in module.parameters())
            print(f"    {name:18s}: {n:>10,}")
        if raw_model.enable_decoder:
            n = sum(p.numel() for p in raw_model.decoder.parameters())
            print(f"    {'Decoder':18s}: {n:>10,}")

    # ==================== 优化器 ====================
    scheduler_fm = ContinuousDegradationScheduler(
        t_sampling=fm_cfg.get("t_sampling", "beta"),
        beta_a=fm_cfg.get("beta_a", 0.5),
        beta_b=fm_cfg.get("beta_b", 1.0),
    )

    # DDP 线性缩放学习率
    effective_lr = lr * world_size if ddp else lr

    # NRG: 统一优化器 (z_n 不 detach, 所有参数统一训练)
    # NRG own 参数: adapter.noise_conv + adapter.noise_head_logits + noise_spatial_encoder + noise_classifier
    nrg_own_ids = set()
    for p in raw_model.adapter.noise_conv.parameters():
        nrg_own_ids.add(id(p))
    nrg_own_ids.add(id(raw_model.adapter.noise_head_logits))
    for p in raw_model.noise_spatial_encoder.parameters():
        nrg_own_ids.add(id(p))
    for p in raw_model.noise_classifier.parameters():
        nrg_own_ids.add(id(p))

    nrg_params = [p for p in model.parameters() if id(p) in nrg_own_ids]
    main_params = [p for p in model.parameters() if id(p) not in nrg_own_ids]

    nrg_lr = 1e-3  # NRG 独立高学习率 (不受 warmup 影响)
    optimizer = torch.optim.AdamW([
        {"params": main_params, "lr": effective_lr, "weight_decay": weight_decay},
        {"params": nrg_params, "lr": nrg_lr, "weight_decay": weight_decay},
    ])

    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    warmup_epochs = train_cfg.get("warmup_epochs", 5)
    # BF16: fp16 的速度 + fp32 的数值范围 (max=3.4e38), 不需要 GradScaler
    amp_dtype = torch.bfloat16 if use_amp else torch.float32
    scaler = torch.amp.GradScaler('cuda',
        enabled=False,  # bf16 不需要 loss scaling
    )
    use_amp = use_amp and (device.type == 'cuda')

    # 恢复训练
    start_epoch = 1
    if resume_path and os.path.isfile(resume_path):
        ckpt = torch.load(resume_path, map_location=device)
        raw_model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            try:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            except Exception:
                log("  [WARN] 优化器状态不兼容, 使用新优化器", rank)
        if "scaler_state_dict" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        if "scheduler_state_dict" in ckpt:
            lr_scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = ckpt.get("epoch", 0) + 1
        log(f"  [RESUME] 从 epoch {start_epoch} 恢复, checkpoint: {resume_path}", rank)

    # ==================== 训练循环 ====================
    log(f"\n[3/4] 开始训练 (Loss Warmup 模式)...", rank)
    if use_amp:
        log("  [AMP] 混合精度训练已启用", rank)
    log("", rank)

    best_val_loss = float("inf")
    patience = train_cfg.get("early_stopping_patience", 15)
    no_improve_count = 0

    # CSV 日志: 记录每个 epoch 的训练/验证指标
    csv_path = os.path.join(log_dir, "training_log.csv")
    csv_fields = ["epoch", "train_total", "train_recon", "train_sam", "train_noise",
                  "val_loss", "psnr_db", "sam_deg", "noise_f1",
                  "psnr_t0", "sam_t0",
                  "lr", "noise_weight", "epoch_time_s"]
    if is_main_process(rank):
        # Resume 时追加而非覆盖, 避免丢失之前 epoch 的日志
        if resume_path and os.path.isfile(csv_path):
            log(f"  [LOG] 训练日志 (追加模式): {csv_path}", rank)
        else:
            with open(csv_path, "w", newline="") as f:
                csv.writer(f).writerow(csv_fields)
        log(f"  [LOG] 训练日志: {csv_path}", rank)

    training_start_time = time.time()

    for epoch in range(start_epoch, epochs + 1):
        epoch_start_time = time.time()
        model.train()

        # DDP: 每个 epoch 设置不同的 shuffle seed
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        epoch_losses = {"total": 0, "L_recon": 0, "L_sam": 0, "L_noise": 0}
        n_batches = 0

        for batch_idx, batch in enumerate(train_loader):

            # ====== 梯度累积: 非更新步跳过 DDP allreduce ======
            is_update_step = ((batch_idx + 1) % accum_steps == 0) or (batch_idx + 1 == len(train_loader))
            maybe_no_sync = model.no_sync if (ddp and not is_update_step) else contextlib.nullcontext

            with maybe_no_sync():
                with torch.amp.autocast('cuda', enabled=use_amp, dtype=amp_dtype):

                    group_losses = []

                    for group in batch["groups"]:
                        clean_g = group["clean"].to(device, non_blocking=True)
                        degraded_g = group["degraded"].to(device, non_blocking=True)
                        wav_g = group["wavelengths"].to(device, non_blocking=True)
                        noise_labels = group["deg_labels"].to(device, non_blocking=True)
                        B = clean_g.size(0)

                        # Step 1: 采样 t, 构造 x_t
                        t = scheduler_fm.sample_t(B, device)
                        x_t = scheduler_fm.interpolate(clean_g, degraded_g, t)

                        # Step 2: NRG 噪声模式 (渐进替换)
                        # 计算精确噪声比例 α: epoch≤start → 1.0, epoch≥end → 0.0
                        if epoch <= prog_start:
                            noise_alpha = 1.0
                        elif epoch >= prog_end:
                            noise_alpha = 0.0
                        else:
                            noise_alpha = 1.0 - (epoch - prog_start) / (prog_end - prog_start)

                        noise_exact = degraded_g - clean_g

                        if noise_alpha < 1.0:
                            # 需要估计噪声: 先做 unconditional forward
                            # [Scheme A 修复 CheckpointError]
                            #   1) 使用 raw_model (DDP 内部 module), 绕开 DDP 的
                            #      TorchDispatchMode hook, 避免 "两次 DDP forward"
                            #      扰动 checkpoint recompute 的元数据;
                            #   2) 使用 inference_mode (比 no_grad 更严格), 完全
                            #      不建图、不写 version counter;
                            #   3) 显式禁用 autocast, 让 quick forward 在 fp32
                            #      下稳定运行 (recon_est 之后会 detach, 不参与
                            #      主训练反向);
                            #   4) 末尾只把 module 切回 train() 模式; 不要调用
                            #      DDP 包装器的 train()/eval() 切换, 防止同步位
                            #      错乱.
                            raw_model.eval()
                            with torch.inference_mode(), \
                                 torch.amp.autocast('cuda', enabled=False):
                                quick_out = raw_model(x=degraded_g, wavelengths=wav_g,
                                                      t=torch.zeros(B, device=device),
                                                      return_recon=True)
                                recon_est = quick_out["reconstructed"].clone()
                            raw_model.train()
                            # inference_mode 产出的 tensor 不能参与 autograd,
                            # 上面 .clone() 已脱离 inference tensor; 再 detach()
                            # 保证后续运算不会尝试反向到 quick forward.
                            noise_est = (degraded_g - recon_est).detach()
                            noise_pattern = noise_alpha * noise_exact + (1 - noise_alpha) * noise_est
                        else:
                            noise_pattern = noise_exact

                        # Clean sample injection: p_clean 概率注入干净样本
                        # 让模型学会识别 “无退化” 状态
                        clean_mask = torch.rand(B, device=device) < p_clean
                        if clean_mask.any():
                            # 干净样本: noise_pattern ≈ 0, 退化图 = 干净图
                            noise_pattern[clean_mask] = 0.0
                            degraded_g[clean_mask] = clean_g[clean_mask].clone()
                            # 更新标签: 清零前 11 个退化标签, 第 12 个 (clean) 置 1
                            noise_labels[clean_mask] = 0.0
                            noise_labels[clean_mask, -1] = 1.0
                            # 重新计算 x_t (degraded 已更新)
                            x_t = scheduler_fm.interpolate(clean_g, degraded_g, t)

                        # Step 3: 端到端前向传播 (NRG 噪声条件 + CFG dropout)
                        output = model(x=x_t, wavelengths=wav_g, t=t,
                                       return_recon=True,
                                       noise_pattern=noise_pattern,
                                       apply_cfg_dropout=True)
                        del noise_pattern, x_t, degraded_g  # 提前释放
                        reconstructed = output.get("reconstructed", None)

                        # Step 4: 计算 Loss
                        loss_dict = compute_losses(
                            noise_logits=output["noise_logits"],
                            noise_labels=noise_labels,
                            t=t,
                            alpha=alpha,
                            reconstructed=reconstructed,
                            clean_image=clean_g if reconstructed is not None else None,
                        )
                        group_losses.append(loss_dict)
                        del clean_g, reconstructed, output

                    # 除以 accum_steps 使梯度量级等价于大 batch
                    total_loss = sum(ld["total"] for ld in group_losses) / len(group_losses) / accum_steps

                # NaN 检测: 发现即停止, 打印诊断信息
                if torch.isnan(total_loss) or torch.isinf(total_loss):
                    log(f"\n  ❌ [NaN] Epoch {epoch}, Batch {batch_idx}: loss={total_loss.item()}", rank)
                    # 打印各分项 loss
                    for ld in group_losses:
                        for k, v in ld.items():
                            val = v.item() if isinstance(v, torch.Tensor) else v
                            log(f"    {k}: {val}", rank)
                    raise RuntimeError(f"训练在 epoch {epoch} batch {batch_idx} 出现 NaN, 请检查模型/数据")

                # 反向传播 (梯度在 .grad 中累积)
                scaler.scale(total_loss).backward()

            # 仅在更新步执行 optimizer.step()
            if is_update_step:
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    # 分组 clip: main 和 NRG 分开 clip
                    nn.utils.clip_grad_norm_(main_params, grad_clip)
                    nn.utils.clip_grad_norm_(nrg_params, grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            # 记录 (仅 rank 0)
            for ld in group_losses:
                for k in epoch_losses:
                    v = ld[k]
                    epoch_losses[k] += (v.item() if isinstance(v, torch.Tensor) else v) / len(group_losses)
            n_batches += 1

            if batch_idx % 50 == 0:
                avg_loss = epoch_losses["total"] / max(n_batches, 1)
                # ETA 计算 (batch 级)
                elapsed_batch = time.time() - epoch_start_time
                if batch_idx > 0:
                    eta_epoch = elapsed_batch / batch_idx * (len(train_loader) - batch_idx)
                    eta_str = f"ETA={eta_epoch/60:.1f}min"
                else:
                    eta_str = "ETA=..."
                log_progress(f"  Epoch {epoch}/{epochs}  Batch {batch_idx}/{len(train_loader)}  "
                             f"Loss={avg_loss:.5f}  {eta_str}", rank)
        if is_main_process(rank):
            print()

        # 学习率调度 (warmup) — NRG 参数不受 warmup 影响
        if epoch <= warmup_epochs:
            warmup_factor = epoch / warmup_epochs
            # 只 warmup 主参数 (param_groups[0]), NRG (param_groups[1]) 保持固定 lr
            base_optimizer = optimizer.optimizer if hasattr(optimizer, 'optimizer') else optimizer
            base_optimizer.param_groups[0]['lr'] = effective_lr * warmup_factor
            # NRG param_groups[1] 保持 nrg_lr 不变
        else:
            lr_scheduler.step()


        for k in epoch_losses:
            epoch_losses[k] /= max(n_batches, 1)

        # NRG 模式指示
        if epoch <= prog_start:
            nrg_mode = f"exact (α=1.0)"
        elif epoch >= prog_end:
            nrg_mode = f"estimated (α=0.0)"
        else:
            _a = 1.0 - (epoch - prog_start) / (prog_end - prog_start)
            nrg_mode = f"mixed (α={_a:.2f})"
        epoch_time = time.time() - epoch_start_time
        # ETA 计算 (epoch 级)
        elapsed_total = time.time() - training_start_time
        epochs_done = epoch - start_epoch + 1
        epochs_left = epochs - epoch
        eta_total = elapsed_total / epochs_done * epochs_left
        eta_h, eta_m = divmod(int(eta_total), 3600)
        eta_m //= 60
        lr_now = optimizer.param_groups[0]['lr']
        log(
            f"Epoch [{epoch:>3d}/{epochs}]  "
            f"Train: L_recon={epoch_losses['L_recon']:.6f} "
            f"L_sam={epoch_losses['L_sam']:.4f} "
            f"L_noise={epoch_losses['L_noise']:.4f} [{nrg_mode}]  "
            f"total={epoch_losses['total']:.6f}  |  "
            f"LR={lr_now:.2e}  |  Time={epoch_time:.0f}s  |  ETA={eta_h}h{eta_m:02d}m", rank
        )

        # ---- 验证 (每 val_freq 个 epoch 或最后一个 epoch) ----
        val_freq = train_cfg.get("val_every", train_cfg.get("val_freq", 1))
        run_val = (epoch % val_freq == 0) or (epoch == epochs) or dry_run
        val_loss = 0.0
        psnr_mean = 0.0
        sam_mean = 0.0
        noise_f1 = 0.0
        psnr_t0 = 0.0  # t=0 真实推理 PSNR
        sam_t0 = 0.0   # t=0 真实推理 SAM

        if run_val:
            torch.cuda.empty_cache()  # 释放训练缓存, 给验证腾空间
            model.eval()
            val_loss_local = torch.tensor(0.0, device=device)
            val_batches_local = torch.tensor(0, device=device)

            # 收集额外指标
            all_t_vals = []
            all_quality_scores = []
            all_noise_preds = []
            all_noise_gts = []

            all_psnr_vals = []
            all_sam_vals = []

            with torch.no_grad():
                for batch in val_loader:
                    for group in batch["groups"]:
                        clean_g = group["clean"].to(device, non_blocking=True)
                        degraded_g = group["degraded"].to(device, non_blocking=True)
                        wav_g = group["wavelengths"].to(device, non_blocking=True)
                        noise_labels = group["deg_labels"].to(device, non_blocking=True)
                        B = clean_g.size(0)

                        t = scheduler_fm.sample_t(B, device)
                        x_t = scheduler_fm.interpolate(clean_g, degraded_g, t)

                        noise_pattern_val = degraded_g - clean_g
                        output = raw_model(x=x_t, wavelengths=wav_g, t=t,
                                           return_recon=True,
                                           noise_pattern=noise_pattern_val)
                        reconstructed = output.get("reconstructed", None)

                        vl = compute_losses(
                            noise_logits=output["noise_logits"],
                            noise_labels=noise_labels,
                            t=t, alpha=alpha,
                            reconstructed=reconstructed,
                            clean_image=clean_g,
                        )
                        val_loss_local += vl["total"]
                        val_batches_local += 1

                        # 收集指标数据
                        all_t_vals.append(t.cpu())
                        all_quality_scores.append(output["quality_score"].cpu())
                        all_noise_preds.append((torch.sigmoid(output["noise_logits"]) > 0.5).float().cpu())
                        all_noise_gts.append(noise_labels.cpu())

                        # PSNR & SAM (per sample, 随机 t)
                        if reconstructed is not None:
                            recon_cpu = reconstructed.cpu().clamp(0, 1)
                            clean_cpu = clean_g.cpu()
                            for i in range(B):
                                mse_i = ((recon_cpu[i] - clean_cpu[i]) ** 2).mean().item()
                                psnr_i = -10 * np.log10(mse_i + 1e-10)
                                all_psnr_vals.append(psnr_i)

                                # SAM: spectral angle in degrees
                                r = recon_cpu[i].reshape(recon_cpu.shape[1], -1)   # [C, H*W]
                                c = clean_cpu[i].reshape(clean_cpu.shape[1], -1)
                                dot = (r * c).sum(dim=0)
                                norm_r = r.norm(dim=0) + 1e-8
                                norm_c = c.norm(dim=0) + 1e-8
                                cos_angle = (dot / (norm_r * norm_c)).clamp(-1, 1)
                                sam_i = torch.acos(cos_angle).mean().item() * 180.0 / np.pi
                                all_sam_vals.append(sam_i)

            # ============ t=0 真实推理评估 ============
            # 模拟实际推理: 输入纯退化图 (t=0), 直接修复
            all_psnr_t0 = []
            all_sam_t0 = []
            with torch.no_grad():
                for batch in val_loader:
                    for group in batch["groups"]:
                        clean_g = group["clean"].to(device, non_blocking=True)
                        degraded_g = group["degraded"].to(device, non_blocking=True)
                        wav_g = group["wavelengths"].to(device, non_blocking=True)
                        B = clean_g.size(0)

                        # t=0: 输入 = 纯退化图, 目标 = 干净图
                        t_zero = torch.zeros(B, device=device)
                        output_t0 = raw_model(x=degraded_g, wavelengths=wav_g,
                                              t=t_zero, return_recon=True)
                        recon_t0 = output_t0.get("reconstructed", None)

                        if recon_t0 is not None:
                            recon_cpu = recon_t0.cpu().clamp(0, 1)
                            clean_cpu = clean_g.cpu()
                            for i in range(B):
                                mse_i = ((recon_cpu[i] - clean_cpu[i]) ** 2).mean().item()
                                all_psnr_t0.append(-10 * np.log10(mse_i + 1e-10))
                                r = recon_cpu[i].reshape(recon_cpu.shape[1], -1)
                                c = clean_cpu[i].reshape(clean_cpu.shape[1], -1)
                                dot = (r * c).sum(dim=0)
                                norm_r = r.norm(dim=0) + 1e-8
                                norm_c = c.norm(dim=0) + 1e-8
                                cos_angle = (dot / (norm_r * norm_c)).clamp(-1, 1)
                                all_sam_t0.append(torch.acos(cos_angle).mean().item() * 180.0 / np.pi)

            # DDP: 聚合验证 loss
            if ddp:
                dist.all_reduce(val_loss_local, op=dist.ReduceOp.SUM)
                dist.all_reduce(val_batches_local, op=dist.ReduceOp.SUM)

            val_loss = (val_loss_local / max(val_batches_local.item(), 1)).item()

            # 计算额外指标 (仅 rank 0)
            srcc_val = 0.0
            if is_main_process(rank) and len(all_t_vals) > 0:
                from scipy.stats import spearmanr
                t_all = torch.cat(all_t_vals).numpy()
                qs_all = torch.cat(all_quality_scores).numpy()
                if len(t_all) > 2:
                    srcc_val, _ = spearmanr(qs_all, t_all)
                    if np.isnan(srcc_val):
                        srcc_val = 0.0

                preds_all = torch.cat(all_noise_preds)
                gts_all = torch.cat(all_noise_gts)
                # Macro F1
                tp = (preds_all * gts_all).sum(dim=0)
                fp = (preds_all * (1 - gts_all)).sum(dim=0)
                fn = ((1 - preds_all) * gts_all).sum(dim=0)
                precision = tp / (tp + fp + 1e-8)
                recall = tp / (tp + fn + 1e-8)
                f1_per_class = 2 * precision * recall / (precision + recall + 1e-8)
                noise_f1 = f1_per_class.mean().item()

                psnr_mean = np.mean(all_psnr_vals) if all_psnr_vals else 0.0
                sam_mean = np.mean(all_sam_vals) if all_sam_vals else 0.0

                psnr_t0 = np.mean(all_psnr_t0) if all_psnr_t0 else 0.0
                sam_t0 = np.mean(all_sam_t0) if all_sam_t0 else 0.0

            # 验证日志
            log(
                f"Epoch [{epoch:>3d}/{epochs}]  "
                f"Val: {val_loss:.6f}  |  "
                f"PSNR={psnr_mean:.2f}dB  |  "
                f"SAM={sam_mean:.2f}\u00b0  |  "
                f"Noise-F1={noise_f1:.4f}", rank
            )
            # ★ t=0 真实推理指标 (最重要!)
            log(
                f"          \u2192 t=0 修复:  "
                f"PSNR={psnr_t0:.2f}dB  |  "
                f"SAM={sam_t0:.2f}\u00b0  "
                f"(真实推理场景: degraded \u2192 clean)", rank
            )

        # ---- 可视化 (仅 rank 0) ----
        torch.cuda.empty_cache()  # 释放验证缓存
        if is_main_process(rank):
            vis_dir = os.path.join(log_dir, "vis")
            try:
                vis_path = epoch_visualize(
                    model, raw_model, val_loader, scheduler_fm,
                    device, epoch, vis_dir, n_samples=10,
                )
                if vis_path:
                    log(f"  [VIS] {vis_path}", rank)
            except Exception as e:
                log(f"  [VIS WARN] 可视化失败: {e}", rank)

        # ---- 保存 (仅 rank 0) ----
        if is_main_process(rank):
            if run_val and val_loss < best_val_loss:
                best_val_loss = val_loss
                no_improve_count = 0
                save_path = os.path.join(ckpt_dir, "best_model.pth")
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": raw_model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                    "scheduler_state_dict": lr_scheduler.state_dict(),
                    "val_loss": best_val_loss,
                    "config": config,
                }, save_path)
            elif run_val:
                no_improve_count += 1
                if no_improve_count >= patience:
                    log(f"\n  [EARLY STOP] Val loss 连续 {patience} epoch 未改善, 停止训练", rank)
                    break

            if epoch % save_every == 0:
                save_path = os.path.join(ckpt_dir, f"epoch_{epoch}.pth")
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": raw_model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                    "scheduler_state_dict": lr_scheduler.state_dict(),
                    "val_loss": val_loss,
                }, save_path)

            # 写入 CSV 日志
            with open(csv_path, "a", newline="") as f:
                csv.writer(f).writerow([
                    epoch,
                    f"{epoch_losses['total']:.6f}",
                    f"{epoch_losses['L_recon']:.6f}",
                    f"{epoch_losses['L_sam']:.6f}",
                    f"{epoch_losses['L_noise']:.6f}",
                    f"{val_loss:.6f}",
                    f"{psnr_mean:.2f}",
                    f"{sam_mean:.2f}",
                    f"{noise_f1:.4f}",
                    f"{psnr_t0:.2f}",
                    f"{sam_t0:.2f}",
                    f"{lr_now:.2e}",
                    f"1.000",
                    f"{epoch_time:.1f}",
                ])

        # DDP 同步 barrier
        if ddp:
            dist.barrier()

    log(f"\n[4/4] 训练完成!", rank)
    log(f"  最优验证 Loss: {best_val_loss:.6f}", rank)
    log(f"  模型保存: {ckpt_dir}/", rank)

    # 自动绘制训练曲线
    if is_main_process(rank) and os.path.exists(csv_path):
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import pandas as pd
            df = pd.read_csv(csv_path)
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))

            axes[0, 0].plot(df["epoch"], df["train_total"], label="Train", color="#2196F3")
            axes[0, 0].plot(df["epoch"], df["val_loss"], label="Val", color="#F44336")
            axes[0, 0].set_title("Total Loss"); axes[0, 0].legend(); axes[0, 0].grid(alpha=0.3)

            axes[0, 1].plot(df["epoch"], df["train_recon"], color="#4CAF50")
            axes[0, 1].set_title("L_recon (Charbonnier)"); axes[0, 1].grid(alpha=0.3)

            axes[1, 0].plot(df["epoch"], df["train_noise"], color="#FF9800")
            ax_tw = axes[1, 0].twinx()
            ax_tw.plot(df["epoch"], df["noise_weight"], "--", color="gray", alpha=0.5, label="weight")
            axes[1, 0].set_title("L_noise + warmup"); axes[1, 0].grid(alpha=0.3)

            if "psnr_db" in df.columns:
                axes[1, 1].plot(df["epoch"], df["psnr_db"], color="#9C27B0")
            axes[1, 1].set_title("PSNR (dB)"); axes[1, 1].grid(alpha=0.3)

            plt.suptitle("DPP v2 Training Curves", fontsize=14)
            plt.tight_layout()
            plot_path = os.path.join(log_dir, "training_curves.png")
            plt.savefig(plot_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            log(f"  训练曲线: {plot_path}", rank)
        except Exception as e:
            log(f"  [WARN] 绘图失败: {e}", rank)

    return os.path.join(ckpt_dir, "best_model.pth")


# ==============================================================================
# CLI
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description="DPP v2 训练 (支持多 GPU)")
    parser.add_argument("--config", type=str,
                        default=os.path.join(os.path.dirname(__file__), "configs", "default.yaml"))
    parser.add_argument("--exp_name", type=str, default=None,
                        help="实验名称, 输出保存到 experiments/<exp_name>/. "
                             "不指定则按时间戳自动生成")
    parser.add_argument("--dry_run", action="store_true", help="1 epoch 小数据验证")
    parser.add_argument("--gpu", type=int, default=0, help="单卡模式 GPU 编号 (-1=CPU, DDP 时忽略)")
    parser.add_argument("--resume", type=str, default=None, help="恢复训练的 checkpoint 路径")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max_samples", type=int, default=None,
                        help="限制每个数据集加载的最大文件数 (快速验证用)")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--noise_warmup", type=float, nargs=2, default=None,
                        metavar=("START", "END"),
                        help="L_noise 预热区间 (epoch 比例), 例如 0.2 0.3")
    parser.add_argument("--no-amp", "--no_amp", action="store_true",
                        help="禁用 AMP fp16 混合精度, 使用纯 fp32 (需要更多显存但更稳定)")
    args = parser.parse_args()

    # 加载配置
    config = load_config(args.config) if os.path.exists(args.config) else {
        "model": {}, "data": {}, "training": {}, "paths": {}, "flow_matching": {}
    }

    # ==================== 实验目录管理 ====================
    # 每个实验独立目录: experiments/<exp_name>/
    #   ├── config.yaml        (冻结的完整配置)
    #   ├── checkpoints/       (模型权重)
    #   ├── logs/              (CSV + 可视化)
    #   │   ├── training_log.csv
    #   │   ├── training_curves.png
    #   │   └── vis/           (epoch 可视化)
    #   └── nohup.out          (终端输出, 手动重定向)
    from datetime import datetime
    base_dir = config.get("paths", {}).get("output_dir", "./experiments")
    if args.exp_name:
        exp_name = args.exp_name
    else:
        # 自动生成: 时间戳 + backbone 类型
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        bb_type = config.get("model", {}).get("backbone", {}).get("type", "ssdit")
        exp_name = f"{ts}_{bb_type}"
    exp_dir = os.path.join(base_dir, exp_name)

    # 更新 paths 到实验子目录
    config.setdefault("paths", {})["checkpoint_dir"] = os.path.join(exp_dir, "checkpoints")
    config.setdefault("paths", {})["log_dir"] = os.path.join(exp_dir, "logs")
    config["_exp_name"] = exp_name
    config["_exp_dir"] = exp_dir

    # CLI 覆盖
    if args.epochs is not None:
        config.setdefault("training", {})["epochs"] = args.epochs
    if args.lr is not None:
        config.setdefault("training", {})["lr"] = args.lr
    if args.noise_warmup is not None:
        warmup = config.setdefault("training", {}).setdefault("loss_warmup", {})
        warmup["noise_start"] = args.noise_warmup[0]
        warmup["noise_end"] = args.noise_warmup[1]
    if args.resume is not None:
        config["_resume_path"] = args.resume

    # DDP 初始化
    ddp, rank, local_rank, world_size = setup_ddp()

    if ddp:
        device = torch.device(f"cuda:{local_rank}")
    elif args.gpu >= 0 and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
    else:
        device = torch.device("cpu")

    # 随机种子 (每个 rank 不同, 但数据划分一致)
    torch.manual_seed(42 + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42 + rank)

    try:
        start = time.time()
        train(config, device, dry_run=args.dry_run,
              ddp=ddp, rank=rank, local_rank=local_rank, world_size=world_size,
              use_amp=not args.no_amp, max_samples=args.max_samples)
        elapsed = time.time() - start
        log(f"\n总耗时: {elapsed:.1f}s ({elapsed / 60:.1f}min)", rank)
    finally:
        cleanup_ddp()


if __name__ == "__main__":
    main()
