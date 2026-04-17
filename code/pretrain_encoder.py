"""
DegradationEncoder 预训练脚本
- 不需要 backbone, 纯 encoder 训练
- 从全量数据中随机抽取 patch, 随机退化, 训练分类
- 输出: pretrained_encoder.pth
"""
import torch, torch.nn.functional as F
import numpy as np, glob, os, sys, time, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'code'))
from models.noise_encoder import DegradationEncoder
from data.degradations import CompositeDegradation, DEGRADATION_OPS

def load_patches(data_dirs, patch_size=64, max_files=None):
    """从多个目录加载 patch"""
    patches = []
    for d in data_dirs:
        files = sorted(glob.glob(os.path.join(d, '*.npy')))
        if max_files:
            files = files[:max_files]
        for fp in files:
            try:
                img = np.load(fp).astype(np.float32)
                if img.ndim != 3:
                    continue
                if img.shape[2] < img.shape[0]:
                    img = img.transpose(2, 0, 1)
                # 归一化到 [0, 1]
                vmin, vmax = img.min(), img.max()
                if vmax - vmin > 1e-8:
                    img = (img - vmin) / (vmax - vmin)
                C, H, W = img.shape
                # 随机抽 2 个 patch
                for _ in range(2):
                    if H < patch_size or W < patch_size:
                        continue
                    h = np.random.randint(0, H - patch_size)
                    w = np.random.randint(0, W - patch_size)
                    patches.append(img[:, h:h+patch_size, w:w+patch_size])
            except Exception as e:
                continue
    return patches

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=2000)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=5e-3)
    parser.add_argument('--patch_size', type=int, default=64)
    parser.add_argument('--max_files', type=int, default=None)
    parser.add_argument('--output', type=str, default='pretrained_encoder.pth')
    parser.add_argument('--data_root', type=str, 
                        default='/hpc2hdd/home/ywen196/code1/GoodHSI/data/cleaned')
    args = parser.parse_args()

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    deg = CompositeDegradation()
    
    # 加载数据
    print(f"加载数据 (patch_size={args.patch_size})...", flush=True)
    data_dirs = [
        os.path.join(args.data_root, d) 
        for d in ['ntire', 'tokyotech', 'harvard', 'hytexila', 'libhsi']
        if os.path.isdir(os.path.join(args.data_root, d))
    ]
    all_patches = load_patches(data_dirs, args.patch_size, args.max_files)
    # 按波段数分组 (不同波段数不能 stack)
    from collections import defaultdict
    band_groups = defaultdict(list)
    for p in all_patches:
        band_groups[p.shape[0]].append(p)
    clean_patches = dict(band_groups)
    band_keys = list(clean_patches.keys())
    band_counts = {k: len(v) for k, v in clean_patches.items()}
    N = sum(band_counts.values())
    print(f"  {N} clean patches from {len(data_dirs)} dirs", flush=True)
    print(f"  波段分组: {band_counts}", flush=True)
    
    # 创建 encoder
    encoder = DegradationEncoder(n_ops=11, emb_dim=192, hidden_dim=128).to(dev)
    opt = torch.optim.AdamW(encoder.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    
    n_params = sum(p.numel() for p in encoder.parameters())
    print(f"  DegradationEncoder: {n_params:,} params", flush=True)
    print(f"  Steps: {args.steps}, Batch: {args.batch_size}, LR: {args.lr}", flush=True)
    print(f"  Output: {args.output}", flush=True)
    print(flush=True)
    
    encoder.train()
    best_f1 = 0
    t0 = time.time()
    
    for step in range(args.steps):
        # 随机抽 batch, 实时退化
        # 随机选一个波段组, 从中抽 batch
        bk = band_keys[np.random.randint(len(band_keys))]
        group = clean_patches[bk]
        indices = np.random.randint(0, len(group), args.batch_size)
        batch_x = []
        batch_y = []
        for idx in indices:
            clean = group[idx]
            degraded, params = deg(clean)
            lb = np.zeros(11, dtype=np.float32)
            for op in params.get("operators", []):
                if op in DEGRADATION_OPS:
                    lb[DEGRADATION_OPS.index(op)] = 1.0
            batch_x.append(torch.from_numpy(degraded))
            batch_y.append(torch.from_numpy(lb))
        
        x = torch.stack(batch_x).to(dev)
        y = torch.stack(batch_y).to(dev)
        
        logits, _ = encoder(x)
        loss = F.binary_cross_entropy_with_logits(logits, y)
        
        opt.zero_grad()
        loss.backward()
        opt.step()
        scheduler.step()
        
        # 日志
        if (step + 1) % 100 == 0 or step == 0:
            with torch.no_grad():
                # 用 200 个新样本算 F1
                eval_x, eval_y = [], []
                # 每个波段组各取一部分
                for bk2 in band_keys:
                    g2 = clean_patches[bk2]
                    n_eval = min(50, len(g2))
                    eval_idx = np.random.randint(0, len(g2), n_eval)
                    sub_x, sub_y = [], []
                    for idx in eval_idx:
                        d2, p2 = deg(g2[idx])
                        lb2 = np.zeros(11, dtype=np.float32)
                        for op in p2.get("operators", []):
                            if op in DEGRADATION_OPS:
                                lb2[DEGRADATION_OPS.index(op)] = 1.0
                        sub_x.append(torch.from_numpy(d2))
                        sub_y.append(torch.from_numpy(lb2))
                    sx = torch.stack(sub_x).to(dev)
                    sy = torch.stack(sub_y).to(dev)
                    sl, _ = encoder(sx)
                    eval_x.append((sl, sy))
                # 汇总
                all_logits = torch.cat([e[0] for e in eval_x])
                all_labels = torch.cat([e[1] for e in eval_x])
                eval_loss = F.binary_cross_entropy_with_logits(all_logits, all_labels).item()
                preds = (torch.sigmoid(all_logits) > 0.5).float()
                tp = (preds * all_labels).sum(0)
                fp = (preds * (1 - all_labels)).sum(0)
                fn = ((1 - preds) * all_labels).sum(0)
                pr = tp / (tp + fp + 1e-8)
                re = tp / (tp + fn + 1e-8)
                f1_per_class = 2 * pr * re / (pr + re + 1e-8)
                macro_f1 = f1_per_class.mean().item()
                
                elapsed = time.time() - t0
                eta = elapsed / (step + 1) * (args.steps - step - 1)
                print(f"Step {step+1:5d}/{args.steps}  "
                      f"train_loss={loss.item():.4f}  "
                      f"eval_loss={eval_loss:.4f}  "
                      f"F1={macro_f1:.4f}  "
                      f"LR={scheduler.get_last_lr()[0]:.1e}  "
                      f"ETA={eta:.0f}s", flush=True)
                
                if macro_f1 > best_f1:
                    best_f1 = macro_f1
    
    # 保存
    torch.save({
        'encoder_state_dict': encoder.state_dict(),
        'best_f1': best_f1,
        'steps': args.steps,
        'n_patches': N,
    }, args.output)
    print(f"\n✅ 保存到 {args.output}")
    print(f"   Best F1: {best_f1:.4f}")
    print(f"   耗时: {time.time()-t0:.1f}s")

if __name__ == '__main__':
    main()
