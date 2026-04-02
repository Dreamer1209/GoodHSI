"""
内存分析脚本: 逐步测量训练循环中各阶段的 GPU 显存消耗。
用法: python code/profile_memory.py [--batch 2] [--n_blocks 4] [--c_in 204] [--patch 128]
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import torch
import torch.nn as nn
import torch.cuda.amp as amp
import argparse
import yaml

def gb(bytes_val):
    return f"{bytes_val / 1024**3:.2f} GB"

def mem_report(label):
    alloc = torch.cuda.memory_allocated()
    reserved = torch.cuda.memory_reserved()
    print(f"  [{label:40s}]  Allocated: {gb(alloc):>10s}  |  Reserved: {gb(reserved):>10s}")
    return alloc

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--n_blocks", type=int, default=4)
    parser.add_argument("--c_in", type=int, default=204, help="visnir=204, vis=31")
    parser.add_argument("--patch", type=int, default=128)
    parser.add_argument("--c_anchor", type=int, default=128)
    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--no_decoder", action="store_true")
    parser.add_argument("--grad_ckpt", action="store_true", help="Enable gradient checkpointing")
    args = parser.parse_args()
    
    if args.no_amp:
        args.amp = False

    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats()
    
    B, C_in, H, W = args.batch, args.c_in, args.patch, args.patch
    C_anchor = args.c_anchor
    use_decoder = not args.no_decoder
    
    print("=" * 80)
    print(f"内存分析: batch={B}, C_in={C_in}, patch={H}x{W}, "
          f"n_blocks={args.n_blocks}, c_anchor={C_anchor}")
    print(f"AMP: {args.amp}, Decoder: {use_decoder}, GradCkpt: {args.grad_ckpt}")
    print(f"GPU: {torch.cuda.get_device_name(0)}, 总显存: {gb(torch.cuda.get_device_properties(0).total_memory)}")
    print("=" * 80)
    
    mem_report("初始状态")
    
    # ---- 1. 加载模型 ----
    print("\n--- 1. 模型加载 ---")
    with open("code/configs/default.yaml") as f:
        config = yaml.safe_load(f)
    
    config["model"]["backbone"]["n_blocks"] = args.n_blocks
    config["model"]["c_anchor"] = C_anchor
    config["model"]["enable_decoder"] = use_decoder
    
    from models.dpp_model import DPPModel
    model = DPPModel.from_config(config).to(device)
    
    # 可选: gradient checkpointing
    if args.grad_ckpt:
        model.backbone.gradient_checkpointing = True
        if model.enable_decoder:
            model.decoder.gradient_checkpointing = True
        print("  [INFO] Gradient checkpointing 已启用 (backbone + decoder)")
    
    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  参数: {n_params/1e6:.2f}M (trainable: {n_trainable/1e6:.2f}M)")
    mem_report("模型加载后")
    
    # ---- 2. 构造假数据 ----
    print("\n--- 2. 构造输入数据 ---")
    clean = torch.randn(B, C_in, H, W, device=device)
    degraded = torch.randn(B, C_in, H, W, device=device)
    wavelengths = torch.linspace(400, 1000, C_in, device=device)
    t = torch.rand(B, device=device)
    noise_labels = torch.randint(0, 2, (B, 11), device=device).float()
    x_t = 0.5 * clean + 0.5 * degraded  # 模拟 interpolation
    mem_report("数据创建后")
    
    # ---- 3. Encoder (no_grad) ----
    print("\n--- 3. Encoder (no_grad) ---")
    with torch.no_grad():
        feat_clean = model.encode(clean, wavelengths)
        feat_xt = model.encode(x_t, wavelengths)
        corr_target = feat_clean - feat_xt
    mem_report("encode 完成")
    
    # 释放原始输入
    del clean, degraded, x_t
    torch.cuda.empty_cache()
    mem_report("释放输入后")
    
    # ---- 4. Forward (有梯度) ----
    print("\n--- 4. Forward 前向传播 (有梯度) ---")
    model.train()  # 需要 training mode 以启用 gradient checkpointing
    mem_before_fwd = torch.cuda.memory_allocated()
    
    scaler = amp.GradScaler(enabled=args.amp)
    
    with amp.autocast(enabled=args.amp):
        # 4a. 不带 decoder
        output_no_dec = model(x=None, wavelengths=wavelengths, t=t,
                              pre_encoded=feat_xt, return_recon=False)
        mem_report("forward (无 decoder)")
        fwd_no_dec = torch.cuda.memory_allocated() - mem_before_fwd
        
    # 清理
    del output_no_dec
    torch.cuda.empty_cache()
    mem_report("清理后")
    
    if use_decoder:
        print("\n--- 4b. Forward + Decoder (有梯度) ---")
        mem_before_dec = torch.cuda.memory_allocated()
        
        with amp.autocast(enabled=args.amp):
            output = model(x=None, wavelengths=wavelengths, t=t,
                          pre_encoded=feat_xt, return_recon=True)
            mem_report("forward (有 decoder)")
            fwd_with_dec = torch.cuda.memory_allocated() - mem_before_dec
        
        print(f"\n  >>> Decoder 额外显存: {gb(fwd_with_dec - fwd_no_dec)}")
        
        # ---- 5. Loss 计算 ----
        print("\n--- 5. Loss 计算 ---")
        with amp.autocast(enabled=args.amp):
            eps = 1e-6
            L_recon = torch.sqrt((output["reconstructed"] - torch.randn_like(output["reconstructed"])) ** 2 + eps).mean()
        mem_report("loss 计算后")
        
        # ---- 6. Backward ----
        print("\n--- 6. Backward 反向传播 ---")
        mem_before_bwd = torch.cuda.memory_allocated()
        scaler.scale(L_recon).backward()
        mem_after_bwd = torch.cuda.memory_allocated()
        mem_report("backward 完成")
        print(f"\n  >>> Backward 额外显存: {gb(mem_after_bwd - mem_before_bwd)}")
    else:
        with amp.autocast(enabled=args.amp):
            output = model(x=None, wavelengths=wavelengths, t=t,
                          pre_encoded=feat_xt, return_recon=False)
        
        eps = 1e-6
        with amp.autocast(enabled=args.amp):
            L_main = torch.sqrt((output["corr_pred"] - corr_target) ** 2 + eps).mean()
        
        print("\n--- 5. Backward (无 decoder) ---")
        mem_before_bwd = torch.cuda.memory_allocated()
        scaler.scale(L_main).backward()
        mem_after_bwd = torch.cuda.memory_allocated()
        mem_report("backward 完成")
        print(f"\n  >>> Backward 额外显存: {gb(mem_after_bwd - mem_before_bwd)}")
    
    # ---- 7. 总结 ----
    peak = torch.cuda.max_memory_allocated()
    total_gpu = torch.cuda.get_device_properties(0).total_memory
    print("\n" + "=" * 80)
    print(f"峰值显存: {gb(peak)}")
    print(f"GPU 总量: {gb(total_gpu)}")
    print(f"剩余空间: {gb(total_gpu - peak)}")
    print(f"利用率:   {peak/total_gpu*100:.1f}%")
    
    if peak > total_gpu * 0.95:
        print("\n⚠️  OOM 风险! 建议:")
        print("  1. 减少 batch_size")
        print("  2. 启用 gradient checkpointing (--grad_ckpt)")
        print("  3. 减少 n_blocks")
        print("  4. 减少 patch_size")
    elif peak > total_gpu * 0.85:
        print("\n⚠️  显存紧张, 可能在 DDP 下 OOM")
    else:
        print("\n✅ 显存充足")
    
    print("=" * 80)

if __name__ == "__main__":
    main()
