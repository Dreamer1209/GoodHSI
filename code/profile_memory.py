"""显存分析脚本: 逐步测量 DPPModel forward+backward 各阶段的显存占用"""
import sys
sys.path.insert(0, '.')
import torch
import yaml
from code.models.dpp_model import DPPModel

def mem_mb():
    return torch.cuda.memory_allocated() / 1024**2

def report(tag, baseline=0):
    alloc = mem_mb()
    delta = alloc - baseline
    peak = torch.cuda.max_memory_allocated() / 1024**2
    print(f"  [{tag:40s}]  alloc={alloc:8.1f} MB  Δ={delta:+8.1f} MB  peak={peak:.1f} MB")
    return alloc

def test_config(model, B, C, H, W, name, m_model):
    print(f"\n{'='*80}")
    print(f"测试: {name}  (B={B}, C={C}, H={H}, W={W})")
    print(f"{'='*80}")
    
    device = next(model.parameters()).device
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    
    x = torch.randn(B, C, H, W, device=device, dtype=torch.bfloat16)
    wav = torch.linspace(0.4, 1.0, C, device=device)
    t = torch.rand(B, device=device)
    noise = torch.randn(B, C, H, W, device=device, dtype=torch.bfloat16)
    
    m0 = report("Input created", m_model)
    
    # Forward WITHOUT decoder
    model.train()
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        out_no_dec = model(x=x, wavelengths=wav, t=t,
                           return_recon=False, noise_pattern=noise,
                           apply_cfg_dropout=False)
    m1 = report("Forward (NO decoder)", m_model)
    
    # Loss + backward WITHOUT decoder
    loss_no_dec = out_no_dec["noise_logits"].mean()
    loss_no_dec.backward()
    m2 = report("Backward (NO decoder)", m_model)
    model.zero_grad(set_to_none=True)
    del out_no_dec, loss_no_dec
    torch.cuda.empty_cache()
    
    m3 = report("After cleanup (no dec)", m_model)
    peak_no_dec = torch.cuda.max_memory_allocated() / 1024**2
    
    # Reset
    torch.cuda.reset_peak_memory_stats()
    
    # Forward WITH decoder
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        out_dec = model(x=x, wavelengths=wav, t=t,
                        return_recon=True, noise_pattern=noise,
                        apply_cfg_dropout=False)
    m4 = report("Forward (WITH decoder)", m_model)
    
    # Loss + backward WITH decoder
    loss_dec = out_dec["reconstructed"].mean() + out_dec["noise_logits"].mean()
    loss_dec.backward()
    m5 = report("Backward (WITH decoder)", m_model)
    peak_with_dec = torch.cuda.max_memory_allocated() / 1024**2
    
    print(f"\n  📊 峰值 (无 decoder): {peak_no_dec:.1f} MB  ({peak_no_dec/1024:.2f} GB)")
    print(f"  📊 峰值 (有 decoder): {peak_with_dec:.1f} MB  ({peak_with_dec/1024:.2f} GB)")
    print(f"  📊 Decoder 增量:      {peak_with_dec - peak_no_dec:.1f} MB  ({(peak_with_dec - peak_no_dec)/1024:.2f} GB)")
    print(f"  📊 80GB 上限 余量:    {80*1024 - peak_with_dec:.1f} MB")
    
    model.zero_grad(set_to_none=True)
    del x, wav, t, noise, out_dec, loss_dec
    torch.cuda.empty_cache()

def main():
    device = 'cuda:0'
    torch.cuda.set_device(device)
    
    with open('code/configs/default.yaml') as f:
        config = yaml.safe_load(f)
    
    print("=" * 80)
    print("DPPModel 显存分析")
    print("=" * 80)
    
    torch.cuda.reset_peak_memory_stats()
    report("CUDA init")
    
    model = DPPModel.from_config(config).to(device)
    model.backbone.gradient_checkpointing = True
    model.noise_spatial_encoder.gradient_checkpointing = True
    m_model = report("Model loaded")
    
    # Test cases
    test_config(model, B=4, C=31,  H=256, W=256, name="VIS batch=4", m_model=m_model)
    test_config(model, B=4, C=204, H=256, W=256, name="VISNIR batch=4", m_model=m_model)
    test_config(model, B=2, C=204, H=256, W=256, name="VISNIR batch=2", m_model=m_model)
    test_config(model, B=4, C=186, H=256, W=256, name="VISNIR-186 batch=4", m_model=m_model)

if __name__ == "__main__":
    main()
