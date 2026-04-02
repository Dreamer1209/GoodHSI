"""
inspect_model.py — 精炼输出 DPPModel 的模型构成
================================================
输出:
  1. 模型整体架构树 (递归子模块 + 参数量)
  2. 哪些参数可训练 (更新), 哪些冻结 (不更新)
  3. 按组件汇总的参数统计

用法:
    python code/inspect_model.py
    python code/inspect_model.py --config code/configs/default.yaml
"""

import os
import sys
import argparse
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from models.dpp_model import DPPModel


# ─── 颜色 ──────────────────────────────────────────────
GREEN = "\033[92m"
RED   = "\033[91m"
CYAN  = "\033[96m"
BOLD  = "\033[1m"
DIM   = "\033[2m"
RESET = "\033[0m"


def fmt_num(n: int) -> str:
    """格式化参数数量, 带逗号和 M/K 后缀。"""
    if n >= 1e6:
        return f"{n:>12,}  ({n/1e6:.2f}M)"
    elif n >= 1e3:
        return f"{n:>12,}  ({n/1e3:.1f}K)"
    return f"{n:>12,}"


def print_separator(char="─", length=90):
    print(f"{DIM}{char * length}{RESET}")


def inspect_parameters(model: torch.nn.Module):
    """逐参数分析: 可训练 vs 冻结。"""

    trainable_params = []
    frozen_params = []

    for name, param in model.named_parameters():
        info = {
            "name": name,
            "shape": tuple(param.shape),
            "numel": param.numel(),
            "dtype": str(param.dtype),
        }
        if param.requires_grad:
            trainable_params.append(info)
        else:
            frozen_params.append(info)

    # 同样检查 buffers (register_buffer 的参数, 不参与梯度)
    buffer_params = []
    for name, buf in model.named_buffers():
        buffer_params.append({
            "name": name,
            "shape": tuple(buf.shape),
            "numel": buf.numel(),
            "dtype": str(buf.dtype),
        })

    return trainable_params, frozen_params, buffer_params


def inspect_modules(model: torch.nn.Module):
    """按顶层子模块统计参数。"""
    stats = {}
    for name, module in model.named_children():
        total = sum(p.numel() for p in module.parameters())
        trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
        frozen = total - trainable
        buffers = sum(b.numel() for b in module.buffers())
        stats[name] = {
            "total": total,
            "trainable": trainable,
            "frozen": frozen,
            "buffers": buffers,
        }
    return stats


def main():
    parser = argparse.ArgumentParser(description="DPPModel 模型结构检查")
    parser.add_argument("--config", type=str, default=None, help="配置文件路径")
    parser.add_argument("--c_anchor", type=int, default=256)
    args = parser.parse_args()

    # 构建模型
    if args.config and os.path.exists(args.config):
        with open(args.config) as f:
            config = yaml.safe_load(f)
        model = DPPModel.from_config(config)
    else:
        model = DPPModel(c_anchor=args.c_anchor)

    model.eval()

    trainable_params, frozen_params, buffer_params = inspect_parameters(model)
    module_stats = inspect_modules(model)

    total_all = sum(p.numel() for p in model.parameters())
    total_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_frozen = total_all - total_trainable
    total_buffers = sum(b.numel() for b in model.buffers())

    # ═══════════════════════════════════════════════════════
    # 1. 模型概览
    # ═══════════════════════════════════════════════════════
    print()
    print(f"{BOLD}{'═' * 90}{RESET}")
    print(f"{BOLD}  DPPModel 模型结构分析{RESET}")
    print(f"{BOLD}{'═' * 90}{RESET}")
    print()
    print(f"  总参数量:       {fmt_num(total_all)}")
    print(f"  {GREEN}✓ 可训练参数:   {fmt_num(total_trainable)}{RESET}")
    print(f"  {RED}✗ 冻结参数:     {fmt_num(total_frozen)}{RESET}")
    print(f"  {DIM}◆ Buffers:      {fmt_num(total_buffers)}{RESET}")
    print()

    # ═══════════════════════════════════════════════════════
    # 2. 按组件汇总
    # ═══════════════════════════════════════════════════════
    print_separator("═")
    print(f"{BOLD}  按组件汇总 (顶层子模块){RESET}")
    print_separator("─")

    header = f"  {'组件':<25s} {'总参数':>14s}  {'可训练':>14s}  {'冻结':>14s}  {'状态'}"
    print(header)
    print_separator("─")

    component_descriptions = {
        "adapter":       "光谱适配器 (CrossAttn CWPE)",
        "time_embed":    "时间步嵌入 (Sinusoidal+MLP)",
        "backbone":      "SS-DiT 骨干 (Spatial+Spectral Attn)",
        "spatial_head":  "空间退化头 (2D Conv)",
        "spectral_head": "光谱退化头 (1D Conv)",
        "noise_head":    "噪声分类头 (GAP+MLP)",
        "decoder":       "光谱解码器 (反向 CrossAttn)",
    }

    for name, s in module_stats.items():
        desc = component_descriptions.get(name, name)
        status = f"{GREEN}✓ 全部更新{RESET}" if s["frozen"] == 0 else (
            f"{RED}✗ 全部冻结{RESET}" if s["trainable"] == 0 else
            f"部分更新 ({s['trainable']}/{s['total']})"
        )
        print(f"  {desc:<25s} {s['total']:>14,}  {s['trainable']:>14,}  {s['frozen']:>14,}  {status}")

    print_separator("─")
    print(f"  {'合计':<25s} {total_all:>14,}  {total_trainable:>14,}  {total_frozen:>14,}")
    print()

    # ═══════════════════════════════════════════════════════
    # 3. 可训练参数明细
    # ═══════════════════════════════════════════════════════
    print_separator("═")
    print(f"{BOLD}  {GREEN}✓ 可训练参数 (requires_grad=True) — 共 {len(trainable_params)} 个{RESET}")
    print_separator("─")
    for p in trainable_params:
        shape_str = str(list(p["shape"]))
        print(f"    {p['name']:<60s}  {shape_str:<20s}  {p['numel']:>10,}")
    print()

    # ═══════════════════════════════════════════════════════
    # 4. 冻结参数明细 (如果有)
    # ═══════════════════════════════════════════════════════
    if frozen_params:
        print_separator("═")
        print(f"{BOLD}  {RED}✗ 冻结参数 (requires_grad=False) — 共 {len(frozen_params)} 个{RESET}")
        print_separator("─")
        for p in frozen_params:
            shape_str = str(list(p["shape"]))
            print(f"    {p['name']:<60s}  {shape_str:<20s}  {p['numel']:>10,}")
        print()
    else:
        print(f"  {GREEN}所有参数均为可训练, 没有冻结参数 ✓{RESET}")
        print()

    # ═══════════════════════════════════════════════════════
    # 5. Buffers (不参与梯度的常量张量)
    # ═══════════════════════════════════════════════════════
    if buffer_params:
        print_separator("═")
        print(f"{BOLD}  {DIM}◆ Buffers (register_buffer, 非参数) — 共 {len(buffer_params)} 个{RESET}")
        print_separator("─")
        for b in buffer_params:
            shape_str = str(list(b["shape"]))
            print(f"    {b['name']:<60s}  {shape_str:<20s}  {b['numel']:>10,}")
        print()

    # ═══════════════════════════════════════════════════════
    # 6. 模型层级结构树
    # ═══════════════════════════════════════════════════════
    print_separator("═")
    print(f"{BOLD}  模型层级结构树{RESET}")
    print_separator("─")

    def print_tree(module, prefix="", name="DPPModel"):
        n_params = sum(p.numel() for p in module.parameters())
        n_train = sum(p.numel() for p in module.parameters() if p.requires_grad)
        tag = f"{GREEN}[train]{RESET}" if n_train == n_params and n_params > 0 else (
            f"{RED}[frozen]{RESET}" if n_train == 0 and n_params > 0 else
            f"[mixed]" if n_params > 0 else ""
        )
        cls_name = module.__class__.__name__
        print(f"  {prefix}{name} ({cls_name})  params={n_params:,}  {tag}")
        children = list(module.named_children())
        for i, (child_name, child) in enumerate(children):
            is_last = (i == len(children) - 1)
            connector = "└─ " if is_last else "├─ "
            new_prefix = prefix + ("   " if is_last else "│  ")
            print_tree(child, prefix + connector, child_name)

    print_tree(model)
    print()
    print(f"{BOLD}{'═' * 90}{RESET}")
    print()


if __name__ == "__main__":
    main()
