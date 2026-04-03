"""
verify_cleaned.py - 验证清洗后的 .npy 数据是否符合预期
=====================================================
检查项:
    1. dtype 是否为 float32
    2. 维度是否为 [C, H, W] (最小维在第一位)
    3. 值域是否在 [0, 1] 范围内
    4. 是否存在 NaN / Inf
    5. 各波段的均值/标准差分布是否合理 (检测全黑/全白异常波段)

用法:
    python verify_cleaned.py --data_dir ./cleaned/icvl
    python verify_cleaned.py --data_dir ./cleaned/icvl --sample 10   # 只抽查 10 个
    python verify_cleaned.py --data_dir ./cleaned/icvl --verbose      # 显示每个波段统计
"""

import argparse
import os
import glob

import numpy as np


def verify_single(filepath: str, verbose: bool = False) -> dict:
    """验证单个 .npy 文件。"""
    basename = os.path.basename(filepath)
    result = {"file": basename, "issues": []}

    img = np.load(filepath)

    # ===== 基本信息 =====
    result["shape"] = img.shape
    result["dtype"] = str(img.dtype)
    result["size_mb"] = round(os.path.getsize(filepath) / (1024 * 1024), 1)
    result["min"] = float(img.min())
    result["max"] = float(img.max())
    result["mean"] = float(img.mean())
    result["std"] = float(img.std())

    # ===== 检查 1: dtype =====
    if img.dtype != np.float32:
        result["issues"].append(f"dtype 不是 float32, 而是 {img.dtype}")

    # ===== 检查 2: 维度 =====
    if img.ndim != 3:
        result["issues"].append(f"维度不是 3D, 而是 {img.ndim}D")
    elif img.shape[0] >= img.shape[1] or img.shape[0] >= img.shape[2]:
        result["issues"].append(
            f"第一维 ({img.shape[0]}) 不是最小维, "
            f"可能不是 [C,H,W] 格式: {img.shape}"
        )

    # ===== 检查 3: 值域 =====
    if img.min() < -1e-6:
        result["issues"].append(f"存在负值: min={img.min():.6f}")
    if img.max() > 1.0 + 1e-6:
        result["issues"].append(f"超过 1.0: max={img.max():.6f}")

    # ===== 检查 4: NaN / Inf =====
    nan_count = int(np.isnan(img).sum())
    inf_count = int(np.isinf(img).sum())
    if nan_count > 0:
        result["issues"].append(f"包含 {nan_count} 个 NaN")
    if inf_count > 0:
        result["issues"].append(f"包含 {inf_count} 个 Inf")

    # ===== 检查 5: 逐波段统计 (检测全黑/全白异常) =====
    if img.ndim == 3:
        band_means = [float(img[c].mean()) for c in range(img.shape[0])]
        band_stds = [float(img[c].std()) for c in range(img.shape[0])]

        dead_bands = [i for i, s in enumerate(band_stds) if s < 1e-6]
        if dead_bands:
            result["issues"].append(f"疑似死波段 (std≈0): {dead_bands}")

        result["band_mean_range"] = (
            round(min(band_means), 4), round(max(band_means), 4)
        )
        result["band_std_range"] = (
            round(min(band_stds), 4), round(max(band_stds), 4)
        )

        if verbose:
            result["band_details"] = [
                {"band": c, "mean": round(m, 4), "std": round(s, 4)}
                for c, (m, s) in enumerate(zip(band_means, band_stds))
            ]

    return result


def main():
    parser = argparse.ArgumentParser(description="验证清洗后的 .npy 数据")
    parser.add_argument("--data_dir", type=str, required=True, help="清洗后数据目录")
    parser.add_argument("--sample", type=int, default=0, help="随机抽查的文件数 (0=全部)")
    parser.add_argument("--verbose", action="store_true", help="显示逐波段详细统计")
    args = parser.parse_args()

    # 收集文件 (排除 wavelengths.npy)
    all_files = sorted(glob.glob(os.path.join(args.data_dir, "*.npy")))
    data_files = [f for f in all_files if "wavelengths" not in os.path.basename(f)]
    wav_file = [f for f in all_files if "wavelengths" in os.path.basename(f)]

    if not data_files:
        print(f"❌ 在 {args.data_dir} 中未找到 .npy 数据文件")
        return

    # 抽样
    if args.sample > 0 and args.sample < len(data_files):
        rng = np.random.RandomState(42)
        data_files = list(rng.choice(data_files, args.sample, replace=False))
        data_files.sort()

    print("=" * 72)
    print("清洗数据验证报告")
    print("=" * 72)
    print(f"  目录: {args.data_dir}")
    print(f"  数据文件数: {len(data_files)}")

    # 波长文件
    if wav_file:
        wl = np.load(wav_file[0])
        print(f"  波长文件: {os.path.basename(wav_file[0])}"
              f"  ({len(wl)} 波段, {wl[0]:.0f}-{wl[-1]:.0f}nm)")
    print("=" * 72)

    # 验证每个文件
    total_issues = 0
    all_results = []

    for i, fpath in enumerate(data_files, 1):
        result = verify_single(fpath, verbose=args.verbose)
        all_results.append(result)

        status = "✓" if not result["issues"] else "✗"
        shape_str = "×".join(str(s) for s in result["shape"])
        print(
            f"  [{i:>4d}/{len(data_files)}] {status} {result['file']}"
            f"  {result['dtype']}  {shape_str}"
            f"  [{result['min']:.4f}, {result['max']:.4f}]"
            f"  μ={result['mean']:.4f}  σ={result['std']:.4f}"
            f"  {result['size_mb']}MB"
        )

        if result["issues"]:
            for issue in result["issues"]:
                print(f"         ⚠️  {issue}")
            total_issues += len(result["issues"])

        if args.verbose and "band_details" in result:
            for bd in result["band_details"]:
                print(f"         Band {bd['band']:>2d}: μ={bd['mean']:.4f}  σ={bd['std']:.4f}")

    # 汇总
    print("\n" + "=" * 72)
    print("汇总")
    print("=" * 72)

    ok_count = sum(1 for r in all_results if not r["issues"])
    print(f"  通过: {ok_count} / {len(all_results)}")
    if total_issues > 0:
        print(f"  ⚠️  共发现 {total_issues} 个问题")
    else:
        print("  ✅ 所有文件均通过验证!")

    # 全局统计
    all_mins = [r["min"] for r in all_results]
    all_maxs = [r["max"] for r in all_results]
    all_means = [r["mean"] for r in all_results]
    print(f"\n  全局 min  范围: [{min(all_mins):.6f}, {max(all_mins):.6f}]")
    print(f"  全局 max  范围: [{min(all_maxs):.6f}, {max(all_maxs):.6f}]")
    print(f"  全局 mean 范围: [{min(all_means):.4f}, {max(all_means):.4f}]")
    print("=" * 72)


if __name__ == "__main__":
    main()
