"""
clean_data.py - 高光谱图像数据清洗管线
输出的每个 .npy 文件就是 [C, H, W] float32、值域 [0, 1] 的干净数据，可以直接被 PyTorch DataLoader 加载。

========================================
将原始 .mat / .npy 高光谱图像经过 4 道工程关卡处理为干净、轻量的 .npy 文件。

4 道关卡:
    1. 百分位数极值裁剪 (Percentile Clipping) — 去除热像元 / 死像元
    2. 全局 Min-Max 归一化 (Global Spatial-Spectral) — 保护光谱指纹形状
    3. NaN / Inf 清洗 (Sanity Check) — 防止训练爆炸
    4. 降精度 + 维度对齐 (Float32, C×H×W) — 节省磁盘 & 加速 I/O

支持数据集:
    - ICVL:      HDF5 .mat, key='rad', shape [C, H, W], bands 400-700nm
    - NTIRE:     HDF5 .mat, key='cube', shape [C, H, W], bands 400-700nm (NTIRE2022 ARAD_1K)
    - CAVE:      每个场景一个文件夹，内含逐波段 PNG (或单个 .mat)
    - TokyoTech: .mat, key 自动检测, shape [H, W, C] 或 [C, H, W]
    - 通用 .npy: 直接加载, 自动检测维度顺序

用法:
    # 处理 ICVL .mat 文件
    python clean_data.py --dataset icvl --input_dir ./icvl_data/mat --output_dir ./cleaned/icvl

    # 处理 NTIRE2022 .mat 文件
    python clean_data.py --dataset ntire --input_dir ./ntire_data --output_dir ./cleaned/ntire

    # 处理 CAVE 文件夹
    python clean_data.py --dataset cave --input_dir ./cave_data --output_dir ./cleaned/cave

    # 处理 Tokyo Tech
    python clean_data.py --dataset tokyotech --input_dir ./tokyotech --output_dir ./cleaned/tokyotech

    # 处理通用 .npy 文件
    python clean_data.py --dataset generic --input_dir ./raw_npy --output_dir ./cleaned/generic

    # 自定义裁剪分位数
    python clean_data.py --dataset icvl --input_dir ./icvl_data/mat --output_dir ./cleaned/icvl \
        --clip_low 0.1 --clip_high 99.9

    # 多进程加速
    python clean_data.py --dataset icvl --input_dir ./icvl_data/mat --output_dir ./cleaned/icvl \
        --workers 8
"""

import argparse
import os
import sys
import time
import glob
from typing import Tuple, Optional, Dict, Any
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

# ==================== 数据集加载器 (Dataset Loaders) ====================


def load_icvl_mat(filepath: str) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """加载 ICVL HDF5 .mat 文件。

    ICVL .mat 结构 (MATLAB v7.3 / HDF5):
        - rad:   [C, H, W]  辐射亮度 (31 波段, 400-700nm)
        - bands: [C, 1]     波长列表

    Returns:
        img: [C, H, W] float64
        wavelengths: [C] float64 or None
    """
    import h5py
    with h5py.File(filepath, "r") as h5:
        img = h5["rad"][:].astype(np.float64)  # [C, H, W]
        wavelengths = None
        if "bands" in h5:
            wavelengths = h5["bands"][:].flatten().astype(np.float64)
    return img, wavelengths


def load_ntire_mat(filepath: str) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """加载 NTIRE2022 (ARAD_1K) HDF5 .mat 文件。

    NTIRE2022 .mat 结构 (HDF5):
        - cube:        [C, H, W]  存储时归一化的光谱图像 (31 波段, 400-700nm)
        - bands:       [C, 1]     波长列表
        - norm_factor: [1, 1]     归一化因子 (cube = 真实反射率 / norm_factor)

    恢复真实反射率: reflectance = cube × norm_factor

    Returns:
        img: [C, H, W] float64  (真实反射率)
        wavelengths: [C] float64 or None
    """
    import h5py
    with h5py.File(filepath, "r") as h5:
        cube = h5["cube"][:].astype(np.float64)  # [C, H, W], 归一化值
        norm_factor = h5["norm_factor"][:].flatten()[0]
        img = cube * norm_factor  # 恢复真实反射率
        wavelengths = None
        if "bands" in h5:
            wavelengths = h5["bands"][:].flatten().astype(np.float64)
    return img, wavelengths


def load_cave_scene(scene_dir: str) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """加载 CAVE 场景文件夹 (逐波段 PNG 或单个 .mat)。

    CAVE 数据集结构 (支持嵌套目录):
        scene_name/
            scene_name/              ← 可能有嵌套同名子目录
                scene_name_01.png    (波段 1, 400nm)
                scene_name_02.png    (波段 2, 410nm)
                ...
                scene_name_31.png    (波段 31, 700nm)
                scene_name_RGB.bmp   (跳过)
                Thumbs.db            (跳过)

    Returns:
        img: [C, H, W] float64
        wavelengths: [C] float64 or None (CAVE 默认 400-700nm, 10nm 间隔)
    """
    import re

    # 处理嵌套目录: scene_name/scene_name/ → 找到包含 PNG 的最深层
    search_dir = scene_dir
    png_files = sorted(glob.glob(os.path.join(search_dir, "*.png")))
    if len(png_files) == 0:
        # 尝试进入同名子目录
        subdirs = [
            d for d in glob.glob(os.path.join(scene_dir, "*"))
            if os.path.isdir(d)
        ]
        for subdir in subdirs:
            png_files = sorted(glob.glob(os.path.join(subdir, "*.png")))
            if len(png_files) > 0:
                search_dir = subdir
                break

    if len(png_files) > 0:
        from PIL import Image

        # 只保留带有数字编号的光谱波段 PNG (如 *_01.png ~ *_31.png)
        # 过滤掉 RGB 预览图等非光谱文件
        spectral_pngs = []
        for p in png_files:
            basename = os.path.basename(p)
            # 匹配 *_数字.png 格式
            if re.search(r'_\d+\.png$', basename, re.IGNORECASE):
                spectral_pngs.append(p)

        if len(spectral_pngs) == 0:
            spectral_pngs = png_files  # 回退: 使用全部 PNG

        spectral_pngs = sorted(spectral_pngs)
        bands = []
        for png_path in spectral_pngs:
            band_img = np.array(Image.open(png_path), dtype=np.float64)
            # PNG 可能是 RGB，取灰度 (第一通道或平均)
            if band_img.ndim == 3:
                band_img = band_img[:, :, 0].astype(np.float64)
            bands.append(band_img)
        img = np.stack(bands, axis=0)  # [C, H, W]
        C = img.shape[0]
        wavelengths = np.linspace(400, 700, C)
        return img, wavelengths

    # 尝试 .mat 文件 (也检查子目录)
    mat_files = glob.glob(os.path.join(scene_dir, "*.mat"))
    if len(mat_files) == 0:
        mat_files = glob.glob(os.path.join(scene_dir, "*", "*.mat"))
    if len(mat_files) > 0:
        return _load_generic_mat(mat_files[0])

    raise FileNotFoundError(f"CAVE 场景文件夹中未找到 PNG 或 .mat 文件: {scene_dir}")


def load_tokyotech_mat(filepath: str) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """加载 Tokyo Tech .mat 文件。

    Tokyo Tech 数据集的 .mat 文件 key 名不固定，自动检测最大的数组作为图像数据。
    维度可能是 [H, W, C] 或 [C, H, W]，自动检测并统一为 [C, H, W]。

    Returns:
        img: [C, H, W] float64
        wavelengths: None (需要用户根据数据集文档确认)
    """
    return _load_generic_mat(filepath)


def load_generic_npy(filepath: str) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """加载通用 .npy 文件。

    自动检测维度顺序，统一为 [C, H, W]。

    Returns:
        img: [C, H, W] float64
        wavelengths: None
    """
    img = np.load(filepath).astype(np.float64)

    if img.ndim != 3:
        raise ValueError(f"期望 3D 数组, 得到 {img.ndim}D: {filepath}")

    img = _ensure_chw(img)
    return img, None


def _load_generic_mat(filepath: str) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """通用 .mat 加载器，自动检测 key 和维度顺序。"""
    wavelengths = None

    # 尝试 HDF5 格式 (MATLAB v7.3+)
    try:
        import h5py
        with h5py.File(filepath, "r") as h5:
            # 查找最大的数组作为图像数据
            best_key, best_size = None, 0
            wav_key = None
            for key in h5.keys():
                data = h5[key]
                if hasattr(data, "shape") and len(data.shape) == 3:
                    size = np.prod(data.shape)
                    if size > best_size:
                        best_key, best_size = key, size
                # 查找波长 key
                if key.lower() in ("bands", "wavelength", "wavelengths", "wl", "lambda"):
                    wav_key = key

            if best_key is None:
                raise ValueError(f"在 HDF5 文件中未找到 3D 数组: {filepath}")

            img = h5[best_key][:].astype(np.float64)
            if wav_key is not None:
                wavelengths = h5[wav_key][:].flatten().astype(np.float64)
    except Exception:
        # 回退到 scipy.io (MATLAB v5/v7)
        import scipy.io as sio
        mat_data = sio.loadmat(filepath)

        best_key, best_size = None, 0
        wav_key = None
        for key, value in mat_data.items():
            if key.startswith("_"):
                continue
            if isinstance(value, np.ndarray) and value.ndim == 3:
                size = np.prod(value.shape)
                if size > best_size:
                    best_key, best_size = key, size
            if key.lower() in ("bands", "wavelength", "wavelengths", "wl", "lambda"):
                wav_key = key

        if best_key is None:
            raise ValueError(f"在 .mat 文件中未找到 3D 数组: {filepath}")

        img = mat_data[best_key].astype(np.float64)
        if wav_key is not None:
            wavelengths = mat_data[wav_key].flatten().astype(np.float64)

    img = _ensure_chw(img)
    return img, wavelengths


def _ensure_chw(img: np.ndarray) -> np.ndarray:
    """自动检测并统一为 [C, H, W] 格式。

    启发式规则: 最小的维度是通道维。
      - [C, H, W]: C << H, W → 已经是 CHW，直接返回
      - [H, W, C]: C << H, W → 需要 transpose(2, 0, 1)
      - [H, C, W]: 罕见但也处理

    对于无法区分的情况 (如 cube 形)，默认假设第一维度是通道。
    """
    dims = img.shape
    min_dim_idx = int(np.argmin(dims))

    if min_dim_idx == 0:
        # 最小维度在第一位 → 已经是 [C, H, W]
        return img
    elif min_dim_idx == 2:
        # 最小维度在最后 → [H, W, C] → transpose
        return img.transpose(2, 0, 1)
    elif min_dim_idx == 1:
        # 最小维度在中间 → [H, C, W] → 罕见情况
        return img.transpose(1, 0, 2)

    return img


# ==================== 4 道清洗关卡 (Cleaning Pipeline) ====================


def clean_hsi_image(
    img: np.ndarray,
    clip_low: float = 0.1,
    clip_high: float = 99.9,
    allow_negative: bool = False,
) -> np.ndarray:
    """对单张高光谱图像执行完整的 4 步清洗管线。

    Args:
        img: 输入图像, Shape [C, H, W], float64
        clip_low: 下界百分位数 (默认 0.1%)
        clip_high: 上界百分位数 (默认 99.9%)
        allow_negative: 是否允许负值 (辐亮度通常非负，反射率可能有校正误差)

    Returns:
        清洗后的图像, Shape [C, H, W], float32, 值域 [0, 1]
    """

    # ===== 关卡 1: 百分位数极值裁剪 (Percentile Clipping) =====
    # 去除热像元 / 死像元的极端值
    # ⚠️ 使用全局分位数（整个 3D 立方体），而非逐波段分位数
    vmin = np.percentile(img, clip_low)
    vmax = np.percentile(img, clip_high)

    # 如果标定后不可能有负数，强制下界为 0
    if not allow_negative:
        vmin = max(vmin, 0.0)

    img_clipped = np.clip(img, vmin, vmax)

    # ===== 关卡 2: 全局 Min-Max 归一化 (Global Spatial-Spectral) =====
    # ⚠️ 绝对禁止逐波段归一化！会摧毁光谱指纹形状
    # 必须使用整张 3D 图像的全局最大最小值
    denom = vmax - vmin
    if denom > 1e-10:
        img_normalized = (img_clipped - vmin) / denom
    else:
        # 全图几乎恒定值（退化情况）
        img_normalized = np.zeros_like(img_clipped)

    # ===== 关卡 3: 消除 NaN 与 Inf (Sanity Check) =====
    # 辐射标定中的除零、log 负数等都可能藏着 NaN/Inf
    img_clean = np.nan_to_num(img_normalized, nan=0.0, posinf=1.0, neginf=0.0)

    # 最终 clip 到 [0, 1] 确保万无一失
    img_clean = np.clip(img_clean, 0.0, 1.0)

    # ===== 关卡 4: 降精度 (Float32) =====
    # .mat 默认 float64（双精度），占用双倍内存和磁盘
    # float32 对视觉任务精度绰绰有余
    img_final = img_clean.astype(np.float32)

    return img_final


# ==================== 单文件处理 Worker ====================


def process_single_file(args_tuple: tuple) -> Dict[str, Any]:
    """处理单个文件的 worker 函数 (用于多进程)。

    Args:
        args_tuple: (filepath, output_dir, dataset_type, clip_low, clip_high, allow_negative)

    Returns:
        处理结果字典
    """
    filepath, output_dir, dataset_type, clip_low, clip_high, allow_negative = args_tuple
    basename = os.path.basename(filepath)
    name_stem = os.path.splitext(basename)[0]
    result = {
        "file": basename,
        "status": "unknown",
        "input_shape": None,
        "output_shape": None,
        "vmin": None,
        "vmax": None,
        "has_nan": False,
        "has_inf": False,
        "wavelengths": None,
        "error": None,
    }

    try:
        # ===== 加载 =====
        loader_map = {
            "icvl": load_icvl_mat,
            "ntire": load_ntire_mat,
            "cave": load_cave_scene,
            "tokyotech": load_tokyotech_mat,
            "generic": load_generic_npy,
        }
        loader = loader_map[dataset_type]
        img, wavelengths = loader(filepath)
        result["input_shape"] = img.shape
        result["wavelengths"] = wavelengths

        # 记录原始数据的 NaN / Inf 情况
        result["has_nan"] = bool(np.isnan(img).any())
        result["has_inf"] = bool(np.isinf(img).any())

        # 记录裁剪前的极值
        result["vmin"] = float(np.percentile(img, clip_low))
        result["vmax"] = float(np.percentile(img, clip_high))

        # ===== 清洗 =====
        img_clean = clean_hsi_image(
            img,
            clip_low=clip_low,
            clip_high=clip_high,
            allow_negative=allow_negative,
        )
        result["output_shape"] = img_clean.shape

        # ===== 保存 =====
        output_path = os.path.join(output_dir, f"{name_stem}.npy")
        np.save(output_path, img_clean)

        output_size_mb = os.path.getsize(output_path) / (1024 * 1024)
        result["output_size_mb"] = round(output_size_mb, 1)
        result["status"] = "success"

    except Exception as e:
        result["status"] = "failed"
        result["error"] = str(e)

    return result


# ==================== 主处理管线 ====================


def collect_files(input_dir: str, dataset_type: str) -> list:
    """收集待处理的文件列表。"""
    if dataset_type == "icvl":
        files = sorted(glob.glob(os.path.join(input_dir, "*.mat")))
    elif dataset_type == "ntire":
        files = sorted(glob.glob(os.path.join(input_dir, "*.mat")))
    elif dataset_type == "cave":
        # CAVE: 每个子文件夹是一个场景
        files = sorted([
            d for d in glob.glob(os.path.join(input_dir, "*"))
            if os.path.isdir(d)
        ])
    elif dataset_type == "tokyotech":
        files = sorted(glob.glob(os.path.join(input_dir, "*.mat")))
    elif dataset_type == "generic":
        files = sorted(
            glob.glob(os.path.join(input_dir, "*.npy"))
            + glob.glob(os.path.join(input_dir, "*.mat"))
        )
    else:
        raise ValueError(f"未知数据集类型: {dataset_type}")

    return files


def run_pipeline(
    input_dir: str,
    output_dir: str,
    dataset_type: str,
    clip_low: float = 0.1,
    clip_high: float = 99.9,
    allow_negative: bool = False,
    workers: int = 1,
    dry_run: bool = False,
) -> None:
    """执行完整的数据清洗管线。

    Args:
        input_dir: 输入数据目录
        output_dir: 输出 .npy 保存目录
        dataset_type: 数据集类型 ('icvl', 'cave', 'tokyotech', 'generic')
        clip_low: 下界百分位数
        clip_high: 上界百分位数
        allow_negative: 是否允许负值
        workers: 并行处理的进程数
        dry_run: 仅扫描文件，不实际处理
    """
    print("=" * 70)
    print("高光谱图像数据清洗管线 (HSI Data Cleaning Pipeline)")
    print("=" * 70)
    print(f"  数据集类型:     {dataset_type}")
    print(f"  输入目录:       {input_dir}")
    print(f"  输出目录:       {output_dir}")
    print(f"  极值裁剪:       [{clip_low}%, {clip_high}%]")
    print(f"  允许负值:       {allow_negative}")
    print(f"  并行进程数:     {workers}")
    print("=" * 70)

    # ===== 收集文件 =====
    files = collect_files(input_dir, dataset_type)
    if len(files) == 0:
        print(f"\n❌ 在 {input_dir} 中未找到任何可处理的文件!")
        return

    print(f"\n找到 {len(files)} 个待处理文件/场景")

    if dry_run:
        print("\n[Dry Run] 仅列出文件，不执行处理:")
        for f in files:
            print(f"  - {os.path.basename(f)}")
        return

    os.makedirs(output_dir, exist_ok=True)

    # ===== 构造任务参数 =====
    task_args = [
        (f, output_dir, dataset_type, clip_low, clip_high, allow_negative)
        for f in files
    ]

    # ===== 执行处理 =====
    results = []
    start_time = time.time()

    if workers <= 1:
        # 单进程 (方便调试)
        for i, args in enumerate(task_args, 1):
            result = process_single_file(args)
            results.append(result)
            _print_progress(i, len(files), result)
    else:
        # 多进程
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(process_single_file, args): idx
                for idx, args in enumerate(task_args)
            }
            completed = 0
            for future in as_completed(futures):
                completed += 1
                result = future.result()
                results.append(result)
                _print_progress(completed, len(files), result)

    elapsed = time.time() - start_time

    # ===== 保存统一的波长信息 (整个数据集共用一份) =====
    for r in results:
        if r["status"] == "success" and r.get("wavelengths") is not None:
            wav_path = os.path.join(output_dir, "wavelengths.npy")
            np.save(wav_path, r["wavelengths"].astype(np.float32))
            print(f"\n  波长信息已保存: {wav_path} ({len(r['wavelengths'])} 波段)")
            break

    # ===== 汇总报告 =====
    _print_summary(results, elapsed, output_dir)


def _print_progress(current: int, total: int, result: Dict) -> None:
    """打印单个文件的处理进度。"""
    status_icon = "✓" if result["status"] == "success" else "✗"
    msg = f"  [{current:>4d}/{total}] {status_icon} {result['file']}"

    if result["status"] == "success":
        shape_str = "×".join(str(s) for s in result["output_shape"])
        msg += f"  shape={shape_str}  size={result.get('output_size_mb', '?')}MB"
        if result["has_nan"] or result["has_inf"]:
            msg += "  ⚠️ 原始数据含 "
            if result["has_nan"]:
                msg += "NaN "
            if result["has_inf"]:
                msg += "Inf"
            msg += " (已清洗)"
    else:
        msg += f"  ERROR: {result['error']}"

    print(msg)


def _print_summary(results: list, elapsed: float, output_dir: str) -> None:
    """打印处理汇总报告。"""
    success = [r for r in results if r["status"] == "success"]
    failed = [r for r in results if r["status"] == "failed"]
    had_nan = [r for r in success if r["has_nan"]]
    had_inf = [r for r in success if r["has_inf"]]

    total_size_mb = sum(r.get("output_size_mb", 0) for r in success)

    print("\n" + "=" * 70)
    print("处理完成! 汇总报告")
    print("=" * 70)
    print(f"  成功: {len(success)} / {len(results)}")
    if failed:
        print(f"  失败: {len(failed)}")
        for r in failed:
            print(f"    ✗ {r['file']}: {r['error']}")
    if had_nan:
        print(f"  含 NaN (已清洗): {len(had_nan)} 个文件")
    if had_inf:
        print(f"  含 Inf (已清洗): {len(had_inf)} 个文件")

    print(f"\n  输出目录:     {output_dir}")
    print(f"  总输出大小:   {total_size_mb:.1f} MB")
    print(f"  总耗时:       {elapsed:.1f}s ({elapsed/60:.1f}min)")

    if success:
        # 显示值域统计
        vmins = [r["vmin"] for r in success if r["vmin"] is not None]
        vmaxs = [r["vmax"] for r in success if r["vmax"] is not None]
        if vmins and vmaxs:
            print(f"\n  裁剪分位数统计:")
            print(f"    vmin 范围: [{min(vmins):.4f}, {max(vmins):.4f}]")
            print(f"    vmax 范围: [{min(vmaxs):.4f}, {max(vmaxs):.4f}]")

    print("=" * 70)


# ==================== 入口 ====================


def main():
    parser = argparse.ArgumentParser(
        description="高光谱图像数据清洗管线 — 4 关卡预处理",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # ICVL 数据 (.mat → .npy)
  python clean_data.py --dataset icvl --input_dir ./icvl_data/mat --output_dir ./cleaned/icvl

  # CAVE 逐场景文件夹
  python clean_data.py --dataset cave --input_dir ./cave_data --output_dir ./cleaned/cave

  # Tokyo Tech .mat
  python clean_data.py --dataset tokyotech --input_dir ./tokyotech --output_dir ./cleaned/tokyotech

  # 通用 .npy / .mat
  python clean_data.py --dataset generic --input_dir ./raw_data --output_dir ./cleaned/generic

  # 8 进程并行 + 自定义分位数
  python clean_data.py --dataset icvl --input_dir ./icvl_data/mat --output_dir ./cleaned/icvl \\
      --workers 8 --clip_low 0.5 --clip_high 99.5

  # 仅扫描，不处理
  python clean_data.py --dataset icvl --input_dir ./icvl_data/mat --output_dir ./cleaned/icvl --dry_run
        """,
    )

    parser.add_argument(
        "--dataset", type=str, required=True,
        choices=["icvl", "ntire", "cave", "tokyotech", "generic"],
        help="数据集类型",
    )
    parser.add_argument(
        "--input_dir", type=str, required=True,
        help="输入数据目录",
    )
    parser.add_argument(
        "--output_dir", type=str, required=True,
        help="输出 .npy 保存目录",
    )
    parser.add_argument(
        "--clip_low", type=float, default=0.1,
        help="下界百分位数 (默认: 0.1)",
    )
    parser.add_argument(
        "--clip_high", type=float, default=99.9,
        help="上界百分位数 (默认: 99.9)",
    )
    parser.add_argument(
        "--allow_negative", action="store_true",
        help="允许负值 (某些反射率数据可能有负值校正误差)",
    )
    parser.add_argument(
        "--workers", type=int, default=1,
        help="并行处理进程数 (默认: 1, 设为 CPU 核心数可加速)",
    )
    parser.add_argument(
        "--dry_run", action="store_true",
        help="仅扫描文件列表，不实际处理",
    )

    args = parser.parse_args()

    run_pipeline(
        input_dir=os.path.abspath(args.input_dir),
        output_dir=os.path.abspath(args.output_dir),
        dataset_type=args.dataset,
        clip_low=args.clip_low,
        clip_high=args.clip_high,
        allow_negative=args.allow_negative,
        workers=args.workers,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
