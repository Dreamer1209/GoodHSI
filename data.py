"""
ICVL Hyperspectral Image Dataset Downloader
============================================
Dataset: https://huggingface.co/datasets/danaroth/icvl

ICVL 高光谱图像数据集，包含约 200 张高光谱图像。
数据集包含三种类型的文件：
  - mat/  : MATLAB .mat 文件 (降采样到 31 个光谱通道, 400-700nm, 10nm 间隔)
  - hdr/  : ENVI 头文件 (.hdr)
  - assets/: 缩略图预览 (.jpg)

用法:
    python data.py                          # 默认下载 mat 文件到 ./icvl_data/
    python data.py --subset mat             # 只下载 mat 文件
    python data.py --subset hdr             # 只下载 hdr 文件
    python data.py --subset assets          # 只下载预览图
    python data.py --subset all             # 下载全部文件
    python data.py --save_dir /path/to/dir  # 指定保存目录
    python data.py --use_hf_hub             # 使用 huggingface_hub 库下载（推荐大文件）
"""

import os
import argparse
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

# ======================= 配置 =======================
DATASET_REPO = "danaroth/icvl"
HF_API_URL = f"https://huggingface.co/api/datasets/{DATASET_REPO}"
HF_FILE_URL = f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/main"


def get_file_list_from_api():
    """从 HuggingFace API 获取数据集文件列表"""
    import urllib.request

    print("正在从 HuggingFace API 获取文件列表...")
    req = urllib.request.Request(HF_API_URL)
    with urllib.request.urlopen(req) as response:
        data = json.loads(response.read().decode("utf-8"))

    files = [s["rfilename"] for s in data.get("siblings", [])]
    print(f"共找到 {len(files)} 个文件")
    return files


def filter_files(file_list, subset="mat"):
    """
    根据 subset 过滤文件列表
    Args:
        file_list: 文件名列表
        subset: 'mat', 'hdr', 'assets', 'all'
    """
    if subset == "all":
        # 排除 README 和 .gitattributes
        return [f for f in file_list if not f.startswith(".") and f != "README.md"]

    prefix_map = {
        "mat": "mat/",
        "hdr": "hdr/",
        "assets": "assets/",
    }

    prefix = prefix_map.get(subset)
    if prefix is None:
        raise ValueError(f"未知的 subset: {subset}，可选: mat, hdr, assets, all")

    filtered = [f for f in file_list if f.startswith(prefix)]
    print(f"筛选出 {len(filtered)} 个 {subset} 文件")
    return filtered


# ==================== 方式一：urllib 下载 ====================
def download_file_urllib(filename, save_dir, overwrite=False):
    """使用 urllib 下载单个文件"""
    import urllib.request

    url = f"{HF_FILE_URL}/{filename}"
    save_path = os.path.join(save_dir, filename)

    # 如果文件已存在且不覆盖，跳过
    if os.path.exists(save_path) and not overwrite:
        return f"[跳过] {filename} (已存在)"

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    try:
        urllib.request.urlretrieve(url, save_path)
        file_size = os.path.getsize(save_path)
        size_str = format_size(file_size)
        return f"[完成] {filename} ({size_str})"
    except Exception as e:
        return f"[失败] {filename}: {e}"


def download_with_urllib(file_list, save_dir, max_workers=4, overwrite=False):
    """使用 urllib 多线程下载"""
    print(f"\n使用 urllib 下载 {len(file_list)} 个文件到 {save_dir}")
    print(f"并发线程数: {max_workers}\n")

    completed = 0
    total = len(file_list)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(download_file_urllib, f, save_dir, overwrite): f
            for f in file_list
        }

        for future in as_completed(futures):
            completed += 1
            result = future.result()
            print(f"[{completed}/{total}] {result}")

    print(f"\n下载完成! 文件保存在: {save_dir}")


# ==================== 方式二：huggingface_hub 下载 ====================
def download_with_hf_hub(file_list, save_dir):
    """
    使用 huggingface_hub 库下载（推荐，支持断点续传、大文件）
    需要安装: pip install huggingface_hub
    """
    try:
        from huggingface_hub import hf_hub_download, snapshot_download
    except ImportError:
        print("未安装 huggingface_hub，正在安装...")
        os.system("pip install huggingface_hub")
        from huggingface_hub import hf_hub_download, snapshot_download

    print(f"\n使用 huggingface_hub 下载 {len(file_list)} 个文件到 {save_dir}")

    for i, filename in enumerate(file_list, 1):
        print(f"[{i}/{len(file_list)}] 正在下载: {filename}")
        try:
            hf_hub_download(
                repo_id=DATASET_REPO,
                filename=filename,
                repo_type="dataset",
                local_dir=save_dir,
                local_dir_use_symlinks=False,
            )
            print(f"  ✓ 完成")
        except Exception as e:
            print(f"  ✗ 失败: {e}")

    print(f"\n下载完成! 文件保存在: {save_dir}")


def download_snapshot_hf_hub(save_dir, subset="mat", force_download=False):
    """
    使用 huggingface_hub snapshot_download 批量下载整个子集
    这是最高效的方式，支持断点续传
    """
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("未安装 huggingface_hub，正在安装...")
        os.system("pip install huggingface_hub")
        from huggingface_hub import snapshot_download

    allow_patterns = None
    if subset != "all":
        pattern_map = {
            "mat": "mat/*",
            "hdr": "hdr/*",
            "assets": "assets/*",
        }
        allow_patterns = [pattern_map[subset]]

    print(f"\n使用 snapshot_download 下载 {subset} 子集到 {save_dir}")
    if force_download:
        print("已启用 force_download，将重新下载损坏/不完整的文件")
    print("支持断点续传，如果中断可以重新运行继续下载\n")

    snapshot_download(
        repo_id=DATASET_REPO,
        repo_type="dataset",
        local_dir=save_dir,
        local_dir_use_symlinks=False,
        allow_patterns=allow_patterns,
        ignore_patterns=["README.md", ".gitattributes"],
        force_download=force_download,
    )

    print(f"\n下载完成! 文件保存在: {save_dir}")


# ==================== 方式三：datasets 库加载 ====================
def load_with_datasets_lib(save_dir=None):
    """
    使用 HuggingFace datasets 库直接加载数据集
    需要安装: pip install datasets
    注意: 此方式加载的是 imagefolder 格式的预览图，不是原始 mat/hdr 文件
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("未安装 datasets 库，正在安装...")
        os.system("pip install datasets")
        from datasets import load_dataset

    print("正在使用 datasets 库加载 ICVL 数据集...")
    kwargs = {}
    if save_dir:
        kwargs["cache_dir"] = save_dir

    dataset = load_dataset(DATASET_REPO, **kwargs)
    print(f"加载完成! 数据集信息:")
    print(dataset)
    return dataset


# ==================== 工具函数 ====================
def format_size(size_bytes):
    """格式化文件大小"""
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if size_bytes < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.2f} PB"


def print_dataset_info():
    """打印数据集信息"""
    print("=" * 60)
    print("ICVL 高光谱图像数据集")
    print("=" * 60)
    print(f"来源: https://huggingface.co/datasets/{DATASET_REPO}")
    print(f"原始来源: https://icvl.cs.bgu.ac.il/")
    print()
    print("数据集包含约 200 张高光谱图像:")
    print("  - 原始分辨率: 1392 × 1300, 519 光谱波段 (400-1000nm)")
    print("  - mat 文件: 降采样到 31 光谱通道 (400-700nm, 10nm 间隔)")
    print("  - hdr 文件: ENVI 格式头文件")
    print("  - assets: 缩略图预览 (200x215 jpg)")
    print()
    print(f"总存储大小: ~35 GB")
    print("=" * 60)


# ==================== 主程序 ====================
def main():
    parser = argparse.ArgumentParser(
        description="ICVL 高光谱图像数据集下载工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python data.py                                # 使用 snapshot_download 下载 mat 文件
  python data.py --subset hdr                   # 下载 hdr 文件
  python data.py --subset all                   # 下载所有文件
  python data.py --save_dir /data/icvl          # 指定保存目录
  python data.py --method urllib --workers 8     # 使用 urllib 多线程下载
  python data.py --method datasets              # 使用 datasets 库加载
        """,
    )

    parser.add_argument(
        "--subset",
        type=str,
        default="all",
        choices=["mat", "hdr", "assets", "all"],
        help="要下载的数据子集 (默认: mat)",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default="./icvl_data",
        help="保存目录 (默认: ./icvl_data)",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="hf_hub",
        choices=["urllib", "hf_hub", "datasets"],
        help="下载方式: urllib (多线程), hf_hub (推荐,支持断点续传), datasets (加载为Dataset对象) (默认: hf_hub)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="urllib 方式的并发下载线程数 (默认: 4)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="覆盖已存在的文件",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="强制重新下载 (用于修复损坏/不完整的文件)",
    )
    parser.add_argument(
        "--info",
        action="store_true",
        help="仅打印数据集信息",
    )
    parser.add_argument(
        "--list_files",
        action="store_true",
        help="列出数据集中的所有文件",
    )

    args = parser.parse_args()

    # 打印数据集信息
    print_dataset_info()

    if args.info:
        return

    if args.list_files:
        files = get_file_list_from_api()
        for f in files:
            print(f"  {f}")
        return

    # 创建保存目录
    save_dir = os.path.abspath(args.save_dir)
    os.makedirs(save_dir, exist_ok=True)

    if args.method == "datasets":
        # 使用 datasets 库加载
        load_with_datasets_lib(save_dir)

    elif args.method == "hf_hub":
        # 使用 huggingface_hub snapshot_download (推荐)
        download_snapshot_hf_hub(save_dir, subset=args.subset, force_download=args.force)

    elif args.method == "urllib":
        # 使用 urllib 多线程下载
        file_list = get_file_list_from_api()
        file_list = filter_files(file_list, subset=args.subset)
        download_with_urllib(
            file_list, save_dir, max_workers=args.workers, overwrite=args.overwrite
        )


if __name__ == "__main__":
    main()
