"""
test.py — DPP 推理与评估
=========================
用法:
    # 基本推理
    python code/test.py --checkpoint experiments/checkpoints/best_model.pth

    # 指定数据目录
    python code/test.py --checkpoint best_model.pth --data_dir data/cleaned/icvl

    # 生成热力图
    python code/test.py --checkpoint best_model.pth --visualize --output_dir results/

功能:
    1. 加载 checkpoint, 对测试数据推理
    2. 输出全局质量分数
    3. 生成双轨诊断热力图 (空间 + 光谱)
    4. 支持滑动窗口整图推理 (大于 patch_size 的图像)
"""

import argparse
import os
import sys
import glob
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.dpp_model import DPPModel
from utils.visualization import render_heatmaps, plot_band_diagnosis


def sliding_window_inference(
    model: DPPModel,
    image: np.ndarray,
    wavelengths: torch.Tensor,
    patch_size: int = 64,
    stride: int = 32,
    device: torch.device = torch.device("cpu"),
) -> dict:
    """滑动窗口推理 (支持任意大小图像)。

    Args:
        model: DPP 模型
        image: [C, H, W] numpy float32
        wavelengths: [C] tensor
        patch_size: 窗口大小
        stride: 步长 (< patch_size 时有重叠)
        device: 设备

    Returns:
        dict: spatial_heatmap, spectral_heatmap, global_score
    """
    C, H, W = image.shape
    model.eval()

    # 输出累加器
    spatial_sum = np.zeros((H, W), dtype=np.float64)
    spectral_sum = np.zeros((H, W), dtype=np.float64)
    count = np.zeros((H, W), dtype=np.float64)

    with torch.no_grad():
        for r in range(0, H - patch_size + 1, stride):
            for c in range(0, W - patch_size + 1, stride):
                # 裁剪 patch
                patch = image[:, r:r + patch_size, c:c + patch_size]
                patch_t = torch.from_numpy(patch).unsqueeze(0).to(device)  # [1, C, ps, ps]

                # 推理
                out = model(patch_t, wavelengths.to(device))

                # 累加
                sp_map = out["spatial_heatmap"][0].cpu().numpy()   # [ps, ps]
                spec_map = out["spectral_heatmap"][0].cpu().numpy()

                spatial_sum[r:r + patch_size, c:c + patch_size] += sp_map
                spectral_sum[r:r + patch_size, c:c + patch_size] += spec_map
                count[r:r + patch_size, c:c + patch_size] += 1

    # 平均 (避免重叠区域过高)
    count = np.maximum(count, 1)
    spatial_map = (spatial_sum / count).astype(np.float32)
    spectral_map = (spectral_sum / count).astype(np.float32)

    global_score = float(spatial_map.mean() + spectral_map.mean())

    return {
        "spatial_heatmap": spatial_map,
        "spectral_heatmap": spectral_map,
        "global_score": global_score,
    }


def evaluate(
    checkpoint_path: str,
    data_dir: str,
    output_dir: str,
    device: torch.device,
    visualize: bool = True,
    patch_size: int = 64,
    max_images: int = None,
) -> None:
    """主评估函数。"""
    print("=" * 65)
    print("DPP (Dense Physical Prompting) — 推理与评估")
    print("=" * 65)

    # ===== 加载模型 =====
    print(f"\n[1/3] 加载模型: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    config = ckpt.get("config", {})
    model = DPPModel.from_config(config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"  Epoch: {ckpt.get('epoch', '?')}, Val Loss: {ckpt.get('val_loss', '?')}")

    # ===== 加载测试数据 =====
    print(f"\n[2/3] 加载测试数据: {data_dir}")
    npy_files = sorted(glob.glob(os.path.join(data_dir, "*.npy")))
    npy_files = [f for f in npy_files if "wavelengths" not in os.path.basename(f)]

    if max_images is not None:
        npy_files = npy_files[:max_images]

    # 波长
    wav_path = os.path.join(data_dir, "wavelengths.npy")
    if os.path.exists(wav_path):
        wav = torch.from_numpy(np.load(wav_path).astype(np.float32))
    else:
        # 自动检测波段数
        if len(npy_files) > 0:
            n_bands = np.load(npy_files[0]).shape[0]
        else:
            n_bands = 31
        wav = torch.linspace(400, 1000, n_bands)
        print(f"  [WARN] 未找到 wavelengths.npy, 自动生成 {n_bands} 个等间距波长 (400-1000nm)")

    print(f"  图像数: {len(npy_files)}, 波段数: {len(wav)}")

    # ===== 推理 =====
    print(f"\n[3/3] 推理中...")
    os.makedirs(output_dir, exist_ok=True)

    all_scores = []
    for i, fpath in enumerate(npy_files):
        name = os.path.splitext(os.path.basename(fpath))[0]
        img = np.load(fpath).astype(np.float32)  # [C, H, W]

        result = sliding_window_inference(
            model, img, wav,
            patch_size=patch_size,
            stride=patch_size // 2,
            device=device,
        )

        score = result["global_score"]
        all_scores.append(score)
        print(f"  [{i + 1}/{len(npy_files)}] {name}: score={score:.4f}")

        # 可视化
        if visualize:
            vis_path = os.path.join(output_dir, f"{name}_heatmap.png")
            render_heatmaps(
                result["spatial_heatmap"],
                result["spectral_heatmap"],
                save_path=vis_path,
                title=f"{name} | Score={score:.4f}",
            )

            # 逐波段诊断
            band_path = os.path.join(output_dir, f"{name}_bands.png")
            plot_band_diagnosis(
                img,
                result["spatial_heatmap"],
                result["spectral_heatmap"],
                save_path=band_path,
            )

    # ===== 汇总 =====
    scores = np.array(all_scores)
    print(f"\n{'=' * 65}")
    print(f"评估完成!")
    print(f"  图像数:    {len(scores)}")
    print(f"  平均分数:  {scores.mean():.4f}")
    print(f"  标准差:    {scores.std():.4f}")
    print(f"  最高分:    {scores.max():.4f} (退化最严重)")
    print(f"  最低分:    {scores.min():.4f} (质量最好)")
    print(f"  结果保存:  {output_dir}/")
    print(f"{'=' * 65}")

    # 保存分数
    np.save(os.path.join(output_dir, "scores.npy"), scores)


# ==================== CLI ====================

def main():
    parser = argparse.ArgumentParser(description="DPP 推理与评估")
    parser.add_argument("--checkpoint", type=str, required=True, help="模型 checkpoint 路径")
    parser.add_argument("--data_dir", type=str, default="../data/cleaned/icvl", help="测试数据目录")
    parser.add_argument("--output_dir", type=str, default="./results", help="输出目录")
    parser.add_argument("--gpu", type=int, default=0, help="GPU 编号 (-1=CPU)")
    parser.add_argument("--patch_size", type=int, default=64)
    parser.add_argument("--visualize", action="store_true", help="生成热力图可视化")
    parser.add_argument("--max_images", type=int, default=None, help="最大评估图像数")
    args = parser.parse_args()

    if args.gpu >= 0 and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
    else:
        device = torch.device("cpu")

    evaluate(
        checkpoint_path=args.checkpoint,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        device=device,
        visualize=args.visualize,
        patch_size=args.patch_size,
        max_images=args.max_images,
    )


if __name__ == "__main__":
    main()
