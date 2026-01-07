from pytorch_fid import fid_score
import argparse
import os
from pathlib import Path
import tempfile
import shutil
import json
import numpy as np


def collect_image_pairs(gt_root: Path, gen_root: Path, pattern: str = "step_*_seed_*_traj_*"):
    """
    仿照 cal_fvd.py 的配对方式：

    groundtruth images:
        gt_root/step_{step}_seed_{seed}_traj_{traj}/images/frame_0000.png ...

    generated images:
        gen_root/step_{step}_seed_{seed}_traj_{traj}/images/frame_0000.png ...
    
    Args:
        pattern: 目录匹配模式（支持 glob 通配符，例如 'step_0_seed_*_traj_*'）
    """
    # 只取同时在 GT 与生成目录存在的匹配模式的目录
    gt_dirs = sorted([p for p in gt_root.glob(pattern) if p.is_dir()])

    real_image_dirs = []
    gen_image_dirs = []

    for d in gt_dirs:
        gt_images_dir = d / "images"
        gen_images_dir = gen_root / d.name / "images"

        if not gt_images_dir.is_dir():
            print(f"警告: 找不到 GT images 目录 {gt_images_dir}，跳过")
            continue
        if not gen_images_dir.is_dir():
            print(f"警告: 找不到生成 images 目录 {gen_images_dir}，跳过")
            continue

        # 简单检查是否存在 png
        gt_pngs = sorted(list(gt_images_dir.glob("*.png")))
        gen_pngs = sorted(list(gen_images_dir.glob("*.png")))
        if not gt_pngs:
            print(f"警告: GT 目录中没有 png 文件: {gt_images_dir}，跳过")
            continue
        if not gen_pngs:
            print(f"警告: 生成目录中没有 png 文件: {gen_images_dir}，跳过")
            continue

        real_image_dirs.append(gt_images_dir)
        gen_image_dirs.append(gen_images_dir)

    return real_image_dirs, gen_image_dirs


def fid_calculation(real_path, generated_path, batch_size=8, device="cuda", dims=2048):
    """
    对单个轨迹（两个文件夹）计算 FID。
    """
    fid_value = fid_score.calculate_fid_given_paths(
        [str(real_path), str(generated_path)],
        batch_size,
        device,
        dims,
    )
    return fid_value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gt_root",
        type=str,
        default="/mnt/mnt/public/jzn/workspace/WMPO/data_files/val_data/rlinf_libero/val_data_processed",
        help="GT 根目录（包含 step_*_seed_*_traj_* 子目录，每个子目录下有 images/）",
    )
    parser.add_argument(
        "--generated_videos_dir",
        type=str,
        default="/mnt/mnt/public/jzn/workspace/WMPO/generate_opensora/epoch_1270000",
        help="生成根目录（包含 step_*_seed_*_traj_* 子目录，每个子目录下有 images/）",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="FID 计算的 batch size（传给 pytorch_fid）",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="计算设备，传给 pytorch_fid，例如 'cuda' 或 'cpu'",
    )
    parser.add_argument(
        "--dims",
        type=int,
        default=2048,
        help="FID 特征维度（pytorch_fid 的 dims 参数，默认 2048）",
    )
    parser.add_argument(
        "--T",
        type=int,
        default=None,
        help="只使用每条轨迹前 T 帧的图像计算 FID；若为 None 或 <=0 则使用全部帧",
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="step_*_seed_*_traj_*",
        help="目录匹配模式，用于筛选要处理的轨迹目录（支持 glob 通配符，例如 'step_0_seed_*_traj_*'）",
    )
    parser.add_argument(
        "--log_name",
        type=str,
        default=None,
        help="日志名称，如果指定则会将结果保存到 results/fid/${log_name}.json",
    )

    args = parser.parse_args()

    gt_root = Path(args.gt_root)
    gen_root = Path(args.generated_videos_dir)

    if not gt_root.is_dir():
        raise ValueError(f"GT 根目录不存在: {gt_root}")
    if not gen_root.is_dir():
        raise ValueError(f"生成根目录不存在: {gen_root}")

    print(f"目录匹配模式: {args.pattern}")
    real_dirs, gen_dirs = collect_image_pairs(gt_root, gen_root, pattern=args.pattern)

    if not real_dirs or not gen_dirs:
        raise ValueError("未找到可用的图像轨迹对，请检查目录结构与文件是否存在。")
    if len(real_dirs) != len(gen_dirs):
        print(f"警告: GT 与生成轨迹数量不一致, GT={len(real_dirs)}, GEN={len(gen_dirs)}，将按配对长度使用。")
        n = min(len(real_dirs), len(gen_dirs))
        real_dirs = real_dirs[:n]
        gen_dirs = gen_dirs[:n]

    fid_values = []
    fid_dict = {}  # 存储每个轨迹的 FID 值
    
    for real_dir, gen_dir in zip(real_dirs, gen_dirs):
        if args.T is not None and args.T > 0:
            # 仅使用前 T 帧：通过临时目录 + 符号链接方式传给 pytorch_fid
            real_pngs = sorted(real_dir.glob("frame_*.png"))
            gen_pngs = sorted(gen_dir.glob("frame_*.png"))

            if not real_pngs or not gen_pngs:
                print(f"警告: {real_dir} 或 {gen_dir} 中没有 frame_*.png，跳过该轨迹")
                continue

            T_eff = min(args.T, len(real_pngs), len(gen_pngs))
            if T_eff == 0:
                print(f"警告: 有效帧数为 0，跳过 {real_dir.parent.name}")
                continue

            real_sel = real_pngs[:T_eff]
            gen_sel = gen_pngs[:T_eff]

            with tempfile.TemporaryDirectory() as tmp_real_dir, tempfile.TemporaryDirectory() as tmp_gen_dir:
                tmp_real_path = Path(tmp_real_dir)
                tmp_gen_path = Path(tmp_gen_dir)

                for src in real_sel:
                    dst = tmp_real_path / src.name
                    try:
                        os.symlink(src, dst)
                    except OSError:
                        shutil.copy2(src, dst)

                for src in gen_sel:
                    dst = tmp_gen_path / src.name
                    try:
                        os.symlink(src, dst)
                    except OSError:
                        shutil.copy2(src, dst)

                fid_value = fid_calculation(
                    tmp_real_path,
                    tmp_gen_path,
                    batch_size=args.batch_size,
                    device=args.device,
                    dims=args.dims,
                )
        else:
            fid_value = fid_calculation(
                real_dir,
                gen_dir,
                batch_size=args.batch_size,
                device=args.device,
                dims=args.dims,
            )

        fid_values.append(fid_value)
        traj_name = real_dir.parent.name  # 获取 step_{step}_seed_{seed}_traj_{traj} 目录名
        fid_dict[traj_name] = float(fid_value)
        print(f"FID value for {traj_name}:", fid_value)

    avg_fid = sum(fid_values) / len(fid_values)
    std_fid = float(np.std(fid_values)) if len(fid_values) > 1 else 0.0
    
    print("======================================")
    print("轨迹数:", len(fid_values))
    print("Average FID:", avg_fid)
    print("Std FID:", std_fid)
    
    # 如果指定了 log_name，保存结果到 JSON
    if args.log_name is not None:
        results_dir = Path("results/fid")
        results_dir.mkdir(parents=True, exist_ok=True)
        json_path = results_dir / f"{args.log_name}.json"
        
        result_data = {
            "per_video": fid_dict,
            "mean": float(avg_fid),
            "std": std_fid,
            "count": len(fid_values)
        }
        
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(result_data, f, indent=2, ensure_ascii=False)
        
        print(f"结果已保存到: {json_path}")
