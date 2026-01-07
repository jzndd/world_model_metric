import sys
import os
from pathlib import Path
import argparse
import torch
import json
import numpy as np

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

from FVD.fvdcal import FVDCalculation
from FVD.fvdcal.video_preprocess import load_video


def collect_video_pairs(gt_root: Path, gen_root: Path, pattern: str = "step_*_seed_*_traj_*"):
    """
    基于 cal_lpips.py 的约定：
    - groundtruth: gt_root/step_{step}_seed_{seed}_traj_{traj}/video.mp4
    - generated:  gen_root/step_{step}_seed_{seed}_traj_{traj}/video.mp4
    
    Args:
        pattern: 目录匹配模式（支持 glob 通配符，例如 'step_0_seed_*_traj_*'）
    """
    gt_dirs = sorted(gt_root.glob(pattern))

    real_videos = []
    gen_videos = []

    for d in gt_dirs:
        gt_video = d / "video.mp4"
        gen_video = gen_root / d.name / "video.mp4"

        if not gt_video.is_file():
            print(f"警告: 找不到 GT 视频 {gt_video}，跳过")
            continue    
        if not gen_video.is_file():
            print(f"警告: 找不到生成视频 {gen_video}，跳过")
            continue

        real_videos.append(gt_video)
        gen_videos.append(gen_video)

    return real_videos, gen_videos


def calculate_fvd_with_T(
    real_videos,
    gen_videos,
    T: int,
    method: str = "videogpt",
    model_path: str = "FVD/model",
    device="cuda"
):
    """
    仅使用前 T 帧计算 FVD。
    """
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    fvd_calc = FVDCalculation(method=method, frame_sample_strategy="start")
    model = fvd_calc._load_model(model_path, device)

    real_tensors = []
    for video_path in real_videos:
        v = load_video(video_path, num_frames=T, sample=fvd_calc.frame_sample_strategy)  # [F, C, H, W]
        real_tensors.append(v)

    gen_tensors = []
    for video_path in gen_videos:
        v = load_video(video_path, num_frames=T, sample=fvd_calc.frame_sample_strategy)  # [F, C, H, W]
        gen_tensors.append(v)

    # 对齐两侧视频的帧数（以防不同视频长度不同）
    real_tensors_min = min(v.shape[0] for v in real_tensors)
    gen_tensors_min = min(v.shape[0] for v in gen_tensors)
    print(f"real_tensors_min {real_tensors_min}, gen_tensors_min{gen_tensors_min}")
    assert real_tensors_min == gen_tensors_min, "为啥子会不一样，一定有问题！！！"

    if T is not None:
        if gen_tensors_min < T:
            print(f"由于视频长度原因，用前 {gen_tensors_min} 帧计算，而不是设定的 {T} 帧")
    else:
        print(f"使用全部帧计算 FVD, 为 {gen_tensors_min} 帧")

    min_frames = gen_tensors_min

    real_stack = torch.stack([v[:min_frames] for v in real_tensors], dim=0)  # [N, T, C, H, W]
    gen_stack = torch.stack([v[:min_frames] for v in gen_tensors], dim=0)

    fvd = fvd_calc._compute_fvd_between_video(model, real_stack, gen_stack, device)
    return fvd.detach().cpu().numpy()


def main():
    """
    基于 cal_lpips.py 的数据路径，按一一对应的视频对计算 FVD。

    groundtruth videos:
        /mnt/mnt/public/jzn/workspace/WMPO/data_files/val_data/rlinf_libero/val_data_processed/
        每个视频: step_{step_num}_seed_{seed_num}_traj_{traj_num}/video.mp4

    generated videos:
        /mnt/mnt/public/jzn/workspace/WMPO/generate_opensora/epoch_1270000/
        每个视频: step_{step_num}_seed_{seed_num}_traj_{traj_num}/video.mp4
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gt_root",
        type=str,
        default="/mnt/mnt/public/jzn/workspace/WMPO/data_files/val_data/rlinf_libero/val_data_processed",
        help="groundtruth 根目录（包含 step_*_seed_*_traj_* 子目录）",
    )
    parser.add_argument(
        "--generated_videos_dir",
        type=str,
        default="/mnt/mnt/public/jzn/workspace/WMPO/generate_opensora/epoch_1270000",
        help="生成视频根目录（包含 step_*_seed_*_traj_* 子目录）",
    )
    parser.add_argument(
        "--T",
        type=int,
        default=None,
        help="只使用每条视频前 T 帧计算 FVD；若为 None 或 <=0 则使用全部帧",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="例如 'cuda' 或 'cpu'",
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
        help="日志名称，如果指定则会将结果保存到 results/fvd/${log_name}.json",
    )
    args = parser.parse_args()

    gt_root = Path(args.gt_root)
    gen_root = Path(args.generated_videos_dir)

    if not gt_root.is_dir():
        raise ValueError(f"groundtruth 根目录不存在: {gt_root}")
    if not gen_root.is_dir():
        raise ValueError(f"生成视频根目录不存在: {gen_root}")

    print(f"目录匹配模式: {args.pattern}")
    real_videos, gen_videos = collect_video_pairs(gt_root, gen_root, pattern=args.pattern)

    if not real_videos or not gen_videos:
        raise ValueError("未找到可用的视频对，请检查目录结构与文件是否存在。")
    if len(real_videos) != len(gen_videos):
        raise ValueError(f"警告: GT 与生成视频数量不一致, GT={len(real_videos)}, GEN={len(gen_videos)}，将按配对长度使用。")

    score_videogpt = calculate_fvd_with_T(
        real_videos, gen_videos, T=args.T, method="videogpt", model_path="FVD/model", device=args.device
    )
    print("FVD (videogpt) score:", score_videogpt)

    score_stylegan = calculate_fvd_with_T(
        real_videos, gen_videos, T=args.T, method="stylegan", model_path="FVD/model", device=args.device
    )

    print("FVD (stylegan) score:", score_stylegan)
    
    # 如果指定了 log_name，保存结果到 JSON
    # 注意：FVD 是对所有视频一起计算的，不是每个视频单独计算
    if args.log_name is not None:
        results_dir = Path("results/fvd")
        results_dir.mkdir(parents=True, exist_ok=True)
        json_path = results_dir / f"{args.log_name}.json"
        
        # 记录所有参与计算的视频名称
        video_names = [Path(v).parent.name for v in real_videos]
        
        result_data = {
            "per_video": {name: None for name in video_names},  # FVD 是整体计算的，所以每个视频的值设为 None
            "fvd_videogpt": float(score_videogpt),
            "fvd_stylegan": float(score_stylegan),
            "count": len(real_videos),
            "note": "FVD is calculated on all videos together, not per video"
        }
        
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(result_data, f, indent=2, ensure_ascii=False)
        
        print(f"结果已保存到: {json_path}")


if __name__ == "__main__":
    main()
