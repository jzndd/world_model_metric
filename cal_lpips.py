import os
import glob
import argparse
import json
from pathlib import Path

import lpips
import numpy as np
import torch
from tqdm import tqdm
import imageio.v2 as imageio


spatial = True  # Return a spatial map of perceptual distance.

# Linearly calibrated models (LPIPS)
loss_fn = lpips.LPIPS(net="alex", spatial=spatial)  # Can also set net = 'squeeze' or 'vgg'
# loss_fn = lpips.LPIPS(net='alex', spatial=spatial, lpips=False) # Can also set net = 'squeeze' or 'vgg'


def trans(x: torch.Tensor) -> torch.Tensor:
    """
    输入: [B, T, C, H, W]，数值范围 [0,1]
    输出: 数值范围 [-1,1]，若为灰度则复制到 3 通道。
    """
    # if greyscale images add channel
    if x.shape[-3] == 1:
        x = x.repeat(1, 1, 3, 1, 1)

    # value range [0, 1] -> [-1, 1]
    x = x * 2 - 1

    return x


def calculate_lpips(videos1: torch.Tensor, videos2: torch.Tensor, device: torch.device):
    """
    videos1, videos2: [B, T, C, H, W]，值域 [0,1]
    返回: 一个包含 time-step 平均值和方差的 dict
    """
    print("calculate_lpips...")

    assert videos1.shape == videos2.shape

    # support grayscale input, if grayscale -> channel*3
    # value range [0, 1] -> [-1, 1]
    videos1 = trans(videos1)
    videos2 = trans(videos2)

    lpips_results = []

    for video_num in tqdm(range(videos1.shape[0]), desc="LPIPS per video"):
        # video [T, C, H, W]
        video1 = videos1[video_num]
        video2 = videos2[video_num]

        lpips_results_of_a_video = []
        for clip_timestamp in range(len(video1)):
            # img [C, H, W] tensor
            img1 = video1[clip_timestamp].unsqueeze(0).to(device)
            img2 = video2[clip_timestamp].unsqueeze(0).to(device)

            loss_fn.to(device)

            # calculate lpips of a frame
            lpips_results_of_a_video.append(
                loss_fn.forward(img1, img2).mean().detach().cpu().tolist()
            )
        lpips_results.append(lpips_results_of_a_video)

    lpips_results = np.array(lpips_results)

    lpips_mean = {}
    lpips_std = {}

    # 假设所有视频长度一致
    for clip_timestamp in range(lpips_results.shape[1]):
        lpips_mean[clip_timestamp] = float(np.mean(lpips_results[:, clip_timestamp]))
        lpips_std[clip_timestamp] = float(np.std(lpips_results[:, clip_timestamp]))

    result = {
        "value": lpips_mean,
        "value_std": lpips_std,
        "video_setting": videos1.shape[1:],  # [T, C, H, W]
        "video_setting_name": "time, channel, height, width",
    }

    return result


def load_gt_video(npy_path: str) -> torch.Tensor:
    """
    read rgb.npy, return [T, C, H, W]、float32、[0,1]
    """
    arr = np.load(npy_path)  # 期望形状为 (T, 3, 256, 256)
    arr = arr.astype(np.float32)
    if arr.max() > 1.0:
        arr /= 255.0
    return torch.from_numpy(arr)  # [T, C, H, W]


def load_gen_video(mp4_path: str) -> torch.Tensor:
    """
    read from mp4, return [T, C, H, W]、float32、[0,1]
    """
    reader = imageio.get_reader(mp4_path, format="ffmpeg")
    frames = []
    for frame in reader:
        # frame: [H, W, 3], uint8 or float
        frame = frame.astype(np.float32)
        if frame.max() > 1.0:
            frame /= 255.0
        frame = np.transpose(frame, (2, 0, 1))  # -> [C, H, W]
        frames.append(frame)
    reader.close()

    if len(frames) == 0:
        raise ValueError(f"No frames found in video: {mp4_path}")

    arr = np.stack(frames, axis=0)  # [T, C, H, W]
    return torch.from_numpy(arr)


def main():
    """
    遍历 groundtruth 与生成视频，计算每个视频的 LPIPS，然后取均值作为最终评估值。

    groundtruth:
        /mnt/mnt/public/jzn/workspace/WMPO/data_files/val_data/rlinf_libero/val_data_processed/
        每个视频目录: step_{step_num}_seed_{seed_num}_traj_{traj_num}/rgb.npy

    生成视频:
        /mnt/mnt/public/jzn/workspace/WMPO/generate_opensora/epoch_1270000/
        文件名: step_{step_num}_seed_{seed_num}_traj_{traj_num}video.mp4
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gt_root",
        type=str,
        default="/mnt/mnt/public/jzn/workspace/WMPO/data_files/val_data/rlinf_libero/val_data_processed",
        help="groundtruth 根目录（包含 step_*_seed_*_traj_* 子目录，每个子目录下有 rgb.npy）",
    )
    parser.add_argument(
        "--generated_videos_dir",
        type=str,
        default="/mnt/mnt/public/jzn/workspace/WMPO/generate_opensora/epoch_1270000/",
        help="生成视频根目录（包含 step_*_seed_*_traj_* 子目录，每个子目录下有 video.mp4）",
    )
    parser.add_argument(
        "--T",
        type=int,
        default=None,
        help="只使用每条轨迹前 T 帧进行 LPIPS 计算；若为 None 或 <=0 则使用全部帧",
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="step_*_seed_*_traj_*",
        help="目录匹配模式，用于筛选要处理的轨迹目录（支持 glob 通配符，例如 'step_0_seed_*_traj_*'）",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="计算设备，例如 'cuda', 'cpu', 'cuda:0' 等。若未指定则自动检测（优先使用 cuda）",
    )
    parser.add_argument(
        "--log_name",
        type=str,
        default=None,
        help="日志名称，如果指定则会将结果保存到 results/lpips/${log_name}.json",
    )
    args = parser.parse_args()

    gt_root = args.gt_root
    gen_root = args.generated_videos_dir
    max_T = args.T
    pattern_str = args.pattern

    if args.device is not None:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    print(f"目录匹配模式: {pattern_str}")

    # 查找 groundtruth 目录：使用用户指定的匹配模式
    pattern = os.path.join(gt_root, pattern_str)
    gt_dirs = sorted(glob.glob(pattern))

    if not gt_dirs:
        print(f"未在 {gt_root} 下找到任何匹配模式 '{pattern_str}' 的目录")
        return

    lpips_list = []
    lpips_dict = {}  # 存储每个视频的 LPIPS 值

    for gt_dir in tqdm(gt_dirs, desc="Processing video pairs"):
        rgb_path = os.path.join(gt_dir, "rgb.npy")
        if not os.path.isfile(rgb_path):
            print(f"警告: 未找到 rgb.npy, 跳过 {gt_dir}")
            continue

        base_name = os.path.basename(gt_dir)  # step_{step}_seed_{seed}_traj_{traj}
        mp4_name =  "video.mp4"
        mp4_path = os.path.join(gen_root, base_name, mp4_name)

        if not os.path.isfile(mp4_path):
            print(f"警告: 未找到生成视频 {mp4_path}, 跳过")
            continue

        try:
            gt_video = load_gt_video(rgb_path)  # [T, C, H, W]
            gen_video = load_gen_video(mp4_path)  # [T, C, H, W]
        except Exception as e:
            print(f"读取失败, 跳过 {base_name}: {e}")
            continue

        # 对齐长度，取最短长度（groundtruth 给的是 512 帧，这里做一下保险）
        T = min(gt_video.shape[0], gen_video.shape[0])
        if max_T is not None and max_T > 0:
            T = min(T, max_T)
        if T == 0:
            print(f"警告: 视频长度为 0, 跳过 {base_name}")
            continue

        gt_video = gt_video[:T]
        gen_video = gen_video[:T]

        # 组装成 [B, T, C, H, W]
        videos1 = gt_video.unsqueeze(0)
        videos2 = gen_video.unsqueeze(0)

        result = calculate_lpips(videos1, videos2, device)

        # result["value"] 是按时间步的 dict，取其均值作为该视频的 LPIPS
        values = list(result["value"].values())
        lpips_value = float(np.mean(values))
        lpips_list.append(lpips_value)
        lpips_dict[base_name] = lpips_value

    if not lpips_list:
        print("未成功计算到任何 LPIPS 值。")
        return

    lpips_array = np.array(lpips_list, dtype=np.float32)
    lpips_mean = float(lpips_array.mean())
    lpips_std = float(lpips_array.std())

    print("======================================")
    print(f"共有 {len(lpips_list)} 个视频对参与评估")
    print(f"每个视频的 LPIPS 列表: {lpips_list}")
    print(f"LPIPS 均值 (最终评估值): {lpips_mean}")
    print(f"LPIPS 标准差: {lpips_std}")
    
    # 如果指定了 log_name，保存结果到 JSON
    if args.log_name is not None:
        results_dir = Path("results/lpips")
        results_dir.mkdir(parents=True, exist_ok=True)
        json_path = results_dir / f"{args.log_name}.json"
        
        result_data = {
            "per_video": lpips_dict,
            "mean": lpips_mean,
            "std": lpips_std,
            "count": len(lpips_list)
        }
        
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(result_data, f, indent=2, ensure_ascii=False)
        
        print(f"结果已保存到: {json_path}")


if __name__ == "__main__":
    main()


