import sys
import os
import glob
import argparse
import json
from pathlib import Path

import sys
sys.path.append(".")

import numpy as np
import torch
from tqdm import tqdm
import imageio.v2 as imageio

from flolpips.flolpips import FloLPIPS
from flolpips.pwcnet import Network as PWCNet

loss_fn = None
flownet = None


def trans(x: torch.Tensor) -> torch.Tensor:
    """
    输入: [B, T, C, H, W]，数值范围 [0,1]
    输出: 数值范围 [0,1]（FloLPIPS 使用 [0,1] 范围）
    """
    # FloLPIPS 期望输入在 [0,1] 范围，所以这里不需要转换
    return x


def calculate_flolpips(videos1: torch.Tensor, videos2: torch.Tensor, device: torch.device):
    """
    videos1, videos2: [B, T, C, H, W]，值域 [0,1]
    返回: 一个包含 time-step 平均值和方差的 dict
    """
    global loss_fn, flownet

    print("calculate_flolpips...")
    
    # 设置当前 CUDA 设备（如果使用 CUDA）
    # 必须在模型初始化之前设置，确保模型在正确的设备上创建
    if device.type == 'cuda':
        torch.cuda.set_device(device.index if device.index is not None else 0)
    
    # 确保模型在正确的设备上初始化
    # 如果模型未初始化或设备不匹配，完全重新初始化（而不是移动）
    # 这样可以避免模型内部缓存或缓冲区没有正确移动的问题
    need_reinit_loss_fn = False
    if loss_fn is None:
        need_reinit_loss_fn = True
    else:
        # 检查当前设备是否匹配
        try:
            current_device = next(loss_fn.parameters()).device
            if current_device != device:
                need_reinit_loss_fn = True
                # 清理旧模型，释放内存
                del loss_fn
                torch.cuda.empty_cache() if device.type == 'cuda' else None
        except StopIteration:
            need_reinit_loss_fn = True
    
    if need_reinit_loss_fn:
        # 完全重新初始化模型，确保所有参数和缓存都在正确设备上
        # 在正确的设备上下文中初始化
        with torch.cuda.device(device) if device.type == 'cuda' else torch.no_grad():
            loss_fn = FloLPIPS(net="alex", version="0.1").eval().requires_grad_(False).to(device)
    
    need_reinit_flownet = False
    if flownet is None:
        need_reinit_flownet = True
    else:
        # 检查当前设备是否匹配
        try:
            current_device = next(flownet.parameters()).device
            if current_device != device:
                need_reinit_flownet = True
                # 清理旧模型，释放内存
                del flownet
                torch.cuda.empty_cache() if device.type == 'cuda' else None
        except StopIteration:
            need_reinit_flownet = True
    
    if need_reinit_flownet:
        # 完全重新初始化模型，确保所有参数和缓存都在正确设备上
        # 在正确的设备上下文中初始化
        with torch.cuda.device(device) if device.type == 'cuda' else torch.no_grad():
            flownet = PWCNet().eval().requires_grad_(False).to(device)
    
    # 验证模型确实在正确设备上（调试用）
    if loss_fn is not None:
        try:
            loss_fn_device = next(loss_fn.parameters()).device
            if loss_fn_device != device:
                raise RuntimeError(f"loss_fn 设备不匹配: 期望 {device}, 实际 {loss_fn_device}")
        except StopIteration:
            pass
    
    if flownet is not None:
        try:
            flownet_device = next(flownet.parameters()).device
            if flownet_device != device:
                raise RuntimeError(f"flownet 设备不匹配: 期望 {device}, 实际 {flownet_device}")
        except StopIteration:
            pass

    assert videos1.shape == videos2.shape, f"视频形状不一致: {videos1.shape} vs {videos2.shape}"

    # FloLPIPS 需要至少 2 帧来计算光流
    if videos1.shape[1] < 2:
        raise ValueError(f"视频帧数不足（需要至少 2 帧，当前为 {videos1.shape[1]}）")

    videos1 = trans(videos1)
    videos2 = trans(videos2)

    # 确保输入张量在正确的设备上
    videos1 = videos1.to(device)
    videos2 = videos2.to(device)

    flolpips_results = []
    for video_num in tqdm(range(videos1.shape[0]), desc="FloLPIPS per video"):
        # video [T, C, H, W] - 已经在正确的设备上
        video1 = videos1[video_num]
        video2 = videos2[video_num]
        
        # 计算相邻帧对的光流
        frames_rec = video1[:-1]  # [T-1, C, H, W]
        frames_rec_next = video1[1:]
        frames_gt = video2[:-1]
        frames_gt_next = video2[1:]
        
        t, c, h, w = frames_gt.shape
        
        # 确保所有输入都在正确的设备上（再次检查，以防万一）
        frames_gt = frames_gt.to(device)
        frames_gt_next = frames_gt_next.to(device)
        frames_rec = frames_rec.to(device)
        frames_rec_next = frames_rec_next.to(device)
        
        # 计算光流和 FloLPIPS
        flow_gt = flownet(frames_gt, frames_gt_next)
        flow_dis = flownet(frames_rec, frames_rec_next)
        flow_diff = flow_gt - flow_dis
        flolpips = loss_fn.forward(frames_gt, frames_rec, flow_diff, normalize=True)
        flolpips_results.append(flolpips.cpu().numpy().tolist())

    flolpips_results = np.array(flolpips_results)  # [batch_size, num_frames-1]（因为需要相邻帧对）
    flolpips_mean = {}
    flolpips_std = {}

    # 假设所有视频长度一致
    for clip_timestamp in range(flolpips_results.shape[1]):
        flolpips_mean[clip_timestamp] = float(np.mean(flolpips_results[:, clip_timestamp]))
        flolpips_std[clip_timestamp] = float(np.std(flolpips_results[:, clip_timestamp]))

    result = {
        "value": flolpips_mean,
        "value_std": flolpips_std,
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
    遍历 groundtruth 与生成视频，计算每个视频的 FloLPIPS，然后取均值作为最终评估值。

    groundtruth:
        /mnt/mnt/public/jzn/workspace/WMPO/data_files/val_data/rlinf_libero/val_data_processed/
        每个视频目录: step_{step_num}_seed_{seed_num}_traj_{traj_num}/rgb.npy

    生成视频:
        /mnt/mnt/public/jzn/workspace/WMPO/generate_opensora/epoch_1270000/
        文件名: step_{step_num}_seed_{seed_num}_traj_{traj_num}/video.mp4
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
        help="只使用每条轨迹前 T 帧进行 FloLPIPS 计算；若为 None 或 <=0 则使用全部帧（注意：FloLPIPS 需要至少 2 帧）",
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
        help="日志名称，如果指定则会将结果保存到 results/flolpips/${log_name}.json",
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

    flolpips_list = []
    flolpips_dict = {}  # 存储每个视频的 FloLPIPS 值

    for gt_dir in tqdm(gt_dirs, desc="Processing video pairs"):
        rgb_path = os.path.join(gt_dir, "rgb.npy")
        if not os.path.isfile(rgb_path):
            print(f"警告: 未找到 rgb.npy, 跳过 {gt_dir}")
            continue

        base_name = os.path.basename(gt_dir)  # step_{step}_seed_{seed}_traj_{traj}
        mp4_name = "video.mp4"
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
        if T < 2:
            print(f"警告: 视频长度不足 2 帧（FloLPIPS 需要至少 2 帧）, 跳过 {base_name}")
            continue

        gt_video = gt_video[:T]
        gen_video = gen_video[:T]

        # 组装成 [B, T, C, H, W]
        videos1 = gt_video.unsqueeze(0)
        videos2 = gen_video.unsqueeze(0)

        try:
            result = calculate_flolpips(videos1, videos2, device)
        except Exception as e:
            print(f"计算 FloLPIPS 失败, 跳过 {base_name}: {e}")
            continue

        # result["value"] 是按时间步的 dict，取其均值作为该视频的 FloLPIPS
        values = list(result["value"].values())
        flolpips_value = float(np.mean(values))
        flolpips_list.append(flolpips_value)
        flolpips_dict[base_name] = flolpips_value

    if not flolpips_list:
        print("未成功计算到任何 FloLPIPS 值。")
        return

    flolpips_array = np.array(flolpips_list, dtype=np.float32)
    flolpips_mean = float(flolpips_array.mean())
    flolpips_std = float(flolpips_array.std())

    print("======================================")
    print(f"共有 {len(flolpips_list)} 个视频对参与评估")
    print(f"每个视频的 FloLPIPS 列表: {flolpips_list}")
    print(f"FloLPIPS 均值 (最终评估值): {flolpips_mean}")
    print(f"FloLPIPS 标准差: {flolpips_std}")
    
    # 如果指定了 log_name，保存结果到 JSON
    if args.log_name is not None:
        results_dir = Path("results/flolpips")
        results_dir.mkdir(parents=True, exist_ok=True)
        json_path = results_dir / f"{args.log_name}.json"
        
        result_data = {
            "per_video": flolpips_dict,
            "mean": flolpips_mean,
            "std": flolpips_std,
            "count": len(flolpips_list)
        }
        
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(result_data, f, indent=2, ensure_ascii=False)
        
        print(f"结果已保存到: {json_path}")


if __name__ == "__main__":
    main()
