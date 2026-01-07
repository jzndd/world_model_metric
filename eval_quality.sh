DEVICE=cuda:3
PATTERN="step_0_seed_*_traj_*"  # IF eval all, set to "step_*_seed_*_traj_*"
# GENERATE_ROOT="/mnt/mnt/public/zefang/cosmos-predict2.5/outputs/latest_performance/"
# GENERATE_ROOT=/mnt/mnt/public/jzn/workspace/latest/evac/evac_wo_ee_pose_generate
# GENERATE_ROOT=/mnt/mnt/public/jzn/workspace/latest/evac/evac_w_ee_pose_generate
# GENERATE_ROOT=/mnt/mnt/public/jzn/workspace/latest/evac/evac_w_ee_pose_generate_small

GENERATE_ROOT=/mnt/project_rlinf/jzn/dataset/gendir/wan/libero_spat
ial_base_policy_rollout/wan2.2-5b-full-epoch137

cd /mnt/public/jzn/workspace/world_model_metrics

# 测试 512 帧
python cal_lpips.py --pattern $PATTERN --device $DEVICE --generated_videos_dir $GENERATE_ROOT --T 512 
python cal_fid.py --pattern $PATTERN --device $DEVICE --generated_videos_dir $GENERATE_ROOT --T 512
python cal_fvd.py --pattern $PATTERN --device $DEVICE --generated_videos_dir $GENERATE_ROOT --T 512
python cal_flolpips.py --pattern $PATTERN --device $DEVICE --generated_videos_dir $GENERATE_ROOT --T 512

# 测试 256 帧
python cal_lpips.py --pattern $PATTERN --device $DEVICE --generated_videos_dir $GENERATE_ROOT --T 256 
python cal_fid.py --pattern $PATTERN --device $DEVICE --generated_videos_dir $GENERATE_ROOT --T 256
python cal_fvd.py --pattern $PATTERN --device $DEVICE --generated_videos_dir $GENERATE_ROOT --T 256
python cal_flolpips.py --pattern $PATTERN --device $DEVICE --generated_videos_dir $GENERATE_ROOT --T 256

# 测试 128 帧
python cal_lpips.py --pattern $PATTERN --device $DEVICE --generated_videos_dir $GENERATE_ROOT --T 128 
python cal_fid.py --pattern $PATTERN --device $DEVICE --generated_videos_dir $GENERATE_ROOT --T 128
python cal_fvd.py --pattern $PATTERN --device $DEVICE --generated_videos_dir $GENERATE_ROOT --T 128
python cal_flolpips.py --pattern $PATTERN --device $DEVICE --generated_videos_dir $GENERATE_ROOT --T 128
