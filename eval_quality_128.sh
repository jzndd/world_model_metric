DEVICE=cuda:3

# GENERATE_ROOT=/mnt/mnt/public/jzn/workspace/WMPO/generate_opensora/epoch_1310000_newest
# GENERATE_ROOT=/mnt/mnt/public/jzn/workspace/latest/evac/evac_wo_ee_pose_generate
# GENERATE_ROOT=/mnt/mnt/public/jzn/workspace/latest/evac/evac_w_ee_pose_generate
# GENERATE_ROOT=/mnt/mnt/public/jzn/workspace/latest/evac/evac_w_ee_pose_generate_small
# GENERATE_ROOT="/mnt/mnt/public/zefang/cosmos-predict2.5/outputs/latest_performance/"    
# GENERATE_ROOT="/mnt/mnt/public/jzn/workspace/latest/evac/worldmodeltest_gen"
# GENERATE_ROOT="/mnt/mnt/public/jzn/workspace/latest/evac/wan2.1-14b-step5-epoch94"

GENERATE_ROOT=/mnt/project_rlinf/jzn/dataset/gendir/wan/libero_spatial_base_policy_rollout/wan2.2-5b-full-epoch137
LOG_NAME="libero_spatial_wan2.2-epoch137_128"

cd /mnt/project_rlinf/jzn/workspace/world_model_metrics


python cal_lpips.py --pattern "step_0_seed_*_traj_*" --device $DEVICE --generated_videos_dir $GENERATE_ROOT --T 128 --log_name $LOG_NAME
python cal_fid.py --pattern "step_0_seed_*_traj_*" --device $DEVICE --generated_videos_dir $GENERATE_ROOT --T 128 --log_name $LOG_NAME
python cal_fvd.py --pattern "step_0_seed_*_traj_*" --device $DEVICE --generated_videos_dir $GENERATE_ROOT --T 128 --log_name $LOG_NAME
python cal_flolpips.py --pattern "step_0_seed_*_traj_*" --device $DEVICE --generated_videos_dir $GENERATE_ROOT --T 128 --log_name $LOG_NAME