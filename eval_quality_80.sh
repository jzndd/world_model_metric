DEVICE=cuda:0

# GENERATE_ROOT=/mnt/mnt/public/jzn/workspace/WMPO/generate_opensora/epoch_1310000_newest
# GENERATE_ROOT=/mnt/mnt/public/jzn/workspace/latest/evac/evac_wo_ee_pose_generate
# GENERATE_ROOT=/mnt/mnt/public/jzn/workspace/latest/evac/evac_w_ee_pose_generate
# GENERATE_ROOT=/mnt/mnt/public/jzn/workspace/latest/evac/evac_w_ee_pose_generate_small
# GENERATE_ROOT="/mnt/mnt/public/zefang/cosmos-predict2.5/outputs/latest_performance/"    
# GENERATE_ROOT="/mnt/mnt/public/jzn/workspace/latest/evac/worldmodeltest_gen"

# GT_ROOT="/mnt/project_rlinf/jzn/workspace/WMPO/data_files/val_data/rlinf_maniskill/"
# GENERATE_ROOT="/mnt/project_rlinf/jzn/workspace/WMPO/generate_opensora_maniskill/epoch_1365000/"
# LOG_NAME="maniskill_base_epoch_1365000"

GT_ROOT="/mnt/project_rlinf/jzn/workspace/WMPO/data_files/val_data/rlinf_maniskill_singletask/"
GENERATE_ROOT="/mnt/project_rlinf/jzn/workspace/WMPO/generate_opensora_maniskill_singletask/epoch_1230000"
LOG_NAME="maniskill_singletask_epoch_1230000"

cd /mnt/project_rlinf/jzn/workspace/world_model_metrics

python cal_lpips.py --pattern "step_*_seed_*_traj_*" --device $DEVICE --generated_videos_dir $GENERATE_ROOT --gt_root $GT_ROOT --log_name $LOG_NAME
python cal_fid.py --pattern "step_*_seed_*_traj_*" --device $DEVICE --generated_videos_dir $GENERATE_ROOT --gt_root $GT_ROOT --log_name $LOG_NAME
python cal_fvd.py --pattern "step_*_seed_*_traj_*" --device $DEVICE --generated_videos_dir $GENERATE_ROOT --gt_root $GT_ROOT --log_name $LOG_NAME
python cal_flolpips.py --pattern "step_*_seed_*_traj_*" --device $DEVICE --generated_videos_dir $GENERATE_ROOT --gt_root $GT_ROOT --log_name $LOG_NAME