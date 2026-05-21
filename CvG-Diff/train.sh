epochs=40  # Number of epochs
dataset_shape=256  # CT image size (squared)
res_dir='/gemini/output/logs'  # enter your directory for storing result
dataset_path='datasets/aapm16/train_img' # enter your dataset path of train images
network='FNet-freeSeed-structure'

CUDA_VISIBLE_DEVICES="0" python colddiff_main.py --epochs $epochs \
--lr 4e-5 --optimizer 'adam' \
--dataset_name 'aapm' --dataset_shape $dataset_shape \
--network $network \
--loss 'l2' --trainer_mode 'train' \
--checkpoint_root $res_dir'/cvgdiff/ckpt' \
--checkpoint_dir $network \
--dataset_path $dataset_path \
--batch_size 2 --num_workers 4 --log_interval 200 \
--use_lowpass_fnet \
--use_lowpass_warp_loss \
--lowpass_cutoff 0.25 \
--freq_loss_weight 0.02 \
--freq_artifact_weight 0.5 \
--freq_band_center 0.10 \
--freq_band_width 0.80 \
--use_structure_branch \
--structure_unet_dim 64 \
--structure_loss_weight 0.05 \
--structure_branch_weight 1.0 \
--structure_warp_weight 0.2 \
--structure_scales '1,2,4' \
--use_tqdm \
--run_name 'FNet-freeSeed-structure'
#--use_wandb --run_name 'FNet-freeSeed-structure' \
#--wandb_root $res_dir'/cvgdiff/wandb' \
#--wandb_dir $network
