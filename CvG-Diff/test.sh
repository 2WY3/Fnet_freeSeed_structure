dataset_shape=256  # CT image size (squared)
res_dir='/gemini/output/logs' # enter your directory that stores trained models
dataset_path='datasets/aapm16/test_img' # enter your dataset path of test images
network='FNet-freeSeed-structure'
save_dir='/gemini/output/logs'
lowpass_cutoff=0.25
# 18-view

CUDA_VISIBLE_DEVICES="0" python colddiff_main.py \
--num_views 18 \
--dataset_name 'aapm' --dataset_shape $dataset_shape \
--network $network \
--trainer_mode 'test' \
--split 'test' \
--dataset_path $dataset_path \
--net_checkpath $res_dir'/cvgdiff/ckpt/FNet-freeSeed-structure/FNet-freeSeed-structure-net-colddiff_best_epoch.pkl' \
--tester_save_path $save_dir \
--tester_save_name $network'/test_18v' \
--tester_save_image \
--budget_ratio 2 --time_back_ssim_threshold 0.97 --refine_budget 4 \
--use_lowpass_fnet \
--lowpass_cutoff $lowpass_cutoff \
--use_structure_branch \
--structure_unet_dim 64 \
--structure_scales '1,2,4'
# 36-view

CUDA_VISIBLE_DEVICES="0" python colddiff_main.py \
--num_views 36 \
--dataset_name 'aapm' --dataset_shape $dataset_shape \
--network $network \
--trainer_mode 'test' \
--split 'test' \
--dataset_path $dataset_path \
--net_checkpath $res_dir'/cvgdiff/ckpt/FNet-freeSeed-structure/FNet-freeSeed-structure-net-colddiff_best_epoch.pkl' \
--tester_save_path $save_dir \
--tester_save_name $network'/test_36v' \
--tester_save_image \
--budget_ratio 2 --time_back_ssim_threshold 0.97 --refine_budget 4 \
--use_lowpass_fnet \
--lowpass_cutoff $lowpass_cutoff \
--use_structure_branch \
--structure_unet_dim 64 \
--structure_scales '1,2,4'
# 72-view

CUDA_VISIBLE_DEVICES="0" python colddiff_main.py \
--num_views 72 \
--dataset_name 'aapm' --dataset_shape $dataset_shape \
--network $network \
--trainer_mode 'test' \
--split 'test' \
--dataset_path $dataset_path \
--net_checkpath $res_dir'/cvgdiff/ckpt/FNet-freeSeed-structure/FNet-freeSeed-structure-net-colddiff_best_epoch.pkl' \
--tester_save_path $save_dir \
--tester_save_name $network'/test_72v' \
--tester_save_image \
--budget_ratio 1 --time_back_ssim_threshold 0.97 --refine_budget 4 \
--use_lowpass_fnet \
--lowpass_cutoff $lowpass_cutoff \
--use_structure_branch \
--structure_unet_dim 64 \
--structure_scales '1,2,4'
