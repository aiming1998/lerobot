export HF_ENDPOINT=https://hf-mirror.com

export HF_LEROBOT_HOME="/limx/tos/users/aiming/data_20260126/"
accelerate launch --multi_gpu --num_processes=2 --num_machines=1 --mixed_precision=no --dynamo_backend=no /root/projects/lerobot/src/lerobot/scripts/lerobot_train_with_gt.py \
  --dataset.repo_id=20251204_20251218_01_4090_pick_718_correct_e2e_all \
  --dataset.gt_json=/root/projects/DataLoop/normal_stage_episodes.json \
  --policy.type=sarm \
  --policy.annotation_mode=dense_only \
  --policy.image_key=observation.images.cam_high \
  --output_dir=/limx_embop/tos/users/Nemo/temp_model/sarm_dense/2026_02_18_SARM_718_correct_episode \
  --batch_size=18 \
  --num_workers=16 \
  --steps=50000 \
  --save_freq=10000 \
  --tolerance_s=0.01 \
  --wandb.enable=False \
  --wandb.project=sarm \
  --policy.push_to_hub=false \
