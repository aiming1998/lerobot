#!/bin/bash
# Multi-GPU training script for SARM UDRM (2 GPUs)

export HF_LEROBOT_HOME="/limx/tos/users/aiming/data_20260126"
export HF_ENDPOINT="https://hf-mirror.com"

# Multi-GPU training with accelerate (2 GPUs)
# Note: Effective batch size = batch_size * num_processes = 256 * 2 = 512
accelerate launch \
  --multi_gpu \
  --num_processes=2 \
  --mixed_precision=fp16 \
  src/lerobot/scripts/lerobot_train.py \
  --dataset.repo_id=20251204_20251218_01_4090_pick10_progress_e2e_all_V3_clip \
  --num_workers=8 \
  --policy.type=sarm_udrm \
  --policy.image_key=observation.images.cam_high \
  --policy.push_to_hub=false \
  --policy.clip_batch_size=2560 \
  --output_dir=./outputs/train/sarm_udrm_0226 \
  --batch_size=32 \
  --steps=5000 \
  --wandb.enable=false \
  --wandb.project=sarm_udrm \
  --policy.repo_id=aiming/20251204_20251218_01_4090_pick10_progress_e2e_all_sarm_udrm
