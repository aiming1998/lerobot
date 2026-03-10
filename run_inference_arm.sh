#!/bin/bash
# Inference script for SARM UDRM model

export HF_LEROBOT_HOME="/limx/tos/users/aiming/data_20260126"
export HF_ENDPOINT="https://hf-mirror.com"

# Configuration
# You can use either:
# 1. Checkpoint directory: checkpoints/000100
# 2. Pretrained model directory: checkpoints/000100/pretrained_model
# 3. Last checkpoint symlink: checkpoints/last
CHECKPOINT_PATH="/root/projects/lerobot/outputs/train/sarm_udrm_0226/checkpoints/last"
DATASET_REPO_ID="20251204_20251218_01_4090_pick10_progress_e2e_all_V3_clip"


OUTPUT_DIR="./inference_visualization_0226"
EPISODE_INDICES=(5)  # Episode indices to visualize
INFERENCE_STRIDE=150  # Inference every 150 frames (5 seconds at 30fps)
IMAGE_KEY="observation.images.cam_high"
DEVICE="cuda"
FPS=30  # Video FPS

# Run visualization inference for each episode
for EPISODE_IDX in "${EPISODE_INDICES[@]}"; do
  echo "=========================================="
  echo "Processing episode ${EPISODE_IDX}..."
  echo "=========================================="
  
  python src/lerobot/scripts/inference_sarm_udrm_visualize.py \
    --checkpoint_path="${CHECKPOINT_PATH}" \
    --dataset.repo_id="${DATASET_REPO_ID}" \
    --output_dir="${OUTPUT_DIR}" \
    --episode_idx=${EPISODE_IDX} \
    --inference_stride=${INFERENCE_STRIDE} \
    --image_key="${IMAGE_KEY}" \
    --device=${DEVICE} \
    --fps=${FPS}
  
  if [ $? -eq 0 ]; then
    echo "Episode ${EPISODE_IDX} completed successfully!"
  else
    echo "Episode ${EPISODE_IDX} failed!"
  fi
  echo ""
done

echo "=========================================="
echo "All visualizations complete! Results saved to ${OUTPUT_DIR}"
echo "=========================================="
