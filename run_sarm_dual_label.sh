export HF_LEROBOT_HOME="/limx/tos/users/aiming/data_20260126"
export HF_ENDPOINT="https://hf-mirror.com"


REPO_ID=20251204_20251218_01_4090_pick10_progress_e2e_all
REPO_ID_V3=${REPO_ID}_V3

# python src/lerobot/datasets/v30/convert_dataset_v21_to_v30.py \
#     --repo-id=${REPO_ID} \
#     --root=/limx/tos/users/aiming/data_20260126 \
#     --push-to-hub=false \
#     --force-conversion

# cp -r ${HF_LEROBOT_HOME}/${REPO_ID} ${HF_LEROBOT_HOME}/${REPO_ID_V3}

# Step 2: Add progress column to dataset (progress_gain is computed on-the-fly by processor)
python src/lerobot/data_processing/sarm_annotations/progress_annotation.py \
    --repo-id=20251204_20251218_01_4090_pick_718_correct_e2e_all_mym_V3 \
    --json-path=/limx/tos/users/aiming/data_20260126/pick_json/normal_stage_episodes.json \
    --key=progress \
    --no-gain

# cp -r "${HF_LEROBOT_HOME}/20251204_20251218_01_4090_pick10_progress_e2e_all_V3" \
#       "${HF_LEROBOT_HOME}/20251204_20251218_01_4090_pick10_progress_e2e_all_V3_clip"

# python src/lerobot/data_processing/sarm_annotations/gen_video_feature.py \
#   --repo-id=20251204_20251218_01_4090_pick10_progress_e2e_all_V3_clip \
#   --image-key=observation.images.cam_high \
#   --feature-key=observation.video_features \
#   --batch-size=256 \
#   --device=cuda

# python src/lerobot/data_processing/sarm_annotations/subtask_annotation.py \
#   --repo-id 20251204_20251218_01_4090_pick10_progress_e2e_all \
#   --model /limx/tos/limx_mani_checkpoints/open_source/Qwen3-VL-30B-A3B-Instruct/snapshots/9c4b90e1e4ba969fd3b5378b57d966d725f1b86c \
#   --sparse-subtasks "Grasp and flatten the towel, Fold the towel, Move the folded towel to the box" \
#   --dense-subtasks "Grasp and flatten the towel, Fold the bottom edge from bottom to top, Fold from top to bottom, Fold right, Fold left, Move the folded towel into the box" \
#   --video-key observation.images.cam_high \
#   --num-workers 1


# Visualize annotations (run after annotation is complete)
# python src/lerobot/data_processing/sarm_annotations/subtask_annotation.py \
#   --repo-id 20251218_20251218_01_4090_test_e2e_mini \
#   --visualize-only \
#   --visualize-type both \
#   --num-visualizations 5 \
#   --video-key observation.images.cam_high \
#   --output-dir ./subtask_viz

# python src/lerobot/scripts/lerobot_train.py \
#   --dataset.repo_id=20251204_20251218_01_4090_pick10_final_e2e \
#   --policy.type=sarm \
#   --policy.annotation_mode=dual \
#   --policy.image_key=observation.images.cam_high \
#   --output_dir=outputs/train/sarm_dual \
#   --batch_size=32 \
#   --steps=5000 \
#   --wandb.enable=false \
#   --wandb.project=sarm \
#   --policy.repo_id=aiming/20251204_20251218_01_4090_test2_e2e_sarm_dual



# Single GPU training
# python src/lerobot/scripts/lerobot_train.py \
#   --dataset.repo_id=20251204_20251218_01_4090_pick10_progress_e2e_all_V3_clip \
#   --num_workers=8 \
#   --policy.type=sarm_udrm \
#   --policy.image_key=observation.images.cam_high \
#   --policy.push_to_hub=false \
#   --policy.clip_batch_size=2560 \
#   --output_dir=./outputs/train/sarm_udrm \
#   --batch_size=256 \
#   --steps=50 \
#   --wandb.enable=false \
#   --wandb.project=sarm_udrm \
#   --policy.repo_id=aiming/20251204_20251218_01_4090_pick10_progress_e2e_all_sarm_udrm

# Multi-GPU training (2 GPUs) - uncomment to use
# accelerate launch \
#   --multi_gpu \
#   --num_processes=2 \
#   --mixed_precision=fp16 \
#   src/lerobot/scripts/lerobot_train.py \
#   --dataset.repo_id=20251204_20251218_01_4090_pick10_progress_e2e_all_V3_clip \
#   --num_workers=8 \
#   --policy.type=sarm_udrm \
#   --policy.image_key=observation.images.cam_high \
#   --policy.push_to_hub=false \
#   --policy.clip_batch_size=2560 \
#   --output_dir=./outputs/train/sarm_udrm \
#   --batch_size=256 \
#   --steps=50 \
#   --wandb.enable=false \
#   --wandb.project=sarm_udrm \
#   --policy.repo_id=aiming/20251204_20251218_01_4090_pick10_progress_e2e_all_sarm_udrm