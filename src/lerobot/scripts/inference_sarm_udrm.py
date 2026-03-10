#!/usr/bin/env python
"""
Inference script for SARM-UDRM model.

Loads a trained checkpoint and runs inference on a dataset, saving predictions.
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from lerobot.datasets.factory import make_dataset
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.utils.constants import OBS_STR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_model_and_processors(
    checkpoint_path: str,
    dataset_repo_id: str,
    device: str = "cuda",
):
    """Load model, dataset, and processors from checkpoint."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise ValueError(f"Checkpoint path does not exist: {checkpoint_path}")

    # Handle different checkpoint path formats
    # Case 1: checkpoint_path points to checkpoint dir (e.g., checkpoints/000100)
    # Case 2: checkpoint_path points to pretrained_model dir (e.g., checkpoints/000100/pretrained_model)
    if checkpoint_path.name == "pretrained_model":
        pretrained_model_dir = checkpoint_path
    else:
        pretrained_model_dir = checkpoint_path / "pretrained_model"
        if not pretrained_model_dir.exists():
            # Try if checkpoint_path itself is the pretrained_model dir
            pretrained_model_dir = checkpoint_path

    if not pretrained_model_dir.exists():
        raise ValueError(f"pretrained_model directory not found: {pretrained_model_dir}")

    # Load dataset to get metadata
    logger.info(f"Loading dataset: {dataset_repo_id}")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset(
        repo_id=dataset_repo_id,
        delta_timestamps=None,
        download_videos=False,  # Don't download videos for inference
    )

    # Load model config from checkpoint
    from lerobot.policies.sarm.configuration_sarm import SARMConfig

    config = SARMConfig.from_pretrained(str(pretrained_model_dir))
    config.device = device

    # Load model
    logger.info(f"Loading model from {pretrained_model_dir}")
    from lerobot.policies.sarm.modeling_sarm import SARMUDRMRewardModel

    model = SARMUDRMRewardModel.from_pretrained(
        pretrained_name_or_path=str(pretrained_model_dir),
        config=config,
        dataset_stats=dataset.meta.stats,
        dataset_meta=dataset.meta,
    )
    model.to(device).eval()
    logger.info(f"Model loaded on {device}")

    # Load processors
    logger.info("Loading processors")
    from lerobot.policies.sarm.processor_sarm import make_sarm_pre_post_processors

    preprocessor, postprocessor = make_sarm_pre_post_processors(
        config=config,
        dataset_stats=dataset.meta.stats,
        dataset_meta=dataset.meta,
    )

    # Try to load saved processor state if available
    try:
        from lerobot.processor.pipeline import PolicyProcessorPipeline

        saved_preprocessor = PolicyProcessorPipeline.from_pretrained(
            str(pretrained_model_dir),
            config_filename="policy_preprocessor.json",
        )
        preprocessor = saved_preprocessor
        logger.info("Loaded saved preprocessor state")
    except Exception as e:
        logger.warning(f"Could not load saved preprocessor, using default: {e}")

    # Set processors to eval mode
    preprocessor.eval()
    for step in preprocessor.steps:
        if hasattr(step, "eval"):
            step.eval()

    return model, dataset, preprocessor, config


def run_inference(
    model: Any,
    dataset: Any,
    preprocessor: Any,
    config: Any,
    batch_size: int = 32,
    max_samples: int | None = None,
    device: str = "cuda",
) -> list[dict]:
    """Run inference on dataset and return predictions."""
    model.eval()

    # Create dataloader
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=device == "cuda",
    )

    all_results = []
    total_samples = len(dataset) if max_samples is None else min(max_samples, len(dataset))

    logger.info(f"Running inference on {total_samples} samples...")

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(dataloader, desc="Inference")):
            if max_samples is not None and batch_idx * batch_size >= max_samples:
                break

            # Preprocess batch
            processed_batch = preprocessor(batch)

            # Get observation
            observation = processed_batch.get(OBS_STR, processed_batch)

            # Extract features
            video_features = observation["video_features"].to(device)
            text_features = observation["text_features"].to(device)
            state_features = observation.get("state_features")
            lengths = observation.get("lengths")

            B, T, _ = video_features.shape

            if state_features is None:
                state_features = torch.zeros(B, T, config.max_state_dim, device=device)
            else:
                state_features = state_features.to(device)
                from lerobot.policies.sarm.sarm_utils import pad_state_to_max_dim

                state_features = pad_state_to_max_dim(state_features, config.max_state_dim)

            if lengths is None:
                lengths = torch.full((B,), T, dtype=torch.int32, device=device)
            else:
                lengths = lengths.to(device)

            # Handle text embeddings
            if text_features.dim() == 3:
                text_emb = text_features[:, 0, :].to(device)
            else:
                text_emb = text_features.to(device)

            # Forward pass
            interval_logits, cls_logits = model.model(
                video_features=video_features,
                state_features=state_features,
                text_features=text_emb,
                lengths=lengths,
            )

            # Convert to probabilities and predictions
            interval_probs = F.softmax(interval_logits, dim=-1)  # (B, T-1, 3)
            interval_preds = interval_logits.argmax(dim=-1) - 1  # Map {0,1,2} back to {-1,0,1}
            cls_probs = torch.sigmoid(cls_logits)  # (B,)
            cls_preds = (cls_probs > 0.5).long()  # (B,)

            # Get complementary data (frame indices, episode indices, progress, etc.)
            # Handle different batch formats
            if "complementary_data" in batch:
                comp_data = batch["complementary_data"]
            elif isinstance(batch, dict):
                comp_data = batch
            else:
                comp_data = {}

            # Extract indices and progress
            frame_indices = comp_data.get("index", None)
            episode_indices = comp_data.get("episode_index", None)
            progress = comp_data.get("progress", None)

            # Convert to list if tensor
            if isinstance(frame_indices, torch.Tensor):
                frame_indices = frame_indices.tolist()
            if isinstance(episode_indices, torch.Tensor):
                episode_indices = episode_indices.tolist()
            if isinstance(progress, torch.Tensor):
                progress = progress.tolist()

            # Get interval targets if available (for evaluation)
            interval_targets = observation.get("interval_targets", None)

            # Convert to numpy for saving
            interval_logits_np = interval_logits.cpu().numpy()
            interval_probs_np = interval_probs.cpu().numpy()
            interval_preds_np = interval_preds.cpu().numpy()
            cls_logits_np = cls_logits.cpu().numpy()
            cls_probs_np = cls_probs.cpu().numpy()
            cls_preds_np = cls_preds.cpu().numpy()

            # Process each sample in batch
            for i in range(B):
                # Get frame/episode info
                frame_idx = int(frame_indices[i]) if frame_indices is not None and i < len(frame_indices) else None
                ep_idx = int(episode_indices[i]) if episode_indices is not None and i < len(episode_indices) else None
                prog = float(progress[i]) if progress is not None and i < len(progress) else None

                # Get interval targets if available
                interval_target = None
                if interval_targets is not None:
                    target = interval_targets[i].cpu().numpy()
                    interval_target = target.tolist() if target.ndim > 0 else [int(target)]

                result = {
                    "frame_index": frame_idx,
                    "episode_index": ep_idx,
                    "progress": prog,
                    "interval_targets": interval_target,
                    "interval_logits": interval_logits_np[i].tolist(),  # (T-1, 3)
                    "interval_probs": interval_probs_np[i].tolist(),  # (T-1, 3)
                    "interval_predictions": interval_preds_np[i].tolist(),  # (T-1,) in {-1,0,1}
                    "cls_logits": float(cls_logits_np[i]),
                    "cls_prob": float(cls_probs_np[i]),
                    "cls_prediction": int(cls_preds_np[i]),
                }
                all_results.append(result)

            if max_samples is not None and len(all_results) >= max_samples:
                break

    logger.info(f"Inference complete. Processed {len(all_results)} samples.")
    return all_results


def save_results(results: list[dict], output_path: str):
    """Save inference results to JSON file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"Saving results to {output_path}")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"Results saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Run inference with SARM-UDRM model")
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        required=True,
        help="Path to checkpoint directory (e.g., outputs/train/sarm_udrm/checkpoints/000100/pretrained_model)",
    )
    parser.add_argument(
        "--dataset.repo_id",
        type=str,
        required=True,
        dest="dataset_repo_id",
        help="Dataset repository ID",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="inference_results.json",
        help="Path to save inference results (JSON)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Batch size for inference",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Maximum number of samples to process (None = all)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to use (cuda/cpu)",
    )

    args = parser.parse_args()

    # Load model and processors
    model, dataset, preprocessor, config = load_model_and_processors(
        checkpoint_path=args.checkpoint_path,
        dataset_repo_id=args.dataset_repo_id,
        device=args.device,
    )

    # Run inference
    results = run_inference(
        model=model,
        dataset=dataset,
        preprocessor=preprocessor,
        config=config,
        batch_size=args.batch_size,
        max_samples=args.max_samples,
        device=args.device,
    )

    # Save results
    save_results(results, args.output_path)

    # Print summary
    logger.info("\n" + "=" * 50)
    logger.info("Inference Summary")
    logger.info("=" * 50)
    logger.info(f"Total samples: {len(results)}")
    if results:
        cls_preds = [r["cls_prediction"] for r in results]
        success_rate = sum(cls_preds) / len(cls_preds) * 100
        logger.info(f"Success prediction rate: {success_rate:.2f}%")
        logger.info(f"Results saved to: {args.output_path}")


if __name__ == "__main__":
    main()
