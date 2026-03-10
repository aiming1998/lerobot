#!/usr/bin/env python
"""
Visualization inference script for SARM-UDRM model.

Runs inference every N frames, visualizes predictions, and generates video with progress overlay.
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.policies.sarm.configuration_sarm import SARMConfig
from lerobot.policies.sarm.modeling_sarm import SARMUDRMRewardModel
from lerobot.policies.sarm.processor_sarm import make_sarm_pre_post_processors
from lerobot.policies.sarm.sarm_utils import pad_state_to_max_dim
from lerobot.utils.constants import OBS_STR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_model_and_processors(checkpoint_path: str, dataset_repo_id: str, device: str = "cuda"):
    """Load model, dataset, and processors from checkpoint."""
    checkpoint_path = Path(checkpoint_path)
    if checkpoint_path.name == "pretrained_model":
        pretrained_model_dir = checkpoint_path
    else:
        pretrained_model_dir = checkpoint_path / "pretrained_model"
        if not pretrained_model_dir.exists():
            pretrained_model_dir = checkpoint_path

    if not pretrained_model_dir.exists():
        raise ValueError(f"pretrained_model directory not found: {pretrained_model_dir}")

    # Load config - manually handle type field to avoid parsing errors
    import json
    import tempfile
    from lerobot.configs.policies import PreTrainedConfig

    config_file = pretrained_model_dir / "config.json"
    if not config_file.exists():
        raise FileNotFoundError(f"config.json not found in {pretrained_model_dir}")

    # Read config and get type
    with open(config_file) as f:
        config_dict = json.load(f)

    config_type = config_dict.get("type", "sarm_udrm")

    # Get the correct config class
    config_cls = PreTrainedConfig.get_choice_class(config_type)

    # Remove type field and create temporary file for parsing
    config_dict.pop("type", None)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(config_dict, f)
        temp_config_file = f.name

    try:
        # Parse config without type field
        import draccus
        with draccus.config_type("json"):
            config = draccus.parse(config_cls, temp_config_file, args=[])
    finally:
        # Clean up temp file
        import os
        if os.path.exists(temp_config_file):
            os.unlink(temp_config_file)

    config.device = device

    # Resolve delta_timestamps exactly like in training, so we get the same temporal window (T=num_frames)
    logger.info(f"Loading dataset metadata: {dataset_repo_id}")
    ds_meta = LeRobotDatasetMetadata(dataset_repo_id)
    delta_timestamps = resolve_delta_timestamps(config, ds_meta)

    logger.info(f"Resolved delta_timestamps for dataset: {delta_timestamps}")
    logger.info(f"Loading dataset: {dataset_repo_id} with temporal windows")
    dataset = LeRobotDataset(
        repo_id=dataset_repo_id,
        delta_timestamps=delta_timestamps,
        download_videos=True,  # Need videos for visualization
    )

    logger.info(f"Loading model from {pretrained_model_dir}")
    model = SARMUDRMRewardModel.from_pretrained(
        pretrained_name_or_path=str(pretrained_model_dir),
        config=config,
        dataset_stats=dataset.meta.stats,
        dataset_meta=dataset.meta,
    )
    model.to(device).eval()
    logger.info(f"Model loaded on {device}")

    logger.info("Loading processors")
    preprocessor, _ = make_sarm_pre_post_processors(
        config=config,
        dataset_stats=dataset.meta.stats,
        dataset_meta=dataset.meta,
    )

    try:
        from lerobot.processor.pipeline import PolicyProcessorPipeline

        # Pass config, dataset_meta, and dataset_stats as overrides for SARMEncodingProcessorStep
        saved_preprocessor = PolicyProcessorPipeline.from_pretrained(
            str(pretrained_model_dir),
            config_filename="policy_preprocessor.json",
            overrides={
                "SARMEncodingProcessorStep": {
                    "config": config,
                    "dataset_meta": dataset.meta,
                    "dataset_stats": dataset.meta.stats,
                }
            },
        )
        preprocessor = saved_preprocessor
        logger.info("Loaded saved preprocessor state")
    except Exception as e:
        logger.warning(f"Could not load saved preprocessor, using default: {e}")

    # Set individual steps to eval mode if they support it
    for step in preprocessor.steps:
        if hasattr(step, "eval"):
            step.eval()

    return model, dataset, preprocessor, config


def extract_last_interval_delta(interval_predictions: list[int]) -> int:
    """Extract the last interval prediction (t-1s → t_now) as the step delta.

    UDRM outputs T-1 interval predictions for a T-frame window.
    With the default window [t-4s, t-3s, t-2s, t-1s, t_now], there are 4 intervals.
    The last one (index -1) represents the most recent 1-second change.

    Returns:
        +1, 0, or -1
    """
    if not interval_predictions:
        return 0
    return int(interval_predictions[-1])


def build_cumulative_progress(inference_results: list[dict], episode_length: int, inference_stride: int) -> np.ndarray:
    """Build a dense per-frame progress array in [0, 1] from UDRM inference results.

    Strategy:
    1. Each inference result contributes a delta (+1 / 0 / -1) at its frame position,
       taken from the last interval prediction (t-1s → t_now).
    2. Accumulate deltas across all inference steps to get a raw cumulative score.
    3. Find the first frame where cls_prediction == 1 (done).
    4. Normalize scores to [0, 1] only for frames from 0 to first_done_frame.
    5. Set all frames after first_done_frame to 1.0.
    6. Fill every frame by linear interpolation between inference keyframes;
       frames before the first / after the last keyframe are held constant.

    Args:
        inference_results: Ordered list of per-step inference dicts.
        episode_length: Total frames in the episode.
        inference_stride: Frames between consecutive inference steps.

    Returns:
        np.ndarray of shape (episode_length,) with values in [0, 1].
    """
    if not inference_results:
        return np.zeros(episode_length, dtype=np.float32)

    # --- Step 1: collect (local_frame_idx, cumulative_score) keyframes ---
    ep_start = inference_results[0]["frame_index"]

    keyframe_local: list[int] = []   # local index within episode
    keyframe_score: list[float] = []  # raw cumulative score
    keyframe_cls_pred: list[int] = []  # cls_prediction for each keyframe

    cumulative = 0.0
    for result in inference_results:
        delta = extract_last_interval_delta(result.get("interval_predictions", []))
        cumulative += delta
        local_idx = result["frame_index"] - ep_start
        keyframe_local.append(local_idx)
        keyframe_score.append(cumulative)
        keyframe_cls_pred.append(result.get("cls_prediction", 0))

    keyframe_local = np.array(keyframe_local, dtype=np.float32)
    keyframe_score = np.array(keyframe_score, dtype=np.float32)
    keyframe_cls_pred = np.array(keyframe_cls_pred, dtype=np.int32)

    # --- Step 2: find first done frame ---
    first_done_idx = None
    first_done_local = None
    for i, cls_pred in enumerate(keyframe_cls_pred):
        if cls_pred == 1:
            first_done_idx = i
            first_done_local = int(keyframe_local[i])
            break

    # --- Step 3: normalize scores to [0, 1] only up to first_done_frame ---
    if first_done_idx is not None:
        # 只对第0帧到第一次done帧之间的keyframe进行normalization
        scores_before_done = keyframe_score[:first_done_idx + 1]
        local_before_done = keyframe_local[:first_done_idx + 1]
        
        if len(scores_before_done) > 1:
            score_min = scores_before_done.min()
            score_max = scores_before_done.max()
            if score_max > score_min:
                keyframe_norm_before = (scores_before_done - score_min) / (score_max - score_min)
            else:
                # All deltas were 0 → linearly increasing from 0 to 1
                keyframe_norm_before = np.linspace(0.0, 1.0, len(scores_before_done), dtype=np.float32)
        else:
            # Only one keyframe before done, set to 1.0
            keyframe_norm_before = np.array([1.0], dtype=np.float32)
        
        # 确保最后一次（done帧）的progress为1.0
        keyframe_norm_before[-1] = 1.0
        
        # 第一次done之后的所有keyframe，progress设为1.0
        keyframe_norm_after = np.ones(len(keyframe_score) - first_done_idx - 1, dtype=np.float32)
        keyframe_norm = np.concatenate([keyframe_norm_before, keyframe_norm_after])
    else:
        # 没有预测为done的帧，使用原来的normalization逻辑
        score_min = keyframe_score.min()
        score_max = keyframe_score.max()
        if score_max > score_min:
            keyframe_norm = (keyframe_score - score_min) / (score_max - score_min)
        else:
            # All deltas were 0 → flat progress, treat as linearly increasing
            keyframe_norm = np.linspace(0.0, 1.0, len(keyframe_score), dtype=np.float32)

    # --- Step 4: interpolate to every frame ---
    all_frames = np.arange(episode_length, dtype=np.float32)
    frame_progress = np.interp(all_frames, keyframe_local, keyframe_norm).astype(np.float32)
    
    # --- Step 5: 后处理：第一次done之后的所有帧设为1.0 ---
    if first_done_local is not None:
        frame_progress[first_done_local:] = 1.0

    return frame_progress


def normalize_image_to_hwc(image) -> np.ndarray:
    """Convert any image-like object to (H, W, 3) uint8 numpy array."""
    if isinstance(image, torch.Tensor):
        image = image.cpu().numpy()
    elif isinstance(image, Image.Image):
        return np.array(image.convert("RGB"))
    else:
        image = np.asarray(image)

    image = np.squeeze(image)

    if image.ndim == 4:
        image = image[-1]  # (T, C, H, W) -> take last frame

    if image.ndim == 2:
        image = np.stack([image, image, image], axis=-1)
    elif image.ndim == 3:
        if image.shape[0] in (1, 3) and image.shape[0] < image.shape[-1]:
            image = image.transpose(1, 2, 0)
        if image.shape[2] == 1:
            image = np.repeat(image, 3, axis=2)

    if image.dtype != np.uint8:
        image = (image * 255).astype(np.uint8) if image.max() <= 1.0 else image.astype(np.uint8)

    return image


def draw_progress_chart(
    pred_progress: np.ndarray,
    gt_progress: np.ndarray | None,
    current_sec: int,
    total_secs: int,
    height: int,
    width: int = 320,
    interval_predictions: list[int] | None = None,
    interval_targets: list[int] | None = None,
    cls_prediction: int | None = None,
    cls_target: int | None = None,
    window_sec_indices: list[int] | None = None,  # 窗口内的秒数索引 [T-4, T-3, T-2, T-1, T]
    inference_keyframe_secs: list[int] | None = None,  # 所有推理关键帧的秒数索引
) -> np.ndarray:
    """画进度 + 区间对比面板：预测 vs GT（高度×宽度，RGB）。

    - 背景：白色
    - 纵轴：进度 0–100%
    - 横轴：时间（秒）
    - 蓝线：模型预测进度
    - 绿线：数据集 GT 进度（如果有）
    - 红竖线：当前秒位置
    - 文本：interval 预测 / GT 对比
    """
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
        font_bold = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
    except Exception:
        font = ImageFont.load_default()
        font_bold = font

    panel = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(panel)

    # Layout constants：折线图区域刻意做小一点，底部留足空间给文字
    pad_l, pad_r, pad_t, pad_b = 40, 15, 30, 90
    chart_x0 = pad_l
    chart_x1 = width - pad_r
    chart_w = chart_x1 - chart_x0

    # 只用可用高度的 ~80% 画折线图，其余 20% 用于文字 / interval 对比（再向下扩展一点）
    available_h = max(1, height - pad_t - pad_b)
    chart_h = int(available_h * 0.8)
    chart_y0 = pad_t
    chart_y1 = chart_y0 + chart_h

    # Title
    draw.text((pad_l, 6), "Task Progress", fill=(220, 220, 220), font=font_bold)

    # Axes
    axis_color = (80, 80, 80)
    tick_color = (140, 140, 140)
    text_color = (60, 60, 60)
    draw.line([(chart_x0, chart_y0), (chart_x0, chart_y1)], fill=axis_color, width=1)
    draw.line([(chart_x0, chart_y1), (chart_x1, chart_y1)], fill=axis_color, width=1)

    # Y-axis ticks: 0%, 25%, 50%, 75%, 100%
    for tick in [0.0, 0.25, 0.5, 0.75, 1.0]:
        y = chart_y1 - int(tick * chart_h)
        draw.line([(chart_x0 - 4, y), (chart_x0, y)], fill=tick_color, width=1)
        draw.text((2, y - 7), f"{int(tick*100)}%", fill=text_color, font=font)

    # X-axis ticks: every 10s
    tick_interval = max(1, total_secs // 5)
    for t in range(0, total_secs + 1, tick_interval):
        x = chart_x0 + int(t / max(total_secs - 1, 1) * chart_w)
        draw.line([(x, chart_y1), (x, chart_y1 + 4)], fill=tick_color, width=1)
        draw.text((x - 8, chart_y1 + 6), f"{t}s", fill=text_color, font=font)

    # 预测进度曲线（蓝色）
    if total_secs > 1:
        pts = []
        for i, p in enumerate(pred_progress):
            x = chart_x0 + int(i / (total_secs - 1) * chart_w)
            y = chart_y1 - int(float(p) * chart_h)
            pts.append((x, y))
        for i in range(len(pts) - 1):
            draw.line([pts[i], pts[i + 1]], fill=(40, 120, 240), width=2)
        # Dots at each second
        for x, y in pts:
            draw.ellipse([(x - 3, y - 3), (x + 3, y + 3)], fill=(40, 120, 240))
        
        # 标记所有推理关键帧（橙色点）
        if inference_keyframe_secs is not None:
            for keyframe_sec in inference_keyframe_secs:
                if 0 <= keyframe_sec < total_secs:
                    kx = chart_x0 + int(keyframe_sec / (total_secs - 1) * chart_w)
                    ky = chart_y1 - int(float(pred_progress[keyframe_sec]) * chart_h)
                    # 用橙色点标记关键帧（比蓝色点大一些）
                    draw.ellipse([(kx - 5, ky - 5), (kx + 5, ky + 5)], fill=(255, 165, 0), outline=(200, 100, 0), width=1)

    # GT 进度曲线（绿色）
    if gt_progress is not None and len(gt_progress) == total_secs and total_secs > 1:
        pts_gt = []
        for i, p in enumerate(gt_progress):
            x = chart_x0 + int(i / (total_secs - 1) * chart_w)
            y = chart_y1 - int(float(p) * chart_h)
            pts_gt.append((x, y))
        for i in range(len(pts_gt) - 1):
            draw.line([pts_gt[i], pts_gt[i + 1]], fill=(10, 170, 60), width=2)
        for x, y in pts_gt:
            draw.ellipse([(x - 2, y - 2), (x + 2, y + 2)], fill=(10, 170, 60))

    # 当前时间竖线（红色，最粗，指向当前秒）
    if total_secs > 1:
        cx = chart_x0 + int(current_sec / (total_secs - 1) * chart_w)
    else:
        cx = chart_x0
    draw.line([(cx, chart_y0), (cx, chart_y1)], fill=(220, 40, 40), width=2)
    
    # 标记窗口内的 5 帧位置（T-4, T-3, T-2, T-1, T）
    if window_sec_indices is not None and len(window_sec_indices) == 5:
        labels = ["-4", "-3", "-2", "-1", "T"]
        colors = [(200, 100, 200), (180, 120, 200), (160, 140, 200), (140, 160, 200), (120, 180, 200)]  # 紫色系渐变
        for i, (win_sec, label, color) in enumerate(zip(window_sec_indices, labels, colors)):
            if 0 <= win_sec < total_secs:
                if total_secs > 1:
                    wx = chart_x0 + int(win_sec / (total_secs - 1) * chart_w)
                else:
                    wx = chart_x0
                # 画竖线标记窗口帧位置（如果和当前秒不重叠）
                if abs(wx - cx) > 2:  # 避免和红色线重叠
                    draw.line([(wx, chart_y0), (wx, chart_y1)], fill=color, width=1)
                    # 在顶部标记标签
                    try:
                        font_small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 10)
                    except Exception:
                        font_small = font
                    draw.text((wx - 8, chart_y0 + 2), label, fill=color, font=font_small)

    # 底部文本区域起点：紧跟在折线图下方再向下 15px，避免遮挡并留出更多空隙
    bottom_text_y0 = chart_y1 + 25

    # 文本：当前预测 & GT
    cur_pred = float(pred_progress[current_sec]) if current_sec < len(pred_progress) else 0.0
    if gt_progress is not None and current_sec < len(gt_progress):
        cur_gt = float(gt_progress[current_sec])
        text = f"t={current_sec}s  P_pred={cur_pred:.2%}  P_gt={cur_gt:.2%}"
    else:
        text = f"t={current_sec}s  P_pred={cur_pred:.2%}"
    draw.text((pad_l, bottom_text_y0), text, fill=(120, 80, 20), font=font_bold)

    # Interval 预测 / GT 对比
    # 从蓝色线的趋势计算当前秒的 interval delta（当前秒相对于前一秒的变化）
    line_y = bottom_text_y0 + 24
    if current_sec > 0 and current_sec < len(pred_progress):
        # 计算当前秒相对于前一秒的 progress 变化
        prev_progress = float(pred_progress[current_sec - 1])
        curr_progress = float(pred_progress[current_sec])
        delta_progress = curr_progress - prev_progress
        eps = 1e-3
        if delta_progress > eps:
            delta_pred_curr = 1
        elif delta_progress < -eps:
            delta_pred_curr = -1
        else:
            delta_pred_curr = 0
        # 显示窗口内的 4 个 interval deltas，但标注当前秒的 delta
        if interval_predictions is not None and len(interval_predictions) == 4:
            iv_pred_str = " ".join([f"{p:+d}" for p in interval_predictions])
            # 在最后添加当前秒的 delta（从蓝色线趋势计算）
            draw.text((pad_l, line_y), f"Δ_pred: {iv_pred_str} (curr:{delta_pred_curr:+d})", fill=(40, 120, 240), font=font)
        else:
            draw.text((pad_l, line_y), f"Δ_pred: curr:{delta_pred_curr:+d}", fill=(40, 120, 240), font=font)
        line_y += 18
    elif interval_predictions is not None:
        iv_pred = " ".join([f"{p:+d}" for p in interval_predictions])
        draw.text((pad_l, line_y), f"Δ_pred: {iv_pred}", fill=(40, 120, 240), font=font)
        line_y += 18
    
    # GT interval deltas：从 GT progress 计算当前秒的变化
    if interval_targets is not None and len(interval_targets) == 4:
        iv_gt_str = " ".join([f"{p:+d}" for p in interval_targets])
        # 从 GT progress 计算当前秒的 delta
        if gt_progress is not None and current_sec > 0 and current_sec < len(gt_progress):
            prev_gt = float(gt_progress[current_sec - 1])
            curr_gt = float(gt_progress[current_sec])
            delta_gt_curr = curr_gt - prev_gt
            eps = 1e-3
            if delta_gt_curr > eps:
                delta_gt_curr_cls = 1
            elif delta_gt_curr < -eps:
                delta_gt_curr_cls = -1
            else:
                delta_gt_curr_cls = 0
            draw.text((pad_l, line_y), f"Δ_gt:   {iv_gt_str} (curr:{delta_gt_curr_cls:+d})", fill=(10, 170, 60), font=font)
        else:
            draw.text((pad_l, line_y), f"Δ_gt:   {iv_gt_str}", fill=(10, 170, 60), font=font)
        line_y += 18

    # Success flag: 预测和GT对比
    if cls_prediction is not None:
        s_color_pred = (0, 150, 0) if cls_prediction == 1 else (180, 0, 0)
        s_text_pred = "✓ Done" if cls_prediction == 1 else "✗ In progress"
        draw.text((pad_l, line_y), f"Done_pred: {s_text_pred}", fill=s_color_pred, font=font)
        line_y += 18
    if cls_target is not None:
        s_color_gt = (0, 150, 0) if cls_target == 1 else (180, 0, 0)
        s_text_gt = "✓ Done" if cls_target == 1 else "✗ In progress"
        draw.text((pad_l, line_y), f"Done_gt:   {s_text_gt}", fill=s_color_gt, font=font)

    return np.array(panel)


def run_episode_inference(
    model: Any,
    dataset: LeRobotDataset,
    preprocessor: Any,
    config: Any,
    episode_idx: int,
    inference_stride: int = 5,
    image_key: str = "observation.images.cam_high",
    device: str = "cuda",
) -> tuple[list[dict], np.ndarray]:
    """Run inference on a single episode with visualization.
    
    Returns:
        Tuple of (inference_results, frame_progress_array)
    """
    model.eval()
    
    # Get episode boundaries
    ep_start = dataset.meta.episodes[episode_idx]["dataset_from_index"]
    ep_end = dataset.meta.episodes[episode_idx]["dataset_to_index"]
    episode_length = ep_end - ep_start
    
    logger.info(f"Episode {episode_idx}: frames {ep_start} to {ep_end} (length: {episode_length})")
    
    # 创建原始数据集（无 delta_timestamps）用于读取 GT progress
    raw_dataset_for_gt = LeRobotDataset(repo_id=dataset.repo_id)
    
    inference_results = []
    inference_frame_indices = list(range(ep_start, ep_end, inference_stride))
    
    # Add last frame if not included
    if (ep_end - 1) not in inference_frame_indices:
        inference_frame_indices.append(ep_end - 1)
    
    with torch.no_grad():
        for frame_idx in tqdm(inference_frame_indices, desc=f"Episode {episode_idx}"):
            # Get sample from dataset
            sample = dataset[frame_idx]
            
            # Remove action (not needed for inference) - AddBatchDimensionProcessorStep will handle batching
            from lerobot.utils.constants import ACTION
            batch = {k: v for k, v in sample.items() if k != ACTION}
            
            # Preprocess - AddBatchDimensionProcessorStep will add batch dimension automatically
            processed_batch = preprocessor(batch)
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
                state_features = pad_state_to_max_dim(state_features, config.max_state_dim)
            
            if lengths is None:
                lengths = torch.full((B,), T, dtype=torch.int32, device=device)
            else:
                lengths = lengths.to(device)
            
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
            
            # Convert to predictions
            interval_probs = F.softmax(interval_logits, dim=-1)
            interval_preds = interval_logits.argmax(dim=-1) - 1  # Map {0,1,2} to {-1,0,1}
            cls_probs = torch.sigmoid(cls_logits)
            cls_preds = (cls_probs > 0.5).long()
            
            # 计算窗口内的帧索引 [T-4, T-3, T-2, T-1, T]
            n_history = getattr(config, "n_history_steps", 4)
            frame_gap = getattr(config, "frame_gap", 30)
            window_frame_indices = []
            for step in range(n_history, -1, -1):  # 4,3,2,1,0 → [-4s..0]
                delta = -step * frame_gap
                target_idx = frame_idx + delta
                clamped_idx = max(ep_start, min(ep_end - 1, target_idx))
                window_frame_indices.append(clamped_idx)
            
            # 从 GT progress 计算 interval targets（而不是从 processor 获取）
            # 使用原始数据集（无 delta_timestamps）读取 progress
            interval_targets_list = []
            eps = 1e-3
            for i in range(n_history):
                idx0 = window_frame_indices[i]
                idx1 = window_frame_indices[i + 1]
                try:
                    sample0 = raw_dataset_for_gt[idx0]
                    sample1 = raw_dataset_for_gt[idx1]
                    p0 = sample0.get("progress", 0.0)
                    p1 = sample1.get("progress", 0.0)
                    if isinstance(p0, torch.Tensor):
                        p0 = float(p0.item())
                    if isinstance(p1, torch.Tensor):
                        p1 = float(p1.item())
                    d_p = p1 - p0
                    if d_p > eps:
                        cls = 1
                    elif d_p < -eps:
                        cls = -1
                    else:
                        cls = 0
                    interval_targets_list.append(cls)
                except Exception:
                    interval_targets_list.append(0)

            # Store result
            result = {
                "frame_index": frame_idx,
                "episode_index": episode_idx,
                "interval_predictions": interval_preds[0].cpu().numpy().tolist(),
                "interval_probs": interval_probs[0].cpu().numpy().tolist(),
                "cls_prob": float(cls_probs[0].cpu().item()),
                "cls_prediction": int(cls_preds[0].cpu().item()),
                "interval_targets": interval_targets_list,
                "window_frame_indices": window_frame_indices,  # 记录窗口内的帧索引
            }
            inference_results.append(result)
    
    # Compute per-frame progress via cumulative delta accumulation + normalization
    frame_progress = build_cumulative_progress(inference_results, episode_length, inference_stride)

    return inference_results, frame_progress


def create_visualization_video(
    dataset: LeRobotDataset,
    episode_idx: int,
    frame_progress: np.ndarray,
    inference_results: list[dict],
    output_dir: Path,
    image_key: str = "observation.images.cam_high",
    inference_stride: int = 150,
    fps: int = 30,
    vis_fps: int = 1,
):
    """Create visualization video: 1 frame per second, left=camera, right=progress chart.

    Args:
        dataset: Dataset with delta_timestamps (used only for episode metadata).
        episode_idx: Episode to visualize.
        frame_progress: Per-frame progress array (episode_length,).
        inference_results: List of per-inference-step result dicts.
        output_dir: Where to save outputs.
        image_key: Dataset key for camera images.
        inference_stride: Frames between inference steps (used for nearest-result lookup).
        fps: Original video fps (used to sample 1 frame/sec = every `fps` frames).
        vis_fps: Output video fps (default 1 = 1 frame per second in real time,
                 set higher e.g. 5 to play back faster).
    """
    ep_start = dataset.meta.episodes[episode_idx]["dataset_from_index"]
    ep_end = dataset.meta.episodes[episode_idx]["dataset_to_index"]
    episode_length = ep_end - ep_start

    # Sample one representative frame per second
    sec_frame_indices = list(range(0, episode_length, fps))  # local indices
    total_secs = len(sec_frame_indices)

    # 每秒预测进度（从逐帧预测下采样）
    sec_pred_progress = np.array([float(frame_progress[i]) for i in sec_frame_indices], dtype=np.float32)

    # Build nearest-inference-result lookup (by local frame index)
    infer_local = np.array([r["frame_index"] - ep_start for r in inference_results], dtype=np.int32)
    infer_interval_preds = [r.get("interval_predictions") for r in inference_results]
    infer_interval_targets = [r.get("interval_targets") for r in inference_results]
    infer_cls_preds = [r.get("cls_prediction") for r in inference_results]
    infer_window_indices = [r.get("window_frame_indices") for r in inference_results]  # 窗口帧索引
    
    # 将所有推理关键帧转换为秒数（用于在图上标记）
    inference_keyframe_secs = []
    for result in inference_results:
        keyframe_frame_idx = result["frame_index"]
        keyframe_local_idx = keyframe_frame_idx - ep_start
        # 找到对应的秒数（向下取整）
        keyframe_sec = keyframe_local_idx // fps
        # 确保在 [0, total_secs-1] 范围内
        if 0 <= keyframe_sec < total_secs:
            inference_keyframe_secs.append(keyframe_sec)
    inference_keyframe_secs = sorted(set(inference_keyframe_secs))  # 去重并排序

    # Build a raw dataset (no delta_timestamps) for single-frame loading + GT progress 读取
    raw_dataset = LeRobotDataset(repo_id=dataset.repo_id)
    # 每秒 GT progress（直接从数据集的 progress 列读取）
    sec_gt_progress_list: list[float] = []
    for local_idx in sec_frame_indices:
        frame_idx = ep_start + local_idx
        sample = raw_dataset[frame_idx]
        gt_p = sample.get("progress", None)
        if isinstance(gt_p, torch.Tensor):
            gt_p = float(gt_p.item())
        elif gt_p is None:
            gt_p = 0.0
        else:
            gt_p = float(gt_p)
        sec_gt_progress_list.append(gt_p)
    sec_gt_progress = np.array(sec_gt_progress_list, dtype=np.float32)

    vis_dir = output_dir / f"episode_{episode_idx:04d}"
    vis_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Creating {total_secs} visualization frames (1/sec) for episode {episode_idx}...")

    for sec_idx, local_idx in enumerate(tqdm(sec_frame_indices, desc="Creating frames")):
        frame_idx = ep_start + local_idx

        # --- load single raw frame ---
        sample = raw_dataset[frame_idx]
        image = normalize_image_to_hwc(sample[image_key])
        H, W = image.shape[:2]

        # 对于当前秒（T），计算窗口内的 5 个秒数索引：[T-4, T-3, T-2, T-1, T]
        # T 是当前秒（sec_idx），窗口是 [sec_idx-4, sec_idx-3, sec_idx-2, sec_idx-1, sec_idx]
        window_sec_indices = []
        for offset in range(-4, 1):  # -4, -3, -2, -1, 0
            win_sec = sec_idx + offset
            # 确保在 [0, total_secs-1] 范围内
            win_sec = max(0, min(win_sec, total_secs - 1))
            window_sec_indices.append(win_sec)
        
        # Δ_pred：直接从蓝色线的趋势计算（推理后得到的 dense progress）
        # 计算窗口内相邻秒数之间的 progress 差值：[T-4→T-3, T-3→T-2, T-2→T-1, T-1→T]
        interval_preds = []
        for i in range(len(window_sec_indices) - 1):
            sec0 = window_sec_indices[i]      # T-4, T-3, T-2, T-1
            sec1 = window_sec_indices[i + 1]  # T-3, T-2, T-1, T
            if sec0 < len(sec_pred_progress) and sec1 < len(sec_pred_progress):
                p0 = float(sec_pred_progress[sec0])
                p1 = float(sec_pred_progress[sec1])
                delta_p = p1 - p0
                eps = 1e-3
                if delta_p > eps:
                    interval_preds.append(1)
                elif delta_p < -eps:
                    interval_preds.append(-1)
                else:
                    interval_preds.append(0)
            else:
                interval_preds.append(0)
        
        # GT interval targets：从 GT progress 计算相邻秒数之间的差值
        interval_tgts = []
        for i in range(len(window_sec_indices) - 1):
            sec0 = window_sec_indices[i]
            sec1 = window_sec_indices[i + 1]
            if sec_gt_progress is not None and sec0 < len(sec_gt_progress) and sec1 < len(sec_gt_progress):
                p0_gt = float(sec_gt_progress[sec0])
                p1_gt = float(sec_gt_progress[sec1])
                delta_p_gt = p1_gt - p0_gt
                eps = 1e-3
                if delta_p_gt > eps:
                    interval_tgts.append(1)
                elif delta_p_gt < -eps:
                    interval_tgts.append(-1)
                else:
                    interval_tgts.append(0)
            else:
                interval_tgts.append(0)
        
        # 获取当前秒的 cls_prediction（用于 Done 显示）
        nearest_pos = int(np.argmin(np.abs(infer_local - local_idx)))
        cls_pred = infer_cls_preds[nearest_pos]
        
        # 从 GT progress 推导 GT success（类似 build_udrm_targets 的逻辑）
        cls_target = None
        if sec_gt_progress is not None and sec_idx < len(sec_gt_progress):
            gt_p = float(sec_gt_progress[sec_idx])
            success_eps = 1e-3
            cls_target = 1 if gt_p >= (1.0 - success_eps) else 0

        # --- draw progress chart panel (same height as image) ---
        chart_panel = draw_progress_chart(
            pred_progress=sec_pred_progress,
            gt_progress=sec_gt_progress,
            current_sec=sec_idx,
            total_secs=total_secs,
            height=H,
            width=900,  # 增加宽度以拉长 X 轴，更清楚地看到前后帧的变化
            interval_predictions=interval_preds,
            interval_targets=interval_tgts,
            cls_prediction=cls_pred,
            cls_target=cls_target,
            window_sec_indices=window_sec_indices,  # 窗口内的秒数索引 [T-4, T-3, T-2, T-1, T]
            inference_keyframe_secs=inference_keyframe_secs,  # 所有推理关键帧的秒数索引
        )

        # --- annotate frame with time + current progress value ---
        frame_img = Image.fromarray(image)
        draw = ImageDraw.Draw(frame_img)
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
        except Exception:
            font = ImageFont.load_default()
        draw.text((10, 10), f"t={sec_idx}s  frame={frame_idx}", fill=(255, 255, 80), font=font)

        # --- horizontal concat: [camera | chart] ---
        combined = np.concatenate([np.array(frame_img), chart_panel], axis=1)

        frame_path = vis_dir / f"frame-{sec_idx:06d}.png"
        Image.fromarray(combined).save(frame_path)

    # Encode to video at vis_fps
    video_path = output_dir / f"episode_{episode_idx:04d}_visualization.mp4"
    logger.info(f"Encoding video ({total_secs} frames @ {vis_fps}fps) to {video_path}")

    from lerobot.datasets.video_utils import encode_video_frames

    encode_video_frames(
        imgs_dir=vis_dir,
        video_path=video_path,
        fps=vis_fps,
        vcodec="h264",
        overwrite=True,
    )

    logger.info(f"Video saved to {video_path}")
    return video_path


def main():
    parser = argparse.ArgumentParser(description="Visualization inference for SARM-UDRM")
    parser.add_argument("--checkpoint_path", type=str, required=True, help="Checkpoint path")
    parser.add_argument("--dataset.repo_id", type=str, required=True, dest="dataset_repo_id", help="Dataset ID")
    parser.add_argument("--output_dir", type=str, default="./inference_visualization", help="Output directory")
    parser.add_argument("--episode_idx", type=int, default=0, help="Episode index to visualize")
    parser.add_argument("--inference_stride", type=int, default=150, help="Inference every N frames (150=5s@30fps)")
    parser.add_argument("--image_key", type=str, default="observation.images.cam_high", help="Image key")
    parser.add_argument("--device", type=str, default="cuda", help="Device")
    parser.add_argument("--fps", type=int, default=30, help="Original video FPS")
    parser.add_argument("--vis_fps", type=int, default=5, help="Output visualization video FPS (frames are 1/sec, vis_fps controls playback speed)")
    
    args = parser.parse_args()
    
    # Load model
    model, dataset, preprocessor, config = load_model_and_processors(
        args.checkpoint_path, args.dataset_repo_id, args.device
    )
    
    # Run inference
    inference_results, frame_progress = run_episode_inference(
        model=model,
        dataset=dataset,
        preprocessor=preprocessor,
        config=config,
        episode_idx=args.episode_idx,
        inference_stride=args.inference_stride,
        image_key=args.image_key,
        device=args.device,
    )
    
    # Create visualization
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    video_path = create_visualization_video(
        dataset=dataset,
        episode_idx=args.episode_idx,
        frame_progress=frame_progress,
        inference_results=inference_results,
        output_dir=output_dir,
        image_key=args.image_key,
        inference_stride=args.inference_stride,
        fps=args.fps,
        vis_fps=args.vis_fps,
    )
    
    # Save results
    results_path = output_dir / f"episode_{args.episode_idx:04d}_results.json"
    with open(results_path, "w") as f:
        json.dump(
            {
                "episode_idx": args.episode_idx,
                "inference_results": inference_results,
                "frame_progress": frame_progress.tolist(),
            },
            f,
            indent=2,
        )
    
    logger.info(f"\n{'='*60}")
    logger.info("Visualization complete!")
    logger.info(f"Video: {video_path}")
    logger.info(f"Results: {results_path}")
    logger.info(f"{'='*60}")


if __name__ == "__main__":
    main()
