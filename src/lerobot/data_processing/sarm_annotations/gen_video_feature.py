#!/usr/bin/env python

"""
Offline CLIP encoding for v3.0 LeRobot datasets.

目标：一次性离线预编码视觉特征，把每一帧的 CLIP embedding 写入 v3 数据集，
     后续训练 SARM-UDRM 时可以直接读取 `observation.video_features`，避免在线跑 CLIP。

整体流程（参考 progress_annotation.py 的结构）：
  1. 从 HF_LEROBOT_HOME / repo_id 加载 v3 数据集。
  2. 用 LeRobotDataset 顺序遍历所有 frame（按全局 index），根据 image_key 取出图像。
  3. 使用 openai/clip-vit-base-patch32 对每一帧做特征提取，得到 (total_frames, 512) 的特征矩阵。
  4. 遍历 data/**.parquet，按其中的 'index' 列，把对应行的 CLIP 特征写入
     新列（默认：'observation.video_features'），并覆盖 parquet。
  5. 更新 meta/info.json，增加该 feature 的 schema 声明：
       "observation.video_features": {"dtype": "float32", "shape": [512], ...}
"""

import argparse
import json
from pathlib import Path
from typing import List

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.constants import HF_LEROBOT_HOME


def load_dataset(repo_id: str) -> LeRobotDataset:
    """Load a local v3 LeRobotDataset for offline encoding."""
    # 注意：这里不显式传 root，让 LeRobotDataset 使用
    # HF_LEROBOT_HOME / repo_id 作为数据集根目录。
    # 这样就会在 `${HF_LEROBOT_HOME}/${repo_id}/meta/info.json` 下找本地元数据，
    # 不会错误地去 `${HF_LEROBOT_HOME}/meta/info.json` 或访问 Hub。
    ds = LeRobotDataset(
        repo_id,
        delta_timestamps=None,  # 单帧采样
        download_videos=True,
    )
    return ds


def to_pil_image(img) -> Image.Image:
    """Convert a variety of image formats (Tensor / np / PIL) to a 3-channel PIL.Image."""
    if isinstance(img, Image.Image):
        pil = img
    else:
        import numpy as np

        arr = np.array(img) if not isinstance(img, np.ndarray) else img

        # 支持 CHW / HWC
        if arr.ndim == 3 and arr.shape[0] in (1, 3):  # CHW
            arr = arr.transpose(1, 2, 0)

        # 单通道扩展到 3 通道
        if arr.ndim == 3 and arr.shape[-1] == 1:
            arr = np.repeat(arr, 3, axis=-1)

        if arr.dtype != np.uint8:
            if arr.max() <= 1.0:
                arr = (arr * 255).astype(np.uint8)
            else:
                arr = arr.astype(np.uint8)

        pil = Image.fromarray(arr)

    # 部分数据可能是灰度图，转成 RGB
    if pil.mode != "RGB":
        pil = pil.convert("RGB")
    return pil


def encode_all_frames(
    ds: LeRobotDataset,
    image_key: str,
    batch_size: int,
    device: str,
) -> np.ndarray:
    """Encode all frames in the dataset into CLIP embeddings.

    Args:
        ds: LeRobotDataset (v3) 对象。
        image_key: 图像键，例如 'observation.images.cam_high'。
        batch_size: 每次送入 CLIP 的帧数。
        device: 'cuda' 或 'cpu'。

    Returns:
        features: 形状为 (total_frames, 512) 的 float32 矩阵。
    """
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", use_fast=True)

    device_t = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(device_t)
    model.eval()

    total_frames = ds.meta.total_frames
    feats = np.zeros((total_frames, model.config.projection_dim), dtype=np.float32)

    indices = np.arange(total_frames)
    num_batches = (total_frames + batch_size - 1) // batch_size

    print(f"Total frames: {total_frames}, batches: {num_batches}, batch_size: {batch_size}")

    with torch.no_grad():
        for b in range(num_batches):
            start = b * batch_size
            end = min((b + 1) * batch_size, total_frames)
            batch_idxs: List[int] = indices[start:end].tolist()

            imgs: List[Image.Image] = []
            for idx in batch_idxs:
                item = ds[idx]

                # LeRobotDataset 的返回可能是扁平 dict，也可能是嵌套。
                if image_key in item:
                    img_raw = item[image_key]
                else:
                    # 尝试嵌套 'observation' 风格
                    obs = item.get("observation", item)
                    # image_key 形如 'observation.images.cam_high'
                    key_parts = image_key.split(".")
                    tmp = obs
                    for k in key_parts[1:]:  # 跳过第一个 'observation'
                        if isinstance(tmp, dict):
                            tmp = tmp.get(k)
                        else:
                            tmp = None
                            break
                    img_raw = tmp

                if img_raw is None:
                    raise KeyError(f"Image key '{image_key}' not found in dataset item {idx}.")

                imgs.append(to_pil_image(img_raw))

            inputs = processor(images=imgs, return_tensors="pt")
            inputs = {k: v.to(device_t) for k, v in inputs.items()}

            emb = model.get_image_features(**inputs)  # (B, 512)
            emb = emb.cpu().numpy().astype(np.float32)

            feats[start:end] = emb

            if (b + 1) % 10 == 0 or (b + 1) == num_batches:
                print(f"Encoded batch {b+1}/{num_batches}")

    return feats


def annotate_data_files_with_video_features(
    root: Path,
    all_features: np.ndarray,
    feature_key: str = "observation.video_features",
) -> None:
    """Add per-frame CLIP video features to all data parquet files in the dataset.

    我们复用 progress_annotation 的模式：
      - 依赖每个 data parquet 里的 'index' 列（0..total_frames-1）。
      - 对于每一行，根据 index 把 all_features[index] 写入新列 feature_key。
    """
    data_dir = root / "data"
    parquet_files = sorted(data_dir.rglob("file-*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No data parquet files found under {data_dir}")

    total_frames = len(all_features)

    for path in parquet_files:
        table = pq.read_table(path)
        cols = table.column_names
        if "index" not in cols:
            raise KeyError(f"'index' column not found in {path}")

        df = table.to_pandas()
        if df["index"].max() >= total_frames:
            raise ValueError(
                f"Data file {path} has index max={df['index'].max()} >= total_frames={total_frames}."
            )

        indices = df["index"].to_numpy()

        # Map global index -> video_features
        # all_features: (N, D) => df[feature_key]: (len(df), D) as list/array
        # pandas 不直接支持 2D ndarray 作为一列时的一些操作，这里直接写回 parquet 让
        # Arrow 处理为 fixed-size list。
        df[feature_key] = list(all_features[indices])

        df.to_parquet(path, index=False)
        print(f"Updated {path} with column '{feature_key}'.")


def update_info_json_with_video_feature(
    root: Path,
    feature_key: str = "observation.video_features",
    dim: int = 512,
) -> None:
    """在 meta/info.json 里注册 video_features 特征."""
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"info.json not found at {info_path}")

    with info_path.open("r") as f:
        info = json.load(f)

    features = info.get("features", {})
    fps = info.get("fps", 30)

    if feature_key in features:
        print(f"Feature '{feature_key}' already exists in info.json, skipping.")
    else:
        features[feature_key] = {
            "dtype": "float32",
            "shape": [dim],
            "names": None,
            "fps": fps,
        }
        info["features"] = features
        with info_path.open("w") as f:
            json.dump(info, f, indent=4)
        print(f"Added feature '{feature_key}' to info.json.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-compute CLIP video_features for a v3 LeRobot dataset.")
    parser.add_argument(
        "--repo-id",
        type=str,
        required=True,
        help="Dataset repo id (under HF_LEROBOT_HOME).",
    )
    parser.add_argument(
        "--image-key",
        type=str,
        default="observation.images.cam_high",
        help="Image key to encode (default: 'observation.images.cam_high').",
    )
    parser.add_argument(
        "--feature-key",
        type=str,
        default="observation.video_features",
        help="Name of the feature column to add (default: 'observation.video_features').",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Batch size for CLIP encoding (frames per batch, default: 256).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device for CLIP encoding (default: 'cuda').",
    )

    args = parser.parse_args()

    root = Path(HF_LEROBOT_HOME) / args.repo_id
    print(f"Dataset root: {root}")

    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {root}")

    print("Loading dataset...")
    ds = load_dataset(args.repo_id)
    print(f"Loaded dataset with {ds.meta.total_frames} frames.")

    print("Encoding all frames with CLIP...")
    all_features = encode_all_frames(
        ds,
        image_key=args.image_key,
        batch_size=args.batch_size,
        device=args.device,
    )

    print("Writing video_features to data parquet files...")
    annotate_data_files_with_video_features(
        root,
        all_features,
        feature_key=args.feature_key,
    )
    print("Done attaching video_features to dataset.")

    print("Updating meta/info.json with video_features schema...")
    update_info_json_with_video_feature(root, feature_key=args.feature_key, dim=all_features.shape[1])
    print("All done.")


if __name__ == "__main__":
    main()

