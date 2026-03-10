#!/usr/bin/env python

"""
Add per-frame progress values to an existing v3.0 LeRobot dataset.

Use case in this project:
    - Dataset repo_id: 20251204_20251218_01_4090_pick10_progress_e2e_all
    - External JSON:   /limx/tos/users/aiming/data_20260126/pick_json/normal_stage_episodes_10_progress.json

The JSON file is expected to be a list of length `num_episodes`, where each
entry has the following structure:

{
  "episode_id": 0,
  ...,
  "progress": {
    "episode_index": 0,
    "progress": [p_0, p_1, ..., p_{T-1}]
  }
}

and:
    - len(progress["progress"]) == episodes_df.loc[episode_index, "length"]
    - Sum over all episodes equals the total number of frames in the dataset.

This script will:
  1. Load the v3.0 dataset from HF_LEROBOT_HOME / repo_id
  2. Load the JSON progress file
  3. Concatenate all per-episode progress lists into one array ordered by
     (episode_index increasing, then frame_index increasing)
  4. For each data parquet file, add a new column (default: "progress")
     aligned with the global frame "index" column
  5. Overwrite the parquet files in-place

NOTE: This script assumes the v3.0 dataset has been fully converted and that
      the episodes metadata (`meta/episodes/**.parquet`) and data files
      (`data/**.parquet`) are consistent.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from lerobot.utils.constants import HF_LEROBOT_HOME


def load_episode_lengths(root: Path) -> pd.DataFrame:
    """Load v3.0 episodes metadata and return a DataFrame with per-episode lengths.

    We assume a standard v3 layout:
        meta/episodes/chunk-XXX/file-YYY.parquet
    """
    episodes_dir = root / "meta" / "episodes"
    parquet_files = sorted(episodes_dir.rglob("file-*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No episodes parquet found under {episodes_dir}")

    dfs = [pd.read_parquet(p) for p in parquet_files]
    episodes_df = pd.concat(dfs, ignore_index=True)

    if "episode_index" not in episodes_df or "length" not in episodes_df:
        raise KeyError("Episodes metadata must contain 'episode_index' and 'length' columns.")

    episodes_df = episodes_df.sort_values("episode_index").reset_index(drop=True)
    return episodes_df[["episode_index", "length"]]


def load_progress_json(json_path: Path) -> list[dict]:
    """Load the external JSON file containing per-episode progress."""
    with json_path.open("r") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(f"Expected a list at top-level in {json_path}, got {type(data)}.")
    return data


def build_global_progress(episodes_df: pd.DataFrame, json_data: list[dict]) -> np.ndarray:
    """Concatenate per-episode progress lists into a global array.

    Order: increasing episode_index, then frame order within each episode.
    """
    num_eps_meta = len(episodes_df)
    num_eps_json = len(json_data)
    if num_eps_meta != num_eps_json:
        raise ValueError(f"JSON episodes ({num_eps_json}) != dataset episodes ({num_eps_meta}).")

    # JSON 已经按位置对齐，直接按位置匹配，不进行排序
    # 第一个 JSON 条目对应第一个 meta 条目，第二个对应第二个，以此类推
    all_progress: list[float] = []
    for i, (row, ep_json) in enumerate(zip(episodes_df.itertuples(index=False), json_data, strict=True)):
        ep_idx_meta = int(row.episode_index)
        ep_len_meta = int(row.length)

        ep_idx_json = int(ep_json.get("progress", {}).get("episode_index", ep_json.get("episode_id", -1)))
        
        prog_list = ep_json.get("progress", {}).get("progress", None)
        if prog_list is None:
            raise ValueError(f"Missing 'progress.progress' for episode at position {i} (JSON episode_index={ep_idx_json}) in JSON.")

        if len(prog_list) != ep_len_meta:
            raise ValueError(
                f"Progress length mismatch for episode {ep_idx_meta}: "
                f"json len={len(prog_list)}, meta length={ep_len_meta}."
            )

        all_progress.extend(prog_list)

    total_meta_frames = int(episodes_df["length"].sum())
    if len(all_progress) != total_meta_frames:
        raise ValueError(
            f"Total progress entries ({len(all_progress)}) != sum of episode lengths ({total_meta_frames})."
        )

    return np.asarray(all_progress, dtype=np.float32)


def compute_progress_gain(
    all_progress: np.ndarray,
    episodes_df: pd.DataFrame,
    n_history_steps: int = 4,
    frame_gap: int = 30,
) -> np.ndarray:
    """Compute per-frame causal progress gain (ΔP) for the UDRM window.

    For each frame t (the current frame), the gain is defined as:
        ΔP_t = P(t) - P(t - n_history_steps * frame_gap)

    This measures how much progress was made from the oldest history
    frame to the current frame. The history start is clamped to the
    episode boundary.

    Example (n_history_steps=4, frame_gap=30 → 4 seconds of history):
        ΔP = P(frame_300) - P(frame_180)

    Args:
        all_progress: Global progress array of shape (total_frames,).
        episodes_df: DataFrame with 'episode_index' and 'length' columns.
        n_history_steps: Number of history steps (default: 4).
        frame_gap: Frame gap between observation samples (default: 30).

    Returns:
        Array of shape (total_frames,) with per-frame progress gains.
    """
    total_frames = len(all_progress)
    gains = np.zeros(total_frames, dtype=np.float32)
    lookback = n_history_steps * frame_gap  # e.g. 4 * 30 = 120 frames = 4s

    ep_start = 0
    for row in episodes_df.itertuples(index=False):
        ep_len = int(row.length)
        ep_end = ep_start + ep_len  # exclusive

        for i in range(ep_len):
            global_idx = ep_start + i
            # History start, clamped to episode boundary
            history_idx = max(ep_start, global_idx - lookback)
            # ΔP = P(current) - P(oldest_history)
            gains[global_idx] = all_progress[global_idx] - all_progress[history_idx]

        ep_start = ep_end

    return gains


def annotate_data_files_with_progress(
    root: Path,
    all_progress: np.ndarray,
    progress_gain: np.ndarray | None = None,
    key: str = "progress",
    gain_key: str = "progress_gain",
) -> None:
    """Add per-frame progress (and optionally progress_gain) columns to data parquet files.

    We rely on the global 'index' column in data files, which ranges from
    0..total_frames-1. We map each row's index to the corresponding values.
    """
    data_dir = root / "data"
    parquet_files = sorted(data_dir.rglob("file-*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No data parquet files found under {data_dir}")

    total_frames = len(all_progress)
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

        # Map global index -> progress
        df[key] = all_progress[indices]

        # Map global index -> progress_gain
        if progress_gain is not None:
            df[gain_key] = progress_gain[indices]

        # Overwrite parquet file with the new column
        df.to_parquet(path, index=False)
        cols_added = f"'{key}'" + (f", '{gain_key}'" if progress_gain is not None else "")
        print(f"Updated {path} with columns {cols_added}.")


def update_info_json(root: Path, keys: list[str] | None = None) -> None:
    """Add feature declarations to meta/info.json for all given keys.

    This ensures LeRobotDataset can load the dataset without a schema mismatch
    (CastError due to column names not matching).
    """
    if keys is None:
        keys = ["progress"]

    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"info.json not found at {info_path}")

    with info_path.open("r") as f:
        info = json.load(f)

    features = info.get("features", {})
    fps = info.get("fps", 30)
    updated = False

    for key in keys:
        if key in features:
            print(f"Feature '{key}' already exists in info.json, skipping.")
            continue
        features[key] = {
            "dtype": "float32",
            "shape": [1],
            "names": None,
            "fps": fps,
        }
        updated = True
        print(f"Added feature '{key}' to info.json.")

    if updated:
        info["features"] = features
        with info_path.open("w") as f:
            json.dump(info, f, indent=4)


def main() -> None:
    parser = argparse.ArgumentParser(description="Attach per-frame progress to a v3 LeRobot dataset.")
    parser.add_argument(
        "--repo-id",
        type=str,
        required=True,
        help="Dataset repo id (used under HF_LEROBOT_HOME).",
    )
    parser.add_argument(
        "--json-path",
        type=str,
        required=True,
        help="Path to JSON file containing per-episode progress.",
    )
    parser.add_argument(
        "--key",
        type=str,
        default="progress",
        help="Name of the progress column (default: 'progress').",
    )
    parser.add_argument(
        "--gain-key",
        type=str,
        default="progress_gain",
        help="Name of the progress gain column (default: 'progress_gain').",
    )
    parser.add_argument(
        "--n-history-steps",
        type=int,
        default=4,
        help="Number of history steps for causal gain window (default: 4).",
    )
    parser.add_argument(
        "--frame-gap",
        type=int,
        default=30,
        help="Frame gap between observation samples (default: 30 = 1s at 30fps).",
    )
    parser.add_argument(
        "--no-gain",
        action="store_true",
        help="Skip computing progress_gain (only write absolute progress).",
    )

    args = parser.parse_args()

    root = Path(HF_LEROBOT_HOME) / args.repo_id
    json_path = Path(args.json_path)

    print(f"Dataset root: {root}")
    print(f"Progress JSON: {json_path}")

    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {root}")
    if not json_path.is_file():
        raise FileNotFoundError(f"JSON file not found: {json_path}")

    episodes_df = load_episode_lengths(root)
    print(f"Loaded {len(episodes_df)} episodes from meta/episodes.")

    json_data = load_progress_json(json_path)
    print(f"Loaded {len(json_data)} JSON entries.")

    all_progress = build_global_progress(episodes_df, json_data)
    print(f"Built global progress array of length {len(all_progress)}.")

    # Compute progress gain ΔP for each frame
    progress_gain = None
    if not args.no_gain:
        progress_gain = compute_progress_gain(
            all_progress, episodes_df,
            n_history_steps=args.n_history_steps,
            frame_gap=args.frame_gap,
        )
        print(
            f"Computed progress_gain: min={progress_gain.min():.4f}, "
            f"max={progress_gain.max():.4f}, mean={progress_gain.mean():.4f}"
        )

    annotate_data_files_with_progress(
        root, all_progress,
        progress_gain=progress_gain,
        key=args.key,
        gain_key=args.gain_key,
    )
    print("Done attaching progress columns to dataset.")

    # Update info.json
    feature_keys = [args.key]
    if not args.no_gain:
        feature_keys.append(args.gain_key)
    update_info_json(root, keys=feature_keys)
    print("Updated meta/info.json.")


if __name__ == "__main__":
    main()


