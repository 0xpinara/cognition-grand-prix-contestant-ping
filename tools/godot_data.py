"""Shared helpers: iterate Godot frames from the garage dataset by split and segment."""
import json
from pathlib import Path

import numpy as np


def load_manifest(dataset: Path) -> dict:
    return json.loads((dataset / "manifest.json").read_text())


def shard_rows(dataset: Path, split: str, segments: set[str]):
    manifest = load_manifest(dataset)
    allowed = set(manifest["split"][split]["shards"])
    for row in manifest["shards"]:
        if (row["path"] in allowed and row["segment_type"] in segments
                and row.get("renderer", manifest.get("renderer")) == "godot"):
            yield row


def sample_shard(dataset: Path, row: dict, rng: np.random.Generator, limit: int | None):
    with np.load(dataset / "shards" / row["path"], allow_pickle=False) as shard:
        frames, speeds, actions = shard["frames"], shard["speeds"], shard["actions"]
        index = np.arange(len(frames)) if limit is None or limit >= len(frames) else np.sort(
            rng.choice(len(frames), limit, replace=False))
        return frames[index], speeds[index], actions[index]
