"""Fit the Rookie road-geometry quadratic model on official Godot frames (train split only).

Usage: python tools/train_rookie_godot.py DATASET OUT_WEIGHTS_DIR [--segments ...] [--per-shard N]
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from participants.rookie_policy import CHECKPOINT_NAME, Policy, camera_features, fit_policy  # noqa: E402
from tools.godot_data import sample_shard, shard_rows  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("dataset", type=Path)
parser.add_argument("weights", type=Path)
parser.add_argument("--segments", default="map_reference,recovery,corner,crash_recovery")
parser.add_argument("--per-shard", type=int, default=None)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

rng = np.random.default_rng(args.seed)
features, actions, used, skipped = [], [], [], 0
for row in shard_rows(args.dataset, "train", set(args.segments.split(","))):
    frames, speeds, labels = sample_shard(args.dataset, row, rng, args.per_shard)
    used.append(row["path"])
    for frame, speed, label in zip(frames, speeds, labels):
        result = camera_features(frame, float(speed))
        if result is None:
            skipped += 1
            continue
        normal, reflected = result
        features += [normal, reflected]                      # mirror augmentation: inputs + steering together
        actions += [label, (-label[0], label[1])]
features = np.asarray(features, dtype=np.float64)
actions = np.asarray(actions, dtype=np.float64)
policy = fit_policy(features, actions)
args.weights.mkdir(parents=True, exist_ok=False)
path = args.weights / CHECKPOINT_NAME
policy.save(path)
Policy.load(path)
print(json.dumps({"checkpoint": str(path), "examples": len(features), "no_road_frames": skipped, "shards": used}))
