"""Offline steering/speed error of a checkpoint on Godot frames (default: held-out test split).

Usage: python tools/eval_offline.py DATASET WEIGHTS_DIR [--split test] [--segments ...] [--per-shard N]
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from participants.rookie_policy import CHECKPOINT_NAME, Policy, camera_features  # noqa: E402
from participants.track_model import load_track_policy  # noqa: E402
from tools.godot_data import sample_shard, shard_rows  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("dataset", type=Path)
parser.add_argument("weights", type=Path)
parser.add_argument("--split", default="test")
parser.add_argument("--segments", default="map_reference,recovery,corner")
parser.add_argument("--per-shard", type=int, default=600)
args = parser.parse_args()

if (args.weights / "track.weights.npz").is_file():
    track = load_track_policy(args.weights / "track.weights.npz")
    predict = lambda frame, speed: track.act(frame)  # noqa: E731
else:
    rookie = Policy.load(args.weights / CHECKPOINT_NAME)
    def predict(frame, speed):
        result = camera_features(frame, speed)
        return (0.0, 0.0) if result is None else rookie.predict(*result)

rng = np.random.default_rng(1)
report = {}
for row in shard_rows(args.dataset, args.split, set(args.segments.split(","))):
    frames, speeds, labels = sample_shard(args.dataset, row, rng, args.per_shard)
    pred = np.array([predict(f, float(s)) for f, s in zip(frames, speeds)])
    err = np.abs(pred - labels)
    sign_flip = float(np.mean((np.sign(pred[:, 0]) != np.sign(labels[:, 0])) & (np.abs(labels[:, 0]) > 0.1)))
    report[row["path"]] = {"n": len(frames), "steer_mae": round(float(err[:, 0].mean()), 4),
                           "steer_p95": round(float(np.percentile(err[:, 0], 95)), 4),
                           "speed_mae": round(float(err[:, 1].mean()), 3), "wrong_turn_rate": round(sign_flip, 4)}
print(json.dumps({"weights": str(args.weights), "split": args.split, "shards": report}, indent=1))
