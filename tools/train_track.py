"""Official dataset-only NumPy baseline (TRAINING.md "Train for Grand Prix v1"), as a reproducible script.

Usage: python tools/train_track.py DATASET_DIR OUTPUT_WEIGHTS_DIR [--seed 42] [--per-shard 256]
Uses only Godot map_reference + recovery shards from the manifest's *train* split.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from participants.track_model import fit_track_policy, load_track_policy, pixels  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("dataset", type=Path)
parser.add_argument("weights", type=Path)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--per-shard", type=int, default=256)
parser.add_argument("--segments", default="map_reference,recovery")
args = parser.parse_args()

manifest = json.loads((args.dataset / "manifest.json").read_text())
train = set(manifest["split"]["train"]["shards"])
segments = set(args.segments.split(","))
rng = np.random.default_rng(args.seed)
images, labels, used = [], [], []
for row in manifest["shards"]:
    name = row["path"]
    if (name not in train or row["segment_type"] not in segments
            or row.get("renderer", manifest.get("renderer")) != "godot"):
        continue
    used.append(name)
    with np.load(args.dataset / "shards" / name, allow_pickle=False) as shard:
        frames, actions = shard["frames"], shard["actions"]
        for i in rng.choice(len(frames), min(len(frames), args.per_shard), replace=False):
            images.append(pixels(frames[i]))
            labels.append(tuple(actions[i]))
if not images:
    raise SystemExit("No Godot samples in the training split")
args.weights.mkdir(parents=True, exist_ok=False)
path = args.weights / "track.weights.npz"
fit_track_policy(images, labels, rng).save(path)
load_track_policy(path)
print(json.dumps({"checkpoint": str(path), "samples": len(images), "shards": used, "seed": args.seed}))
