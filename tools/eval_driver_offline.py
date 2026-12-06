"""Offline evaluation of ANY candidate driver:Drive on official Godot frames (common challenger interface).

Usage: python -I tools/eval_driver_offline.py --policy-dir TREE --weights DIR --dataset DATASET
           [--split train] [--segments map_reference,recovery,corner,race_traffic_tyrewear,race_grid]
           [--max-frames 1500]

Frames are replayed in episode/tick order as observations (phase "practice", previous_frame set for
consecutive ticks, no radar); the driver is re-created at every gap so stateful drivers see real
sequences. Reports per segment: steering MAE and wrong-turn rate vs the reference labels, target
speed MAE, exceptions, and drive() latency. Use --split train while developing; report --split test
(held-out Zandvoort) once per final candidate, never for tuning.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np


def sequences(episodes, ticks):
    order = np.lexsort((ticks, episodes))
    start = 0
    for i in range(1, len(order) + 1):
        if i == len(order) or episodes[order[i]] != episodes[order[i - 1]] or ticks[order[i]] != ticks[order[i - 1]] + 1:
            yield order[start:i]
            start = i


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy-dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--split", default="train", choices=("train", "test"))
    parser.add_argument("--segments", default="map_reference,recovery,corner,race_traffic_tyrewear,race_grid")
    parser.add_argument("--max-frames", type=int, default=1500)
    args = parser.parse_args()

    sys.path.insert(0, str(args.policy_dir.resolve()))
    import driver
    from simulation.grand_prix.policy import Observation

    def fresh():
        entry = driver.Drive
        policy = entry() if isinstance(entry, type) else entry
        if hasattr(policy, "load"):
            policy.load(args.weights.resolve())
        return policy

    manifest = json.loads((args.dataset / "manifest.json").read_text())
    allowed = set(manifest["split"][args.split]["shards"])
    segments = args.segments.split(",")
    report = {}
    for segment in segments:
        rows = [r for r in manifest["shards"] if r["path"] in allowed and r["segment_type"] == segment
                and r.get("renderer", manifest.get("renderer")) == "godot"]
        pred, label, latency, errors, used = [], [], [], 0, 0
        per_shard = max(1, args.max_frames // max(1, len(rows)))
        for row in rows:
            with np.load(args.dataset / "shards" / row["path"], allow_pickle=False) as shard:
                frames, speeds, actions = shard["frames"], shard["speeds"], shard["actions"]
                episodes, ticks = shard["episode_ids"], shard["ticks"]
                taken = 0
                for seq in sequences(episodes, ticks):
                    if taken >= per_shard:
                        break
                    seq = seq[: per_shard - taken]
                    policy, previous = fresh(), None
                    for n, i in enumerate(seq):
                        obs = Observation(frames[i], float(speeds[i]), n, "practice", previous_frame=previous)
                        t0 = time.perf_counter()
                        try:
                            action = policy.drive(obs) if hasattr(policy, "drive") else policy(obs)
                            pred.append((action.steering_rad, action.target_speed_mps))
                            label.append(tuple(actions[i]))
                        except Exception:
                            errors += 1
                        latency.append((time.perf_counter() - t0) * 1e3)
                        previous = frames[i]
                    taken += len(seq)
                used += taken
        if not pred:
            report[segment] = {"frames": used, "errors": errors}
            continue
        p, y = np.asarray(pred, dtype=float), np.asarray(label, dtype=float)
        err = np.abs(p - y)
        turning = np.abs(y[:, 0]) > 0.1
        report[segment] = {
            "frames": used, "errors": errors,
            "steer_mae": round(float(err[:, 0].mean()), 4),
            "steer_p95": round(float(np.percentile(err[:, 0], 95)), 4),
            "wrong_turn_rate": round(float(np.mean(np.sign(p[turning, 0]) != np.sign(y[turning, 0]))) if turning.any() else 0.0, 4),
            "speed_mae": round(float(err[:, 1].mean()), 3),
            "speed_bias": round(float((p[:, 1] - y[:, 1]).mean()), 3),
            "drive_ms_p50": round(float(np.percentile(latency, 50)), 3),
            "drive_ms_p99": round(float(np.percentile(latency, 99)), 3),
        }
    print(json.dumps({"policy_dir": str(args.policy_dir), "weights": str(args.weights), "split": args.split,
                      "segments": report}, indent=1))


if __name__ == "__main__":
    main()
