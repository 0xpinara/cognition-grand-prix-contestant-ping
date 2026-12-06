"""Run ONE gp-sim lap with a candidate's own driver:Drive, in this process (used by compare_candidates).

Usage: python -I tools/lap_runner.py --policy-dir TREE --weights DIR --track NAME [--seed 0]
           [--start LAT:YAW] [--perturb none|dark|warm|noise|car25] [--synth-dir DIR] [--cutoff 220]

Prints one JSON line: the simulator's lap result plus steering-jitter/flip and speed statistics.
The candidate tree is imported first on sys.path, so each candidate runs its exact pinned code;
this runner itself only depends on the installed simulator package and numpy.
"""
import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

PUBLIC = ("Silverstone", "Spielberg", "Spa", "Zandvoort")


def occluder(frame, distance_m=2.5, lateral_m=0.0, color=(190, 30, 30), width_m=0.31, height_m=0.12):
    h, w = frame.shape[:2]
    focal = w / (2 * math.tan(math.radians(50)))
    pitch, cam = math.radians(8), 0.20

    def row(d, z):
        depth = d * math.cos(pitch) + (cam - z) * math.sin(pitch)
        return h / 2 + focal * ((cam - z) * math.cos(pitch) - d * math.sin(pitch)) / depth

    depth = distance_m * math.cos(pitch) + cam * math.sin(pitch)
    left = w / 2 - focal * (lateral_m + width_m / 2) / depth
    right = w / 2 - focal * (lateral_m - width_m / 2) / depth
    r0, r1 = max(0, int(row(distance_m, height_m))), min(h, int(math.ceil(row(distance_m, 0.0))) + 1)
    c0, c1 = max(0, int(left)), min(w, int(math.ceil(right)) + 1)
    frame[r0:r1, c0:c1] = color
    return frame


PERTURB = {
    "none": None,
    "dark": lambda f, rng: f * 0.65,
    "warm": lambda f, rng: f + np.array([18.0, 4.0, -14.0]),
    "noise": lambda f, rng: f + rng.normal(0.0, 10.0, f.shape),
    "car25": lambda f, rng: occluder(f, 2.5, 0.0),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy-dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--track", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--start", default="0:0")
    parser.add_argument("--perturb", default="none", choices=sorted(PERTURB))
    parser.add_argument("--synth-dir", type=Path)
    parser.add_argument("--cutoff", type=float, default=220.0)
    parser.add_argument("--config-json", default="", help="SafetyConfig overrides for participants.ping_driver")
    parser.add_argument("--size", default="160x120", help="camera WIDTHxHEIGHT; the official worker sends 320x240")
    parser.add_argument("--miss-rate", type=float, default=0.0,
                        help="per-tick probability that the next --miss-len actions miss the deadline (command held)")
    parser.add_argument("--miss-len", type=int, default=2)
    parser.add_argument("--phase", default="practice", help="observation.phase given to the driver (race = race limits, clear air)")
    args = parser.parse_args()

    sys.path.insert(0, str(args.policy_dir.resolve()))
    import driver as candidate                                   # the candidate's own entry point
    from simulation.grand_prix import circuits
    from simulation.grand_prix import time_trial as tt

    if args.track not in PUBLIC:
        circuits.TRACKS_ROOT = tt.TRACKS_ROOT = args.synth_dir.resolve()
        circuits.TRACK_NAMES[args.track.casefold()] = args.track
    lat, yaw = (float(v) for v in args.start.split(":"))
    if lat or yaw:
        base = tt.start_pose_from_centerline

        def pose(centerline):
            (x, y, heading), = base(centerline)
            return np.array([[x - math.sin(heading) * lat, y + math.cos(heading) * lat, heading + yaw]])
        tt.start_pose_from_centerline = pose

    entry = candidate.Drive
    if args.config_json:
        from participants.ping_driver import SafetyConfig
        policy = entry(SafetyConfig(**json.loads(args.config_json)))
    else:
        policy = entry() if isinstance(entry, type) else entry
    if hasattr(policy, "load"):
        policy.load(args.weights.resolve())
    transform, rng = PERTURB[args.perturb], np.random.default_rng(args.seed)
    miss_rng = np.random.default_rng(10_000 + args.seed)
    trace, latency = [], []
    held = {"action": None, "left": 0, "missed": 0}

    def drive(observation):
        if args.phase != "practice":
            observation = replace(observation, phase=args.phase)
        if held["left"] > 0 and held["action"] is not None:      # deadline missed: simulator holds the command
            held["left"] -= 1
            held["missed"] += 1
            return held["action"]
        if args.miss_rate > 0 and held["action"] is not None and miss_rng.random() < args.miss_rate:
            held["left"] = args.miss_len - 1
            held["missed"] += 1
            return held["action"]
        if transform is not None:
            frame = np.clip(transform(observation.frame.astype(np.float32), rng), 0, 255).astype(np.uint8)
            observation = replace(observation, frame=frame, previous_frame=None)
        t0 = time.perf_counter()
        action = policy.drive(observation) if hasattr(policy, "drive") else policy(observation)
        latency.append((time.perf_counter() - t0) * 1e3)
        trace.append((observation.speed_mps, action.steering_rad, action.target_speed_mps))
        held["action"] = action
        return action

    width, height = (int(v) for v in args.size.lower().split("x"))
    result = tt.run_lap(drive, tt.TimeTrialConfig(map_name=args.track, seed=args.seed, camera_seed=args.seed,
                                                  image_width=width, image_height=height), cutoff_s=args.cutoff)
    arr = np.asarray(trace) if trace else np.zeros((2, 3))
    speed, steer, _ = arr.T
    dsteer = np.diff(steer)
    moves = dsteer[np.abs(dsteer) > 0.005]
    flips = int(np.sum(np.sign(moves[1:]) != np.sign(moves[:-1]))) if len(moves) > 1 else 0
    print(json.dumps({**result, "seed": args.seed, "start": args.start, "perturb": args.perturb, "size": args.size, "missed_actions": held["missed"], "phase": args.phase,
                      "steer_jitter": round(float(np.mean(np.abs(dsteer))), 4) if len(dsteer) else 0.0,
                      "steer_flips_per_s": round(flips / max(len(arr) / 20.0, 1e-9), 3),
                      "speed_mean": round(float(speed.mean()), 3),
                      "drive_ms_p99": round(float(np.percentile(latency, 99)), 3) if latency else None,
                      "drive_ms_max": round(float(max(latency)), 3) if latency else None}))


if __name__ == "__main__":
    main()
