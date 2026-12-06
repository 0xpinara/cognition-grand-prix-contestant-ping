"""Latency benchmark for driver:Drive on real 320x240 Godot frames with four valid radar cars.

Usage: python tools/bench_latency.py DATASET WEIGHTS_DIR [--steps 5000]

Reports load time, first-step latency and p50/p95/p99/max for (a) the policy call alone and
(b) an emulated worker round trip: JSON-lines request with a base64 frame -> decode ->
Observation -> drive() -> JSON reply. The official worker module is organizer-only, so (b) is an
approximation of its decode/encode overhead, not the official measurement.
"""
import argparse
import base64
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

parser = argparse.ArgumentParser()
parser.add_argument("dataset", type=Path)
parser.add_argument("weights", type=Path)
parser.add_argument("--steps", type=int, default=5000)
parser.add_argument("--shard", default="Silverstone_race_traffic_tyrewear.npz")
parser.add_argument("--root", type=Path, help="candidate source tree (default: this repository)")
args = parser.parse_args()
if args.root is not None:
    sys.path.insert(0, str(args.root.resolve()))

t0 = time.perf_counter()
import driver  # noqa: E402
from simulation.grand_prix.policy import CarState, Observation, OpponentReading, RaceSituation  # noqa: E402
import_s = time.perf_counter() - t0

with np.load(args.dataset / "shards" / args.shard, allow_pickle=False) as shard:
    frames, speeds = shard["frames"][:600], shard["speeds"][:600]

rng = np.random.default_rng(0)


def opponents(tick):
    phase = tick * 0.05
    spots = ((2.5 + np.sin(phase), 0.1), (0.2, 0.55), (-3.0, -0.2), (6.0, -1.2 + 0.3 * np.cos(phase)))
    return tuple(OpponentReading(valid=True, range_m=float(np.hypot(lon, lat)), longitudinal_m=float(lon),
                                 lateral_m=float(lat), side=1 if lat >= 0 else -1, track_gap_m=float(lon),
                                 closing_speed_mps=float(rng.normal(0.5, 1.0)), track_closing_speed_mps=0.4,
                                 relative_heading_rad=0.05, length_m=0.58, width_m=0.31) for lon, lat in spots)


def situation(tick):
    lap = 1 + tick // 400
    return RaceSituation(position=4, lap=lap, total_laps=10, gap_ahead_m=2.0, gap_behind_m=3.0,
                         grip_fraction=0.93, pit_window_open=2 <= lap <= 9, pit_status="none",
                         pit_requested=False, mandatory_stop_served=False, tyre_compound="medium",
                         tyre_age_laps=float(lap), compounds_used=("medium",))


def observation(tick, previous):
    i = tick % len(frames)
    return Observation(frames[i], float(speeds[i]), tick, "race", tyre_wear=min(1.0, tick / 8000),
                       situation=situation(tick), opponents=opponents(tick),
                       car_state=CarState(damage_fraction=0.0, tyre_wear=min(1.0, tick / 8000)),
                       previous_frame=previous)


policy = driver.Drive()
t0 = time.perf_counter()
policy.load(args.weights)
policy.choose_starting_tyre({"total_laps": 10, "pit_window_start_lap": 2, "pit_window_end_lap": 9})
load_s = time.perf_counter() - t0

t0 = time.perf_counter()
policy.drive(observation(0, None))
first_ms = (time.perf_counter() - t0) * 1e3

policy_ms = np.empty(args.steps)
previous = frames[0]
for tick in range(1, args.steps + 1):
    obs = observation(tick, previous)
    t0 = time.perf_counter()
    policy.drive(obs)
    policy_ms[tick - 1] = (time.perf_counter() - t0) * 1e3
    previous = obs.frame

# Emulated worker round trip (JSON lines + base64 frame, as described in SUBMISSION.md).
trip_ms = np.empty(min(args.steps, 2000))
for tick in range(len(trip_ms)):
    obs = observation(tick + 1, None)
    request = json.dumps({"tick": tick + 1, "speed_mps": obs.speed_mps, "shape": list(obs.frame.shape),
                          "frame": base64.b64encode(obs.frame.tobytes()).decode(),
                          "opponents": [asdict(o) for o in obs.opponents], "car_state": asdict(obs.car_state),
                          "situation": asdict(obs.situation), "tyre_wear": obs.tyre_wear})
    t0 = time.perf_counter()
    message = json.loads(request)
    frame = np.frombuffer(base64.b64decode(message["frame"]), dtype=np.uint8).reshape(message["shape"])
    decoded = Observation(frame, message["speed_mps"], message["tick"], "race", tyre_wear=message["tyre_wear"],
                          situation=RaceSituation(**{**message["situation"],
                                                     "compounds_used": tuple(message["situation"]["compounds_used"])}),
                          opponents=tuple(OpponentReading(**o) for o in message["opponents"]),
                          car_state=CarState(**message["car_state"]))
    action = policy.drive(decoded)
    json.dumps(asdict(action))
    trip_ms[tick] = (time.perf_counter() - t0) * 1e3


def stats(values):
    return {k: round(float(v), 3) for k, v in zip(("p50", "p95", "p99", "max", "mean"),
                                                   (*np.percentile(values, [50, 95, 99]), values.max(), values.mean()))}


print(json.dumps({"weights": str(args.weights), "frame_shape": list(frames.shape[1:]), "steps": args.steps,
                  "import_s": round(import_s, 3), "load_and_warmup_s": round(load_s, 3),
                  "first_step_ms": round(first_ms, 3), "policy_ms": stats(policy_ms),
                  "emulated_round_trip_ms": stats(trip_ms)}, indent=1))
