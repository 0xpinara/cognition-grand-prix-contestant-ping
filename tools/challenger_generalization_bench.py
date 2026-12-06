"""Controlled apples-to-apples generalization benchmark across public, synthetic, reversed circuits & off-center starts.

Usage:
    python3 tools/challenger_generalization_bench.py --synth-dir /home/ubuntu/synth-tracks
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from simulation.grand_prix import circuits  # noqa: E402
from simulation.grand_prix import time_trial as tt  # noqa: E402
from participants.challenger_driver import ChallengerDriver  # noqa: E402
from participants.ping_driver import Driver as A4Driver, SafetyConfig  # noqa: E402

PUBLIC = ("Silverstone", "Spielberg", "Spa", "Zandvoort")
SYNTH = (
    "SynthWide", "SynthNarrow", "SynthTwisty", "SynthVarying", "SynthChicane",
    "SilverstoneRev", "SpaRev", "SpielbergRev", "ZandvoortRev",
)


def run_one(drv_cls, weights_dir: Path, track: str, synth_dir: Path, seed: int = 0,
            start: tuple[float, float] = (0.0, 0.0), pace: float = 1.3, cutoff: float = 200.0):
    saved = (circuits.TRACKS_ROOT, tt.TRACKS_ROOT, tt.start_pose_from_centerline)
    lat, yaw = start
    try:
        if track not in PUBLIC:
            circuits.TRACKS_ROOT = tt.TRACKS_ROOT = synth_dir
            circuits.TRACK_NAMES[track.casefold()] = track
        if lat or yaw:
            def pose(centerline, base=saved[2]):
                (x, y, heading), = base(centerline)
                return np.array([[x - math.sin(heading) * lat, y + math.cos(heading) * lat, heading + yaw]])
            tt.start_pose_from_centerline = pose
        drv = drv_cls(SafetyConfig(pace=pace))
        drv.load(weights_dir)
        steers = []

        def act(obs):
            a = drv.drive(obs)
            steers.append(float(a.steering_rad))
            return a

        res = tt.run_lap(act, tt.TimeTrialConfig(map_name=track, seed=seed, camera_seed=seed), cutoff_s=cutoff)
    finally:
        circuits.TRACKS_ROOT, tt.TRACKS_ROOT, tt.start_pose_from_centerline = saved
        if track not in PUBLIC:
            circuits.TRACK_NAMES.pop(track.casefold(), None)

    arr = np.asarray(steers, dtype=np.float32)
    smooth = float(np.abs(np.diff(arr)).mean()) if len(arr) > 1 else 0.0
    return {
        "valid": bool(res.get("valid", False)),
        "lap_time_s": res.get("lap_time_s"),
        "excursions": res.get("track_limit_excursions", 0),
        "reason": res.get("reason"),
        "smooth": round(smooth, 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--synth-dir", type=Path, default=Path("/home/ubuntu/synth-tracks"))
    parser.add_argument("--pace", type=float, default=1.3)
    parser.add_argument("--models", default="A4,c1_cnn_traffic,c2_hybrid_v2")
    parser.add_argument("--suite", default="synth_and_offcenter")
    args = parser.parse_args()

    model_map = {
        "A4": (A4Driver, Path("/home/ubuntu/weights/incumbent")),
        "c1_cnn_traffic": (ChallengerDriver, Path("/home/ubuntu/weights/challengers/c1_spatial_cnn_traffic")),
        "c2_hybrid_v2": (ChallengerDriver, Path("/home/ubuntu/weights/challengers/c2_hybrid_v2_tight_speed")),
        "c2_hybrid_core": (ChallengerDriver, Path("/home/ubuntu/weights/challengers/c2_hybrid_residual_core")),
        "c3_blended": (ChallengerDriver, Path("/home/ubuntu/weights/challengers/c3_blended_cnn_rookie")),
    }
    selected = [m.strip() for m in args.models.split(",") if m.strip()]

    if args.suite == "synth":
        cases = [(t, (0.0, 0.0)) for t in SYNTH]
    elif args.suite == "offcenter":
        starts = [(0.45, -0.25), (-0.45, 0.25), (0.45, 0.25), (-0.45, -0.25)]
        cases = [(t, st) for t in ("Silverstone", "Zandvoort") for st in starts]
    else:
        cases = [(t, (0.0, 0.0)) for t in SYNTH] + [
            ("Silverstone", (0.45, -0.25)), ("Silverstone", (-0.45, 0.25)),
            ("Zandvoort", (0.45, 0.25)), ("Zandvoort", (-0.45, -0.25)),
        ]

    for m_name in selected:
        cls, wdir = model_map[m_name]
        valid_n = 0
        rows = []
        print(f"\n=== {m_name} (pace={args.pace}) ===", flush=True)
        for track, st in cases:
            r = run_one(cls, wdir, track, args.synth_dir, seed=0, start=st, pace=args.pace)
            rows.append((track, st, r))
            if r["valid"]:
                valid_n += 1
            st_lbl = "center" if st == (0.0, 0.0) else f"lat={st[0]:+.2f},yaw={st[1]:+.2f}"
            lt = f"{r['lap_time_s']:.2f}s" if r["lap_time_s"] is not None else f"FAIL({r['reason']})"
            print(f"  {track:15s} {st_lbl:18s} | {lt:16s} | exc={r['excursions']} | smooth={r['smooth']:.4f}", flush=True)
        print(f"  >>> {m_name} VALID: {valid_n}/{len(cases)}", flush=True)


if __name__ == "__main__":
    main()
