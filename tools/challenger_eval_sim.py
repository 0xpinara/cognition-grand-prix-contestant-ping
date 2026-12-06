"""Closed-loop evaluation & camera-perturbation robustness harness on gp-sim.

Tests a driver + weights directory across:
  - All 4 circuits: Silverstone, Spielberg, Spa, Zandvoort
  - Multiple seeds (default 0, 1, 2)
  - Optional camera perturbations in closed loop:
      none, dark (-35% brightness), tint (warm color shift), occlusion (red box ahead)
  - Steering smoothness (mean |delta_steer|) and valid-lap completion
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from simulation.grand_prix.circuits import track_name  # noqa: E402
from simulation.grand_prix.policy import Observation  # noqa: E402
from simulation.grand_prix.time_trial import TimeTrialConfig, run_lap  # noqa: E402


def _perturb_frame(frame: np.ndarray, mode: str) -> np.ndarray:
    if mode == "none":
        return frame
    out = frame.astype(np.float32)
    if mode == "dark":
        out *= 0.65
    elif mode == "bright":
        out = out * 1.30 + 15.0
    elif mode == "tint":
        out[:, :, 0] *= 1.18
        out[:, :, 2] *= 0.82
    elif mode == "occlusion":
        h, w = out.shape[:2]
        out[int(0.45 * h):int(0.68 * h), int(0.38 * w):int(0.62 * w)] = (210.0, 40.0, 40.0)
    else:
        raise ValueError(f"Unknown perturbation {mode}")
    return np.clip(out, 0, 255).astype(np.uint8)


class _PerturbedWrapper:
    def __init__(self, inner, mode: str) -> None:
        self.inner = inner
        self.mode = mode
        self.steers: list[float] = []

    def drive(self, obs: Observation):
        if self.mode != "none":
            obs = Observation(
                frame=_perturb_frame(obs.frame, self.mode),
                speed_mps=obs.speed_mps,
                tick=obs.tick,
                phase=obs.phase,
                tyre_wear=obs.tyre_wear,
                situation=obs.situation,
                opponents=obs.opponents,
                car_state=obs.car_state,
                previous_frame=obs.previous_frame,
            )
        act = self.inner.drive(obs)
        self.steers.append(float(act.steering_rad))
        return act


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("weights", type=Path)
    parser.add_argument("--entry", default="participants.challenger_driver:Drive")
    parser.add_argument("--tracks", default="silverstone,spielberg,spa,zandvoort")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--perturbations", default="none")
    parser.add_argument("--pace", type=float, default=1.3)
    args = parser.parse_args()

    mod_name, attr = args.entry.split(":")
    mod = __import__(mod_name, fromlist=[attr])
    cls = getattr(mod, attr)

    from participants.ping_driver import SafetyConfig

    tracks = [t.strip() for t in args.tracks.split(",") if t.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    perturbs = [p.strip() for p in args.perturbations.split(",") if p.strip()]

    results = []
    for perturb in perturbs:
        for track_name_raw in tracks:
            for seed in seeds:
                drv = cls(SafetyConfig(pace=args.pace))
                drv.load(args.weights)
                wrapped = _PerturbedWrapper(drv, perturb)
                cfg = TimeTrialConfig(map_name=track_name(track_name_raw.title()), seed=seed, camera_seed=seed)
                res = run_lap(wrapped.drive, cfg, cutoff_s=240.0)
                steers = np.asarray(wrapped.steers, dtype=np.float32)
                smooth = float(np.abs(np.diff(steers)).mean()) if len(steers) > 1 else 0.0
                row = {
                    "perturb": perturb,
                    "track": track_name_raw,
                    "seed": seed,
                    "valid": bool(res.get("valid", False)),
                    "lap_time_s": res.get("lap_time_s"),
                    "excursions": res.get("track_limit_excursions"),
                    "reason": res.get("reason"),
                    "steer_smooth": round(smooth, 4),
                }
                results.append(row)
                print(json.dumps(row), flush=True)

    valid_n = sum(1 for r in results if r["valid"])
    print(f"SUMMARY: {valid_n}/{len(results)} valid laps")


if __name__ == "__main__":
    main()
