"""Trace one gp-sim lap of the ping driver tick by tick: where the car is, how fast, what the model asked
for and which speed limit was binding. For diagnosis only (in-process, local).

Usage: python -I tools/lap_trace.py --track Zandvoort [--synth-dir DIR] [--config-json '{...}'] --out T.npz
"""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", required=True)
    ap.add_argument("--synth-dir", type=Path)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--weights", type=Path, default=ROOT.parent / "weights-rookie-godot")
    ap.add_argument("--config-json", default="{}")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--width", type=int, default=160)
    ap.add_argument("--height", type=int, default=120)
    a = ap.parse_args()
    from participants import ping_driver
    from participants.ping_driver import Driver, SafetyConfig
    from simulation.grand_prix import circuits
    from simulation.grand_prix import time_trial as tt
    from simulation.grand_prix.race import TrackGeometry
    if a.track not in ("Silverstone", "Spielberg", "Spa", "Zandvoort"):
        circuits.TRACKS_ROOT = tt.TRACKS_ROOT = a.synth_dir.resolve()
        circuits.TRACK_NAMES[a.track.casefold()] = a.track
    rec = {}

    class Traced(Driver):
        def _model(self, observation):
            out = super()._model(observation)
            rec["model"] = out
            return out

        def _radar(self, *args, **kw):
            out = super()._radar(*args, **kw)
            if kw.get("update_tracks"):
                rec["radar"] = out[0]
            return out

    drv = Traced(SafetyConfig(**json.loads(a.config_json)))
    drv.load(a.weights)
    assets = tt.load_track_assets(a.track)
    geom = TrackGeometry(*assets.centerline_widths.T)
    rows = []
    orig_step = None

    def policy(obs):
        rec.clear()
        act = drv.drive(obs)
        m = rec.get("model") or (math.nan, math.nan)
        rows.append([obs.tick, obs.speed_mps, act.steering_rad, act.target_speed_mps, m[0], m[1], rec.get("radar", math.nan)])
        return act

    # wrap env.step to capture poses at control ticks
    poses = []
    import gymnasium as gym
    real_make = tt.make_env

    def make_env(assets_, config):
        env = real_make(assets_, config)
        real = env.step

        def step(control):
            state, *rest = real(control)
            poses.append((float(state["poses_x"][0]), float(state["poses_y"][0]), float(state["poses_theta"][0]),
                          float(state["linear_vels_x"][0])))
            return (state, *rest)
        env.step = step
        return env
    tt.make_env = make_env
    res = tt.run_lap(policy, tt.TimeTrialConfig(map_name=a.track, seed=a.seed, camera_seed=a.seed, image_width=a.width, image_height=a.height), cutoff_s=220)
    P = np.asarray(poses)[4::5]           # control period = 5 physics steps
    n = min(len(P), len(rows))
    R = np.asarray(rows)[:n]
    proj = [geom.project(x, y) for x, y, _, _ in P[:n]]
    s = np.array([p.s_m for p in proj]); lat = np.array([p.lateral_m for p in proj])
    widths = np.array([geom.width_at(si) for si in s])
    np.savez(a.out, rows=R, pose=P[:n], s=s, lat=lat, widths=widths)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
