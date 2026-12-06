"""Does the camera road-geometry extraction behave the same on official Godot frames and on the
public simulator's CPU frames? (generalization check, training-split circuit only)

Usage: python tools/geometry_check.py DATASET [--track Silverstone]

Godot: map_reference teacher frames of the given circuit (train split). Public sim: frames rendered
along the same circuit's bundled centre line with the gp-sim camera at 320x240 and 160x120.
Reports road-detection rate, visible traced distance by curvature bucket, and the correlation
between curvature measured from the traced line (1-3 m ahead) and the true centre-line curvature.
"""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from participants.cv_planner import _centerline  # noqa: E402

BUCKETS = (("straight", 0.0, 0.02), ("bend", 0.02, 0.08), ("tight", 0.08, 99.0))


def traced(frame):
    x, y = _centerline(frame)
    if len(x) < 9:
        return (x[-1] if len(x) else 0.0), math.nan
    h1 = math.atan2(y[4] - y[0], x[4] - x[0])           # heading of the 1-2 m segment
    h2 = math.atan2(y[8] - y[4], x[8] - x[4])           # heading of the 2-3 m segment
    return float(x[-1]), abs(h2 - h1) / 1.0


def summarise(name, visible, measured, truth):
    visible, measured, truth = map(np.asarray, (visible, measured, truth))
    ok = np.isfinite(measured)
    out = {"source": name, "frames": int(len(visible)), "road_found": round(float(np.mean(visible > 0)), 3),
           "curvature_corr": round(float(np.corrcoef(measured[ok], truth[ok])[0, 1]), 3) if ok.sum() > 10 else None}
    for label, lo, hi in BUCKETS:
        m = (truth >= lo) & (truth < hi)
        if m.any():
            out[f"visible_m_{label}"] = round(float(np.median(visible[m])), 2)
            out[f"full_view_{label}"] = round(float(np.mean(visible[m] >= 9.9)), 3)
    return out


def godot(dataset, track):
    with np.load(dataset / "shards" / f"{track}_map_reference.npz", allow_pickle=False) as shard:
        frames, curvature, recovery = shard["frames"], shard["curvature_per_m"], shard["is_recovery"]
    keep = np.flatnonzero(~recovery.astype(bool))
    rows = [traced(frames[i]) + (float(curvature[i]),) for i in keep]
    return summarise("godot 320x240", *zip(*rows))


def public_sim(track, width, height):
    from simulation.grand_prix import pov
    from simulation.grand_prix.race import TrackGeometry
    from simulation.grand_prix.time_trial import load_track_assets

    assets = load_track_assets(track)
    geometry = TrackGeometry(*assets.centerline_widths.T)
    texture, origin = pov.build_texture(geometry.xs, geometry.ys, geometry.w_left, geometry.w_right, seed=0)
    camera = pov.PovCamera(texture, origin, width=width, height=height, supersample=2)
    rows = []
    for s in np.arange(0.0, geometry.length_m, 1.0):
        x, y, yaw = geometry.point_at(s)
        ahead = [geometry.point_at(s + d)[2] for d in (-2.0, 2.0)]
        true_curvature = abs(math.remainder(ahead[1] - ahead[0], 2 * math.pi)) / 4.0
        rows.append(traced(camera.render(x, y, yaw)) + (true_curvature,))
    return summarise(f"public sim {width}x{height}", *zip(*rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--track", default="Silverstone")
    args = parser.parse_args()
    for result in (godot(args.dataset, args.track), public_sim(args.track, 320, 240), public_sim(args.track, 160, 120)):
        print(json.dumps(result))
