"""Sealed GP3 hold-out circuits: random star-polygon splines with public-track-like tight corners.

Usage: python tools/holdout_tracks.py OUT_DIR

Never used for tuning: evaluate final candidates only. Each circuit is a periodic cubic spline
through 9-12 random vertices sorted by angle (star-shaped, so no self-intersection), resampled at
0.4 m, accepted only if simple and if its curvature p99 lies in [0.25, 0.75] 1/m (public circuits:
0.46-0.59). Widths vary along the lap between 1.3 and 2.6 m. Fixed seeds make it reproducible.
"""
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import CubicSpline
from shapely.geometry import LineString

sys.path.insert(0, str(Path(__file__).resolve().parent))
from synth_tracks import SPACING_M, curvature, write_map  # noqa: E402

SEEDS = {"HoldoutA": 9101, "HoldoutB": 9202, "HoldoutC": 9303, "HoldoutD": 9404}


def candidate(rng):
    n = int(rng.integers(9, 13))
    angles = np.sort((np.arange(n) + rng.uniform(-0.3, 0.3, n)) * 2 * math.pi / n)
    radii = rng.uniform(28.0, 62.0, n)
    pts = np.column_stack((radii * np.cos(angles), radii * np.sin(angles)))
    closed = np.vstack((pts, pts[:1]))
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))]
    spline = CubicSpline(t, closed, bc_type="periodic")
    dense = spline(np.linspace(0, t[-1], 40000, endpoint=False))
    seg = np.linalg.norm(np.diff(np.vstack((dense, dense[:1])), axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    stations = np.arange(0, s[-1], SPACING_M)
    ring = np.vstack((dense, dense[:1]))
    xy = np.column_stack([np.interp(stations, s, ring[:, i]) for i in range(2)])
    u = stations / s[-1]
    width = 1.95 + 0.65 * np.sin(2 * math.pi * (rng.integers(2, 5) * u + rng.uniform(0, 1)))
    half = np.clip(width, 1.3, 2.6) / 2
    return np.column_stack((xy - xy[0], half, half)), s[-1]


if __name__ == "__main__":
    out = Path(sys.argv[1])
    for name, seed in SEEDS.items():
        rng = np.random.default_rng(seed)
        for attempt in range(500):
            rows, length = candidate(rng)
            kappa = np.abs(curvature(rows))
            p99 = float(np.percentile(kappa, 99))
            if LineString(rows[:, :2]).is_simple and 0.25 <= p99 <= 0.75 and kappa.max() < 1.6 and 250 < length < 600:
                break
        else:
            raise SystemExit(f"no acceptable circuit for {name}")
        write_map(out / name, rows)
        print(json.dumps({"track": name, "seed": seed, "attempts": attempt + 1, "length_m": round(length, 1),
                          "width_m": [round(2 * rows[:, 2].min(), 2), round(2 * rows[:, 2].max(), 2)],
                          "curvature_p50": round(float(np.median(kappa)), 3), "curvature_p99": round(p99, 3),
                          "curvature_max": round(float(kappa.max()), 3)}))
