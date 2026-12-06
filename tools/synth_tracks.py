"""Build unfamiliar synthetic circuits for generalization tests (never used for training).

Usage: python tools/synth_tracks.py OUT_DIR

Each circuit is a closed star-shaped Fourier curve (no self-intersection) with its own corner
mix and road width profile, written in the public simulator's map format (PNG occupancy, YAML,
centerline CSV with right/left widths, runoff JSON with explicit width_scale).
"""
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import yaml

RESOLUTION, VERGE_M, SPACING_M = 0.05, 0.30, 0.4

# name: (base radius m, [(harmonic, amplitude, phase)], width (m) as function of lap fraction u)
CIRCUITS = {
    "SynthWide": (58.0, [(3, 0.10, 0.3), (7, 0.035, 1.1), (11, 0.012, 2.0)], lambda u: 2.6 + 0 * u),
    "SynthNarrow": (60.0, [(4, 0.09, 0.0), (9, 0.025, 0.7), (13, 0.010, 1.9)], lambda u: 1.45 + 0 * u),
    "SynthTwisty": (62.0, [(5, 0.07, 0.4), (12, 0.030, 2.2), (17, 0.010, 0.9)], lambda u: 2.0 + 0 * u),
    "SynthVarying": (60.0, [(2, 0.12, 1.3), (8, 0.035, 0.2), (14, 0.012, 2.6)],
                     lambda u: 2.0 + 0.6 * np.sin(2 * math.pi * 3 * u)),
    "SynthChicane": (60.0, [(3, 0.06, 0.5), (20, 0.05, 0.0)], lambda u: 2.0 + 0.3 * np.sin(2 * math.pi * 5 * u)),
}
REVERSED = ("Silverstone", "Spa", "Spielberg", "Zandvoort")   # public circuits driven backwards


def centerline(radius, harmonics, width_fn):
    theta = np.linspace(0, 2 * math.pi, 20000, endpoint=False)
    r = radius * (1 + sum(a * np.cos(k * theta + p) for k, a, p in harmonics))
    pts = np.column_stack((r * np.cos(theta), r * np.sin(theta)))
    seg = np.linalg.norm(np.diff(np.vstack((pts, pts[:1])), axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    length = s[-1]
    stations = np.arange(0, length, SPACING_M)
    closed = np.vstack((pts, pts[:1]))
    xy = np.column_stack([np.interp(stations, s, closed[:, i]) for i in range(2)])
    half = width_fn(stations / length) / 2
    rows = np.column_stack((xy - xy[0], half, half))
    return rows, length


def curvature(rows):
    p = rows[:, :2]
    d1 = (np.roll(p, -1, 0) - np.roll(p, 1, 0)) / 2
    d2 = np.roll(p, -1, 0) - 2 * p + np.roll(p, 1, 0)
    return (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.maximum(np.linalg.norm(d1, axis=1) ** 3, 1e-9)


def write_map(directory: Path, rows: np.ndarray) -> None:
    name = directory.name
    points = rows[:, :2]
    tangents = np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)
    normals = np.column_stack((-tangents[:, 1], tangents[:, 0]))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    right = points - normals * (rows[:, 2:3] + VERGE_M)
    left = points + normals * (rows[:, 3:4] + VERGE_M)
    bounds = np.concatenate((right, left))
    origin = (np.floor(bounds.min(axis=0) / RESOLUTION) - 20) * RESOLUTION
    width, height = (np.ceil((bounds.max(axis=0) - origin) / RESOLUTION) + 21).astype(int)
    road = Image.new("L", (int(width), int(height)), 0)
    draw = ImageDraw.Draw(road)

    def pixels(edge):
        x, y = np.rint((edge - origin) / RESOLUTION).astype(int).T
        return list(zip(x.tolist(), (int(height) - 1 - y).tolist()))

    inner, outer = pixels(right), pixels(left)
    for i in range(len(points)):
        j = (i + 1) % len(points)
        draw.polygon([inner[i], outer[i], outer[j], inner[j]], fill=255)
    directory.mkdir(parents=True, exist_ok=True)
    road.save(directory / f"{name}.png", optimize=True)
    (directory / f"{name}.yaml").write_text(
        yaml.safe_dump({"image": f"{name}.png"})
        + f"resolution: {RESOLUTION}\norigin: [{origin[0]:.2f}, {origin[1]:.2f}, 0.0]\n"
        "negate: 0\noccupied_thresh: 0.45\nfree_thresh: 0.196\n", encoding="utf-8")
    np.savetxt(directory / f"{name}_centerline.csv", rows, delimiter=",", fmt="%.6f",
               header="x_m,y_m,w_tr_right_m,w_tr_left_m")
    (directory / f"{name}_runoff.json").write_text(json.dumps({
        "track": name, "width_scale": 0.155, "sections": [],
        "default": {"bands_m": {"flat": 0.5, "asphalt": 2, "grass": 10}, "barrier": "armco"}}))


def reversed_public(name):
    from simulation.grand_prix.circuits import TRACKS_ROOT
    rows = np.loadtxt(TRACKS_ROOT / name / f"{name}_centerline.csv", delimiter=",")[::-1].copy()
    rows[:, [2, 3]] = rows[:, [3, 2]]                    # driving backwards swaps right and left widths
    rows[:, :2] -= rows[0, :2]
    return rows, float(np.linalg.norm(np.diff(np.vstack((rows[:, :2], rows[:1, :2])), axis=0), axis=1).sum())


if __name__ == "__main__":
    out = Path(sys.argv[1])
    jobs = [(name, centerline(*spec)) for name, spec in CIRCUITS.items()]
    jobs += [(f"{name}Rev", reversed_public(name)) for name in REVERSED]
    for name, (rows, length) in jobs:
        kappa = np.abs(curvature(rows))
        write_map(out / name, rows)
        print(json.dumps({"track": name, "length_m": round(length, 1), "points": len(rows),
                          "width_m": [round(2 * rows[:, 2].min(), 2), round(2 * rows[:, 2].max(), 2)],
                          "curvature_p50": round(float(np.median(kappa)), 3),
                          "curvature_p99": round(float(np.percentile(kappa, 99)), 3),
                          "curvature_max": round(float(kappa.max()), 3)}))
