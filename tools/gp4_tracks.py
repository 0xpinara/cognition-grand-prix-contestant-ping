"""GP4+ unfamiliar circuits: narrow, winding, Zandvoort-or-harder layouts with hairpins, chicanes,
abrupt width changes and starts placed just before the tightest corner.

Usage: python tools/gp4_tracks.py OUT_DIR

Never used for training. DEV4 circuits may be used for tuning; SEAL4 circuits are sealed and are run
only for final candidates. All seeds are new (never used by synth_tracks / holdout_tracks / fresh).

Each circuit: a periodic cubic spline through 14-22 random star-ordered vertices (no self-intersection),
optional S-chicanes (one full sine period of lateral offset over 7-12 m), a piecewise width profile
between 1.22 and 2.6 m with 2-4 m transitions, then accepted only if the road (not just the centerline)
never comes near another part of the circuit and its corner statistics fall in the requested band.
Public reference: Zandvoort width 1.24-2.49 m (median 1.47), curvature p90 0.26, p99 0.46, 8 % of the lap
above 0.3 1/m; the minimum turning radius of the car is 0.78 m (curvature 1.28).
"""
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import LineString

sys.path.insert(0, str(Path(__file__).resolve().parent))
from synth_tracks import SPACING_M, VERGE_M, curvature, write_map  # noqa: E402

# name: (seed, kind, start) ; kind sets the corner band, start "hairpin" rolls the start 2.5 m before the
# tightest corner.
DEV4 = {
    "WindA": (4101, "wind", "plain"), "WindB": (4102, "wind", "hairpin"),
    "TightA": (4201, "tight", "plain"), "TightB": (4202, "tight", "hairpin"),
    "ChicaneA": (4301, "chicane", "plain"), "ChicaneB": (4302, "chicane", "hairpin"),
    "PinchA": (4401, "pinch", "plain"), "PinchB": (4402, "pinch", "hairpin"),
}
SEAL4 = {
    "SealWind": (4911, "wind", "hairpin"), "SealTight": (4921, "tight", "plain"),
    "SealChicane": (4931, "chicane", "hairpin"), "SealPinch": (4941, "pinch", "plain"),
    "SealMixA": (4951, "mix", "hairpin"), "SealMixB": (4961, "mix", "plain"),
}
# FINAL6: generated after SEAL4 had been used once for a configuration decision; run only for the final
# release gate of the final candidates.
FINAL6 = {
    "FinalWind": (5011, "wind", "plain"), "FinalTight": (5021, "tight", "hairpin"),
    "FinalChicane": (5031, "chicane", "plain"), "FinalPinch": (5041, "pinch", "hairpin"),
    "FinalMixA": (5051, "mix", "plain"), "FinalMixB": (5061, "mix", "hairpin"),
}
BANDS = {   # (frac of lap with curvature > 0.3, p99 range, max curvature)
    "wind": ((0.06, 0.18), (0.40, 0.85), 1.20),
    "tight": ((0.08, 0.24), (0.60, 1.05), 1.25),
    "chicane": ((0.06, 0.20), (0.40, 0.90), 1.20),
    "pinch": ((0.05, 0.18), (0.40, 0.85), 1.20),
    "mix": ((0.07, 0.22), (0.50, 1.00), 1.25),
}


def corner_sequence(rng, kind):
    """Signed corner angles (rad) and radii (m), plus the straight before each corner (m). Chicanes are
    explicit opposite-handed corner pairs 0.8-2.5 m apart. Net turning is exactly +2*pi (closed loop)."""
    angles, radii, straights = [], [], []
    n = int(rng.integers(10, 17))
    rmin, rmax = {"tight": (0.95, 4.0), "mix": (0.95, 6.0)}.get(kind, (1.2, 7.5))
    chicanes = int(rng.integers(2, 5)) if kind in ("chicane", "mix") else int(rng.integers(0, 2))
    slots = set(rng.choice(n, size=min(chicanes, n), replace=False).tolist())
    for i in range(n):
        if i in slots:
            side = rng.choice((-1.0, 1.0))
            for k in range(2):
                angles.append(side * (-1) ** k * math.radians(rng.uniform(40.0, 90.0)))
                radii.append(math.exp(rng.uniform(math.log(1.4), math.log(3.5))))
                straights.append(rng.uniform(6.0, 25.0) if k == 0 else rng.uniform(0.8, 2.5))
        else:
            angles.append(rng.choice((-1.0, 1.0), p=(0.4, 0.6)) * math.radians(rng.uniform(35.0, 180.0)))
            radii.append(math.exp(rng.uniform(math.log(rmin), math.log(rmax))))
            straights.append(rng.uniform(2.0, 36.0))
    angles = np.array(angles)
    remainder = 2 * math.pi - angles.sum()
    pos = angles > 0 if remainder > 0 else angles < 0       # grow the corners that turn the right way
    if not pos.any():
        return None
    angles[pos] += remainder / pos.sum()
    if np.abs(angles).max() > math.radians(200.0) or np.abs(angles).min() < math.radians(15.0):
        return None
    return angles, np.array(radii), np.array(straights)


def integrate(angles, radii, straights):
    kappa = []
    for theta, radius, straight in zip(angles, radii, straights):
        kappa += [0.0] * max(1, int(round(straight / SPACING_M)))
        m = max(2, int(round(abs(theta) * radius / SPACING_M)))
        kappa += [theta / (m * SPACING_M)] * m            # preserves each corner angle exactly
    kappa = np.array(kappa)
    kappa = np.convolve(np.r_[kappa[-1:], kappa, kappa[:1]], np.ones(3) / 3, "valid")   # 1.2 m smoothing
    heading = np.cumsum(kappa) * SPACING_M
    xy = np.cumsum(np.column_stack((np.cos(heading), np.sin(heading))), axis=0) * SPACING_M
    return xy, heading, kappa


def base_loop(rng, kind):
    from scipy.optimize import lsq_linear
    spec = corner_sequence(rng, kind)
    if spec is None:
        return None
    angles, radii, straights = spec
    for _ in range(4):                                       # close the loop by adjusting straight lengths
        xy, heading, _ = integrate(angles, radii, straights)
        error = xy[-1] - 0.0                                  # loop starts at the origin
        idx, pos = [], 0
        for theta, radius, straight in zip(angles, radii, straights):
            idx.append(pos)
            pos += max(1, int(round(straight / SPACING_M))) + max(2, int(round(abs(theta) * radius / SPACING_M)))
        u = np.column_stack((np.cos(heading[idx]), np.sin(heading[idx]))).T
        a = np.vstack((100.0 * u, 0.05 * np.eye(len(straights))))
        b = np.r_[-100.0 * error, np.zeros(len(straights))]
        lower = np.minimum(0.8, straights) - straights
        res = lsq_linear(a, b, bounds=(lower, np.full(len(straights), 60.0)))
        straights = straights + res.x
    xy, heading, _ = integrate(angles, radii, straights)
    residual = xy[-1]
    if np.hypot(*residual) > 1.0:
        return None
    xy = xy - np.outer(np.arange(1, len(xy) + 1) / len(xy), residual)   # spread the sub-metre residual
    return np.vstack((np.zeros(2), xy[:-1]))


def width_profile(n, rng, kind):
    """Piecewise widths with 2-4 m transitions; 'pinch' adds short 1.22-1.3 m necks."""
    stations = np.arange(n) * SPACING_M
    length = stations[-1] + SPACING_M
    knots, s = [], 0.0
    choices = (1.25, 1.35, 1.45, 1.6, 1.9, 2.3, 2.6) if kind in ("pinch", "mix") else (1.3, 1.45, 1.6, 1.9, 2.2)
    while s < length:
        knots.append((s, rng.choice(choices)))
        s += rng.uniform(12.0, 40.0)
    width = np.empty(n)
    for i, st in enumerate(stations):
        k = max(j for j, (ks, _) in enumerate(knots) if ks <= st)
        ks, w0 = knots[k]
        w_prev = knots[k - 1][1] if k > 0 else knots[-1][1]
        ramp = rng_ramp = 3.0
        a = min(1.0, (st - ks) / rng_ramp) if ramp else 1.0
        width[i] = w_prev + (w0 - w_prev) * (0.5 - 0.5 * math.cos(math.pi * a))
    if kind in ("pinch", "mix"):
        for _ in range(int(rng.integers(2, 5))):
            c = int(rng.integers(0, n))
            span = int(rng.uniform(4.0, 9.0) / SPACING_M)
            idx = (c + np.arange(-span, span)) % n
            neck = rng.uniform(1.22, 1.30)
            weight = np.cos(np.linspace(-math.pi / 2, math.pi / 2, len(idx))) ** 2
            width[idx] = np.minimum(width[idx], neck + (width[idx] - neck) * (1 - weight))
    return np.clip(width, 1.22, 2.6)


def road_clear(rows):
    """True if no two parts of the road more than 12 m apart along the lap come within 1.2 m
    (edge to edge, verge included), so the camera never sees a shortcut and the map has no merges."""
    xy, half = rows[:, :2], rows[:, 2]
    n = len(xy)
    tree = cKDTree(xy)
    reach = float(2 * half.max() + 2 * VERGE_M + 1.2)
    for i, j in tree.query_pairs(reach):
        gap = min(abs(i - j), n - abs(i - j)) * SPACING_M
        if gap > 12.0 and np.hypot(*(xy[i] - xy[j])) < half[i] + half[j] + 2 * VERGE_M + 1.2:
            return False
    return True


def build(name, seed, kind, start):
    rng = np.random.default_rng(seed)
    (flo, fhi), (plo, phi), kmax = BANDS[kind]
    for attempt in range(8000):
        xy = base_loop(rng, kind)
        if xy is None:
            continue
        half = width_profile(len(xy), rng, kind) / 2
        rows = np.column_stack((xy, half, half))
        kappa = np.abs(curvature(rows))
        frac, p99 = float(np.mean(kappa > 0.3)), float(np.percentile(kappa, 99))
        length = len(rows) * SPACING_M
        if not (flo <= frac <= fhi and plo <= p99 <= phi and kappa.max() <= kmax and 230 <= length <= 650):
            continue
        if not LineString(np.vstack((xy, xy[:1]))).is_simple or not road_clear(rows):
            continue
        if start == "hairpin":
            rows = np.roll(rows, -(int(np.argmax(kappa)) - int(2.5 / SPACING_M)), axis=0)
        rows = rows.copy()
        rows[:, :2] -= rows[0, :2]
        return rows, attempt + 1
    raise SystemExit(f"no acceptable circuit for {name}")


def _job(item):
    group, name, (seed, kind, start) = item
    rows, attempts = build(name, seed, kind, start)
    return group, name, seed, kind, start, rows, attempts


if __name__ == "__main__":
    from multiprocessing import Pool
    out = Path(sys.argv[1])
    items = [(group, name, spec) for group, specs in (("DEV4", DEV4), ("SEAL4", SEAL4), ("FINAL6", FINAL6))
             for name, spec in specs.items()]
    with Pool(min(8, len(items))) as pool:
        built = pool.map(_job, items)
    for group, name, seed, kind, start, rows, attempts in built:
        if True:
            kappa = np.abs(curvature(rows))
            write_map(out / name, rows)
            print(json.dumps({"set": group, "track": name, "seed": seed, "kind": kind, "start": start,
                              "attempts": attempts, "length_m": round(len(rows) * SPACING_M, 1),
                              "width_m": [round(2 * rows[:, 2].min(), 2), round(float(np.median(2 * rows[:, 2])), 2),
                                          round(2 * rows[:, 2].max(), 2)],
                              "curvature_p90": round(float(np.percentile(kappa, 90)), 3),
                              "curvature_p99": round(float(np.percentile(kappa, 99)), 3),
                              "curvature_max": round(float(kappa.max()), 3),
                              "frac_over_0.3": round(float(np.mean(kappa > 0.3)), 3)}))
