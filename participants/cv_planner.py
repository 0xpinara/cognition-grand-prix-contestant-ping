"""Camera geometry and speed planning for the official solo time trial."""

from functools import lru_cache
import math

import numpy as np
import numpy.ma  # noqa: F401  np.median() imports numpy.ma lazily on its first call: 6-25 ms inside a timed tick

from simulation.grand_prix.policy import Action, Observation


_DISTANCES = np.arange(1.0, 10.25, 0.25)
_LATERAL = np.linspace(-7.0, 7.0, 561)
_HALF_WIDTH = 1.1
_MAX_SPEED = 6.8
_LATERAL_ACCEL = 4.2
_BRAKING = 3.4
_REACTION_S = 0.25


@lru_cache(maxsize=4)
def _ground_pixels(height: int, width: int, hfov_deg=100, pitch_deg=8, camera_height=0.20,
                   camera_forward=0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    focal = width / (2 * math.tan(math.radians(hfov_deg / 2)))
    pitch = math.radians(pitch_deg)
    distance = _DISTANCES - camera_forward
    depth = distance * math.cos(pitch) + camera_height * math.sin(pitch)
    rows = height / 2 + focal * (camera_height * math.cos(pitch) - distance * math.sin(pitch)) / depth
    cols = width / 2 - focal * _LATERAL[None, :] / depth[:, None]
    visible = (cols >= 0) & (cols < width) & (rows[:, None] >= 0) & (rows[:, None] < height)
    return np.clip(rows.astype(int), 0, height - 1), np.clip(cols.astype(int), 0, width - 1), visible


@lru_cache(maxsize=4)
def _ground_bounds(height: int, width: int, hfov_deg=100, pitch_deg=8, camera_height=0.20,
                   camera_forward=0.0) -> tuple[np.ndarray, np.ndarray]:
    _, _, visible = _ground_pixels(height, width, hfov_deg, pitch_deg, camera_height, camera_forward)
    firsts = np.empty(visible.shape[0], dtype=np.float64)
    lasts = np.empty(visible.shape[0], dtype=np.float64)
    for idx, in_view in enumerate(visible):
        hits = np.flatnonzero(in_view)
        if len(hits):
            firsts[idx] = _LATERAL[hits[0]]
            lasts[idx] = _LATERAL[hits[-1]]
        else:
            firsts[idx] = math.nan
            lasts[idx] = math.nan
    return firsts, lasts


def road_edges_near(frame: np.ndarray, calibration=()) -> tuple[float, float] | None:
    """Return visible (right_edge_m, left_edge_m) of the road 1.0-2.0 m ahead, or None if symmetric/unseen."""
    h, w = frame.shape[:2]
    rows, cols, visible = _ground_pixels(h, w, *calibration)
    firsts, lasts = _ground_bounds(h, w, *calibration)
    near_rows, near_cols, near_vis = rows[:5], cols[:5], visible[:5]
    samples = frame[near_rows[:, None], near_cols].astype(np.int16)
    red, green, blue = samples[:, :, 0], samples[:, :, 1], samples[:, :, 2]
    road = near_vis & (np.abs(red - green) <= 23) & (np.abs(blue - green) <= 26)
    road &= (green >= 14) & (green <= 245)

    n_strips, n_lat = road.shape
    padded = np.empty((n_strips, n_lat + 2), dtype=bool)
    padded[:, 0] = False
    padded[:, -1] = False
    padded[:, 1:-1] = road
    transitions = padded[:, 1:] != padded[:, :-1]

    lows_out, highs_out = [], []
    for idx in range(n_strips):
        edges = np.flatnonzero(transitions[idx])
        if edges.size == 0:
            continue
        lows = _LATERAL[edges[::2]]
        highs = _LATERAL[edges[1::2] - 1]
        broad = (highs - lows) >= 0.35
        lows, highs = lows[broad], highs[broad]
        if lows.size == 0:
            continue
        # Span across all visible road segments on this near strip (handles an opponent splitting the strip).
        lo, hi = float(lows[0]), float(highs[-1])
        first, last = float(firsts[idx]), float(lasts[idx])
        if lo == first and hi == last:
            continue
        lows_out.append(lo)
        highs_out.append(hi)
    if not lows_out:
        return None
    return float(np.median(lows_out)), float(np.median(highs_out))


@lru_cache(maxsize=4)
def _ground_flat(height: int, width: int, hfov_deg=100, pitch_deg=8, camera_height=0.20,
                 camera_forward=0.0) -> tuple[np.ndarray, np.ndarray]:
    rows, cols, visible = _ground_pixels(height, width, hfov_deg, pitch_deg, camera_height, camera_forward)
    return np.ascontiguousarray(rows[:, None] * width + cols, dtype=np.intp), visible


_PADDED_BUF = np.zeros((len(_DISTANCES), len(_LATERAL) + 2), dtype=bool)


def _centerline(frame: np.ndarray, calibration=(), occluders=()) -> tuple[np.ndarray, np.ndarray]:
    h, w = frame.shape[:2]
    flat_idx, visible = _ground_flat(h, w, *calibration)
    firsts, lasts = _ground_bounds(h, w, *calibration)
    samples = frame.reshape(-1, 3)[flat_idx]
    red = samples[:, :, 0]
    green = samples[:, :, 1]
    blue = samples[:, :, 2]
    # Unsigned absolute difference avoids allocating a 3-channel int16 copy every tick.
    rg_diff = np.maximum(red, green) - np.minimum(red, green)
    bg_diff = np.maximum(blue, green) - np.minimum(blue, green)
    road = visible & (rg_diff <= 23) & (bg_diff <= 26) & (green >= 14) & (green <= 245)

    n_strips = road.shape[0]
    padded = _PADDED_BUF
    padded[:, 1:-1] = road
    transitions = padded[:, 1:] != padded[:, :-1]

    centers = []
    previous = 0.0
    for idx in range(n_strips):
        edges = np.flatnonzero(transitions[idx])
        if edges.size == 0:
            break
        if edges.size > 2:
            gaps = edges[2::2] - edges[1:-1:2]
            join_mask = gaps <= 5
            if occluders:
                d = float(_DISTANCES[idx])
                gap_los = _LATERAL[edges[1:-1:2] - 1]
                gap_his = _LATERAL[edges[2::2]]
                for olon, olat, ohlen, ohwid in occluders:
                    if d >= max(0.9, olon - ohlen - 0.5):
                        scale = d / max(olon, 0.5)
                        lat_s = olat * scale
                        hw_s = (ohwid + 0.22) * max(1.0, scale)
                        join_mask |= (gap_his >= lat_s - hw_s) & (gap_los <= lat_s + hw_s)
            join = np.flatnonzero(join_mask)
            if join.size:
                mask = np.ones(edges.size, dtype=bool)
                mask[2 * join + 1] = False
                mask[2 * join + 2] = False
                edges = edges[mask]
        lows = _LATERAL[edges[::2]]
        highs = _LATERAL[edges[1::2] - 1]
        broad = (highs - lows) >= 0.35
        if not broad.all():
            lows, highs = lows[broad], highs[broad]
        if lows.size == 0:
            break
        if lows.size == 1:
            g0 = max(lows[0] - previous, previous - highs[0])
            if g0 > 0.4:
                break
            low, high = float(lows[0]), float(highs[0])
        else:
            gap = np.maximum(lows - previous, previous - highs)
            index = int(np.argmin(gap + 0.15 * np.abs((lows + highs) * 0.5 - previous)))
            if gap[index] > 0.4:
                break
            low, high = float(lows[index]), float(highs[index])
        first, last = float(firsts[idx]), float(lasts[idx])
        if low == first and high == last:
            minimum_center = high - _HALF_WIDTH
            maximum_center = low + _HALF_WIDTH
            center = (min(maximum_center, max(minimum_center, previous))
                      if minimum_center <= maximum_center else previous)
        elif low == first:
            center = high - _HALF_WIDTH
        elif high == last:
            center = low + _HALF_WIDTH
        else:
            center = (low + high) * 0.5
        if centers and abs(center - previous) > 0.65:
            break
        centers.append(center)
        previous = center
    return _DISTANCES[:len(centers)], np.asarray(centers)


def _target_speed(x: np.ndarray, y: np.ndarray, current_speed: float) -> float:
    # Curvature from triples of projected centers spaced one metre apart.
    dx = np.diff(x[::4])
    dy = np.diff(y[::4])
    lengths = np.hypot(dx, dy)
    headings = np.arctan2(dy, dx)
    curvature = np.abs(np.diff(headings)) / ((lengths[:-1] + lengths[1:]) / 2)
    limits = np.sqrt(_LATERAL_ACCEL / np.maximum(curvature, 1e-4))
    distance = np.r_[x[::4][1:-1], x[-1]]
    limits = np.r_[limits, 1.6 if x[-1] < _DISTANCES[-1] else _MAX_SPEED]
    available = np.maximum(0.0, distance - max(0.0, current_speed) * _REACTION_S - 0.6)
    return float(min(_MAX_SPEED, np.min(np.sqrt(limits**2 + 2 * _BRAKING * available))))


class Driver:
    camera_calibration = ()

    def drive(self, observation: Observation) -> Action:
        x, y = _centerline(observation.frame, self.camera_calibration)
        if not len(x):
            return Action(0.0, 0.0)
        lookahead = np.clip(0.90 + 0.16 * observation.speed_mps, 1.0, 1.75)
        forward = min(lookahead, x[-1])
        lateral = float(np.interp(forward, x, y))
        curvature = 2 * lateral / (forward**2 + lateral**2)
        steer = float(np.clip(math.atan(0.33 * curvature), -0.4, 0.4))
        local_limit = math.sqrt(_LATERAL_ACCEL / max(abs(curvature), 1e-4))
        speed = min(local_limit, _target_speed(x, y, observation.speed_mps))
        return Action(steer, speed)


drive = Driver().drive


def _corridor(frame: np.ndarray, calibration=(), occluders=()) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Same trace as _centerline, plus the drivable lateral span of every strip: returns
    (distances, centers, lows, highs). An edge clipped by the camera's field of view is reported at the
    clipped (visible) position, so the span never extends past road the camera has actually seen."""
    h, w = frame.shape[:2]
    flat_idx, visible = _ground_flat(h, w, *calibration)
    firsts, lasts = _ground_bounds(h, w, *calibration)
    samples = frame.reshape(-1, 3)[flat_idx]
    red = samples[:, :, 0]
    green = samples[:, :, 1]
    blue = samples[:, :, 2]
    rg_diff = np.maximum(red, green) - np.minimum(red, green)
    bg_diff = np.maximum(blue, green) - np.minimum(blue, green)
    road = visible & (rg_diff <= 23) & (bg_diff <= 26) & (green >= 14) & (green <= 245)

    n_strips = road.shape[0]
    padded = np.zeros((n_strips, road.shape[1] + 2), dtype=bool)
    padded[:, 1:-1] = road
    transitions = padded[:, 1:] != padded[:, :-1]

    centers, span_lo, span_hi = [], [], []
    previous = 0.0
    for idx in range(n_strips):
        edges = np.flatnonzero(transitions[idx])
        if edges.size == 0:
            break
        if edges.size > 2:
            gaps = edges[2::2] - edges[1:-1:2]
            join_mask = gaps <= 5
            if occluders:
                d = float(_DISTANCES[idx])
                gap_los = _LATERAL[edges[1:-1:2] - 1]
                gap_his = _LATERAL[edges[2::2]]
                for olon, olat, ohlen, ohwid in occluders:
                    if d >= max(0.9, olon - ohlen - 0.5):
                        scale = d / max(olon, 0.5)
                        lat_s = olat * scale
                        hw_s = (ohwid + 0.22) * max(1.0, scale)
                        join_mask |= (gap_his >= lat_s - hw_s) & (gap_los <= lat_s + hw_s)
            join = np.flatnonzero(join_mask)
            if join.size:
                mask = np.ones(edges.size, dtype=bool)
                mask[2 * join + 1] = False
                mask[2 * join + 2] = False
                edges = edges[mask]
        lows = _LATERAL[edges[::2]]
        highs = _LATERAL[edges[1::2] - 1]
        broad = (highs - lows) >= 0.35
        if not broad.all():
            lows, highs = lows[broad], highs[broad]
        if lows.size == 0:
            break
        if lows.size == 1:
            g0 = max(lows[0] - previous, previous - highs[0])
            if g0 > 0.4:
                break
            low, high = float(lows[0]), float(highs[0])
        else:
            gap = np.maximum(lows - previous, previous - highs)
            index = int(np.argmin(gap + 0.15 * np.abs((lows + highs) * 0.5 - previous)))
            if gap[index] > 0.4:
                break
            low, high = float(lows[index]), float(highs[index])
        first, last = float(firsts[idx]), float(lasts[idx])
        if low == first and high == last:
            minimum_center = high - _HALF_WIDTH
            maximum_center = low + _HALF_WIDTH
            center = (min(maximum_center, max(minimum_center, previous))
                      if minimum_center <= maximum_center else previous)
        elif low == first:
            center = high - _HALF_WIDTH
        elif high == last:
            center = low + _HALF_WIDTH
        else:
            center = (low + high) * 0.5
        if centers and abs(center - previous) > 0.65:
            break
        centers.append(center)
        span_lo.append(low)
        span_hi.append(high)
        previous = center
    n = len(centers)
    return _DISTANCES[:n], np.asarray(centers), np.asarray(span_lo), np.asarray(span_hi)


@lru_cache(maxsize=64)
def _bending(n: int, spacing: float, center_weight: float) -> np.ndarray:
    """Normal matrix of sum((y[i-1] - 2 y[i] + y[i+1]) / h^2)^2 + w * sum((y - c)^2)."""
    d2 = np.zeros((n - 2, n))
    for i in range(n - 2):
        d2[i, i:i + 3] = (1.0, -2.0, 1.0)
    return d2.T @ d2 / spacing ** 4 + center_weight * np.eye(n)


def racing_line(x: np.ndarray, center: np.ndarray, low: np.ndarray, high: np.ndarray, margin: float,
                center_weight: float = 0.5, passes: int = 5) -> np.ndarray:
    """Receding-horizon racing line inside the visible road: the line through the traced strips that
    minimises squared curvature plus `center_weight` x squared offset from the centre, with every strip
    kept inside [low + margin, high - margin] (the centre where the span is narrower than 2 * margin).
    On a straight it is the centre line; ahead of a bend it moves to the outside, through the bend it
    cuts toward the inside and it straightens toward the exit. Small dense active-set solve (n <= 37)."""
    n = len(x)
    if n < 6:
        return center
    lb = np.minimum(low + margin, center)
    ub = np.maximum(high - margin, center)
    a = _bending(n, float(x[1] - x[0]), float(center_weight))
    b = center_weight * center
    fixed = np.zeros(n, dtype=bool)
    value = np.zeros(n)
    y = center.astype(np.float64)
    for _ in range(passes):
        free = ~fixed
        rhs = b[free] - a[np.ix_(free, fixed)] @ value[fixed]
        y = value.copy()
        y[free] = np.linalg.solve(a[np.ix_(free, free)], rhs)
        low_hit, high_hit = free & (y < lb - 1e-9), free & (y > ub + 1e-9)
        if not (low_hit.any() or high_hit.any()):
            break
        value[low_hit], value[high_hit] = lb[low_hit], ub[high_hit]
        fixed |= low_hit | high_hit
    return np.clip(y, lb, ub)
