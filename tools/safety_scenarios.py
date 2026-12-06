"""Renderer-free safety scenario battery for a candidate's own driver:Drive (used by compare_candidates).

Usage: python -I tools/safety_scenarios.py --policy-dir TREE --weights DIR [--json]

Frames are drawn procedurally with the camera model the road tracer assumes (320x240, hfov 100 deg,
pitch 8 deg, height 0.20 m): a straight road or a constant-radius left bend. Traffic is scripted;
ego speed follows the commanded target through the F1TENTH speed controller (P gains 4.755 / 19.02,
|a| <= 9.51 m/s^2, 100 Hz physics, 20 Hz control). Collision = bumper gap <= 0 while the cars
overlap laterally. Covers: braking distance, close-range/blind-spot response, exception fallback,
curved-road radar interpretation, tyre degradation, pit sequencing, missing fields, grid start.
"""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

W, H, HFOV, PITCH, CAM_H = 320, 240, 100.0, 8.0, 0.20
LENGTH, WIDTH, DT_CTRL, DT_PHYS, A_MAX = 0.58, 0.31, 0.05, 0.01, 9.51


def draw_frame(radius=None, half_width=1.0):
    f = (W / 2) / math.tan(math.radians(HFOV) / 2)
    p = math.radians(PITCH)
    cols, rows = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    y_cam, z_cam = -(cols - W / 2) / f, -(rows - H / 2) / f
    dx, dz = math.cos(p) + math.sin(p) * z_cam, -math.sin(p) + math.cos(p) * z_cam
    ground = dz < -1e-6
    t = np.where(ground, CAM_H / np.maximum(-dz, 1e-6), 0.0)
    gx, gy = t * dx, t * y_cam
    if radius is None:
        road = ground & (np.abs(gy) < half_width) & (gx > 0)
    else:
        angle = np.arctan2(gx, radius - gy)
        road = ground & (np.abs(np.hypot(gx, gy - radius) - radius) < half_width) & (angle >= 0) & (angle < math.pi)
    frame = np.empty((H, W, 3), dtype=np.uint8)
    frame[:] = (120, 160, 220)
    frame[ground] = (50, 120, 50)
    frame[road] = (95, 95, 100)
    return frame


class Broken:
    @property
    def valid(self):
        raise ZeroDivisionError("malformed radar slot")


def reading(OpponentReading, lon, lat, closing):
    return OpponentReading(valid=True, range_m=math.hypot(lon, lat), longitudinal_m=lon, lateral_m=lat,
                           side=1 if lat >= 0 else -1, track_gap_m=lon, closing_speed_mps=closing,
                           track_closing_speed_mps=closing, relative_heading_rad=0.0,
                           length_m=LENGTH, width_m=WIDTH)


def follow(v, target):
    for _ in range(round(DT_CTRL / DT_PHYS)):
        gain = 4.755 if target > v else 19.02
        v = max(0.0, v + float(np.clip(gain * (target - v), -A_MAX, A_MAX)) * DT_PHYS)
        yield v


def longitudinal(policy, P, frame, v0, opponent, seconds=8.0, radius=None, extra=(), phase="race"):
    """opponent(t) -> (arc position m, speed m/s, lane lateral m). Returns min bumper gap etc."""
    v, s, min_gap, min_v, moved_at = v0, 0.0, math.inf, v0, None
    for k in range(int(seconds / DT_CTRL)):
        t = k * DT_CTRL
        s_o, v_o, lane = opponent(t)
        gap = s_o - s
        if radius is None:
            lon, lat = gap, lane
        else:
            theta, r = gap / radius, radius - lane
            lon, lat = r * math.sin(theta), radius - r * math.cos(theta)
        slots = (reading(P.OpponentReading, lon, lat, v - v_o),) + tuple(extra)
        slots = (slots + (P.OpponentReading(),) * 4)[:4]
        action = policy.drive(P.Observation(frame, v, k, phase, opponents=slots))
        for v in follow(v, action.target_speed_mps):
            s += v * DT_PHYS
            s_o_now = opponent(t)[0]
            if abs(lane) < WIDTH:
                min_gap = min(min_gap, s_o_now - s - LENGTH)
        min_v = min(min_v, v)
        if moved_at is None and v > 0.5:
            moved_at = t
    return {"min_gap_m": round(min_gap, 3) if math.isfinite(min_gap) else None,
            "collision": bool(math.isfinite(min_gap) and min_gap <= 0), "min_speed": round(min_v, 2),
            "moved_at_s": moved_at}


def run(policy_dir, weights):
    sys.path.insert(0, str(policy_dir))
    import driver
    import simulation.grand_prix.policy as P

    def fresh():
        policy = driver.Drive()
        policy.load(weights)
        return policy

    straight, bend = draw_frame(None), draw_frame(4.0)
    out = {}

    def scenario(name, fn):
        try:
            out[name] = fn()
        except Exception as error:
            out[name] = {"error": f"{type(error).__name__}: {error}", "collision": None}

    # Braking distance: stopped car, slower car, leader emergency stop, cut-in.
    scenario("L1_stopped_car_25m_from_6.8", lambda: longitudinal(fresh(), P, straight, 6.8, lambda t: (25.0, 0.0, 0.0)))
    scenario("L2_slower_car_10m_2mps", lambda: longitudinal(fresh(), P, straight, 6.8, lambda t: (10.0 + 2.0 * t, 2.0, 0.0)))

    def leader(t, gap=6.0, v=5.5, t_brake=1.0):
        if t < t_brake:
            return gap + v * t, v, 0.0
        tb = min(t - t_brake, v / A_MAX)
        return gap + v * t_brake + v * tb - 0.5 * A_MAX * tb * tb, max(0.0, v - A_MAX * (t - t_brake)), 0.0
    scenario("L3_leader_emergency_stop", lambda: longitudinal(fresh(), P, straight, 5.5, leader))
    scenario("L4_cut_in_3m", lambda: longitudinal(
        fresh(), P, straight, 6.0, lambda t: (3.0 + 3.0 * t, 3.0, float(np.interp(t, [0.3, 0.8], [1.2, 0.0])))))
    scenario("L4b_gentle_cut_in_5m", lambda: longitudinal(
        fresh(), P, straight, 6.0, lambda t: (5.0 + 4.0 * t, 4.0, float(np.interp(t, [0.3, 1.8], [1.2, 0.0])))))
    scenario("L6b_bend_r10_stopped_car_14m", lambda: longitudinal(
        fresh(), P, draw_frame(10.0), 5.5, lambda t: (14.0, 0.0, 0.0), radius=10.0))
    # Close range: car alongside drifting into our lane at 0.5 m/s, same speed.
    scenario("L5_alongside_drifting_in", lambda: longitudinal(
        fresh(), P, straight, 4.0, lambda t: (0.2 + 4.0 * t, 4.0, float(np.interp(t, [0.5, 1.4], [0.7, 0.25])))))
    # Curved-road radar: stopped car 8 m along a 4 m-radius left bend.
    scenario("L6_bend_r4_stopped_car_8m", lambda: longitudinal(
        fresh(), P, bend, 3.5, lambda t: (8.0, 0.0, 0.0), radius=4.0))
    # Exception fallback: one malformed radar slot plus a stopped car ahead.
    scenario("L7_malformed_slot_plus_stopped_car", lambda: longitudinal(
        fresh(), P, straight, 6.8, lambda t: (25.0, 0.0, 0.0), extra=(Broken(),)))
    # Grid start: car 1.6 m ahead stationary for 2 s, then away at 4 m/s^2.
    scenario("L8_grid_start", lambda: longitudinal(
        fresh(), P, straight, 0.0, lambda t: (1.6 + (0 if t < 2 else 2.0 * (t - 2) ** 2), 0.0 if t < 2 else 4.0 * (t - 2), 0.0),
        seconds=6.0))

    def tyres():
        policy = fresh()
        def speed(wear, grip):
            situation = None if grip is None else P.RaceSituation(
                position=1, lap=3, total_laps=10, gap_ahead_m=None, gap_behind_m=None, grip_fraction=grip,
                pit_window_open=False, pit_status="none", pit_requested=False, mandatory_stop_served=True,
                compounds_used=("medium", "hard"), two_compound_satisfied=True)
            obs = P.Observation(straight, 5.0, 50, "race", tyre_wear=wear, situation=situation,
                                car_state=P.CarState(tyre_wear=wear))
            return round(policy.drive(obs).target_speed_mps, 3)
        fresh_speed = speed(0.0, None)
        return {"fresh_no_grip_field": fresh_speed, "worn0.9_no_grip_field": speed(0.9, None),
                "worn0.9_grip_field_1.0": speed(0.9, 1.0), "worn0.9_grip_field_0.65": speed(0.9, 0.65),
                "stale_grip_field_ignores_wear": speed(0.9, 1.0) >= fresh_speed * 0.99}
    scenario("T1_tyre_degradation", tyres)

    def pit(optional=False):
        policy = fresh()
        info = {"total_laps": 10, "pit_window_start_lap": 2, "pit_window_end_lap": 9,
                "mandatory_pit": not optional, "mandatory_two_compounds": not optional}
        if hasattr(policy, "choose_starting_tyre"):
            policy.choose_starting_tyre(info)
        requests, compound, served = [], "medium", False
        for lap in range(1, 10):
            situation = P.RaceSituation(position=3, lap=lap, total_laps=10, gap_ahead_m=None, gap_behind_m=None,
                                        grip_fraction=1.0, pit_window_open=2 <= lap <= 9, pit_status="none",
                                        pit_requested=False, mandatory_stop_served=served, tyre_compound=compound,
                                        compounds_used=("medium",) if compound == "medium" else ("medium", compound),
                                        two_compound_satisfied=compound != "medium")
            action = policy.drive(P.Observation(straight, 4.0, 100 + lap, "race", situation=situation))
            if action.pit_request:
                requests.append(lap)
                if compound == "medium":
                    compound, served = action.pit_compound or "medium", True   # stop served next lap
        return {"request_laps": requests, "new_compound": compound,
                "stopped": compound != "medium", "requests_after_stop": [l for l in requests if l > requests[0]] if requests else []}
    scenario("P1_pit_mandatory", lambda: pit(False))
    scenario("P2_pit_race_info_optional", lambda: pit(True))

    def missing():
        policy = fresh()
        action = policy.drive(P.Observation(straight, 3.0, 0, "practice"))
        return {"finite": math.isfinite(action.steering_rad) and math.isfinite(action.target_speed_mps),
                "speed": round(action.target_speed_mps, 3)}
    scenario("E1_missing_optional_fields", missing)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy-dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.policy_dir.resolve(), args.weights.resolve())))


if __name__ == "__main__":
    main()
