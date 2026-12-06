"""Braking safety under every plausible radar sign convention (closing_speed_mps, track_gap_m).

Usage: python -I tools/radar_sign_check.py --policy-dir TREE --weights DIR

The undocumented fields are generated as: closing = s_c * (v_ego - v_opp) with s_c in {+1, -1};
track_gap = +gap, -gap, |gap| or 0 (unpopulated). Scenarios reuse tools/safety_scenarios.py frames and
speed dynamics. Prints JSON: {convention: {scenario: {min_gap_m, collision}}}.
"""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from safety_scenarios import A_MAX, DT_CTRL, DT_PHYS, LENGTH, WIDTH, draw_frame, follow  # noqa: E402

CONVENTIONS = {
    "closing+ gap+": (1, "pos"), "closing- gap+": (-1, "pos"), "closing+ gap-": (1, "neg"),
    "closing- gap-": (-1, "neg"), "closing+ gap|abs|": (1, "abs"), "closing- gap=0": (-1, "zero"),
}


def run(policy_dir, weights):
    sys.path.insert(0, str(policy_dir))
    import driver
    import simulation.grand_prix.policy as P

    straight, bend = draw_frame(None), draw_frame(10.0)

    def episode(conv, frame, v0, opponent, seconds=8.0, radius=None):
        s_c, gap_mode = CONVENTIONS[conv]
        policy = driver.Drive()
        policy.load(weights)
        v, s, min_gap = v0, 0.0, math.inf
        for k in range(int(seconds / DT_CTRL)):
            t = k * DT_CTRL
            s_o, v_o, lane = opponent(t)
            gap = s_o - s
            if radius is None:
                lon, lat = gap, lane
            else:
                theta, r = gap / radius, radius - lane
                lon, lat = r * math.sin(theta), radius - r * math.cos(theta)
            track_gap = {"pos": gap, "neg": -gap, "abs": abs(gap), "zero": 0.0}[gap_mode]
            reading = P.OpponentReading(valid=True, range_m=math.hypot(lon, lat), longitudinal_m=lon, lateral_m=lat,
                                        side=1 if lat >= 0 else -1, track_gap_m=track_gap,
                                        closing_speed_mps=s_c * (v - v_o), track_closing_speed_mps=s_c * (v - v_o),
                                        relative_heading_rad=0.0, length_m=LENGTH, width_m=WIDTH)
            slots = (reading,) + (P.OpponentReading(),) * 3
            action = policy.drive(P.Observation(frame, v, k, "race", opponents=slots))
            for v in follow(v, action.target_speed_mps):
                s += v * DT_PHYS
                if abs(lane) < WIDTH:
                    min_gap = min(min_gap, opponent(t)[0] - s - LENGTH)
        return {"min_gap_m": round(min_gap, 3), "collision": bool(min_gap <= 0)}

    def leader(t, gap=6.0, v=5.5, t_brake=1.0):
        if t < t_brake:
            return gap + v * t, v, 0.0
        tb = min(t - t_brake, v / A_MAX)
        return gap + v * t_brake + v * tb - 0.5 * A_MAX * tb * tb, max(0.0, v - A_MAX * (t - t_brake)), 0.0

    scenarios = {
        "stopped_car_25m_from_6.8": lambda c: episode(c, straight, 6.8, lambda t: (25.0, 0.0, 0.0)),
        "slower_car_10m_2mps": lambda c: episode(c, straight, 6.8, lambda t: (10.0 + 2.0 * t, 2.0, 0.0)),
        "leader_emergency_stop": lambda c: episode(c, straight, 5.5, leader),
        "bend_r10_stopped_car_14m": lambda c: episode(c, bend, 5.5, lambda t: (14.0, 0.0, 0.0), radius=10.0),
        "grid_start_car_1.6m": lambda c: episode(
            c, straight, 0.0, lambda t: (1.6 + (0 if t < 2 else 2.0 * (t - 2) ** 2), 0.0 if t < 2 else 4.0 * (t - 2), 0.0), 6.0),
    }
    return {conv: {name: fn(conv) for name, fn in scenarios.items()} for conv in CONVENTIONS}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy-dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.policy_dir.resolve(), args.weights.resolve())))
