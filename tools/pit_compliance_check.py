"""Pit-rule compliance of a candidate's own driver:Drive over scripted 10-lap race sequences.

Usage: python -I tools/pit_compliance_check.py --policy-dir TREE --weights DIR

Each sequence feeds one observation per lap (window laps 2-9 unless stated) and applies the stop
when requested (compound changes on the next lap; served/compound flags may lag). Checks: exactly
one stop on a different compound when required, no request outside the window, no repeated stops
after a served stop (unless worn beyond the cliff), and behaviour when race_info marks it optional.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np


def run(policy_dir, weights):
    sys.path.insert(0, str(policy_dir))
    import driver
    import simulation.grand_prix.policy as P

    frame = np.full((240, 320, 3), 96, dtype=np.uint8)
    frame[:100] = (120, 160, 220)

    def sequence(*, optional=False, window=(2, 9), flag_lag=0, wear_after=0.2, degradation=1.0,
                 race_info=True, contradictory=False, flicker=False, status="none", status_after=None,
                 status_until_window=None):
        policy = driver.Drive()
        policy.load(weights)
        info = {"total_laps": 10, "pit_window_start_lap": window[0], "pit_window_end_lap": window[1],
                "mandatory_pit": not optional, "mandatory_two_compounds": not optional,
                "track_length_m": 470.0, "track_degradation": degradation}
        if contradictory:
            info.update(mandatory_pit=False, mandatory_two_compounds=True, pit_window_end_lap=1)
        start = (policy.choose_starting_tyre(info) if race_info and hasattr(policy, "choose_starting_tyre")
                 else "medium")
        compound, used, served_at, requests, stops = start, [start], None, [], []
        for lap in range(1, 11):
            in_window = window[0] <= lap <= window[1]
            flags_served = served_at is not None and lap >= served_at + flag_lag
            # first stint wears 0.15/lap; the stint after the first stop starts at `wear_after`
            # (a degraded set) and every later set starts fresh
            base = 0.0 if not stops else (wear_after if len(stops) == 1 else 0.05)
            wear = 0.15 * lap if not stops else base + 0.05 * (lap - stops[-1])
            situation = P.RaceSituation(
                position=3, lap=lap, total_laps=10, gap_ahead_m=None, gap_behind_m=None, grip_fraction=1.0,
                pit_window_open=in_window,
                pit_status=(status_until_window if status_until_window and lap < window[0] else
                            status if not stops else (status_after or status)), pit_requested=False,
                mandatory_stop_served=flags_served, tyre_compound=compound,
                compounds_used=tuple(used) if flags_served or not stops else (used[0],),
                track_degradation=degradation, two_compound_satisfied=flags_served and len(set(used)) >= 2)
            if flicker and lap == window[0] and not stops:          # one tick reporting a different compound
                other = next(c for c in ("soft", "medium", "hard") if c != compound)
                flick = P.RaceSituation(**{**situation.__dict__, "tyre_compound": other})
                policy.drive(P.Observation(frame, 4.0, 100 * lap - 1, "race", tyre_wear=min(1.0, wear),
                                           situation=flick, car_state=P.CarState(tyre_wear=min(1.0, wear), tyre_compound=other)))
            action = policy.drive(P.Observation(frame, 4.0, 100 * lap, "race", tyre_wear=min(1.0, wear),
                                                situation=situation, car_state=P.CarState(tyre_wear=min(1.0, wear))))
            if action.pit_request:
                requests.append(lap)
                if in_window and (not stops or stops[-1] < lap - 1):
                    new = action.pit_compound or compound
                    stops.append(lap)
                    compound = new
                    used.append(new)
                    served_at = lap + 1
        return {"start": start, "stops": stops, "compounds": used, "requests": requests,
                "two_compounds": len(set(used)) >= 2, "outside_window": [l for l in requests
                                                                          if not window[0] <= l <= window[1]]}

    return {
        "mandatory": sequence(),
        "mandatory_flags_lag_2_laps": sequence(flag_lag=2),
        "race_info_optional": sequence(optional=True),
        "high_degradation_worn_after_stop": sequence(wear_after=0.85, degradation=1.6),
        "window_never_opens": sequence(window=(11, 11)),
        "no_race_info": sequence(race_info=False),
        "contradictory_race_info": sequence(contradictory=True),
        "compound_flicker_before_stop": sequence(flicker=True),
        "flags_lag_2_laps_fresh_tyres": sequence(flag_lag=2, wear_after=0.02),
        # undocumented pit_status strings seen or plausible in official telemetry
        "status_not_required_throughout": sequence(status="not_required"),
        "status_not_required_before_window": sequence(status_until_window="not_required"),
        "status_not_required_after_stop": sequence(status_after="not_required"),
        "status_required_throughout": sequence(status="required"),
        "contradictory_and_not_required": sequence(contradictory=True, status="not_required"),
        "no_race_info_and_not_required": sequence(race_info=False, status="not_required"),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy-dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.policy_dir.resolve(), args.weights.resolve())))
