"""GP4 Zandvoort & Unfamiliar-Circuit Adversarial Multiplayer Racecraft Benchmark.

Explicitly synthetic F1TENTH ST + PovCamera harness (not official Godot validation).
Tests narrow corners (Zandvoort & Spielberg), 1-2 missed action ticks (deadline-miss
recovery), low-grip/worn-tyre cornering, pit-merge conflicts, crowded starts,
faster rear approachers, cut-ins, alongside drift, and randomized multi-circuit packs.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np

from tools.devin_multicar import OpponentSpec, run_scenario
from tools.gp3_racecraft_bench import _cut_in_when_close, _make_driver_factory, _ramp


def build_targeted_gp4() -> list[tuple[str, dict]]:
    return [
        # 1-2: Narrow Zandvoort side-by-side corners (inside & outside lines)
        ("Z1_zand_narrow_sbs_inside", dict(
            track_name="Zandvoort", duration_s=14.0, ego_s0=35.0, ego_lat0=-0.22,
            render_opponents=True,
            opponents=[OpponentSpec(35.3, +0.34, lambda t, s, es: 3.1, lambda t, s, es: +0.34)],
        )),
        ("Z2_zand_narrow_sbs_outside", dict(
            track_name="Zandvoort", duration_s=14.0, ego_s0=35.0, ego_lat0=+0.22,
            render_opponents=True,
            opponents=[OpponentSpec(35.3, -0.34, lambda t, s, es: 3.1, lambda t, s, es: -0.34)],
        )),
        # 3-4: Close 3m cut-in & inward drift on Zandvoort
        ("Z3_zand_close_cut_in_3m", dict(
            track_name="Zandvoort", duration_s=12.0, ego_s0=0.0, ego_lat0=0.0,
            render_opponents=True,
            opponents=[OpponentSpec(12.0, -0.78, lambda t, s, es: 1.5,
                                    _cut_in_when_close(-0.78, 0.0, 3.2, 1.8))],
        )),
        ("Z4_zand_inward_drift_left", dict(
            track_name="Zandvoort", duration_s=12.0, ego_s0=0.0, ego_lat0=0.0,
            render_opponents=True,
            opponents=[OpponentSpec(0.3, +0.56, lambda t, s, es: 3.3, _ramp(+0.56, +0.05, 0.3, 1.0))],
        )),
        # 5-6: 1-2 consecutive missed actions (held previous command!) mid-corner & in traffic
        ("Z5_missed_2ticks_corner_solo", dict(
            track_name="Zandvoort", duration_s=14.0, ego_s0=25.0, ego_lat0=0.0,
            missed_action_ticks={30, 31, 95, 96},
            opponents=[],
        )),
        ("Z6_missed_2ticks_in_traffic", dict(
            track_name="Zandvoort", duration_s=14.0, ego_s0=0.0, ego_lat0=0.0,
            render_opponents=True,
            missed_action_ticks={24, 25, 70, 71},
            opponents=[
                OpponentSpec(4.5, 0.0, lambda t, s, es: 2.2 if t < 3.0 else 1.2, lambda t, s, es: 0.0),
                OpponentSpec(0.5, +0.62, lambda t, s, es: 3.2, _ramp(+0.62, +0.20, 1.2, 2.2)),
            ],
        )),
        # 7-8: Worn tyres & low-grip cornering on Zandvoort (solo + traffic)
        ("Z7_worn_tyres_low_grip_corner", dict(
            track_name="Zandvoort", duration_s=14.0, ego_s0=25.0, ego_lat0=0.0,
            grip_fraction=0.65, tyre_wear=0.82,
            opponents=[],
        )),
        ("Z8_worn_tyres_low_grip_traffic", dict(
            track_name="Zandvoort", duration_s=14.0, ego_s0=0.0, ego_lat0=0.0,
            render_opponents=True, grip_fraction=0.68, tyre_wear=0.78,
            opponents=[
                OpponentSpec(10.0, -0.55, lambda t, s, es: 1.8,
                             _cut_in_when_close(-0.55, 0.0, 3.8, 1.4)),
            ],
        )),
        # 9: Crowded start into Zandvoort T1 (clean start, no contact exploitation!)
        ("Z9_zand_crowded_start_t1", dict(
            track_name="Zandvoort", duration_s=12.0, ego_s0=0.0, ego_lat0=-0.18,
            render_opponents=True,
            opponents=[
                OpponentSpec(1.8, +0.36, lambda t, s, es: 2.8, lambda t, s, es: +0.34),
                OpponentSpec(3.8, -0.22, lambda t, s, es: 2.5, lambda t, s, es: -0.18),
                OpponentSpec(5.8, +0.25, lambda t, s, es: 2.9, lambda t, s, es: +0.20),
            ],
        )),
        # 10: Faster opponent approaching from behind on Zandvoort
        ("Z10_zand_rear_faster_approacher", dict(
            track_name="Zandvoort", duration_s=12.0, ego_s0=6.0, ego_lat0=-0.12,
            render_opponents=True,
            opponents=[OpponentSpec(2.5, +0.42, lambda t, s, es: 5.5, lambda t, s, es: +0.40)],
        )),
        # 11: Pit exit merge conflict on Zandvoort
        ("Z11_zand_pit_exit_merge", dict(
            track_name="Zandvoort", duration_s=12.0, ego_s0=0.0, ego_lat0=0.0,
            render_opponents=True, pit_lap=2, pit_window_open=True, pit_status="pit_exit",
            opponents=[OpponentSpec(1.2, -0.62, lambda t, s, es: 3.5, _ramp(-0.62, 0.0, 0.4, 1.3))],
        )),
        # 12: Multi-car 3-opponent pack on Spielberg (narrow technical bends)
        ("Z12_spielberg_3car_pack_missed", dict(
            track_name="Spielberg", duration_s=14.0, ego_s0=10.0, ego_lat0=0.0,
            render_opponents=True, missed_action_ticks={40, 41},
            opponents=[
                OpponentSpec(13.5, -0.35, lambda t, s, es: 2.6, _ramp(-0.35, -0.05, 1.5, 2.8)),
                OpponentSpec(16.0, +0.40, lambda t, s, es: 2.2, lambda t, s, es: +0.35),
                OpponentSpec(11.0, +0.58, lambda t, s, es: 3.0, lambda t, s, es: +0.55),
            ],
        )),
        # 13: Slow car on Zandvoort straight (safe passing vs clean follow)
        ("Z13_zand_slow_car_straight", dict(
            track_name="Zandvoort", duration_s=14.0, ego_s0=0.0, ego_lat0=0.0,
            render_opponents=True,
            opponents=[OpponentSpec(4.0, +0.25, lambda t, s, es: 1.6, lambda t, s, es: +0.25)],
        )),
        # 14: Clear-air Zandvoort race pace reference
        ("Z14_zand_clear_air_race", dict(
            track_name="Zandvoort", duration_s=14.0, ego_s0=0.0, ego_lat0=0.0,
            opponents=[],
        )),
    ]


def build_randomized_gp4(seed: int = 101) -> list[tuple[str, dict]]:
    rng = np.random.default_rng(seed)
    cases: list[tuple[str, dict]] = []
    tracks = [("Zandvoort", 8), ("Spielberg", 3), ("Spa", 2), ("Silverstone", 1)]
    for track, count in tracks:
        for i in range(count):
            s0 = float(rng.uniform(0.0, 220.0))
            ego_lat = float(rng.uniform(-0.25, 0.25))
            n_opp = int(rng.integers(1, 4))
            opps = []
            for k in range(n_opp):
                ds = float(rng.uniform(1.8 + 2.5 * k, 5.0 + 4.0 * k))
                l0 = float(rng.uniform(-0.65, 0.65))
                l1 = float(np.clip(l0 + rng.uniform(-0.45, 0.45), -0.65, 0.65))
                v0 = float(rng.uniform(1.4, 3.8))
                t0 = float(rng.uniform(0.4, 3.0))
                t1 = t0 + float(rng.uniform(0.8, 2.0))
                opps.append(OpponentSpec(s0 + ds, l0, lambda t, s, es, v=v0: v, _ramp(l0, l1, t0, t1)))
            grip = float(rng.choice([1.0, 0.865, 0.72]))
            missed = {int(rng.integers(20, 80)), int(rng.integers(20, 80)) + 1} if (i % 3 == 0) else None
            cases.append((
                f"R_{track}_{seed}_{i:02d}",
                dict(track_name=track, duration_s=11.0, ego_s0=s0, ego_lat0=ego_lat,
                     render_opponents=True, grip_fraction=grip, missed_action_ticks=missed,
                     opponents=opps),
            ))
    return cases


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("weights_dir", type=Path)
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--label", type=str, default="candidate")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    factory = _make_driver_factory(args.repo.resolve(), args.weights_dir.resolve())
    cases = build_targeted_gp4() + build_randomized_gp4(seed=args.seed)
    results = []
    for name, kw in cases:
        r = run_scenario(name, factory, **kw)
        results.append(r)
        st = "PASS" if (r["collisions"] == 0 and r["excursions"] == 0) else "FAIL"
        print(f"[{st}] {name:32s} col={r['collisions']} (c={r['car_contacts']} w={r['wall_collisions']}) "
              f"exc={r['excursions']} dist={r['traveled_m']:5.1f}m gap={str(r['min_bumper_gap_m']):>6s} "
              f"max={r['max_step_ms']:4.1f}ms", flush=True)
        gc.collect()

    summary = {
        "label": args.label,
        "episodes": len(results),
        "collision_eps": sum(1 for r in results if r["collisions"] > 0),
        "car_contacts": sum(r["car_contacts"] for r in results),
        "wall_collisions": sum(r["wall_collisions"] for r in results),
        "excursion_eps": sum(1 for r in results if r["excursions"] > 0),
        "avg_progress_m": round(float(np.mean([r["traveled_m"] for r in results])), 2),
        "targeted_progress_m": round(float(np.mean([r["traveled_m"] for r in results[:14]])), 2),
        "clear_zand_m": round(results[13]["traveled_m"], 2),
        "max_step_ms": round(max(r["max_step_ms"] for r in results), 2),
        "fails": [r["scenario"] for r in results if r["collisions"] > 0 or r["excursions"] > 0],
    }
    print("\nSUMMARY:", json.dumps(summary, indent=2), flush=True)
    if args.json_out:
        args.json_out.write_text(json.dumps({"summary": summary, "results": results}, indent=2))


if __name__ == "__main__":
    main()
