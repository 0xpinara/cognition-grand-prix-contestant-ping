"""GP3 Spa-prioritized multiplayer safety & competitive racecraft benchmark.

Synthetic F1TENTH ST + PovCamera + ABI v1 harness built on tools/devin_multicar.py
(NOT official Godot validation). Measures collisions, excursions, progress (m),
overtaking success, stuck time, and step latency across:
  - 12 targeted adversarial GP3 Spa scenarios (including A4's close cut-in ~3m and
    inward drift from alongside failures)
  - 18 seeded randomized Monte Carlo multi-car scenarios (10 Spa + 8 across
    Silverstone, Spielberg, Zandvoort)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.devin_multicar import OpponentSpec, run_scenario  # noqa: E402


def _make_driver_factory(repo_dir: Path, weights_dir: Path):
    repo_str = str(repo_dir.resolve())

    def factory():
        for mod in list(sys.modules):
            if mod == "driver" or mod.startswith("participants"):
                del sys.modules[mod]
        if not sys.path or sys.path[0] != repo_str:
            sys.path.insert(0, repo_str)
        import driver  # type: ignore
        policy = driver.Drive()
        policy.load(weights_dir)
        return policy

    return factory


def _ramp(start_lat: float, end_lat: float, t0: float, dur: float):
    def fn(t: float, _s: float, _es: float) -> float:
        if t < t0:
            return start_lat
        frac = min(1.0, (t - t0) / max(dur, 1e-3))
        return start_lat + frac * (end_lat - start_lat)
    return fn


def _cut_in_when_close(start_lat: float, end_lat: float, trigger_gap_m: float, rate_mps: float):
    state = {"t_trig": None}

    def fn(t: float, s: float, es: float) -> float:
        gap = (s - es) % 560.0
        if gap > 280.0:
            gap -= 560.0
        if state["t_trig"] is None and 0.5 < gap <= trigger_gap_m:
            state["t_trig"] = t
        if state["t_trig"] is None:
            return start_lat
        dt = max(0.0, t - state["t_trig"])
        sign = 1.0 if end_lat >= start_lat else -1.0
        val = start_lat + sign * rate_mps * dt
        return min(end_lat, val) if sign > 0 else max(end_lat, val)

    return fn


def build_targeted_spa() -> list[tuple[str, dict]]:
    return [
        # 1 & 2: Close cut-in ~3 m ahead at full Spa race pace (A4 contact repro)
        ("T1_close_cut_in_3m_right", dict(
            track_name="Spa", duration_s=10.0, ego_s0=0.0, ego_lat0=0.0, render_opponents=True,
            opponents=[OpponentSpec(12.0, -0.82, lambda t, s, es: 1.4, _cut_in_when_close(-0.82, 0.0, 3.2, 1.8))],
        )),
        ("T2_close_cut_in_3m_left", dict(
            track_name="Spa", duration_s=10.0, ego_s0=0.0, ego_lat0=0.0, render_opponents=True,
            opponents=[OpponentSpec(12.0, +0.82, lambda t, s, es: 1.4, _cut_in_when_close(+0.82, 0.0, 3.2, 1.8))],
        )),
        # 3 & 4: Car drifting inward from alongside at Spa race pace (A4 contact repro)
        ("T3_inward_drift_alongside_right", dict(
            track_name="Spa", duration_s=10.0, ego_s0=0.0, ego_lat0=0.0, render_opponents=True,
            opponents=[OpponentSpec(0.3, -0.58, lambda t, s, es: 3.4, _ramp(-0.58, -0.05, 0.3, 1.0))],
        )),
        ("T4_inward_drift_alongside_left", dict(
            track_name="Spa", duration_s=10.0, ego_s0=0.0, ego_lat0=0.0, render_opponents=True,
            opponents=[OpponentSpec(0.3, +0.58, lambda t, s, es: 3.4, _ramp(+0.58, +0.05, 0.3, 1.0))],
        )),
        # 5: Side-by-side Spa cornering
        ("T5_spa_side_by_side_corner", dict(
            track_name="Spa", duration_s=14.0, ego_s0=30.0, ego_lat0=-0.22, render_opponents=True,
            opponents=[OpponentSpec(30.2, +0.34, lambda t, s, es: 3.2, lambda t, s, es: +0.34)],
        )),
        # 6 & 7: Slow car ahead on Spa straight (tests active overtaking / progress!)
        ("T6_overtake_slow_right_open", dict(
            track_name="Spa", duration_s=16.0, ego_s0=0.0, ego_lat0=0.0, render_opponents=True,
            opponents=[OpponentSpec(4.0, +0.25, lambda t, s, es: 1.8, lambda t, s, es: +0.25)],
        )),
        ("T7_overtake_slow_left_open", dict(
            track_name="Spa", duration_s=16.0, ego_s0=0.0, ego_lat0=0.0, render_opponents=True,
            opponents=[OpponentSpec(4.0, -0.25, lambda t, s, es: 1.8, lambda t, s, es: -0.25)],
        )),
        # 8: Faster car approaching from behind
        ("T8_rear_faster_approacher", dict(
            track_name="Spa", duration_s=10.0, ego_s0=10.0, ego_lat0=-0.10, render_opponents=True,
            opponents=[OpponentSpec(4.5, +0.50, lambda t, s, es: 5.4, lambda t, s, es: +0.50)],
        )),
        # 9: Crowded Spa start + Turn 1 funnel
        ("T9_spa_crowded_start_t1", dict(
            track_name="Spa", duration_s=14.0, ego_s0=0.0, ego_lat0=0.0, render_opponents=True,
            opponents=[
                OpponentSpec(2.0, +0.42, lambda t, s, es: min(3.8, 0.5 + 1.4 * t), lambda t, s, es: +0.35),
                OpponentSpec(2.2, -0.42, lambda t, s, es: min(3.6, 0.5 + 1.3 * t), lambda t, s, es: -0.35),
                OpponentSpec(4.5, 0.0, lambda t, s, es: min(3.4, 0.5 + 1.2 * t), lambda t, s, es: 0.0),
            ],
        )),
        # 10: Multi-opponent traffic (3 staggered cars weaving gently)
        ("T10_multi_opponent_pack_3cars", dict(
            track_name="Spa", duration_s=14.0, ego_s0=120.0, ego_lat0=0.0, render_opponents=True,
            opponents=[
                OpponentSpec(124.0, +0.35, lambda t, s, es: 2.6, lambda t, s, es: 0.35 - 0.15 * math.sin(0.6 * t)),
                OpponentSpec(128.5, -0.35, lambda t, s, es: 3.0, lambda t, s, es: -0.35 + 0.15 * math.sin(0.5 * t)),
                OpponentSpec(134.0, 0.0, lambda t, s, es: 2.5, lambda t, s, es: 0.2 * math.sin(0.4 * t)),
            ],
        )),
        # 11: Pit exit merge conflict
        ("T11_pit_merge_conflict", dict(
            track_name="Spa", duration_s=12.0, ego_s0=0.0, ego_lat0=0.0, render_opponents=True,
            opponents=[OpponentSpec(4.0, -0.75, lambda t, s, es: min(3.0, 1.5 + 0.4 * t), _ramp(-0.75, 0.0, 0.4, 1.0))],
        )),
        # 12: Degraded grip + emergency brake + malformed radar slot
        ("T12_degraded_grip_ebrake_malformed", dict(
            track_name="Spa", duration_s=12.0, ego_s0=60.0, ego_lat0=0.0, render_opponents=True,
            grip_fraction=0.62, tyre_wear=0.78, damage_fraction=0.25, corrupt_slot="nan",
            opponents=[OpponentSpec(63.8, 0.0, lambda t, s, es: 3.8 if t < 1.0 else 0.3, lambda t, s, es: 0.0)],
        )),
    ]


def build_randomized_suite(seed: int = 42) -> list[tuple[str, dict]]:
    rng = random.Random(seed)
    track_lengths = {"Spa": 560.0, "Silverstone": 470.0, "Spielberg": 343.0, "Zandvoort": 345.0}
    plan = [("Spa", i) for i in range(10)] + [
        ("Silverstone", 0), ("Silverstone", 1),
        ("Spielberg", 0), ("Spielberg", 1),
        ("Zandvoort", 0), ("Zandvoort", 1),
    ]
    cases = []
    for tname, idx in plan:
        s0 = rng.uniform(0.0, track_lengths[tname] * 0.8)
        ego_lat = rng.uniform(-0.22, 0.22)
        n_opp = rng.randint(1, 3)
        opps = []
        for k in range(n_opp):
            ds = rng.uniform(2.5, 7.5) + k * 2.5
            lat0 = rng.uniform(-0.62, 0.62)
            lat1 = rng.uniform(-0.35, 0.35)
            t_start = rng.uniform(0.4, 2.2)
            t_dur = rng.uniform(0.8, 2.0)
            v_base = rng.uniform(1.5, 4.0)
            brake_t = rng.uniform(1.0, 4.5)
            do_brake = rng.random() < 0.4

            def make_v(vb=v_base, bt=brake_t, db=do_brake):
                return lambda t, s, es: (0.35 * vb if (db and bt <= t <= bt + 1.5) else vb)

            opps.append(OpponentSpec(s0 + ds, lat0, make_v(), _ramp(lat0, lat1, t_start, t_dur)))

        cases.append((f"R_{tname}_{idx:02d}", dict(
            track_name=tname, duration_s=10.0, ego_s0=s0, ego_lat0=ego_lat,
            render_opponents=True, opponents=opps,
            grip_fraction=round(rng.uniform(0.70, 1.0), 2),
            tyre_wear=round(rng.uniform(0.05, 0.70), 2),
            corrupt_slot=("nan" if rng.random() < 0.25 else None),
            shuffle_slots=(rng.random() < 0.3),
            seed=0,
        )))
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", type=Path)
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--label", default="candidate")
    ap.add_argument("--targeted-only", action="store_true")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    factory = _make_driver_factory(args.repo, args.weights)
    cases = build_targeted_spa()
    if not args.targeted_only:
        cases += build_randomized_suite()

    results = []
    for name, kw in cases:
        r = run_scenario(name, factory, **kw)
        results.append(r)
        status = "PASS" if (r["collisions"] == 0 and r["excursions"] == 0) else "FAIL"
        print(f"[{status}] {name:36s} col={r['collisions']} (c={r['car_contacts']} w={r['wall_collisions']}) "
              f"exc={r['excursions']} dist={r['traveled_m']:5.1f}m gap={str(r['min_bumper_gap_m']):>6s} "
              f"stuck={r['stuck_s']:4.1f}s max={r['max_step_ms']:4.1f}ms", flush=True)
        gc.collect()

    total = len(results)
    coll_eps = sum(1 for r in results if r["collisions"] > 0)
    exc_eps = sum(1 for r in results if r["excursions"] > 0)
    t_res = [r for r in results if r["scenario"].startswith("T")]
    ot_res = [r for r in results if r["scenario"] in ("T6_overtake_slow_right_open", "T7_overtake_slow_left_open")]
    # Slow car moves 1.8 * 16 = 28.8m from s0+4 = 32.8m; passing means ego traveled > 34m cleanly!
    ot_ok = sum(1 for r in ot_res if r["traveled_m"] > 34.0 and r["collisions"] == 0 and r["excursions"] == 0)
    summary = {
        "label": args.label,
        "episodes": total,
        "collision_eps": coll_eps,
        "total_collisions": sum(r["collisions"] for r in results),
        "car_contacts": sum(r["car_contacts"] for r in results),
        "wall_collisions": sum(r["wall_collisions"] for r in results),
        "excursion_eps": exc_eps,
        "total_excursions": sum(r["excursions"] for r in results),
        "avg_progress_m": round(sum(r["traveled_m"] for r in results) / total, 2),
        "targeted_progress_m": round(sum(r["traveled_m"] for r in t_res) / len(t_res), 2),
        "overtake_success": f"{ot_ok}/{len(ot_res)}",
        "max_step_ms": round(max(r["max_step_ms"] for r in results), 2),
    }
    print("\nSUMMARY:", json.dumps(summary, indent=2))
    if args.json_out:
        args.json_out.write_text(json.dumps({"summary": summary, "results": results}, indent=2))


if __name__ == "__main__":
    main()
