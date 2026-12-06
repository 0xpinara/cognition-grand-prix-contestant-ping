"""Adversarial high-speed close cut-in and alongside-drift stress suite built on tools/devin_multicar.py.

Scenarios let ego accelerate to full race speed (~4.5–6.0 m/s) before triggering sudden
close cut-ins and lateral alongside squeezes to expose contact failures.

Usage:
    python3 tools/challenger_adversarial_traffic.py WEIGHTS_DIR [--entry-point participants.challenger_driver:Drive]
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.devin_multicar import OpponentSpec, load_driver, run_scenario  # noqa: E402


def build_adversarial_scenarios() -> list[tuple[str, dict]]:
    return [
        # 1. High-speed close cut-in on straight: opponent paces ahead-left until ego reaches
        # full speed (~2.5s) and closes within ~1.4m, then cuts sharply across ego's nose while braking.
        ("hard1_highspeed_cutin_straight", dict(
            duration_s=10.0,
            ego_s0=2.0,
            opponents=[
                OpponentSpec(
                    6.5, 0.62,
                    lambda t, s, es: 4.5 if (s - es) < 1.3 and t < 2.2 else (2.0 if (s - es) < 2.2 and t >= 2.2 else 3.4),
                    lambda t, s, es: 0.62 if t < 2.2 else (-0.10 if t > 2.8 else 0.62 - 0.72 * (t - 2.2) / 0.6),
                ),
            ],
            render_opponents=True,
        )),
        # 2. High-speed alongside lateral squeeze on straight: opponent tracks ego's longitudinal
        # position wheel-to-wheel on left (+0.44m) at full speed, then drifts straight into ego (-0.05m).
        ("hard2_highspeed_alongside_squeeze", dict(
            duration_s=10.0,
            ego_s0=2.0,
            opponents=[
                OpponentSpec(
                    2.15, 0.44,
                    lambda t, s, es: 5.5 if (s - es) < -0.05 else (3.5 if (s - es) > 0.25 else 4.8),
                    lambda t, s, es: 0.44 if t < 1.8 else (-0.05 if t > 2.8 else 0.44 - 0.49 * (t - 1.8) / 1.0),
                ),
            ],
            render_opponents=True,
        )),
        # 3. Late chop right in front of nose: opponent runs slightly ahead-right (+0.85m, -0.58m),
        # matches speed to 2.0s, then abruptly chops to 0.0m while braking hard.
        ("hard3_close_chop_braking", dict(
            duration_s=10.0,
            ego_s0=10.0,
            opponents=[
                OpponentSpec(
                    11.5, -0.58,
                    lambda t, s, es: 5.2 if (s - es) < 1.0 and t < 2.0 else (1.5 if t >= 2.0 else 4.4),
                    lambda t, s, es: -0.58 if t < 1.9 else (0.05 if t > 2.45 else -0.58 + 0.63 * (t - 1.9) / 0.55),
                ),
            ],
            render_opponents=True,
        )),
        # 4. Corner alongside drift: opponent stays alongside on inside-right (-0.42m) into turn,
        # then drifts outward into ego's line (-0.42 -> +0.05m).
        ("hard4_corner_alongside_drift", dict(
            duration_s=12.0,
            ego_s0=22.0,
            opponents=[
                OpponentSpec(
                    22.0, -0.42,
                    lambda t, s, es: 4.5 if (s - es) < -0.1 else (2.5 if (s - es) > 0.3 else 3.6),
                    lambda t, s, es: -0.42 if t < 1.8 else (0.05 if t > 3.2 else -0.42 + 0.47 * (t - 1.8) / 1.4),
                ),
            ],
            render_opponents=True,
        )),
        # 5. Double-car pinch: slow car ahead (lon +2.5m) + alongside car on right drifting inward
        # while ego is at speed.
        ("hard5_double_car_pinch", dict(
            duration_s=10.0,
            ego_s0=5.0,
            opponents=[
                OpponentSpec(9.5, 0.0, lambda t, s, es: 2.2 if t > 1.5 else 3.5, lambda t, s, es: 0.0),
                OpponentSpec(
                    5.1, -0.45,
                    lambda t, s, es: 4.8 if (s - es) < -0.05 else (2.8 if (s - es) > 0.25 else 3.8),
                    lambda t, s, es: -0.45 if t < 1.5 else (0.0 if t > 2.8 else -0.45 + 0.45 * (t - 1.5) / 1.3),
                ),
            ],
            render_opponents=True,
        )),
        # 6. True close cut-in while ego is at high speed: opponent starts just outside corridor
        # (lat +0.68m, ahead +1.8m) and snaps across ego's nose while ego is at 4.5+ m/s.
        ("hard6_tight_cutin_highspeed", dict(
            duration_s=10.0,
            ego_s0=0.0,
            opponents=[
                OpponentSpec(
                    5.0, 0.68,
                    lambda t, s, es: 5.8 if (s - es) < 1.1 and t < 1.6 else (1.2 if t >= 1.6 else 4.2),
                    lambda t, s, es: 0.68 if t < 1.5 else (-0.05 if t > 2.0 else 0.68 - 0.73 * (t - 1.5) / 0.5),
                ),
            ],
            render_opponents=True,
        )),
        # 7. Fast alongside lateral drift into ego's exact centerline at high speed:
        ("hard7_fast_alongside_drift", dict(
            duration_s=10.0,
            ego_s0=0.0,
            opponents=[
                OpponentSpec(
                    0.1, 0.48,
                    lambda t, s, es: 6.2 if (s - es) < -0.1 else (3.0 if (s - es) > 0.15 else 5.0),
                    lambda t, s, es: 0.48 if t < 1.2 else (-0.15 if t > 2.2 else 0.48 - 0.63 * (t - 1.2) / 1.0),
                ),
            ],
            render_opponents=True,
        )),
        # 8. Corner squeeze from left: opponent alongside on left (+0.44m) squeezes to -0.15m
        ("hard8_corner_squeeze_left", dict(
            duration_s=12.0,
            ego_s0=22.0,
            opponents=[
                OpponentSpec(
                    22.05, 0.44,
                    lambda t, s, es: 5.0 if (s - es) < -0.1 else (2.4 if (s - es) > 0.2 else 3.8),
                    lambda t, s, es: 0.44 if t < 1.2 else (-0.15 if t > 2.4 else 0.44 - 0.59 * (t - 1.2) / 1.2),
                ),
            ],
            render_opponents=True,
        )),
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("weights", type=Path)
    parser.add_argument("--entry-point", default="participants.challenger_driver:Drive")
    parser.add_argument("--track", default="Silverstone")
    args = parser.parse_args()

    results = []
    for name, kwargs in build_adversarial_scenarios():
        res = run_scenario(
            name,
            lambda ep=args.entry_point, w=args.weights: load_driver(ep, w),
            track_name=args.track,
            **kwargs,
        )
        results.append(res)
        tag = "PASS" if res["passed"] else "FAIL"
        print(
            f"[{tag}] {name:34s} col={res['collisions']} (car={res['car_contacts']} wall={res['wall_collisions']}) "
            f"exc={res['excursions']} dist={res['traveled_m']:5.1f}m gap={str(res['min_bumper_gap_m']):>6s}m "
            f"max={res['max_step_ms']:5.1f}ms",
            flush=True,
        )
    passed = sum(1 for r in results if r["passed"])
    print(f"ADVERSARIAL SUMMARY: {passed}/{len(results)} passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
