"""Official worker ABI v1 conformance check for a pinned tree (SUBMISSION.md), in a fresh isolated
interpreter with an empty environment, as the judged runner starts it.

Checks: driver:Drive is a no-arg class; load(None) fails with a clear message; load(staged dir) works
and is fast; drive() returns simulation.grand_prix.policy.Action with finite steering, finite
non-negative speed and a valid pit compound for solo phases (zero-filled radar, no situation/car_state),
other frame sizes, missing previous frames, race observations with hostile radar/situation values,
tick resets and gaps; choose_starting_tyre() returns an available compound fast for valid, partial,
empty and malformed race_info; outputs are deterministic across fresh instances; nothing is written
to stdout or stderr (file-descriptor level) by import, load, choose_starting_tyre or drive.

Usage: python tools/abi_check.py TREE WEIGHTS_DIR   -> prints one JSON line, exit 1 on any failure
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

CHILD = r'''
import json, math, os, sys, tempfile, time
tree, weights = sys.argv[1], sys.argv[2]
capture = tempfile.TemporaryFile()
saved_out, saved_err = os.dup(1), os.dup(2)
os.dup2(capture.fileno(), 1); os.dup2(capture.fileno(), 2)
results, failures = {}, []
def check(name, ok, detail=""):
    results[name] = bool(ok)
    if not ok:
        failures.append(f"{name}: {detail}")
try:
    sys.path.insert(0, tree)
    t0 = time.perf_counter()
    import driver
    import numpy as np
    from pathlib import Path
    from simulation.grand_prix.policy import Action, CarState, Observation, OpponentReading, RaceSituation
    results["import_s"] = round(time.perf_counter() - t0, 3)
    entry = driver.Drive
    check("Drive_is_class", isinstance(entry, type))
    try:
        entry().load(None)
        check("load_None_fails_clearly", False, "load(None) did not raise")
    except Exception as exc:
        check("load_None_fails_clearly", "weights" in str(exc).lower() or ".npz" in str(exc), repr(exc))
    policy = entry()
    t0 = time.perf_counter(); policy.load(Path(weights)); results["load_s"] = round(time.perf_counter() - t0, 3)
    check("load_under_5s", results["load_s"] < 5.0, results["load_s"])

    def valid(a):
        return (type(a) is Action and math.isfinite(a.steering_rad) and math.isfinite(a.target_speed_mps)
                and a.target_speed_mps >= 0.0 and a.pit_compound in (None, "soft", "medium", "hard"))
    frame = np.full((240, 320, 3), 96, dtype=np.uint8); frame[:100] = (90, 140, 200)
    worst = 0.0
    def timed(obs):
        global worst
        t = time.perf_counter(); a = policy.drive(obs); worst = max(worst, (time.perf_counter() - t) * 1e3)
        return a
    for phase in ("preflight", "practice", "official"):
        acts = [timed(Observation(frame, 2.0 + 0.1 * k, k, phase, previous_frame=frame if k else None)) for k in range(5)]
        check(f"solo_{phase}", all(valid(a) for a in acts) and not any(a.pit_request for a in acts))
    # Observation itself only admits uint8 HxWx3 frames up to 512x512, so those are the reachable sizes.
    for shape in ((120, 160, 3), (60, 80, 3), (1, 1, 3), (512, 512, 3), (240, 512, 3)):
        try:
            a = timed(Observation(np.zeros(shape, dtype=np.uint8), 1.0, 7, "preflight"))
            check(f"frame_{'x'.join(map(str, shape))}", valid(a), a)
        except Exception as exc:
            check(f"frame_{'x'.join(map(str, shape))}", False, repr(exc))
    bad = float("nan")
    hostile = (OpponentReading(valid=True, range_m=bad, longitudinal_m=bad, lateral_m=0.1),
               OpponentReading(valid=True, range_m=1.0, longitudinal_m=float("inf"), lateral_m=-float("inf")),
               OpponentReading(valid=True, range_m=0.9, longitudinal_m=0.9, lateral_m=0.0, closing_speed_mps=bad,
                               track_gap_m=-0.9, length_m=0.0, width_m=0.0),
               OpponentReading())
    sit = RaceSituation(position=1, lap=3, total_laps=10, gap_ahead_m=None, gap_behind_m=bad, grip_fraction=bad,
                        pit_window_open=True, pit_status="???", pit_requested=False, mandatory_stop_served=False,
                        tyre_compound="medium", compounds_used=("medium", "medium"))
    acts = []
    for k in range(40):
        tick = (k if k < 20 else k - 20) if k != 30 else 400        # tick reset at 20, gap at 30
        acts.append(timed(Observation(frame, 4.0, tick, "race", tyre_wear=None if k % 3 else 1.0, situation=sit,
                                       opponents=hostile, car_state=CarState(damage_fraction=bad, tyre_wear=-1.0,
                                       track_limit_strikes=99, tyre_compound="hard"),
                                       previous_frame=frame if k % 4 else None)))
    check("race_hostile_values", all(valid(a) for a in acts))
    acts = [timed(Observation(frame, 3.0, k, "race")) for k in range(5)]   # race phase without situation/car_state
    check("race_minimal_observation", all(valid(a) for a in acts))
    results["worst_drive_ms"] = round(worst, 3)
    check("worst_drive_under_25ms", worst < 25.0, worst)
    full = {"track_length_m": 1450.0, "total_laps": 10, "track_degradation": 1.3, "track_abrasion": 1.0,
            "available_compounds": ["soft", "medium", "hard"], "pit_window_start_lap": 2, "pit_window_end_lap": 9,
            "mandatory_pit": True, "mandatory_two_compounds": True}
    variants = {"full": full, "empty": {}, "none": None, "hard_only": {**full, "available_compounds": ["hard"]},
                "soft_hard": {**full, "available_compounds": ["soft", "hard"]},
                "bad_specs": {**full, "compounds": {"soft": {}, "medium": {}, "hard": {}}},
                "optional_stop": {**full, "mandatory_pit": False, "mandatory_two_compounds": False},
                "one_lap": {**full, "total_laps": 1, "pit_window_start_lap": 1, "pit_window_end_lap": 1},
                "long": {**full, "total_laps": 80, "pit_window_end_lap": 79}, "strings": {k: str(v) for k, v in full.items()}}
    tyre_ms = 0.0
    for name, info in variants.items():
        p = entry(); p.load(Path(weights))
        try:
            t = time.perf_counter(); choice = p.choose_starting_tyre(info); tyre_ms = max(tyre_ms, (time.perf_counter() - t) * 1e3)
            allowed = (info or {}).get("available_compounds") if isinstance(info, dict) else None
            ok = choice in ("soft", "medium", "hard") and (not isinstance(allowed, list) or choice in allowed)
            check(f"tyre_{name}", ok, choice)
            check(f"tyre_{name}_then_drive", valid(p.drive(Observation(frame, 2.0, 0, "race"))))
        except Exception as exc:
            check(f"tyre_{name}", False, repr(exc))
    results["worst_tyre_ms"] = round(tyre_ms, 3)
    check("tyre_under_5ms", tyre_ms < 5.0, tyre_ms)
    a1, a2 = entry(), entry(); a1.load(Path(weights)); a2.load(Path(weights))
    seq = [Observation(frame, 2.0 + 0.05 * k, k, "race", opponents=hostile, situation=sit) for k in range(30)]
    check("deterministic_fresh_instances", [a1.drive(o) for o in seq] == [a2.drive(o) for o in seq])
except Exception as exc:
    import traceback
    failures.append("exception: " + "".join(traceback.format_exception(exc))[-800:])
finally:
    sys.stdout.flush(); sys.stderr.flush()
    os.dup2(saved_out, 1); os.dup2(saved_err, 2)
    capture.seek(0)
    leaked = capture.read()
results["fd_output_bytes"] = len(leaked)
if leaked:
    failures.append(f"driver wrote {len(leaked)} bytes to stdout/stderr: {leaked[:200]!r}")
print(json.dumps({"ok": not failures, "failures": failures, "results": results}))
'''


def main():
    tree, weights = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        child = Path(tmp) / "abi_child.py"
        child.write_text(CHILD)
        env = {"PATH": "/usr/bin:/bin", "HOME": tmp}            # fixed minimal environment, no team variables
        proc = subprocess.run([sys.executable, "-I", str(child), str(tree), str(weights)], capture_output=True, text=True,
                              env=env, cwd=tmp, timeout=600)
    line = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else json.dumps(
        {"ok": False, "failures": [proc.stderr[-800:]], "results": {}})
    report = json.loads(line)
    report["tree"] = str(tree)
    print(json.dumps(report))
    sys.exit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
