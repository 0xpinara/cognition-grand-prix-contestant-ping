"""Controlled closed-loop experiments: variant drivers x circuits x seeds x start poses, in parallel.

Usage:
  python tools/exp_harness.py WEIGHTS_DIR --variants Incumbent,Plan50 --tracks public \
      [--synth-dir ../synth-tracks] [--seeds 0] [--starts center] [--jobs 8] [--out results.json]

--tracks: comma list of circuit names, or the groups 'public' and 'synth' (every circuit in
--synth-dir, built by tools/synth_tracks.py). --starts: 'center', 'off' (four poses: lateral
+-0.45 m with yaw -+0.25 rad), or explicit 'lat:yaw' items. Variants live in tools/exp_variants.py.
Each lap records validity, lap time, excursions, and from per-tick traces: steering jitter
(mean |delta steer| per tick), steering direction flips per second, speed statistics.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ("Silverstone", "Spielberg", "Spa", "Zandvoort")


def run_job(job):
    variant, track, seed, start, weights, synth_dir, cutoff = job
    sys.path.insert(0, str(ROOT))
    import importlib

    from simulation.grand_prix import circuits
    from simulation.grand_prix import time_trial as tt

    variants = importlib.import_module("tools.exp_variants")
    saved = (circuits.TRACKS_ROOT, tt.TRACKS_ROOT, tt.start_pose_from_centerline)
    lat, yaw = start
    try:
        if track not in PUBLIC:
            circuits.TRACKS_ROOT = tt.TRACKS_ROOT = Path(synth_dir)
            circuits.TRACK_NAMES[track.casefold()] = track
        if lat or yaw:
            def pose(centerline, base=saved[2]):
                (x, y, heading), = base(centerline)
                return np.array([[x - math.sin(heading) * lat, y + math.cos(heading) * lat, heading + yaw]])
            tt.start_pose_from_centerline = pose
        policy = getattr(variants, variant)()
        policy.load(Path(weights))
        trace = []

        def driver(observation):
            action = policy.drive(observation)
            trace.append((observation.speed_mps, action.steering_rad, action.target_speed_mps))
            return action

        t0 = time.perf_counter()
        result = tt.run_lap(driver, tt.TimeTrialConfig(map_name=track, seed=seed, camera_seed=seed),
                            cutoff_s=cutoff)
        wall = time.perf_counter() - t0
    except Exception as error:  # report, do not kill the sweep
        return {"variant": variant, "track": track, "seed": seed, "start": [lat, yaw], "valid": False,
                "reason": f"error: {type(error).__name__}: {error}"}
    finally:
        circuits.TRACKS_ROOT, tt.TRACKS_ROOT, tt.start_pose_from_centerline = saved
        if track not in PUBLIC:
            circuits.TRACK_NAMES.pop(track.casefold(), None)
    arr = np.asarray(trace) if trace else np.zeros((2, 3))
    speed, steer, _ = arr.T
    dsteer = np.diff(steer)
    moves = dsteer[np.abs(dsteer) > 0.005]
    flips = int(np.sum(np.sign(moves[1:]) != np.sign(moves[:-1]))) if len(moves) > 1 else 0
    duration = len(arr) / 20.0
    return {"variant": variant, "track": track, "seed": seed, "start": [lat, yaw], **result,
            "steer_jitter": round(float(np.mean(np.abs(dsteer))), 4),
            "steer_flips_per_s": round(flips / max(duration, 1e-9), 3),
            "speed_mean": round(float(speed.mean()), 3), "speed_p10": round(float(np.percentile(speed, 10)), 3),
            "time_below_1mps_s": round(float(np.sum(speed < 1.0) / 20.0), 2), "wall_s": round(wall, 1)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("weights", type=Path)
    parser.add_argument("--variants", required=True)
    parser.add_argument("--tracks", default="public")
    parser.add_argument("--synth-dir", type=Path, default=ROOT.parent / "synth-tracks")
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--starts", default="center")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--cutoff", type=float, default=220.0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    tracks = []
    for item in args.tracks.split(","):
        if item == "public":
            tracks += list(PUBLIC)
        elif item == "synth":
            tracks += sorted(p.name for p in args.synth_dir.iterdir() if p.is_dir())
        else:
            tracks.append(item)
    starts = []
    for item in args.starts.split(","):
        if item == "center":
            starts.append((0.0, 0.0))
        elif item == "off":
            starts += [(0.45, -0.25), (-0.45, 0.25), (0.45, 0.25), (-0.45, -0.25)]
        else:
            lat, yaw = item.split(":")
            starts.append((float(lat), float(yaw)))
    variants = args.variants.split(",")
    jobs = [(v, t, int(s), st, str(args.weights.resolve()), str(args.synth_dir.resolve()), args.cutoff)
            for t in tracks for s in args.seeds.split(",") for st in starts for v in variants]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(run_job, jobs))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rows, indent=1))

    print(f"{len(rows)} laps in {time.time() - t0:.0f} s")
    reference = variants[0]
    keyed = {(r["variant"], r["track"], r["seed"], tuple(r["start"])): r for r in rows}
    print(f"{'variant':<14}{'valid':>8}{'mean lap (all valid)':>22}{'Δ vs ' + reference + ' (paired)':>26}"
          f"{'jitter':>9}{'flips/s':>9}")
    for v in variants:
        mine = [r for r in rows if r["variant"] == v]
        ok = [r for r in mine if r.get("valid")]
        deltas = []
        for r in ok:
            ref = keyed.get((reference, r["track"], r["seed"], tuple(r["start"])))
            if ref and ref.get("valid"):
                deltas.append(r["lap_time_s"] - ref["lap_time_s"])
        mean_lap = np.mean([r["lap_time_s"] for r in ok]) if ok else float("nan")
        jitter = np.mean([r["steer_jitter"] for r in ok]) if ok else float("nan")
        flips = np.mean([r["steer_flips_per_s"] for r in ok]) if ok else float("nan")
        delta = f"{np.mean(deltas):+.2f} s over {len(deltas)}" if deltas else "n/a"
        print(f"{v:<14}{len(ok):>4}/{len(mine):<3}{mean_lap:>22.2f}{delta:>26}{jitter:>9.4f}{flips:>9.2f}")
    failures = [r for r in rows if not r.get("valid")]
    for r in failures:
        print(f"  FAIL {r['variant']:<12} {r['track']:<16} seed {r['seed']} start {r['start']}: {r.get('reason')}"
              f" (excursions {r.get('track_limit_excursions')}, progress {r.get('progress_m')})")
    print("per-track lap times:")
    for t in tracks:
        cells = []
        for v in variants:
            laps = [r["lap_time_s"] for r in rows if r["variant"] == v and r["track"] == t and r.get("valid")]
            total = sum(1 for r in rows if r["variant"] == v and r["track"] == t)
            cells.append(f"{v}={np.mean(laps):.2f}({len(laps)}/{total})" if laps else f"{v}=FAIL(0/{total})")
        print(f"  {t:<16} " + "  ".join(cells))


if __name__ == "__main__":
    main()
