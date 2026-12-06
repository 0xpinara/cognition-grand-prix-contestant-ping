"""GP3 controlled experiments: SafetyConfig variants x circuits x seeds, each lap in a fresh process.

Usage: python tools/gp3_sweep.py --variants VARIANTS.json --tracks dev|holdout|NAME,... [--seeds 0]
                                 [--jobs 8] --out RESULT.json
VARIANTS.json: {"name": {"config": {...SafetyConfig overrides...}, "weights": "DIR"}, ...}; the first
variant is the reference for paired lap-time deltas. DEV = tuning circuits; HOLDOUT is sealed and is
run only for final candidates.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent
DEV = ["Spa", "Spielberg", "Silverstone", "SpaRev", "SpielbergRev", "SilverstoneRev",
       "SynthChicane", "SynthTwisty", "SynthNarrow", "SynthWide", "SynthVarying"]
HOLDOUT = ["Zandvoort", "ZandvoortRev", "HoldoutA", "HoldoutB", "HoldoutC", "HoldoutD"]


def synth_dir(track):
    return BASE / ("holdout-tracks" if track.startswith("Holdout") else "synth-tracks")


def run(job):
    name, spec, track, seed, start = job
    cmd = [sys.executable, "-I", str(ROOT / "tools" / "lap_runner.py"), "--policy-dir", str(ROOT),
           "--weights", str(Path(spec["weights"]).resolve()), "--track", track, "--seed", str(seed),
           f"--start={start}", "--synth-dir", str(synth_dir(track)), "--config-json", json.dumps(spec.get("config", {}))]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1500)
    try:
        row = json.loads(proc.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        row = {"valid": False, "reason": f"runner error: {proc.stderr.strip()[-300:]}"}
    return {"variant": name, "track": track, "seed": seed, "start": start, **row}


def summarise(variants, rows):
    ref = next(iter(variants))
    for r in rows:
        r["start"] = f"{r['start']}|{r.get('perturb', 'none')}"
    keyed = {(r["variant"], r["track"], r["seed"], r["start"]): r for r in rows}
    print(f"{len(rows)} laps  (reference: {ref})")
    print(f"{'variant':<16}{'valid':>8}{'exc':>5}{'mean lap':>10}{'Δ paired':>18}{'jitter':>8}{'flips/s':>8}{'p99 ms':>8}{'max ms':>8}")
    for n in variants:
        mine = [r for r in rows if r["variant"] == n]
        ok = [r for r in mine if r.get("valid")]
        exc = sum(int(r.get("track_limit_excursions") or 0) for r in mine)
        deltas = [r["lap_time_s"] - keyed[(ref, r["track"], r["seed"], r["start"])]["lap_time_s"] for r in ok
                  if keyed.get((ref, r["track"], r["seed"], r["start"]), {}).get("valid")]
        f = lambda key: np.mean([r[key] for r in ok if r.get(key) is not None]) if ok else float("nan")
        mx = max((r.get("drive_ms_max") or 0) for r in mine) if mine else float("nan")
        d = f"{np.mean(deltas):+.2f}s/{len(deltas)} ({100 * np.mean(deltas) / np.mean([keyed[(ref, r['track'], r['seed'], r['start'])]['lap_time_s'] for r in ok if keyed.get((ref, r['track'], r['seed'], r['start']), {}).get('valid')]):+.1f}%)" if deltas else "n/a"
        print(f"{n:<16}{len(ok):>4}/{len(mine):<3}{exc:>5}{f('lap_time_s'):>10.2f}{d:>18}{f('steer_jitter'):>8.4f}"
              f"{f('steer_flips_per_s'):>8.2f}{f('drive_ms_p99'):>8.2f}{mx:>8.1f}")
    for r in rows:
        if not r.get("valid"):
            print(f"  FAIL {r['variant']:<14} {r['track']:<15} seed {r['seed']} start {r['start']}: {r.get('reason')} "
                  f"(exc {r.get('track_limit_excursions')}, progress {r.get('progress_m')})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", type=Path, required=True)
    parser.add_argument("--tracks", default="dev")
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--starts", default="0:0")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    variants = json.loads(args.variants.read_text())
    tracks = DEV if args.tracks == "dev" else HOLDOUT if args.tracks == "holdout" else args.tracks.split(",")
    jobs = [(n, spec, t, int(s), st) for t in tracks for s in args.seeds.split(",")
            for st in args.starts.split(",") for n, spec in variants.items()]
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(run, jobs))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"variants": variants, "rows": rows}, indent=1))
    summarise(variants, rows)


if __name__ == "__main__":
    main()
