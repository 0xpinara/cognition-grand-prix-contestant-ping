"""Release gate: compare candidate revisions under identical conditions.

Usage:
  python tools/compare_candidates.py --candidate A2=ping-gp2-a2 --candidate B=ping-gp2-conservative \
      --candidate PATCH=team/devin/audit [--tier quick|full] [--jobs 8] [--weights ../weights-rookie-godot] \
      [--dataset DATASET] [--out ../exp/compare-NAME]

Each --candidate is NAME=REV or NAME=REV@WEIGHTS_DIR (REV: any git revision in this repo; run
`git fetch team` first). The FIRST candidate is the reference. Every candidate is checked out at
its exact SHA into a detached worktree and evaluated by this branch's tooling only:
  1. unit tests present in the candidate tree       4. safety scenarios (tools/safety_scenarios.py)
  2. static submission check (--root)               5. gp-sim laps (tools/lap_runner.py), tier-defined
  3. latency benchmark, run alone on an idle CPU
Gates vs the reference: tests and static check pass; policy p99 <= 5 ms and max <= 25 ms; no safety
scenario or lap that passes for the reference fails for the candidate. Writes results.json and
summary.md to --out and prints the summary.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
import sys
import time

TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parent
PY = sys.executable
TIERS = {
    "quick": [dict(track=t) for t in ("Silverstone", "Spielberg", "Spa", "Zandvoort", "SilverstoneRev", "SynthChicane")]
    + [dict(track="Silverstone", start="0.45:-0.25"), dict(track="Silverstone", perturb="car25")],
    "robust": [dict(track=t) for t in ("SilverstoneRev", "SpaRev", "SpielbergRev", "ZandvoortRev", "SynthChicane",
                                       "SynthNarrow", "SynthTwisty", "SynthVarying", "SynthWide")]
    + [dict(track=t, start=st) for t in ("Silverstone", "Spa") for st in ("0.45:-0.25", "-0.45:0.25")]
    + [dict(track="Silverstone", perturb=p) for p in ("dark", "warm", "noise", "car25")],
    "full": [dict(track=t, seed=s) for t in ("Silverstone", "Spielberg", "Spa", "Zandvoort") for s in (0, 1)]
    + [dict(track=t) for t in ("SilverstoneRev", "SpaRev", "SpielbergRev", "ZandvoortRev", "SynthChicane",
                               "SynthNarrow", "SynthTwisty", "SynthVarying", "SynthWide")]
    + [dict(track=t, start=st) for t in ("Silverstone", "Spielberg", "Spa", "Zandvoort")
       for st in ("0.45:-0.25", "-0.45:0.25", "0.45:0.25", "-0.45:-0.25")]
    + [dict(track=t, perturb=p) for t in ("Silverstone", "Spa") for p in ("dark", "warm", "noise", "car25")],
}


def sh(cmd, cwd=None, timeout=900):
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    return proc.returncode, proc.stdout, proc.stderr


def last_json(text):
    """The whole output as a JSON object, else the last line that is a JSON object."""
    try:
        whole = json.loads(text)
        if isinstance(whole, dict):
            return whole
    except ValueError:
        pass
    for line in reversed(text.strip().splitlines()):
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", action="append", required=True)
    parser.add_argument("--tier", choices=sorted(TIERS), default="quick")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--weights", type=Path, default=REPO.parent / "weights-rookie-godot")
    parser.add_argument("--dataset", type=Path, default=REPO.parent / "grand-prix-driving-dataset-expanded (1)")
    parser.add_argument("--synth-dir", type=Path, default=REPO.parent / "synth-tracks")
    parser.add_argument("--out", type=Path, default=REPO.parent / "exp" / f"compare-{time.strftime('%H%M%S')}")
    parser.add_argument("--skip-latency", action="store_true", help="robustness-only runs on a busy machine")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    trees = args.out / "trees"

    candidates = []
    for item in args.candidate:
        name, spec = item.split("=", 1)
        rev, _, weights = spec.partition("@")
        sha = sh(["git", "rev-parse", "--verify", f"{rev}^{{commit}}"], cwd=REPO)[1].strip()
        if not sha:
            raise SystemExit(f"unknown revision for {name}: {rev}")
        tree = trees / name
        if not tree.exists():
            code, _, err = sh(["git", "worktree", "add", "--detach", str(tree), sha], cwd=REPO)
            if code:
                raise SystemExit(err)
        candidates.append(dict(name=name, rev=rev, sha=sha, tree=tree,
                               weights=Path(weights).resolve() if weights else args.weights.resolve()))

    results = {}
    try:
        for c in candidates:                                    # stages 1-4, sequential (latency needs idle CPU)
            r = results[c["name"]] = {"rev": c["rev"], "sha": c["sha"], "weights": str(c["weights"])}
            tests = [p.stem for p in sorted(c["tree"].glob("test_*.py"))
                     if p.stem in ("test_ping_driver", "test_tyre_strategy", "test_telemetry_report")]
            code, out, err = sh([PY, "-m", "unittest", *tests], cwd=c["tree"])
            ran = re.search(r"Ran (\d+) tests?", err)
            r["unit_tests"] = {"modules": tests, "ran": int(ran.group(1)) if ran else 0, "ok": code == 0}
            code, out, err = sh([PY, str(TOOLS / "check_static.py"), str(c["weights"]), "--root", str(c["tree"])])
            static = last_json(out) or {}
            r["static_ok"] = bool(static.get("ok")) and code == 0
            r["static_problems"] = static.get("problems", [err.strip()[-300:]])
            if args.skip_latency:
                code, out, err = 0, "{}", "skipped"
            else:
                code, out, err = sh([PY, str(TOOLS / "bench_latency.py"), str(args.dataset), str(c["weights"]),
                                     "--root", str(c["tree"]), "--steps", "2000"])
            bench = last_json(out) or {}
            r["latency"] = {"policy": bench.get("policy_ms"), "round_trip": bench.get("emulated_round_trip_ms"),
                            "first_step_ms": bench.get("first_step_ms"), "error": None if bench else err.strip()[-300:]}
            code, out, err = sh([PY, "-I", str(TOOLS / "safety_scenarios.py"), "--policy-dir", str(c["tree"]),
                                 "--weights", str(c["weights"])])
            r["safety"] = last_json(out) or {"error": err.strip()[-500:]}
            print(f"[{c['name']}] tests {r['unit_tests']['ran']} ok={r['unit_tests']['ok']}  static={r['static_ok']}"
                  f"  latency p99={(r['latency']['policy'] or {}).get('p99')}  safety collisions="
                  f"{sorted(k for k, v in r['safety'].items() if isinstance(v, dict) and v.get('collision'))}",
                  flush=True)

        jobs = [(c, lap) for lap in TIERS[args.tier] for c in candidates]

        def run_lap(job):
            c, lap = job
            cmd = [PY, "-I", str(TOOLS / "lap_runner.py"), "--policy-dir", str(c["tree"]), "--weights", str(c["weights"]),
                   "--track", lap["track"], "--seed", str(lap.get("seed", 0)), f"--start={lap.get('start', '0:0')}",
                   "--perturb", lap.get("perturb", "none"), "--synth-dir", str(args.synth_dir)]
            code, out, err = sh(cmd, timeout=1200)
            row = last_json(out) or {"valid": False, "reason": f"runner error: {err.strip()[-200:]}"}
            return c["name"], {**lap, **row}

        t0 = time.time()
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for name, row in pool.map(run_lap, jobs):
                results[name].setdefault("laps", []).append(row)
        lap_seconds = time.time() - t0
    finally:
        for c in candidates:
            sh(["git", "worktree", "remove", "--force", str(c["tree"])], cwd=REPO)

    ref = candidates[0]["name"]

    def key(lap):
        return (lap["track"], lap.get("seed", 0), lap.get("start", "0:0"), lap.get("perturb", "none"))

    ref_laps = {key(l): l for l in results[ref]["laps"]}
    ref_safety = results[ref]["safety"]
    lines = [f"# Candidate comparison ({args.tier} tier, {len(TIERS[args.tier])} laps each, laps took {lap_seconds:.0f} s)",
             "", f"Reference: **{ref}**. Weights: per candidate (default {args.weights}).", "",
             "| Candidate | SHA | Tests | Static | Policy p99 / max ms | Safety collisions | Valid laps | Δ lap vs ref (paired) | Gate |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for c in candidates:
        r = results[c["name"]]
        laps = r["laps"]
        valid = [l for l in laps if l.get("valid")]
        deltas = [l["lap_time_s"] - ref_laps[key(l)]["lap_time_s"] for l in valid
                  if ref_laps.get(key(l), {}).get("valid")]
        collisions = sorted(k for k, v in r["safety"].items() if isinstance(v, dict) and v.get("collision"))
        policy = r["latency"]["policy"] or {}
        reasons = []
        if not r["unit_tests"]["ok"]:
            reasons.append("unit tests fail")
        if not r["static_ok"]:
            reasons.append("static check fails")
        if not args.skip_latency and (not policy or policy.get("p99", 99) > 5 or policy.get("max", 99) > 25):
            reasons.append("latency gate")
        new_collisions = [k for k in collisions if not (ref_safety.get(k) or {}).get("collision")]
        if new_collisions:
            reasons.append(f"new safety failures: {new_collisions}")
        lost = [key(l) for l in laps if not l.get("valid") and ref_laps.get(key(l), {}).get("valid")]
        if lost:
            reasons.append(f"laps lost vs ref: {lost}")
        r["gate"] = "PASS" if not reasons else "FAIL"
        r["gate_reasons"] = reasons
        delta = f"{sum(deltas) / len(deltas):+.2f} s / {len(deltas)}" if deltas else "n/a"
        lines.append(f"| {c['name']} | `{c['sha'][:10]}` | {r['unit_tests']['ran']} {'ok' if r['unit_tests']['ok'] else 'FAIL'} "
                     f"| {'ok' if r['static_ok'] else 'FAIL'} | {policy.get('p99')} / {policy.get('max')} "
                     f"| {', '.join(collisions) or 'none'} | {len(valid)}/{len(laps)} | {delta} "
                     f"| **{r['gate']}**{(': ' + '; '.join(reasons)) if reasons else ''} |")
    lines += ["", "## Laps", "", "| Lap | " + " | ".join(c["name"] for c in candidates) + " |",
              "| --- | " + " | ".join("---" for _ in candidates) + " |"]
    for lap in TIERS[args.tier]:
        k = (lap["track"], lap.get("seed", 0), lap.get("start", "0:0"), lap.get("perturb", "none"))
        cells = []
        for c in candidates:
            row = next((l for l in results[c["name"]]["laps"] if key(l) == k), {})
            cells.append(f"{row['lap_time_s']:.2f}" if row.get("valid") else f"FAIL ({row.get('reason')})")
        lines.append(f"| {' '.join(str(x) for x in k if x not in (0, '0:0', 'none'))} | " + " | ".join(cells) + " |")
    lines += ["", "## Safety scenarios (min bumper gap m; collision marked ✗)", "",
              "| Scenario | " + " | ".join(c["name"] for c in candidates) + " |",
              "| --- | " + " | ".join("---" for _ in candidates) + " |"]
    for name in ref_safety:
        cells = []
        for c in candidates:
            v = results[c["name"]]["safety"].get(name, {})
            if "min_gap_m" in v:
                cells.append(("✗ " if v.get("collision") else "") + str(v.get("min_gap_m")))
            else:
                cells.append(json.dumps(v)[:90])
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    summary = "\n".join(lines)
    (args.out / "results.json").write_text(json.dumps(results, indent=1, default=str))
    (args.out / "summary.md").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
