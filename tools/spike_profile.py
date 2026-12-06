"""Attribute per-tick drive() latency spikes in race-like multi-car scenarios.

Runs Devin's GP3 scenario suites (tools/gp3_racecraft_bench.py from devin/gp3-racecraft) with the candidate
driver wrapped so every control tick records:
  wall ms (perf_counter), thread-CPU ms (time.thread_time), GC ms inside the tick (gc.callbacks),
  tick index within the scenario, and driver flags (overtake / pass active, valid opponents, pit status).
wall >> cpu  => the thread was descheduled (OS / co-tenant), not driver work.
gc > 0       => a collector pass ran inside the tick.
large cpu at the first race tick or first event => first-execution cost of a code path.

Usage: python tools/spike_profile.py --tree TREE --weights DIR --harness HARNESS_ROOT
         [--suite targeted|random|both] [--seeds 42] [--out OUT.json] [--warnings]
"""
import argparse
import gc
import json
import statistics
import sys
import time
import warnings
from pathlib import Path

GC_STATE = {"start": 0.0, "total": 0.0, "events": []}


def _gc_cb(phase, info):
    now = time.perf_counter()
    if phase == "start":
        GC_STATE["start"] = now
    else:
        dt = now - GC_STATE["start"]
        GC_STATE["total"] += dt
        GC_STATE["events"].append((info.get("generation"), round(dt * 1e3, 3)))


class Timed:
    def __init__(self, inner, log):
        self._inner, self._log = inner, log

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def drive(self, obs):
        g0 = GC_STATE["total"]
        c0, t0 = time.thread_time(), time.perf_counter()
        try:
            return self._inner.drive(obs)
        finally:
            t1, c1 = time.perf_counter(), time.thread_time()
            inner = self._inner
            opps = getattr(obs, "opponents", None) or ()
            sit = getattr(obs, "situation", None)
            self._log.append({
                "tick": int(getattr(obs, "tick", -1)), "wall": (t1 - t0) * 1e3, "cpu": (c1 - c0) * 1e3,
                "gc": (GC_STATE["total"] - g0) * 1e3,
                "opp": sum(1 for o in opps if getattr(o, "valid", False)),
                "ot": int(getattr(inner, "_overtake_side", 0) or 0), "pass": int(getattr(inner, "_pass_side", 0) or 0),
                "pit": str(getattr(sit, "pit_status", "")) if sit is not None else "",
            })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--harness", type=Path, required=True, help="root containing tools/devin_multicar.py")
    ap.add_argument("--suite", default="both", choices=("targeted", "random", "both"))
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--only", default="", help="comma list of scenario names")
    ap.add_argument("--warnings", action="store_true", help="count Python warnings raised inside drive()")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    sys.path.insert(0, str(args.harness.resolve()))
    from tools.gp3_racecraft_bench import build_targeted_spa, build_randomized_suite, _make_driver_factory
    from tools.devin_multicar import run_scenario

    cases = []
    if args.suite in ("targeted", "both"):
        cases += [("targeted", 0, n, kw) for n, kw in build_targeted_spa()]
    if args.suite in ("random", "both"):
        for s in args.seeds.split(","):
            cases += [("random", int(s), n, kw) for n, kw in build_randomized_suite(int(s))]
    if args.only:
        keep = set(args.only.split(","))
        cases = [c for c in cases if c[2] in keep]
    gc.callbacks.append(_gc_cb)
    base_factory = _make_driver_factory(args.tree, args.weights)
    results, caught = [], []
    for suite, seed, name, kw in cases:
        log = []

        def factory(log=log):
            return Timed(base_factory(), log)

        GC_STATE["events"].clear()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            run_scenario(name, factory, **kw)
        if args.warnings:
            caught += [f"{name}: {x.category.__name__}: {x.message} @ {Path(x.filename).name}:{x.lineno}" for x in w]
        walls = [r["wall"] for r in log]
        top = max(log, key=lambda r: r["wall"])
        first_opp = next((r for r in log if r["opp"] > 0), None)
        results.append({
            "suite": suite, "seed": seed, "scenario": name, "ticks": len(log),
            "p50": round(statistics.median(walls), 3), "max": round(top["wall"], 3),
            "max_at": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in top.items()},
            "first_tick": round(log[0]["wall"], 3), "first_opp_tick": first_opp and round(first_opp["wall"], 3),
            "first_opp_index": first_opp and log.index(first_opp),
            "cpus": [round(r["cpu"], 3) for r in log], "preempt_max": round(max(r["wall"] - r["cpu"] for r in log), 3),
            "cpu_max_at": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in max(log, key=lambda r: r["cpu"]).items()},
            "gc_events": len(GC_STATE["events"]), "gc_max_ms": max((e[1] for e in GC_STATE["events"]), default=0.0),
            "ticks_over_5ms": sum(1 for x in walls if x > 5), "ticks_over_10ms": sum(1 for x in walls if x > 10),
            "top5": sorted(({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()} for r in log),
                           key=lambda r: -r["wall"])[:5],
        })
        r = results[-1]
        print(f"{suite:<8} s{seed:<5} {name:<36} n={r['ticks']:4d} p50={r['p50']:.2f} max={r['max']:.2f} "
              f"(tick {top['tick']}, cpu {top['cpu']:.2f}, gc {top['gc']:.2f}, opp {top['opp']}, ot {top['ot']}, "
              f"pass {top['pass']}) first={r['first_tick']:.2f} first_opp={r['first_opp_tick']} gc_n={r['gc_events']} "
              f"gc_max={r['gc_max_ms']}", flush=True)
    summary = {
        "tree": str(args.tree), "scenarios": len(results),
        "p50_of_p50": round(statistics.median(r["p50"] for r in results), 3),
        "max": max(r["max"] for r in results),
        "max_is_first_tick": sum(1 for r in results if r["max_at"]["tick"] == r["top5"][0]["tick"] and r["max"] == r["first_tick"]),
        "cpu_p50": round(statistics.median(c for r in results for c in r["cpus"]), 3),
        "cpu_p99": round(sorted(c for r in results for c in r["cpus"])[int(0.99 * sum(len(r["cpus"]) for r in results))], 3),
        "cpu_max": round(max(c for r in results for c in r["cpus"]), 3),
        "wall_minus_cpu_max": round(max(r["preempt_max"] for r in results), 3),
        "ticks_over_5ms": sum(r["ticks_over_5ms"] for r in results),
        "ticks_over_10ms": sum(r["ticks_over_10ms"] for r in results),
        "warnings": sorted(set(caught))[:40],
    }
    print("SUMMARY " + json.dumps(summary))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        for r in results:
            r.pop("cpus")
        args.out.write_text(json.dumps({"summary": summary, "results": results}, indent=1))


if __name__ == "__main__":
    main()
