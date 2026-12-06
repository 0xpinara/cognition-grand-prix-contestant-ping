"""Devin's GP3 multi-car benchmark (tools/gp3_racecraft_bench.py, fixed harness from devin/gp3-racecraft
e731366) for several candidate trees in parallel on Modal CPU containers, one subprocess per scenario.

Usage: modal run tools/modal_bench.py --candidates A4,A4C,G1,RC --seeds 42,7,2026 --out RESULT.json
Trees are read from CANDIDATE_TREES; the randomized suite is generated per seed (42 = Devin's development
seed; other seeds are independent evaluation conditions).
"""
import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent
IGNORE = [".git", "**/__pycache__", "**/*.pyc"]
CANDIDATE_TREES = {
    "A4": BASE / "a4", "A4C": BASE / "a4-conservative", "G1": BASE / "g1", "RC": BASE / "exp" / "tree-RC",
    "G2": BASE / "g2", "G2C": BASE / "g2-conservative", "G2b": BASE / "g2b",
    "G2noot": BASE / "g2-noot", "G2strict": BASE / "g2-strict", "G2s30": BASE / "g2-strict30", "G2CN": BASE / "g2c-noot", "AD": BASE / "exp" / "tree-AD", "AD2": BASE / "exp" / "tree-AD2", "G2NF": BASE / "g2nh", "G2CNF": BASE / "g2cnh",
}
HARNESS = BASE / "exp" / "tree-RC" / "tools"
image = (modal.Image.debian_slim(python_version="3.12")
         .add_local_dir(BASE / "cognition-grand-prix-sim", "/root/sim", copy=True, ignore=IGNORE)
         .run_commands("pip install --no-cache-dir /root/sim")
         .add_local_file(HARNESS / "__init__.py", "/root/harness/tools/__init__.py")
         .add_local_file(HARNESS / "devin_multicar.py", "/root/harness/tools/devin_multicar.py")
         .add_local_file(HARNESS / "gp3_racecraft_bench.py", "/root/harness/tools/gp3_racecraft_bench.py")
         .add_local_dir(BASE / "weights-rookie-godot", "/root/weights"))
for name, tree in CANDIDATE_TREES.items():
    if (tree / "driver.py").exists():
        image = image.add_local_dir(tree / "participants", f"/root/trees/{name}/participants", ignore=IGNORE)
        image = image.add_local_file(tree / "driver.py", f"/root/trees/{name}/driver.py")
app = modal.App("ping-gp3-bench", image=image)

CODE = r'''
import json, sys
from pathlib import Path
job = json.loads(sys.argv[1])
sys.path.insert(0, "/root/harness")
from tools.gp3_racecraft_bench import build_targeted_spa, build_randomized_suite, _make_driver_factory
from tools.devin_multicar import run_scenario
cases = build_targeted_spa() if job["suite"] == "targeted" else build_randomized_suite(job["seed"])
kw = dict(cases)[job["scenario"]]
factory = _make_driver_factory(Path("/root/trees/" + job["candidate"]), Path("/root/weights"))
r = run_scenario(job["scenario"], factory, **kw)
print("RESULT " + json.dumps(r))
'''


@app.function(cpu=1.0, memory=3072, timeout=1800, max_containers=100)
def scenario(job: dict) -> dict:
    import subprocess
    import sys
    p = subprocess.run([sys.executable, "-c", CODE, json.dumps(job)], capture_output=True, text=True, timeout=1700)
    lines = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
    result = json.loads(lines[-1][7:]) if lines else {"error": p.stderr[-400:], "collisions": None}
    return {**job, **result}


@app.local_entrypoint()
def main(candidates: str, out: str, seeds: str = "42"):
    import sys
    sys.path.insert(0, str(BASE / "exp" / "tree-RC"))
    from tools.gp3_racecraft_bench import build_targeted_spa, build_randomized_suite

    jobs = []
    for cand in candidates.split(","):
        jobs += [{"candidate": cand, "suite": "targeted", "seed": 0, "scenario": n} for n, _ in build_targeted_spa()]
        for seed in seeds.split(","):
            jobs += [{"candidate": cand, "suite": "random", "seed": int(seed), "scenario": n}
                     for n, _ in build_randomized_suite(int(seed))]
    rows = list(scenario.map(jobs, order_outputs=True))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(rows, indent=1))
    groups = {}
    for r in rows:
        key = (r["candidate"], "targeted" if r["suite"] == "targeted" else f"random s{r['seed']}")
        groups.setdefault(key, []).append(r)
    print(f"{'candidate':<8}{'suite':<14}{'n':>4}{'collision eps':>15}{'excursion eps':>15}{'progress m':>12}{'stuck s':>9}{'errors':>8}")
    for (cand, suite), rs in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        ok = [r for r in rs if r.get("collisions") is not None]
        col = sum(1 for r in ok if r["collisions"] > 0)
        exc = sum(1 for r in ok if r["excursions"] > 0)
        prog = sum(r["traveled_m"] for r in ok)
        stuck = sum(r["stuck_s"] for r in ok)
        print(f"{cand:<8}{suite:<14}{len(rs):>4}{col:>15}{exc:>15}{prog:>12.1f}{stuck:>9.1f}{len(rs) - len(ok):>8}")
    bad = [r for r in rows if r.get("collisions") or r.get("excursions")]
    for r in bad:
        print(f"  {r['candidate']:<6} {r['suite']:<8} s{r['seed']:<5} {r['scenario']:<40} col={r['collisions']} exc={r['excursions']} dist={r['traveled_m']}")
