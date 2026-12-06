"""Run tools/spike_profile.py for several candidate trees on Modal CPU containers (Linux x86).

Usage: modal run tools/modal_spike.py --candidates A4C,G2noot,AD --seeds 42,7 [--cpu 1.0] --out OUT.json
"""
import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent
IGNORE = [".git", "**/__pycache__", "**/*.pyc"]
try:                                   # same tree registry as the benchmark (local side only)
    from modal_bench import CANDIDATE_TREES, HARNESS  # noqa: E402
except ImportError:                    # inside the container the image is already built
    CANDIDATE_TREES, HARNESS = {}, BASE / "exp" / "tree-RC" / "tools"

image = (modal.Image.debian_slim(python_version="3.12")
         .add_local_dir(BASE / "cognition-grand-prix-sim", "/root/sim", copy=True, ignore=IGNORE)
         .run_commands("pip install --no-cache-dir /root/sim")
         .add_local_file(HARNESS / "__init__.py", "/root/harness/tools/__init__.py")
         .add_local_file(HARNESS / "devin_multicar.py", "/root/harness/tools/devin_multicar.py")
         .add_local_file(HARNESS / "gp3_racecraft_bench.py", "/root/harness/tools/gp3_racecraft_bench.py")
         .add_local_file(ROOT / "tools" / "spike_profile.py", "/root/spike_profile.py")
         .add_local_dir(BASE / "weights-rookie-godot", "/root/weights"))
for name, tree in CANDIDATE_TREES.items():
    if (tree / "driver.py").exists():
        image = image.add_local_dir(tree / "participants", f"/root/trees/{name}/participants", ignore=IGNORE)
        image = image.add_local_file(tree / "driver.py", f"/root/trees/{name}/driver.py")
app = modal.App("ping-gp3-spike", image=image)


def _run(job: dict) -> dict:
    import subprocess
    import sys
    out = f"/tmp/{job['candidate']}_{job['suite']}_{job['seeds']}.json"
    cmd = [sys.executable, "/root/spike_profile.py", "--tree", f"/root/trees/{job['candidate']}", "--weights", "/root/weights",
           "--harness", "/root/harness", "--suite", job["suite"], "--seeds", job["seeds"], "--warnings", "--out", out]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=3000)
    try:
        data = json.loads(Path(out).read_text())
    except (OSError, ValueError):
        data = {"error": p.stderr[-800:]}
    return {**job, **data}


@app.function(cpu=1.0, memory=4096, timeout=3600, max_containers=60)
def run_1cpu(job: dict) -> dict:
    return _run(job)


@app.function(cpu=0.25, memory=4096, timeout=3600, max_containers=60)
def run_quarter(job: dict) -> dict:
    return _run(job)


@app.local_entrypoint()
def main(candidates: str, out: str, seeds: str = "42", cpu: float = 1.0):
    jobs = []
    for cand in candidates.split(","):
        jobs.append({"candidate": cand, "suite": "targeted", "seeds": "0"})
        jobs += [{"candidate": cand, "suite": "random", "seeds": s} for s in seeds.split(",")]
    fn = run_quarter if cpu < 0.5 else run_1cpu
    rows = list(fn.map(jobs, order_outputs=True))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(rows, indent=1))
    agg = {}
    for r in rows:
        s = r.get("summary")
        if not s:
            print("ERROR", r["candidate"], r.get("error", "")[-300:])
            continue
        a = agg.setdefault(r["candidate"], {"cpu_p50": [], "cpu_p99": [], "cpu_max": [], "wall_max": [], "preempt": [], "o5": 0, "o10": 0, "warn": set()})
        a["cpu_p50"].append(s["cpu_p50"]); a["cpu_p99"].append(s["cpu_p99"]); a["cpu_max"].append(s["cpu_max"])
        a["wall_max"].append(s["max"]); a["preempt"].append(s["wall_minus_cpu_max"]); a["o5"] += s["ticks_over_5ms"]
        a["o10"] += s["ticks_over_10ms"]; a["warn"].update(s["warnings"])
    print(f"cpu={cpu}  {'cand':<8}{'cpu p50':>9}{'cpu p99':>9}{'cpu max':>9}{'wall max':>10}{'preempt max':>13}{'>5ms':>6}{'>10ms':>7}")
    for c, a in agg.items():
        print(f"         {c:<8}{max(a['cpu_p50']):>9.2f}{max(a['cpu_p99']):>9.2f}{max(a['cpu_max']):>9.2f}{max(a['wall_max']):>10.2f}"
              f"{max(a['preempt']):>13.2f}{a['o5']:>6}{a['o10']:>7}  warnings={sorted(a['warn'])[:5]}")
    for r in rows:
        for res in r.get("results", []):
            if res["max"] > 8 or res["cpu_max_at"]["cpu"] > 5:
                print(f"  {r['candidate']:<7} {res['suite']:<8} s{res['seed']:<5} {res['scenario']:<34} wall_max={res['max']:.2f} "
                      f"at={res['max_at']}  cpu_max_at={res['cpu_max_at']}")
