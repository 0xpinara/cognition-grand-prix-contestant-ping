"""Compare action-stream digests (tools/action_digest.py) of candidate pairs on Modal.

Usage: modal run tools/modal_digest.py --pairs G2N:G2NH,G2CN:G2CNH --seeds 42,7,2026,31337,4242,777,5150 --out OUT.json
"""
import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent
IGNORE = [".git", "**/__pycache__", "**/*.pyc"]
TREES = {"G2N": BASE / "g2-noot", "G2CN": BASE / "g2c-noot", "G2NH": BASE / "g2nh", "G2CNH": BASE / "g2cnh",
         "AD": BASE / "exp" / "tree-AD", "G3": BASE / "g3"}
HARNESS = BASE / "exp" / "tree-RC" / "tools"
image = (modal.Image.debian_slim(python_version="3.12")
         .add_local_dir(BASE / "cognition-grand-prix-sim", "/root/sim", copy=True, ignore=IGNORE)
         .run_commands("pip install --no-cache-dir /root/sim")
         .add_local_file(HARNESS / "__init__.py", "/root/harness/tools/__init__.py")
         .add_local_file(HARNESS / "devin_multicar.py", "/root/harness/tools/devin_multicar.py")
         .add_local_file(HARNESS / "gp3_racecraft_bench.py", "/root/harness/tools/gp3_racecraft_bench.py")
         .add_local_file(ROOT / "tools" / "action_digest.py", "/root/action_digest.py")
         .add_local_dir(BASE / "weights-rookie-godot", "/root/weights"))
for name, tree in TREES.items():
    if (tree / "driver.py").exists():
        image = image.add_local_dir(tree / "participants", f"/root/trees/{name}/participants", ignore=IGNORE)
        image = image.add_local_file(tree / "driver.py", f"/root/trees/{name}/driver.py")
app = modal.App("ping-gp3-digest", image=image)


@app.function(cpu=1.0, memory=3072, timeout=3000, max_containers=80)
def digest(job: dict) -> list:
    import subprocess
    import sys
    cmd = [sys.executable, "/root/action_digest.py", "--tree", f"/root/trees/{job['tree']}", "--weights", "/root/weights",
           "--harness", "/root/harness", "--suite", job["suite"], "--seeds", job["seeds"]]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=2900)
    lines = [l for l in p.stdout.splitlines() if l.startswith("ROWS ")]
    if not lines:
        return [{"tree": job["tree"], "error": p.stderr[-800:]}]
    return [{"tree": job["tree"], **r} for r in json.loads(lines[-1][5:])]


@app.function(cpu=1.0, memory=3072, timeout=3000, max_containers=80)
def same_host(job: dict) -> dict:
    """Run tree A, tree A again and tree B in ONE container (same CPU), so differences cannot come
    from different SIMD kernels or CPU models between containers."""
    import subprocess
    import sys
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?")
    flags = next((l for l in open("/proc/cpuinfo") if l.startswith("flags")), "")
    out = {"cpu": cpu, "avx512": "avx512f" in flags, "runs": []}
    for tree in (job["a"], job["a"], job["b"]):
        cmd = [sys.executable, "/root/action_digest.py", "--tree", f"/root/trees/{tree}", "--weights", "/root/weights",
               "--harness", "/root/harness", "--suite", job["suite"], "--seeds", job["seeds"]]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=2900)
        lines = [l for l in p.stdout.splitlines() if l.startswith("ROWS ")]
        out["runs"].append({r["scenario"]: r["digest"] for r in json.loads(lines[-1][5:])} if lines else {"error": p.stderr[-300:]})
    return {**job, **out}


@app.local_entrypoint()
def same(pairs: str, out: str, seeds: str = "42"):
    jobs = [{"a": p.split(":")[0], "b": p.split(":")[1], "suite": "targeted", "seeds": "0"} for p in pairs.split(",")]
    jobs += [{"a": p.split(":")[0], "b": p.split(":")[1], "suite": "random", "seeds": s} for p in pairs.split(",")
             for s in seeds.split(",")]
    rows = list(same_host.map(jobs, order_outputs=True))
    Path(out).write_text(json.dumps(rows, indent=1))
    for pair in pairs.split(","):
        a, b = pair.split(":")
        aa = ab = n = 0
        cpus = set()
        for r in rows:
            if r["a"] != a or r["b"] != b:
                continue
            cpus.add((r["cpu"], r["avx512"]))
            r1, r2, r3 = r["runs"]
            for k in r1:
                n += 1
                aa += r1[k] == r2.get(k)
                ab += r1[k] == r3.get(k)
        print(f"{a} vs {b} (same container): A==A {aa}/{n}, A==B {ab}/{n}; cpus={sorted(cpus)}")


@app.local_entrypoint()
def main(pairs: str, out: str, seeds: str = "42"):
    trees = sorted({t for p in pairs.split(",") for t in p.split(":")})
    jobs = [{"tree": t, "suite": "targeted", "seeds": "0"} for t in trees]
    jobs += [{"tree": t, "suite": "random", "seeds": s} for t in trees for s in seeds.split(",")]
    rows = [r for chunk in digest.map(jobs, order_outputs=True) for r in chunk]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(rows, indent=1))
    errors = [r for r in rows if "error" in r]
    for e in errors:
        print("ERROR", e["tree"], e["error"][-300:])
    index = {(r["tree"], r["suite"], r["seed"], r["scenario"]): r for r in rows if "error" not in r}
    for pair in pairs.split(","):
        a, b = pair.split(":")
        keys = sorted({k[1:] for k in index if k[0] == a})
        same = [k for k in keys if (b, *k) in index and index[(a, *k)]["digest"] == index[(b, *k)]["digest"]]
        diff = [k for k in keys if (b, *k) in index and index[(a, *k)]["digest"] != index[(b, *k)]["digest"]]
        missing = [k for k in keys if (b, *k) not in index]
        actions = sum(index[(a, *k)]["actions"] for k in same)
        print(f"{a} vs {b}: {len(same)}/{len(keys)} scenarios bit-identical ({actions} actions), {len(diff)} differ, "
              f"{len(missing)} missing")
        for k in diff[:10]:
            print("   differs:", k, index[(a, *k)]["collisions"], index[(b, *k)]["collisions"])
