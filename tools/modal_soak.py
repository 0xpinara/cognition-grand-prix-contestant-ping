"""Race-length soak (tools/race_soak.py) for several trees on Modal CPU containers, one run per container.

Usage: modal run tools/modal_soak.py --candidates G2N,G2NH,CONST --profiles base,history,quarter --out OUT.json
         [--ticks 30000]
Profiles: base = 1 vCPU idle; history = 1 vCPU, worker keeps a dict per tick (host heap grows);
          quarter = 0.25 vCPU + 2 CPU burners in the container.
"""
import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent
IGNORE = [".git", "**/__pycache__", "**/*.pyc"]
TREES = {"AD2": BASE / "exp" / "tree-AD2", "CONST": BASE / "diag-constant", "A4C": BASE / "a4-conservative", "G2N": BASE / "g2-noot",
         "G2CN": BASE / "g2c-noot", "G2NH": BASE / "g2nh", "G2CNH": BASE / "g2cnh", "AD": BASE / "exp" / "tree-AD",
         "G3": BASE / "g3", "G4P": BASE / "gp4-primary", "G4H": BASE / "gp4-hidden", "G4C": BASE / "gp4-conservative"}
vol = modal.Volume.from_name("grand-prix-dataset")
image = (modal.Image.debian_slim(python_version="3.12")
         .add_local_dir(BASE / "cognition-grand-prix-sim", "/root/sim", copy=True, ignore=IGNORE)
         .run_commands("pip install --no-cache-dir /root/sim")
         .add_local_file(ROOT / "tools" / "race_soak.py", "/root/race_soak.py")
         .add_local_dir(BASE / "weights-rookie-godot", "/root/weights"))
for name, tree in TREES.items():
    if (tree / "driver.py").exists():
        if (tree / "participants").is_dir():
            image = image.add_local_dir(tree / "participants", f"/root/trees/{name}/participants", ignore=IGNORE)
        image = image.add_local_file(tree / "driver.py", f"/root/trees/{name}/driver.py")
app = modal.App("ping-gp4-soak", image=image)
SHARD = "/data/dataset/shards/Spa_race_godot.npz"


def _run(job):
    import subprocess
    import sys
    cmd = [sys.executable, "/root/race_soak.py", "--policy-dir", f"/root/trees/{job['candidate']}", "--weights", "/root/weights",
           "--frames", SHARD, "--ticks", str(job["ticks"]), "--label", job["profile"]]
    if job["profile"] == "history":
        cmd.append("--host-history")
    if job["profile"] == "quarter":
        cmd += ["--burners", "2"]
    if job["profile"] == "hostile":
        cmd += ["--hostile-every", "50"]
    cmd += ["--races", str(job.get("races", 1)), "--period-ms", str(job.get("period_ms", 50.0))]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=3500)
    try:
        return {**job, **json.loads(p.stdout.strip().splitlines()[-1])}
    except (ValueError, IndexError):
        return {**job, "error": (p.stderr or p.stdout)[-1500:]}


@app.function(volumes={"/data": vol}, cpu=1.0, memory=4096, timeout=3600, max_containers=40, nonpreemptible=True)
def one_cpu(job: dict) -> dict:
    return _run(job)


@app.function(volumes={"/data": vol}, cpu=0.25, memory=4096, timeout=3600, max_containers=40, nonpreemptible=True)
def quarter_cpu(job: dict) -> dict:
    return _run(job)


@app.local_entrypoint()
def main(candidates: str, out: str, profiles: str = "base", ticks: int = 30000, races: int = 1, period_ms: float = 50.0):
    jobs = [{"candidate": c, "profile": p, "ticks": ticks, "races": races, "period_ms": period_ms}
            for p in profiles.split(",") for c in candidates.split(",")]
    calls = [(quarter_cpu if j["profile"] == "quarter" else one_cpu).spawn(j) for j in jobs]
    rows = [c.get() for c in calls]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(rows, indent=1))
    print(f"{'cand':<7}{'profile':<9}{'p50':>6}{'p99':>7}{'p99.9':>7}{'max':>8}{'>25':>5}{'>50':>5}  drive max  gc(n,max ms) g0/g1/g2  "
          f"gc-in-drive  rss start/end MB  pyblocks+  pit")
    for r in rows:
        if "error" in r:
            print(f"{r['candidate']:<7}{r['profile']:<9} ERROR {r['error'][-300:]}")
            continue
        w, t = r["worker"], r["rtt_ms"]
        g = w.get("gc", {})
        gcs = "/".join(f"{g[k][0]},{g[k][1]}" for k in ("0", "1", "2")) if g else "-"
        print(f"{r['candidate']:<7}{r['profile']:<9}{t['p50']:>6}{t['p99']:>7}{t['p99.9']:>7}{t['max']:>8}{r['over_25ms']:>5}"
              f"{r['over_50ms']:>5}  {w.get('drive_ms', ['-'])[-1]:>8}  {gcs:<26} {str(w.get('gc_inside_drive')):<12} "
              f"{w.get('rss_start_mb')}/{w.get('rss_end_mb')}  {w.get('pyblocks_growth_after_1k')}  "
              f"races={[(x['stops'], x['compounds_used']) for x in r['pit'].get('races', [])]} invalid={w.get('invalid_actions')}")
