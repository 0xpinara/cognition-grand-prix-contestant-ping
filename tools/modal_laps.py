"""Run gp-sim laps in parallel on Modal CPU containers (no GPU) with the same lap_runner as local runs.

Usage: modal run tools/modal_laps.py --variants VARIANTS.json --tracks dev|holdout|A,B --seeds 0,1
                                     [--starts 0:0] --out RESULT.json
Writes the same JSON as tools/gp3_sweep.py and prints the same summary (via gp3_sweep.summarise).
"""
import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent
IGNORE = [".git", "**/__pycache__", "**/*.pyc"]
image = (
    modal.Image.debian_slim(python_version="3.12")
    .add_local_dir(BASE / "cognition-grand-prix-sim", "/root/sim", copy=True, ignore=IGNORE)
    .run_commands("pip install --no-cache-dir /root/sim")
    .add_local_dir(ROOT / "participants", "/root/src/participants", ignore=IGNORE)
    .add_local_file(ROOT / "driver.py", "/root/src/driver.py")
    .add_local_file(ROOT / "tools" / "lap_runner.py", "/root/src/tools/lap_runner.py")
    .add_local_dir(BASE / "synth-tracks", "/root/synth-tracks")
    .add_local_dir(BASE / "holdout-tracks", "/root/holdout-tracks")
)
for name in ("weights-rookie-godot", "weights-gp3-combo", "weights-gp3-combo-c2"):
    image = image.add_local_dir(BASE / name, f"/root/{name}")
app = modal.App("ping-gp3-laps", image=image)


@app.function(cpu=1.0, memory=3072, timeout=1800, max_containers=100)
def lap(job: dict) -> dict:
    import subprocess
    import sys

    track = job["track"]
    synth = "/root/holdout-tracks" if track.startswith("Holdout") else "/root/synth-tracks"
    cmd = [sys.executable, "-I", "/root/src/tools/lap_runner.py", "--policy-dir", "/root/src",
           "--weights", f"/root/{Path(job['weights']).name}", "--track", track, "--seed", str(job["seed"]),
           f"--start={job['start']}", "--perturb", job.get("perturb", "none"), "--synth-dir", synth,
           "--config-json", json.dumps(job.get("config", {}))]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1700)
    try:
        row = json.loads(proc.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        row = {"valid": False, "reason": f"runner error: {proc.stderr.strip()[-300:]}"}
    return {"variant": job["variant"], "track": track, "seed": job["seed"], "start": job["start"],
            "perturb": job.get("perturb", "none"), **row}


@app.local_entrypoint()
def main(variants: str, out: str, tracks: str = "dev", seeds: str = "0", starts: str = "0:0", perturbs: str = "none"):
    import sys
    sys.path.insert(0, str(ROOT / "tools"))
    from gp3_sweep import DEV, HOLDOUT, summarise

    spec = json.loads(Path(variants).read_text())
    names = DEV if tracks == "dev" else HOLDOUT if tracks == "holdout" else tracks.split(",")
    jobs = [{"variant": n, "config": v.get("config", {}), "weights": v["weights"], "track": t, "seed": int(s), "start": st,
             "perturb": pb}
            for t in names for s in seeds.split(",") for st in starts.split(";") for pb in perturbs.split(",")
            for n, v in spec.items()]
    rows = list(lap.map(jobs, order_outputs=True))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps({"variants": spec, "rows": rows}, indent=1))
    summarise(spec, rows)
