"""gp-sim laps (tools/lap_runner.py) for several candidate TREES on Modal CPU containers.

Usage: modal run tools/modal_tree_laps.py --candidates AD2,G2NF --tracks FreshE,Spa --seeds 0,1 \
         --starts "0:0;0.45:-0.25" --perturbs none,dark --out OUT.json
Fresh* circuits come from fresh-tracks/ (never-used generator seeds), Holdout* from holdout-tracks/,
everything else from synth-tracks/ (public circuits resolve inside the simulator package).
"""
import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent
IGNORE = [".git", "**/__pycache__", "**/*.pyc"]
TREES = {"AD2": BASE / "exp" / "tree-AD2", "G2N": BASE / "g2-noot", "G2CN": BASE / "g2c-noot",
         "G2NF": BASE / "g2nh", "G2CNF": BASE / "g2cnh", "A4C": BASE / "a4-conservative",
         "G4P": BASE / "gp4-primary", "G4H": BASE / "gp4-hidden", "G4C": BASE / "gp4-conservative"}
image = (modal.Image.debian_slim(python_version="3.12")
         .add_local_dir(BASE / "cognition-grand-prix-sim", "/root/sim", copy=True, ignore=IGNORE)
         .run_commands("pip install --no-cache-dir /root/sim")
         .add_local_file(ROOT / "tools" / "lap_runner.py", "/root/lap_runner.py")
         .add_local_dir(BASE / "synth-tracks", "/root/synth-tracks")
         .add_local_dir(BASE / "holdout-tracks", "/root/holdout-tracks")
         .add_local_dir(BASE / "fresh-tracks", "/root/fresh-tracks")
         .add_local_dir(BASE / "gp4-tracks", "/root/gp4-tracks")
         .add_local_dir(BASE / "weights-rookie-godot", "/root/weights"))
for name, tree in TREES.items():
    image = image.add_local_dir(tree / "participants", f"/root/trees/{name}/participants", ignore=IGNORE)
    image = image.add_local_file(tree / "driver.py", f"/root/trees/{name}/driver.py")
app = modal.App("ping-gp4-tree-laps", image=image)


@app.function(cpu=1.0, memory=3072, timeout=1800, max_containers=100, nonpreemptible=True)
def lap(job: dict) -> dict:
    import subprocess
    import sys
    t = job["track"]
    gp4 = {"WindA", "WindB", "TightA", "TightB", "ChicaneA", "ChicaneB", "PinchA", "PinchB",
           "SealWind", "SealTight", "SealChicane", "SealPinch", "SealMixA", "SealMixB",
           "FinalWind", "FinalTight", "FinalChicane", "FinalPinch", "FinalMixA", "FinalMixB"}
    synth = ("/root/fresh-tracks" if t.startswith("Fresh") else "/root/holdout-tracks" if t.startswith("Holdout")
             else "/root/gp4-tracks" if t in gp4 else "/root/synth-tracks")
    cmd = [sys.executable, "-I", "/root/lap_runner.py", "--policy-dir", f"/root/trees/{job['candidate']}", "--weights", "/root/weights",
           "--track", t, "--seed", str(job["seed"]), f"--start={job['start']}", "--perturb", job["perturb"], "--synth-dir", synth,
           "--size", job.get("size", "160x120"), "--phase", job.get("phase", "practice")]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=1700)
    try:
        row = json.loads(p.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        row = {"valid": False, "reason": "runner error: " + p.stderr.strip()[-300:]}
    return {**job, **row}


@app.local_entrypoint()
def main(candidates: str, tracks: str, out: str, seeds: str = "0", starts: str = "0:0", perturbs: str = "none",
         size: str = "160x120", phase: str = "practice"):
    jobs = [{"candidate": c, "track": t, "seed": int(s), "start": st, "perturb": pb, "size": size, "phase": phase}
            for c in candidates.split(",") for t in tracks.split(",") for s in seeds.split(",")
            for st in starts.split(";") for pb in perturbs.split(",")]
    rows = list(lap.map(jobs, order_outputs=True))
    Path(out).write_text(json.dumps(rows, indent=1))
    by = {}
    for r in rows:
        by.setdefault(r["candidate"], []).append(r)
    print(f"{'cand':<7}{'laps':>5}{'valid':>6}{'excursions':>11}{'mean lap s':>11}  invalid")
    for c, rs in by.items():
        ok = [r for r in rs if r.get("valid")]
        exc = sum(r.get("track_limit_excursions", 0) or 0 for r in rs)
        mean = sum(r["lap_time_s"] for r in ok) / len(ok) if ok else float("nan")
        bad = [f"{r['track']}/s{r['seed']}/{r['start']}/{r['perturb']}:{r.get('reason')}" for r in rs if not r.get("valid")]
        print(f"{c:<7}{len(rs):>5}{len(ok):>6}{exc:>11}{mean:>11.2f}  {bad[:6]}")
    tracks_list = tracks.split(",")
    print("per-track mean lap (valid only):")
    for t in tracks_list:
        cells = []
        for c in by:
            ok = [r["lap_time_s"] for r in by[c] if r["track"] == t and r.get("valid")]
            n = sum(1 for r in by[c] if r["track"] == t)
            cells.append(f"{c}={sum(ok) / len(ok):.2f}({len(ok)}/{n})" if ok else f"{c}=--(0/{n})")
        print(f"  {t:<12} " + "  ".join(cells))
