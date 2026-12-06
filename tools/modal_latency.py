"""Linux x86 latency benchmark on Modal CPU (no GPU) for candidate source trees.

Usage: modal run tools/modal_latency.py
Edit CANDIDATES below (name -> local source tree). Uses the `grand-prix-dataset` volume at /data.
"""
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parents[1]
BASE = HERE.parent
CANDIDATES = {
    "A3b": BASE / "a3b",
    "A3bC": BASE / "a3b-conservative",
    "DEVIN": BASE / "exp" / "tree-DEVIN",
    "A2": BASE / "gp2-next",
}
IGNORE = [".git", "**/__pycache__", "**/*.pyc"]
image = modal.Image.debian_slim(python_version="3.12").pip_install("numpy==2.3.5")
image = image.add_local_dir(BASE / "cognition-grand-prix-sim" / "src" / "simulation", "/root/simpkg/simulation", ignore=IGNORE + ["tracks/**"])
for name, tree in CANDIDATES.items():
    image = image.add_local_dir(tree / "participants", f"/root/cands/{name}/participants", ignore=IGNORE)
    image = image.add_local_file(tree / "driver.py", f"/root/cands/{name}/driver.py")
image = image.add_local_dir(BASE / "weights-rookie-godot", "/root/weights")
image = image.add_local_file(HERE / "tools" / "bench_latency.py", "/root/tools/bench_latency.py")
app = modal.App("ping-gp2-latency", image=image)
volume = modal.Volume.from_name("grand-prix-dataset")


@app.function(volumes={"/data": volume}, cpu=2.0, memory=4096, timeout=900)
def bench(name: str) -> str:
    import os
    import platform
    import subprocess

    dataset = next((Path(root) for root, _, files in os.walk("/data") if "manifest.json" in files), None)
    if dataset is None:
        return "no manifest.json found under /data"
    env = dict(os.environ, PYTHONPATH="/root/simpkg")
    proc = subprocess.run(["python", "/root/tools/bench_latency.py", str(dataset), "/root/weights",
                           "--root", f"/root/cands/{name}", "--steps", "5000"],
                          capture_output=True, text=True, env=env)
    return f"{platform.machine()} {platform.processor() or ''} dataset={dataset}\n" + proc.stdout + proc.stderr[-1500:]


@app.local_entrypoint()
def main():
    import json
    names = list(CANDIDATES)
    for name, out in zip(names, bench.map(names)):
        head, _, body = out.partition("\n")
        try:
            r = json.loads(body[body.index("{"):body.rindex("}") + 1])
            pol, trip = r["policy_ms"], r["emulated_round_trip_ms"]
            print(f"LATENCY {name:6s} {head.split()[0]}  policy p50 {pol['p50']} p99 {pol['p99']} max {pol['max']} ms"
                  f" | round trip p99 {trip['p99']} max {trip['max']} ms | first {r['first_step_ms']} ms load {r['load_and_warmup_s']} s")
        except ValueError:
            print(f"LATENCY {name} parse failure: {out[-500:]}")
