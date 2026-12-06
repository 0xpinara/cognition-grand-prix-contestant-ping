"""Controlled full-path latency matrix on Linux: {constant, stock, A4C} x {environments} x {transport}."""
from pathlib import Path
import modal

BASE = Path("/Users/pia/Desktop/cognition")
IGNORE = [".git", "**/__pycache__", "**/*.pyc"]
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("numpy==2.3.5")
         .pip_install("torch==2.6.0", index_url="https://download.pytorch.org/whl/cpu")
         .add_local_dir(BASE / "cognition-grand-prix-sim" / "src" / "simulation", "/root/simpkg/simulation", ignore=IGNORE + ["tracks/**"])
         .add_local_file(BASE / "diag-constant" / "driver.py", "/root/CONST/driver.py")
         .add_local_dir(BASE / "exp" / "tree-STOCK" / "participants", "/root/STOCK/participants", ignore=IGNORE)
         .add_local_file(BASE / "exp" / "tree-STOCK" / "driver.py", "/root/STOCK/driver.py")
         .add_local_dir(BASE / "a4-conservative" / "participants", "/root/A4C/participants", ignore=IGNORE)
         .add_local_file(BASE / "a4-conservative" / "driver.py", "/root/A4C/driver.py")
         .add_local_dir(BASE / "weights-rookie-godot", "/root/weights")
         .add_local_file(BASE / "gp3" / "tools" / "e2e_bench.py", "/root/e2e_bench.py"))
app = modal.App("ping-e2e-matrix", image=image)
vol = modal.Volume.from_name("grand-prix-dataset")
SHARD = "/data/dataset/shards/Silverstone_race_traffic_tyrewear.npz"


def matrix(label, transports=("pipe", "tcp"), burners=0, torch_preload=False, threads_env=False):
    import os, subprocess, sys
    env = dict(os.environ, PYTHONPATH="/root/simpkg", TMPDIR="/tmp")
    out = []
    for policy in ("CONST", "STOCK", "A4C"):
        for transport in transports:
            cmd = [sys.executable, "/root/e2e_bench.py", "--policy-dir", f"/root/{policy}", "--weights", "/root/weights",
                   "--transport", transport, "--ticks", "600", "--burners", str(burners), "--frames", SHARD, "--label", label]
            if torch_preload:
                cmd.append("--torch-preload")
            if threads_env:
                cmd.append("--threads-env")
            r = subprocess.run(cmd, capture_output=True, text=True, env=env)
            out.append((r.stdout.strip().splitlines() or ["ERROR " + r.stderr[-600:]])[-1])
    return out


@app.function(volumes={"/data": vol}, cpu=2.0, memory=4096, timeout=1800)
def idle(): return matrix("idle 2vCPU")

@app.function(volumes={"/data": vol}, cpu=1.0, memory=4096, timeout=1800)
def contention(): return matrix("1vCPU + 4 burners", burners=4)

@app.function(volumes={"/data": vol}, cpu=2.0, memory=4096, timeout=1800)
def torch_first(): return matrix("torch imported first", transports=("pipe",), torch_preload=True)

@app.function(volumes={"/data": vol}, cpu=0.25, memory=4096, timeout=1800)
def quarter(): return matrix("0.25 vCPU", transports=("pipe",))

@app.function(volumes={"/data": vol}, cpu=0.25, memory=4096, timeout=1800)
def quarter_torch_burners(): return matrix("0.25 vCPU + torch + 2 burners", transports=("pipe",), burners=2, torch_preload=True)


@app.local_entrypoint()
def main():
    calls = [f.spawn() for f in (idle, contention, torch_first, quarter, quarter_torch_burners)]
    for call in calls:
        for line in call.get():
            print("E2EM " + line)
