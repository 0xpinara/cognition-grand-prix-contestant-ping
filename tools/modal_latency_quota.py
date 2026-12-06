"""Reproduce official-like CPU conditions: fractional CPU quota on a many-core host, NumPy 1.26 vs 2.3."""
from pathlib import Path
import modal

BASE = Path("/Users/pia/Desktop/cognition")
IGNORE = [".git", "**/__pycache__", "**/*.pyc"]

def make_image(numpy_spec):
    img = modal.Image.debian_slim(python_version="3.12").pip_install(numpy_spec)
    img = img.add_local_dir(BASE / "cognition-grand-prix-sim" / "src" / "simulation", "/root/simpkg/simulation", ignore=IGNORE + ["tracks/**"])
    img = img.add_local_dir(BASE / "a4-conservative" / "participants", "/root/a4c/participants", ignore=IGNORE)
    img = img.add_local_file(BASE / "a4-conservative" / "driver.py", "/root/a4c/driver.py")
    img = img.add_local_dir(BASE / "weights-rookie-godot", "/root/weights")
    return img

app = modal.App("ping-latency-repro")
img126 = make_image("numpy==1.26.4")
img23 = make_image("numpy==2.3.5")
vol = modal.Volume.from_name("grand-prix-dataset")

CODE = r'''
import os, sys, time, json, glob, threading
sys.path[:0] = ["/root/a4c", "/root/simpkg"]
import numpy as np
t0 = time.perf_counter()
import driver
from simulation.grand_prix.policy import Observation, OpponentReading
with np.load("/data/dataset/shards/Silverstone_race_traffic_tyrewear.npz", allow_pickle=False) as s:
    frames = s["frames"][:200]; speeds = s["speeds"][:200]
d = driver.Drive(); d.load(__import__("pathlib").Path("/root/weights"))
opps = tuple(OpponentReading(valid=True, range_m=3.0, longitudinal_m=3.0, lateral_m=0.2, side=1, track_gap_m=3.0,
             closing_speed_mps=0.5, track_closing_speed_mps=0.5, relative_heading_rad=0.0, length_m=0.58, width_m=0.31) for _ in range(4))
lat = []
for i in range(400):
    obs = Observation(frames[i % 200], float(speeds[i % 200]), i, "practice", opponents=opps)
    a = time.perf_counter(); d.drive(obs); lat.append((time.perf_counter() - a) * 1e3)
    time.sleep(0.04)                      # 20 Hz-ish cadence with idle gaps (where spinning threads burn quota)
libs = sorted({os.path.basename(p) for p in glob.glob(os.path.join(os.path.dirname(np.__file__), "..", "numpy.libs", "*"))})
print(json.dumps({"numpy": np.__version__, "cpu_count": os.cpu_count(), "threads_after": threading.active_count(),
                  "numpy_libs": libs, "p50": round(float(np.percentile(lat, 50)), 2), "p99": round(float(np.percentile(lat, 99)), 2),
                  "max": round(max(lat), 2), "first": round(lat[0], 2)}))
'''

def run():
    import subprocess, sys, os
    env = dict(os.environ)
    r = subprocess.run([sys.executable, "-c", CODE], capture_output=True, text=True, env=env)
    return r.stdout[-1500:] + r.stderr[-800:]

@app.function(image=img126, volumes={"/data": vol}, cpu=0.25, memory=2048, timeout=600)
def np126_quarter_cpu():
    return run()

@app.function(image=img23, volumes={"/data": vol}, cpu=0.25, memory=2048, timeout=600)
def np23_quarter_cpu():
    return run()

@app.function(image=img126, volumes={"/data": vol}, cpu=2.0, memory=2048, timeout=600)
def np126_two_cpu():
    return run()

@app.local_entrypoint()
def main():
    calls = {"numpy 1.26, 0.25 CPU": np126_quarter_cpu.spawn(), "numpy 2.3, 0.25 CPU": np23_quarter_cpu.spawn(),
             "numpy 1.26, 2 CPU": np126_two_cpu.spawn()}
    for name, call in calls.items():
        print(f"REPRO {name}: {call.get()}")
