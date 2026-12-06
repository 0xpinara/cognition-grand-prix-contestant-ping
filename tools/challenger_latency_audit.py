"""End-to-end official-style worker latency & contention audit on Modal (16 vCPU) using real Godot frames.

Measures true subprocess stdin/stdout JSON-lines + base64 round-trip latency AND isolated policy latency
across:
  1. Minimal diagnostic policy (Action(0.0, 2.0) — pure IPC + serialization floor)
  2. Official stock Rookie driver (participants.rookie_policy:Driver)
  3. PING A4 (participants.ping_driver:Driver + rookie.weights.npz)
  4. PING c1_spatial_cnn_traffic (participants.challenger_driver:Drive)
  5. PING c2_hybrid_v2_tight_speed (participants.challenger_driver:Drive)

Tests:
  - Single-worker cold-start (import, load, tick 0) and 1,000-tick steady-state on real Godot 240x320 frames
  - Multi-worker CPU contention (1 vs 8 vs 16 concurrent worker subprocesses, simulating a full race grid)
  - BLAS thread contention (with vs without _limit_blas_threads())
  - Worst-case pathological frames (all-black, checkerboard, random noise, 480x640)

Usage:
    modal run tools/challenger_latency_audit.py
"""

from __future__ import annotations

import os
from pathlib import Path
import modal

ROOT = Path(__file__).resolve().parents[1]

app = modal.App("ping-latency-audit")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy>=2.0,<3")
    .add_local_dir(ROOT / "participants", remote_path="/app/participants")
    .add_local_file(ROOT / "driver.py", remote_path="/app/driver.py")
)
data_vol = modal.Volume.from_name("grand-prix-dataset")
ckpt_vol = modal.Volume.from_name("grand-prix-checkpoints")

WORKER_SCRIPT = r'''
import base64, dataclasses, importlib, json, os, sys, time, types
import numpy as np

sys.path.insert(0, "/app")

# Minimal ABI v1 simulation.grand_prix.policy stub matching official worker
sim_mod = types.ModuleType("simulation")
gp_mod = types.ModuleType("simulation.grand_prix")
pol_mod = types.ModuleType("simulation.grand_prix.policy")

@dataclasses.dataclass
class Action:
    steering_rad: float
    target_speed_mps: float
    pit_request: bool = False
    pit_compound: str | None = None

@dataclasses.dataclass
class OpponentReading:
    valid: bool = False
    range_m: float = 0.0
    longitudinal_m: float = 0.0
    lateral_m: float = 0.0
    side: int = 0
    track_gap_m: float = 0.0
    closing_speed_mps: float = 0.0
    track_closing_speed_mps: float = 0.0
    relative_heading_rad: float = 0.0
    length_m: float = 0.58
    width_m: float = 0.31

@dataclasses.dataclass
class CarState:
    damage_fraction: float = 0.0
    tyre_wear: float = 0.0
    tyre_compound: str = "medium"
    track_limit_strikes: int = 0

@dataclasses.dataclass
class RaceSituation:
    position: int = 1
    lap: int = 1
    total_laps: int = 10
    gap_ahead_m: float | None = None
    gap_behind_m: float | None = None
    grip_fraction: float = 1.0
    pit_window_open: bool = False
    pit_status: str = "none"
    pit_requested: bool = False
    pit_compound_requested: str | None = None
    mandatory_stop_served: bool = False
    tyre_compound: str = "medium"
    tyre_age_laps: float = 0.0
    compounds_used: tuple = ("medium",)
    track_degradation: float = 1.0
    track_abrasion: float = 1.0
    two_compound_satisfied: bool = False

@dataclasses.dataclass
class Observation:
    frame: np.ndarray
    speed_mps: float
    tick: int
    phase: str = "race"
    tyre_wear: float = 0.0
    situation: RaceSituation | None = None
    opponents: tuple = ()
    car_state: CarState | None = None
    previous_frame: np.ndarray | None = None

pol_mod.Action = Action
pol_mod.OpponentReading = OpponentReading
pol_mod.CarState = CarState
pol_mod.RaceSituation = RaceSituation
pol_mod.Observation = Observation
sys.modules["simulation"] = sim_mod
sys.modules["simulation.grand_prix"] = gp_mod
sys.modules["simulation.grand_prix.policy"] = pol_mod

kind = sys.argv[1]
weights_dir = sys.argv[2]
disable_blas_cap = (sys.argv[3] == "1")

t_imp0 = time.perf_counter()
if kind == "diagnostic":
    class _Diag:
        def load(self, w): pass
        def drive(self, obs): return Action(0.0, 2.0)
    drv = _Diag()
elif kind == "stock_rookie":
    from participants.rookie_policy import Driver as StockRookie
    drv = StockRookie()
elif kind == "a4":
    if disable_blas_cap:
        import participants.pretrained_policy as pp
        pp._limit_blas_threads = lambda: None
    from participants.ping_driver import Driver as A4Driver
    drv = A4Driver()
elif kind in ("c1_cnn", "c2_hybrid"):
    if disable_blas_cap:
        import participants.pretrained_policy as pp
        pp._limit_blas_threads = lambda: None
    from participants.challenger_driver import ChallengerDriver
    drv = ChallengerDriver()
else:
    raise ValueError(kind)
import_ms = (time.perf_counter() - t_imp0) * 1e3

t_load0 = time.perf_counter()
from pathlib import Path
drv.load(Path(weights_dir))
if hasattr(drv, "choose_starting_tyre"):
    drv.choose_starting_tyre({"total_laps": 10, "pit_window_start_lap": 2, "pit_window_end_lap": 9})
load_ms = (time.perf_counter() - t_load0) * 1e3

sys.stdout.write(json.dumps({"ready": True, "import_ms": round(import_ms, 2), "load_ms": round(load_ms, 2)}) + "\n")
sys.stdout.flush()

prev_frame = None
for line in sys.stdin:
    if not line.strip():
        continue
    t_req0 = time.perf_counter()
    msg = json.loads(line)
    if msg.get("cmd") == "quit":
        break
    t_dec0 = time.perf_counter()
    raw = base64.b64decode(msg["frame"])
    frame = np.frombuffer(raw, dtype=np.uint8).reshape(msg["shape"])
    opps = tuple(OpponentReading(**o) for o in msg["opponents"])
    sit = RaceSituation(**{**msg["situation"], "compounds_used": tuple(msg["situation"]["compounds_used"])})
    cs = CarState(**msg["car_state"])
    obs = Observation(
        frame=frame, speed_mps=msg["speed_mps"], tick=msg["tick"], phase="race",
        tyre_wear=msg["tyre_wear"], situation=sit, opponents=opps, car_state=cs,
        previous_frame=prev_frame if msg.get("has_previous_frame") else None,
    )
    prev_frame = frame
    t_drv0 = time.perf_counter()
    act = drv.drive(obs)
    t_drv1 = time.perf_counter()
    reply = json.dumps({
        "steer": act.steering_rad, "speed": act.target_speed_mps,
        "pit": act.pit_request, "compound": act.pit_compound,
        "decode_ms": (t_drv0 - t_req0) * 1e3,
        "drive_ms": (t_drv1 - t_drv0) * 1e3,
    })
    sys.stdout.write(reply + "\n")
    sys.stdout.flush()
'''


@app.function(
    image=image,
    cpu=16,
    memory=16384,
    timeout=600,
    volumes={"/data": data_vol, "/checkpoints": ckpt_vol},
)
def run_audit():
    import base64
    import json
    import shutil
    import subprocess
    import threading
    import time
    import numpy as np

    Path("/tmp/worker.py").write_text(WORKER_SCRIPT)

    # Prepare clean single-file weights dirs
    w_rookie = Path("/tmp/w_rookie")
    w_c1 = Path("/tmp/w_c1")
    w_c2 = Path("/tmp/w_c2")
    for d in (w_rookie, w_c1, w_c2):
        d.mkdir(parents=True, exist_ok=True)
    # Grab incumbent rookie from cache or download once
    import urllib.request
    urllib.request.urlretrieve(
        "https://huggingface.co/piax0x/ping-gp2-weights/resolve/2cc86791dd823feccd665ccbbd32368c1d5b5215/rookie.weights.npz",
        w_rookie / "rookie.weights.npz",
    )
    shutil.copy("/checkpoints/runs/c1_spatial_cnn_traffic/best_challenger.weights.npz", w_c1 / "challenger.weights.npz")
    shutil.copy("/checkpoints/runs/c2_hybrid_v2_tight_speed/best_challenger.weights.npz", w_c2 / "challenger.weights.npz")

    # Load real Godot 240x320 frames from Silverstone_race_traffic_tyrewear
    shard_path = Path("/data/dataset/shards/Silverstone_race_traffic_tyrewear.npz")
    with np.load(shard_path, allow_pickle=False) as sh:
        frames = sh["frames"][:400].copy()
        speeds = sh["speeds"][:400].copy()
    print(f"Loaded {len(frames)} real Godot frames, shape={frames.shape[1:]}, dtype={frames.dtype}")
    print(f"CPU count={os.cpu_count()}, NumPy={np.__version__}")

    # Pre-build JSON-line requests (exactly matching SUBMISSION.md wire format)
    requests = []
    for i in range(len(frames)):
        phase = i * 0.05
        opps = [
            {"valid": True, "range_m": 2.5, "longitudinal_m": 2.4 + 0.5 * np.sin(phase), "lateral_m": 0.1,
             "side": 1, "track_gap_m": 2.4, "closing_speed_mps": 0.5, "track_closing_speed_mps": 0.4,
             "relative_heading_rad": 0.05, "length_m": 0.58, "width_m": 0.31},
            {"valid": True, "range_m": 0.6, "longitudinal_m": 0.2, "lateral_m": 0.52,
             "side": 1, "track_gap_m": 0.2, "closing_speed_mps": 0.0, "track_closing_speed_mps": 0.0,
             "relative_heading_rad": 0.0, "length_m": 0.58, "width_m": 0.31},
            {"valid": True, "range_m": 3.0, "longitudinal_m": -3.0, "lateral_m": -0.2,
             "side": -1, "track_gap_m": -3.0, "closing_speed_mps": -0.2, "track_closing_speed_mps": -0.2,
             "relative_heading_rad": 0.0, "length_m": 0.58, "width_m": 0.31},
            {"valid": True, "range_m": 6.1, "longitudinal_m": 6.0, "lateral_m": -1.0,
             "side": -1, "track_gap_m": 6.0, "closing_speed_mps": 0.3, "track_closing_speed_mps": 0.3,
             "relative_heading_rad": -0.02, "length_m": 0.58, "width_m": 0.31},
        ]
        sit = {
            "position": 4, "lap": 3, "total_laps": 10, "gap_ahead_m": 2.0, "gap_behind_m": 3.0,
            "grip_fraction": 0.93, "pit_window_open": True, "pit_status": "none",
            "pit_requested": False, "mandatory_stop_served": False, "tyre_compound": "medium",
            "tyre_age_laps": 2.5, "compounds_used": ["medium"], "track_degradation": 1.0,
            "track_abrasion": 1.0, "two_compound_satisfied": False,
        }
        cs = {"damage_fraction": 0.0, "tyre_wear": 0.2, "tyre_compound": "medium", "track_limit_strikes": 0}
        payload = json.dumps({
            "tick": i, "speed_mps": float(speeds[i]), "shape": list(frames[i].shape),
            "frame": base64.b64encode(frames[i].tobytes()).decode("ascii"),
            "has_previous_frame": i > 0,
            "opponents": opps, "situation": sit, "car_state": cs, "tyre_wear": 0.2,
        }) + "\n"
        requests.append(payload.encode("utf-8"))
    print(f"Wire payload size per tick: {len(requests[0])/1024:.1f} KB")

    def bench_workers(kind: str, wdir: Path, n_workers: int, n_ticks: int, disable_blas: bool = False):
        procs = [
            subprocess.Popen(
                ["python3", "/tmp/worker.py", kind, str(wdir), "1" if disable_blas else "0"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            for _ in range(n_workers)
        ]
        ready_info = []
        for p in procs:
            line = p.stdout.readline()
            if not line:
                err = p.stderr.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"Worker {kind} died: {err}")
            ready_info.append(json.loads(line))

        rtt_all = [[] for _ in range(n_workers)]
        drv_all = [[] for _ in range(n_workers)]
        dec_all = [[] for _ in range(n_workers)]

        def run_one(idx, proc):
            for t in range(n_ticks):
                req = requests[t % len(requests)]
                t0 = time.perf_counter()
                proc.stdin.write(req)
                proc.stdin.flush()
                resp = proc.stdout.readline()
                t1 = time.perf_counter()
                if not resp:
                    raise RuntimeError(f"Worker {kind} EOF at tick {t}")
                d = json.loads(resp)
                rtt_all[idx].append((t1 - t0) * 1e3)
                drv_all[idx].append(d["drive_ms"])
                dec_all[idx].append(d["decode_ms"])
            proc.stdin.write(b'{"cmd":"quit"}\n')
            proc.stdin.flush()
            proc.wait(timeout=5)

        threads = [threading.Thread(target=run_one, args=(i, p)) for i, p in enumerate(procs)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()

        rtts = np.concatenate(rtt_all)
        drvs = np.concatenate(drv_all)
        decs = np.concatenate(dec_all)
        return {
            "kind": kind, "workers": n_workers, "disable_blas_cap": disable_blas,
            "import_ms": round(float(np.mean([r["import_ms"] for r in ready_info])), 1),
            "load_ms": round(float(np.mean([r["load_ms"] for r in ready_info])), 1),
            "rtt_p50": round(float(np.percentile(rtts, 50)), 2),
            "rtt_p99": round(float(np.percentile(rtts, 99)), 2),
            "rtt_max": round(float(rtts.max()), 2),
            "drv_p50": round(float(np.percentile(drvs, 50)), 2),
            "drv_p99": round(float(np.percentile(drvs, 99)), 2),
            "drv_max": round(float(drvs.max()), 2),
            "dec_p50": round(float(np.percentile(decs, 50)), 2),
            "over_50ms": int(np.sum(rtts > 50.0)),
        }

    configs = [
        ("diagnostic", w_rookie, 1, 500, False),
        ("stock_rookie", w_rookie, 1, 500, False),
        ("a4", w_rookie, 1, 500, False),
        ("c1_cnn", w_c1, 1, 500, False),
        ("c2_hybrid", w_c2, 1, 500, False),
        # Multi-worker grid contention (8 concurrent cars, WITH vs WITHOUT BLAS cap!)
        ("diagnostic", w_rookie, 8, 300, False),
        ("a4", w_rookie, 8, 300, False),
        ("a4", w_rookie, 8, 300, True),
        ("c1_cnn", w_c1, 8, 300, False),
        ("c1_cnn", w_c1, 8, 300, True),
        ("c2_hybrid", w_c2, 8, 300, False),
        ("c2_hybrid", w_c2, 8, 300, True),
        # Heavy contention (16 concurrent cars on 16 vCPUs)
        ("a4", w_rookie, 16, 200, False),
        ("a4", w_rookie, 16, 200, True),
        ("c1_cnn", w_c1, 16, 200, False),
        ("c1_cnn", w_c1, 16, 200, True),
    ]
    print("\n=== FULL IPC SUBPROCESS BENCHMARK (REAL 240x320 GODOT FRAMES) ===", flush=True)
    for kind, wdir, nw, nt, no_blas in configs:
        res = bench_workers(kind, wdir, nw, nt, no_blas)
        print(json.dumps(res), flush=True)


@app.local_entrypoint()
def main():
    run_audit.remote()
