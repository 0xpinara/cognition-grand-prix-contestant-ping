"""Root-cause test for 290–300ms official race timeout on Modal (16 vCPU).

Test A (Noisy-neighbor contention):
  Runs PING A4, Diagnostic (Action(0,2)), Stock Rookie, and BLAS-capped c1_cnn ALONGSIDE
  8 uncapped multi-threaded BLAS workers (simulating other teams' uncapped ResNet/PyTorch/NumPy cars
  sharing the race host). Measures exact RTT & drive() latency of every car.

Test B (PING A4 pathological input & edge-case sweep):
  Benchmarks A4 on worst-case frames: all-black, all-white, checkerboard, random noise,
  480x640, 720x1280, active stopped-car pass (road_edges_near every tick), and 4 close occluders.

Usage:
    modal run tools/challenger_latency_rootcause.py
"""

from __future__ import annotations

import json
from pathlib import Path
import modal

ROOT = Path(__file__).resolve().parents[1]
app = modal.App("ping-latency-rootcause")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy>=2.0,<3")
    .add_local_dir(ROOT / "participants", remote_path="/app/participants")
    .add_local_file(ROOT / "driver.py", remote_path="/app/driver.py")
    .add_local_file(ROOT / "tools/challenger_latency_audit.py", remote_path="/app/challenger_latency_audit.py")
)
data_vol = modal.Volume.from_name("grand-prix-dataset")
ckpt_vol = modal.Volume.from_name("grand-prix-checkpoints")


@app.function(
    image=image,
    cpu=16,
    memory=16384,
    timeout=300,
    volumes={"/data": data_vol, "/checkpoints": ckpt_vol},
)
def run_rootcause():
    import base64
    import shutil
    import subprocess
    import sys
    import threading
    import time
    import urllib.request
    import numpy as np

    sys.path.insert(0, "/app")
    from challenger_latency_audit import WORKER_SCRIPT

    Path("/tmp/worker.py").write_text(WORKER_SCRIPT)
    w_rookie = Path("/tmp/w_rookie")
    w_c1 = Path("/tmp/w_c1")
    w_rookie.mkdir(parents=True, exist_ok=True)
    w_c1.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(
        "https://huggingface.co/piax0x/ping-gp2-weights/resolve/2cc86791dd823feccd665ccbbd32368c1d5b5215/rookie.weights.npz",
        w_rookie / "rookie.weights.npz",
    )
    shutil.copy("/checkpoints/runs/c1_spatial_cnn_traffic/best_challenger.weights.npz", w_c1 / "challenger.weights.npz")

    with np.load("/data/dataset/shards/Silverstone_race_traffic_tyrewear.npz", allow_pickle=False) as sh:
        frames = sh["frames"][:200].copy()
        speeds = sh["speeds"][:200].copy()

    # Build standard requests
    requests = []
    for i in range(len(frames)):
        opps = [
            {"valid": True, "range_m": 2.4, "longitudinal_m": 2.4, "lateral_m": 0.1,
             "side": 1, "track_gap_m": 2.4, "closing_speed_mps": 0.5, "track_closing_speed_mps": 0.4,
             "relative_heading_rad": 0.05, "length_m": 0.58, "width_m": 0.31},
            {"valid": True, "range_m": 0.6, "longitudinal_m": 0.2, "lateral_m": 0.52,
             "side": 1, "track_gap_m": 0.2, "closing_speed_mps": 0.0, "track_closing_speed_mps": 0.0,
             "relative_heading_rad": 0.0, "length_m": 0.58, "width_m": 0.31},
            {"valid": False, "range_m": 0.0, "longitudinal_m": 0.0, "lateral_m": 0.0,
             "side": 0, "track_gap_m": 0.0, "closing_speed_mps": 0.0, "track_closing_speed_mps": 0.0,
             "relative_heading_rad": 0.0, "length_m": 0.58, "width_m": 0.31},
            {"valid": False, "range_m": 0.0, "longitudinal_m": 0.0, "lateral_m": 0.0,
             "side": 0, "track_gap_m": 0.0, "closing_speed_mps": 0.0, "track_closing_speed_mps": 0.0,
             "relative_heading_rad": 0.0, "length_m": 0.58, "width_m": 0.31},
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

    # --- TEST A: Mixed race grid (our clean workers + 8 uncapped BLAS noisy neighbors) ---
    grid = [
        ("diagnostic_clean", "diagnostic", w_rookie, False),
        ("stock_rookie_clean", "stock_rookie", w_rookie, False),
        ("ping_a4_clean", "a4", w_rookie, False),
        ("ping_c1_capped", "c1_cnn", w_c1, False),
    ] + [
        (f"noisy_uncapped_{k}", "c1_cnn", w_c1, True) for k in range(8)
    ]

    procs = []
    for label, kind, wdir, no_blas in grid:
        p = subprocess.Popen(
            ["python3", "/tmp/worker.py", kind, str(wdir), "1" if no_blas else "0"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        p.stdout.readline()  # ready
        procs.append((label, p))

    results = {}

    def drive_worker(label, proc, n_ticks=250):
        rtts, drvs = [], []
        for t in range(n_ticks):
            req = requests[t % len(requests)]
            t0 = time.perf_counter()
            proc.stdin.write(req)
            proc.stdin.flush()
            resp = proc.stdout.readline()
            t1 = time.perf_counter()
            d = json.loads(resp)
            rtts.append((t1 - t0) * 1e3)
            drvs.append(d["drive_ms"])
        proc.stdin.write(b'{"cmd":"quit"}\n')
        proc.stdin.flush()
        proc.wait(timeout=5)
        rtts = np.asarray(rtts)
        drvs = np.asarray(drvs)
        results[label] = {
            "rtt_p50": round(float(np.percentile(rtts, 50)), 2),
            "rtt_p99": round(float(np.percentile(rtts, 99)), 2),
            "rtt_max": round(float(rtts.max()), 2),
            "drv_p50": round(float(np.percentile(drvs, 50)), 2),
            "drv_p99": round(float(np.percentile(drvs, 99)), 2),
            "drv_max": round(float(drvs.max()), 2),
            "over_50ms": int(np.sum(rtts > 50.0)),
        }

    threads = [threading.Thread(target=drive_worker, args=(lbl, p)) for lbl, p in procs]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    print("=== TEST A: MIXED GRID (4 CLEAN CARS + 8 UNCAPPED-BLAS NEIGHBORS ON 16 vCPUs) ===", flush=True)
    for lbl, _, _, _ in grid[:5]:
        print(f"  {lbl:22s}: {json.dumps(results[lbl])}", flush=True)

    # --- TEST B: Pathological inputs on PING A4 ---
    import sys, types, dataclasses
    sys.path.insert(0, "/app")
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

    from participants.ping_driver import Driver as A4Driver
    drv = A4Driver()
    drv.load(w_rookie)
    drv.choose_starting_tyre({"total_laps": 10, "pit_window_start_lap": 2, "pit_window_end_lap": 9})

    rng = np.random.default_rng(42)
    checker = np.zeros((240, 320, 3), dtype=np.uint8)
    checker[::2, ::2] = 128
    cases = [
        ("godot_240x320", frames[0]),
        ("all_black_240x320", np.zeros((240, 320, 3), dtype=np.uint8)),
        ("all_grey_240x320", np.full((240, 320, 3), 120, dtype=np.uint8)),
        ("checkerboard_240x320", checker),
        ("random_noise_240x320", rng.integers(0, 256, size=(240, 320, 3), dtype=np.uint8)),
        ("highres_480x640", np.full((480, 640, 3), 110, dtype=np.uint8)),
        ("hd_720x1280", np.full((720, 1280, 3), 110, dtype=np.uint8)),
    ]
    opps_4 = tuple(
        OpponentReading(valid=True, range_m=2.0 + k, longitudinal_m=2.0 + k, lateral_m=0.1 * (k - 1),
                        side=1, track_gap_m=2.0 + k, closing_speed_mps=0.5, relative_heading_rad=0.05)
        for k in range(4)
    )
    print("\n=== TEST B: PING A4 PATHOLOGICAL INPUT SWEEP (200 TICKS EACH) ===", flush=True)
    for cname, frm in cases:
        # Force stopped-car pass active so road_edges_near() also runs every tick!
        drv._pass_side = 1
        drv._pass_ticks = 5
        ts = []
        for t in range(200):
            obs = Observation(frame=frm, speed_mps=3.5, tick=t + 1, phase="race",
                              opponents=opps_4, situation=RaceSituation(lap=3, pit_window_open=True),
                              car_state=CarState())
            t0 = time.perf_counter()
            drv.drive(obs)
            ts.append((time.perf_counter() - t0) * 1e3)
        ts = np.asarray(ts)
        print(f"  {cname:22s}: p50={np.percentile(ts,50):.2f}ms  p99={np.percentile(ts,99):.2f}ms  max={ts.max():.2f}ms", flush=True)


@app.local_entrypoint()
def main():
    run_rootcause.remote()
