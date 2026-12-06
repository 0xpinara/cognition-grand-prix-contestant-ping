"""Modal Independent GP4–GP6 Verification Suite vs Frozen GP3 Primary (2ef7cae1).

Verifies head-to-head on Linux (16-vCPU Modal containers):
1. 50,000-step full request-response IPC RTT (240x320 Godot frames, base64 JSON-lines, 4 opponents)
   under 1-worker (isolated) and 16-worker (heavy CPU contention) conditions.
2. Zero lazy imports inside timed race ticks (matching test_hardening.py).
3. Multi-car fresh independent seeds (77777, 88888, 99999, 2026) + 12 targeted Spa scenarios (76 total).
4. Public circuits (Silverstone, Spielberg, Spa, Zandvoort) + perturbations (dark, center occlusion,
   degraded grip) + 13 unseen synthetic / reversed / off-center circuits!
"""
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import time

import modal

app = modal.App("ping-gp4-full-audit")
dataset_vol = modal.Volume.from_name("grand-prix-dataset")
ckpt_vol = modal.Volume.from_name("grand-prix-checkpoints")

REPO = Path("/home/ubuntu/repos/cognition-grand-prix-contestant-ping")
SIM = Path("/home/ubuntu/repos/cognition-grand-prix-sim")
INCUMBENT_W = Path("/home/ubuntu/weights/incumbent/rookie.weights.npz")

audit_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy>=1.26")
    .add_local_dir(str(SIM), remote_path="/root/sim", copy=True)
    .run_commands("pip install --no-cache-dir /root/sim")
    .add_local_dir(
        str(REPO),
        remote_path="/root/repo",
        ignore=[".git", "__pycache__", "*.pyc", ".pytest_cache"],
        copy=True,
    )
    .add_local_file(str(INCUMBENT_W), remote_path="/root/weights/incumbent/rookie.weights.npz", copy=True)
)


@app.function(image=audit_image, cpu=16.0, memory=16384, timeout=1800, volumes={"/data": dataset_vol, "/checkpoints": ckpt_vol})
def run_ipc_50k(candidate_name: str, mode: str, ckpt_vol_path: str, n_steps: int = 50000, n_workers: int = 1) -> dict:
    import base64
    import numpy as np

    # Stage candidate weights
    wdir = Path(f"/tmp/w_{candidate_name}")
    wdir.mkdir(parents=True, exist_ok=True)
    if mode == "gp3_baseline":
        (wdir / "rookie.weights.npz").write_bytes(Path("/root/weights/incumbent/rookie.weights.npz").read_bytes())
    else:
        (wdir / "challenger.weights.npz").write_bytes(Path(ckpt_vol_path).read_bytes())

    # Grab a real 240x320 Godot frame from grand-prix-dataset
    npz_files = sorted(Path("/data").rglob("*race_traffic*.npz")) or sorted(Path("/data").rglob("*.npz"))
    with np.load(npz_files[0], allow_pickle=False) as d:
        frame = np.asarray(d["frames"][10], dtype=np.uint8)
    frame_b64 = base64.b64encode(frame.tobytes()).decode("ascii")
    h, w, c = frame.shape

    worker_script = f"""
import base64, json, sys, time
sys.path.insert(0, "/root/repo")
import numpy as np
from pathlib import Path
from simulation.grand_prix.policy import CarState, Observation, OpponentReading, RaceSituation
from participants.gp4_fusion_driver import GP4FusionDriver
from participants.ping_driver import SafetyConfig

cfg = SafetyConfig(pace=1.0, race_pace=1.0, lateral_accel_mps2=5.0, race_lateral_accel_mps2=5.0, max_speed_mps=6.8, race_max_speed_mps=6.8) if {candidate_name == "GP4_CONSERVATIVE"!r} else SafetyConfig()
drv = GP4FusionDriver(cfg)
drv.load(Path({str(wdir)!r}))
opps = (
    OpponentReading(True, 3.0, 2.9, 0.1, 1, 2.9, 0.5, 0.4, 0.0, 0.58, 0.31),
    OpponentReading(True, 0.48, 0.05, 0.44, 1, 0.05, 0.0, 0.0, -0.04, 0.58, 0.31),
    OpponentReading(True, 2.5, -2.2, -0.4, -1, -2.2, 0.8, 0.6, 0.0, 0.58, 0.31),
    OpponentReading(),
)
sit = RaceSituation(3, 4, 10, 2.9, 2.2, 0.92, True, "none", False, False, "medium", 2.0, ("medium",))
cs = CarState(0.0, 0.25)
before_mods = set(sys.modules)
sys.stdout.write("READY\\n"); sys.stdout.flush()
for line in sys.stdin:
    req = json.loads(line)
    raw = base64.b64decode(req["f"])
    fr = np.frombuffer(raw, dtype=np.uint8).reshape({h}, {w}, {c})
    obs = Observation(fr, 4.5, req["t"], "race", tyre_wear=0.25, situation=sit, opponents=opps, car_state=cs)
    act = drv.drive(obs)
    sys.stdout.write(json.dumps({{"s": float(act.steering_rad), "v": float(act.target_speed_mps), "p": bool(act.pit_request)}}) + "\\n")
    sys.stdout.flush()
"""
    wpath = Path(f"/tmp/worker_{candidate_name}_{n_workers}.py")
    wpath.write_text(worker_script)

    procs = [subprocess.Popen([sys.executable, str(wpath)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) for _ in range(n_workers)]
    for p in procs:
        assert p.stdout.readline().strip() == "READY"

    steps_per = max(1, n_steps // n_workers)
    rtts = []
    # Run concurrent requests across all workers in lockstep batches
    payloads = [json.dumps({"t": t, "f": frame_b64}) + "\n" for t in range(16)]
    for i in range(steps_per):
        pl = payloads[i & 15]
        t0 = time.perf_counter()
        for p in procs:
            p.stdin.write(pl)
            p.stdin.flush()
        for p in procs:
            line = p.stdout.readline()
            assert line
        dt_ms = (time.perf_counter() - t0) * 1000.0
        rtts.append(dt_ms)

    for p in procs:
        p.stdin.close()
        p.wait(timeout=10)

    arr = np.asarray(rtts, dtype=np.float64)
    return {
        "candidate": candidate_name,
        "workers": n_workers,
        "steps": int(len(arr) * n_workers),
        "p50": round(float(np.percentile(arr, 50)), 2),
        "p99": round(float(np.percentile(arr, 99)), 2),
        "p9999": round(float(np.percentile(arr, 99.99)), 2),
        "max": round(float(arr.max()), 2),
        "gt25": int((arr > 25.0).sum()),
        "gt50": int((arr > 50.0).sum()),
    }


@app.function(image=audit_image, cpu=8.0, memory=8192, timeout=1800, volumes={"/checkpoints": ckpt_vol})
def run_closed_loop_suite(candidate_name: str, mode: str, ckpt_vol_path: str) -> dict:
    sys.path.insert(0, "/root/repo")
    import numpy as np
    from simulation.grand_prix.circuits import track_name
    from simulation.grand_prix.time_trial import TimeTrialConfig, run_lap
    from simulation.grand_prix.policy import Observation, RaceSituation, CarState
    from participants.gp4_fusion_driver import GP4FusionDriver
    from participants.ping_driver import SafetyConfig

    wdir = Path(f"/tmp/w_cl_{candidate_name}")
    wdir.mkdir(parents=True, exist_ok=True)
    if mode == "gp3_baseline":
        (wdir / "rookie.weights.npz").write_bytes(Path("/root/weights/incumbent/rookie.weights.npz").read_bytes())
    else:
        (wdir / "challenger.weights.npz").write_bytes(Path(ckpt_vol_path).read_bytes())

    cfg = (
        SafetyConfig(pace=1.0, race_pace=1.0, lateral_accel_mps2=5.0, race_lateral_accel_mps2=5.0, max_speed_mps=6.8, race_max_speed_mps=6.8)
        if candidate_name == "GP4_CONSERVATIVE"
        else SafetyConfig()
    )

    # 1. Verify zero lazy imports inside timed race ticks
    import subprocess as _sp
    lazy_code = f"""
import sys; sys.path.insert(0, "/root/repo")
from pathlib import Path
import numpy as np
from participants.gp4_fusion_driver import GP4FusionDriver
from simulation.grand_prix.policy import CarState, Observation, OpponentReading, RaceSituation
drv = GP4FusionDriver(); drv.load(Path({str(wdir)!r}))
road = np.full((240, 320, 3), (40, 140, 40), dtype=np.uint8); road[:100] = (90, 140, 200)
for row in range(110, 240):
    half = 12 + int((row - 110) * 1.15); road[row, 160 - half:160 + half] = (96, 96, 96)
before = set(sys.modules)
for tick in range(60):
    cars = (OpponentReading(True, 0.5, 0.1, 0.42 - 0.002 * tick, 1, 0.1, 0.2, 0.0, 0.0, 0.58, 0.31),
            OpponentReading(True, 2.0, 2.0, 0.0, 1, 2.0, 1.0, 0.0, 0.0, 0.58, 0.31), OpponentReading(), OpponentReading())
    sit = RaceSituation(2, 3, 10, None, None, 0.9, True, "none" if tick < 30 else "pit_lane", False, False, "medium", 1.5, ("medium",))
    drv.drive(Observation(road, 3.0, tick, "race", situation=sit, opponents=cars, car_state=CarState(tyre_wear=0.3), previous_frame=road if tick else None))
print(sorted(set(sys.modules) - before))
"""
    lazy_out = _sp.run([sys.executable, "-c", lazy_code], capture_output=True, text=True, check=True)
    lazy_imports = lazy_out.stdout.strip().splitlines()[-1]

    # 2. Public + Perturbation benchmarks
    class Wrap:
        def __init__(self, drv, pmode):
            self.drv, self.pmode, self.st = drv, pmode, []
        def drive(self, obs):
            f = obs.frame
            if self.pmode == "dark":
                f = np.clip(f.astype(np.float32) * 0.65, 0, 255).astype(np.uint8)
            elif self.pmode == "warm":
                f = np.clip(f.astype(np.float32) * np.array([1.18, 1.04, 0.82], dtype=np.float32), 0, 255).astype(np.uint8)
            elif self.pmode == "occlusion":
                f = f.copy(); h, w = f.shape[:2]
                f[int(h*0.48):int(h*0.72), int(w*0.38):int(w*0.62)] = (210, 35, 35)
            if self.pmode == "low_grip":
                sit = RaceSituation(3, 5, 10, None, None, 0.72, False, "none", False, True, "hard", 1.5, ("medium", "hard"))
                obs2 = Observation(f, obs.speed_mps, obs.tick, "race", tyre_wear=0.78, situation=sit, car_state=CarState(0.0, 0.78))
            else:
                obs2 = Observation(f, obs.speed_mps, obs.tick, obs.phase, tyre_wear=obs.tyre_wear, situation=obs.situation, opponents=obs.opponents, car_state=obs.car_state)
            a = self.drv.drive(obs2)
            self.st.append(a.steering_rad)
            return a

    laps = {}
    for trk, pmode in [
        ("Silverstone", "none"), ("Spielberg", "none"), ("Spa", "none"), ("Zandvoort", "none"),
        ("Spa", "dark"), ("Zandvoort", "dark"), ("Zandvoort", "warm"),
        ("Spa", "occlusion"), ("Zandvoort", "occlusion"), ("Silverstone", "occlusion"),
        ("Spa", "low_grip"), ("Zandvoort", "low_grip"),
    ]:
        drv = GP4FusionDriver(cfg)
        drv.load(wdir)
        wr = Wrap(drv, pmode)
        r = run_lap(wr.drive, TimeTrialConfig(map_name=track_name(trk), seed=0, camera_seed=0), cutoff_s=240.0)
        st = np.asarray(wr.st, dtype=np.float32)
        jit = float(np.abs(np.diff(st)).mean()) if len(st) > 1 else 0.0
        laps[f"{trk}_{pmode}"] = {
            "valid": bool(r["valid"]),
            "lap_s": round(float(r["lap_time_s"]), 2) if r["lap_time_s"] is not None else None,
            "exc": int(r.get("track_limit_excursions", 0)),
            "jit": round(jit, 4),
        }

    # 3. Sealed Holdout circuits (HoldoutA-D) + Unseen Synthetic/Reversed circuits + Off-center recovery!
    holdout_dir = Path("/tmp/gp4_holdout_tracks")
    synth_dir = Path("/tmp/gp4_synth_tracks")
    holdout_dir.mkdir(exist_ok=True)
    synth_dir.mkdir(exist_ok=True)
    _sp.run([sys.executable, "/root/repo/tools/holdout_tracks.py", str(holdout_dir)], check=True, capture_output=True)
    _sp.run([sys.executable, "/root/repo/tools/synth_tracks.py", str(synth_dir)], check=True, capture_output=True)

    import simulation.grand_prix.time_trial as tt_mod
    from simulation.grand_prix import circuits as circ_mod
    unseen = {}
    for group_dir, names in [
        (holdout_dir, sorted(p.name for p in holdout_dir.iterdir() if p.is_dir())),
        (synth_dir, sorted(p.name for p in synth_dir.iterdir() if p.is_dir())),
    ]:
        orig_root = circ_mod.TRACKS_ROOT
        try:
            circ_mod.TRACKS_ROOT = group_dir
            tt_mod.TRACKS_ROOT = group_dir
            for tname in names:
                circ_mod.TRACK_NAMES[tname.casefold()] = tname
                drv = GP4FusionDriver(cfg)
                drv.load(wdir)
                st_list = []
                def _act(obs, _d=drv, _sl=st_list):
                    a = _d.drive(obs); _sl.append(a.steering_rad); return a
                r = run_lap(_act, TimeTrialConfig(map_name=tname, seed=0, camera_seed=0), cutoff_s=240.0)
                st_arr = np.asarray(st_list, dtype=np.float32)
                jit = float(np.abs(np.diff(st_arr)).mean()) if len(st_arr) > 1 else 0.0
                unseen[tname] = {
                    "valid": bool(r["valid"]),
                    "lap_s": round(float(r["lap_time_s"]), 2) if r["lap_time_s"] is not None else None,
                    "exc": int(r.get("track_limit_excursions", 0)),
                    "jit": round(jit, 4),
                }
                circ_mod.TRACK_NAMES.pop(tname.casefold(), None)
        finally:
            circ_mod.TRACKS_ROOT = orig_root
            tt_mod.TRACKS_ROOT = orig_root

    # 4. Fresh multi-car benchmark (targeted Spa 12 + fresh independent seeds 2026, 77777, 88888, 99999)
    from tools.devin_multicar import run_scenario
    from tools.gp3_racecraft_bench import build_targeted_spa, build_randomized_suite
    mc = {}
    def factory():
        d = GP4FusionDriver(cfg)
        d.load(wdir)
        return d

    for tag, scenarios in [
        ("targeted_spa", build_targeted_spa()),
        ("seed_2026", build_randomized_suite(seed=2026)),
        ("seed_77777", build_randomized_suite(seed=77777)),
        ("seed_88888", build_randomized_suite(seed=88888)),
        ("seed_99999", build_randomized_suite(seed=99999)),
    ]:
        cols, cars, excs, progs = 0, 0, 0, []
        for name, kw in scenarios:
            res = run_scenario(name, factory, **kw)
            cols += int(res.get("collisions", 0) > 0)
            cars += int(res.get("car_contacts", 0) > 0)
            excs += int(res.get("excursions", 0) > 0)
            progs.append(float(res.get("traveled_m", 0.0)))
        mc[tag] = {"n": len(scenarios), "col": cols, "car": cars, "exc": excs, "prog": round(float(np.mean(progs)), 1)}

    return {"candidate": candidate_name, "lazy_imports": lazy_imports, "laps": laps, "unseen": unseen, "multicar": mc}


@app.local_entrypoint()
def main(ckpt_vol_path: str = "/checkpoints/runs/gp4_fusion_primary/challenger.weights.npz"):
    cl_jobs = [
        run_closed_loop_suite.spawn("GP3_2ef7cae", "gp3_baseline", ""),
        run_closed_loop_suite.spawn("GP4_PRIMARY", "gp4_fusion", ckpt_vol_path),
        run_closed_loop_suite.spawn("GP4_CONSERVATIVE", "gp4_fusion", ckpt_vol_path),
    ]
    ipc_jobs = [
        run_ipc_50k.spawn("GP3_2ef7cae", "gp3_baseline", "", 50000, 1),
        run_ipc_50k.spawn("GP3_2ef7cae", "gp3_baseline", "", 50000, 16),
        run_ipc_50k.spawn("GP4_PRIMARY", "gp4_fusion", ckpt_vol_path, 50000, 1),
        run_ipc_50k.spawn("GP4_PRIMARY", "gp4_fusion", ckpt_vol_path, 50000, 16),
        run_ipc_50k.spawn("GP4_CONSERVATIVE", "gp4_fusion", ckpt_vol_path, 50000, 1),
        run_ipc_50k.spawn("GP4_CONSERVATIVE", "gp4_fusion", ckpt_vol_path, 50000, 16),
    ]
    cl_res = [j.get() for j in cl_jobs]
    ipc_res = [j.get() for j in ipc_jobs]
    out = {"closed_loop": cl_res, "ipc_50k": ipc_res}
    Path("/tmp/gp4_full_audit_results.json").write_text(json.dumps(out, indent=2))
    print("\n=== 50,000-STEP FULL IPC LATENCY ===")
    for r in ipc_res:
        print(f"{r['candidate']:17s} w={r['workers']:2d} | p50={r['p50']:5.2f} p99={r['p99']:5.2f} p99.99={r['p9999']:5.2f} max={r['max']:5.2f} | >25={r['gt25']} >50={r['gt50']}")
    print("\n=== CLOSED-LOOP + UNSEEN HOLDOUT + MULTICAR ===")
    for r in cl_res:
        print(f"\n[{r['candidate']}] lazy_imports={r['lazy_imports']}")
        for k, v in r["laps"].items():
            print(f"  LAP {k:22s}: valid={str(v['valid']):5s} lap={str(v['lap_s']):7s} exc={v['exc']} jit={v['jit']}")
        u_ok = sum(1 for v in r["unseen"].values() if v["valid"])
        print(f"  UNSEEN TOTAL: {u_ok}/{len(r['unseen'])} valid")
        for k, v in r["unseen"].items():
            print(f"  UNS {k:22s}: valid={str(v['valid']):5s} lap={str(v['lap_s']):7s} exc={v['exc']} jit={v['jit']}")
        for k, v in r["multicar"].items():
            print(f"  MC  {k:14s}: col={v['col']}/{v['n']} car={v['car']}/{v['n']} exc={v['exc']}/{v['n']} prog={v['prog']}m")
