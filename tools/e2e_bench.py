"""Full execution-path latency benchmark: engine process <-> separate worker process (JSON lines).

Every tick the engine sends one request (base64 320x240 RGB frame, speed, tick, phase, 4 radar readings,
situation, car_state, has_previous_frame) and measures the round trip until the action line arrives.
The worker times each stage with perf_counter:
  read (waiting, excluded) | json parse | frame decode (base64 + frombuffer) | observation build |
  model (if the policy exposes _model) | drive total | action encode | write+flush
Usage: python tools/e2e_bench.py --policy-dir TREE --weights DIR [--transport pipe|tcp|tcp-nodelay]
         [--ticks 600] [--burners 0] [--torch-preload] [--threads-env] [--frames SHARD.npz]
Prints one JSON line with engine-side p50/p99/max and counts over 25/50/100 ms, plus per-stage p50/p99/max.
"""
import argparse
import base64
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import numpy as np

WORKER = r'''
import json, os, socket, sys, time
T_START = time.perf_counter()
policy_dir, weights_dir, transport, port, torch_preload = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5] == "1"
if torch_preload:
    import torch                                   # the official image ships PyTorch; emulate a worker that imports it first
import base64
import numpy as np
sys.path.insert(0, policy_dir)
t0 = time.perf_counter()
import driver
from simulation.grand_prix.policy import Observation, OpponentReading, RaceSituation, CarState
entry = driver.Drive
policy = entry() if isinstance(entry, type) else entry
if hasattr(policy, "load"):
    policy.load(__import__("pathlib").Path(weights_dir))
startup = time.perf_counter() - T_START
timed_model = []
if hasattr(policy, "_model"):
    inner = policy._model
    def _timed(obs, inner=inner):
        a = time.perf_counter(); r = inner(obs); timed_model.append((time.perf_counter() - a) * 1e3); return r
    policy._model = _timed
if transport == "pipe":
    rfile, wfile = sys.stdin.buffer, sys.stdout.buffer
else:
    sock = socket.create_connection(("127.0.0.1", port))
    if transport == "tcp-nodelay":
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    rfile, wfile = sock.makefile("rb"), sock.makefile("wb")
wfile.write((json.dumps({"ready": True, "startup_s": startup}) + "\n").encode()); wfile.flush()
stages = {k: [] for k in ("json", "decode", "obs", "drive", "encode", "write")}
previous = None
for line in rfile:
    a = time.perf_counter()
    msg = json.loads(line)
    if msg.get("stop"):
        break
    b = time.perf_counter()
    frame = np.frombuffer(base64.b64decode(msg["frame"]), dtype=np.uint8).reshape(tuple(msg["shape"]))
    c = time.perf_counter()
    s = msg["situation"]
    obs = Observation(frame, msg["speed_mps"], msg["tick"], msg["phase"], tyre_wear=msg.get("tyre_wear"),
                      situation=RaceSituation(**{**s, "compounds_used": tuple(s["compounds_used"])}),
                      opponents=tuple(OpponentReading(**o) for o in msg["opponents"]),
                      car_state=CarState(**msg["car_state"]),
                      previous_frame=previous if msg.get("has_previous_frame") else None)
    d = time.perf_counter()
    action = policy.drive(obs) if hasattr(policy, "drive") else policy(obs)
    e = time.perf_counter()
    out = (json.dumps({"tick": msg["tick"], "steering_rad": action.steering_rad, "target_speed_mps": action.target_speed_mps,
                       "pit_request": action.pit_request, "pit_compound": action.pit_compound}) + "\n").encode()
    f = time.perf_counter()
    wfile.write(out); wfile.flush()
    g = time.perf_counter()
    previous = frame
    for key, value in zip(stages, (b - a, c - b, d - c, e - d, f - e, g - f)):
        stages[key].append(value * 1e3)
summary = {k: [round(float(np.percentile(v, 50)), 3), round(float(np.percentile(v, 99)), 3), round(float(max(v)), 3)]
           for k, v in stages.items() if v}
if timed_model:
    summary["model"] = [round(float(np.percentile(timed_model, 50)), 3), round(float(np.percentile(timed_model, 99)), 3),
                        round(float(max(timed_model)), 3)]
sys.stderr.write("STAGES " + json.dumps(summary) + "\n")
'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy-dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--transport", default="pipe", choices=("pipe", "tcp", "tcp-nodelay"))
    parser.add_argument("--ticks", type=int, default=600)
    parser.add_argument("--burners", type=int, default=0)
    parser.add_argument("--torch-preload", action="store_true")
    parser.add_argument("--threads-env", action="store_true", help="set OMP/OPENBLAS/MKL threads=1 before the worker starts")
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--label", default="")
    args = parser.parse_args()
    with np.load(args.frames, allow_pickle=False) as shard:
        frames, speeds = shard["frames"][:300], shard["speeds"][:300]
    opp = {"valid": True, "range_m": 3.0, "longitudinal_m": 3.0, "lateral_m": 0.2, "side": 1, "track_gap_m": 3.0,
           "closing_speed_mps": 0.5, "track_closing_speed_mps": 0.5, "relative_heading_rad": 0.0, "length_m": 0.58, "width_m": 0.31}
    situation = {"position": 4, "lap": 1, "total_laps": 10, "gap_ahead_m": 2.0, "gap_behind_m": 3.0, "grip_fraction": 0.95,
                 "pit_window_open": False, "pit_status": "none", "pit_requested": False, "mandatory_stop_served": False,
                 "tyre_compound": "medium", "tyre_age_laps": 0.5, "compounds_used": ["medium"]}
    worker_path = Path(os.environ.get("TMPDIR", "/tmp")) / "ping_e2e_worker.py"
    worker_path.write_text(WORKER)
    env = dict(os.environ)
    if args.threads_env:
        env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    burners = [subprocess.Popen([sys.executable, "-c", "while True: pass"]) for _ in range(args.burners)]
    server, port = None, 0
    if args.transport != "pipe":
        server = socket.socket(); server.bind(("127.0.0.1", 0)); server.listen(1); port = server.getsockname()[1]
    t_spawn = time.perf_counter()
    proc = subprocess.Popen([sys.executable, "-u", str(worker_path), str(args.policy_dir.resolve()), str(args.weights.resolve()),
                             args.transport, str(port), "1" if args.torch_preload else "0"],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    try:
        if server is not None:
            conn, _ = server.accept()
            if args.transport == "tcp-nodelay":
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            rfile, wfile = conn.makefile("rb"), conn.makefile("wb")
        else:
            rfile, wfile = proc.stdout, proc.stdin
        ready = json.loads(rfile.readline())
        spawn_to_ready = time.perf_counter() - t_spawn
        rtt, next_send = [], time.perf_counter()
        for tick in range(args.ticks):
            i = tick % len(frames)
            req = (json.dumps({"tick": tick, "phase": "practice", "speed_mps": float(speeds[i]), "shape": list(frames[i].shape),
                               "frame": base64.b64encode(frames[i].tobytes()).decode(), "opponents": [opp] * 4,
                               "situation": situation, "car_state": {"damage_fraction": 0.0, "tyre_wear": 0.05},
                               "tyre_wear": 0.05, "has_previous_frame": tick > 0}) + "\n").encode()
            now = time.perf_counter()
            if now < next_send:
                time.sleep(next_send - now)
            t0 = time.perf_counter()
            wfile.write(req); wfile.flush()
            reply = rfile.readline()
            rtt.append((time.perf_counter() - t0) * 1e3)
            next_send += 0.05
            if json.loads(reply)["tick"] != tick:
                raise SystemExit("out-of-order reply")
        wfile.write(b'{"stop": true}\n'); wfile.flush()
        proc.wait(timeout=60)
        stages_line = [l for l in proc.stderr.read().decode().splitlines() if l.startswith("STAGES ")]
    finally:
        for b in burners:
            b.kill()
        if proc.poll() is None:
            proc.kill()
    r = np.asarray(rtt)
    print(json.dumps({"label": args.label, "policy": args.policy_dir.name, "transport": args.transport, "burners": args.burners,
                      "torch_preload": args.torch_preload, "threads_env": args.threads_env, "ticks": args.ticks,
                      "request_kb": round(len(req) / 1024, 1), "worker_startup_s": round(ready["startup_s"], 3),
                      "spawn_to_ready_s": round(spawn_to_ready, 3), "tick0_ms": round(r[0], 2),
                      "p50_ms": round(float(np.percentile(r, 50)), 2), "p99_ms": round(float(np.percentile(r, 99)), 2),
                      "max_ms": round(float(r.max()), 2), "over_25ms": int((r > 25).sum()), "over_50ms": int((r > 50).sum()),
                      "over_100ms": int((r > 100).sum()),
                      "stages_ms_p50_p99_max": json.loads(stages_line[0][7:]) if stages_line else None}))


if __name__ == "__main__":
    main()
