"""End-to-end latency harness closer to the official path than in-process benchmarks.

An "engine" process sends JSON-lines requests (base64 320x240 RGB frame, speed, tick, phase, four radar
readings, situation, car_state) at 20 Hz to a separate "worker" process that imports the candidate's
driver:Drive, decodes each request, calls drive(), and replies with a JSON action. Round-trip time is
measured on the engine side (transport + decode + drive + encode), like the official deadline.

Usage: python tools/worker_e2e.py --policy-dir TREE --weights DIR [--transport pipe|tcp|tcp-nodelay]
                                  [--ticks 400] [--frames DATASET_SHARD.npz]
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
import base64, json, os, socket, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import numpy as np
import driver
from simulation.grand_prix.policy import Observation, OpponentReading, RaceSituation, CarState
policy = driver.Drive(); policy.load(Path(sys.argv[2]))
transport = sys.argv[3]
if transport == "pipe":
    rfile, wfile = sys.stdin.buffer, sys.stdout.buffer
else:
    sock = socket.create_connection(("127.0.0.1", int(sys.argv[4])))
    if transport == "tcp-nodelay":
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    rfile, wfile = sock.makefile("rb"), sock.makefile("wb")
wfile.write(b'{"ready": true}\n'); wfile.flush()
previous = None
cpu_ms = []
for line in rfile:
    t0 = time.process_time()
    msg = json.loads(line)
    if msg.get("stop"):
        break
    shape = tuple(msg["shape"])
    frame = np.frombuffer(base64.b64decode(msg["frame"]), dtype=np.uint8).reshape(shape)
    opps = tuple(OpponentReading(**o) for o in msg["opponents"])
    obs = Observation(frame, msg["speed_mps"], msg["tick"], msg["phase"], tyre_wear=msg.get("tyre_wear"),
                      situation=RaceSituation(**{**msg["situation"], "compounds_used": tuple(msg["situation"]["compounds_used"])}),
                      opponents=opps, car_state=CarState(**msg["car_state"]),
                      previous_frame=previous if msg.get("has_previous_frame") else None)
    action = policy.drive(obs)
    previous = frame
    out = json.dumps({"tick": msg["tick"], "steering_rad": action.steering_rad, "target_speed_mps": action.target_speed_mps,
                      "pit_request": action.pit_request, "pit_compound": action.pit_compound}).encode() + b"\n"
    wfile.write(out); wfile.flush()
    cpu_ms.append((time.process_time() - t0) * 1e3)
sys.stderr.write(json.dumps({"worker_cpu_ms_p50": float(np.percentile(cpu_ms, 50)), "worker_cpu_ms_p99": float(np.percentile(cpu_ms, 99))}) + "\n")
'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy-dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--transport", default="pipe", choices=("pipe", "tcp", "tcp-nodelay"))
    parser.add_argument("--ticks", type=int, default=400)
    parser.add_argument("--frames", type=Path, default=Path("/Users/pia/Desktop/cognition/grand-prix-driving-dataset-expanded (1)/shards/Silverstone_race_traffic_tyrewear.npz"))
    args = parser.parse_args()
    with np.load(args.frames, allow_pickle=False) as shard:
        frames, speeds = shard["frames"][:200], shard["speeds"][:200]
    opp = {"valid": True, "range_m": 3.0, "longitudinal_m": 3.0, "lateral_m": 0.2, "side": 1, "track_gap_m": 3.0,
           "closing_speed_mps": 0.5, "track_closing_speed_mps": 0.5, "relative_heading_rad": 0.0, "length_m": 0.58, "width_m": 0.31}
    situation = {"position": 4, "lap": 1, "total_laps": 10, "gap_ahead_m": 2.0, "gap_behind_m": 3.0, "grip_fraction": 0.95,
                 "pit_window_open": False, "pit_status": "none", "pit_requested": False, "mandatory_stop_served": False,
                 "tyre_compound": "medium", "tyre_age_laps": 0.5, "compounds_used": ["medium"]}
    worker_path = Path(os.environ.get("TMPDIR", "/tmp")) / "ping_worker_e2e.py"
    worker_path.write_text(WORKER)
    server = None
    cmd = [sys.executable, "-u", str(worker_path), str(args.policy_dir.resolve()), str(args.weights.resolve()), args.transport]
    if args.transport != "pipe":
        server = socket.socket(); server.bind(("127.0.0.1", 0)); server.listen(1)
        cmd.append(str(server.getsockname()[1]))
    t_start = time.perf_counter()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if server is not None:
        conn, _ = server.accept()
        if args.transport == "tcp-nodelay":
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        rfile, wfile = conn.makefile("rb"), conn.makefile("wb")
    else:
        rfile, wfile = proc.stdout, proc.stdin
    ready = rfile.readline()
    startup_s = time.perf_counter() - t_start
    rtt = []
    next_send = time.perf_counter()
    for tick in range(args.ticks):
        i = tick % len(frames)
        req = json.dumps({"tick": tick, "phase": "practice", "speed_mps": float(speeds[i]), "shape": list(frames[i].shape),
                          "frame": base64.b64encode(frames[i].tobytes()).decode(), "opponents": [opp] * 4,
                          "situation": situation, "car_state": {"damage_fraction": 0.0, "tyre_wear": 0.05},
                          "tyre_wear": 0.05, "has_previous_frame": tick > 0}).encode() + b"\n"
        now = time.perf_counter()
        if now < next_send:
            time.sleep(next_send - now)
        t0 = time.perf_counter()
        wfile.write(req); wfile.flush()
        reply = rfile.readline()
        rtt.append((time.perf_counter() - t0) * 1e3)
        next_send += 0.05
        assert json.loads(reply)["tick"] == tick
    wfile.write(b'{"stop": true}\n'); wfile.flush()
    proc.wait(timeout=30)
    worker_stats = proc.stderr.read().decode().strip().splitlines()[-1:]
    r = np.asarray(rtt)
    print(json.dumps({"transport": args.transport, "startup_s": round(startup_s, 3), "ticks": args.ticks,
                      "request_kb": round(len(req) / 1024, 1), "first_ms": round(r[0], 2),
                      "p50_ms": round(float(np.percentile(r, 50)), 2), "p99_ms": round(float(np.percentile(r, 99)), 2),
                      "max_ms": round(float(r.max()), 2), "over_100ms": int((r > 100).sum()),
                      "worker": json.loads(worker_stats[0]) if worker_stats else None}))


if __name__ == "__main__":
    main()
