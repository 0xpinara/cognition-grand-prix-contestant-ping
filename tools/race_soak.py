"""Race-length soak test of the official worker path (ABI v1).

Engine process <-> separate worker process over JSON lines, as in the judged race: base64 320x240 frame
+ shape, speed, tick, phase "race", 4 radar slots, situation, car_state, tyre_wear, has_previous_frame.
The engine first sends race_info (choose_starting_tyre), then paces requests at 20 Hz for a whole race
and plays a scripted race back to the driver: laps, pit window, the driver's own pit request ->
entry / lane / service / exit statuses -> compound change and fresh tyres, tyre wear and grip, and four
opponents ahead / alongside / behind with slot dropouts.

Measures: engine-side round trip per tick (p50/p99/p99.9/max, counts > 10/25/50 ms, the top outliers
with the worker's stage split), every GC collection in the worker (generation, pause, inside drive()
or not), worker RSS through the race, action validity and the pit-stop outcome.
--host-history keeps one dict per tick in the worker, emulating a host whose heap grows all race.

Usage: python tools/race_soak.py --policy-dir TREE --weights DIR --frames SHARD.npz
         [--ticks 30000] [--period-ms 50] [--lap-ticks 3000] [--host-history] [--burners 0] [--label L]
"""
import argparse
import base64
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

WORKER = r'''
import base64, gc, json, math, resource, sys, time
from pathlib import Path
policy_dir, weights_dir, host_history, stage_path = sys.argv[1], sys.argv[2], sys.argv[3] == "1", sys.argv[4]
sys.path.insert(0, policy_dir)
import numpy as np
T0 = time.perf_counter()
import driver
from simulation.grand_prix.policy import Action, CarState, Observation, OpponentReading, RaceSituation
entry = driver.Drive
policy = entry() if isinstance(entry, type) else entry
if hasattr(policy, "load"):
    policy.load(Path(weights_dir))
startup_s = time.perf_counter() - T0


def rss_mb():
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1024.0 * 1024.0) if sys.platform == "darwin" else r / 1024.0


rfile, wfile = sys.stdin.buffer, sys.stdout.buffer
hello = json.loads(rfile.readline())
ticks = int(hello["ticks"])
a = time.perf_counter()
tyre = policy.choose_starting_tyre(hello["race_info"]) if hasattr(policy, "choose_starting_tyre") else "medium"
tyre_ms = (time.perf_counter() - a) * 1e3
rss_start = rss_mb()
stages = np.zeros((ticks, 3), dtype=np.float64)        # preallocated: the harness adds no per-tick objects
rss = np.zeros((ticks // 1000 + 2, 3), dtype=np.float64)
events = np.zeros((200000, 3), dtype=np.float64)
state = {"start": 0.0, "in_drive": 0.0, "n": 0}


def on_gc(phase, info):
    now = time.perf_counter()
    if phase == "start":
        state["start"] = now
    elif state["n"] < len(events):
        events[state["n"]] = (info["generation"], (now - state["start"]) * 1e3, state["in_drive"])
        state["n"] += 1


wfile.write((json.dumps({"ready": True, "startup_s": startup_s, "tyre": tyre, "tyre_ms": tyre_ms,
                         "rss_mb": rss_start}) + "\n").encode())
wfile.flush()
gc.callbacks.append(on_gc)
history, previous, invalid, n_rss = [], None, 0, 0
for line in rfile:
    t_a = time.perf_counter()
    msg = json.loads(line)
    if msg.get("stop"):
        break
    frame = np.frombuffer(base64.b64decode(msg["frame"]), dtype=np.uint8).reshape(tuple(msg["shape"]))
    s = msg["situation"]
    obs = Observation(frame, msg["speed_mps"], msg["tick"], msg["phase"], tyre_wear=msg.get("tyre_wear"),
                      situation=RaceSituation(**{**s, "compounds_used": tuple(s["compounds_used"])}),
                      opponents=tuple(OpponentReading(**o) for o in msg["opponents"]),
                      car_state=CarState(**msg["car_state"]),
                      previous_frame=previous if msg.get("has_previous_frame") else None)
    t_b = time.perf_counter()
    state["in_drive"] = 1.0
    try:
        action = policy.drive(obs) if hasattr(policy, "drive") else policy(obs)
    finally:
        state["in_drive"] = 0.0
    t_c = time.perf_counter()
    ok = (isinstance(action, Action) and math.isfinite(action.steering_rad) and math.isfinite(action.target_speed_mps)
          and action.target_speed_mps >= 0.0 and (action.pit_compound in (None, "soft", "medium", "hard")))
    invalid += not ok
    wfile.write((json.dumps({"tick": msg["tick"], "steering_rad": float(action.steering_rad),
                             "target_speed_mps": float(action.target_speed_mps), "pit_request": bool(action.pit_request),
                             "pit_compound": action.pit_compound}) + "\n").encode())
    wfile.flush()
    t_d = time.perf_counter()
    previous = frame
    k = state.setdefault("step", -1) + 1
    state["step"] = k
    if k < ticks:
        stages[k] = ((t_b - t_a) * 1e3, (t_c - t_b) * 1e3, (t_d - t_c) * 1e3)
    if host_history:
        history.append({"tick": k, "steer": float(action.steering_rad), "speed": float(action.target_speed_mps),
                        "opp": [dict(o) for o in msg["opponents"][:2]], "status": s["pit_status"]})
    if k % 1000 == 999 and n_rss < len(rss):
        rss[n_rss] = (k + 1, rss_mb(), sys.getallocatedblocks())
        n_rss += 1
np.save(stage_path, stages)
ev = events[:state["n"]]
gens = {}
for g in (0, 1, 2):
    sel = ev[ev[:, 0] == g]
    gens[str(g)] = [int(len(sel)), round(float(sel[:, 1].max()), 3) if len(sel) else 0.0,
                    round(float(sel[:, 1].sum()), 2) if len(sel) else 0.0]
inside = ev[ev[:, 2] > 0]
r = rss[:n_rss]
d = stages[:, 1]
summary = {
    "startup_s": round(startup_s, 3), "tyre": tyre, "tyre_ms": round(tyre_ms, 3), "invalid_actions": invalid,
    "drive_ms": [round(float(np.percentile(d, q)), 3) for q in (50, 99, 99.9)] + [round(float(d.max()), 3)],
    "gc": gens, "gc_inside_drive": [int(len(inside)), round(float(inside[:, 1].max()), 3) if len(inside) else 0.0],
    "rss_start_mb": round(rss_start, 1), "rss_mb": [[int(t), round(float(m), 1), int(b)] for t, m, b in r],
    "rss_end_mb": round(float(r[-1, 1]), 1) if len(r) else None,
    "rss_growth_after_1k_mb": round(float(r[-1, 1] - r[0, 1]), 1) if len(r) > 1 else None,
    "pyblocks_growth_after_1k": int(r[-1, 2] - r[0, 2]) if len(r) > 1 else None,
    "freeze_count": gc.get_freeze_count(), "history_len": len(history),
}
sys.stderr.write("SUMMARY " + json.dumps(summary) + "\n")
'''

COMPOUNDS = {
    "soft": {"peak_grip": 1.08, "worn_grip": 0.56, "wear_rate": 1.55, "cliff_wear": 0.68, "cliff_drop": 0.18},
    "medium": {"peak_grip": 1.00, "worn_grip": 0.65, "wear_rate": 1.00, "cliff_wear": 0.78, "cliff_drop": 0.12},
    "hard": {"peak_grip": 0.94, "worn_grip": 0.74, "wear_rate": 0.62, "cliff_wear": 0.88, "cliff_drop": 0.08},
}


def radar(tick):
    """Four slots: a car ahead whose gap breathes 1.5-12 m, one that comes alongside on alternating
    sides, one behind, one far ahead that is often missing; plus single-tick slot dropouts."""
    t = float(tick)
    tracks = (
        (6.75 + 5.25 * math.sin(t / 170.0), 0.3 * math.sin(t / 53.0)),
        (4.0 * math.sin(t / 230.0), (0.8 + 0.35 * math.sin(t / 41.0)) * (1 if (tick // 400) % 2 else -1)),
        (-4.5 + 3.5 * math.sin(t / 97.0), 0.5 * math.cos(t / 61.0)),
        (12.0 + 3.0 * math.sin(t / 300.0), -1.0),
    )
    rates = ((5.25 / 170.0) * math.cos(t / 170.0), (4.0 / 230.0) * math.cos(t / 230.0),
             (3.5 / 97.0) * math.cos(t / 97.0), (3.0 / 300.0) * math.cos(t / 300.0))
    out = []
    for k, ((lon, lat), rate) in enumerate(zip(tracks, rates)):
        valid = (tick + 37 * k) % 97 != 0 and not (k == 3 and (tick // 500) % 5 < 2)
        closing = -rate * 20.0                       # metres per tick -> m/s, positive when approaching
        out.append({"valid": valid, "range_m": math.hypot(lon, lat) if valid else 0.0,
                    "longitudinal_m": lon if valid else 0.0, "lateral_m": lat if valid else 0.0,
                    "side": (1 if lat >= 0 else -1) if valid else 0, "track_gap_m": lon if valid else 0.0,
                    "closing_speed_mps": closing if valid else 0.0, "track_closing_speed_mps": closing if valid else 0.0,
                    "relative_heading_rad": 0.02 * math.sin(t / 33.0) if valid else 0.0,
                    "length_m": 0.58 if valid else 0.0, "width_m": 0.31 if valid else 0.0})
    return out


class Race:
    """Laps, pit window 2-9 of 10, wear/grip, and the pit procedure triggered by the driver's request."""
    PHASES = (("pit_entry", 80), ("pit_lane", 60), ("servicing", 40), ("pit_lane", 60), ("pit_exit", 60))

    def __init__(self, compound, lap_ticks, total_laps=10):
        self.compound, self.used, self.lap_ticks, self.total_laps = compound, [compound], lap_ticks, total_laps
        self.wear, self.served, self.requested, self.request_tick, self.served_tick = 0.0, False, None, None, None
        self.phase_index, self.phase_ticks, self.age, self.stops = None, 0, 0.0, 0

    def lap(self, tick):
        return min(self.total_laps, 1 + tick // self.lap_ticks)

    def status(self):
        if self.phase_index is not None:
            return self.PHASES[self.phase_index][0]
        return "requested" if self.requested else "none"

    def observe(self, tick, speed):
        lap = self.lap(tick)
        window = 2 <= lap <= self.total_laps - 1
        grip = max(0.55, 1.0 - 0.45 * max(0.0, self.wear - 0.45))
        if self.status() == "servicing":
            speed = 0.0
        elif self.phase_index is not None:
            speed = min(speed, 2.0)
        situation = {"position": 4, "lap": lap, "total_laps": self.total_laps, "gap_ahead_m": 3.0, "gap_behind_m": 4.0,
                     "grip_fraction": grip, "pit_window_open": window, "pit_status": self.status(),
                     "pit_requested": self.requested is not None, "mandatory_stop_served": self.served,
                     "tyre_compound": self.compound, "tyre_age_laps": round(self.age, 3), "compounds_used": list(self.used),
                     "track_degradation": 1.3, "track_abrasion": 1.0, "pit_compound_requested": self.requested,
                     "two_compound_satisfied": len(set(self.used)) >= 2}
        car_state = {"damage_fraction": 0.0, "tyre_wear": round(self.wear, 4), "track_limit_strikes": 0,
                     "tyre_compound": self.compound}
        return speed, situation, car_state

    def step(self, tick, action):
        lap = self.lap(tick)
        self.wear = min(1.0, self.wear + 0.14 * COMPOUNDS[self.compound]["wear_rate"] / self.lap_ticks)
        self.age += 1.0 / self.lap_ticks
        if (action.get("pit_request") and self.requested is None and self.phase_index is None and self.stops < 2
                and 2 <= lap <= self.total_laps - 1):
            choice = action.get("pit_compound")
            self.requested = choice if choice in COMPOUNDS else "hard"
            self.request_tick = tick
        if self.requested and self.phase_index is None and tick % self.lap_ticks == self.lap_ticks - 300:
            self.phase_index, self.phase_ticks = 0, 0
        if self.phase_index is not None:
            self.phase_ticks += 1
            if self.phase_ticks >= self.PHASES[self.phase_index][1]:
                if self.PHASES[self.phase_index][0] == "servicing":
                    self.compound, self.wear, self.age = self.requested, 0.0, 0.0
                    if self.compound not in self.used:
                        self.used.append(self.compound)
                    self.served, self.stops = True, self.stops + 1
                    self.served_tick = self.served_tick or tick
                    self.requested = None
                self.phase_index += 1
                self.phase_ticks = 0
                if self.phase_index >= len(self.PHASES):
                    self.phase_index = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy-dir", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--ticks", type=int, default=30000)
    ap.add_argument("--period-ms", type=float, default=50.0)
    ap.add_argument("--lap-ticks", type=int, default=3000)
    ap.add_argument("--host-history", action="store_true")
    ap.add_argument("--burners", type=int, default=0)
    ap.add_argument("--races", type=int, default=1, help="back-to-back races in one worker (tick resets to 0)")
    ap.add_argument("--hostile-every", type=int, default=0, help="every K ticks one radar slot carries NaN fields")
    ap.add_argument("--label", default="")
    args = ap.parse_args()
    with np.load(args.frames, allow_pickle=False) as shard:
        frames, speeds = shard["frames"], shard["speeds"]
    shape = list(frames[0].shape)
    encoded = [base64.b64encode(f.tobytes()).decode() for f in frames]
    race_info = {"track_length_m": 1450.0, "total_laps": 10, "track_degradation": 1.3, "track_abrasion": 1.0,
                 "available_compounds": ["soft", "medium", "hard"], "compounds": COMPOUNDS,
                 "pit_window_start_lap": 2, "pit_window_end_lap": 9, "mandatory_pit": True, "mandatory_two_compounds": True}
    tmp = Path(os.environ.get("TMPDIR", "/tmp"))
    worker_path, stage_path = tmp / "ping_soak_worker.py", tmp / f"ping_soak_stages_{os.getpid()}.npy"
    worker_path.write_text(WORKER)
    burners = [subprocess.Popen([sys.executable, "-c", "while True: pass"]) for _ in range(args.burners)]
    proc = subprocess.Popen([sys.executable, "-u", str(worker_path), str(args.policy_dir.resolve()), str(args.weights.resolve()),
                             "1" if args.host_history else "0", str(stage_path)],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    rtt = np.zeros(args.ticks, dtype=np.float64)
    pit_requests = 0
    try:
        wfile, rfile = proc.stdin, proc.stdout
        wfile.write((json.dumps({"race_info": race_info, "ticks": args.ticks}) + "\n").encode()); wfile.flush()
        ready = json.loads(rfile.readline())
        start_tyre = ready["tyre"] if ready["tyre"] in COMPOUNDS else "medium"
        race = Race(start_tyre, args.lap_ticks)
        per_race = args.ticks // max(1, args.races)
        races_done = []
        next_send = time.perf_counter()
        for step in range(args.ticks):
            tick = step % per_race                      # the race tick seen by the driver restarts at 0
            if step and tick == 0:
                races_done.append({"stops": race.stops, "compounds_used": race.used})
                race = Race(start_tyre, args.lap_ticks)
            i = step % len(frames)
            speed, situation, car_state = race.observe(tick, float(speeds[i]))
            opponents = radar(step)
            if args.hostile_every and step % args.hostile_every == 0:
                opponents[step // args.hostile_every % 4].update(longitudinal_m=float("nan"), closing_speed_mps=float("nan"),
                                                                   lateral_m=float("inf"), valid=True)
            req = (json.dumps({"tick": tick, "phase": "race", "speed_mps": speed, "shape": shape, "frame": encoded[i],
                               "opponents": opponents, "situation": situation, "car_state": car_state,
                               "tyre_wear": car_state["tyre_wear"], "has_previous_frame": tick > 0}) + "\n").encode()
            now = time.perf_counter()
            if now < next_send:
                time.sleep(next_send - now)
            t0 = time.perf_counter()
            wfile.write(req); wfile.flush()
            reply = rfile.readline()
            rtt[step] = (time.perf_counter() - t0) * 1e3
            next_send += args.period_ms / 1e3
            action = json.loads(reply)
            if action["tick"] != tick:
                raise SystemExit("out-of-order reply")
            pit_requests += bool(action["pit_request"])
            race.step(tick, action)
        races_done.append({"stops": race.stops, "compounds_used": race.used})
        wfile.write(b'{"stop": true}\n'); wfile.flush()
        proc.wait(timeout=120)
        err = proc.stderr.read().decode()
        lines = [l for l in err.splitlines() if l.startswith("SUMMARY ")]
        worker = json.loads(lines[-1][8:]) if lines else {"error": err[-1500:]}
        stages = np.load(stage_path) if stage_path.exists() else None
    finally:
        for b in burners:
            b.kill()
        if proc.poll() is None:
            proc.kill()
    top = np.argsort(rtt)[::-1][:8]
    outliers = [{"tick": int(t), "rtt_ms": round(float(rtt[t]), 2),
                 "worker_ms": [round(float(x), 2) for x in stages[t]] if stages is not None else None} for t in top]
    print(json.dumps({
        "label": args.label, "policy": args.policy_dir.name, "ticks": args.ticks, "period_ms": args.period_ms,
        "host_history": args.host_history, "burners": args.burners, "races": args.races,
        "hostile_every": args.hostile_every, "worker_startup_s": ready.get("startup_s"),
        "starting_tyre": ready.get("tyre"), "choose_starting_tyre_ms": round(ready.get("tyre_ms", 0.0), 3),
        "rtt_ms": {"p50": round(float(np.percentile(rtt, 50)), 2), "p99": round(float(np.percentile(rtt, 99)), 2),
                   "p99.9": round(float(np.percentile(rtt, 99.9)), 2), "max": round(float(rtt.max()), 2)},
        "over_10ms": int((rtt > 10).sum()), "over_25ms": int((rtt > 25).sum()), "over_50ms": int((rtt > 50).sum()),
        "outliers": outliers,
        "pit": {"requests": pit_requests, "request_tick": race.request_tick, "served_tick": race.served_tick,
                "served": race.served, "stops": race.stops, "compounds_used": race.used, "races": races_done},
        "worker": worker,
    }))


if __name__ == "__main__":
    main()
