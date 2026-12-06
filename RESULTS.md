# Team PING — GP2 (Silverstone) results log

Branch `ping-gp2`. All numbers below were produced on an Apple M2 (CPU only) on 2026-12-05 with
Python 3.12.14, NumPy 2.3.5, gp-sim 0.1.0 (local clone, commit `e91c1b4`) and the pinned garage
dataset (`grand-prix-driving-dataset-expanded`, 40 shards, all SHA-256 hashes verified).

## Deployable checkpoints (weights live outside this repository)

| Model | File | SHA-256 | How it was made |
| --- | --- | --- | --- |
| **rookie-godot** (deployed) | `rookie.weights.npz` (6.9 KB) | `a30550b3…683791d5d` | `tools/train_rookie_godot.py`, Godot `map_reference,recovery,corner,crash_recovery` shards of the **train** split (Spielberg, Spa, Silverstone), mirror augmentation, 34,482 examples |
| track baseline (fallback) | `track.weights.npz` (220 KB) | `68da098c…bfe5ff5e` | `tools/train_track.py` = TRAINING.md "Train for Grand Prix v1", seed 42, 1,536 samples |

Either checkpoint is independently deployable: the stock template `driver.py` (commit `2e364bb`)
loads both, and the PING driver accepts exactly one of them.

## Reproduce

```sh
source /Users/pia/Desktop/cognition/.venv/bin/activate      # Python 3.12 + gp-sim + numpy
DATASET="/Users/pia/Desktop/cognition/grand-prix-driving-dataset-expanded (1)"
python tools/train_rookie_godot.py "$DATASET" ../weights-rookie-godot      # ~40 s
python tools/train_track.py "$DATASET" ../weights-track                   # ~5 s
python tools/eval_offline.py "$DATASET" ../weights-rookie-godot           # held-out Zandvoort
tools/sim_laps.sh "$PWD/../weights-rookie-godot"                          # 4 public circuits
python tools/bench_latency.py "$DATASET" ../weights-rookie-godot --steps 5000
python -m unittest test_ping_driver test_tyre_strategy
```

## Offline accuracy on the held-out Zandvoort test split (600 frames per shard)

| Model | map_reference steer MAE / wrong-turn | recovery steer MAE | corner steer MAE | map_reference speed MAE |
| --- | --- | --- | --- | --- |
| track baseline | 0.111 rad / 12.3 % | 0.079 | 0.065 | 2.45 m/s |
| rookie (local-sim demos) | 0.027 rad / 0.2 % | 0.054 | 0.055 | 0.81 m/s |
| **rookie-godot** | **0.023 rad / 0.0 %** | **0.040** | **0.046** | **0.60 m/s** |

## Public-simulator laps (gp-sim, 160×120 CPU camera — not the official Godot view)

All runs: seed 0, one lap, `track_limit_excursions` = 0 unless stated.

| Driver | Pace | Silverstone | Spielberg | Spa | Zandvoort |
| --- | --- | --- | --- | --- | --- |
| stock template + rookie-godot | — | 105.87 s | 76.46 s | 123.45 s | 79.63 s |
| PING safety layer + rookie-godot | 0.90 | 129.58 s | 93.05 s | 151.79 s | 96.68 s |
| PING safety layer + rookie-godot | 1.00 | 106.04 s | 76.75 s | 123.43 s | 79.63 s |
| PING safety layer + rookie-godot | 1.10 | 88.12 s | 63.22 s | 102.73 s | 66.37 s |
| PING safety layer + rookie-godot | 1.20 | 81.33 s | 58.22 s | 94.87 s | 61.55 s |

Lap time is very sensitive to pace because the Rookie model uses measured speed as an input
(speed feeds back into its own target). Local tracks are ~2 m wide; race 1 uses 12–15 m widths.

## Latency (5,000 ticks, real 320×240 Godot frames, four valid radar cars, situation + car_state)

| Measurement | p50 | p95 | p99 | max |
| --- | --- | --- | --- | --- |
| policy `drive()` | 1.74 ms | 2.13 ms | 2.76 ms | 22.3 ms (single outlier) |
| emulated worker round trip (JSON + base64 decode → drive → JSON) | 3.18 ms | 3.79 ms | 4.34 ms | 11.6 ms |

Import 0.2 s, `load()` + warm-up 0.01 s, first step 2.7 ms. The official worker module is
organizer-only, so the round trip is an emulation of its decode/encode work, not the official number.

## Safety layer (participants/ping_driver.py)

- Steering rate limit 0.15 rad/tick; output clipped to ±0.4 rad; non-finite outputs replaced.
- Cornering cap from commanded curvature: v ≤ sqrt(5.0 m/s² × grip / κ), κ = tan|δ| / 0.33 m.
- Grip scaling sqrt(grip_fraction) (fallback: compound/wear grip model), damage scaling
  (1 − 0.6 × damage, cap 2.5 m/s at ≥ 70 % damage), −4 % pace per track-limit strike (floor 80 %).
- Radar (ego frame: +longitudinal ahead, +lateral left): cars in our path corridor (bent by our
  current curvature) impose a 0.8 m + 0.6 s headway gap, plus a closing-speed term; cars alongside
  block steering toward them and slow us to let them clear. No overtaking logic: we follow.
- Pit: mandatory stop requested from an early planned lap (≤ middle of the window; lap 2 for the
  default 2–9 window), earlier if tyres near the wear cliff, always on a different compound.
- Missing `situation`, `car_state`, `previous_frame` or radar fields fall back to safe defaults;
  no road visible → crawl at 1 m/s with steering unwinding.

## Tests and checks

| Check | Result |
| --- | --- |
| `test_ping_driver` (17 tests: ABI, radar, pit, missing fields, invalid outputs, grip/damage) | pass |
| `test_tyre_strategy` | pass (4) |
| `test_pretrained` | skipped: needs torch/torchvision and Linux NumPy OpenBLAS |
| `test_distillation`, `test_grand_prix`, `test_static_submission` | cannot import: need organizer-only modules (`simulation.grand_prix.client`, `.worker`, `.wire`, `.submissions`, `gpu_challenge.CAMERA_BACKEND`) |
| gp-sim simulator tests | pass (3) |

## Known limitations

- Public sim cannot test multi-car contact, pit stops, tyre wear or the Godot camera; radar and pit
  logic are unit-tested only.
- If a stationary car blocks our path, the following logic stops behind it (no escape manoeuvre).
- `closing_speed_mps` is assumed positive when the gap shrinks; the headway cap does not depend on it.

## Next actions

- Download GP1 practice telemetry (.jsonl.gz) from the portal and check the failure points.
- Run portal practice on Silverstone as soon as submissions open (23:30) and compare.
