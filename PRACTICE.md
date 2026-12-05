# Practice a lap

Run starter-track commands from this repository root.

## Train and test on the starter track

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m participants.train --output toy.weights.json
python -m participants.practice --weights toy.weights.json
```

The runner prints a JSON lap result. A valid result reports `completed`, at least one lap of progress and a simulated lap time. An off-track excursion, invalid steering output or step limit produces `"valid": false`, a reason, no lap time and a nonzero exit code. A checkpoint that cannot be loaded is a command error.

For a single train-and-lap smoke test, run:

```sh
python -m participants.selftest
```

## Public Spielberg practice

The lightweight starter does not vendor the organizer simulator or the public
Spielberg map cache. Follow the full scoring checkout's `SETUP.md`. Run the
following **from the full scoring checkout root**, not from the exported starter.
Set `STARTER` to your exported source and `WEIGHTS` to the separate directory
holding your scoring checkpoint; the paths below are examples.
This command defaults to the same Godot onboard camera used in Grand Prix
v1. Use a real display or `xvfb-run`; pass `--camera-backend numpy` only
for legacy checkpoints trained on the older CPU view.

```sh
PY="$PWD/simulation/f1tenth_gym/.venv/bin/python"
STARTER="$HOME/gp-starter"
WEIGHTS="$HOME/gp-weights"
GODOT_VERSION=4.6.3-stable ./simulation/godot/get_godot.sh
export GODOT_BIN="$PWD/simulation/godot/dl/Godot_v4.6.3-stable_linux.x86_64"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 xvfb-run -a "$PY" -m simulation.grand_prix.time_trial practice \
  --map Spielberg \
  --policy-cwd "$STARTER" \
  --entry-point driver:drive \
  --weights-dir "$WEIGHTS" \
  --telemetry-dir simulation/out/practice-telemetry \
  --out simulation/out/spielberg-practice.json
```

Practice ends at a 130-second simulated cap by default. A clean result may
contain `{"status":"classified","valid_laps":1,"collision":false,"termination_reason":"cutoff"}`:
the cutoff ended the session, but the completed valid lap still counts. A
cutoff with no valid lap is a DNF. The optional telemetry contains speed,
steering, target speed and lap events. Keep the worker's dependencies in the
simulator environment. The toy checkpoint is for the starter track, not Spielberg.

`participants/spielberg_practice.py` is a small convenience wrapper for the same evaluator boundary. It does not change policy or scoring settings and does not submit anything to the competition.

## Adapter boundary

`PracticeSim.reset()` and `observe()` return the starter's `Observation`; `step(steering)` advances the simulation and reports track status, progress in laps and completion. When adapting to the scoring simulator, check the actual camera and speed settings before claiming compatibility. The synthetic teacher and its training data are specific to the placeholder track and should not be treated as an official baseline.
