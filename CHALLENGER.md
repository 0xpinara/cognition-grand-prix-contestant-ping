# Challenger evaluation interface (Devin 2, `devin/challenger`)

A challenger is compared with the incumbent (A2) on exactly the same tooling, from `integration/a3`.

## What a challenger must provide

1. **Source revision** in the team repo whose `driver.py` exposes the official `Drive`
   (no-arg class with `load(weights_dir)` and `drive(observation) -> Action`, or a callable).
   Keep the PING safety layer: wrap your model as the base model of `participants/ping_driver.Driver`
   (override `_model(observation) -> (steering_rad, target_speed_mps) | None`), so radar, pit, grip and
   fallback behaviour stay identical and only the model changes.
2. **Weights directory** (local path for evaluation; later a Hugging Face model repo + commit for
   submission). Load only files inside it; no downloads, no environment variables.
3. **CPU inference path**: the gate runs on CPU. Policy p99 ≤ 5 ms and max ≤ 25 ms on the gate machine
   (the race deadline is 50 ms for the whole round trip with all cars sharing one H100).
4. Training provenance: data segments and split used (train split only: Spielberg, Spa, Silverstone),
   seed, command, and the commit that produced the weights.

## How it is scored (same commands for every candidate)

```sh
cd /Users/pia/Desktop/cognition/a3-integration && git fetch team
# Offline, official Godot frames, train-split circuits (development metric)
../.venv/bin/python -I tools/eval_driver_offline.py --policy-dir <tree> --weights <dir> \
    --dataset "../grand-prix-driving-dataset-expanded (1)" --split train
# Closed loop, safety scenarios, latency, static check vs the incumbent (release gate)
../.venv/bin/python tools/compare_candidates.py --candidate A2=ping-gp2-a2 \
    --candidate CH=team/devin/challenger@<weights-dir> --tier quick      # then --tier full
```

## Acceptance

- `compare_candidates.py` gate **PASS** against A2 (no lost laps, no new safety failures, latency gate).
- Offline: steering MAE and wrong-turn rate no worse than A2 on every train-split segment, and better on
  the traffic segments (`race_traffic_tyrewear`, `race_grid`) — that is where the incumbent is weakest.
- Only then: one report on the held-out Zandvoort split (`--split test`) for the final decision.
  Never tune on it.
- Lesson already learned: a traffic-trained Rookie variant won offline and crashed in closed loop, so
  offline gains alone are never sufficient.
