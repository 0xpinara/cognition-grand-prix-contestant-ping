# Team PING — GP2 handoff (written 2026-12-05 ~22:30 PST)

Audience: Devin (parallel autonomous engineer) and the PING team. Read this first, then
[RESULTS.md](RESULTS.md) for the full result tables.

**GP2 = Silverstone. Submission cutoff: 00:30 PST (confirmed). Portal practice opens before the
cutoff (check the garage). Qualifying and the race follow the cutoff.**

## 0. Updates since this handoff (branch `claude/gp2-next`)

- **Candidate A2** published as branch `ping-gp2-a2`, commit `c0dd54b92a5e7a2137e5c139c1516782ab39e294`
  (A + stopped-car pass never disabled while pitting + always one stop). Verified at the pinned revision
  like A/B (anonymous fetch, HF hash, fresh load from the full HF snapshot, Silverstone lap 78.56 s).
- **Do not use the stock template driver as a fallback**: it never sends `pit_request`, and a car that never
  pits scores zero. Fallbacks are A2 → A → B only (see `DECISION.md`).
- Telemetry analyzer `tools/telemetry_report.py`, experiment harness `tools/exp_harness.py`, synthetic
  circuits `tools/synth_tracks.py`, renderer geometry check `tools/geometry_check.py`; results in RESULTS.md.

## 1. Submission fields (both candidates verified remotely, anonymously)

| Field | Candidate A (recommended) | Candidate B (conservative fallback) |
| --- | --- | --- |
| Policy source repository | `https://github.com/0xpinara/cognition-grand-prix-contestant-ping` | `https://github.com/0xpinara/cognition-grand-prix-contestant-ping` |
| Policy source commit | `499824ac8d98051409f2d47529928a20acfae3ed` (branch `ping-gp2`) | `b6b1af8404269dcdcd42f4f60611fafd47327d7b` (branch `ping-gp2-conservative`) |
| Weights repository | `https://huggingface.co/piax0x/ping-gp2-weights` | `https://huggingface.co/piax0x/ping-gp2-weights` |
| Weights commit | `2cc86791dd823feccd665ccbbd32368c1d5b5215` | `2cc86791dd823feccd665ccbbd32368c1d5b5215` |

- A and B are **frozen**: never add commits to `ping-gp2` or `ping-gp2-conservative`. A and B differ
  only in two defaults: pace 1.3 solo / 1.2 race (A) vs 1.0 / 1.0 (B).
- The weights repo is public, not gated, and holds `rookie.weights.npz` (6,926 bytes, SHA-256
  `a30550b34e346cc39ab75f21d924b172100571290d3481775cbc263683791d5d`) plus HF's `.gitattributes`.
- Verified from scratch: anonymous `git fetch` of each source SHA, anonymous HF download at the
  weights commit (hash matches), local static check, fresh-interpreter load from the full HF snapshot
  with an empty environment, and one gp-sim Silverstone lap per pinned pair.
- `main` (GP1 ResNet-18 driver, `5a433e5`) is untouched.
- Switch A → B before the cutoff only if portal practice shows track-limit strikes or contact.

## 2. Branches

| Branch | Owner | Contents |
| --- | --- | --- |
| `main` | GP1 history | Truncated ResNet-18 driver used in GP1 (black-flagged for contact + track limits). Do not touch. |
| `ping-gp2` | frozen | Candidate A. |
| `ping-gp2-conservative` | frozen | Candidate B (= A + one commit changing pace defaults). |
| `devin/optimization` | **Devin** | A + this HANDOFF.md (docs-only commit). Start here. |
| `claude/gp2-next` | Claude | Same start as `devin/optimization`; Claude's follow-up experiments. |

All branches share the organizer template history (`2e364bb`, Zakee47/cognition-grand-prix-contestant-template).

## 3. What has been implemented (commits on top of the template)

| Commit | Change |
| --- | --- |
| `df20a6a` | Reproducible tooling: `tools/train_track.py` (official baseline), `tools/train_rookie_godot.py`, `tools/eval_offline.py`, `tools/godot_data.py`, `tools/sim_laps.sh`. |
| `06aee09` | `participants/ping_driver.py` (learned model + safety layer), `driver.py` now exposes it as `Drive`, `test_ping_driver.py`, `tools/bench_latency.py`, `tools/sweep_entry.py`. |
| `1c97144` | `RESULTS.md`, `tools/check_static.py` (local submission check), GC freeze after warm-up. |
| `a4e9913` | Pace 1.3 solo / 1.2 race; pit as soon as the window opens; stronger strike penalty. |
| `4520d9c` | Slow pass around a car that has stopped in our path. |
| `499824a` | Exception fallback (still pits) + final RESULTS.md. **= Candidate A.** |
| `b6b1af8` | Pace 1.0/1.0 defaults. **= Candidate B.** |

## 4. Architecture

```
observation (Godot 320×240 RGB, speed, radar, car_state, situation)
  └─ driver.Drive = participants.ping_driver.Driver
       ├─ base model: Rookie geometry policy (participants/rookie_policy.py)
       │    frame ─► cv_planner._centerline: project a ground grid (1–10 m ahead, ±7 m lateral;
       │             camera hfov 100°, pitch 8°, height 0.20 m) into the image, mark grey-road pixels,
       │             trace the road centre per 0.25 m strip
       │    features (26): lateral offsets at 1.0–2.0 m (5), slopes of the centre line at 1–10 m (9),
       │             heading changes (8), visible road distance, speed, lookahead lateral offset,
       │             pure-pursuit curvature
       │    model: quadratic basis (1 + 26 + 351 = 378 terms) × 2 outputs, ridge closed form;
       │             mirror-symmetrised (steer odd, speed even); steer clip ±0.4 rad, speed 1.0–5.4 m/s
       │    no road visible ─► crawl 1 m/s, steering unwinds
       └─ safety layer (SafetyConfig in ping_driver.py)
            steering rate limit 0.15 rad/tick ─► radar (follow gap, no squeeze alongside, stuck pass)
            ─► speed = model × pace(phase, strikes) × sqrt(grip) × damage factor
            ─► min(cornering cap sqrt(5.0·grip/κ), radar limit) ─► clip ─► pit decision ─► Action
```

**Inputs used** (all optional fields may be missing): `frame` (uint8 H×W×3, any size; 240×320 in
races), `speed_mps`, `phase` (`"race"` selects race pace), `opponents` (four slots; uses `valid`,
`longitudinal_m` (+ahead), `lateral_m` (+left, same sign as +steering), `closing_speed_mps` (+closing),
`length_m`, `width_m`), `car_state` (`damage_fraction`, `tyre_wear`, `track_limit_strikes`,
`tyre_compound`), `situation` (`grip_fraction`, `pit_window_open`, `mandatory_stop_served`,
`compounds_used`, `two_compound_satisfied`, `lap`, `total_laps`, `track_degradation`, `tyre_compound`),
`tyre_wear`. `previous_frame` is not used. `choose_starting_tyre(race_info)` uses the template strategy.

**Outputs**: `Action(steering_rad ∈ [-0.4, 0.4], target_speed_mps ∈ [0, 6.8], pit_request, pit_compound)`.
Pit: requested from the first lap of the pit window (earlier if tyres near the wear cliff), held on one
compound different from the current one until `mandatory_stop_served` and two compounds are recorded.
Organizer rules: a car that never pits scores zero; five track-limit or collision strikes = black flag.

## 5. Training configuration, data and checkpoints

Dataset (private, never commit or mirror): garage release `grand-prix-driving-dataset-expanded`,
40 shards, 67,843 Godot/NumPy frames, SHA-256 of every shard verified against `manifest.json`.
Local path: `/Users/pia/Desktop/cognition/grand-prix-driving-dataset-expanded (1)/` (`manifest.json`,
`shards/*.npz`; arrays `frames` uint8 N×240×320×3, `speeds` m/s, `actions` [steer rad, target m/s]).
Split: train = Spielberg, Spa, Silverstone (30 shards); test = Zandvoort (10 shards, held out).

| Checkpoint (local, outside git) | SHA-256 | Recipe | Status |
| --- | --- | --- | --- |
| `cognition/weights-rookie-godot/rookie.weights.npz` | `a30550b3…683791d5d` | `tools/train_rookie_godot.py` defaults: Godot `map_reference,recovery,corner,crash_recovery` train shards, all frames, mirror augmentation, 34,482 examples, ~40 s CPU, deterministic | **deployed (A, B)** |
| `cognition/weights-track/track.weights.npz` | `68da098c…bfe5ff5e` | `tools/train_track.py` (TRAINING.md recipe), seed 42, 256 frames per shard, 1,536 samples | official baseline, fallback |
| `cognition/weights/rookie.weights.npz` | `0f257c83…bafc5b2` | gp-sim teacher demos (`python -m participants.rookie demos/train`, Spielberg + Spa) — needs no dataset | superseded |
| `cognition/weights-rookie-godot-race/rookie.weights.npz` | `fafc8e60…cbf4a45f` | + `race_godot,race_grid,race_traffic_tyrewear` | **rejected**: crashes in closed loop |

Running training jobs: **none** (every training run takes under a minute on CPU and has finished).

## 6. Results (details in RESULTS.md)

- Held-out Zandvoort steering MAE on reference laps: rookie-godot 0.023 rad (0 % wrong-turn) vs
  official track baseline 0.111 rad (12 % wrong-turn).
- gp-sim: 52/52 PING + rookie-godot laps valid across 4 circuits, pace 0.9–1.5, seeds 0–4; candidate A
  Silverstone 78.3 s (local 2 m wide tracks; race 1 uses 12–15 m).
- Latency (5k ticks, real 320×240 frames, 4 radar cars): policy p50 1.65 / p99 2.44 / max 18.9 ms;
  emulated worker round trip p99 3.67 / max 4.06 ms. Startup 0.07–0.3 s.
- Offline gains do not imply closed-loop gains: the traffic-trained variant won offline and crashed.

## 7. Reproducible commands

```sh
python3.12 -m venv .venv && . .venv/bin/activate          # Python 3.10–3.13 (3.12 = official)
pip install -r requirements.txt git+https://github.com/Zakee47/cognition-grand-prix-sim.git
export DATASET=/path/to/grand-prix-driving-dataset-expanded   # from the team garage
python tools/train_rookie_godot.py "$DATASET" ../weights-rookie-godot
python tools/eval_offline.py "$DATASET" ../weights-rookie-godot             # held-out Zandvoort
SEED=0 tools/sim_laps.sh "$PWD/../weights-rookie-godot"                      # 4 circuits, parallel
tools/sim_laps.sh "$PWD/../weights-rookie-godot" tools.sweep_entry:Pace120   # pace variants
python tools/bench_latency.py "$DATASET" ../weights-rookie-godot --steps 5000  # idle machine only
python tools/check_static.py ../weights-rookie-godot
python -m unittest test_ping_driver test_tyre_strategy
# No dataset? Make a working checkpoint from the public simulator instead:
MAPS="$(gp-sim tracks --path)"; mkdir -p ../weights
python -m participants.rookie demos --map Spielberg --map-dir "$MAPS" --seed 0 --output ../Spielberg.npz
python -m participants.rookie demos --map Spa --map-dir "$MAPS" --seed 1 --output ../Spa.npz
python -m participants.rookie train --demos ../Spielberg.npz --demos ../Spa.npz --output ../weights/rookie.weights.npz
```

## 8. Known issues and limitations

- gp-sim has no opponents, pit stops, tyre wear or Godot camera: radar, pit and grip logic are only
  unit-tested. Portal practice is the only official validation.
- Organizer-only modules (`simulation.grand_prix.client`, `.worker`, `.wire`, `.submissions`) are
  missing, so `participants/check_submission.py`, `test_grand_prix`, `test_static_submission` and
  `test_distillation` cannot run; `test_pretrained` skips (needs torch + Linux NumPy).
- Undocumented semantics: sign of `closing_speed_mps` (assumed + = closing; the headway cap does not
  depend on it), `pit_status` values, whether sending `pit_request=False` cancels a queued stop.
- Latency was measured on macOS/M2; the official worker is Linux + H100 host CPU.
- GP1 telemetry has not been analysed yet.

## 9. Remaining tasks

1. (Team) Submit A when practice opens; run Silverstone practice; download telemetry; fall back to B
   if strikes or contact appear. Cutoff 00:30 PST.
2. (Claude, `claude/gp2-next`) Safety-parameter and model experiments; nothing reaches A/B.
3. (Devin, `devin/optimization`) The independent tasks below.

## 10. Tasks Devin can do independently (no interference)

Rules: work only on `devin/optimization` or `devin/*`; never push to `main`, `ping-gp2`,
`ping-gp2-conservative` or `claude/*`; prefer **new files** (`tools/devin_*.py`,
`participants/devin_*.py`, `test_devin_*.py`); propose changes to `participants/ping_driver.py` or
`SafetyConfig` defaults only as a pull request into `devin/optimization` with evidence. Never commit
the dataset, weights or credentials. Gate every proposal on: unit tests + `tools/check_static.py`
pass; valid gp-sim laps on all four circuits for seeds 0–2; no regression on held-out Zandvoort;
policy p99 < 5 ms.

1. **Multi-car safety harness** (highest value): the vendored F1TENTH env supports several agents.
   Build `tools/devin_multicar.py` that runs `driver:Drive` with 1–3 scripted opponents (slower
   centre-line followers, a stopped car, a car alongside), builds `OpponentReading`s in the documented
   ego frame, and counts contacts and track-limit strikes. This validates the radar logic that gp-sim
   cannot.
2. **GP1/GP2 telemetry analysis**: when the team shares portal `.jsonl.gz` traces, summarise strikes,
   contacts, pit events, speeds and latency per lap, and map failures to driver behaviour.
3. **Safety-parameter sweeps**: new entry points in a new file (not `tools/sweep_entry.py`) varying
   `lateral_accel_mps2`, `steer_rate_rad`, `headway_s`, `race_pace`; report lap time vs validity.
4. **Linux latency check**: run `tools/bench_latency.py` on Linux x86 with Python 3.12 and confirm the
   OpenBLAS thread cap (`pretrained_policy._limit_blas_threads`) works there.
5. **Model exploration** (needs the garage dataset and your own compute): a small CNN or richer
   geometry features exported to NumPy inference as a new checkpoint format; it must beat
   rookie-godot offline **and** in closed loop before it is proposed.
6. **Test hardening**: extra unit tests for edge cases (radar slots reordering, NaN fields, pit
   sequences) in `test_devin_*.py`.
