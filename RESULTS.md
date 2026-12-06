# Team PING — GP2 (Silverstone) results log

Branch `ping-gp2`. All numbers were produced on an Apple M2 (CPU only) on 2026-12-05 with
Python 3.12.14, NumPy 2.3.5, gp-sim 0.1.0 (local clone, commit `e91c1b4`) and the pinned garage
dataset (`grand-prix-driving-dataset-expanded`, 40 shards, all SHA-256 hashes verified).

## What to submit

| Option | Source | Weights repo contents | When to use |
| --- | --- | --- | --- |
| **A (recommended)** | `ping-gp2` HEAD: PING driver, pace 1.3 solo / 1.2 race | `rookie.weights.npz` (rookie-godot) | default |
| B (conservative) | `ping-gp2-conservative` HEAD: same driver, pace 1.0 / 1.0 | `rookie.weights.npz` (rookie-godot) | if practice shows track-limit strikes or contact |
| C (fallback baseline) | template commit `2e364bb` (stock driver, no safety layer) | `rookie.weights.npz` (rookie-godot) | only if the PING driver fails preflight |

The weights repository must contain **only** `rookie.weights.npz`
(SHA-256 `a30550b34e346cc39ab75f21d924b172100571290d3481775cbc263683791d5d`, 6.9 KB).
The official track baseline (`track.weights.npz`, SHA-256 `68da098c…bfe5ff5e`) also loads in A/B/C
but drives worse (see offline table).

## Reproduce

```sh
source /Users/pia/Desktop/cognition/.venv/bin/activate      # Python 3.12 + gp-sim + numpy
DATASET="/Users/pia/Desktop/cognition/grand-prix-driving-dataset-expanded (1)"
python tools/train_rookie_godot.py "$DATASET" ../weights-rookie-godot      # ~40 s, deterministic
python tools/train_track.py "$DATASET" ../weights-track                   # ~5 s, seed 42
python tools/eval_offline.py "$DATASET" ../weights-rookie-godot           # held-out Zandvoort
SEED=0 tools/sim_laps.sh "$PWD/../weights-rookie-godot"                    # four public circuits
tools/sim_laps.sh "$PWD/../weights-rookie-godot" tools.sweep_entry:Pace120 # pace variants
python tools/bench_latency.py "$DATASET" ../weights-rookie-godot --steps 5000
python tools/check_static.py ../weights-rookie-godot                      # local submission check
python -m unittest test_ping_driver test_tyre_strategy
```

## Models

| Model | Training data (train split only: Spielberg, Spa, Silverstone) | Status |
| --- | --- | --- |
| **rookie-godot** | Godot `map_reference, recovery, corner, crash_recovery`; road-geometry features from `cv_planner`; quadratic ridge fit; mirror augmentation; 34,482 examples | **deployed** |
| rookie-godot-race | as above + `race_godot, race_grid, race_traffic_tyrewear`; 62,754 examples | **rejected**: better offline in traffic but crashes in closed loop |
| track baseline | TRAINING.md recipe: pooled RGB MLP, Godot `map_reference, recovery`, 1,536 samples | fallback only |
| rookie (local-sim demos) | gp-sim teacher demos, Spielberg + Spa | superseded |

## Offline accuracy on the held-out Zandvoort test split (steer MAE in rad, 600 frames per shard)

| Shard | track baseline | rookie (local demos) | **rookie-godot** | rookie-godot-race |
| --- | --- | --- | --- | --- |
| map_reference (wrong-turn rate) | 0.111 (12.3 %) | 0.027 (0.2 %) | **0.023 (0.0 %)** | 0.037 (0.7 %) |
| recovery | 0.079 | 0.054 | **0.040** | 0.059 |
| corner | 0.065 | 0.055 | **0.046** | 0.050 |
| crash_recovery | — | — | 0.036 | 0.030 |
| race_godot (traffic) | — | — | 0.085 | 0.037 |
| race_grid (traffic) | — | — | 0.083 | 0.042 |
| race_traffic_tyrewear | — | — | 0.125 | 0.082 |
| map_reference speed MAE (m/s) | 2.45 | 0.81 | 0.60 | 0.58 |

Traffic shards are labelled by the race teacher (racing line, overtakes), so part of that error is
label mismatch rather than perception.

## Public-simulator laps (gp-sim, 160×120 CPU camera — not the official Godot view)

Valid lap = completed, 0 track-limit excursions. Local tracks are ~2 m wide; race 1 uses 12–15 m.

| Driver + weights | Pace | Seeds | Silverstone | Spielberg | Spa | Zandvoort |
| --- | --- | --- | --- | --- | --- | --- |
| stock template + rookie-godot | — | 0 | 105.87 s | 76.46 s | 123.45 s | 79.63 s |
| PING + rookie-godot | 0.9 | 0 | 129.58 s | 93.05 s | 151.79 s | 96.68 s |
| PING + rookie-godot | 1.0 | 0 | 106.04 s | 76.75 s | 123.43 s | 79.63 s |
| PING + rookie-godot | 1.1 | 0 | 88.12 s | 63.22 s | 102.73 s | 66.37 s |
| PING + rookie-godot (race pace) | 1.2 | 0, 1, 2 | 81.04–81.33 s | 58.06–58.27 s | 94.73–94.87 s | 61.43–61.55 s |
| **PING + rookie-godot (solo default)** | **1.3** | **0–4** | **78.27–78.56 s** | **55.74–56.00 s** | **90.83–91.23 s** | **59.56–59.82 s** |
| PING + rookie-godot | 1.4 | 0 | 77.95 s | 55.75 s | 90.79 s | 59.45 s |
| PING + rookie-godot | 1.5 | 0 | 78.20 s | 55.76 s | 90.77 s | 59.43 s |
| PING + rookie-godot-race | 1.2 | 0 | collision | collision | collision | 61.68 s |
| PING + rookie-godot-race | 1.3 | 0 | 77.65 s | collision | collision | 59.92 s |

52 of 52 PING + rookie-godot laps were valid. Lap time is very sensitive to pace because the model
uses measured speed as an input; beyond 1.3 the cornering cap (5 m/s² at full grip) dominates.

## Latency (5,000 ticks, real 320×240 Godot frames, four valid radar cars, situation + car_state)

| Measurement | p50 | p95 | p99 | max |
| --- | --- | --- | --- | --- |
| policy `drive()` | 1.65 ms | 2.03 ms | 2.44 ms | 18.9 ms (single outlier) |
| emulated worker round trip (JSON + base64 decode → drive → JSON) | 3.13 ms | 3.52 ms | 3.67 ms | 4.06 ms |

Import 0.03–0.2 s, `load()` + warm-up 0.01 s, first step 2.7 ms; fresh interpreter with an empty
environment starts and drives in 0.31 s. The official worker module is organizer-only, so the round
trip emulates its decode/encode work; it is not the official number. A run sharing the CPU with 12
simulator processes measured p99 60 ms, so keep the machine idle when measuring.

## Driver (participants/ping_driver.py, exposed as `driver:Drive`)

- Base model: Rookie quadratic policy on camera road geometry + measured speed.
- Pace: ×1.3 on the model's target speed in solo phases (practice, preflight, official), ×1.2 when
  `observation.phase == "race"`; −6 % per track-limit strike (floor 0.8).
- Steering rate limit 0.15 rad/tick; output clipped to ±0.4 rad; non-finite outputs replaced.
- Cornering cap from commanded curvature: v ≤ sqrt(5.0 m/s² × grip / κ), κ = tan|δ| / 0.33 m.
- Grip scaling sqrt(grip_fraction) (fallback: compound/wear model), damage scaling
  (1 − 0.6 × damage, cap 2.5 m/s at ≥ 70 % damage).
- Radar (ego frame: +longitudinal ahead, +lateral left, matching positive-left steering): cars in
  our path corridor (bent by current curvature) impose a 0.8 m + 0.6 s headway gap plus a
  closing-speed term; cars alongside block steering toward them and slow us so they can clear.
  No overtaking logic: we follow. A car stopped in our path for 6 s is passed at ≤ 1 m/s.
- Pit: mandatory stop requested from the first lap of the pit window (earlier if tyres are near the
  wear cliff), held on one compound that differs from the current one until served.
- Missing `situation`, `car_state`, `previous_frame` or radar fields fall back to safe defaults;
  no road visible → crawl with steering unwinding; any exception in the safety layer falls back
  to the clipped model action and still evaluates the pit stop.

## Tests and checks

| Check | Result |
| --- | --- |
| `test_ping_driver` (22 tests: ABI, radar, alongside, stuck pass, pit, missing fields, invalid outputs, grip/damage/strikes, phase pace, error fallback) | pass |
| `test_tyre_strategy` | pass (4) |
| `tools/check_static.py` (Drive exposed, import closure = numpy + `simulation.grand_prix.policy`, no weights/data in source, size limits, one checkpoint, fresh-interpreter load) | pass |
| `test_pretrained` | skipped: needs torch/torchvision and Linux NumPy OpenBLAS |
| `participants/check_submission.py`, `test_static_submission` | unavailable: need organizer-only `simulation.grand_prix.submissions` |
| `test_distillation`, `test_grand_prix` | unavailable: need organizer-only `simulation.grand_prix.client`, `.worker`, `.wire`, `gpu_challenge.CAMERA_BACKEND` |
| gp-sim simulator tests | pass (3) |

## Known limitations

- The public sim cannot test multi-car contact, pit stops, tyre wear or the Godot camera; radar and
  pit logic are unit-tested only. Validate in portal practice.
- `closing_speed_mps` is assumed positive when the gap shrinks; the headway cap does not depend on it.
- `pit_status` values are undocumented; the request is held until `mandatory_stop_served` and two
  compounds are recorded.
- GP1 telemetry was not available for this pass.

## Next actions

1. As soon as submissions open (23:30), submit option A and run portal practice on Silverstone.
2. Download the practice telemetry (.jsonl.gz); check strikes, contact, pit events and latency.
3. If strikes or contact appear, switch the source pin to option B before midnight.

## Investigations on `claude/gp2-next` (after candidates A/B were frozen)

### Camera robustness (gp-sim, pace 1.3, seed 0; `tools/perturb_entry.py`)

| Perturbation | Silverstone | Spa |
| --- | --- | --- |
| none (candidate A) | 78.56 s | 91.16 s |
| darker ×0.65 | 79.09 s | 91.55 s |
| brighter ×1.35 + 10 | 77.52 s | 90.63 s |
| warm cast (+18 R, −14 B) | 78.58 s | 91.14 s |
| cool cast (−14 R, +20 B) | 78.34 s | 91.24 s |
| Gaussian noise σ = 10 | 79.01 s | 91.57 s |
| contrast ×0.6 | 79.09 s | 91.59 s |
| painted car 4.0 m ahead, centred | 78.11 s | 91.12 s |
| painted car 2.5 m ahead, centred | 78.50 s | 91.10 s |
| painted car 2.5 m ahead, 0.5 m left | 78.25 s | 91.66 s |
| painted car 1.5 m ahead, centred (every frame) | 132.53 s | 117.19 s |

All 22 laps valid with 0 excursions. A car close in front shortens the traced road, so the model
slows down — the intended behaviour; the radar gap logic is separate.

### Teacher grip use on the official tracks (map_reference teacher frames, a_lat = v²·κ)

| Track | straight v | bend v / a_lat p50, p95 | tight v / a_lat p50, p95 |
| --- | --- | --- | --- |
| Silverstone | 5.39 | 5.08 / 0.89, 2.01 | 3.72 / 2.47, 3.45 |
| Spa | 5.40 | 5.24 / 0.89, 2.04 | 3.72 / 2.50, 3.73 |
| Spielberg | 5.35 | 5.00 / 0.79, 2.02 | 3.56 / 2.58, 3.90 |
| Zandvoort | 5.28 | 4.89 / 0.84, 2.06 | 3.45 / 2.54, 4.95 |

Candidate A's 1.3 pace with the 5 m/s² cornering cap allows roughly twice the teacher's median
tight-corner lateral acceleration (still about half of the F1TENTH friction limit, μ ≈ 1.05) and 6.8
vs 5.4 m/s on straights. Candidate B stays at the teacher's speeds. Watch practice telemetry for
track-limit strikes before choosing A.

### Candidate A2 = A + two edge-case fixes (this branch)

1. The stopped-car pass was disabled while a pit request was active (from the first lap of the
   window until the stop is served), so a stopped car before the pit entry could hold us forever.
   Now the pass waits 18 s instead of 6 s while pitting, but is never disabled.
2. The pit stop depended on `race_info["mandatory_pit"]`. Organizer rule: a car that never pits
   scores zero, so one stop on a new compound is now always made; the stop counts as done once
   `mandatory_stop_served`, two compounds used, or our own compound change confirms it (no repeat
   stops).

29 unit tests pass (3 new), static check passes, gp-sim seed 0 laps identical to A (Silverstone
78.56 s, Spielberg 56.00 s, Spa 91.16 s, Zandvoort 59.80 s). Weights unchanged.

## Speed experiments (`tools/exp_harness.py`, `tools/exp_variants.py`) — all compared to the frozen incumbent

Incumbent = candidate A/A2 driver logic (pace 1.3, reactive cornering cap 5 m/s², top speed 6.8 m/s).
Planner variants keep the learned steering and take speed from a physics plan on the traced road:
multi-horizon curvature (~1 m spacing to the visible end), a_lat × grip corner limits, braking
anticipation sqrt(v_c² + 2·b·d), and a speed target for the point where the road leaves the view.

| Variant (public circuits, seed 0) | Valid | Mean lap | Δ vs incumbent (paired) | Steer flips/s |
| --- | --- | --- | --- | --- |
| Incumbent | 4/4 | 71.38 s | — | 7.77 |
| Plan42 (= cv_planner settings: a 4.2, b 3.4, end 1.6) | 4/4 | 97.49 s | +26.12 s | 6.79 |
| Plan50 (a 5.0, b 4.0) | 4/4 | 87.65 s | +16.27 s | 6.86 |
| Plan60 (a 6.0, b 4.5) | 4/4 | 80.19 s | +8.81 s | 6.92 |
| Plan70 (a 7.0, b 5.0) | 4/4 | 76.93 s | +5.55 s | 7.15 |
| Hyb15_50 / Hyb15_60 (min(model×1.5, plan)) | 4/4 | 87.79 / 80.14 s | +16.41 / +8.76 s | 6.75 / 7.05 |
| SmoothSteer (rate limit 0.08 rad/tick) | 4/4 | 71.36 s | −0.02 s | 7.62 |
| Boost60 / Boost80 (max(model×1.3, plan), same 5 m/s² cap), 13 circuits | 13/13 | 68.93 / 68.88 s | −0.06 / −0.11 s | 7.67 / 7.66 |

Verdict: **rejected, keep the incumbent.** Planner speed is slower everywhere: the traced road
usually leaves the view before 10 m in corners, so the plan brakes for unseen road, and the near-field
curvature it relies on is noisy (see below). Boosting only where the view is clear stays inside the
same cornering cap and top speed, so it gains 0.1 % — within seed noise. Further speed must come from
raising the cap or top speed, which needs official telemetry first (A already runs ~2× the teacher's
tight-corner lateral acceleration). Steering rate limiting does not change oscillation materially.

## Generalization

### Geometry extraction on official vs public-sim frames (`tools/geometry_check.py`, Silverstone, train split)

| Source | Road found | Median visible road: straight / bend / tight | Full 10 m view: straight / bend / tight | Traced vs true curvature corr. |
| --- | --- | --- | --- | --- |
| Godot 320×240 (official renderer) | 100 % | 10.0 / 7.0 / 5.5 m | 52 / 22 / 16 % | 0.46 |
| public sim 320×240 | 100 % | 10.0 / 9.5 / 7.0 m | 69 / 32 / 25 % | 0.07 |
| public sim 160×120 (gp-sim default) | 100 % | 9.75 / 9.5 / 5.5 m | 50 / 13 / 14 % | 0.16 |

Road detection transfers fully, but in Godot bends the traced road ends earlier (7.0 vs 9.5 m). The
model's speed depends on visible distance, so it will be **more cautious in official bends than in
local tests** — local lap times overstate official pace. Near-field traced curvature is a weak signal
on both renderers, which is why geometry speed planners underperform.

### Unfamiliar circuits, widths and recovery (incumbent driver, rookie-godot weights)

| Test | Valid |
| --- | --- |
| 4 public circuits driven in reverse (corner order and braking zones swapped) | 4/4 (Silverstone 78.21, Spa 91.22, Spielberg 55.88, Zandvoort 53.66 s) |
| 5 synthetic circuits: wide 2.6 m, narrow 1.45 m, varying 1.4–2.6 m, twisty, chicane (curvature p99 0.38/m) | 5/5 (57.3–90.3 s) |
| Off-centre, angled starts (±0.45 m lateral, ∓0.25 rad yaw) on all 4 public circuits | 16/16 (lap times within 1.3 s of centred starts) |
| Camera perturbations and painted cars in view (above) | 22/22 |

None of these circuits or poses were used for training or tuning; the held-out Zandvoort data were not
used for any of these decisions.

## Official-practice tooling

- `tools/telemetry_report.py`: schema-agnostic analyzer (strikes, contact, steering instability, corner
  speed, stalls, latency outliers, tyres/damage, pit requests and completed stops, retirement causes,
  `--schema`, `--json`, `--strict`); 7 tests in `test_telemetry_report.py`.
- `DECISION.md`: time-boxed procedure for choosing A2 / A / B from practice results. Never fall back to the
  stock template driver: it never sends `pit_request`, and a car that never pits scores zero.

## Official Godot dataset: difficult scenarios (train split only; `tools/dataset_scenarios.py`)

Deployed rookie-godot model vs the reference labels; ≤ 800 frames per group, seed 0.

| Group | Road found | Road ends < 5 m | Visible road | Steer MAE | Wrong-turn | Speed bias |
| --- | --- | --- | --- | --- | --- | --- |
| clean straights (baseline) | 0.98 | 0.09 | 10.0 m | 0.006 | 0.0 % | −0.26 |
| tight corners | 1.00 | 0.48 | 5.5 m | 0.019 | 0.1 % | +0.01 |
| race starts (first 3 s) | 1.00 | 0.66 | 4.5 m | 0.139 | 6.1 % | −0.56 |
| traffic (car ahead) | 1.00 | 0.60 | 4.5 m | 0.083 | 1.0 % | −0.39 |
| tyre wear ≥ 0.6 | 1.00 | 0.77 | 4.5 m | 0.126 | 3.8 % | −0.50 |
| recovery | 0.93 | 0.40 | 5.5 m | 0.022 | 0.1 % | −0.13 |
| crash recovery | 1.00 | 0.11 | 5.5 m | 0.013 | 0.3 % | +0.77 |
| pit-request frames | 1.00 | 0.57 | 4.5 m | 0.100 | 1.6 % | −0.47 |

Race/traffic labels come from the race teacher (racing line), so part of that error is label mismatch;
wrong-turn rates are the more reliable signal. Risks: race starts are the weakest perception case
(radar gap keeping must carry safety there); traffic halves the visible road; the model is ~0.8 m/s
faster than the teacher's 3.2 m/s crash-recovery cap; the crawl fallback triggers in 7 % of recovery
frames. The model is slower than the teacher in traffic and on worn tyres (the safe direction).

## Final GP2 validation — A3b (primary) and A3bC (conservative), Dec 5–6 2026

A3b = Devin audit fixes (184278f) on A2 + A2 pit/stuck-pass guarantees + sign-agnostic `track_gap_m`
filter + unknown `pit_status` never assumed safe (18 s wait; pit-lane states never pass). A3bC = A3b at
pace 1.0. Weights for both: `piax0x/ping-gp2-weights@2cc86791dd823feccd665ccbbd32368c1d5b5215`.

| Requirement | Evidence | A3b | A3bC |
| --- | --- | --- | --- |
| Unit tests | `test_ping_driver`, `test_devin_audit`, `test_tyre_strategy`, `test_telemetry_report` | 56/56 | 56/56 (pace-independent) |
| Linux x86 latency (Modal 2 vCPU, 5,000 ticks, real 320×240 frames, 4 radar cars) | `modal run tools/modal_latency.py` | policy p99 1.60 ms, max 3.10 ms; round trip p99 4.01, max 6.31 ms | p99 1.89 ms, max 16.07 ms; round trip max 6.98 ms |
| Radar sign conventions (closing ±, track_gap +/−/abs/0) | `tools/radar_sign_check.py` | 0 collisions in all 30 runs (min gap 0.32–1.91 m) | (same logic) |
| Pit compliance | `tools/pit_compliance_check.py` | one stop on a new compound in mandatory, lagging-flag and race_info-optional sequences; one cliff-emergency second stop when the new set is past the cliff; never outside the window | same |
| Anonymous source + weights | `tools/verify_pinned.sh` | VERIFIED (Silverstone 78.56 s, 0 excursions) | VERIFIED (Silverstone 106.04 s, 0 excursions) |
| Multi-car stress (Devin's 12 scenarios) | `tools/devin_multicar.py` | 12/12 PASS (0 collisions, 0 excursions, 0 exceptions); stopped car while pitting: pass completes (45 s run: 114.9 m, held 18.2 s vs DEVIN 180.8 m / 6.2 s) — a ~12 s delay, no deadlock | 12/12 PASS (0 collisions, 0 excursions) |
| Four-circuit + quick robustness gate | `tools/compare_candidates.py --tier quick` | PASS 8/8, lap times identical to A3/A2/DEVIN (Silverstone 78.56, Spielberg 56.00, Spa 91.16, Zandvoort 59.80, SilverstoneRev 78.21, SynthChicane 90.28, off-centre 78.39, painted car 78.50 s); battery collisions: close 3 m cut-in (−0.16 m), car drifting in from alongside (shared with DEVIN) | PASS 8/8 (Silverstone 106.04, Spielberg 76.75, Spa 123.43, Zandvoort 79.63 s); 0 battery collisions |
| Novel circuits, off-centre starts, camera perturbations | `tools/compare_candidates.py --tier robust` (A3; A3b drives identically in solo laps) | 17/17 valid: 9 novel circuits (reversed public + synthetic), 4 off-centre starts, 4 camera perturbations (negative-offset starts rerun directly after a runner fix: A3b 78.52/91.22 s, A3bC 105.98/123.73 s) | — |

Comparison with Devin's candidate on the same checks: DEVIN collides in 4 of 5 braking scenarios if
`track_gap_m` uses the opposite sign, makes repeated stops when served flags lag (stops on laps 2, 4, 6,
8), and never pits early when race_info marks the stop optional. A2 lacks the audit fixes (malformed
radar slot → collision; slower tracer).

## Final candidate A4 (supersedes A3b) — Dec 6 2026, ~00:10 PST

Devin's `devin/audit-next` (`49a618d`) found a real A3/A3b bug: a single-tick compound flicker marked
the stop as done, so the mandatory stop could be skipped (`tools/pit_compliance_check.py`: A3b's stop
slipped to lap 6, triggered only by tyre wear). audit-next fixes it (5-tick or fresh-tyre confirmation)
and adds radar-guided occlusion recovery and road-bounded passing, but again depends on
`race_info["mandatory_pit"]` and treats unknown `pit_status` as on-track. **A4 = audit-next + always one
stop + cautious unknown `pit_status` (18 s; window states such as "open" count as on-track)**; A4C = A4 at
pace 1.0.

| Requirement | A4 | A4C |
| --- | --- | --- |
| Unit tests (Devin 45 + 5 new) | 50/50 | 50/50 |
| Perception without cars vs previous tracer | identical (0 mismatches on 2,100 Godot/perturbed frames) | same |
| Linux x86 latency (Modal) | policy p99 1.15 ms, max 4.94 ms; round trip max 4.4 ms | p99 1.84, max 7.19 ms |
| Radar sign conventions | 0 collisions in 30 runs (min gap 0.32 m) | same logic |
| Pit compliance | one stop in mandatory, race_info optional, no race_info, contradictory race_info, compound flicker, lagging flags with fresh tyres; never outside the window | same |
| Anonymous source + weights | VERIFIED (Silverstone 78.56 s) | VERIFIED (106.04 s) |
| Multi-car stress (Devin's harness) | 12/12 PASS (0 collisions, 0 excursions, 0 exceptions); stopped car while pitting recovered in 3.0 s (74.1 m) | — |
| Quick gate (4 circuits + reverse + chicane + off-centre + painted car) | PASS 8/8, identical to audit-next (Silverstone 78.56, Spielberg 56.00, Spa 91.16, Zandvoort 59.80, SilverstoneRev 78.21, SynthChicane 90.28, off-centre 78.39, painted car 78.50 s); battery: close 3 m cut-in and alongside drift-in remain (shared) | PASS 8/8 (Silverstone 106.04, Spielberg 76.75, Spa 123.43, Zandvoort 79.63 s); 0 battery collisions |
| Robust tier (9 novel circuits, 4 off-centre starts, 4 camera perturbations) | PASS 17/17 (reversed public circuits, 5 synthetic circuits, ±0.45 m off-centre starts on Silverstone and Spa, dark/warm/noise/painted-car camera) | — |
