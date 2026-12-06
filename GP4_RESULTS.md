# GP4 (Zandvoort) and hidden rounds GP5/GP6 — results log, branch `claude/gp4-performance`

Baseline: frozen GP3 primary `2ef7cae1ef7a798082aafcbcc1f68d82a6c6bc15` (G2N + race-length hardening).
Every GP4 feature is a `SafetyConfig` flag whose default reproduces the GP3 primary exactly (42/42
bit-identical action streams vs the frozen tree in Devin's GP3 and GP4 multi-car suites, same machine).
Candidate branches differ only in `SafetyConfig` defaults. GP3 branches are untouched.

## Evaluation methodology (updated for the official rules)

Official rules used (public tutorial / template docs, Dec 6): 50 ms action deadline in the race and
100 ms in practice and qualifying, measured on the full request/reply; a qualifying track-limit breach
invalidates the lap; three race breaches incur a penalty; a DNF or a missed mandatory stop scores 0;
F1 points by finishing position. No public text describes new contact penalties, so contact of any
kind (car or wall) counts as a failure.

| Rule | How it is scored here |
| --- | --- |
| Qualifying breach invalidates the lap | a solo lap with any wheel outside the track is invalid (gp-sim `track_limits`); a lap counts only if it is completed with 0 excursions |
| 3 race breaches = penalty | race-phase laps count excursions; the candidate guards engage the conservative envelope at 2 strikes |
| Contact | any car contact or wall collision in the multi-car suites fails the scenario; bounding-box overlap without a collision flag is reported separately |
| Spins / wrong way | a lap that ends with negative progress (the car spun and drove the circuit backwards) is a failure even with 0 excursions |
| 50 ms race deadline | drive() p99/max per lap; missed-action injection (held command) at competitive pace; race-length soak on Linux |
| Generalisation | DEV4 (8 new narrow/winding synthetic circuits, tuning allowed), public circuits, reversed circuits, GP3 holdout/fresh circuits; SEAL4 (6 sealed circuits, final candidates only); two starts (centre, 0.45 m / -0.25 rad off-line); several camera seeds; 160x120 for sweeps and the official 320x240 for final validation |

New circuits (`tools/gp4_tracks.py`, seeds 4101-4961): corner-sequence generator (10-17 corners,
radius 0.95-7.5 m, explicit S-chicanes 0.8-2.5 m apart, widths 1.22-2.6 m with necks, starts placed
2.5 m before the tightest corner on half of them). Zandvoort: 8 % of the lap above curvature 0.3,
p99 0.46; DEV4/SEAL4: 8-17 %, p99 0.42-0.94.

## What limits lap time (Zandvoort trace, GP3 primary)

52 % of control ticks run at the 8.0 m/s cap and 45 % at the cornering cap; the model's own speed rarely
binds. Against an ideal speed profile on the centre line (a_lat 7, braking 4 m/s^2: 48.4 s vs 51.26 s),
1.5 s is lost in gentle bends (|curvature| 0.05-0.15) and 1.1 s on straights after corners.

Root cause: the cornering cap estimates path curvature as tan(steer)/L. The simulator's single-track
model understeers with gradient K = (1/C_Sf - 1/C_Sr)/(mu g) = 0.0028 rad per m/s^2, so at 7-8 m/s
the kinematic estimate overstates curvature by 40-54 % (measured on the trace: steering-implied
curvature 0.127 vs track 0.090 in gentle bends). `understeer_k` divides by (L + K v^2) instead.

## Failure mode found in the GP3 primary: spin at a sharp corner after a straight

The GP3 primary fails on about 1 % of laps on the new circuits (3/324 in the 160x120 sweeps; the
independent challenger evaluation found 2/16 from the off-line start at 320x240): it reaches a sharp
corner (radius 1.3 m after a straight) at 8.0 m/s, steering jumps ~0.15-0.2 rad and the target speed
drops to ~3.5 m/s in one tick, so the car brakes at ~9.5 m/s^2 while turning, unloads the rear axle
and spins; it then follows the road the wrong way. The camera trace warns several ticks earlier: the
traced road shrinks from 5.5 m to 3.75, 2.25 and 1.75 m while the car is still straight. The
sight-distance cap (`vis_end_speed_mps`) limits speed to what can be shed within the traced road,
so the braking happens before turn-in.

## Experiments (Modal CPU, gp-sim, paired against the GP3 primary)

Solo laps (phase practice = qualifying rules). "valid" = completed with 0 excursions and positive progress.
Δ = mean paired lap-time change against the GP3 primary on the same circuit/seed/start.

| Run | Laps | Variant | Valid | Δ | Notes |
| --- | --- | --- | --- | --- | --- |
| v1 160x120, 7 circuits x 2 seeds | 112 | a_lat 8 / a_lat 9 + predictive 8 | 14/14, 14/14 | -1.7 % / -2.8 % | predictive braking alone: +0.9-1.5 %, one wall collision |
| v2 160x120, 18 circuits x 2 seeds x 2 starts | 504 | understeer_k 0.0015 / 0.0020 / 0.0028 | 69/72, 71/72, 68/72 | -2.2 / -2.8 / -3.6 % | spins at sharp corners after straights; racing line: 66-69/72 (rejected) |
| v3 same, 3 seeds | 756 | predictive look-ahead variants (5) | 103-107/108 | -1.7 to -3.3 % | all fail more than the GP3 primary (107/108); predictive rejected |
| v4 same, 4 seeds | 1008 | sight-distance cap variants (5) | 144/144 each | -1.0 to -1.7 % | GP3 primary 142/144 (spin, wall) |
| v5 **320x240**, 18 circuits x 4 seeds x 2 starts | 720 | us15+lat8 without cap / with cap 4.5 / cap 5.0-b7 / us20 + cap 5.0-b7 | **138/144**, 144, 144, 144 | -3.6 / -1.7 / -2.8 / -3.3 % | without the cap the faster car crashes (4x on ChicaneA); GP3 primary 142/144 |
| v6 320x240, SEAL4 + 12 others x 2 seeds x 3 starts | 432 | primary draft / hidden / conservative | 107/108, 108/108, 108/108 | -3.3 / -1.7 / +59 % | GP3 primary 105/108 (3 spins); primary draft failed once on SealTight (hairpin after an S-bend while steering: cap was straight-only) |

Race-phase laps (race limits in clear air):

| Run | Laps | Variant | Valid | Δ |
| --- | --- | --- | --- | --- |
| r1 160x120, 18 circuits x 3 seeds x 2 starts | 432 | GP3 race limits / R1 (pace 1.4, 7.6 m/s, a_lat 7) / R2 (pace 1.5, 8.0 m/s, a_lat 7) | 108/108 each | -1.1 / -7.3 / -10.3 % |
| r2 320x240, SEAL4 + 8 others x 2 seeds x 3 starts | 336 | primary (R2) / hidden (R1) / conservative | 84/84 each | -12.3 / -7.6 / +42 % |

Multi-car (Devin's harness: GP3 targeted 12 + random seeds 42/7/2026/31337, GP4 Zandvoort targeted 14 +
random seeds 101/202/303/404; 146 scenarios per variant): GP3 primary, Devin 145e0f2, R0, R1, R2 and the
integrated candidate all 0 collisions, 0 wall contacts, 0 excursions; identical minimum gaps (0.053 m in
Z1, same for every variant: near cars every variant runs the same conservative envelope); targeted
progress R2 615 m vs GP3 primary 600 m (GP4 set) and 433 vs 425 m (GP3 set).

Missed actions (2 % of ticks start a 150 ms held command, 8 circuits x 3 seeds): GP3 primary 17/24,
pace variant 21/24, pace + Devin's miss recovery 18/24 at +8.5 % lap time, GP3 + miss recovery 20/24 at
+9.8 %. Miss recovery: no robustness gain, large pace cost -> not adopted.

## Devin's GP4 racecraft candidate `145e0f2a0a3ac8e8ac57c16ff0e4e7d0a575bfd7`

Based on the GP3 primary; same solo pace (Zandvoort 51.26 s). Ported behind flags; with the flags on,
our tree produces bit-identical actions to 145e0f2 in all 28 of Devin's GP4 scenarios.

| Change | Decision | Evidence |
| --- | --- | --- |
| Conservative envelope on grip < 0.72, wear > 0.65, damage >= 0.20, >= 2 track-limit strikes, no road, pit entry/exit | **adopted** (`hazard_gating`) | no cost in normal running (solo and multi-car identical); 2 strikes keeps a margin to the 3-breach race penalty |
| Opponent-track gate scaled by the tick gap | **adopted** (`radar_dt_gate`) | correctness fix, only active after a skipped tick |
| `"not_required"` treated as on-track for the stopped-car pass wait | **adopted** (part of `hazard_gating`) | pit requests unchanged; pit compliance 15/15 |
| Missed-action recovery (wider steering for 2 ticks + envelope after a tick gap) | **not adopted** (`miss_recovery` off) | no gain under injected misses, +8.5 % lap time; would also slow qualifying laps after any skipped tick |
| `gc.disable()` | **not adopted** | no measured latency benefit over the periodic `gc.freeze()` (GP3 soak: 3 collections <= 0.10 ms per race); leaves cycles uncollected |

## Devin's blended CNN challenger (`692ec1c` + c3 blended weights) and learned steering

Independent evaluation (423 laps, 216 multi-car scenarios, 320x240; full report in
`exp/gp4/challenger/CHALLENGER_EVAL.md`, outside the repo):
- the blended checkpoint's CNN is byte-identical to our c1 and its Rookie to rookie-godot; the blend is a
  run-time rule on the older A4 safety layer;
- as shipped: 52/52 valid but +8.45 s (+17.5 %) per lap, slower on every pair; less progress in traffic;
- CNN steering inside our architecture (`steer_source="cnn"`): -0.40 s per lap, but 3 deterministic wall
  crashes on TightA from the off-line start on Linux, wider line (worst edge margin -0.12 m), a 4.6 cm
  box overlap in a side-by-side corner, no recovery or occlusion benefit.
Decision: neither is integrated; no learned-steering change for GP4-GP6.

## Final candidates (pushed to the team repo; weights unchanged)

All three: weights repository `https://huggingface.co/piax0x/ping-gp2-weights`, revision
`2cc86791dd823feccd665ccbbd32368c1d5b5215` (`rookie.weights.npz`, SHA-256 a30550b3…683791d5d). Same
code (dev `dbe863b` = GP3 primary + flags); each branch only changes `SafetyConfig` defaults.

| Role | Team branch | Source commit | Defaults |
| --- | --- | --- | --- |
| **GP4 primary (Zandvoort)** | `ping-gp4-primary` | `1852de5fc5ff1a35aa95a446d21b2c457bc6933c` | understeer K 0.002, a_lat 8, sight-distance cap 5.0 m/s / 7 m/s^2 (always), hazard guards, radar dt gate; race clear air pace 1.5 / 8.0 m/s / a_lat 7 |
| **GP5/GP6 hidden-circuit candidate** | `ping-gp4-hidden` | `28c3138eee0f7017ef166793e2c6b64274107a7e` | K 0.0015, a_lat 8, cap 4.5 m/s / 6 m/s^2 on straights, hazard guards, radar dt gate; race clear air pace 1.4 / 7.6 m/s / a_lat 7 |
| **Conservative fallback** | `ping-gp4-conservative` | `10066c7501c0269924d1ce8def5ab47ca92b6576` | G2CN pace (1.0 / a_lat 5 / 6.8 m/s), cap 4.5 m/s on straights, hazard guards, radar dt gate |

### Release gate (exact branch trees)

| Check | Primary | Hidden | Conservative | GP3 primary |
| --- | --- | --- | --- | --- |
| Unit tests (78; template modules needing the organizers' simulator excluded as before) | OK | OK | OK | n/a |
| ABI v1, fresh isolated interpreter, empty env (36 checks, 0 bytes to stdout/stderr) | 36/36 | 36/36 | 36/36 | 36/36 (GP3) |
| Pit compliance (15 sequences incl. not_required / contradictory / no race_info) | 15/15 | 15/15 | 15/15 | 15/15 |
| No module import inside timed ticks (30k-tick scripted race) | 0 | 0 | 0 | 0 |
| Static submission check | OK | OK | OK | OK |
| FINAL6 (untouched) + 5 public, 2 seeds x 3 starts, 320x240, solo | 66/66, 49.25 s | 66/66, 49.98 s | 66/66, 81.37 s | 66/66, 50.99 s |
| same, race phase (clear air) | 66/66, 50.03 s | 66/66, 52.71 s | 66/66, 81.37 s | 66/66, 57.11 s |
| Zandvoort solo / race clear air (6 laps each) | 48.13 / 48.94 s | 48.20 / 52.11 s | 79.68 / 79.68 s | 51.25 / 56.94 s |
| Multi-car, 176 scenarios (GP3 + GP4 suites, 10 random seeds) | 0 col, 0 exc | 0 / 0 | 0 / 0 | 0 / 0 |
| Linux soak 54,000 steps = 2 races, idle / host heap growth / 0.25 vCPU + burners | 0 > 25 ms, p99.9 4.6-5.2 ms, RSS flat, legal stops | 0 > 25 ms | 0 > 25 ms (max 20 ms at 0.25 vCPU) | 0 > 25 ms |
| Anonymous pinned verification | VERIFIED (64.40 s) | VERIFIED (65.52 s) | VERIFIED (106.04 s) | VERIFIED (GP3) |

Cumulative 320x240 solo failure counts on hard circuits (v5-v7, 432 laps each): primary family 2
(chicane perception glitch at 7 m/s; hairpin after an S-bend, fixed by the always-on cap), hidden 0,
GP3 primary 10.

## Residual risks

- Official physics may differ from the public simulator. The understeer correction uses 55-70 % of the
  public car's gradient as margin; check official Zandvoort practice telemetry for strikes, off-track
  time and contact before the cutoff and fall back (hidden, then conservative) if any appear.
- Pit flags that lag two laps make every candidate (and the GP3 primary) request extra stops
  (unchanged pit logic); the official flags are expected to update at the stop.
- No wrong-way recovery exists; the sight-distance cap removes most spins on test circuits but the
  primary still has a measured ~0.5 % per-lap failure rate on extreme synthetic circuits.
- GP3 official telemetry was not available for this round.
