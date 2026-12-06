# GP3 (Spa) results log — branch `claude/gp3-performance` (from A4 `6d1b02e`)

GP2 is frozen (A4 `6d1b02e`, A4C `bf5b88e`). All GP3 driver features are config flags whose defaults
reproduce A4 exactly (`participants/ping_driver.py` `SafetyConfig`).

## Evaluation protocol
- DEV (tuning): Spa, Spielberg, Silverstone, their reversed versions, SynthChicane, SynthTwisty,
  SynthNarrow, SynthWide, SynthVarying (11 circuits, `tools/gp3_sweep.py --tracks dev`).
- HOLDOUT (sealed, final candidates only): Zandvoort, ZandvoortRev, HoldoutA–D
  (`tools/holdout_tracks.py`, seeds 9101–9404; curvature p99 0.30–0.49, widths 1.3–2.6 m).
- Metrics: valid laps, lap time (paired vs A4), track-limit excursions, steering jitter/flips, latency.

## Batch 1 — DEV, seed 0 (88 laps, all valid, 0 excursions)

| Variant | Config | Mean lap | Δ vs A4 (paired) | Steer jitter | Flips/s |
| --- | --- | --- | --- | --- | --- |
| A4 (baseline) | defaults | 71.23 s | — | 0.0122 | 7.63 |
| cnn_steer | CNN steering (Devin 2 c1) + Rookie speed | 70.37 s | −0.85 s (−1.2 %) | **0.0070** | **5.89** |
| cnn_full | CNN steering + CNN speed head | 74.21 s | +2.99 s (+4.2 %) | 0.0070 | 5.64 |
| lat60 | a_lat 6.0 | 69.57 s | −1.66 s (−2.3 %) | 0.0122 | 7.56 |
| lat70 | a_lat 7.0 | 68.50 s | −2.73 s (−3.8 %) | 0.0123 | 7.47 |
| lat70_v80 | a_lat 7.0, vmax 8.0, pace 1.5 | 60.95 s | **−10.28 s (−14.4 %)** | 0.0144 | 8.26 |
| boost_l65_v80 | a_lat 6.5, vmax 8.0, visible-road boost | 65.95 s | −5.27 s (−7.4 %) | 0.0128 | 7.95 |
| adapt_l70_v80 | lat70_v80 + adaptive a_lat | 60.97 s | −10.25 s (−14.4 %) | 0.0142 | 8.23 |

Decoupling the CNN's steering from its speed head works (faster and 43 % smoother than A4; the CNN's own
speed head is the slow part). Local lap latency columns were taken on an oversubscribed Mac and are not
representative (see LATENCY_INVESTIGATION.md).

**Status:** paused for the official latency investigation (GP3 cannot benefit from speed if the official
path times out). Next: seeds 1–2, safety battery and multi-car on the best configs, then HOLDOUT.

## Update — organizers confirmed the official timeouts were their infrastructure (GP2 will be rerun)

### Batch 2 — DEV, seeds 0–2 (330 laps on Modal CPU)

| Variant | Valid | Δ vs A4 | Notes |
| --- | --- | --- | --- |
| A4 | 33/33 | — | |
| L65V8 / L7V8 / L8V8 (a_lat 6.5 / 7 / 8, vmax 8, pace 1.5) | 33/33 each | −13.5 / −14.5 / −15.8 % | 0 excursions |
| L7V8 + adaptive a_lat | 33/33 | −14.5 % | no gain |
| CNN steering + a_lat 7–8, vmax 8 | 30–31/33 | −15.4 to −16.7 % | **rejected**: collisions on SpaRev (~528 m) and Spielberg |
| CNN steering + visible-road boost (pace 1.3) | 33/33 | −8.9 % | safe but slower than Rookie steering + higher limits |

### Batch 3 — DEV robustness (seed 0)

| Variant | Off-centre/angled starts (4 poses) | Camera perturbations (dark, warm, noise, painted car) |
| --- | --- | --- |
| A4 | 44/44 | 44/44 |
| **L7V8** | **44/44** (−14.4 %) | **44/44** (−14.4 %) |
| L8V8 | 43/44 (turned around after an angled Spa start) | 43/44 (SpaRev dark collision) |
| P1 (L7V8 + adaptive a_lat) | 43/44 (Spa start collision) | 44/44 |

Adaptive a_lat dropped (no gain, one extra failure). L7V8 chosen: 121/121 valid across seeds, starts and perturbations.

### Sealed HOLDOUT — evaluated once, P2 (= G1 settings) vs A4 only

| Test | A4 | P2 / G1 |
| --- | --- | --- |
| 6 circuits × seeds 0–1 (Zandvoort, ZandvoortRev, HoldoutA–D) | 12/12 | **12/12, −14.2 to −14.9 %** |
| 6 circuits × 2 off-centre starts × {clean, dark} | 24/24 | **24/24, −14.4 to −14.8 %** |

## Candidate G1 — `ping-gp3-g1` @ `4b4d0b9aef7723290028c066e563ba25f0ffe8aa`

Settings (all other logic = A4): pace 1.5 solo / 1.3 race; cornering a_lat 7.0 solo / 6.0 race; top speed
8.0 solo / 7.2 race; top speed × sqrt(grip). Weights unchanged (`piax0x/ping-gp2-weights@2cc86791…`).

| Gate | Result |
| --- | --- |
| Unit tests | 62/62 |
| Quick gate vs A4 | PASS 8/8; Silverstone 67.26 s (A4 78.56), Spa 77.51 s (91.16), Zandvoort 51.26 s (59.80) |
| Safety battery (race phase) | same failure set as A4 (3 m cut-in, alongside drift-in); smaller margins: 3 m cut-in −0.55 m (A4 −0.16), gentle cut-in +1.36 m (+2.21), R10 bend +0.33 m (+0.43) |
| Devin multi-car harness | 12/12 PASS, 0 collisions / excursions / exceptions |
| Radar sign conventions | 0 collisions in 30 runs |
| Pit compliance | one stop on a new compound in every realistic sequence (incl. missing/contradictory race_info, compound flicker) |
| Full-path latency (Modal Linux, separate worker, 301 KB JSON-lines at 20 Hz) | max end-to-end 5.2–13.9 ms in all environments; 0 ticks > 25 ms |
| Anonymous pinned verification | VERIFIED (Silverstone 67.26 s, 0 excursions) |

Fallback: A4C `bf5b88e` (validated GP2 deployment).

## G2 integration — Devin's racecraft (`devin/gp3-racecraft` e731366) + G1 limits

### Independent audit of e731366
- Unit tests pass; static check passes (imports numpy + `simulation.grand_prix.policy` only).
- Zero-BLAS perception: centre line identical on 2,100 Godot/perturbed frames; predictions differ by ≤ 3.6e-14.
- Devin's 28-scenario benchmark (12 targeted Spa + 16 randomized) via `tools/modal_bench.py` (fixed harness):

| Candidate | Targeted | Seed 42 (Devin dev) | Seed 7 (indep.) | Seed 2026 (indep.) |
| --- | --- | --- | --- | --- |
| A4 | 3 collisions | 0 | 0 | 0 |
| A4C | 1 | 0 | 0 | 0 |
| G1 | 1 (side-by-side corner) | 0 | 0 | 0 |
| racecraft e731366 | 0 | 0 | 0 | **1** (R_Spielberg_01) |

Trace of the seed-2026 contact: an **active overtake** started (the second car was 6.5 m lateral in a bend,
so the lane looked clear); the overtaken car came alongside and drifted inward while our car sat near the
track edge with no room left to evade.

### G2 variants (all on e731366 + G1 limits + traffic-aware control)
Traffic-aware control: any car within 15 m ahead / 4 m behind / 2.5 m lateral (or the pit lane) blends the
limits to A4's race values (pace 1.2, a_lat 5.0, top speed 6.8); ~2 s decay back to clear-air limits.

| Variant | Targeted | Seeds 42 / 7 / 2026 | Progress vs racecraft |
| --- | --- | --- | --- |
| G2 (overtaking on, pack guard) | 0 | 0 / 0 / **1** | ≈ |
| G2b (clear-air race limits at solo level) | 0 | 0 / 0 / **1** | +2–4 % |
| G2C (conservative, overtaking on) | **1** (3 m cut-in) | 0 / 0 / 0 | lower |
| G2 strict overtaking guard (0.15 or 0.30 m/s drift) | 0 | 0 / 0 / 0 | ≈ no-overtake (passes never complete) |
| **G2N (no active overtaking)** | **0** | **0 / 0 / 0** | −7 % targeted (no passes) |

### Final pair — fresh independent seeds 31337 and 4242 (never used before)

| Candidate | Targeted | Seed 31337 | Seed 4242 | Devin original 12 |
| --- | --- | --- | --- | --- |
| **G2N** `ping-gp3-g2n` @ `51572533a35ce382bbc1cd6928a34fd24da6b19f` | **0/12** | **0/16** | **0/16** | **12/12** |
| **G2CN** `ping-gp3-g2cn` @ `c1680dd9c16c16d5c1598dc4d648ff6dbb745377` | **0/12** | **0/16** | **0/16** | **12/12** |
| A4C | 1/12 | 0/16 | 0/16 | — |
| G1 | 1/12 | 0/16 | 0/16 | 12/12 |

G2N: 0 collisions in all 92 multiplayer scenarios run (targeted + 5 randomized seeds). Solo laps are
identical to G1 (Silverstone 67.26 s, Spa 77.51 s, Zandvoort 51.26 s), so G1's solo robustness and sealed
holdout evidence (12/12 + 24/24) carry over; G2CN solo laps are identical to A4C. Radar sign conventions
0/30 collisions, pit compliance unchanged, full-path latency max 4.9–28.4 ms (0 ticks > 50 ms; isolated
single ticks of 26–28 ms also occur for the constant policy), anonymous pinned verification passed for
both. My 1D battery cannot model lateral evasion: at G2N/G1 pace the 3 m cut-in and inward drift are
unavoidable there, while the 2D harness (which models evasion) shows G2N avoiding both and A4C hitting T4.

## Final release (Dec 6, 02:50 PST) — see `GP3_FINAL.md`

- **Primary** `ping-gp3-final` @ `a0d23736640095f181776d4cfb510d8be5789941`, **conservative fallback**
  `ping-gp3-final-conservative` @ `c8cdfd23a056f7cd463224f06fe76b7df6049394`, weights
  `piax0x/ping-gp2-weights` @ `2cc86791dd823feccd665ccbbd32368c1d5b5215`: G2N / G2CN driving bit-for-bit
  (124/124 action-stream digests) + race-length latency hardening + standalone-phase pit guard.
- Devin's hardened adaptive `120302bc`: 0/156 collisions and identical solo laps confirmed, but its
  `pit_status == "not_required"` rule skips the mandatory stop in 3/15 pit sequences (zero-score risk);
  not recommended. Its practice pit suppression was adopted in a safer allowlist form.
- GP2 judged telemetry: the race was lost by one 51.7 ms reply (1.7 ms over); analysis in
  `LATENCY_INVESTIGATION.md`.
