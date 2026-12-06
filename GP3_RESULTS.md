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
