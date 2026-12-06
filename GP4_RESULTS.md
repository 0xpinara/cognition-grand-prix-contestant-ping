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

(filled in below as runs complete)
