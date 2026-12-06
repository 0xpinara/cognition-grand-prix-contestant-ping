# GP3 (Spa) release decision — Dec 6 2026

The team lead submits in the garage; nothing here was submitted to the portal.

## Final pair (all four garage fields)

| Role | Source repository | Source commit (branch) | Weights repository | Weights revision |
| --- | --- | --- | --- | --- |
| **Primary** | `https://github.com/0xpinara/cognition-grand-prix-contestant-ping` | `2ef7cae1ef7a798082aafcbcc1f68d82a6c6bc15` (`ping-gp3-final`) | `https://huggingface.co/piax0x/ping-gp2-weights` | `2cc86791dd823feccd665ccbbd32368c1d5b5215` |
| **Conservative fallback** | `https://github.com/0xpinara/cognition-grand-prix-contestant-ping` | `e7b7c2178e1fb7dd83db9f82475d51a78e6b5bc9` (`ping-gp3-final-conservative`) | `https://huggingface.co/piax0x/ping-gp2-weights` | `2cc86791dd823feccd665ccbbd32368c1d5b5215` |

Superseded the same morning (kept as ancestors, identical driving): `a0d23736` / `c8cdfd23`, which still
imported `numpy.ma` inside the first race tick with a car alongside (see below).

Checkpoint: `rookie.weights.npz`, SHA-256 `a30550b34e346cc39ab75f21d924b172100571290d3481775cbc263683791d5d`.

Preserved, unchanged: G2N `ping-gp3-g2n` @ `51572533a35ce382bbc1cd6928a34fd24da6b19f` and G2CN `ping-gp3-g2cn` @
`c1680dd9c16c16d5c1598dc4d648ff6dbb745377` (same weights). Both re-verified anonymously today.

The final pair is G2N / G2CN with **identical driving** (action-stream SHA-256 equal in 124/124 multiplayer
scenarios on the same CPU) plus race-length hardening and one pit-request guard:

| Change | Evidence | Status |
| --- | --- | --- |
| **Pre-import `numpy.ma`; warm-up on a road-between-grass frame** | `np.median()` in `road_edges_near()` imports numpy.ma on first use — first reached in a race when a car is close alongside (evasion) or on a stopped-car pass: 6.2 ms on macOS, 17–25 ms on Modal Linux inside one tick; solo runs and the old warm-up never reach it. Now 0 modules imported in 30k timed race ticks; that tick 6.21 → 1.43 ms; regression test fails on unfixed G2N | **demonstrated — consistent with GP2's single 51.7 ms race reply** |
| `choose_starting_tyre()` by prefix sums | identical choice in >1000 race_info cases; 80-lap race 72 ms → 0.6 ms | demonstrated |
| Race-path warm-up in `load()` + full reset | actions identical with/without (unit test + 124/124 digests); organizers ask for warm-up with opponents visible | behaviour-neutral |
| `gc.freeze()` at first tick and every 600 ticks | Linux 30k-step soak with a host that keeps per-tick objects (~1.2M heap blocks): G2N / G2CN / A4C each took one full collection of 12.3–15.3 ms (inside `drive()` for G2N / G2CN); the finals took no gen-1/gen-2 collection at all (gen-0 max 0.15–0.26 ms). Idle 54k-step soak: 3 collections, 0.10 ms max | demonstrated |
| `np.errstate` + RuntimeWarning filter | no warning I/O inside a tick; no warnings observed in any run | precaution, neutral |
| No pit request in documented standalone phases (`practice`, `preflight`, `official`, `qualifying`) | Devin's practice telemetry finding, made safe: `race` and any unknown phase keep always-one-stop | adopted (safer form of Devin's fix) |

## Independent review of Devin's `120302bc4fdd83a49e5ca3de7e20aed43c97f710`

| Devin's change / claim | Independent result | Verdict |
| --- | --- | --- |
| 0/92 multiplayer collisions and excursions | 0/156 (targeted + seeds 42, 7, 2026, 31337, 4242, 777, 5150 and fresh 8086, 65537); Devin original 12/12; radar sign conventions 0/30 | confirmed |
| Spa 77.51 s, Silverstone 67.26 s | identical to G2N (shared solo limits); fresh circuits 56/56 valid, identical lap times to G2N | confirmed, no gain over G2N |
| Active overtaking disabled | `enable_overtake=False` | same as G2N |
| Zero-BLAS inference | inherited from e731366 | same as G2N |
| `gc.disable()` after init | 54k-step soak: 0 collections, flat RSS; G2N-final's periodic freeze: 3 collections, 0.10 ms max, flat RSS | no measurable benefit; keeps cycles uncollected if the host makes them → not adopted |
| Radar and perception warm-up | one race tick without opponents + edge pass | final pair warms more paths |
| Grip threshold 0.88 → 0.72 | commanded speed equals G2N's for grip ≥ 0.72, lower below (sweep); dirty air lowers grip_fraction the same way | safe relative to G2N; N/A to G2N |
| Practice pit-request suppression (`phase != "race"`) | sound, but an unknown race label would never pit | adopted as an allowlist |
| `pit_status == "not_required"` → never request a stop | **misses the mandatory stop in 3/15 sequences** (not_required throughout; with contradictory metadata; with no race_info). A car that never pits scores zero | **rejected (critical)** |
| `choose_starting_tyre()` | 71.5 ms for an 80-lap race_info (ABI check) | not fixed in 120302bc |
| First `np.median()` imports numpy.ma inside a race tick | present: 7.5 ms (macOS) at the first close alongside car | not fixed in 120302bc |
| Anonymous deployment, exact weights | VERIFIED (Silverstone 67.26 s, same weights SHA-256) | confirmed |

Multiplayer progress of 120302bc is within ±0.7 % of G2N on every suite, so its adaptive controller (with
overtaking off) brings no measurable pace in traffic, and its pit rule is a zero-score risk under the
undocumented race `pit_status` vocabulary. Recommendation: G2N-based final pair.

## Release gate of the final pair

| Check | Primary `a0d23736` | Fallback `c8cdfd23` |
| --- | --- | --- |
| Unit tests (template modules needing the organizers' full simulator fail to import on every revision, incl. G2N) | 81 OK | 81 OK |
| Modules imported during timed ticks (30k-tick scripted race, NaN radar) | 0 | 0 |
| Static submission check | OK | OK |
| ABI v1 conformance, fresh isolated interpreter, empty env (36 checks; nothing written to stdout/stderr) | 36/36 | 36/36 |
| Pit compliance (15 sequences incl. not_required / required / contradictory / no race_info / flag lag / flicker) | 15/15 | 15/15 |
| Bit-identical to preserved G2N / G2CN (same CPU, re-checked after every change) | 124/124 | 124/124 |
| Multiplayer, 156 scenarios (incl. never-used seeds 8086, 65537) | 0 collisions, 0 excursions | 0 collisions, 0 excursions |
| Devin original 12 / radar sign conventions | 12/12 / 0 of 30 | 12/12 / 0 of 30 |
| Fresh circuits (5 never-used seeds) + Spa + Silverstone × 2 seeds × 2 starts × 2 lighting | 56/56 valid, 0 excursions | 56/56 valid, 0 excursions |
| Mean lap: Spa / Silverstone | 78.08 s / 67.27 s | 123.16 s / 106.49 s |
| Race-length soak, macOS, 54,000 steps = 2 races, NaN radar every 50 ticks | p99.9 6.66 ms, 0 > 50 ms, RSS flat 52.0 MB, 2 legal stops per race | (Linux below) |
| Race-length soak, Linux (Modal), 30,000 real-time steps: idle / host-history / 0.25 vCPU + 2 burners | drive p50 ~1 ms; RSS flat; legal stops; replies > 25 ms were JSON-parsing or outside-worker stalls (descheduling), plus the one-off numpy.ma import (fixed); A4C and G2CN show the same stalls | same |
| Race-length soak, Linux (Modal, non-preemptible), 54,000 steps = 2 races, idle / NaN radar / 0.25 vCPU + 2 burners | p99.9 3.0–5.1 ms, max 10.2–13.6 ms, **0 > 25 ms, 0 > 50 ms**, 3 GC collections ≤ 0.08 ms, RSS flat, 2 legal stops per race | p99.9 3.0–8.0 ms, max 9.3–18.7 ms, **0 > 25 ms**, RSS flat |
| Anonymous pinned verification (new SHAs) | VERIFIED (67.26 s) | VERIFIED (106.04 s) |

## Residual risks

- An infrastructure stall like the GP2 race's single 51.7 ms reply cannot be prevented by a driver; ours
  answers in ~1 ms in-process and ~2.7 ms over the full JSON-lines path.
- Qualifying latency in GP2 (p50 ≈ 50 ms, ~251 ms ceiling) was not policy cost; raise with organizers.
- Race `pit_status` strings are undocumented: both finals always make one stop on a new compound in races.
- The fallback is ~58 % slower at Spa; use it only if the primary shows a problem in official practice.
