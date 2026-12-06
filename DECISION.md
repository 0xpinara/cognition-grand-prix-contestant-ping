# GP2 candidate decision procedure (Silverstone, cutoff Dec 6 00:30 PST)

The team lead submits in the garage. This page says **which pinned revision** to use and why.

## Candidates (all four garage fields)

Source repository (all): `https://github.com/0xpinara/cognition-grand-prix-contestant-ping`
Weights repository (all): `https://huggingface.co/piax0x/ping-gp2-weights` @ `2cc86791dd823feccd665ccbbd32368c1d5b5215`

| Candidate | Source commit (branch) | Safety fixes | Pit / stuck-pass guarantees | Pace | Gate / pinned check |
| --- | --- | --- | --- | --- | --- |
| **A4 (final, primary)** | `6d1b02ea73593e8e926c00f58e6daa3d76911c64` (`ping-gp2-a4`) | Devin audit + audit-next (occlusion recovery, road-bounded passing, flicker-safe stop detection, high-deg split) | always one stop (any metadata); unknown `pit_status` waits 18 s; pit lane never passes | 1.3 / 1.2 | **PASS** — 50 tests, 12/12 multi-car, quick 8/8 + robust 17/17, all radar sign conventions safe, pit compliant with missing/contradictory metadata and compound flicker, Linux p99 1.15 / max 4.94 ms, VERIFIED (78.56 s) |
| **A4C (final, conservative)** | `bf5b88e88747e065d37460c70f7971f7ccc555b4` (`ping-gp2-a4-conservative`) | as A4 | as A4 | 1.0 / 1.0 | **PASS** — 50 tests, quick 8/8, 0 battery collisions, Linux p99 1.84 / max 7.19 ms, VERIFIED (106.04 s) |
| NEXT | `49a618dcc0a98024c7ced8bea36c2415738dd610` (`devin/audit-next`) | as A4 | stop depends on race_info flags; unknown `pit_status` passes after 3 s | 1.3 / 1.2 | quick PASS 8/8 (identical laps to A4); skips the stop if race_info marks it optional |
| A3b (superseded: one-tick compound flicker can abort the stop) | `09ddd8d10ba43ed47c28b5df4ec60a95abf15459` (`ping-gp2-a3b`) | Devin audit (all) | A2 + unknown `pit_status` never assumed safe (18 s wait), pit lane never passes | 1.3 / 1.2 | **PASS** — 56 tests, 12/12 multi-car, quick 8/8 + robust 17/17, all radar sign conventions safe, pit compliant, Linux p99 1.6 / max 3.1 ms, VERIFIED (78.56 s) |
| A3bC (superseded) | `2a7e76aa24252d65fb3b966688af199dc4b9d7a5` (`ping-gp2-a3b-conservative`) | Devin audit (all) | as A3b | 1.0 / 1.0 | **PASS** — 12/12 multi-car, quick 8/8, 0 battery collisions, Linux p99 1.9 / max 16.1 ms, VERIFIED (106.04 s) |
| A3 | `37ccd39e96d176cada094cab2b3fbae7ed08a086` (`ping-gp2-a3`) | Devin audit (all) | A2; unknown `pit_status` treated as on-track | 1.3 / 1.2 | superseded by A3b |
| A3C | `c3937f9899a79dea2dcc0f59f02e897dc80910d9` (`ping-gp2-a3-conservative`) | Devin audit (all) | as A3 | 1.0 / 1.0 | superseded by A3bC |
| DEVIN | `184278f9625aed971103e89831cd2c72cc8483ad` (`devin/audit`) | Devin audit (all) | A-era (stop depends on race_info flags; pass gated on pit_status strings) | 1.3 / 1.2 | quick PASS 8/8; collides in 4/5 braking scenarios if `track_gap_m` sign is inverted; repeated stops when served flags lag; no stop if race_info marks it optional |
| DEVINC | `ac7fcac725d347844f99e644a3f06a0f30029459` (`devin/audit-conservative`) | Devin audit (all) | A-era | 1.0 / 1.0 | quick PASS 8/8; same pit and sign issues as DEVIN |
| A2 | `c0dd54b92a5e7a2137e5c139c1516782ab39e294` (`ping-gp2-a2`) | none | A2 | 1.3 / 1.2 | verified, 78.56 s |
| A2C | `0b7ddc255cfc5ea34d93855c3790e68700744acc` (`ping-gp2-a2-conservative`) | none | A2 | 1.0 / 1.0 | quick PASS 8/8 (Silverstone 106.04 s); no audit fixes (malformed radar slot → collision) |
| A / B | `499824a…` / `b6b1af8…` | none | A-era | 1.3 / 1.0 | legacy rollback only |

Never submit the stock template driver: it never sends `pit_request`, and a car that never pits scores zero.

## Step 1 — analyse each practice attempt (≤ 2 min)

```sh
cd /Users/pia/Desktop/cognition/a3-integration
T=~/Downloads/<practice-trace>.jsonl.gz
../.venv/bin/python tools/telemetry_report.py "$T" --practice --brief   # verdict + classified ACTIONS
../.venv/bin/python tools/telemetry_report.py "$T" --schema             # if fields are not recognised
```

## Step 2 — classify, then act (switch only when the class says switching helps)

| Class | Evidence | Action |
| --- | --- | --- |
| **SHARED – perception** | stalls/crawl with nothing ahead, road lost, weaving on straights | shared by every candidate (same model) → **do not switch**; report |
| **SHARED – latency** | p99 > 25 ms or any timeout | A4/A4C/NEXT/A3b/DEVIN have the vectorised tracer (~2–3× faster): if on A2-family, switch to the A3 twin of the same pace; otherwise report |
| **SHARED – setup** | preflight/load error | check weights repo public, not gated, holds `rookie.weights.npz`; switching does not help |
| **PACE** | ≥ 2 track-limit strikes in one attempt, wall contact at speed, corner overspeed | **A4 → A4C** (keeps every fix) |
| **LOGIC (A3b integration)** | repeated pit requests after a completed stop; pass manoeuvre with nothing stopped ahead | **A4 → NEXT** (Devin's exact revision) |
| **LOGIC (audit fixes)** | anomaly also seen with DEVIN but not with A2 (e.g. braking far behind a car with no reason) | **A4 → A2** (or A4C → A2C) |
| none | clean verdict, 0 strikes | **keep the default** |

A single strike is noise until repeated (re-run once if time allows). A lap that only exceeds the 130 s
practice cutoff while the car kept moving with no strikes is not a failure.

## No telemetry

Receipt only: valid lap and 0 strikes → keep the default; strikes → its conservative twin; preflight
failure → SHARED-setup. Nothing at all by 00:15 → keep the default.

## Timeline and rollback

1. Practice opens → submit the default → confirm the receipt validates.
2. After each attempt: Step 1 → Step 2 → at most one switch per attempt.
3. Final pin by **00:20** (lock 00:30). Log every pin (candidate, SHA, time, result).
4. If a switch makes things worse, return to the last good pin immediately.
