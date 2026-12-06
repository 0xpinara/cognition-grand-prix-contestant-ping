# GP2 candidate decision procedure (Silverstone, cutoff Dec 6 00:30 PST)

The team lead submits in the garage. This page only says **which pinned revision** to use and why.

## Deployable candidates (all four garage fields)

Source repository (all): `https://github.com/0xpinara/cognition-grand-prix-contestant-ping`
Weights repository (all): `https://huggingface.co/piax0x/ping-gp2-weights` @ `2cc86791dd823feccd665ccbbd32368c1d5b5215`

| Candidate | Source commit (branch) | Logic | Pace solo / race | Pinned-revision check |
| --- | --- | --- | --- | --- |
| **A2 (default)** | `c0dd54b92a5e7a2137e5c139c1516782ab39e294` (`ping-gp2-a2`) | latest: stuck pass kept while pitting, always one stop | 1.3 / 1.2 | verified, Silverstone 78.56 s |
| **A2C** (conservative) | `0b7ddc255cfc5ea34d93855c3790e68700744acc` (`ping-gp2-a2-conservative`) | same as A2 | 1.0 / 1.0 | see RESULTS.md (A2C section) |
| A | `499824ac8d98051409f2d47529928a20acfae3ed` (`ping-gp2`) | older pit / stuck-pass logic | 1.3 / 1.2 | verified, 78.56 s |
| B | `b6b1af8404269dcdcd42f4f60611fafd47327d7b` (`ping-gp2-conservative`) | older logic | 1.0 / 1.0 | verified, 106.04 s |

All four share the same model, weights, loader, radar logic and exception fallback. They differ
only in **pace** (A2/A vs A2C/B) and **pit/stuck-pass logic** (A2/A2C vs A/B). Never use the stock
template driver: it never sends `pit_request`, and a car that never pits scores zero.

## Step 1 — analyse each practice attempt (≤ 2 min)

```sh
cd /Users/pia/Desktop/cognition/a3-integration
T=~/Downloads/<practice-trace>.jsonl.gz
../.venv/bin/python tools/telemetry_report.py "$T" --practice --brief   # verdict + classified ACTIONS
../.venv/bin/python tools/telemetry_report.py "$T" --practice           # full report if needed
../.venv/bin/python tools/telemetry_report.py "$T" --schema             # if fields are not recognised
```

## Step 2 — classify the problem before switching

| Class | Typical evidence | Shared by all four? | Action |
| --- | --- | --- | --- |
| **SHARED** | preflight/load error; latency p99 > 25 ms or any timeout; stalls or crawling with no car ahead (road not detected); sim-side pit request not honoured | yes — same model, loader and code path | **do not switch** (it cannot help); fix the cause (weights repo access, file names) or report to the organizers |
| **PACE** | ≥ 2 track-limit strikes in one attempt; wall contact at speed; tight-corner speed well above the teacher's (~3.7 m/s); steering oscillation that grows with speed | no — pace is the only difference | **A2 → A2C** (keeps the newest logic). Use B only if A2C itself fails its receipt |
| **LOGIC** | repeated pit requests after a completed stop; a stuck-pass manoeuvre with nothing stopped ahead; any anomaly that A did not show | no — A2/A2C logic only | **A2 → A**, or **A2C → B** |
| none | clean verdict, 0 strikes, 0 contact | — | **keep A2** |

Rules of thumb: a single strike is noise until repeated — re-run once if time allows. Do not
treat a lap that simply exceeds the 130 s practice cutoff as a failure if the car kept moving with
no strikes. Two classes at once (e.g. PACE + LOGIC) → A2C → B in that order.

## Known limitations shared by every candidate (do not switch for these)

From `tools/safety_scenarios.py` (see RESULTS.md): no anticipation of a close cut-in, no evasive
response to a car drifting in from alongside, a malformed radar slot drops all radar protection
(exception fallback), and a reported grip of 1.0 overrides worn-tyre slowdown. Only an A3 built
from reviewed Devin fixes can change these; until it passes `tools/compare_candidates.py`, A2 stays.

## No telemetry

Receipt only: valid lap and 0 strikes → keep A2; strikes or contact → A2C; preflight failure →
SHARED (check weights repo access first). Nothing at all by 00:15 → keep A2.

## Timeline and rollback

1. Practice opens → submit A2 → confirm the receipt validates.
2. After each attempt: Step 1 → Step 2 → at most one switch per attempt.
3. Final pin by **00:20** (lock 00:30). Log every pin (candidate, SHA, time, result).
4. If a switch makes things worse, return to the last good pin immediately.
5. Only revisions in the table above (or an A3 listed in RESULTS.md with a PASS gate and a
   verified pinned revision) may be submitted.
