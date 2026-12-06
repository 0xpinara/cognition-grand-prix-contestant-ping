# GP2 candidate decision procedure (Silverstone, cutoff Dec 6 00:30 PST)

## Deployable candidates — all four garage fields

Source repository (all): `https://github.com/0xpinara/cognition-grand-prix-contestant-ping`
Weights repository (all): `https://huggingface.co/piax0x/ping-gp2-weights`, weights commit `2cc86791dd823feccd665ccbbd32368c1d5b5215`

| Candidate | Source commit (branch) | What differs | Remote verification |
| --- | --- | --- | --- |
| **A2 (default)** | `c0dd54b92a5e7a2137e5c139c1516782ab39e294` (`ping-gp2-a2`) | A + stuck pass never disabled while pitting + always one stop | verified (anonymous fetch, HF hash, fresh load from full HF snapshot, Silverstone lap 78.56 s, 0 excursions) |
| A | `499824ac8d98051409f2d47529928a20acfae3ed` (`ping-gp2`) | pace 1.3 solo / 1.2 race | verified (anonymous fetch, HF hash, fresh load, Silverstone lap 78.56 s) |
| B | `b6b1af8404269dcdcd42f4f60611fafd47327d7b` (`ping-gp2-conservative`) | pace 1.0 / 1.0 (teacher speeds) | verified (same checks, lap 106.04 s) |

Never fall back to the stock template driver: it never sends `pit_request`, and a car that never pits scores zero.

## Analyze each practice attempt (≤ 2 min)

```sh
cd /Users/pia/Desktop/cognition/gp2-next
T=~/Downloads/<practice-trace>.jsonl.gz
../.venv/bin/python tools/telemetry_report.py "$T" --practice            # full report + VERDICT line
../.venv/bin/python tools/telemetry_report.py "$T" --schema              # if fields show as "no field": inspect keys,
../.venv/bin/python tools/telemetry_report.py "$T" --field latency=<key> # then pin them with --field role=key
../.venv/bin/python tools/telemetry_report.py "$T" --practice --strict; echo "exit $?"   # 0 ok, 2 critical
```
For a race trace use `--race --car PING`.

## Timeline

1. Practice opens → submit **A2**; confirm the receipt validates (preflight) within 3 min.
2. After each attempt: download telemetry → analyze → apply the first matching rule below.
3. Never submit a commit that is not in the table above. Final pin by **00:20**; lock at **00:30**.

## Rules (first match wins)

| Observation in a practice attempt | Action |
| --- | --- |
| Receipt/preflight fails for A2 | submit A; if A fails too, B; if all fail, check the HF repo is public, not gated and holds `rookie.weights.npz` (not a pace problem) |
| Any wall contact/collision (solo run) | switch to **B** |
| ≥ 2 track-limit strikes in one attempt (5 = black flag) | switch to **B** |
| 1 strike | re-run once if time allows; a second strike → **B** |
| Steering `unstable=True` (reversals > 4/s with mean \|Δsteer\| > 0.02 rad, or a 2 s window > 1.5 rad) | **B** (lower speed damps oscillation) |
| Tight-corner median speed > 5.5 m/s **and** any strike | **B** |
| Latency p99 > 25 ms or max > 50 ms | same code in A/A2/B, switching does not help; keep, note it; > 100 ms fails practice → tell organizers |
| A2 pit request without a completed stop, while A completed one | **A** |
| No pit window/stop possible in practice for any candidate | keep A2 (it always requests the stop) |
| Any A2-only anomaly (unexpected pit requests, stall with nothing ahead) | **A** |
| Lap not completed within the 130 s cutoff, no strikes/contact, car kept moving | not a race risk (long lap) → keep |
| Stall (speed < 0.3 m/s > 3 s) off the launch | **B** and report the stall time |
| VERDICT CLEAN, or WARN with 0 strikes and 0 contact | keep **A2** |

## No telemetry

Receipt only: valid lap and 0 strikes → keep A2; strikes, contact or no lap → B.
Nothing at all by 00:15 → keep A2 (clean in 52/52 local laps plus robustness tests).

## Rollback

- Log every pin you submit (candidate, time, result).
- If a switch makes things worse (new strikes/contact/preflight failure), go back to the last pin with a
  clean attempt; if none was clean, B.
- After 00:20 change pins only if the current pin fails preflight.
