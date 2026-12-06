# Integrating Devin patches into candidate A3

Owner: Claude (integration/release). Frozen and never modified: `ping-gp2` (A), `ping-gp2-conservative`
(B), `ping-gp2-a2` (A2), `ping-gp2-a2-conservative` (A2C). Integration happens only on
`integration/a3`, whose driver code starts byte-identical to A2.

## Per patch (Devin 1 `devin/audit` safety fixes, one commit at a time)

1. `git fetch team && git log --oneline integration/a3..team/devin/audit`
2. **Review** `git show <sha>` against this checklist — reject on any "no":
   - uses only documented observation fields; handles them missing or malformed;
   - numpy/stdlib only; no per-tick file I/O, logging, network, environment variables or large allocations;
   - does not change pace defaults or pit semantics unless that is the stated purpose;
   - adds or updates unit tests for the behaviour it changes;
   - touches no frozen branch, no weights, no dataset, no credentials.
3. `git cherry-pick -x <sha>` onto `integration/a3` (resolve conflicts in favour of A2 behaviour unless
   the patch intends the change).
4. **Gates** (all must pass):
   ```sh
   ../.venv/bin/python -m unittest test_ping_driver test_tyre_strategy test_telemetry_report
   ../.venv/bin/python tools/check_static.py ../weights-rookie-godot
   ../.venv/bin/python tools/compare_candidates.py --candidate A2=ping-gp2-a2 \
       --candidate A2C=ping-gp2-a2-conservative --candidate A3=integration/a3 --tier quick   # ~10 min
   ../.venv/bin/python tools/compare_candidates.py ... --tier full                            # ~35 min, if time
   ```
   The A3 row must read **PASS**: tests + static ok, policy p99 ≤ 5 ms and max ≤ 25 ms, no lap valid
   for A2 that A3 loses, no safety scenario A2 passes that A3 fails. The scenario the patch targets
   should flip from ✗ to a positive gap (that is the evidence the fix works).
5. **Fail** → `git reset --hard HEAD~1` on `integration/a3` only, send Devin the `summary.md`.
6. **Pass** after the last accepted patch → publish and verify the exact revision:
   ```sh
   git push team <sha>:refs/heads/ping-gp2-a3          # new frozen branch
   tools/verify_pinned.sh <sha>                          # anonymous fetch + HF + static + load + lap
   ```
   Add the four garage fields to DECISION.md and RESULTS.md. Weights stay at
   `piax0x/ping-gp2-weights@2cc86791…` unless the patch ships new weights (then upload to a new HF
   revision and pass it to `verify_pinned.sh`).
7. If a fix also needs a conservative twin, cherry-pick the same commits onto a branch from A2C and
   gate it the same way.

## Cut-off rule for GP2

An A3 is offered only if its quick gate passed and `verify_pinned.sh` printed `VERIFIED` by **00:10
PST**; otherwise A2 (and A2C as fallback) stand for GP2 and A3 continues for GP3.

## Devin 2 challengers

See CHALLENGER.md: the same `compare_candidates.py` gate plus `tools/eval_driver_offline.py` on the
official Godot frames. A challenger replaces the incumbent model only with a PASS gate and better
offline metrics on the train-split circuits; the held-out Zandvoort numbers are reported once at the
end, never used for tuning.
