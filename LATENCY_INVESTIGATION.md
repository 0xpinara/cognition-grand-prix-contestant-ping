# Official latency investigation (GP2 driver_timeout) — Dec 6 2026

**Symptom.** A4C (`bf5b88e`) passed portal preflight, then official Silverstone practice ended with
`driver_timeout`: ticks 0–4 took 138, 306, 139, 255, 277 ms (0.20 s simulated). The organizers report that
Isaac's car (different team, different code) also measured ~290–300 ms per reply and timed out; his second
attempt hit `infra_error`. Practice deadline: 100 ms per full request/reply (race: 50 ms).

## Experiments (all reproducible; Linux results on Modal CPU containers, no GPU)

### 1. Full execution-path benchmark (`tools/e2e_bench.py`, matrix `tools/modal_e2e_matrix.py`)
An engine process sends JSON-lines requests (base64 320×240 Godot frame, speed, tick, phase, 4 radar
readings, situation, car_state, has_previous_frame; 301 KB) at 20 Hz to a **separate worker process** that
imports the policy's `driver:Drive`, decodes, builds the `Observation`, calls `drive()`, encodes the
action and writes it back. Round trip is measured engine-side; each worker stage is timed. 600 ticks per
run; three policies with identical payloads and images:

| Environment | Constant action (p50 / max) | Stock reference (p50 / max) | A4C (p50 / max) | Ticks > 50 ms |
| --- | --- | --- | --- | --- |
| idle 2 vCPU, pipe / tcp | 3.1 / 5.3 · 3.0 / 14.0 ms | 5.3 / 30.5 · 5.2 / 32.7 ms | 4.5 / 10.4 · 4.5 / 12.3 ms | 0 |
| 1 vCPU + 4 CPU burners, pipe / tcp | 3.2 / 5.2 · 3.3 / 30.8 ms | 5.5 / 14.7 · 5.3 / 27.8 ms | 5.0 / 32.5 · 5.0 / 16.2 ms | 0 |
| PyTorch 2.6 imported first | 2.7 / 11.5 ms | 4.6 / 7.9 ms | 4.2 / 22.7 ms | 0 |
| 0.25 vCPU | 2.9 / 5.2 ms | 5.0 / 8.2 ms | 4.7 / 8.2 ms | 0 |
| 0.25 vCPU + PyTorch + 2 burners | 2.3 / 7.6 ms | 4.3 / 11.1 ms | 3.8 / 9.7 ms | 0 |

Worker stages (idle, p50): JSON parse 0.7–0.9 ms, base64 frame decode 0.8–0.9 ms, Observation build
0.1 ms, `drive()` constant 0.003 / stock 2.2 / A4C 1.73 ms (model 1.61 ms, safety ~0.1 ms), encode
0.02 ms, write 0.03 ms. PyTorch import adds 2–3 s of startup, nothing per tick.

### 2. Thread and CPU-quota reproduction (`tools/modal_latency_quota.py`)
A4C at 0.25 vCPU on a 17-core host with NumPy 1.26 (whose OpenBLAS our thread cap does not reach) and
NumPy 2.3: per-tick max 3.7 / 2.3 ms. Per-tick NumPy work is too small to wake BLAS thread pools.

### 3. Linux x86 in-process latency (`tools/modal_latency.py`)
A4C policy p99 1.84 ms, max 7.19 ms; A4 p99 1.15, max 4.94 ms (5,000 ticks, real frames, 4 radar cars).

## Findings

**Confirmed:** in every environment we can build — separate worker, JSON + base64 transport, pipes or
TCP, CPU contention, a quarter CPU, PyTorch preloaded, unpinned BLAS threads — a policy that does no work
answers in ~3 ms, and A4C adds ~1.5 ms. No configuration produced a single tick above 50 ms. Two
different teams' drivers measured the same ~290–300 ms officially. **The 290–300 ms therefore arises
outside policy inference** (transport, worker scheduling or per-request setup in the official path).
No driver-side defect was found, so no "latency-hardened" replacement is justified by evidence.

Mechanisms consistent with a near-constant ~300 ms per reply (to be confirmed by the organizers):
1. Bandwidth-limited transport between engine and policy sandbox: ~300 KB/request at ~1 MB/s ≈ 300 ms.
2. Per-request worker/interpreter start or re-import (NumPy + runtime imports ≈ 0.1–0.3 s per start in
   our measurements) instead of one persistent worker.
3. Severe CPU starvation of the sandbox (our worst local oversubscription gave occasional 127–221 ms
   spikes, but p99 stayed ~21 ms; *every* tick at ~300 ms needs a persistent cause).

## Decisive official test (needs the portal; diagnostic branches, never race candidates)

| Order | Submit | What it tells us |
| --- | --- | --- |
| 1 | `claude/gp3-diag-constant` @ `839b1de7af020c083b0f1d0905b488af3a1f92ff` (constant action, imports only `Action`) | ~300 ms here ⇒ the official path itself costs ~300 ms (infrastructure) |
| 2 | `claude/gp3-latency-diag` @ `1f302d14451957982cfcdfc37e3f8f6e60bb49d6` (fails preflight on purpose) | receipt shows in-sandbox CPU count, cgroup quota, NumPy, preloaded modules and `drive()` wall/CPU ms |
| 3 | stock reference (template `2e364bbd32500f60cd3b542bd6ce4cfd17fde282`) | organizer-provided baseline under the same conditions |

Weights for all: `piax0x/ping-gp2-weights@2cc86791dd823feccd665ccbbd32368c1d5b5215` (ignored by test 1).

## Questions for the organizers

1. How is reply latency measured (engine send → engine receive)? Does it include frame encoding/transport?
2. Do the engine and the policy worker run on the same host? Pipe, TCP, HTTP or WebSocket? Region?
3. Is the worker one persistent process per run, or restarted per request?
4. What CPU share does the practice sandbox get, and is the Godot renderer co-located?
5. Do the logs break the ~300 ms down (queueing, transport, worker decode, policy call)?

# GP2 judged telemetry (A4C `bf5b88e`) — the race retirement and what GP3 changes

| Stage | Status | p50 (ms) | p95 (ms) | Max (ms) | Deadline misses |
| --- | --- | --- | --- | --- | --- |
| Q1 | DNF | 49.9 | 113.6 | 251.0 | 9 |
| Q2 | CLASSIFIED (101.890 s) | 48.3 | 109.9 | 251.0 | 6 |
| Q3 | DNF | 50.2 | 52.6 | 250.7 | 1 |
| Race | RETIRED | 4.4 | 5.7 | 51.7 | 1 |

**The race was lost by 1.7 ms.** One reply took 51.7 ms against the 50 ms race deadline; a worker timeout
closes the process. Every other race tick was normal: p50 4.4 / p95 5.7 ms matches our official-path
measurement of A4C (4.5 ms p50, `tools/e2e_bench.py`). So the driver was not slow in general; a single
~47 ms excursion above its normal cost ended the race. Tick-level timing is not in the released replays,
so the tick (race start, pit stop or mid-race) is unknown.

**What the driver can and cannot explain** (`tools/spike_profile.py`, `tools/modal_spike.py`, Devin's
GP3 scenario suites with 1–4 radar cars, per-tick wall time, thread CPU time and GC callbacks):
- Linux (Modal, 1 vCPU): worst in-process `drive()` 7.4 ms (A4C), 5.7 ms (G2N), 5.8 ms (8fcdaf3) over
  ~40 race scenarios each; no GC collection inside any tick; no Python or NumPy warnings.
- macOS: every tick above 5 ms had 1.5–2.8 ms of CPU time and 6–22 ms of wall time, i.e. the thread was
  descheduled; the first race tick with opponents costs 2–3.5 ms (median 1.4 ms).
- A full collection over the imported heap costs 11–26 ms on this Mac (seen in the harness); A4C froze
  the heap after `load()`, but objects the host allocates later are not covered.
- `choose_starting_tyre()` (template search, O(compounds² × pit window × laps)) costs 0.3 ms for the
  default 10-lap race but 72 ms for 80 laps (`tools/abi_check.py`). If the runner times that call like
  an action, a long race would miss the deadline at the start.

**Found afterwards — a module import inside a race tick.** `cv_planner.road_edges_near()` calls
`np.median()`, which imports `numpy.ma`, `numpy.ma.core` and `numpy.ma.extras` on its first call. The
drivers reach it only in a race: G2N-family on the first close alongside car (evasion), A4C on the first
stopped-car pass. Measured in a scripted race replay: 6.2 ms on macOS (CPU-bound, 7x a normal tick),
17–25 ms on Modal Linux, more with a cold page cache or uncompiled bytecode — a once-per-race stall that
solo qualifying never shows. Fixed in the GP3 finals by importing `numpy.ma` at module import and warming
`road_edges_near()` on a road-between-grass frame (0 modules imported in 30k timed ticks).

**Qualifying** p50 ≈ 50 ms (11× the race median with identical code) and a ~251 ms ceiling in all three
stages: the qualifying path was dominated by something other than the policy (the same driver answers in
~4.4 ms in the race). The Q1/Q3 DNFs coincide with hitting that ceiling. Question for the organizers.

**GP3 changes (all in `ping-gp3-final` / `ping-gp3-final-conservative`; driving logic unchanged):**
1. `choose_starting_tyre()` via prefix sums: bit-identical choices to the original search (oracle test
   over >1000 race_info cases), 0.6 ms worst case.
2. Race-path warm-up inside `load()` (radar traffic ahead/alongside/behind, pit statuses, missing road,
   exception fallback) followed by a full reset — actions identical with and without it.
3. `gc.freeze()` at the first timed tick and every 600 ticks (O(1)): no collection ever walks objects alive
   at those points, so pauses stay bounded however much the host allocates; cycles are still collected.
4. `np.errstate` + module-scoped RuntimeWarning filter: no warning formatting or source-line I/O mid-race.
5. Verified at race length: `tools/race_soak.py` (official JSON-lines path, scripted pit stop, 4 radar cars,
   54,000 steps as two back-to-back races, idle / hostile-NaN / quarter-CPU-with-burners profiles).

**Questions for the organizers:** tick and race lap of the 51.7 ms reply; race `total_laps` at Spa; whether
`choose_starting_tyre` is timed; what the qualifying latency includes; the race `pit_status` vocabulary
(does `not_required` ever appear before the mandatory stop is served?).
