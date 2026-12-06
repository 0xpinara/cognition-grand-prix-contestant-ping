# Team PING — Independent GP2 (Silverstone) Adversarial Audit

**Branch:** `devin/audit` (branched from `devin/optimization` at `7558e3f08bc54d3ac153318eebbaacdda462ad2f`)
**Incumbent weights:** `piax0x/ping-gp2-weights` @ `2cc86791dd823feccd665ccbbd32368c1d5b5215` (`rookie.weights.npz`, SHA-256 `a30550b34e346cc39ab75f21d924b172100571290d3481775cbc263683791d5d`, 6,926 bytes)
**Public simulator:** `Zakee47/cognition-grand-prix-sim` (`gp-sim 0.1.0`, F1TENTH ST + `PovCamera`)

> **Validation boundary:** All closed-loop multi-car and solo lap results below come from the **public F1TENTH single-track simulator (`gp-sim`) and synthetic ABI v1 multi-car harness (`tools/devin_multicar.py`)**. They do **not** replace official Godot camera rendering, official race physics (slipstream/dirty air, tyre thermal/wear dynamics, pit lane entry/exit), or portal practice validation.

---

## Executive Verdict

Claude's incumbent (`7558e3f` / Candidate A `499824a`) is clean in solo `gp-sim` laps (4/4 circuits valid, Silverstone 78.56 s), but **contains 5 race-ending failure modes** under multi-car racing, Linux x86 CPU execution, and adversarial observations:

1. **Linux x86 latency exceeded the 50 ms hard deadline** (`p99 = 15.19 ms`, `max = 59.21 ms` idle; `79.1 ms` under load) due to Python-loop overhead in `cv_planner._centerline` (93% of step time). **Fixed:** vectorized transitions cut Linux latency to `p50 = 0.78 ms`, `p99 = 1.59 ms`, `max = 11.43 ms` (**9.5x faster p99**, 0 ticks > 50 ms).
2. **Safety-layer exception fallback caused a hard rear-end collision (`t = 2.67 s`)**: a single corrupted opponent slot aborted `_drive()` and fell back to raw model output up to 4.0 m/s with no radar, no steering rate limit, and no cornering cap. **Fixed:** per-slot radar isolation + rate-limited, curvature-capped, 2.5 m/s fallback.
3. **Close-range forward blind spot (`0 < lon <= 0.58 m`)**: an overlapping car directly ahead skipped the ahead speed limiter and commanded **5.35 m/s** full acceleration into the car ahead. **Fixed:** forward overlap check for `0 < lon <= half_length` with physical lateral overlap (`abs(lat) < half_width + 0.08`) commands `0.0 m/s` without false-stopping side-by-side cars.
4. **No kinematic braking distance (collision under inverted `closing_speed_mps` sign or degraded-tyre braking)**: linear headway cap `(gap - 0.8)/0.6` collided at `1.41 m/s` into a stopped car under `3.5 m/s²` braking when `closing_speed_mps` sign was inverted. **Fixed:** grip-scaled sign-agnostic kinematic stopping bound `sqrt(2 * a_brake * grip * (gap - standstill - 0.05*v))` plus closing-speed kinematic bound.
5. **Pit-request / stuck-car pass deadlock**: `self._pit_compound is None` disabled stuck-car passing for the entire time a pit stop was queued (from lap 2 onward), freezing the car behind a stopped opponent (`17.3 s` stuck, `10.6 m` traveled vs `55.0 m` on lap 1). **Fixed:** gate stuck-car pass on `pit_status` (`in_pit`) instead of `self._pit_compound`, and reduce wait from 6 s to 3 s.

**Recommendation:** Adopt the `devin/audit` patches for GP2 submission (after confirming on portal practice). Keep `lateral_accel_mps2 = 5.0` until official Godot practice confirms zero track-limit strikes; `a_lat = 6.2` saves 2.50 s/lap on Silverstone in `gp-sim` (12/12 valid) but should only be enabled after official telemetry verifies margin.

---

## Comparison with GP1 `main` (`5a433e5`)

| Aspect | GP1 `main` (`5a433e5`) | Incumbent `7558e3f` | Patched `devin/audit` |
| --- | --- | --- | --- |
| Vision backbone | Truncated ResNet-18 (`pretrained_policy.py`) | `cv_planner._centerline` + Rookie quadratic ridge | Vectorized `_centerline` (bit-exact) + Rookie quadratic ridge |
| Gap keeping | Linear scaling `their_speed * (gap / safe_gap)`, ignores `closing_speed_mps` sign | Linear headway + closing P-term, no kinematic stopping, `lon <= 0.58m` blind spot | Grip-scaled kinematic stopping (sign-agnostic) + close-range overlap + `track_gap_m` |
| Alongside protection | None | Steering clamp + slowdown | Steering clamp + slowdown (without `lat == 0` asymmetry or side-by-side false stop) |
| Stopped car recovery | None | 6 s wait, deadlocked while pit queued | 3 s wait, works while pit queued, suppressed in pit lane |
| Pit strategy | Lap 2 request once (`if pit_requested: return False`) | Lap 2 held until served, no 2nd-stop cliff guard | Lap 2 held until served, compound desync guard + 2nd-stop cliff guard |
| Exception fallback | Raw vision action (no radar/cap) | Raw model up to 4.0 m/s (no radar/rate-limit/cap) | Per-slot radar isolation + rate-limited, curvature-capped 2.5 m/s fallback |

---

## Severity-Ranked Findings

### [CRITICAL-1] Linux x86 Latency Exceeds 50 ms Hard Deadline
- **Where:** `participants/cv_planner.py` (`_centerline`)
- **Evidence:** On idle Linux x86 (5,000 ticks, 240×320 RGB, 4 radar cars), incumbent measured `p50 = 2.542 ms`, `p95 = 8.604 ms`, `p99 = 15.189 ms`, **`max = 59.208 ms` (1 tick > 50 ms)**. Under multi-car sim load (`7a_stopped_car_lap1`), `max_step_ms = 79.1 ms`. Profiling showed 93% of step time (`3.78 ms` / `4.09 ms`) was in `_centerline`'s 37-iteration Python loop calling `np.diff(..., prepend=False, append=False)`, `np.delete`, `np.column_stack`, and `_LATERAL[in_view][[0, -1]]`.
- **Fix:** Precompute per-strip visibility bounds (`_ground_bounds`, `@lru_cache`), vectorize transition detection once across all 37 strips, and skip `np.delete`/`np.column_stack` when no small gaps exist.
- **Result:** Idle Linux x86 latency dropped to **`p50 = 0.784 ms`, `p95 = 0.906 ms`, `p99 = 1.592 ms`, `max = 11.425 ms` (0 ticks > 50 ms)** with identical `gp-sim` lap times.

### [CRITICAL-2] Unsafe Safety-Layer Exception Fallback Causes Hard Collision
- **Where:** `participants/ping_driver.py` (`drive`, `_radar`)
- **Repro:** `tools/devin_multicar.py` scenario `10_safety_exception_with_traffic` (1 radar slot raises `ZeroDivisionError` on `.valid` while a valid stopped car is 10 m ahead).
- **Incumbent result:** Hard car-to-car collision at `t = 2.67 s` because `_radar` threw, aborting `_drive()` and falling back to raw model output up to 4.0 m/s with zero radar protection.
- **Fix:** Per-slot `try/except` inside `_radar` (plus guards around `_car`/`_grip`), and a safe outer fallback that enforces steering rate limiting, curvature capping, `<= 2.5 m/s` speed cap, and guarded `Action(...)` construction.
- **Result:** Scenario `10_safety_exception_with_traffic` now passes with 0 collisions and cleanly passes the stopped car (`test_devin_audit.py::RobustnessAndFallbackTest`).

### [CRITICAL-3] Close-Range Forward Blind Spot (`0 < lon <= 0.58 m`)
- **Where:** `participants/ping_driver.py` (`_radar`, `if lon > half_length`)
- **Repro:** `OpponentReading(valid=True, longitudinal_m=0.45, lateral_m=0.05, closing_speed_mps=3.0)` at `speed=4.0 m/s`.
- **Incumbent result:** Skipped ahead-gap limiter completely; commanded **`5.345 m/s`** full acceleration into the overlapping car ahead.
- **Fix:** Handle `0 < lon <= half_length` when `abs(lat) < half_width + 0.08` (actual physical overlap) by setting `gap = 0.0, limit = 0.0`, while keeping side-by-side cars (`abs(lat) >= half_width + 0.08`) free from false emergency stops.
- **Result:** Commands `0.000 m/s` on overlap; `4_side_by_side_corner` maintains full `96.2 m` distance with 0 contacts.

### [CRITICAL-4] Missing Kinematic Braking Distance & `closing_speed_mps` Sign Fragility
- **Where:** `participants/ping_driver.py` (`_radar`)
- **Repro:** Ego at `6.5 m/s`, stopped car `12 m` ahead, realistic deceleration `3.5 m/s²`, inverted `closing_speed_mps = -v` (undocumented sign in `HANDOFF.md`).
- **Incumbent result:** Rear-end collision at tick 51 (`impact_v = 1.41 m/s`). Even in F1TENTH high-grip sim (`3b_high_closing_inverted_sign`), min bumper gap collapsed from `0.81 m` to `0.35 m`.
- **Fix:** Added grip-scaled sign-agnostic kinematic stopping bound `v_stop = sqrt(2 * max_brake_mps2 * grip * max(0, gap - standstill - 0.05*v))` plus closing-speed kinematic bound `sqrt(lead^2 + 2 * a_brake * d_avail)`.
- **Result:** Zero collisions for both `+closing` and `-closing` under `3.5 m/s²` braking and sudden lead-car braking (`test_devin_audit.py::CloseRangeAndKinematicBrakingTest`).

### [CRITICAL-5] Pit-Request / Stuck-Car Pass Deadlock
- **Where:** `participants/ping_driver.py` (`_drive`, `and self._pit_compound is None`)
- **Repro:** `tools/devin_multicar.py` scenario `7b_stopped_car_while_pitting` (stopped car ahead on lap 2 while `pit_window_open=True`).
- **Incumbent result:** Car froze behind the stopped car for `17.3 s` (`dist = 10.6 m` vs `55.0 m` on lap 1) because `self._pit_compound` is set as soon as the pit window opens on lap 2.
- **Fix:** Suppress stuck-car pass only when `situation.pit_status` indicates active pit-lane/pit-box state (`not in ("none", "", "track", "on_track", "requested", "queued")`), and lower `stuck_ticks` from 120 (6 s) to 60 (3 s).
- **Result:** `7b_stopped_car_while_pitting` travels `55.0 m` (identical to lap 1) while continuously holding `pit_request=True`.

### [HIGH-1] Curved-Road Radar Phantom Braking & Ignored `track_gap_m`
- **Where:** `participants/ping_driver.py` (`_radar`)
- **Repro:** Car at `(lon=8.0, lat=2.8, track_gap_m=25.0)` while ego has mild `steer=0.08–0.15 rad`.
- **Incumbent result:** `0.5 * tan(steer)/0.33 * lon^2` projected out to 15 m and clipped to `3.0 m`, matching `lat=2.8 m` and phantom-braking from `5.0 -> 3.30 m/s` on a car 25 m away along the track.
- **Fix:** Cap parabolic path projection to `lon_proj = min(lon, 3.5)` and `±1.5 m` lateral, and filter out cars on distant track segments when `track_gap_m` is populated (`track_gap > radar_range_m` or `track_gap < -(half_length + 1.0)`).
- **Result:** Zero phantom braking (`free = 4.537 m/s`, `with_opp = 4.537 m/s`).

### [HIGH-2] Pit Strategy Cliff Exposure at High Degradation & Compound Desync
- **Where:** `participants/ping_driver.py` (`_pit`)
- **Evidence:** Pitting on lap 2 of a 10-lap Silverstone race (`470.9 m`) forces an 8-lap final stint on `hard` tyres. At `track_degradation >= 1.5`, projected 8-lap wear is `1.04` (exceeding `cliff_wear = 0.88`), yet `if not must: return False, None` prevented any second stop. Also, if `self._pit_compound == compound`, it was never re-selected.
- **Fix:** Added emergency second-stop trigger when `window and wear >= spec["cliff_wear"] + 0.04 and (total - lap) >= 2`, and forced compound re-selection if `must and self._pit_compound == compound`.

### [HIGH-3] Cornering Speed Cap Lagged Behind Target Steering on Turn-In
- **Where:** `participants/ping_driver.py` (`_drive`)
- **Issue:** Curvature cap used rate-limited `steer` (max 0.15 rad/tick) instead of `max(abs(steer), abs(steer_target))`, delaying corner-entry braking by 2–3 ticks (0.10–0.15 s) on tight hairpins.
- **Fix:** Compute cornering cap from `eff_steer = max(abs(steer), abs(steer_target))`. Zero lap-time regression on all 4 `gp-sim` circuits (`78.56 s` Silverstone).

### [MEDIUM-1] Camera Obstruction Sensitivity in `cv_planner._centerline` (Architectural Risk)
- **Where:** `participants/cv_planner.py` (`_centerline`)
- **Evidence:** Placing a red opponent car 2 m ahead on the right half of the lane cuts detected centerline length from 37 strips to 4 strips and produces a `+0.132 rad` spurious left swerve. Full near-view occlusion drops centerline length to 0.
- **Assessment:** Inherent to the grey-pixel segmentation used by the frozen `rookie.weights.npz` checkpoint. In closed-loop `5_camera_obstruction`, radar gap-keeping (`> 1.6 m` bumper gap) kept the driver safe (0 collisions, 0 excursions), but this remains the #1 perception risk to monitor in official Godot portal practice.

### [MEDIUM-2] Stale Episode State Across `tick == 0` Restarts
- **Where:** `participants/ping_driver.py` (`_drive`)
- **Issue:** Reusing a `Driver` instance across runs leaked `_steer`, `_pit_compound`, `_held`, and `_pass_side` into `tick == 0`.
- **Fix:** Track `_last_tick` and call `_reset_state()` whenever `tick == 0 and self._last_tick > 0`.

---

## Measured Performance Comparisons

### 1. Linux x86 Idle Latency (5,000 ticks, 240×320 RGB, 4 radar cars, `situation` + `car_state`)

| Metric | Incumbent (`7558e3f`) | Patched (`devin/audit`) | Improvement |
| --- | --- | --- | --- |
| p50 | 2.542 ms | **0.784 ms** | 3.2x faster |
| p95 | 8.604 ms | **0.906 ms** | 9.5x faster |
| p99 | 15.189 ms | **1.592 ms** | 9.5x faster |
| max | 59.208 ms (**>50 ms!**) | **11.425 ms** | 5.2x lower |
| ticks > 50 ms | **1** | **0** | Hard deadline safe |

### 2. Synthetic Multi-Car Stress Harness (`tools/devin_multicar.py`, Silverstone)

| Scenario | Incumbent (`7558e3f`) | Patched (`devin/audit`) |
| --- | --- | --- |
| `1_crowded_start` | PASS (`col=0, exc=0, dist=36.8m`) | PASS (`col=0, exc=0, dist=36.8m`) |
| `2_sudden_braking` | PASS (`col=0, stuck=5.3s`) | PASS (`col=0, stuck=2.2s`) |
| `3a_high_closing_stopped` | PASS (`col=0, stuck=5.8s`) | PASS (`col=0, stuck=3.0s`) |
| `3b_high_closing_inverted_sign` | PASS (`col=0, gap=0.35m` — **collides at 3.5 m/s²**) | PASS (`col=0`, **0 collisions at 3.5 m/s²**) |
| `4_side_by_side_corner` | PASS (`col=0, dist=96.2m`) | PASS (`col=0, car=0, dist=96.2m, gap=0.093m`) |
| `5_camera_obstruction` | PASS (`col=0, exc=0, dist=50.7m`) | PASS (`col=0, exc=0, dist=50.7m`) |
| `6_curved_road_radar` | PASS (`col=0, exc=0, dist=55.6m`) | PASS (`col=0, exc=0, dist=55.6m`) |
| `7a_stopped_car_lap1` | PASS (`max=79.1ms >50ms!`) | PASS (`col=0, dist=55.0m, max=13.6ms`) |
| `7b_stopped_car_while_pitting` | **DEADLOCK** (`stuck=17.3s, dist=10.6m`) | **PASS** (`col=0, dist=55.0m, pit_req=440`) |
| `8_degraded_tyres_damage` | PASS (`col=0, exc=0, dist=53.0m`) | PASS (`col=0, exc=0, dist=53.0m`) |
| `9_malformed_stale_obs` | PASS (`col=0, exc=0, dist=38.0m`) | PASS (`col=0, exc=0, dist=38.1m`) |
| `10_safety_exception_with_traffic` | **FAIL: COLLISION (`t=2.67s`)** | **PASS** (`col=0, exc=0, dist=14.8m`) |

### 3. Public-Simulator Solo Laps (`gp-sim`, seeds 0–2, 0 excursions)

| Configuration | Silverstone | Spielberg | Spa | Zandvoort | Valid |
| --- | --- | --- | --- | --- | --- |
| Incumbent (`7558e3f`, `a_lat=5.0`) | 78.56 s | 56.00 s | 91.16 s | 59.80 s | 4/4 |
| Patched (`devin/audit`, `a_lat=5.0`) | 78.56 s | 56.00 s | 91.16 s | 59.80 s | **12/12** |
| Sweep candidate (`a_lat=6.2`, not default) | 76.06 s (−2.50 s) | 54.67 s (−1.33 s) | 89.19 s (−1.97 s) | 57.64 s (−2.16 s) | **12/12** |

---

## Reproducible Verification Commands

```sh
python -m unittest test_ping_driver test_tyre_strategy test_devin_audit -v
python tools/check_static.py /path/to/weights-incumbent
python tools/devin_multicar.py /path/to/weights-incumbent --track Silverstone
```
