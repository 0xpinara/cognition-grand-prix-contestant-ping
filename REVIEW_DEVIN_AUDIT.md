# Independent review of `devin/audit` (184278f) and `devin/audit-conservative` (ac7fcac)

Reviewer: Claude (integration). Base of both Devin commits: `7558e3f` = candidate **A** + HANDOFF.md,
so they do **not** contain A2 (`c0dd54b`). `ac7fcac` differs from `184278f` only in pace 1.0/1.0.

## Verified independently

| Claim | Check | Result |
| --- | --- | --- |
| Vectorised `_centerline` is bit-exact | old vs new on 2,400 frames: train-split Godot frames from map_reference, recovery, race_grid, race_traffic_tyrewear, crash_recovery, corner, plus darkened ×0.65, noise σ=10 and 160×120 versions | **0 mismatches**, ~1.9× faster on this M2 under load |
| Exception fallback no longer drops radar | per-slot `try/except` in `_radar`, fallback rate-limited, curvature-capped, ≤ 2.5 m/s | correct by inspection; `L7` scenario below |
| Close-range blind spot fixed | `0 < lon ≤ half_length` with `|lat| < half_width + 0.08` → limit 0 | correct |
| Kinematic stopping bound | `sqrt(2·3.2·grip·(gap − 0.8 − 0.05·v))` plus closing-speed bound | correct; more conservative following (≈5 m gap at 5 m/s vs ≈3.8 m in A2) |
| Tick-0 state reset, turn-in cornering cap, capped curved-path projection | inspection | correct |

## Regressions relative to A2 (A2 improvements lost because Devin branched from A)

1. **Pit requirement depends on `race_info` flags again.** `must = (mandatory_pit and not served) or
   (mandatory_two_compounds and not satisfied)`. If race_info marks the stop optional, DEVIN never pits;
   organizer rule: a car that never pits scores zero. A2 always makes one stop. *(critical edge case)*
2. **No stop detection by compound change.** DEVIN relies on `mandatory_stop_served` /
   `compounds_used`; with its new compound re-selection, a lagging flag can keep the request alive after
   the stop. A2 marks the stop done as soon as the compound changes.
3. **Stuck pass gated on a deny-list of `pit_status` strings** (`not in ("none", "", "track",
   "on_track", "requested", "queued")`). Any other official value (e.g. "racing", "out", "window_open")
   disables the stopped-car pass permanently → the deadlock A2 fixed returns. *(critical if the string
   differs)*
4. **New dependency on the sign of `track_gap_m`** (undocumented): cars with
   `track_gap < −(half_length + 1)` are ignored. If the official sign is "positive = behind", every car
   ahead farther than ~1.6 m would be ignored by the radar. *(critical if inverted)*
5. A2's three unit tests and `tools/perturb_entry.py` are absent (no behaviour impact).

## Integration candidate A3 (`37ccd39`, branch `ping-gp2-a3`) and A3C (`c3937f9`)

Devin's commit cherry-picked onto A2 + release tooling, with conflicts resolved as:
- pit: A2's always-one-stop + compound-change stop detection, **plus** Devin's cliff-emergency second stop;
- stuck pass: suppressed only when `pit_status` positively names a pit-lane/box state (`lane`, `box`,
  `servic`, `pitting`, `in_pit`, `entering`, `exiting`); while a stop is merely requested it waits 3×
  `stuck_ticks` (9 s) instead of being disabled; Devin's test updated for the 3× wait;
- `track_gap_m` filter made sign-agnostic: ignore only `|track_gap| > radar_range`.
Everything else is Devin's code unchanged. 53 unit tests pass (`test_ping_driver` 25 incl. A2's pit and
stuck-pass tests, `test_devin_audit` 13, `test_tyre_strategy` 4, `test_telemetry_report` 11); static
check passes.

## Remaining risks (shared by all candidates; Devin's ongoing work)

Camera obstruction of the traced road by cars ahead (dataset: traffic frames see 4.5 m of road vs 10 m),
track-edge awareness during the stopped-car pass, pit-entry behaviour (not simulated locally), and
tyre strategy at high degradation. Dataset inspection (train split) also shows race starts are the
weakest perception case (steering MAE 0.139 rad, 6.1 % wrong-turn, road ends < 5 m in 66 % of frames)
and the model exceeds the teacher's 3.2 m/s crash-recovery speed by ~0.8 m/s.

## Review of `devin/audit-next` (49a618d) — basis of final candidate A4

Base: `devin/audit` (184278f), so it does not contain A2/A3/A3b. Independently checked:

| Item | Finding |
| --- | --- |
| Compound-flicker pit abort in A3/A3b | **Confirmed real** (A3b's stop slipped to lap 6 in the flicker sequence). audit-next confirms a stop only after 5 consecutive ticks on a new compound or the requested compound on fresh tyres (wear < 0.08) — correct. |
| Radar-guided occlusion recovery (`_centerline(..., occluders)`) | Only active when radar reports a valid car 0.9–10.5 m ahead; with no cars, features are bit-identical to the previous tracer (0/2,100 mismatches). |
| Road-bounded passing (`road_edges_near`) | Used only inside the stopped-car pass; picks the side with more visible road and cancels steering toward an edge closer than 0.22 m. |
| Sign-agnostic `track_gap_m` filter | Adopted (`|track_gap| ≤ radar range`); 0 collisions under all 6 sign conventions. |
| High-degradation pit split | First stop moves to ~40 % of the race when degradation ≥ 1.5 (still well before the last window lap). |
| Mandatory pit with contradictory metadata | **Not preserved** — `must` still requires `race_info["mandatory_pit"]`; with the stop marked optional it only pitted on lap 7 when wear crossed the cliff. Fixed in A4. |
| Unknown `pit_status` | **Treated as on-track** (pass after 3 s). A4: unknown → 18 s; window states ("open", "closed", ...) and on-track states keep 3 s; pit-lane states never pass. |
