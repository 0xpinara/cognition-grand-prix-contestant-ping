"""Independent adversarial verification tests for PING GP2 driver (devin/audit).

Tests race-ending failure modes uncovered during the independent audit:
- Close-range forward blind spot (0 < lon <= half_length) vs side-by-side clearance
- Kinematic braking under realistic deceleration (3.5 m/s^2) with both + and - closing_speed_mps signs
- Sudden braking by a lead car
- Curved-road radar phantom braking & track_gap_m filtering
- Pit-request / stuck-car pass deadlock and in-pit suppression
- Per-slot radar exception isolation and safe outer exception fallback
- Episode state reset on tick == 0
- Pit state machine compound desync and high-degradation second-stop cliff protection
- Lookahead cornering cap on corner entry
- Malformed/NaN/Inf/reordered radar slots
"""

import math
import unittest

import numpy as np

from participants.ping_driver import (
    CAR_LENGTH_M,
    MAX_SPEED_MPS,
    MAX_STEER_RAD,
    Driver,
    SafetyConfig,
    plan_pit_lap,
)
from simulation.grand_prix.policy import Action, CarState, Observation, OpponentReading, RaceSituation

FRAME = np.full((240, 320, 3), 96, dtype=np.uint8)
FRAME[:100] = (90, 140, 200)
RACE_INFO = {
    "total_laps": 10,
    "pit_window_start_lap": 2,
    "pit_window_end_lap": 9,
    "track_length_m": 470.9,
    "track_degradation": 1.0,
    "mandatory_pit": True,
    "mandatory_two_compounds": True,
}


class StubDriver(Driver):
    def __init__(self, output, config=None):
        super().__init__(config or SafetyConfig(pace=1.0, race_pace=1.0))
        self.output = output

    def _model(self, observation):
        return self.output


def opp(lon, lat, *, valid=True, closing=0.0, track_gap=0.0):
    return OpponentReading(
        valid=valid,
        range_m=math.hypot(lon, lat),
        longitudinal_m=lon,
        lateral_m=lat,
        side=1 if lat >= 0 else -1,
        track_gap_m=track_gap,
        closing_speed_mps=closing,
        length_m=0.58,
        width_m=0.31,
    )


def obs(opponents=(), *, speed=4.0, tick=10, situation=None, car_state=None, tyre_wear=None):
    slots = tuple(opponents) + (OpponentReading(),) * (4 - len(opponents))
    return Observation(
        FRAME, speed, tick, "race",
        tyre_wear=tyre_wear, situation=situation, opponents=slots, car_state=car_state,
    )


def sit(lap=2, *, window=True, served=False, compound="medium", used=("medium",),
        grip=1.0, pit_status="none", total_laps=10, deg=1.0):
    return RaceSituation(
        position=4, lap=lap, total_laps=total_laps, gap_ahead_m=None, gap_behind_m=None,
        grip_fraction=grip, pit_window_open=window, pit_status=pit_status, pit_requested=False,
        mandatory_stop_served=served, tyre_compound=compound, compounds_used=used,
        track_degradation=deg, two_compound_satisfied=len(set(used)) >= 2,
    )


class CloseRangeAndKinematicBrakingTest(unittest.TestCase):
    def test_close_range_overlap_brakes_to_zero(self):
        policy = StubDriver((0.0, 5.0))
        action = policy.drive(obs([opp(0.45, 0.05, closing=3.0)], speed=4.0))
        self.assertEqual(action.target_speed_mps, 0.0)

    def test_side_by_side_clear_laterally_does_not_emergency_stop(self):
        policy = StubDriver((0.0, 4.0))
        action = policy.drive(obs([opp(0.20, 0.48, closing=0.0)], speed=4.0))
        self.assertGreater(action.target_speed_mps, 3.0)

    def test_kinematic_braking_stops_cleanly_for_both_closing_signs(self):
        for invert in (False, True):
            policy = StubDriver((0.0, 6.5))
            v, gap = 6.5, 12.0
            dt, a_brake = 0.05, 3.5
            for tick in range(200):
                lon = gap + CAR_LENGTH_M
                closing = -v if invert else v
                action = policy.drive(obs(
                    [opp(lon, 0.0, closing=closing, track_gap=lon)],
                    speed=v, tick=tick, situation=sit(lap=3, grip=0.75),
                ))
                if action.target_speed_mps < v:
                    v = max(action.target_speed_mps, v - a_brake * dt)
                else:
                    v = min(action.target_speed_mps, v + 3.0 * dt)
                gap -= v * dt
                self.assertGreater(gap, 0.0, f"Collision with invert={invert} at tick={tick}")

    def test_sudden_braking_lead_car_avoids_collision(self):
        policy = StubDriver((0.0, 5.5))
        v_ego, v_lead, gap = 5.0, 5.0, 4.8
        dt, a_brake = 0.05, 3.5
        for tick in range(160):
            if tick >= 10:
                v_lead = max(0.2, v_lead - 5.0 * dt)
            lon = gap + CAR_LENGTH_M
            action = policy.drive(obs(
                [opp(lon, 0.0, closing=v_ego - v_lead, track_gap=lon)],
                speed=v_ego, tick=tick, situation=sit(lap=3, grip=0.85),
            ))
            if action.target_speed_mps < v_ego:
                v_ego = max(action.target_speed_mps, v_ego - a_brake * dt)
            else:
                v_ego = min(action.target_speed_mps, v_ego + 3.0 * dt)
            gap += (v_lead - v_ego) * dt
            self.assertGreater(gap, 0.0, f"Rear-end collision on sudden braking at tick={tick}")


class CurvedRoadAndPhantomBrakingTest(unittest.TestCase):
    def test_distant_track_segment_car_does_not_phantom_brake(self):
        policy = StubDriver((0.08, 5.0))
        policy._steer = 0.08
        free = policy.drive(obs([], speed=5.0, tick=10)).target_speed_mps
        with_far_car = policy.drive(
            obs([opp(8.0, 2.8, closing=4.0, track_gap=25.0)], speed=5.0, tick=11)
        ).target_speed_mps
        self.assertAlmostEqual(with_far_car, free, places=5)


class PitAndStuckPassTest(unittest.TestCase):
    def test_stuck_pass_not_deadlocked_while_pit_requested(self):
        policy = StubDriver((0.0, 4.0))
        policy.choose_starting_tyre(RACE_INFO)
        blocked = obs([opp(1.5, 0.0)], speed=0.0, tick=10, situation=sit(lap=2, window=True, served=False))
        for i in range(policy.config.stuck_ticks + 1):
            action = policy.drive(obs(
                [opp(1.5, 0.0)], speed=0.0, tick=10 + i,
                situation=sit(lap=2, window=True, served=False),
            ))
        self.assertTrue(action.pit_request)
        self.assertLess(action.steering_rad, -0.2)
        self.assertAlmostEqual(action.target_speed_mps, policy.config.pass_creep_mps)

    def test_stuck_pass_suppressed_when_in_pit_lane(self):
        policy = StubDriver((0.0, 4.0))
        for i in range(policy.config.stuck_ticks + 10):
            action = policy.drive(obs(
                [opp(1.5, 0.0)], speed=0.0, tick=10 + i,
                situation=sit(lap=2, window=True, served=False, pit_status="in_pit"),
            ))
        self.assertEqual(action.steering_rad, 0.0)

    def test_pit_reselects_compound_if_desynced_and_triggers_cliff_second_stop(self):
        policy = StubDriver((0.0, 4.0))
        policy.choose_starting_tyre(RACE_INFO)
        # Force desync: _pit_compound matches current compound while mandatory stop unserved.
        policy._pit_compound = "medium"
        action = policy.drive(obs([], situation=sit(lap=2, compound="medium", used=("medium",), served=False)))
        self.assertTrue(action.pit_request)
        self.assertNotEqual(action.pit_compound, "medium")

        # After mandatory stop served, emergency 2nd stop triggers if wear > cliff + 0.04 with >=2 laps left.
        served_sit = sit(lap=7, total_laps=10, compound="hard", used=("medium", "hard"), served=True, deg=1.8)
        ok_wear = policy.drive(obs([], situation=served_sit, car_state=CarState(tyre_wear=0.70, tyre_compound="hard")))
        self.assertFalse(ok_wear.pit_request)
        cliff_wear = policy.drive(obs([], situation=served_sit, car_state=CarState(tyre_wear=0.93, tyre_compound="hard")))
        self.assertTrue(cliff_wear.pit_request)


class RobustnessAndFallbackTest(unittest.TestCase):
    def test_broken_radar_slot_does_not_blind_other_valid_slots(self):
        class Broken:
            @property
            def valid(self):
                raise ZeroDivisionError("corrupted slot")

        policy = StubDriver((0.0, 5.0))
        action = policy.drive(obs([Broken(), opp(1.3, 0.0, closing=4.0)], speed=4.0))
        self.assertEqual(action.target_speed_mps, 0.0)

    def test_outer_fallback_rate_limits_steer_and_caps_speed(self):
        class ExplodingRadarDriver(StubDriver):
            def _radar(self, *args, **kwargs):
                raise RuntimeError("unexpected radar failure")

        policy = ExplodingRadarDriver((0.4, 6.0))
        policy.choose_starting_tyre(RACE_INFO)
        action = policy.drive(obs([], speed=5.0, tick=10, situation=sit(lap=3)))
        self.assertIsInstance(action, Action)
        self.assertAlmostEqual(action.steering_rad, policy.config.steer_rate_rad)
        self.assertLessEqual(action.target_speed_mps, 2.5)
        self.assertTrue(action.pit_request)

    def test_tick_zero_resets_episode_state(self):
        policy = StubDriver((0.15, 4.0))
        policy._last_tick = 200
        policy._steer = 0.4
        policy._pit_compound = "hard"
        policy._pass_side = -1
        policy._held = 50
        action = policy.drive(obs([], speed=0.0, tick=0))
        self.assertAlmostEqual(action.steering_rad, 0.15)
        self.assertIsNone(policy._pit_compound)
        self.assertEqual(policy._pass_side, 0)
        self.assertEqual(policy._held, 0)

    def test_lookahead_cornering_cap_brakes_on_first_turn_in_tick(self):
        policy = StubDriver((0.4, 6.0))
        # First tick: rate-limited steer is only 0.15, but target steer is 0.4 -> cap must already apply!
        action = policy.drive(obs([], speed=5.0, tick=10))
        self.assertLess(action.target_speed_mps, 2.5)

    def test_nan_inf_and_shuffled_slots_never_fail(self):
        policy = StubDriver((0.0, 5.0))
        bad = OpponentReading(
            valid=True, range_m=float("nan"), longitudinal_m=float("inf"),
            lateral_m=float("-inf"), closing_speed_mps=float("nan"),
            length_m=float("nan"), width_m=float("nan"),
        )
        good = opp(1.8, 0.0, closing=2.0)
        for order in ([bad, good], [good, bad]):
            action = policy.drive(obs(order, speed=4.0))
            self.assertTrue(math.isfinite(action.steering_rad))
            self.assertTrue(0.0 <= action.target_speed_mps <= MAX_SPEED_MPS)
            self.assertLess(action.target_speed_mps, 2.0)

    def test_camera_occlusion_recovery_bridges_colored_opponent(self):
        from participants.cv_planner import _centerline
        frame = np.full((240, 320, 3), 96, dtype=np.uint8)
        frame[:100] = (90, 140, 200)
        frame[100:, :40] = (48, 110, 52)
        frame[100:, 280:] = (48, 110, 52)
        occ = frame.copy()
        occ[115:190, 125:195] = (220, 25, 25)  # bright red opponent 2m dead ahead
        x_raw, _ = _centerline(occ)
        x_rec, y_rec = _centerline(occ, occluders=((2.0, 0.0, 0.29, 0.155),))
        self.assertLess(len(x_raw), 10)
        self.assertGreaterEqual(len(x_rec), 35)
        self.assertLess(float(np.max(np.abs(y_rec[1:]))), 0.05)

    def test_stopped_car_pass_chooses_wider_road_side_near_boundary(self):
        # Asymmetric road: green grass on right (cols 180..320), wide grey road on left (cols 0..180).
        frame = np.full((240, 320, 3), 96, dtype=np.uint8)
        frame[:100] = (90, 140, 200)
        frame[100:, 180:] = (48, 110, 52)
        policy = StubDriver((0.0, 4.0))
        # Blocker is slightly left (+0.10m), so naive lat-only logic would pass RIGHT (-1) into grass.
        blocker = opp(1.2, 0.10)
        for t in range(policy.config.stuck_ticks + 5):
            action = policy.drive(Observation(frame, 0.0, 10 + t, "race", opponents=(blocker,)))
        self.assertEqual(policy._pass_side, 1)
        self.assertGreater(action.steering_rad, 0.1)

    def test_high_degradation_shifts_pit_lap_to_avoid_cliff(self):
        from participants.ping_driver import plan_pit_lap
        base_info = {"total_laps": 10, "pit_window_start_lap": 2, "pit_window_end_lap": 9, "track_degradation": 1.0}
        high_info = {**base_info, "track_degradation": 1.5}
        self.assertEqual(plan_pit_lap(base_info), 2)
        self.assertEqual(plan_pit_lap(high_info), 4)

    def test_inverted_track_gap_still_triggers_braking(self):
        policy = StubDriver((0.0, 5.0))
        car = opp(2.0, 0.0, closing=-4.0, track_gap=-2.0)
        action = policy.drive(obs([car], speed=4.0))
        self.assertLess(action.target_speed_mps, 1.8)

    def test_unknown_pit_status_does_not_block_stuck_pass(self):
        policy = StubDriver((0.0, 4.0))
        sit = RaceSituation(3, 2, 10, None, None, 1.0, True, "open", False, False, "medium", 2.0, ("medium",))
        blocker = opp(1.3, 0.0)
        for t in range(policy.config.stuck_ticks + 5):
            action = policy.drive(obs([blocker], speed=0.0, tick=10 + t, situation=sit))
        self.assertGreater(abs(action.steering_rad), 0.2)

    def test_one_tick_compound_flicker_does_not_abort_mandatory_pit(self):
        policy = StubDriver((0.0, 4.0))
        policy.choose_starting_tyre({"total_laps": 10, "pit_window_start_lap": 2, "mandatory_pit": True, "mandatory_two_compounds": True})
        s_soft = RaceSituation(3, 2, 10, None, None, 1.0, True, "none", False, False, "soft", 2.0, ("soft",))
        s_flicker = RaceSituation(3, 2, 10, None, None, 1.0, True, "none", False, False, "medium", 2.0, ("soft",))
        a1 = policy.drive(obs([], speed=4.0, tick=10, situation=s_soft, tyre_wear=0.25))
        self.assertTrue(a1.pit_request)
        # 1-tick flicker to medium while wear is still high must NOT permanently latch _stop_done.
        policy.drive(obs([], speed=4.0, tick=11, situation=s_flicker, tyre_wear=0.25))
        a3 = policy.drive(obs([], speed=4.0, tick=12, situation=s_soft, tyre_wear=0.25))
        self.assertFalse(policy._stop_done)
        self.assertTrue(a3.pit_request)
        # Genuine stop (requested compound + fresh tyres wear < 0.08) latches _stop_done cleanly.
        s_served = RaceSituation(3, 3, 10, None, None, 1.0, True, "none", False, False, a1.pit_compound, 0.0, ("soft", a1.pit_compound))
        a4 = policy.drive(obs([], speed=4.0, tick=13, situation=s_served, tyre_wear=0.01))
        self.assertTrue(policy._stop_done)
        self.assertFalse(a4.pit_request)


if __name__ == "__main__":
    unittest.main()


class A4GuaranteesTest(unittest.TestCase):
    """A4: always one stop despite contradictory race_info; unknown pit_status not assumed safe."""

    def test_stops_even_when_race_info_marks_the_stop_optional(self):
        policy = StubDriver((0.0, 4.0))
        policy.choose_starting_tyre({**RACE_INFO, "mandatory_pit": False, "mandatory_two_compounds": False})
        action = policy.drive(obs([], situation=sit(lap=2, window=True, served=False)))
        self.assertTrue(action.pit_request)
        self.assertNotEqual(action.pit_compound, "medium")

    def test_stops_with_no_race_info_at_all(self):
        policy = StubDriver((0.0, 4.0))                 # choose_starting_tyre never called
        action = policy.drive(obs([], situation=sit(lap=3, window=True, served=False)))
        self.assertTrue(action.pit_request)

    def _steer_after(self, ticks, status):
        policy = StubDriver((0.0, 4.0))
        for i in range(ticks):
            action = policy.drive(obs([opp(1.5, 0.0)], speed=0.0, tick=10 + i,
                                      situation=sit(lap=1, window=False, served=False, pit_status=status)))
        return action.steering_rad

    def test_unknown_status_waits_six_times_longer_but_never_deadlocks(self):
        n = StubDriver((0.0, 4.0)).config.stuck_ticks
        self.assertEqual(self._steer_after(3 * n + 1, "mystery_state"), 0.0)
        self.assertNotEqual(self._steer_after(6 * n + 1, "mystery_state"), 0.0)

    def test_known_on_track_status_keeps_the_fast_recovery(self):
        n = StubDriver((0.0, 4.0)).config.stuck_ticks
        self.assertNotEqual(self._steer_after(n + 1, "racing"), 0.0)

    def test_pit_lane_status_never_passes(self):
        n = StubDriver((0.0, 4.0)).config.stuck_ticks
        for status in ("pit_lane", "in_box", "servicing", "pit_entry", "pit_exit"):
            self.assertEqual(self._steer_after(8 * n, status), 0.0, status)


class TestGP3PredictiveRacecraftAndZeroBlas(unittest.TestCase):
    """GP3 predictive collision avoidance, inward-drift evasion, rear lane-hold, and zero-BLAS predict."""

    def test_predictive_cut_in_brakes_before_corridor_entry(self):
        policy = StubDriver((0.0, 4.5))
        # Opponent 3.0m ahead moving rapidly inward from lat=0.80 -> 0.65 (v_lat = -1.5 m/s over 2 ticks)
        policy.drive(obs([opp(3.1, 0.80, closing=1.5)], speed=4.2, tick=10))
        a2 = policy.drive(obs([opp(3.0, 0.70, closing=1.5)], speed=4.2, tick=11))
        a3 = policy.drive(obs([opp(2.9, 0.60, closing=1.5)], speed=4.2, tick=12))
        self.assertLess(a3.target_speed_mps, 3.6)

    def test_inward_drift_alongside_evades_away_from_opponent(self):
        policy = StubDriver((0.0, 4.0))
        # Opponent alongside on left (lat > 0) drifting inward toward ego
        policy.drive(obs([opp(0.2, 0.56)], speed=3.5, tick=10))
        policy.drive(obs([opp(0.2, 0.49)], speed=3.5, tick=11))
        act = policy.drive(obs([opp(0.2, 0.42)], speed=3.5, tick=12))
        self.assertLess(act.steering_rad, -0.02)

    def test_rear_faster_approacher_clamps_lane_change_toward_attacker(self):
        policy = StubDriver((0.20, 4.0))
        # Faster opponent approaching on left rear (lat > 0, lon < -half_length)
        policy.drive(obs([opp(-1.8, 0.65, closing=1.5)], speed=3.0, tick=10))
        act = policy.drive(obs([opp(-1.6, 0.65, closing=1.5)], speed=3.0, tick=11))
        self.assertLessEqual(act.steering_rad, 0.05)

    def test_zero_blas_predict_matches_matmul(self):
        from participants.rookie_policy import Policy, _basis
        rng = np.random.default_rng(7)
        center = rng.normal(size=27)
        scale = rng.uniform(0.5, 2.0, size=27)
        weights = rng.normal(size=(379, 2))
        pol = Policy(center, scale, weights)
        f, r = rng.normal(size=27), rng.normal(size=27)
        steer, speed = pol.predict(f, r)
        n = _basis(f, center, scale) @ weights
        m = _basis(r, center, scale) @ weights
        self.assertAlmostEqual(steer, float(np.clip((n[0] - m[0]) * 0.5, -0.4, 0.4)), places=10)
        self.assertAlmostEqual(speed, float(np.clip((n[1] + m[1]) * 0.5, 1.0, 5.4)), places=10)

class GP3AdaptiveLimitsTest(unittest.TestCase):
    def test_grip_scales_top_speed_and_race_uses_race_limits(self):
        from participants.ping_driver import SafetyConfig
        cfg = SafetyConfig(pace=2.0, max_speed_mps=8.0, race_max_speed_mps=7.0, grip_vmax=True)
        solo = StubDriver((0.0, 5.4)); solo.config = cfg
        fresh = solo.drive(obs([], speed=7.0, tick=10, phase="practice") if "phase" in obs.__code__.co_varnames else obs([], speed=7.0, tick=10))
        self.assertLessEqual(fresh.target_speed_mps, 8.0 + 1e-9)
        worn = StubDriver((0.0, 5.4)); worn.config = cfg
        low = worn.drive(obs([], speed=7.0, tick=10, situation=sit(lap=1, window=False, grip=0.64)))
        self.assertLessEqual(low.target_speed_mps, 7.0 * 0.8 + 1e-9)     # race phase 7.0 * sqrt(0.64)


class G2TrafficAwareTest(unittest.TestCase):
    def test_car_in_zone_blends_to_traffic_limits_and_decays_in_clear_air(self):
        from participants.ping_driver import SafetyConfig
        policy = StubDriver((0.0, 5.4))
        policy.config = SafetyConfig(pace=1.5, race_pace=1.3, max_speed_mps=8.0, race_max_speed_mps=7.2,
                                     lateral_accel_mps2=7.0, race_lateral_accel_mps2=6.0)  # clear air faster than traffic
        far_side = obs([opp(8.0, 2.0)], speed=6.0, tick=10)          # in the zone but not in our path
        a = policy.drive(far_side)
        self.assertLessEqual(a.target_speed_mps, policy.config.traffic_max_speed_mps + 1e-9)
        for t in range(11, 30):
            b = policy.drive(obs([], speed=6.0, tick=t))
        self.assertGreater(b.target_speed_mps, a.target_speed_mps)      # limits recover in clear air

    def test_no_overtake_attempt_in_a_pack(self):
        policy = StubDriver((0.0, 5.4))
        pack = obs([opp(3.0, 0.0), opp(9.0, -0.6)], speed=3.0, tick=10)
        for t in range(10, 30):
            policy.drive(obs([opp(3.0, 0.0), opp(9.0, -0.6)], speed=3.0, tick=t))
        self.assertEqual(policy._overtake_side, 0)

    def test_missed_action_recovery_engages_traffic_cap_and_faster_steer_unwind(self):
        from participants.ping_driver import SafetyConfig
        policy = StubDriver((0.35, 5.0), config=SafetyConfig())
        policy.drive(obs([], speed=5.0, tick=10))
        policy.output = (-0.35, 5.0)
        # Simulate 2 missed actions (tick jumps 10 -> 13, dt=0.15s)
        act = policy.drive(obs([], speed=5.0, tick=13))
        self.assertEqual(policy._traffic, 1.0)
        # Widened 1.4x steer rate allows faster unwind than normal 0.15 rad/tick
        self.assertLess(act.steering_rad, 0.15 - 0.15)

    def test_low_grip_and_strikes_engage_traffic_envelope_while_godot_fresh_stays_clear(self):
        from participants.ping_driver import SafetyConfig
        p_fresh = StubDriver((0.0, 5.0), config=SafetyConfig())
        p_fresh.drive(obs([], speed=5.0, tick=1, situation=sit(lap=1, window=False, served=False, grip=0.865)))
        self.assertEqual(p_fresh._traffic, 0.0)
        p_worn = StubDriver((0.0, 5.0), config=SafetyConfig())
        p_worn.drive(obs([], speed=5.0, tick=1, situation=sit(lap=6, window=False, served=True, grip=0.65)))
        self.assertEqual(p_worn._traffic, 1.0)
        p_strikes = StubDriver((0.0, 5.0), config=SafetyConfig())
        p_strikes.drive(Observation(np.zeros((24, 32, 3), dtype=np.uint8), 5.0, 1, "race",
                                    car_state=CarState(track_limit_strikes=2)))
        self.assertEqual(p_strikes._traffic, 1.0)

    def test_match_track_scales_gate_with_dt_after_missed_ticks(self):
        policy = StubDriver((0.0, 4.0))
        # Opponent moved 1.1m over dt=0.15s (2 missed ticks); gate must still match
        v_lon, v_lat = policy._match_track(3.9, 0.0, [(5.0, 0.0, -5.0, 0.0)], set(), dt=0.15)
        self.assertLess(v_lon, -4.0)

