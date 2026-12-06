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
        # A3 integration: while a stop is requested (but not positively in the pit lane) the pass
        # waits 3x stuck_ticks (A2 behaviour) instead of being disabled, so it is never a deadlock.
        for i in range(3 * policy.config.stuck_ticks + 1):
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


if __name__ == "__main__":
    unittest.main()


class UnknownPitStatusTest(unittest.TestCase):
    """A3b: unknown pit_status strings are not assumed safe for the stopped-car pass."""

    def _steer_after(self, ticks, status, requested=False):
        policy = StubDriver((0.0, 4.0))
        policy.choose_starting_tyre(RACE_INFO)
        lap = 2 if requested else 1
        for i in range(ticks):
            action = policy.drive(obs([opp(1.5, 0.0)], speed=0.0, tick=10 + i,
                                      situation=sit(lap=lap, window=requested, served=False, pit_status=status)))
        return action.steering_rad, policy.config.stuck_ticks

    def test_known_on_track_status_passes_after_stuck_ticks(self):
        steer, n = self._steer_after(StubDriver((0.0, 4.0)).config.stuck_ticks + 1, "racing")
        self.assertLess(steer, -0.2)

    def test_unknown_status_waits_six_times_longer_but_never_deadlocks(self):
        n = StubDriver((0.0, 4.0)).config.stuck_ticks
        steer_short, _ = self._steer_after(3 * n + 1, "mystery_state")
        steer_long, _ = self._steer_after(6 * n + 1, "mystery_state")
        self.assertEqual(steer_short, 0.0)
        self.assertLess(steer_long, -0.2)

    def test_pit_lane_status_never_passes(self):
        n = StubDriver((0.0, 4.0)).config.stuck_ticks
        for status in ("pit_lane", "in_box", "servicing", "pit_entry", "pit_exit"):
            steer, _ = self._steer_after(8 * n, status)
            self.assertEqual(steer, 0.0, status)
