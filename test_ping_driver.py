import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import driver
from participants.ping_driver import MAX_SPEED_MPS, MAX_STEER_RAD, Driver, SafetyConfig, plan_pit_lap
from participants.rookie_policy import _COEFFICIENTS, _FEATURES, Policy
from simulation.grand_prix.policy import Action, CarState, Observation, OpponentReading, RaceSituation

FRAME = np.full((240, 320, 3), 96, dtype=np.uint8)
RACE_INFO = {"total_laps": 10, "pit_window_start_lap": 2, "pit_window_end_lap": 9, "track_length_m": 470.0,
             "track_degradation": 1.0, "mandatory_pit": True, "mandatory_two_compounds": True}


class StubDriver(Driver):
    """Driver with a fixed model output so the safety layer can be tested in isolation."""

    def __init__(self, output, config=None):
        super().__init__(config or SafetyConfig(pace=1.0, race_pace=1.0))
        self.output = output

    def _model(self, observation):
        return self.output


def car(lon, lat, valid=True, closing=0.0):
    return OpponentReading(valid=valid, range_m=math.hypot(lon, lat), longitudinal_m=lon, lateral_m=lat,
                           side=1 if lat >= 0 else -1, closing_speed_mps=closing, length_m=0.58, width_m=0.31)


def observe(opponents=(), situation=None, car_state=None, speed=4.0, tick=10):
    slots = tuple(opponents) + (OpponentReading(),) * (4 - len(opponents))
    return Observation(FRAME, speed, tick, "race", situation=situation, opponents=slots, car_state=car_state)


def situation(lap, window=True, served=False, compound="medium", used=("medium",), grip=1.0):
    return RaceSituation(position=3, lap=lap, total_laps=10, gap_ahead_m=None, gap_behind_m=None,
                         grip_fraction=grip, pit_window_open=window, pit_status="none", pit_requested=False,
                         mandatory_stop_served=served, tyre_compound=compound, compounds_used=used,
                         two_compound_satisfied=len(set(used)) >= 2)


class AbiTest(unittest.TestCase):
    def test_entry_point_loads_rookie_checkpoint_and_returns_action(self):
        self.assertIs(driver.Drive, Driver)
        with TemporaryDirectory() as directory:
            weights = np.zeros((_COEFFICIENTS, 2))
            weights[0, 1] = 3.0
            Policy(np.zeros(_FEATURES), np.ones(_FEATURES), weights).save(Path(directory) / "rookie.weights.npz")
            policy = driver.Drive()
            policy.load(Path(directory))
            action = policy.drive(observe())
        self.assertIsInstance(action, Action)
        self.assertTrue(math.isfinite(action.steering_rad) and action.target_speed_mps >= 0)

    def test_load_requires_exactly_one_checkpoint(self):
        with self.assertRaises(ValueError):
            Driver().load(None)
        with TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                Driver().load(Path(directory))

    def test_missing_optional_fields_are_handled(self):
        action = StubDriver((0.1, 4.0)).drive(Observation(FRAME, 3.0, 0, "practice"))
        self.assertFalse(action.pit_request)
        self.assertIsNone(action.pit_compound)
        self.assertGreater(action.target_speed_mps, 0)


class RadarTest(unittest.TestCase):
    def test_car_ahead_in_lane_forces_safe_gap(self):
        free = StubDriver((0.0, 5.0)).drive(observe()).target_speed_mps
        close = StubDriver((0.0, 5.0)).drive(observe([car(2.0, 0.0)])).target_speed_mps
        self.assertEqual(free, 5.0)
        self.assertLess(close, 2.0)

    def test_closing_speed_brakes_harder(self):
        steady = StubDriver((0.0, 5.0)).drive(observe([car(4.0, 0.0)])).target_speed_mps
        closing = StubDriver((0.0, 5.0)).drive(observe([car(4.0, 0.0, closing=3.0)])).target_speed_mps
        self.assertLess(closing, steady)

    def test_cars_behind_offset_or_invalid_are_ignored(self):
        for reading in (car(-3.0, 0.0), car(3.0, 2.5), car(1.0, 0.0, valid=False)):
            self.assertEqual(StubDriver((0.0, 5.0)).drive(observe([reading])).target_speed_mps, 5.0)

    def test_no_squeeze_toward_car_alongside(self):
        left = StubDriver((0.3, 4.0)).drive(observe([car(0.0, 0.45)]))
        right = StubDriver((-0.3, 4.0)).drive(observe([car(0.1, -0.45)]))
        self.assertLessEqual(left.steering_rad, 1e-9)
        self.assertGreaterEqual(right.steering_rad, -1e-9)
        self.assertLess(left.target_speed_mps, 4.0)

    def test_stationary_car_ahead_triggers_a_slow_pass_after_waiting(self):
        policy = StubDriver((0.0, 4.0))
        blocked = observe([car(1.6, 0.0)], speed=0.0)
        for _ in range(policy.config.stuck_ticks):
            action = policy.drive(blocked)
            self.assertEqual(action.steering_rad, 0.0)
            self.assertLess(action.target_speed_mps, 0.5)
        action = policy.drive(blocked)
        self.assertLess(action.steering_rad, -0.2)              # car dead ahead: go round on the right
        self.assertAlmostEqual(action.target_speed_mps, policy.config.pass_creep_mps)
        right_blocker = StubDriver((0.0, 4.0))
        for _ in range(right_blocker.config.stuck_ticks + 1):
            action = right_blocker.drive(observe([car(1.6, -0.2)], speed=0.0))
        self.assertGreater(action.steering_rad, 0.2)            # car offset right: go round on the left

    def test_pass_still_happens_while_a_pit_request_is_active_after_a_longer_wait(self):
        policy = StubDriver((0.0, 4.0))
        policy.choose_starting_tyre(RACE_INFO)
        blocked = observe([car(1.6, 0.0)], situation=situation(2), speed=0.0)
        for _ in range(policy.config.stuck_ticks + 1):
            action = policy.drive(blocked)
        self.assertTrue(action.pit_request)
        self.assertEqual(action.steering_rad, 0.0)              # 6 s is not enough while pitting
        for _ in range(2 * policy.config.stuck_ticks):
            action = policy.drive(blocked)
        self.assertLess(action.steering_rad, -0.2)              # 18 s: go round, keep the request
        self.assertTrue(action.pit_request)

    def test_moving_traffic_never_triggers_a_pass(self):
        policy = StubDriver((0.0, 4.0))
        for _ in range(policy.config.stuck_ticks * 2):
            action = policy.drive(observe([car(1.6, 0.0)], speed=1.0))
        self.assertEqual(action.steering_rad, 0.0)

    def test_steering_away_from_car_alongside_is_allowed(self):
        action = StubDriver((-0.3, 4.0)).drive(observe([car(0.0, 0.45)]))
        self.assertLess(action.steering_rad, 0)


class PitTest(unittest.TestCase):
    def test_mandatory_stop_is_requested_when_the_window_opens(self):
        self.assertEqual(plan_pit_lap(RACE_INFO), 2)
        self.assertEqual(plan_pit_lap({}), 2)

    def test_requests_stop_with_a_different_compound(self):
        policy = StubDriver((0.0, 4.0))
        policy.choose_starting_tyre(RACE_INFO)
        lap = plan_pit_lap(RACE_INFO)
        self.assertFalse(policy.drive(observe(situation=situation(lap - 1))).pit_request)
        action = policy.drive(observe(situation=situation(lap)))
        self.assertTrue(action.pit_request)
        self.assertIn(action.pit_compound, ("soft", "hard"))

    def test_no_request_when_window_closed_or_stop_served(self):
        policy = StubDriver((0.0, 4.0))
        policy.choose_starting_tyre(RACE_INFO)
        self.assertFalse(policy.drive(observe(situation=situation(6, window=False))).pit_request)
        served = situation(6, served=True, compound="hard", used=("medium", "hard"))
        self.assertFalse(policy.drive(observe(situation=served)).pit_request)

    def test_stops_once_even_when_race_info_marks_the_stop_optional(self):
        policy = StubDriver((0.0, 4.0))
        policy.choose_starting_tyre({**RACE_INFO, "mandatory_pit": False, "mandatory_two_compounds": False})
        self.assertTrue(policy.drive(observe(situation=situation(2))).pit_request)

    def test_compound_change_marks_our_stop_done_without_other_flags(self):
        policy = StubDriver((0.0, 4.0))
        policy.choose_starting_tyre(RACE_INFO)
        action = policy.drive(observe(situation=situation(2)))
        self.assertTrue(action.pit_request)
        after = situation(3, served=False, compound=action.pit_compound, used=("medium",))
        self.assertFalse(policy.drive(observe(situation=after)).pit_request)
        self.assertFalse(policy.drive(observe(situation=situation(5, compound=action.pit_compound))).pit_request)

    def test_worn_tyres_trigger_the_stop_before_the_planned_lap(self):
        policy = StubDriver((0.0, 4.0))
        policy.choose_starting_tyre(RACE_INFO)
        worn = CarState(tyre_wear=0.8, tyre_compound="medium")
        self.assertFalse(policy.drive(observe(situation=situation(1))).pit_request)
        self.assertTrue(policy.drive(observe(situation=situation(1), car_state=worn)).pit_request)

    def test_request_is_held_with_the_same_compound_until_served(self):
        policy = StubDriver((0.0, 4.0))
        policy.choose_starting_tyre(RACE_INFO)
        first = policy.drive(observe(situation=situation(2)))
        later = policy.drive(observe(situation=situation(3)))
        self.assertTrue(first.pit_request and later.pit_request)
        self.assertEqual(first.pit_compound, later.pit_compound)


class SpeedTest(unittest.TestCase):
    def test_invalid_model_output_is_sanitised(self):
        for output in ((math.nan, math.inf), (5.0, 50.0), (-5.0, -3.0)):
            action = StubDriver(output).drive(observe())
            self.assertLessEqual(abs(action.steering_rad), MAX_STEER_RAD)
            self.assertTrue(0.0 <= action.target_speed_mps <= MAX_SPEED_MPS)

    def test_low_grip_damage_and_strikes_reduce_speed(self):
        base = StubDriver((0.0, 5.0)).drive(observe(situation=situation(1, window=False))).target_speed_mps
        low_grip = StubDriver((0.0, 5.0)).drive(observe(situation=situation(1, window=False, grip=0.6)))
        damaged = StubDriver((0.0, 5.0)).drive(observe(car_state=CarState(damage_fraction=0.5)))
        strikes = StubDriver((0.0, 5.0)).drive(observe(car_state=CarState(track_limit_strikes=3)))
        for action in (low_grip, damaged, strikes):
            self.assertLess(action.target_speed_mps, base)

    def test_tight_steering_caps_cornering_speed(self):
        policy = StubDriver((0.4, 6.0))
        for _ in range(5):
            action = policy.drive(observe())
        self.assertLess(action.target_speed_mps, 2.5)

    def test_no_visible_road_crawls(self):
        action = StubDriver(None).drive(observe())
        self.assertEqual(action.target_speed_mps, SafetyConfig().no_road_speed_mps)

    def test_race_phase_uses_race_pace(self):
        policy = StubDriver((0.0, 4.0), SafetyConfig(pace=1.3, race_pace=1.1))
        race = policy.drive(observe()).target_speed_mps
        solo = policy.drive(Observation(FRAME, 4.0, 11, "practice")).target_speed_mps
        self.assertAlmostEqual(race, 4.4)
        self.assertAlmostEqual(solo, 5.2)

    def test_unexpected_errors_fall_back_to_the_model_and_keep_pitting(self):
        class Broken:
            @property
            def valid(self):
                raise ZeroDivisionError

        policy = StubDriver((0.1, 3.0))
        policy.choose_starting_tyre(RACE_INFO)
        action = policy.drive(observe([Broken()], situation=situation(3)))
        self.assertAlmostEqual(action.steering_rad, 0.1)
        self.assertEqual(action.target_speed_mps, 3.0)
        self.assertTrue(action.pit_request)

    def test_steering_changes_are_rate_limited(self):
        policy = StubDriver((0.4, 3.0))
        self.assertAlmostEqual(policy.drive(observe()).steering_rad, SafetyConfig().steer_rate_rad)


if __name__ == "__main__":
    unittest.main()
