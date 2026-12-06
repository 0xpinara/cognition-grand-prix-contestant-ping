"""GP4 driver features: understeer-aware cornering cap, sight-distance cap, and Devin's GP4 racecraft
guards (devin/gp4-racecraft 145e0f2) ported behind flags. Every new flag defaults off, so the default
SafetyConfig reproduces the GP3 primary (2ef7cae1) exactly; candidate branches set their own defaults.
"""

import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from participants.ping_driver import WHEELBASE_M, Driver, SafetyConfig
from participants.rookie_policy import _COEFFICIENTS, _FEATURES, Policy
from simulation.grand_prix.policy import CarState, Observation, OpponentReading, RaceSituation

FRAME = np.full((240, 320, 3), 96, dtype=np.uint8)
FRAME[:100] = (90, 140, 200)

# The GP3 primary's limits with every GP4 flag off: tests build on this explicitly, so they hold on the
# candidate branches too (those change SafetyConfig defaults).
GP3 = dict(pace=1.5, race_pace=1.3, lateral_accel_mps2=7.0, race_lateral_accel_mps2=6.0, max_speed_mps=8.0,
           race_max_speed_mps=7.2, understeer_k=0.0, vis_end_speed_mps=0.0, vis_brake_mps2=6.0, vis_range_m=6.0,
           vis_straight_steer_rad=0.0, racing_line=False, hazard_gating=False, miss_recovery=False,
           radar_dt_gate=False)


def base_cfg(**overrides) -> SafetyConfig:
    return SafetyConfig(**{**GP3, **overrides})


def road_frame(top_row: int = 110) -> np.ndarray:
    """Grey road between grass that starts at `top_row`: a lower top row = a shorter traced road."""
    frame = np.full((240, 320, 3), (40, 140, 40), dtype=np.uint8)
    frame[:100] = (90, 140, 200)
    for row in range(top_row, 240):
        half = 30 + int((row - top_row) * 1.2)
        frame[row, 160 - half:160 + half] = (96, 96, 96)
    return frame


class Stub(Driver):
    """Fixed model output, so only the safety layer is under test."""

    def __init__(self, output, config=None):
        super().__init__(config)
        self.output = output

    def _model(self, observation):
        self._geometry = self.geometry
        return self.output

    geometry = None


def obs(speed=5.0, tick=1, phase="practice", **kw):
    return Observation(FRAME, speed, tick, phase, **kw)


def opp(lon, lat):
    return OpponentReading(valid=True, range_m=math.hypot(lon, lat), longitudinal_m=lon, lateral_m=lat,
                           side=1 if lat >= 0 else -1, track_gap_m=lon, closing_speed_mps=0.0,
                           length_m=0.58, width_m=0.31)


class CandidateDefaultsTest(unittest.TestCase):
    """GP4 conservative fallback (G4C): SafetyConfig defaults of this candidate branch (the dev branch keeps every GP4 flag off)."""
    EXPECTED = {"pace": 1.0, "race_pace": 1.0, "lateral_accel_mps2": 5.0, "race_lateral_accel_mps2": 5.0, "max_speed_mps": 6.8, "race_max_speed_mps": 6.8, "vis_end_speed_mps": 4.5, "vis_brake_mps2": 6.0, "vis_straight_steer_rad": 0.06, "hazard_gating": True, "radar_dt_gate": True}

    def test_candidate_defaults(self):
        cfg = SafetyConfig()
        for key, value in self.EXPECTED.items():
            self.assertEqual(getattr(cfg, key), value, key)
        self.assertFalse(cfg.miss_recovery)
        self.assertFalse(cfg.racing_line)


class UndersteerCapTest(unittest.TestCase):
    def _speed(self, config, speed_now, steer=0.12, tick=1, opponents=()):
        driver = Stub((steer, 5.4), config)
        driver._steer = steer
        return driver.drive(obs(speed=speed_now, tick=tick, opponents=opponents)).target_speed_mps

    def test_cap_matches_single_track_steady_state(self):
        k, v, steer = 0.0028, 6.0, 0.12
        cfg = base_cfg(understeer_k=k, max_speed_mps=20.0, pace=10.0)
        expected = math.sqrt(cfg.lateral_accel_mps2 * 1.0 / (math.tan(steer) / (WHEELBASE_M + k * v * v)))
        grip = Driver._grip(obs(), 0.0, "medium")
        self.assertAlmostEqual(self._speed(cfg, v), min(expected * math.sqrt(min(1.0, grip)), 20.0), delta=0.6)
        kinematic = self._speed(base_cfg(max_speed_mps=20.0, pace=10.0), v)
        self.assertGreater(self._speed(cfg, v), kinematic * 1.1)

    def test_correction_blends_out_near_cars_in_races(self):
        fast = base_cfg(understeer_k=0.0028, race_max_speed_mps=20.0, race_pace=10.0)
        plain = base_cfg(race_max_speed_mps=20.0, race_pace=10.0)
        car = (opp(4.0, 0.0),) + (OpponentReading(),) * 3

        def race_speed(cfg, opponents):
            driver = Stub((0.12, 5.4), cfg)
            driver._steer = 0.12
            return driver.drive(Observation(FRAME, 6.0, 1, "race", opponents=opponents)).target_speed_mps

        # tau = 1 with a car close ahead: identical to the kinematic (GP3) cap apart from the follow logic
        self.assertAlmostEqual(race_speed(fast, car), race_speed(plain, car), places=9)


class SightDistanceCapTest(unittest.TestCase):
    def test_short_trace_on_a_straight_caps_speed(self):
        cfg = base_cfg(vis_end_speed_mps=4.5, vis_brake_mps2=6.0, vis_range_m=6.0)
        driver = Stub((0.0, 5.4), cfg)
        driver.geometry = (np.arange(1.0, 3.01, 0.25), np.zeros(9))            # road traced to 3 m only
        speed = driver.drive(obs(speed=8.0)).target_speed_mps
        room = 3.0 - 0.15 * 8.0
        self.assertAlmostEqual(speed, math.sqrt(4.5 ** 2 * driver._grip(obs(), 0.0, "medium")
                                                + 2 * 6.0 * driver._grip(obs(), 0.0, "medium") * room), places=6)

    def test_long_trace_is_not_capped(self):
        cfg = base_cfg(vis_end_speed_mps=4.5)
        driver = Stub((0.0, 5.4), cfg)
        driver.geometry = (np.arange(1.0, 9.51, 0.25), np.zeros(35))
        self.assertGreater(driver.drive(obs(speed=8.0)).target_speed_mps, 7.5)

    def test_straight_only_option_skips_cornering(self):
        cfg = base_cfg(vis_end_speed_mps=4.5, vis_straight_steer_rad=0.06, lateral_accel_mps2=50.0)
        driver = Stub((0.2, 5.4), cfg)
        driver._steer = 0.2
        driver.geometry = (np.arange(1.0, 2.01, 0.25), np.zeros(5))
        capped = math.sqrt(4.5 ** 2 + 2 * 6.0 * max(0.0, 2.0 - 0.15 * 6.0))
        self.assertGreater(driver.drive(obs(speed=6.0)).target_speed_mps, capped * 0.95)

    def test_real_frame_trace_feeds_the_cap(self):
        with tempfile.TemporaryDirectory() as directory:
            weights = np.zeros((_COEFFICIENTS, 2))
            weights[0, 1] = 5.0
            Policy(np.zeros(_FEATURES), np.ones(_FEATURES), weights).save(Path(directory) / "rookie.weights.npz")
            far, near = Driver(base_cfg(vis_end_speed_mps=4.5)), Driver(base_cfg(vis_end_speed_mps=4.5))
            far.load(Path(directory))
            near.load(Path(directory))
            long_road = far.drive(Observation(road_frame(101), 8.0, 1, "practice")).target_speed_mps
            self.assertIsNotNone(far._geometry)
            self.assertGreater(far._geometry[0][-1], 6.0)
            self.assertGreater(long_road, 7.0)


class DevinGuardsTest(unittest.TestCase):
    """Devin's 145e0f2 tests, with the flags that enable his behaviour."""
    ON = dict(hazard_gating=True, miss_recovery=True, radar_dt_gate=True)

    def test_missed_action_recovery_engages_traffic_cap_and_faster_steer_unwind(self):
        policy = Stub((0.35, 5.0), base_cfg(**self.ON))
        policy.drive(obs(speed=5.0, tick=10, phase="race"))
        policy.output = (-0.35, 5.0)
        act = policy.drive(obs(speed=5.0, tick=13, phase="race"))
        self.assertEqual(policy._traffic, 1.0)
        self.assertLess(act.steering_rad, 0.0)

    def test_off_by_default(self):
        policy = Stub((0.35, 5.0), base_cfg())
        policy.drive(obs(speed=5.0, tick=10, phase="race"))
        policy.output = (-0.35, 5.0)
        act = policy.drive(obs(speed=5.0, tick=13, phase="race"))
        self.assertEqual(policy._traffic, 0.0)
        self.assertAlmostEqual(act.steering_rad, 0.15 - 0.15, places=9)   # normal 0.15 rad/tick unwind

    def test_low_grip_and_strikes_engage_traffic_envelope_while_fresh_tyres_stay_clear(self):
        def sit(grip):
            return RaceSituation(position=3, lap=2, total_laps=10, gap_ahead_m=None, gap_behind_m=None,
                                 grip_fraction=grip, pit_window_open=False, pit_status="none",
                                 pit_requested=False, mandatory_stop_served=False, tyre_compound="medium")
        fresh = Stub((0.0, 5.0), base_cfg(**self.ON))
        fresh.drive(obs(speed=5.0, phase="race", situation=sit(0.865)))
        self.assertEqual(fresh._traffic, 0.0)
        worn = Stub((0.0, 5.0), base_cfg(**self.ON))
        worn.drive(obs(speed=5.0, phase="race", situation=sit(0.65)))
        self.assertEqual(worn._traffic, 1.0)
        strikes = Stub((0.0, 5.0), base_cfg(**self.ON))
        strikes.drive(obs(speed=5.0, phase="race", car_state=CarState(track_limit_strikes=2)))
        self.assertEqual(strikes._traffic, 1.0)

    def test_match_track_gate_scales_with_missed_ticks(self):
        policy = Stub((0.0, 4.0), base_cfg(**self.ON))
        v_lon, _ = policy._match_track(3.9, 0.0, [(5.0, 0.0, -5.0, 0.0)], set(), dt=0.15)
        self.assertLess(v_lon, -4.0)


if __name__ == "__main__":
    unittest.main()
