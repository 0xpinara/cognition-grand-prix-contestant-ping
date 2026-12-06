"""Behaviour-neutral latency hardening of the GP3 deployment candidates (and the overtaking default).

The hardening must never change a single action: the race-path warm-up resets all episode state,
the periodic gc.freeze() only changes which objects the collector walks, the errstate wrapper only
silences floating-point warnings, and the starting-tyre search returns the same compound as the
original O(compounds^2 x window x laps) loop.
"""

import gc
import math
from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock
import warnings

import numpy as np

from participants import ping_driver, tyre_strategy
from participants.ping_driver import Driver, SafetyConfig
from participants.rookie_policy import _COEFFICIENTS, _FEATURES, Policy
from simulation.grand_prix.policy import CarState, Observation, OpponentReading, RaceSituation

FRAME = np.full((240, 320, 3), 96, dtype=np.uint8)
FRAME[:100] = (90, 140, 200)


def opp(lon, lat, closing=0.0):
    return OpponentReading(valid=True, range_m=math.hypot(lon, lat), longitudinal_m=lon, lateral_m=lat,
                           side=1 if lat >= 0 else -1, track_gap_m=lon, closing_speed_mps=closing,
                           length_m=0.58, width_m=0.31)


def race_sequence(n=160):
    """Deterministic race ticks: a car closing from ahead, one alongside drifting in, pit window and
    pit-lane statuses, compound change and tyre wear growth."""
    out = []
    for tick in range(n):
        lon = 9.0 - 0.06 * tick
        cars = (opp(lon, 0.1 * math.sin(tick / 7.0), closing=0.8), opp(0.2, 0.55 - 0.002 * tick, closing=-0.1),
                OpponentReading(), OpponentReading())
        status = "none" if tick < 60 else "pit_entry" if tick < 80 else "in_pit_lane" if tick < 100 else "none"
        compound = "medium" if tick < 90 else "hard"
        used = ("medium",) if tick < 90 else ("medium", "hard")
        situation = RaceSituation(position=4, lap=3, total_laps=10, gap_ahead_m=None, gap_behind_m=None,
                                  grip_fraction=0.95, pit_window_open=True, pit_status=status, pit_requested=False,
                                  mandatory_stop_served=tick >= 100, tyre_compound=compound, compounds_used=used,
                                  two_compound_satisfied=len(set(used)) >= 2)
        state = CarState(damage_fraction=0.0, tyre_wear=0.2 + 0.002 * tick if tick < 90 else 0.01,
                         track_limit_strikes=0, tyre_compound=compound)
        out.append(Observation(FRAME, 3.5 + 0.01 * tick, tick, "race", tyre_wear=state.tyre_wear,
                               situation=situation, opponents=cars, car_state=state,
                               previous_frame=FRAME if tick else None))
    return out


def loaded_driver(directory, config=None, patch=None):
    weights = np.zeros((_COEFFICIENTS, 2))
    weights[0, 1] = 3.0
    path = Path(directory) / "rookie.weights.npz"
    if not path.exists():
        Policy(np.zeros(_FEATURES), np.ones(_FEATURES), weights).save(path)
    driver = Driver(config)
    if patch:
        for name, value in patch.items():
            setattr(driver, name, value)
    driver.load(Path(directory))
    return driver


def reference_starting_tyre(race_info):
    """The original template search, kept verbatim as the oracle."""
    available = tuple(race_info.get("available_compounds") or tyre_strategy.COMPOUNDS)
    specs = race_info.get("compounds") or tyre_strategy.DEFAULT_COMPOUND_SPECS
    total_laps = int(race_info.get("total_laps", 10))
    track_length_m = float(race_info.get("track_length_m", 400.0))
    track_deg = float(race_info.get("track_degradation", 1.0))
    pit_start = max(1, int(race_info.get("pit_window_start_lap", 2)))
    pit_end = min(total_laps - 1, int(race_info.get("pit_window_end_lap", max(2, total_laps - 1))))
    require_two = bool(race_info.get("mandatory_two_compounds", True))
    best_score, best_first = float("-inf"), "medium"
    for first in available:
        for second in available:
            if require_two and first == second and len(available) > 1:
                continue
            for pit_lap in range(pit_start, max(pit_start, pit_end) + 1):
                score = (tyre_strategy._stint_score(first, pit_lap, track_length_m, track_deg, total_laps, specs)
                         + tyre_strategy._stint_score(second, max(1, total_laps - pit_lap), track_length_m,
                                                      track_deg, total_laps, specs))
                if score > best_score:
                    best_score, best_first = score, first
    return best_first


class OvertakingSwitchTest(unittest.TestCase):
    def _run(self, config):
        class Stub(Driver):
            def _model(self, observation):
                return 0.0, 6.0
        driver = Stub(config)
        with mock.patch.object(ping_driver, "road_edges_near", return_value=(-1.6, 1.6)):
            for tick in range(1, 30):
                driver.drive(Observation(FRAME, 3.0, tick, "race", opponents=(opp(2.5, 0.0, closing=1.0),)
                                         + (OpponentReading(),) * 3))
                if driver._overtake_side:
                    return True
        return False

    def test_no_pass_of_a_moving_car_by_default(self):
        self.assertFalse(SafetyConfig().active_overtaking)
        self.assertFalse(self._run(SafetyConfig()))

    def test_switch_restores_the_racecraft_pass(self):
        self.assertTrue(self._run(SafetyConfig(active_overtaking=True)))


class BehaviourNeutralHardeningTest(unittest.TestCase):
    def test_race_warm_up_leaves_no_state(self):
        with tempfile.TemporaryDirectory() as directory:
            hardened = loaded_driver(directory)
            preflight_only = loaded_driver(directory, patch={"_warm_up_race": lambda frame: None})
            cold = loaded_driver(directory, patch={"_warm_up": lambda: None})
            for observation in race_sequence():
                a, b, c = hardened.drive(observation), preflight_only.drive(observation), cold.drive(observation)
                self.assertEqual(a, b)
                self.assertEqual(a, c)

    def test_periodic_gc_freeze_changes_no_action(self):
        with tempfile.TemporaryDirectory() as directory:
            before = gc.get_freeze_count()
            freezing = loaded_driver(directory, SafetyConfig(gc_refreeze_ticks=7))
            plain = loaded_driver(directory, SafetyConfig(gc_refreeze_ticks=0))
            for observation in race_sequence():
                self.assertEqual(freezing.drive(observation), plain.drive(observation))
            self.assertGreaterEqual(gc.get_freeze_count(), before)
            self.assertEqual(freezing._since_freeze, (160 - 1) % 7)   # first tick froze, then every 7th
        gc.unfreeze()

    def test_floating_point_warnings_never_escape_drive(self):
        class Noisy(Driver):
            def _drive(self, observation):
                _ = np.float64(1.0) / np.float64(0.0) + np.sqrt(np.float64(-1.0))
                return super()._drive(observation)

            def _model(self, observation):
                return 0.0, 3.0
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            Noisy().drive(Observation(FRAME, 2.0, 1, "race"))
        self.assertEqual([w for w in caught if issubclass(w.category, RuntimeWarning)], [])


class NoImportInsideTimedTicksTest(unittest.TestCase):
    """GP2's race was lost by one 51.7 ms reply; a first np.median() call imports numpy.ma (6-25 ms)."""

    def test_fresh_worker_imports_nothing_while_driving_a_race(self):
        import subprocess
        import sys as _sys
        code = r"""
import math, sys, tempfile
sys.path.insert(0, sys.argv[1])
from pathlib import Path
import numpy as np
from participants.ping_driver import Driver
from participants.rookie_policy import _COEFFICIENTS, _FEATURES, Policy
from simulation.grand_prix.policy import CarState, Observation, OpponentReading, RaceSituation
d = tempfile.mkdtemp()
w = np.zeros((_COEFFICIENTS, 2)); w[0, 1] = 3.0
Policy(np.zeros(_FEATURES), np.ones(_FEATURES), w).save(Path(d) / "rookie.weights.npz")
drv = Driver(); drv.load(Path(d))
road = np.full((240, 320, 3), (40, 140, 40), dtype=np.uint8); road[:100] = (90, 140, 200)
for row in range(110, 240):
    half = 12 + int((row - 110) * 1.15); road[row, 160 - half:160 + half] = (96, 96, 96)
before = set(sys.modules)
for tick in range(80):
    cars = (OpponentReading(valid=True, range_m=0.5, longitudinal_m=0.1, lateral_m=0.42 - 0.002 * tick, side=1,
                            closing_speed_mps=0.2, length_m=0.58, width_m=0.31),
            OpponentReading(valid=True, range_m=2.0, longitudinal_m=2.0, lateral_m=0.0, side=1, track_gap_m=2.0,
                            closing_speed_mps=1.0, length_m=0.58, width_m=0.31), OpponentReading(), OpponentReading())
    sit = RaceSituation(position=2, lap=3, total_laps=10, gap_ahead_m=None, gap_behind_m=None, grip_fraction=0.9,
                        pit_window_open=True, pit_status="none" if tick < 40 else "pit_lane", pit_requested=False,
                        mandatory_stop_served=False, tyre_compound="medium", compounds_used=("medium",))
    drv.drive(Observation(road, 3.0, tick, "race", situation=sit, opponents=cars,
                          car_state=CarState(tyre_wear=0.3), previous_frame=road if tick else None))
print(sorted(set(sys.modules) - before))
"""
        out = subprocess.run([_sys.executable, "-I", "-c", code, str(Path(__file__).resolve().parent)],
                             capture_output=True, text=True,
                             cwd=str(Path(__file__).resolve().parent), env={"PATH": "/usr/bin:/bin"}, timeout=300)
        self.assertEqual(out.returncode, 0, out.stderr[-500:])
        self.assertEqual(out.stdout.strip().splitlines()[-1], "[]")


class StandalonePitGuardTest(unittest.TestCase):
    def _request(self, phase):
        from participants.ping_driver import Driver as D

        class Stub(D):
            def _model(self, observation):
                return 0.0, 3.0
        situation = RaceSituation(position=1, lap=4, total_laps=10, gap_ahead_m=None, gap_behind_m=None,
                                  grip_fraction=1.0, pit_window_open=True, pit_status="not_required",
                                  pit_requested=False, mandatory_stop_served=False, tyre_compound="medium",
                                  compounds_used=("medium",))
        return Stub().drive(Observation(FRAME, 3.0, 5, phase, situation=situation)).pit_request

    def test_no_stop_requested_in_documented_standalone_phases(self):
        for phase in ("practice", "preflight", "official", "qualifying", "Practice"):
            self.assertFalse(self._request(phase), phase)

    def test_race_and_unknown_phases_keep_the_mandatory_stop(self):
        for phase in ("race", "grand_prix", "race_heat", "wheel_to_wheel"):
            self.assertTrue(self._request(phase), phase)


class StartingTyreSearchTest(unittest.TestCase):
    def test_matches_original_search_everywhere(self):
        cases = 0
        for laps in (2, 3, 5, 8, 10, 15, 25, 40):
            for deg in (0.5, 1.0, 1.4, 1.6, 2.4):
                for length in (400.0, 2500.0, 7004.0):
                    for window in ((2, laps - 1), (1, 1), (3, max(3, laps - 3)), (5, 2)):
                        for two in (True, False):
                            for available in (None, ("soft", "hard"), ("medium",)):
                                info = {"total_laps": laps, "track_degradation": deg, "track_length_m": length,
                                        "pit_window_start_lap": window[0], "pit_window_end_lap": window[1],
                                        "mandatory_two_compounds": two}
                                if available:
                                    info["available_compounds"] = available
                                self.assertEqual(tyre_strategy.choose_starting_tyre(info),
                                                 reference_starting_tyre(info), info)
                                cases += 1
        self.assertGreater(cases, 1000)

    def test_long_race_choice_is_fast(self):
        info = {"total_laps": 60, "pit_window_start_lap": 2, "pit_window_end_lap": 58, "track_length_m": 7004.0,
                "track_degradation": 1.6}
        start = time.perf_counter()
        tyre_strategy.choose_starting_tyre(info)
        self.assertLess((time.perf_counter() - start) * 1e3, 5.0)


if __name__ == "__main__":
    unittest.main()
