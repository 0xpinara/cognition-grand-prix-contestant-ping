"""Team PING Grand Prix driver: a learned road-geometry model behind a racing-safety layer.

Base model: the Rookie quadratic policy (``rookie_policy.py``) fit on official Godot frames by
``tools/train_rookie_godot.py``. The NumPy track baseline (``track.weights.npz``) is accepted as a
fallback checkpoint. Exactly one of the two must be staged in the weights directory.

The safety layer reads only documented observation fields (frame, speed_mps, opponents,
car_state, situation, tyre_wear) and treats every optional field as possibly missing. Radar
readings are in ego coordinates: ``longitudinal_m`` > 0 is ahead and ``lateral_m`` > 0 is to the
left, the same sign as positive (left) steering.
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
import math
from pathlib import Path

import numpy as np

from simulation.grand_prix.policy import Action, Observation

from .pretrained_policy import _limit_blas_threads
from .rookie_policy import CHECKPOINT_NAME as ROOKIE_CHECKPOINT, Policy as RookiePolicy, camera_features
from .track_model import load_track_policy
from .tyre_strategy import (
    COMPOUNDS, DEFAULT_COMPOUND_SPECS, _grip_at_wear, choose_pit_compound,
    choose_starting_tyre as default_starting_tyre,
)

TRACK_CHECKPOINT = "track.weights.npz"

WHEELBASE_M = 0.33
CAR_LENGTH_M = 0.58
CAR_WIDTH_M = 0.31
MAX_STEER_RAD = 0.4
MAX_SPEED_MPS = 6.8


@dataclass(frozen=True)
class SafetyConfig:
    pace: float = 1.3                  # multiplier on the model's target speed in solo phases
    race_pace: float = 1.2             # multiplier when observation.phase == "race" (traffic)
    lateral_accel_mps2: float = 5.0    # cornering cap at full grip, from commanded curvature
    steer_rate_rad: float = 0.15       # max steering change per control tick (20 Hz)
    headway_s: float = 0.6             # following time gap to a car in our path
    standstill_gap_m: float = 0.8      # bumper-to-bumper gap kept at zero speed
    follow_gain: float = 0.8           # 1/s, speed correction per metre of gap error
    corridor_margin_m: float = 0.30    # extra half-width of the path corridor
    radar_range_m: float = 15.0
    alongside_clearance_m: float = 0.25
    alongside_slowdown: float = 0.75   # speed factor when a car blocks our steering side
    strike_penalty: float = 0.06       # pace reduction per track-limit strike (5 strikes = black flag)
    min_pace: float = 0.80
    damage_slowdown: float = 0.6
    no_road_speed_mps: float = 1.0
    stuck_ticks: int = 120             # 6 s held still behind a car -> slow pass around it
    pass_speed_mps: float = 1.0
    pass_creep_mps: float = 0.4
    pass_clearance_m: float = 0.8      # lateral offset of the blocking car we steer towards
    pass_timeout_ticks: int = 240


def _finite(value, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def plan_pit_lap(race_info: dict) -> int:
    """First lap of the pit window: a car that never pits scores zero, so the mandatory stop is
    requested as soon as it is allowed and kept requested until it has been served."""
    return max(1, int(_finite(race_info.get("pit_window_start_lap"), 2)))


class Driver:
    """Official ``driver:Drive`` entry point (instantiated with no arguments)."""

    def __init__(self, config: SafetyConfig | None = None) -> None:
        self.config = config or SafetyConfig()
        self._rookie: RookiePolicy | None = None
        self._track = None
        self.race_info: dict = {}
        self._pit_lap: int | None = None
        self._reset_state()

    def _reset_state(self) -> None:
        self._steer = 0.0
        self._pit_compound: str | None = None
        self._held = 0
        self._pass_side = 0
        self._pass_ticks = 0
        self._pit_from: str | None = None
        self._stop_done = False

    # ----------------------------------------------------------------- lifecycle
    def load(self, weights_dir: Path | None) -> None:
        if weights_dir is None:
            raise ValueError(f"Supply a weights directory containing {ROOKIE_CHECKPOINT} or {TRACK_CHECKPOINT}")
        weights_dir = Path(weights_dir)
        rookie, track = weights_dir / ROOKIE_CHECKPOINT, weights_dir / TRACK_CHECKPOINT
        if rookie.is_file() == track.is_file():
            raise FileNotFoundError(
                f"Stage exactly one of {ROOKIE_CHECKPOINT} or {TRACK_CHECKPOINT} in {weights_dir}")
        _limit_blas_threads()
        if rookie.is_file():
            self._rookie, self._track = RookiePolicy.load(rookie), None
        else:
            self._rookie, self._track = None, load_track_policy(track)
        self._warm_up()
        gc.collect()                                         # keep collector pauses out of control ticks
        gc.freeze()

    def _warm_up(self) -> None:
        frame = np.full((240, 320, 3), 96, dtype=np.uint8)   # grey road fills the lower image
        frame[:100] = (90, 140, 200)
        for tick in range(3):
            self.drive(Observation(frame, 2.0, tick, "preflight"))
        self._reset_state()

    def choose_starting_tyre(self, race_info: dict) -> str:
        self.race_info = dict(race_info or {})
        self._pit_lap = plan_pit_lap(self.race_info)
        try:
            choice = default_starting_tyre(self.race_info)
        except Exception:
            choice = "medium"
        return choice if choice in COMPOUNDS else "medium"

    # ----------------------------------------------------------------- control
    def _model(self, observation: Observation) -> tuple[float, float] | None:
        speed = _finite(observation.speed_mps, 0.0)
        if self._rookie is not None:
            features = camera_features(observation.frame, speed)
            if features is None:
                return None
            return self._rookie.predict(*features)
        if self._track is not None:
            return self._track.act(observation.frame)
        raise RuntimeError("Driver.load(weights_dir) must be called before drive()")

    def drive(self, observation: Observation) -> Action:
        try:
            return self._drive(observation)
        except Exception:                                    # the safety layer must never cost the run
            try:
                base = self._model(observation)
            except Exception:
                base = None
            steer, speed = (0.8 * self._steer, self.config.no_road_speed_mps) if base is None else base
            steer = float(np.clip(_finite(steer, 0.0), -MAX_STEER_RAD, MAX_STEER_RAD))
            self._steer = steer
            try:
                wear, compound, _, _ = self._car(observation)
                pit, pit_compound = self._pit(observation, wear, compound)
            except Exception:
                pit, pit_compound = False, None
            return Action(steer, float(np.clip(_finite(speed, 0.0), 0.0, 4.0)), pit, pit_compound)

    def _drive(self, observation: Observation) -> Action:
        cfg = self.config
        speed_now = max(0.0, _finite(observation.speed_mps, 0.0))
        base = self._model(observation)
        if base is None:                                     # no road visible: crawl, unwind steering
            steer_target, speed_target = 0.8 * self._steer, cfg.no_road_speed_mps
        else:
            steer_target = _finite(base[0], self._steer)
            speed_target = _finite(base[1], cfg.no_road_speed_mps)

        step = cfg.steer_rate_rad
        steer = float(np.clip(steer_target, self._steer - step, self._steer + step))

        wear, compound, damage, strikes = self._car(observation)
        grip = self._grip(observation, wear, compound)

        limit, steer_low, steer_high, blocker = self._radar(observation, speed_now, steer)
        if self._pass_side:                                  # slow pass around a car that stopped
            self._pass_ticks += 1
            if (self._pass_ticks > 20 and (blocker is None or blocker[0] > 3.0)) \
                    or self._pass_ticks > cfg.pass_timeout_ticks:
                self._pass_side = self._held = 0
            else:
                limit, steer_low, steer_high, near = self._radar(observation, speed_now, steer, narrow=True)
                target = blocker or near
                if target is not None:
                    shortfall = cfg.pass_clearance_m + self._pass_side * target[1]
                    steer += self._pass_side * min(MAX_STEER_RAD, max(0.0, shortfall))
                if near is not None and near[0] > 0.35:
                    limit = max(limit, cfg.pass_creep_mps)
                limit = min(limit, cfg.pass_speed_mps)
        elif blocker is not None and limit < 0.5 and speed_now < 0.3 and speed_target > 1.0:
            self._held += 1
            # While a pit request is active we may be queued in the pit lane: wait 3x longer
            # (18 s) before passing, but never disable the pass, or a stopped car could hold
            # us forever before we reach the pits.
            if self._held >= cfg.stuck_ticks * (3 if self._pit_compound is not None else 1):
                lat = blocker[1]
                self._pass_side = -1 if lat > 0.05 else 1 if lat < -0.05 else (1 if steer > 0 else -1)
                self._pass_ticks = 0
        else:
            self._held = 0
        steer = float(np.clip(steer, steer_low, steer_high))

        base_pace = cfg.race_pace if getattr(observation, "phase", "") == "race" else cfg.pace
        pace = max(min(cfg.min_pace, base_pace), base_pace - cfg.strike_penalty * strikes)
        speed = speed_target * pace * math.sqrt(min(1.0, grip)) * max(0.5, 1.0 - cfg.damage_slowdown * damage)
        curvature = math.tan(abs(steer)) / WHEELBASE_M
        speed = min(speed, math.sqrt(cfg.lateral_accel_mps2 * min(1.0, grip) / max(curvature, 1e-3)), limit)
        if damage >= 0.7:
            speed = min(speed, 2.5)

        steer = float(np.clip(_finite(steer, 0.0), -MAX_STEER_RAD, MAX_STEER_RAD))
        speed = float(np.clip(_finite(speed, 0.0), 0.0, MAX_SPEED_MPS))
        self._steer = steer
        pit, pit_compound = self._pit(observation, wear, compound)
        return Action(steer, speed, pit, pit_compound)

    # ----------------------------------------------------------------- inputs
    @staticmethod
    def _car(observation: Observation) -> tuple[float, str, float, int]:
        state = getattr(observation, "car_state", None)
        situation = getattr(observation, "situation", None)
        wear = getattr(observation, "tyre_wear", None)
        if wear is None and state is not None:
            wear = getattr(state, "tyre_wear", None)
        compound = getattr(situation, "tyre_compound", None) or getattr(state, "tyre_compound", None) or "medium"
        damage = _finite(getattr(state, "damage_fraction", 0.0), 0.0) if state is not None else 0.0
        strikes = int(_finite(getattr(state, "track_limit_strikes", 0), 0)) if state is not None else 0
        return (min(1.0, max(0.0, _finite(wear, 0.0))), compound if compound in COMPOUNDS else "medium",
                min(1.0, max(0.0, damage)), max(0, strikes))

    @staticmethod
    def _grip(observation: Observation, wear: float, compound: str) -> float:
        situation = getattr(observation, "situation", None)
        grip = _finite(getattr(situation, "grip_fraction", None), math.nan) if situation is not None else math.nan
        if not math.isfinite(grip) or grip <= 0:
            grip = _grip_at_wear(DEFAULT_COMPOUND_SPECS[compound], wear)
        return min(1.2, max(0.35, grip))

    def _radar(self, observation: Observation, speed: float, steer: float, narrow: bool = False):
        """Return (speed limit, min steer, max steer, nearest in-path car as (gap_m, lateral_m))."""
        cfg = self.config
        limit, low, high, blocker = math.inf, -MAX_STEER_RAD, MAX_STEER_RAD, None
        curvature = math.tan(steer) / WHEELBASE_M
        for reading in getattr(observation, "opponents", None) or ():
            if not getattr(reading, "valid", False):
                continue
            lon = _finite(getattr(reading, "longitudinal_m", None), math.nan)
            lat = _finite(getattr(reading, "lateral_m", None), math.nan)
            if not (math.isfinite(lon) and math.isfinite(lat)):
                continue
            length = _finite(getattr(reading, "length_m", 0.0), 0.0) or CAR_LENGTH_M
            width = _finite(getattr(reading, "width_m", 0.0), 0.0) or CAR_WIDTH_M
            half_length = (CAR_LENGTH_M + length) / 2
            half_width = (CAR_WIDTH_M + width) / 2

            if lon > half_length and lon < cfg.radar_range_m:            # ahead: keep a safe gap
                if narrow:                                   # passing: only physical overlap counts
                    in_path = abs(lat) < half_width + 0.08
                else:
                    path = float(np.clip(0.5 * curvature * lon * lon, -3.0, 3.0))
                    corridor = half_width + cfg.corridor_margin_m + 0.04 * lon
                    in_path = abs(lat - path) < corridor or abs(lat) < half_width + cfg.corridor_margin_m
                if in_path:
                    gap = lon - half_length
                    if blocker is None or gap < blocker[0]:
                        blocker = (gap, lat)
                    limit = min(limit, max(0.0, (gap - cfg.standstill_gap_m) / cfg.headway_s))
                    closing = _finite(getattr(reading, "closing_speed_mps", 0.0), 0.0)
                    if closing > 0:
                        lead = max(0.0, speed - closing)
                        desired = cfg.standstill_gap_m + cfg.headway_s * lead
                        limit = min(limit, max(0.0, lead + cfg.follow_gain * (gap - desired)))
            if abs(lon) <= half_length + 0.3 and abs(lat) < half_width + 1.0:    # alongside: no squeeze
                clearance = abs(lat) - half_width
                allowed = MAX_STEER_RAD * min(1.0, max(0.0, (clearance - cfg.alongside_clearance_m) / 0.5))
                toward = steer > allowed if lat > 0 else steer < -allowed
                if lat > 0:
                    high = min(high, allowed)
                else:
                    low = max(low, -allowed)
                if toward:
                    limit = min(limit, cfg.alongside_slowdown * max(speed, 1.0))
        return limit, low, high, blocker

    def _pit(self, observation: Observation, wear: float, compound: str) -> tuple[bool, str | None]:
        situation = getattr(observation, "situation", None)
        if situation is None:
            return False, None
        try:
            window = bool(situation.pit_window_open)
            served = bool(situation.mandatory_stop_served)
            used = tuple(getattr(situation, "compounds_used", ()) or ())
            satisfied = bool(getattr(situation, "two_compound_satisfied", False)) or len(set(used)) >= 2
            lap, total = int(situation.lap), int(situation.total_laps)
            degradation = _finite(getattr(situation, "track_degradation", 1.0), 1.0)
        except (AttributeError, TypeError, ValueError):
            return False, None
        info = self.race_info
        if self._pit_from is not None and compound != self._pit_from:
            self._stop_done = True                           # compound changed: our stop was served
        # A car that never pits scores zero, so one stop on a new compound is always made, whatever
        # race_info says; the stop counts as done once any of the three signals confirms it.
        done = served or satisfied or self._stop_done
        must = (not done) or (bool(info.get("mandatory_two_compounds", True))
                              and not (satisfied or self._stop_done))
        if not must:
            self._pit_compound = None
            return False, None
        if not window:
            return False, None
        spec = DEFAULT_COMPOUND_SPECS[compound]
        target = self._pit_lap if self._pit_lap is not None else max(2, math.ceil(0.3 * total))
        if not (lap >= target or wear >= spec["cliff_wear"] - 0.06 or lap >= total - 2):
            return False, None
        if self._pit_compound is None:
            remaining = max(1, total - lap)
            try:
                choice = choose_pit_compound(
                    current_compound=compound, compounds_used=used or (compound,), remaining_laps=remaining,
                    track_degradation=degradation, total_laps=total,
                    track_length_m=_finite(info.get("track_length_m"), 400.0), two_compound_satisfied=satisfied)
            except Exception:
                choice = None
            if choice not in COMPOUNDS or choice == compound:
                choice = next(c for c in ("hard", "medium", "soft") if c != compound)
            self._pit_compound, self._pit_from = choice, compound
        return True, self._pit_compound
