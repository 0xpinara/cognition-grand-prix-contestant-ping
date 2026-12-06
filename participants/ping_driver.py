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
import warnings

import numpy as np

from simulation.grand_prix.policy import Action, Observation

from .cv_planner import road_edges_near
from .pretrained_policy import _limit_blas_threads
from .cv_planner import _centerline, _corridor, racing_line
from .rookie_policy import CHECKPOINT_NAME as ROOKIE_CHECKPOINT, Policy as RookiePolicy, camera_features, \
    features_from_centerline
from .track_model import load_track_policy
from .tyre_strategy import (
    COMPOUNDS, DEFAULT_COMPOUND_SPECS, _grip_at_wear, choose_pit_compound,
    choose_starting_tyre as default_starting_tyre,
)

TRACK_CHECKPOINT = "track.weights.npz"
STANDALONE_PHASES = frozenset(("practice", "preflight", "official", "qualifying", "quali"))

WHEELBASE_M = 0.33
CAR_LENGTH_M = 0.58
CAR_WIDTH_M = 0.31
MAX_STEER_RAD = 0.4
MAX_SPEED_MPS = 6.8


@dataclass(frozen=True)
class SafetyConfig:
    pace: float = 1.5                  # multiplier on the model's target speed in solo phases
    race_pace: float = 1.4             # multiplier when observation.phase == "race" (traffic)
    lateral_accel_mps2: float = 8.0    # cornering cap at full grip, from commanded curvature
    max_brake_mps2: float = 3.2        # conservative braking decel at full grip for kinematic stopping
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
    stuck_ticks: int = 60              # 3 s held still behind a car -> slow pass around it
    pass_speed_mps: float = 1.0
    pass_creep_mps: float = 0.4
    pass_clearance_m: float = 0.8      # lateral offset of the blocking car we steer towards
    pass_timeout_ticks: int = 240
    # GP3 performance options; the defaults reproduce candidate A4 exactly.
    max_speed_mps: float = 8.0           # top speed in solo phases (practice/qualifying)
    race_max_speed_mps: float = 7.6      # top speed when observation.phase == "race"
    race_lateral_accel_mps2: float = 7.0 # 0: same as lateral_accel_mps2
    adaptive_lat: bool = False           # scale the cornering cap by steering stability and visibility
    boost: bool = False                  # raise speed toward a visible-geometry plan when the road is clear
    boost_lat_mps2: float = 6.0
    boost_brake_mps2: float = 4.5
    predictive: bool = False             # extra cap from multi-horizon curvature of the traced road
    predictive_lat_mps2: float = 6.0
    predictive_brake_mps2: float = 4.0
    steer_source: str = "rookie"         # "rookie" | "cnn" (CNN steering + Rookie speed) | "cnn_full"
    grip_vmax: bool = True               # scale the top speed by sqrt(grip) (worn tyres, low grip)
    # Traffic-aware speed control: blend toward proven conservative limits when cars are near.
    traffic_aware: bool = True
    traffic_pace: float = 1.2
    traffic_lateral_accel_mps2: float = 5.0
    traffic_max_speed_mps: float = 6.8
    traffic_zone_ahead_m: float = 15.0
    traffic_zone_behind_m: float = 4.0
    traffic_zone_lat_m: float = 2.5
    traffic_decay: float = 0.975        # per tick (~2 s back to clear-air limits)
    overtake_pack_guard: bool = True     # overtake only a single car with a 12 m clear lane
    active_overtaking: bool = False      # False: never start a pass (predictive avoidance stays on)
    overtake_strict: bool = False        # pass only non-drifting cars with >= 0.45 m edge room; abort on drift
    gc_refreeze_ticks: int = 600         # O(1) gc.freeze() every 30 s (0 = off), see drive()
    # GP4: racing line. The learned steering follows a minimum-curvature line inside the visible road
    # instead of the centre line (cv_planner.racing_line); off by default (= GP3 primary exactly).
    racing_line: bool = False
    line_margin_m: float = 0.33          # car half-width 0.155 m + 0.175 m kept from every visible edge
    line_center_weight: float = 0.5      # pull toward the centre (higher = closer to the centre line)
    line_in_race: bool = True            # also in races, but only in clear air (blends out near cars)
    # GP4: understeer-aware cornering cap. The single-track model needs steering = curvature x (L + K v^2):
    # the kinematic estimate tan(steer) / L overstates the path curvature by (1 + K v^2 / L), 54 % at
    # 8 m/s with the simulator's tyres (K = (1/C_Sf - 1/C_Sr) / (mu g) = 0.0028 rad per m/s^2).
    # 0 = kinematic estimate (GP3 primary exactly).
    understeer_k: float = 0.0015
    # GP4: sight-distance cap. Never faster than the car can slow, within the road the camera has traced,
    # to a speed that takes a sharp unseen corner: v <= sqrt(v_end^2 + 2 b (x_end - 0.15 v)), applied when
    # the trace ends closer than vis_range_m (a hairpin after a straight shrinks the trace to 2-4 m while
    # the car is still straight, so the braking happens before turn-in instead of braking while turning,
    # which spins the single-track car). 0 = off (GP3 primary exactly).
    vis_end_speed_mps: float = 4.5
    vis_brake_mps2: float = 6.0
    vis_range_m: float = 6.0
    vis_straight_steer_rad: float = 0.06 # > 0: only while |steering| is below this (approach on a straight)
    # Devin's GP4 racecraft guards (devin/gp4-racecraft 145e0f2), ported behind flags (off = GP3 primary):
    # hazard_gating: the conservative traffic envelope also engages on low grip (< 0.72), worn tyres
    # (> 0.65), damage (>= 0.20), two or more track-limit strikes (three race breaches = penalty), no
    # visible road and pit entry/exit; "not_required" counts as on-track.
    # miss_recovery: a tick gap of >= 2 (stale command held) widens steering recovery for 2 ticks and,
    # with hazard_gating, engages the envelope for ~6 ticks plus its decay. GP4 tests: no robustness gain
    # under injected misses and +8.5 % lap time, so candidates leave it off.
    # radar_dt_gate: the opponent-track matching gate scales with the tick gap (a car moves further).
    hazard_gating: bool = True
    miss_recovery: bool = False
    radar_dt_gate: bool = True


def _finite(value, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def visible_plan(x: np.ndarray, y: np.ndarray, speed: float, a_lat: float, brake: float, vmax: float,
                 end_speed: float | None) -> float:
    """Speed allowed now so every traced point (2 m curvature spacing) can be taken within a_lat after
    braking at `brake`; `end_speed` (if not None) also constrains the last visible point."""
    if len(x) < 9:
        return vmax if end_speed is None else min(vmax, end_speed)
    xs, ys = x[::8], y[::8]
    dx, dy = np.diff(xs), np.diff(ys)
    seg = np.hypot(dx, dy)
    if len(seg) < 2:
        return vmax if end_speed is None else min(vmax, end_speed)
    curvature = np.abs(np.diff(np.arctan2(dy, dx))) / np.maximum((seg[:-1] + seg[1:]) / 2, 1e-6)
    limits = np.sqrt(a_lat / np.maximum(curvature, 1e-4))
    distance = xs[1:-1]
    if end_speed is not None:
        limits, distance = np.r_[limits, end_speed], np.r_[distance, x[-1]]
    available = np.maximum(0.0, distance - max(0.0, speed) * 0.15 - 0.5)
    return float(min(vmax, np.min(np.sqrt(limits ** 2 + 2.0 * brake * available))))


def plan_pit_lap(race_info: dict) -> int:
    """First lap of the pit window by default so the mandatory stop is guaranteed early;
    at high track degradation (>= 1.5) on >=8-lap races, split closer to 40% of the race
    so the second stint stays below the hard-tyre wear cliff without needing a second stop."""
    start = max(1, int(_finite(race_info.get("pit_window_start_lap"), 2)))
    deg = _finite(race_info.get("track_degradation"), 1.0)
    total = int(_finite(race_info.get("total_laps"), 10))
    end = int(_finite(race_info.get("pit_window_end_lap"), max(start, total - 1)))
    if deg >= 1.5 and total >= 8 and end >= start + 3:
        return min(end - 2, max(start, math.ceil(0.4 * total)))
    return start


class Driver:
    """Official ``driver:Drive`` entry point (instantiated with no arguments)."""

    def __init__(self, config: SafetyConfig | None = None) -> None:
        self.config = config or SafetyConfig()
        self._rookie: RookiePolicy | None = None
        self._track = None
        self._cnn = None
        self.race_info: dict = {}
        self._pit_lap: int | None = None
        self._since_freeze = 0
        self._reset_state()

    def _reset_state(self) -> None:
        self._steer = 0.0
        self._pit_compound: str | None = None
        self._pit_from: str | None = None
        self._compound_change_ticks = 0
        self._stop_done = False
        self._held = 0
        self._pass_side = 0
        self._pass_ticks = 0
        self._overtake_side = 0
        self._overtake_ticks = 0
        self._opp_tracks: list[tuple[float, float, float, float]] = []
        self._traffic = 0.0
        self._miss_recovery = 0
        self._last_tick = -1
        self._geometry = None
        self._jitter = 0.0
        self._in_pit = False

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
        # A first-time floating-point warning formats its message and reads source lines from disk;
        # never let that I/O land inside a timed tick.
        warnings.filterwarnings("ignore", category=RuntimeWarning, module=r"participants")
        if rookie.is_file():
            self._rookie, self._track = RookiePolicy.load(rookie), None
        else:
            self._rookie, self._track = None, load_track_policy(track)
        if self.config.steer_source != "rookie":
            from .challenger_policy import CHECKPOINT_NAME as CNN_CHECKPOINT, load_challenger_policy
            if not (weights_dir / CNN_CHECKPOINT).is_file():
                raise FileNotFoundError(f"steer_source={self.config.steer_source!r} needs {CNN_CHECKPOINT} in {weights_dir}")
            self._cnn = load_challenger_policy(weights_dir / CNN_CHECKPOINT)
        self._warm_up()
        gc.collect()                                         # keep collector pauses out of control ticks
        gc.freeze()
        # The first timed drive() freezes again, covering what the host allocated after load().
        self._since_freeze = max(0, self.config.gc_refreeze_ticks - 1)

    def _warm_up(self) -> None:
        """Run every control path once inside the untimed load(): solo phases, then race ticks with
        radar traffic ahead / alongside / behind, the pit window and pit-lane states, a missing road
        and the exception fallback. State is reset afterwards, so the first timed action is unchanged."""
        frame = np.full((240, 320, 3), 96, dtype=np.uint8)   # grey road fills the lower image
        frame[:100] = (90, 140, 200)
        for tick in range(3):
            self.drive(Observation(frame, 2.0, tick, "preflight"))
        try:
            self._warm_up_race(frame)
        except Exception:                                    # warm-up must never fail load()
            pass
        self._reset_state()

    def _warm_up_race(self, frame: np.ndarray) -> None:
        from simulation.grand_prix.policy import CarState, OpponentReading, RaceSituation

        def car(lon: float, lat: float, closing: float = 0.0) -> OpponentReading:
            return OpponentReading(valid=True, range_m=math.hypot(lon, lat), longitudinal_m=lon, lateral_m=lat,
                                   side=1 if lat >= 0 else -1, track_gap_m=lon, closing_speed_mps=closing,
                                   track_closing_speed_mps=closing, length_m=CAR_LENGTH_M, width_m=CAR_WIDTH_M)

        # Road between grass so road_edges_near() finds edges and runs its np.median() path, which the
        # alongside evasion and stopped-car pass reach for the first time only in a race.
        road = np.full_like(frame, (40, 140, 40))
        road[:100] = (90, 140, 200)
        for row in range(110, frame.shape[0]):
            half = 12 + int((row - 110) * 1.15)
            road[row, 160 - half:160 + half] = (96, 96, 96)
        road_edges_near(road)
        empty = OpponentReading()
        layouts = (
            (car(3.0, 0.0, 1.5), car(0.1, 0.45, -0.2), car(-2.0, -0.4, 1.0), car(8.0, 1.2)),
            (car(1.2, 0.05, 2.5), car(0.0, -0.40, 0.3), empty, empty),
            (empty, empty, empty, empty),
        )
        tick, previous = 0, None
        for i, status in enumerate(("none", "requested", "pit_entry", "in_pit_lane", "pit_exit", "unknown_state")):
            for layout in layouts:
                situation = RaceSituation(
                    position=3, lap=2 + i % 2, total_laps=10, gap_ahead_m=3.0, gap_behind_m=2.0, grip_fraction=0.9,
                    pit_window_open=True, pit_status=status, pit_requested=status != "none",
                    mandatory_stop_served=False, tyre_compound="medium", tyre_age_laps=1.5, compounds_used=("medium",))
                state = CarState(damage_fraction=0.2 if i == 3 else 0.0, tyre_wear=0.3 + 0.1 * i,
                                 track_limit_strikes=i % 3, tyre_compound="medium")
                self.drive(Observation(road, 3.0 + 0.5 * (tick % 4), tick, "race", tyre_wear=state.tyre_wear,
                                       situation=situation, opponents=layout, car_state=state,
                                       previous_frame=previous))
                tick, previous = tick + 1, road
        self.drive(Observation(np.zeros_like(frame), 2.0, tick, "race"))           # no road visible
        self.drive(Observation(frame[:10], 2.0, tick + 1, "race"))                 # malformed frame: fallback

    def choose_starting_tyre(self, race_info: dict) -> str:
        self.race_info = dict(race_info or {})
        self._pit_lap = plan_pit_lap(self.race_info)
        try:
            choice = default_starting_tyre(self.race_info)
        except Exception:
            choice = "medium"
        return choice if choice in COMPOUNDS else "medium"

    # ----------------------------------------------------------------- control
    @staticmethod
    def _occluders(observation: Observation) -> tuple[tuple[float, float, float, float], ...]:
        occluders = []
        try:
            opponents = getattr(observation, "opponents", None) or ()
        except Exception:
            return ()
        for reading in opponents:
            try:
                if not getattr(reading, "valid", False):
                    continue
                lon = _finite(getattr(reading, "longitudinal_m", None), math.nan)
                lat = _finite(getattr(reading, "lateral_m", None), math.nan)
                if not (math.isfinite(lon) and math.isfinite(lat)) or not (0.9 < lon < 10.5 and abs(lat) < 4.5):
                    continue
                length = _finite(getattr(reading, "length_m", 0.0), 0.0) or CAR_LENGTH_M
                width = _finite(getattr(reading, "width_m", 0.0), 0.0) or CAR_WIDTH_M
                occluders.append((lon, lat, 0.5 * length, 0.5 * width))
            except Exception:
                continue
        return tuple(occluders)

    def _model(self, observation: Observation) -> tuple[float, float] | None:
        speed = _finite(observation.speed_mps, 0.0)
        cfg = self.config
        self._geometry = None
        if self._rookie is not None:
            occluders = self._occluders(observation)
            if not (cfg.boost or cfg.predictive or cfg.adaptive_lat or self._cnn is not None or cfg.racing_line
                    or cfg.vis_end_speed_mps > 0.0):
                features = camera_features(observation.frame, speed, occluders=occluders)
                if features is None:
                    return None
                return self._rookie.predict(*features)
            if cfg.racing_line:
                x, y = self._line(observation, occluders)
            else:
                x, y = _centerline(observation.frame, occluders=occluders)
            rookie = None
            if len(x):
                self._geometry = (x, y)
                rookie = self._rookie.predict(*features_from_centerline(x, y, speed))
            if self._cnn is None:
                return rookie
            cnn_steer, cnn_speed = self._cnn.predict(observation.frame, speed)
            if cfg.steer_source == "cnn_full" or rookie is None:
                return cnn_steer, cnn_speed
            return cnn_steer, rookie[1]                      # CNN perception steers, Rookie sets the speed
        if self._track is not None:
            return self._track.act(observation.frame)
        raise RuntimeError("Driver.load(weights_dir) must be called before drive()")

    def _line(self, observation: Observation, occluders) -> tuple[np.ndarray, np.ndarray]:
        """Traced strips and the line to follow: the racing line in clear air, the centre line in the pit
        lane, near any car (immediately) and while traffic decays (blended), or if the solve fails."""
        cfg = self.config
        x, center, low, high = _corridor(observation.frame, occluders=occluders)
        if len(x) < 6 or self._in_pit:
            return x, center
        strength = 1.0
        if getattr(observation, "phase", "") == "race":
            if not cfg.line_in_race or any(-cfg.traffic_zone_behind_m <= lon <= cfg.traffic_zone_ahead_m
                                           and abs(lat) <= cfg.traffic_zone_lat_m
                                           for lon, lat in self._valid_cars(observation)):
                return x, center
            strength = 1.0 - min(1.0, self._traffic)
        if strength <= 0.0:
            return x, center
        try:
            line = racing_line(x, center, low, high, cfg.line_margin_m, cfg.line_center_weight)
        except Exception:
            return x, center
        if not np.all(np.isfinite(line)):
            return x, center
        return x, center + strength * (line - center)

    def drive(self, observation: Observation) -> Action:
        with np.errstate(all="ignore"):                      # no warning machinery inside a timed tick
            action = self._drive_guarded(observation)
        refreeze = self.config.gc_refreeze_ticks
        if refreeze > 0:
            self._since_freeze += 1
            if self._since_freeze >= refreeze:
                # O(1) list splice: objects alive now (ours or the host worker's) move to the permanent
                # generation, so no later collection walks them. Bounds every GC pause to ~30 s of
                # surviving allocations however long the race runs.
                self._since_freeze = 0
                gc.freeze()
        return action

    def _drive_guarded(self, observation: Observation) -> Action:
        try:
            return self._drive(observation)
        except Exception:                                    # the safety layer must never cost the run
            cfg = self.config
            try:
                base = self._model(observation)
            except Exception:
                base = None
            steer_raw, speed_raw = (0.8 * self._steer, cfg.no_road_speed_mps) if base is None else base
            step = cfg.steer_rate_rad
            steer_target = _finite(steer_raw, self._steer)
            steer = float(np.clip(steer_target, self._steer - step, self._steer + step))
            steer = float(np.clip(_finite(steer, 0.0), -MAX_STEER_RAD, MAX_STEER_RAD))
            self._steer = steer
            curvature = math.tan(abs(steer)) / WHEELBASE_M
            corner_cap = math.sqrt(cfg.lateral_accel_mps2 * 0.7 / max(curvature, 1e-3))
            speed = float(np.clip(min(_finite(speed_raw, cfg.no_road_speed_mps), corner_cap, 2.5), 0.0, MAX_SPEED_MPS))
            try:
                wear, compound, _, _ = self._car(observation)
                pit, pit_compound = self._pit(observation, wear, compound)
                pit = bool(pit)
                if pit_compound is not None and pit_compound not in COMPOUNDS:
                    pit, pit_compound = False, None
            except Exception:
                pit, pit_compound = False, None
            try:
                return Action(steer, speed, pit, pit_compound)
            except Exception:
                return Action(0.0, 0.0)

    def _drive(self, observation: Observation) -> Action:
        cfg = self.config
        tick = getattr(observation, "tick", None)
        dt = 0.05
        missed = False
        if isinstance(tick, int):
            if tick == 0 and self._last_tick > 0:
                self._reset_state()
            elif self._last_tick >= 0 and tick > self._last_tick:
                gap_ticks = tick - self._last_tick
                if cfg.miss_recovery and gap_ticks >= 2:
                    missed = True
                    self._miss_recovery = max(self._miss_recovery, 6)
                dt = min(0.25, max(0.02, 0.05 * gap_ticks))
            self._last_tick = tick
        if self._miss_recovery > 0 and not missed:
            self._miss_recovery -= 1

        speed_now = max(0.0, _finite(observation.speed_mps, 0.0))
        base = self._model(observation)
        if base is None:                                     # no road visible: crawl, unwind steering
            steer_target, speed_target = 0.8 * self._steer, cfg.no_road_speed_mps
        else:
            steer_target = _finite(base[0], self._steer)
            speed_target = _finite(base[1], cfg.no_road_speed_mps)

        step = cfg.steer_rate_rad
        if self._miss_recovery >= 4:                         # a stale command was held for 100-150 ms
            step *= 1.4
        steer = float(np.clip(steer_target, self._steer - step, self._steer + step))

        try:
            wear, compound, damage, strikes = self._car(observation)
        except Exception:
            wear, compound, damage, strikes = 0.0, "medium", 0.0, 0
        try:
            grip = self._grip(observation, wear, compound)
        except Exception:
            grip = 0.85

        edges_cache: list = []

        def get_edges():
            if not edges_cache:
                try:
                    edges_cache.append(road_edges_near(observation.frame))
                except Exception:
                    edges_cache.append(None)
            return edges_cache[0]

        limit, steer_low, steer_high, blocker = self._radar(
            observation, speed_now, steer, grip=grip, dt=dt, get_edges=get_edges, update_tracks=True)

        # Emergency-braking steering stability: damp sudden steering reversals under hard braking.
        if limit < 0.55 * speed_now and speed_now > 2.5 and self._pass_side == 0:
            steer = float(np.clip(steer, self._steer - 0.09, self._steer + 0.09))

        situation = getattr(observation, "situation", None)
        pit_status = str(getattr(situation, "pit_status", "none") or "none").lower()
        # pit_status values are undocumented: known on-track states allow the stopped-car pass
        # after stuck_ticks; a positively identified pit-lane/box state never passes; any unknown
        # state is not assumed safe and waits 6x stuck_ticks (18 s), so it cannot deadlock either.
        on_track = pit_status in ("none", "", "track", "on_track", "racing", "requested", "queued", "pending",
                                  "open", "closed", "window_open", "window_closed", "available", "unavailable") \
            or (cfg.hazard_gating and pit_status == "not_required")
        in_pit = (not on_track) and any(word in pit_status for word in (
            "lane", "box", "servic", "pitting", "in_pit", "entry", "entering", "exit"))
        pass_wait = cfg.stuck_ticks * (1 if on_track else 6)
        self._in_pit = in_pit

        if self._pass_side:                                  # slow pass around a car that stopped
            self._pass_ticks += 1
            if (self._pass_ticks > 20 and (blocker is None or blocker[0] > 3.0)) \
                    or self._pass_ticks > cfg.pass_timeout_ticks or in_pit:
                self._pass_side = self._held = 0
            else:
                limit, steer_low, steer_high, near = self._radar(
                    observation, speed_now, steer, grip=grip, narrow=True)
                target = near or blocker
                if target is not None:
                    shortfall = cfg.pass_clearance_m + self._pass_side * target[1]
                    extra = self._pass_side * min(MAX_STEER_RAD, max(0.0, shortfall))
                    try:
                        edges = road_edges_near(observation.frame)
                    except Exception:
                        edges = None
                    if edges is not None:
                        edge_margin = edges[1] if self._pass_side > 0 else -edges[0]
                        opp_margin = -edges[0] if self._pass_side > 0 else edges[1]
                        if edge_margin < 0.22:
                            if opp_margin > edge_margin + 0.20 and self._pass_ticks < 40:
                                self._pass_side = -self._pass_side
                                shortfall = cfg.pass_clearance_m + self._pass_side * target[1]
                                extra = self._pass_side * min(MAX_STEER_RAD, max(0.0, shortfall))
                            else:
                                extra = 0.0
                    steer += extra
                if near is not None and near[0] > 0.35:
                    limit = max(limit, cfg.pass_creep_mps)
                limit = min(limit, cfg.pass_speed_mps)
        elif (blocker is not None and limit < 0.5 and speed_now < 0.3 and speed_target > 1.0
              and not in_pit):
            self._held += 1
            if self._held >= pass_wait:
                lat = blocker[1]
                try:
                    edges = road_edges_near(observation.frame)
                except Exception:
                    edges = None
                if edges is not None:
                    room_left = edges[1] - (lat + CAR_WIDTH_M)
                    room_right = (lat - CAR_WIDTH_M) - edges[0]
                    if abs(room_left - room_right) > 0.05:
                        self._pass_side = 1 if room_left > room_right else -1
                    else:
                        self._pass_side = -1 if lat > 0.05 else 1 if lat < -0.05 else (1 if steer > 0 else -1)
                else:
                    self._pass_side = -1 if lat > 0.05 else 1 if lat < -0.05 else (1 if steer > 0 else -1)
                self._pass_ticks = 0
        else:
            self._held = 0

        # Track-boundary-aware active overtaking of slower cars on straight sections.
        if self._pass_side or in_pit or grip < 0.78 or damage >= 0.3 or strikes >= 3:
            self._overtake_side = 0
            self._overtake_ticks = 0
        elif self._overtake_side:
            self._overtake_ticks += 1
            abort = False
            if cfg.overtake_strict:
                edges_now = get_edges()
                margin_now = (edges_now[1] if self._overtake_side > 0 else -edges_now[0]) if edges_now is not None else 0.0
                drift = self._track_velocity(blocker) if blocker is not None else None
                abort = margin_now < 0.45 or (drift is not None and self._overtake_side * drift[1] > 0.20)
            if abort or (blocker is None and self._overtake_ticks > 20) or abs(steer_target) > 0.24 \
                    or self._overtake_ticks > 160:
                self._overtake_side = 0
                self._overtake_ticks = 0
            else:
                edges = get_edges()
                edge_margin = (edges[1] if self._overtake_side > 0 else -edges[0]) if edges is not None else 1.0
                if blocker is not None:
                    lat_sep = -self._overtake_side * blocker[1]
                    if lat_sep < 0.62 and edge_margin > 0.28:
                        bias = self._overtake_side * min(0.24, max(0.10, 0.45 * (0.62 - lat_sep)))
                        # Override centerline-return pull while still moving into the open lane.
                        if self._overtake_side * steer < abs(bias):
                            steer = bias
                    # Once laterally offset past the blocker, re-evaluate radar with narrow corridor.
                    if lat_sep > CAR_WIDTH_M + 0.12:
                        limit, steer_low, steer_high, _ = self._radar(
                            observation, speed_now, steer, grip=grip, narrow=True,
                            dt=dt, get_edges=get_edges, update_tracks=False)
                elif edge_margin > 0.28:
                    # Passing alongside/ahead: hold slight offset until clear.
                    steer = float(np.clip(steer + self._overtake_side * 0.04, -MAX_STEER_RAD, MAX_STEER_RAD))
        elif (cfg.active_overtaking and blocker is not None and 0.8 <= blocker[0] <= 6.0 and speed_now > 1.0
              and speed_target > speed_now + 0.4 and abs(steer_target) < 0.16):
            edges = get_edges()
            if edges is not None:
                blat = blocker[1]
                room_left = edges[1] - (blat + CAR_WIDTH_M + 0.18)
                room_right = (blat - CAR_WIDTH_M - 0.18) - edges[0]
                side = 0
                if room_left >= 0.36 and room_left >= room_right:
                    side = 1
                elif room_right >= 0.36:
                    side = -1
                guard_ok = (not cfg.overtake_pack_guard
                            or (self._cars_ahead(observation, 15.0) <= 1
                                and self._lane_clear(observation, side, ahead_m=12.0)))
                if guard_ok and cfg.overtake_strict and side != 0:
                    room = room_left if side > 0 else room_right
                    drift = self._track_velocity(blocker)
                    guard_ok = (room >= 0.45 and (drift is None or abs(drift[1]) <= 0.15)
                                and sum(1 for lon, lat in self._valid_cars(observation)
                                        if 0.0 < lon <= 15.0 and abs(lat) <= 7.0) <= 1)
                if side != 0 and guard_ok and self._lane_clear(observation, side):
                    self._overtake_side = side
                    self._overtake_ticks = 0

        steer = float(np.clip(steer, steer_low, steer_high))

        hazard = in_pit
        if cfg.hazard_gating:
            hazard = (in_pit or self._miss_recovery > 0 or grip < 0.72 or wear > 0.65 or damage >= 0.20
                      or strikes >= 2 or base is None or pit_status in ("pit_entry", "pit_exit"))
        tau = self._traffic_level(observation, hazard) if cfg.traffic_aware else 0.0
        base_pace = cfg.race_pace if getattr(observation, "phase", "") == "race" else cfg.pace
        if tau > 0.0 and cfg.traffic_pace < base_pace:
            base_pace += tau * (cfg.traffic_pace - base_pace)
        pace = max(min(cfg.min_pace, base_pace), base_pace - cfg.strike_penalty * strikes)
        race = getattr(observation, "phase", "") == "race"
        vmax = cfg.race_max_speed_mps if race else cfg.max_speed_mps
        if tau > 0.0 and cfg.traffic_max_speed_mps < vmax:
            vmax += tau * (cfg.traffic_max_speed_mps - vmax)
        g = min(1.0, grip)
        if cfg.grip_vmax:
            vmax *= math.sqrt(g)
        paced = speed_target * pace
        geometry = self._geometry
        if cfg.boost and geometry is not None and geometry[0][-1] >= 9.9:
            paced = max(paced, visible_plan(*geometry, speed_now, cfg.boost_lat_mps2 * g,
                                            cfg.boost_brake_mps2 * g, vmax, vmax))
        speed = paced * math.sqrt(g) * max(0.5, 1.0 - cfg.damage_slowdown * damage)
        eff_steer = max(abs(steer), abs(steer_target))
        # Near cars (tau -> 1) the cap reverts to the kinematic estimate the GP3 primary raced with.
        understeer = max(0.0, cfg.understeer_k) * (1.0 - tau)
        curvature = math.tan(min(MAX_STEER_RAD, eff_steer)) / (WHEELBASE_M + understeer * speed_now ** 2)
        a_lat = cfg.race_lateral_accel_mps2 if (race and cfg.race_lateral_accel_mps2 > 0) else cfg.lateral_accel_mps2
        if tau > 0.0 and cfg.traffic_lateral_accel_mps2 < a_lat:
            a_lat += tau * (cfg.traffic_lateral_accel_mps2 - a_lat)
        if cfg.adaptive_lat:
            self._jitter = 0.9 * self._jitter + 0.1 * abs(steer - self._steer)
            stability = 1.0 - min(0.15, max(0.0, 5.0 * (self._jitter - 0.03)))
            visible = geometry[0][-1] if geometry is not None else 0.0
            visibility = 1.0 if visible >= 3.0 else 0.9 if visible >= 2.0 else 0.8
            a_lat *= stability * visibility
        speed = min(speed, math.sqrt(a_lat * g / max(curvature, 1e-3)), limit)
        if cfg.predictive and geometry is not None:
            speed = min(speed, visible_plan(*geometry, speed_now, cfg.predictive_lat_mps2 * g,
                                            cfg.predictive_brake_mps2 * g, vmax, None))
        if cfg.vis_end_speed_mps > 0.0 and geometry is not None and len(geometry[0]) \
                and geometry[0][-1] < cfg.vis_range_m \
                and (cfg.vis_straight_steer_rad <= 0.0 or abs(self._steer) < cfg.vis_straight_steer_rad):
            room = max(0.0, float(geometry[0][-1]) - 0.15 * speed_now)
            speed = min(speed, math.sqrt(cfg.vis_end_speed_mps ** 2 * g + 2.0 * cfg.vis_brake_mps2 * g * room))
        if damage >= 0.7:
            speed = min(speed, 2.5)

        steer = float(np.clip(_finite(steer, 0.0), -MAX_STEER_RAD, MAX_STEER_RAD))
        speed = float(np.clip(_finite(speed, 0.0), 0.0, vmax))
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

    @staticmethod
    def _valid_cars(observation: Observation):
        try:
            opponents = getattr(observation, "opponents", None) or ()
        except Exception:
            return
        for reading in opponents:
            try:
                if not getattr(reading, "valid", False):
                    continue
                lon = _finite(getattr(reading, "longitudinal_m", None), math.nan)
                lat = _finite(getattr(reading, "lateral_m", None), math.nan)
            except Exception:
                continue
            if math.isfinite(lon) and math.isfinite(lat):
                yield lon, lat

    def _track_velocity(self, blocker) -> tuple[float, float] | None:
        """(v_lon, v_lat) of the tracked car nearest to the blocker (bumper gap, lateral), if any."""
        gap, lat = blocker
        best, best_d = None, 1.0
        for t_lon, t_lat, v_lon, v_lat in self._opp_tracks:
            d = abs(t_lat - lat) + abs(t_lon - (gap + CAR_LENGTH_M))
            if d < best_d:
                best, best_d = (v_lon, v_lat), d
        return best

    def _cars_ahead(self, observation: Observation, ahead_m: float) -> int:
        return sum(1 for lon, lat in self._valid_cars(observation) if 0.0 < lon <= ahead_m and abs(lat) < 2.5)

    def _traffic_level(self, observation: Observation, in_pit: bool) -> float:
        """1.0 with a car in the influence zone (or in the pit lane), decaying to 0.0 in clear air."""
        cfg = self.config
        near = in_pit or any(-cfg.traffic_zone_behind_m <= lon <= cfg.traffic_zone_ahead_m
                             and abs(lat) <= cfg.traffic_zone_lat_m for lon, lat in self._valid_cars(observation))
        self._traffic = 1.0 if near else self._traffic * cfg.traffic_decay
        if self._traffic < 0.02:
            self._traffic = 0.0
        return self._traffic

    @staticmethod
    def _lane_clear(observation: Observation, side: int, ahead_m: float = 7.5) -> bool:
        try:
            opponents = getattr(observation, "opponents", None) or ()
        except Exception:
            return False
        for reading in opponents:
            try:
                if not getattr(reading, "valid", False):
                    continue
                lon = _finite(getattr(reading, "longitudinal_m", None), math.nan)
                lat = _finite(getattr(reading, "lateral_m", None), math.nan)
                if not (math.isfinite(lon) and math.isfinite(lat)):
                    continue
                if -2.5 <= lon <= ahead_m and side * lat > 0.20 and abs(lat) < 1.35:
                    return False
            except Exception:
                continue
        return True

    def _match_track(self, lon: float, lat: float, prev_tracks: list[tuple[float, float, float, float]],
                     used: set[int], dt: float) -> tuple[float, float]:
        max_d = 0.85 * max(1.0, dt / 0.05) if self.config.radar_dt_gate else 0.85
        best_i, best_d2 = -1, max_d * max_d
        for i, (plon, plat, _, _) in enumerate(prev_tracks):
            if i in used:
                continue
            d2 = (lon - plon) ** 2 + (lat - plat) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_i = i
        if best_i < 0:
            return 0.0, 0.0
        used.add(best_i)
        plon, plat, pvlon, pvlat = prev_tracks[best_i]
        raw_vlon = max(-10.0, min(10.0, (lon - plon) / dt))
        raw_vlat = max(-4.0, min(4.0, (lat - plat) / dt))
        return 0.55 * raw_vlon + 0.45 * pvlon, 0.55 * raw_vlat + 0.45 * pvlat

    def _radar(self, observation: Observation, speed: float, steer: float,
               grip: float = 1.0, narrow: bool = False, dt: float = 0.05,
               get_edges=None, update_tracks: bool = False):
        """Return (speed limit, min steer, max steer, nearest in-path car as (gap_m, lateral_m))."""
        cfg = self.config
        limit, low, high, blocker = math.inf, -MAX_STEER_RAD, MAX_STEER_RAD, None
        curvature = math.tan(steer) / WHEELBASE_M
        a_brake = cfg.max_brake_mps2 * min(1.0, max(0.35, grip))
        try:
            opponents = getattr(observation, "opponents", None) or ()
        except Exception:
            if update_tracks:
                self._opp_tracks = []
            return limit, low, high, blocker

        prev_tracks = self._opp_tracks
        used_tracks: set[int] = set()
        next_tracks: list[tuple[float, float, float, float]] = []

        for reading in opponents:
            try:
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
                track_gap = _finite(getattr(reading, "track_gap_m", 0.0), 0.0)
                closing = _finite(getattr(reading, "closing_speed_mps", 0.0), 0.0)
            except Exception:
                continue

            v_lon, v_lat = self._match_track(lon, lat, prev_tracks, used_tracks, dt)
            next_tracks.append((lon, lat, v_lon, v_lat))

            if lon > 0.0 and lon < cfg.radar_range_m:            # ahead (including close overlap): keep safe gap
                on_same_segment = abs(track_gap) <= 1e-6 or abs(track_gap) <= cfg.radar_range_m
                if on_same_segment:
                    if narrow or lon <= half_length:
                        corridor = half_width + 0.08
                        in_path = abs(lat) < corridor
                    else:
                        lon_proj = min(lon, 3.5)
                        path = float(np.clip(0.5 * curvature * lon_proj * lon_proj, -1.5, 1.5))
                        corridor = half_width + cfg.corridor_margin_m + 0.04 * min(lon, 6.0)
                        in_path = abs(lat - path) < corridor or abs(lat) < half_width + cfg.corridor_margin_m

                    # Predictive cut-in detection: car outside corridor moving inward rapidly.
                    eff_gap = max(0.0, lon - half_length)
                    if not in_path and not narrow and lon < 6.5 and abs(lat) < 1.8:
                        inward_v = -math.copysign(v_lat, lat) if abs(lat) > 1e-3 else 0.0
                        if inward_v > 0.25:
                            t_enter = (abs(lat) - corridor) / inward_v
                            if 0.0 <= t_enter <= 0.75:
                                v_rel_lon = min(v_lon, -closing) if closing > 0 else v_lon
                                lon_at_entry = lon + min(0.0, v_rel_lon) * t_enter
                                if lon_at_entry < max(4.2, speed * 0.85):
                                    in_path = True
                                    eff_gap = max(0.0, lon_at_entry - half_length)

                    if in_path:
                        if blocker is None or eff_gap < blocker[0]:
                            blocker = (eff_gap, lat)
                        if eff_gap <= 1e-6:
                            limit = 0.0
                        else:
                            v_headway = max(0.0, (eff_gap - cfg.standstill_gap_m) / cfg.headway_s)
                            d_avail = max(0.0, eff_gap - cfg.standstill_gap_m - 0.05 * speed)
                            v_stop = math.sqrt(2.0 * a_brake * d_avail)
                            limit = min(limit, v_headway, v_stop)
                            if closing > 0:
                                lead = max(0.0, speed - closing)
                                desired = cfg.standstill_gap_m + cfg.headway_s * lead
                                v_follow = max(0.0, lead + cfg.follow_gain * (eff_gap - desired))
                                v_kin = math.sqrt(lead * lead + 2.0 * a_brake * d_avail)
                                limit = min(limit, v_follow, v_kin)

            # Alongside & front-quarter overlap: predictive inward-drift evasion + no squeeze.
            if -(half_length + 0.3) <= lon <= half_length + 0.35 and (half_width - 0.05) < abs(lat) < half_width + 1.0:
                clearance = abs(lat) - half_width
                inward_v = max(0.0, -math.copysign(v_lat, lat))
                eff_clearance = clearance - 0.45 * inward_v
                if eff_clearance >= cfg.alongside_clearance_m or (inward_v <= 0.10 and clearance >= 0.16):
                    allowed = MAX_STEER_RAD * min(1.0, max(0.0, (eff_clearance - cfg.alongside_clearance_m) / 0.5))
                    toward = steer > allowed if lat > 0 else steer < -allowed
                    if lat > 0:
                        high = min(high, allowed)
                    else:
                        low = max(low, -allowed)
                    if toward:
                        limit = min(limit, cfg.alongside_slowdown * max(speed, 1.0))
                else:
                    # Active evasion away from an encroaching car, bounded by visible track edge.
                    evade = min(0.24, (cfg.alongside_clearance_m - eff_clearance) * 0.70)
                    edges = get_edges() if get_edges is not None else None
                    if edges is not None:
                        opp_margin = -edges[0] if lat > 0 else edges[1]
                        if opp_margin < 0.28:
                            evade = 0.0
                    if lat > 0:
                        high = min(high, -evade)
                    else:
                        low = max(low, evade)
                    if lon > -0.25:
                        limit = min(limit, max(0.8, speed * 0.70))

            # Faster car approaching from behind on one side: hold lane (do not weave into it).
            if -3.5 <= lon < -half_length and (closing > 0.6 or v_lon > 0.6) and 0.25 < abs(lat) < 1.1:
                if lat > 0:
                    high = min(high, 0.04)
                else:
                    low = max(low, -0.04)

        if low > high:
            mid = 0.5 * (low + high)
            low = high = mid
            limit = min(limit, max(0.8, speed * 0.65))
        if update_tracks:
            self._opp_tracks = next_tracks
        return limit, low, high, blocker

    def _pit(self, observation: Observation, wear: float, compound: str) -> tuple[bool, str | None]:
        # Standalone sessions (documented phases) never need a stop: a request there only costs a
        # practice or qualifying lap. Any other phase string, including "race" and unknown labels,
        # keeps the always-one-stop logic, so a mislabelled race can never skip its mandatory stop.
        if str(getattr(observation, "phase", "") or "").lower() in STANDALONE_PHASES:
            return False, None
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
        spec = DEFAULT_COMPOUND_SPECS[compound]
        if self._pit_from is not None and compound != self._pit_from:
            if compound == self._pit_compound and wear < 0.08:
                self._stop_done = True
            else:
                self._compound_change_ticks += 1
                if self._compound_change_ticks >= 5:
                    self._stop_done = True
        else:
            self._compound_change_ticks = 0
        done = served or satisfied or self._stop_done
        # A car that never pits scores zero: one stop on a new compound is always made, even if
        # race_info is missing or marks the stop optional (contradictory metadata).
        must = (not done) or (
            bool(info.get("mandatory_two_compounds", True)) and not (satisfied or self._stop_done))
        cliff_emergency = (not must) and window and wear >= spec["cliff_wear"] + 0.04 and (total - lap) >= 2
        if not (must or cliff_emergency):
            self._pit_compound = None
            return False, None
        if not window:
            return False, None
        if must:
            target = self._pit_lap if self._pit_lap is not None else max(2, math.ceil(0.3 * total))
            if degradation >= 1.5 and total >= 8:
                target = min(total - 3, max(target, math.ceil(0.4 * total)))
            if not (lap >= target or wear >= spec["cliff_wear"] - 0.06 or lap >= total - 2):
                return False, None
        if self._pit_compound is None or (must and self._pit_compound == compound):
            remaining = max(1, total - lap)
            try:
                choice = choose_pit_compound(
                    current_compound=compound, compounds_used=used or (compound,), remaining_laps=remaining,
                    track_degradation=degradation, total_laps=total,
                    track_length_m=_finite(info.get("track_length_m"), 400.0), two_compound_satisfied=satisfied)
            except Exception:
                choice = None
            if choice not in COMPOUNDS or (must and choice == compound):
                choice = next(c for c in ("hard", "medium", "soft") if c != compound)
            self._pit_compound, self._pit_from = choice, compound
        return True, self._pit_compound
