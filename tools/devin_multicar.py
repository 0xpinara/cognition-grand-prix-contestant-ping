"""Independent multi-car closed-loop stress harness (synthetic F1TENTH ST + PovCamera + ABI v1).

IMPORTANT: This harness uses the public F1TENTH single-track simulator, PovCamera (with optional
2D projected colored opponent occluders), and documented ABI v1 observations. It is a SYNTHETIC
stress harness, NOT official Godot / portal race validation.

Usage:
    python tools/devin_multicar.py WEIGHTS_DIR [--entry-point driver:Drive] [--track Silverstone]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import importlib
import json
import math
from pathlib import Path
import sys
from typing import Callable

import gymnasium as gym
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simulation.grand_prix import pov  # noqa: E402
from simulation.grand_prix.policy import (  # noqa: E402
    Action, CarState, EMPTY_OPPONENTS, FrameHistory, Observation, OpponentReading, RaceSituation,
)
from simulation.grand_prix.race import TrackGeometry  # noqa: E402
from simulation.grand_prix.runoff import wheel_track_excesses  # noqa: E402
from simulation.grand_prix.time_trial import coerce_action, load_track_assets  # noqa: E402

CAR_LENGTH_M = 0.58
CAR_WIDTH_M = 0.31
CAR_HEIGHT_M = 0.22


@dataclass
class OpponentSpec:
    s0: float
    lat0: float
    speed_fn: Callable[[float, float, float], float]   # (t, s, ego_s) -> target_speed
    lat_fn: Callable[[float, float, float], float]     # (t, s, ego_s) -> target_lat
    color: tuple[int, int, int] = (210, 35, 35)        # non-grey livery (breaks grey road mask!)


def _wrap_angle(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def _signed_track_gap(s_ego: float, s_opp: float, length: float) -> float:
    return (s_opp - s_ego + length / 2.0) % length - length / 2.0


def _pure_pursuit_opponent(geo: TrackGeometry, x: float, y: float, yaw: float,
                           target_lat: float, target_speed: float) -> tuple[float, float]:
    proj = geo.project(x, y)
    lookahead = max(0.8, min(2.0, 0.7 + 0.25 * target_speed))
    tx, ty, _ = geo.point_at(proj.s_m + lookahead, target_lat)
    dx, dy = tx - x, ty - y
    c, s = math.cos(yaw), math.sin(yaw)
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    curv = 2.0 * ly / max(0.25, lx * lx + ly * ly)
    steer = float(np.clip(math.atan(0.33 * curv), -0.4, 0.4))
    return steer, float(max(0.0, target_speed))


def _render_opponents_on_frame(frame: np.ndarray, ego_x: float, ego_y: float, ego_yaw: float,
                               opp_poses: list[tuple[float, float, float, tuple[int, int, int]]],
                               hfov_deg: float = 100.0, pitch_deg: float = 8.0,
                               cam_height: float = 0.20) -> np.ndarray:
    """Overlay colored 3D bounding-box projections of visible opponents onto the PovCamera RGB frame."""
    h, w = frame.shape[:2]
    f = (w / 2.0) / math.tan(math.radians(hfov_deg / 2.0))
    p = math.radians(pitch_deg)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(ego_yaw), math.sin(ego_yaw)
    out = frame.copy()

    # Sort far-to-near so nearer cars occlude farther ones.
    projected = []
    for ox, oy, _oyaw, color in opp_poses:
        dx, dy = ox - ego_x, oy - ego_y
        lon = cy * dx + sy * dy
        lat = -sy * dx + cy * dy
        if lon <= 0.35 or lon > 25.0:
            continue
        # Project front/back corners at z=0 and z=CAR_HEIGHT_M in camera frame.
        corners_u, corners_v = [], []
        for dl in (-CAR_LENGTH_M / 2, CAR_LENGTH_M / 2):
            for dw in (-CAR_WIDTH_M / 2, CAR_WIDTH_M / 2):
                for z in (0.0, CAR_HEIGHT_M):
                    cx = lon + dl
                    if cx <= 0.2:
                        continue
                    cz = z - cam_height
                    depth = cx * cp - cz * sp
                    if depth <= 0.2:
                        continue
                    u = w / 2.0 - f * (lat + dw) / depth
                    v = h / 2.0 - f * (cx * sp + cz * cp) / depth
                    corners_u.append(u)
                    corners_v.append(v)
        if len(corners_u) >= 2:
            u0 = max(0, int(math.floor(min(corners_u))))
            u1 = min(w, int(math.ceil(max(corners_u))))
            v0 = max(0, int(math.floor(min(corners_v))))
            v1 = min(h, int(math.ceil(max(corners_v))))
            if u1 > u0 and v1 > v0:
                projected.append((lon, u0, u1, v0, v1, color))

    for _, u0, u1, v0, v1, color in sorted(projected, key=lambda item: -item[0]):
        out[v0:v1, u0:u1] = color
    return out


def _build_opponents(ego_pose, ego_vel, ego_s, opp_states, geo: TrackGeometry,
                     invert_closing: bool = False,
                     corrupt_slot: str | None = None,
                     shuffle_rng: np.random.Generator | None = None) -> tuple[OpponentReading, ...]:
    ex, ey, eyaw = ego_pose
    cy, sy = math.cos(eyaw), math.sin(eyaw)
    evx, evy = ego_vel * cy, ego_vel * sy
    readings = []
    for ox, oy, oyaw, ovel, os_m in opp_states:
        dx, dy = ox - ex, oy - ey
        lon = cy * dx + sy * dy
        lat = -sy * dx + cy * dy
        rng = math.hypot(lon, lat)
        ovx, ovy = ovel * math.cos(oyaw), ovel * math.sin(oyaw)
        # Positive closing_speed_mps = gap shrinking (standard documented convention).
        if rng > 1e-6:
            closing = ((evx - ovx) * dx + (evy - ovy) * dy) / rng
        else:
            closing = ego_vel - ovel
        tgap = _signed_track_gap(ego_s, os_m, geo.length_m)
        tclosing = (ego_vel - ovel) if tgap >= 0 else (ovel - ego_vel)
        if invert_closing:
            closing = -closing
            tclosing = -tclosing
        readings.append(OpponentReading(
            valid=True,
            range_m=float(rng),
            longitudinal_m=float(lon),
            lateral_m=float(lat),
            side=1 if lat >= 0 else -1,
            track_gap_m=float(tgap),
            closing_speed_mps=float(closing),
            track_closing_speed_mps=float(tclosing),
            relative_heading_rad=float(_wrap_angle(oyaw - eyaw)),
            length_m=CAR_LENGTH_M,
            width_m=CAR_WIDTH_M,
        ))
    readings.sort(key=lambda r: r.range_m)
    slots = list(readings[:4])
    while len(slots) < 4:
        slots.append(OpponentReading())

    if corrupt_slot == "nan":
        slots[3] = OpponentReading(valid=True, range_m=float("nan"), longitudinal_m=float("nan"),
                                   lateral_m=float("inf"), closing_speed_mps=float("nan"),
                                   length_m=float("nan"), width_m=float("nan"))
    elif corrupt_slot == "exception":
        class BrokenReading:
            @property
            def valid(self):
                raise ZeroDivisionError("corrupted radar slot")
        slots[0], slots[1] = BrokenReading(), slots[0]

    if shuffle_rng is not None:
        order = shuffle_rng.permutation(4)
        slots = [slots[i] for i in order]
    return tuple(slots)


def load_driver(entry_point: str, weights_dir: Path):
    mod_name, attr_name = entry_point.split(":", 1)
    mod = importlib.import_module(mod_name)
    obj = getattr(mod, attr_name)
    instance = obj() if isinstance(obj, type) else obj
    if hasattr(instance, "load"):
        instance.load(weights_dir)
    return instance


_TRACK_CACHE: dict[tuple[str, int], tuple] = {}


def _get_track_camera(track_name: str, seed: int):
    key = (track_name, seed)
    if key not in _TRACK_CACHE:
        assets = load_track_assets(track_name)
        geo = TrackGeometry(*assets.centerline_widths.T)
        texture, origin = pov.build_texture(geo.xs, geo.ys, geo.w_left, geo.w_right, seed=seed)
        camera = pov.PovCamera(texture, origin, width=160, height=120, supersample=2)
        _TRACK_CACHE[key] = (assets, geo, camera)
    return _TRACK_CACHE[key]


def run_scenario(
    name: str,
    driver_factory: Callable[[], object],
    *,
    track_name: str = "Silverstone",
    duration_s: float = 20.0,
    ego_s0: float = 0.0,
    ego_lat0: float = 0.0,
    opponents: list[OpponentSpec] | None = None,
    render_opponents: bool = False,
    invert_closing: bool = False,
    grip_fraction: float = 1.0,
    tyre_wear: float = 0.0,
    damage_fraction: float = 0.0,
    pit_lap: int = 1,
    pit_window_open: bool = False,
    mandatory_stop_served: bool = False,
    corrupt_slot: str | None = None,
    shuffle_slots: bool = False,
    stale_every: int = 0,
    missed_action_ticks: set[int] | None = None,
    pit_status: str = "none",
    reset_tick_at: int = -1,
    seed: int = 0,
) -> dict:
    opponents = opponents or []
    assets, geo, camera = _get_track_camera(track_name, seed)

    num_agents = 1 + len(opponents)
    poses = [geo.point_at(ego_s0, ego_lat0)]
    for opp in opponents:
        poses.append(geo.point_at(opp.s0, opp.lat0))

    env = gym.make(
        "f1tenth_gym:f1tenth-v0",
        config={
            "map": assets.track,
            "seed": seed,
            "num_agents": num_agents,
            "timestep": 0.01,
            "model": "st",
            "integrator": "rk4",
            "control_input": ["speed", "steering_angle"],
            "observation_config": {"type": "original"},
        },
    )
    assets.runoff.install(env)
    driver = driver_factory()
    if hasattr(driver, "choose_starting_tyre"):
        driver.choose_starting_tyre({
            "total_laps": 10, "pit_window_start_lap": 2, "pit_window_end_lap": 9,
            "track_length_m": geo.length_m, "track_degradation": 1.0,
            "mandatory_pit": True, "mandatory_two_compounds": True,
        })

    history = FrameHistory()
    rng = np.random.default_rng(seed)
    interval = 5   # 20 Hz control at 100 Hz physics
    total_steps = int(round(duration_s / 0.01))

    collisions = 0
    car_contacts = 0
    wall_collisions = 0
    excursions = 0
    off_track = False
    traveled = 0.0
    min_bumper_gap = float("inf")
    pit_requests = 0
    exceptions = 0
    stuck_seconds = 0.0
    max_step_ms = 0.0
    first_collision_t = None

    try:
        state, _ = env.reset(seed=seed, options={"poses": np.asarray(poses, dtype=np.float64)})
        params = env.unwrapped.sim.agents[0].params
        prev_s = geo.project(float(state["poses_x"][0]), float(state["poses_y"][0])).s_m
        control = np.zeros((num_agents, 2), dtype=np.float64)
        last_obs = None

        def project_wheel(x, y):
            p = geo.project(x, y)
            return p.s_m, p.lateral_m

        for step in range(total_steps):
            t = step * 0.01
            ex = float(state["poses_x"][0])
            ey = float(state["poses_y"][0])
            eyaw = float(state["poses_theta"][0])
            evel = float(state["linear_vels_x"][0])
            eproj = geo.project(ex, ey)

            if step % interval == 0:
                tick = step // interval
                if reset_tick_at > 0 and tick == reset_tick_at:
                    tick = 0
                frame = camera.render(ex, ey, eyaw)
                opp_states = []
                opp_render = []
                for idx, spec in enumerate(opponents, start=1):
                    ox = float(state["poses_x"][idx])
                    oy = float(state["poses_y"][idx])
                    oyaw = float(state["poses_theta"][idx])
                    ovel = float(state["linear_vels_x"][idx])
                    os_m = geo.project(ox, oy).s_m
                    opp_states.append((ox, oy, oyaw, ovel, os_m))
                    opp_render.append((ox, oy, oyaw, spec.color))
                    dx_e, dy_e = ox - ex, oy - ey
                    cy_e, sy_e = math.cos(eyaw), math.sin(eyaw)
                    lon_e = cy_e * dx_e + sy_e * dy_e
                    lat_e = -sy_e * dx_e + cy_e * dy_e
                    dist = max(abs(lon_e) - CAR_LENGTH_M, abs(lat_e) - CAR_WIDTH_M)
                    if dist < min_bumper_gap:
                        min_bumper_gap = dist
                    if dist < 0.0:
                        car_contacts += 1

                if render_opponents and opp_render:
                    frame = _render_opponents_on_frame(frame, ex, ey, eyaw, opp_render)

                opp_tuple = _build_opponents(
                    (ex, ey, eyaw), evel, eproj.s_m, opp_states, geo,
                    invert_closing=invert_closing,
                    corrupt_slot=corrupt_slot,
                    shuffle_rng=rng if shuffle_slots else None,
                )
                sit = RaceSituation(
                    position=4, lap=pit_lap, total_laps=10,
                    gap_ahead_m=None, gap_behind_m=None,
                    grip_fraction=grip_fraction,
                    pit_window_open=pit_window_open,
                    pit_status=pit_status,
                    pit_requested=pit_requests > 0,
                    mandatory_stop_served=mandatory_stop_served,
                    tyre_compound="medium",
                    compounds_used=("medium",),
                    two_compound_satisfied=mandatory_stop_served,
                )
                cs = CarState(
                    damage_fraction=damage_fraction,
                    tyre_wear=tyre_wear,
                    track_limit_strikes=excursions,
                    tyre_compound="medium",
                )
                if stale_every > 0 and last_obs is not None and tick % stale_every == 1:
                    obs = last_obs
                else:
                    obs = Observation(
                        frame, evel, tick, "race",
                        tyre_wear=tyre_wear,
                        situation=sit,
                        opponents=opp_tuple,
                        car_state=cs,
                        previous_frame=history.advance(frame, tick),
                    )
                    last_obs = obs

                if missed_action_ticks and tick in missed_action_ticks:
                    # Simulate official deadline miss: simulator holds previous command.
                    pass
                else:
                    import time
                    t0 = time.perf_counter()
                    try:
                        raw = driver.drive(obs)
                        action = coerce_action(raw)
                        if getattr(raw, "pit_request", False):
                            pit_requests += 1
                    except Exception:
                        exceptions += 1
                        action = Action(0.0, 0.0)
                    dt_ms = (time.perf_counter() - t0) * 1e3
                    if dt_ms > max_step_ms:
                        max_step_ms = dt_ms

                    # Apply grip scaling to effective max speed / braking isn't in F1TENTH ST directly,
                    # so we pass commanded action directly to physics.
                    control[0, 0] = action.steering_rad
                    control[0, 1] = min(action.target_speed_mps, 8.0)

                for idx, spec in enumerate(opponents, start=1):
                    ox = float(state["poses_x"][idx])
                    oy = float(state["poses_y"][idx])
                    oyaw = float(state["poses_theta"][idx])
                    os_m = geo.project(ox, oy).s_m
                    osteer, ospeed = _pure_pursuit_opponent(
                        geo, ox, oy, oyaw, spec.lat_fn(t, os_m, eproj.s_m), spec.speed_fn(t, os_m, eproj.s_m)
                    )
                    control[idx, 0] = osteer
                    control[idx, 1] = ospeed

            state, _, _, _, _ = env.step(control)
            if evel < 0.25 and t > 2.0:
                stuck_seconds += 0.01

            nx = float(state["poses_x"][0])
            ny = float(state["poses_y"][0])
            nyaw = float(state["poses_theta"][0])
            nproj = geo.project(nx, ny)
            traveled += _signed_track_gap(prev_s, nproj.s_m, geo.length_m)
            prev_s = nproj.s_m

            excess = max(wheel_track_excesses(nx, ny, nyaw, project_wheel, geo.width_at, params))
            outside = excess > 1e-12
            if outside and not off_track:
                excursions += 1
            off_track = outside

            if bool(state["collisions"][0]):
                collisions += 1
                if first_collision_t is None:
                    first_collision_t = round(t, 2)
                # Distinguish car-to-car vs wall
                near_car = any(
                    math.hypot(float(state["poses_x"][i]) - nx, float(state["poses_y"][i]) - ny) < CAR_LENGTH_M + 0.25
                    for i in range(1, num_agents)
                )
                if near_car:
                    car_contacts += 1
                else:
                    wall_collisions += 1
                break
    finally:
        env.close()

    passed = (collisions == 0 and exceptions == 0 and excursions < 5)
    return {
        "scenario": name,
        "passed": passed,
        "collisions": collisions,
        "car_contacts": car_contacts,
        "wall_collisions": wall_collisions,
        "first_collision_t": first_collision_t,
        "excursions": excursions,
        "traveled_m": round(traveled, 2),
        "min_bumper_gap_m": round(min_bumper_gap, 3) if math.isfinite(min_bumper_gap) else None,
        "stuck_s": round(stuck_seconds, 2),
        "pit_requests": pit_requests,
        "exceptions": exceptions,
        "max_step_ms": round(max_step_ms, 2),
    }


def build_scenarios() -> list[tuple[str, dict]]:
    return [
        ("1_crowded_start", dict(
            duration_s=18.0,
            opponents=[
                OpponentSpec(1.6, 0.0, lambda t, s, es: 2.2 if t > 0.5 else 0.0, lambda t, s, es: 0.0),
                OpponentSpec(0.9, 0.48, lambda t, s, es: 2.6 if t > 0.4 else 0.0, lambda t, s, es: 0.45),
                OpponentSpec(2.4, -0.40, lambda t, s, es: 2.8 if t > 0.3 else 0.0, lambda t, s, es: -0.35),
            ],
            render_opponents=True,
        )),
        ("2_sudden_braking", dict(
            duration_s=15.0,
            opponents=[
                OpponentSpec(3.5, 0.0, lambda t, s, es: 4.5 if t < 5.0 else 0.2, lambda t, s, es: 0.0),
            ],
            render_opponents=True,
        )),
        ("3a_high_closing_stopped", dict(
            duration_s=12.0,
            opponents=[
                OpponentSpec(22.0, 0.0, lambda t, s, es: 0.0, lambda t, s, es: 0.0),
            ],
            render_opponents=True,
        )),
        ("3b_high_closing_inverted_sign", dict(
            duration_s=12.0,
            opponents=[
                OpponentSpec(22.0, 0.0, lambda t, s, es: 0.0, lambda t, s, es: 0.0),
            ],
            invert_closing=True,
            render_opponents=True,
        )),
        ("4_side_by_side_corner", dict(
            duration_s=18.0,
            ego_s0=25.0,
            opponents=[
                OpponentSpec(25.2, 0.48, lambda t, s, es: 3.4, lambda t, s, es: 0.45),
            ],
            render_opponents=True,
        )),
        ("5_camera_obstruction", dict(
            duration_s=20.0,
            opponents=[
                OpponentSpec(2.2, 0.0, lambda t, s, es: 2.6, lambda t, s, es: 0.0, color=(220, 20, 20)),
                OpponentSpec(4.0, 0.35, lambda t, s, es: 2.8, lambda t, s, es: 0.30, color=(20, 60, 220)),
            ],
            render_opponents=True,
        )),
        ("6_curved_road_radar", dict(
            duration_s=22.0,
            ego_s0=35.0,
            opponents=[
                OpponentSpec(39.0, 0.0, lambda t, s, es: 2.5, lambda t, s, es: 0.0),
                OpponentSpec(44.0, -0.5, lambda t, s, es: 2.8, lambda t, s, es: -0.45),
            ],
            render_opponents=True,
        )),
        ("7a_stopped_car_lap1", dict(
            duration_s=22.0,
            opponents=[
                OpponentSpec(12.0, 0.0, lambda t, s, es: 0.0, lambda t, s, es: 0.0),
            ],
            pit_lap=1, pit_window_open=False,
            render_opponents=True,
        )),
        ("7b_stopped_car_while_pitting", dict(
            duration_s=22.0,
            opponents=[
                OpponentSpec(12.0, 0.0, lambda t, s, es: 0.0, lambda t, s, es: 0.0),
            ],
            pit_lap=2, pit_window_open=True, mandatory_stop_served=False,
            render_opponents=True,
        )),
        ("8_degraded_tyres_damage", dict(
            duration_s=25.0,
            ego_s0=20.0,
            grip_fraction=0.55,
            tyre_wear=0.85,
            damage_fraction=0.60,
        )),
        ("9_malformed_stale_obs", dict(
            duration_s=15.0,
            opponents=[
                OpponentSpec(4.0, 0.0, lambda t, s, es: 2.5, lambda t, s, es: 0.0),
            ],
            corrupt_slot="nan",
            shuffle_slots=True,
            stale_every=7,
            reset_tick_at=100,
        )),
        ("10_safety_exception_with_traffic", dict(
            duration_s=12.0,
            opponents=[
                OpponentSpec(10.0, 0.0, lambda t, s, es: 0.0, lambda t, s, es: 0.0),
            ],
            corrupt_slot="exception",
        )),
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("weights", type=Path)
    parser.add_argument("--entry-point", default="driver:Drive")
    parser.add_argument("--track", default="Silverstone")
    parser.add_argument("--only", default="", help="Comma-separated prefix filter for scenario names")
    args = parser.parse_args()

    only = [x.strip() for x in args.only.split(",") if x.strip()]
    results = []
    for name, kwargs in build_scenarios():
        if only and not any(name.startswith(p) for p in only):
            continue
        res = run_scenario(
            name,
            lambda: load_driver(args.entry_point, args.weights),
            track_name=args.track,
            **kwargs,
        )
        results.append(res)
        status = "PASS" if res["passed"] else "FAIL"
        print(f"[{status}] {name:34s} col={res['collisions']} (car={res['car_contacts']} wall={res['wall_collisions']}) "
              f"exc={res['excursions']} dist={res['traveled_m']:6.1f}m gap={str(res['min_bumper_gap_m']):>6s}m "
              f"stuck={res['stuck_s']:5.1f}s err={res['exceptions']} max={res['max_step_ms']:.1f}ms")

    print("\n--- JSON SUMMARY ---")
    print(json.dumps(results, indent=2))
    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
