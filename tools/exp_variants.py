"""Experimental driver variants for tools/exp_harness.py (local evaluation only, never deployed).

`Incumbent` is the frozen candidate's driver logic. Planner variants keep the learned Rookie
steering and replace (or cap) its target speed with a physics speed plan computed from the road
centre line traced in the camera image: multi-horizon curvature at ~1 m spacing out to the
visible distance, a lateral-acceleration corner limit, and braking-distance anticipation
(v_allowed = sqrt(v_corner^2 + 2 * brake * distance_left)), all scaled by grip.
"""
import math

import numpy as np

from participants.cv_planner import _centerline
from participants.ping_driver import Driver, SafetyConfig, _finite
from participants.rookie_policy import _AHEAD, _NEAR


def features_from(x, y, speed):
    near = np.interp(_NEAR, x, y)
    ahead = np.interp(_AHEAD, x, y)
    slope = np.diff(ahead)
    bends = np.diff(np.arctan(slope))
    lookahead = np.clip(0.9 + 0.16 * speed, 1.0, 1.75)
    forward = min(lookahead, x[-1])
    lateral = float(np.interp(forward, x, y))
    pursuit = 2 * lateral / (forward ** 2 + lateral ** 2)
    return (np.r_[near, slope, bends, x[-1], speed, lateral, pursuit],
            np.r_[-near, -slope, -bends, x[-1], speed, -lateral, -pursuit])


def plan_speed(x, y, speed, *, a_lat, brake, reaction, vmax, v_end, spacing=4):
    """Speed allowed now so that every visible point can be taken within a_lat after braking."""
    if len(x) < 2 * spacing + 1:
        return v_end
    xs, ys = x[::spacing], y[::spacing]
    dx, dy = np.diff(xs), np.diff(ys)
    seg = np.hypot(dx, dy)
    curvature = np.abs(np.diff(np.arctan2(dy, dx))) / np.maximum((seg[:-1] + seg[1:]) / 2, 1e-6)
    limits = np.sqrt(a_lat / np.maximum(curvature, 1e-4))
    distance = xs[1:-1]
    end = v_end if x[-1] < 9.9 else vmax                   # road leaves the view early: be ready for it
    limits, distance = np.r_[limits, end], np.r_[distance, x[-1]]
    available = np.maximum(0.0, distance - max(0.0, speed) * reaction - 0.6)
    return float(min(vmax, np.min(np.sqrt(limits ** 2 + 2 * brake * available))))


class Incumbent(Driver):
    """Frozen candidate logic (A2 code; identical to A in solo laps)."""


class _Planner(Driver):
    plan = dict(a_lat=5.0, brake=4.0, reaction=0.2, vmax=6.8, v_end=2.5)
    hybrid_pace = None          # None: planner speed only; else min(model * pace, plan)
    config_overrides = {}

    def __init__(self):
        super().__init__(SafetyConfig(pace=1.0, race_pace=1.0, **self.config_overrides))

    def _model(self, observation):
        speed = _finite(observation.speed_mps, 0.0)
        x, y = _centerline(observation.frame)
        if not len(x):
            return None
        steer, model_speed = self._rookie.predict(*features_from(x, y, speed))
        grip = self._grip(observation, *self._car(observation)[:2])
        plan = dict(self.plan)
        plan["a_lat"] *= min(1.0, grip)
        plan["brake"] *= min(1.0, grip)
        planned = plan_speed(x, y, speed, **plan)
        if self.hybrid_pace is not None:
            planned = min(model_speed * self.hybrid_pace, planned)
        return steer, planned / math.sqrt(min(1.0, grip))  # grip already applied inside the plan


def _planner(name, hybrid=None, cap=None, **plan):
    overrides = {"lateral_accel_mps2": cap} if cap else {}
    return type(name, (_Planner,), {"plan": {**_Planner.plan, **plan}, "hybrid_pace": hybrid,
                                     "config_overrides": overrides})


# cv_planner's own settings (the organizer's Godot vision teacher): a_lat 4.2, brake 3.4, 0.25 s, end 1.6
Plan42 = _planner("Plan42", a_lat=4.2, brake=3.4, reaction=0.25, v_end=1.6, cap=6.0)
Plan50 = _planner("Plan50", a_lat=5.0, brake=4.0, reaction=0.2, v_end=2.5, cap=6.5)
Plan60 = _planner("Plan60", a_lat=6.0, brake=4.5, reaction=0.15, v_end=3.0, cap=7.5)
Plan70 = _planner("Plan70", a_lat=7.0, brake=5.0, reaction=0.15, v_end=3.0, cap=8.5)
Hyb15_50 = _planner("Hyb15_50", hybrid=1.5, a_lat=5.0, brake=4.0, reaction=0.2, v_end=2.5, cap=6.5)
Hyb15_60 = _planner("Hyb15_60", hybrid=1.5, a_lat=6.0, brake=4.5, reaction=0.15, v_end=3.0, cap=7.5)


class SmoothSteer(Incumbent):
    """Incumbent with a tighter steering rate limit (oscillation study)."""

    def __init__(self):
        super().__init__(SafetyConfig(steer_rate_rad=0.08))


class _Boost(_Planner):
    """Model speed x pace, raised (never lowered) toward the plan where the visible road is clear."""
    pace = 1.3

    def _model(self, observation):
        speed = _finite(observation.speed_mps, 0.0)
        x, y = _centerline(observation.frame)
        if not len(x):
            return None
        steer, model_speed = self._rookie.predict(*features_from(x, y, speed))
        grip = self._grip(observation, *self._car(observation)[:2])
        plan = dict(self.plan)
        plan["a_lat"] *= min(1.0, grip)
        plan["brake"] *= min(1.0, grip)
        boosted = max(model_speed * self.pace, plan_speed(x, y, speed, **plan))
        return steer, boosted


def _boost(name, cap=5.0, **plan):
    return type(name, (_Boost,), {"plan": {**_Planner.plan, **plan}, "hybrid_pace": None,
                                   "config_overrides": {"lateral_accel_mps2": cap}})


Boost60 = _boost("Boost60", a_lat=6.0, brake=4.5, reaction=0.15, v_end=3.0)
Boost80 = _boost("Boost80", a_lat=8.0, brake=5.5, reaction=0.15, v_end=4.0, spacing=8)
