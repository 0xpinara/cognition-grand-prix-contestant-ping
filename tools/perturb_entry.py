"""gp-sim entry points that perturb the camera before the PING driver sees it (robustness study).

Usage: tools/sim_laps.sh WEIGHTS tools.perturb_entry:Dark   (local evaluation only, never deployed)
"""
from dataclasses import replace

import numpy as np

from participants.ping_driver import Driver


def _variant(name, transform):
    class Variant(Driver):
        def drive(self, observation):
            frame = np.clip(transform(observation.frame.astype(np.float32)), 0, 255).astype(np.uint8)
            return super().drive(replace(observation, frame=frame, previous_frame=None))
    Variant.__name__ = name
    return Variant


_rng = np.random.default_rng(0)
Dark = _variant("Dark", lambda f: f * 0.65)
Bright = _variant("Bright", lambda f: f * 1.35 + 10)
Warm = _variant("Warm", lambda f: f + np.array([18.0, 4.0, -14.0]))
Cool = _variant("Cool", lambda f: f + np.array([-14.0, 2.0, 20.0]))
Noise = _variant("Noise", lambda f: f + _rng.normal(0.0, 10.0, f.shape))
Contrast = _variant("Contrast", lambda f: (f - 110.0) * 0.6 + 110.0)


def _occluder(distance_m: float, lateral_m: float, color=(190, 30, 30), width_m=0.31, height_m=0.12):
    """Paint a car-sized block where a car `distance_m` ahead would appear (cv_planner camera model)."""
    import math

    def paint(frame):
        h, w = frame.shape[:2]
        focal = w / (2 * math.tan(math.radians(50)))
        pitch, cam = math.radians(8), 0.20

        def row(d, z):
            depth = d * math.cos(pitch) + (cam - z) * math.sin(pitch)
            return h / 2 + focal * ((cam - z) * math.cos(pitch) - d * math.sin(pitch)) / depth

        depth = distance_m * math.cos(pitch) + cam * math.sin(pitch)
        left = w / 2 - focal * (lateral_m + width_m / 2) / depth
        right = w / 2 - focal * (lateral_m - width_m / 2) / depth
        top, bottom = row(distance_m, height_m), row(distance_m, 0.0)
        r0, r1 = max(0, int(top)), min(h, int(math.ceil(bottom)) + 1)
        c0, c1 = max(0, int(left)), min(w, int(math.ceil(right)) + 1)
        frame[r0:r1, c0:c1] = color
        return frame
    return paint


Car25 = _variant("Car25", _occluder(2.5, 0.0))
Car40 = _variant("Car40", _occluder(4.0, 0.0))
Car25Left = _variant("Car25Left", _occluder(2.5, 0.5))
Car15 = _variant("Car15", _occluder(1.5, 0.0))
