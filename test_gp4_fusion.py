"""Unit tests for GP4–GP6 Multi-Task SpatialCNN & Confidence-Aware CNN+Geometry Fusion."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from participants.gp4_fusion_driver import GP4FusionDriver
from participants.gp4_fusion_policy import (
    CHECKPOINT_NAME,
    FORMAT_GP4_CNN,
    FORMAT_GP4_FUSION,
    GP4FusionPolicy,
    GP4MultiTaskCNNPolicy,
    load_gp4_policy,
)
from participants.rookie_policy import _COEFFICIENTS, _FEATURES
from simulation.grand_prix.policy import Action, CarState, Observation, OpponentReading, RaceSituation


def _make_dummy_gp4_cnn(path: Path, fusion: bool = False):
    rng = np.random.default_rng(7)
    d = {
        "format": np.array(FORMAT_GP4_FUSION if fusion else FORMAT_GP4_CNN),
        "in_h": np.array(48, dtype=np.int32),
        "in_w": np.array(96, dtype=np.int32),
        "crop_top_frac": np.array(0.25, dtype=np.float32),
        "mirror_avg": np.array(1, dtype=np.int32),
        "conv1_w": (rng.standard_normal((24, 5, 5, 5)) * 0.05).astype(np.float32),
        "conv1_b": np.zeros(24, dtype=np.float32),
        "conv2_w": (rng.standard_normal((32, 24, 3, 3)) * 0.05).astype(np.float32),
        "conv2_b": np.zeros(32, dtype=np.float32),
        "conv3_w": (rng.standard_normal((48, 32, 3, 3)) * 0.05).astype(np.float32),
        "conv3_b": np.zeros(48, dtype=np.float32),
        "conv4_w": (rng.standard_normal((48, 48, 3, 3)) * 0.05).astype(np.float32),
        "conv4_b": np.zeros(48, dtype=np.float32),
        "fc1_w": (rng.standard_normal((96, 48 * 3 * 6 + 1)) * 0.05).astype(np.float32),
        "fc1_b": np.zeros(96, dtype=np.float32),
        "fc2_w": (rng.standard_normal((5, 96)) * 0.05).astype(np.float32),
        "fc2_b": np.zeros(5, dtype=np.float32),
    }
    if fusion:
        d["rookie_center"] = np.zeros(_FEATURES, dtype=np.float64)
        d["rookie_scale"] = np.ones(_FEATURES, dtype=np.float64)
        w = np.zeros((_COEFFICIENTS, 2), dtype=np.float64)
        w[0, 1] = 4.2
        d["rookie_weights"] = w
    np.savez_compressed(path, **d)


class GP4FusionTest(unittest.TestCase):
    def test_multitask_cnn_exact_mirror_symmetry(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / CHECKPOINT_NAME
            _make_dummy_gp4_cnn(p, fusion=False)
            pol = load_gp4_policy(p)
            self.assertIsInstance(pol, GP4MultiTaskCNNPolicy)
            rng = np.random.default_rng(1)
            frame = rng.integers(0, 256, size=(240, 320, 3), dtype=np.uint8)
            st1, sp1, kn1, km1, kf1 = pol.predict_full(frame, 3.5)
            st2, sp2, kn2, km2, kf2 = pol.predict_full(frame[:, ::-1, :].copy(), 3.5)
            self.assertAlmostEqual(st1, -st2, places=5)
            self.assertAlmostEqual(sp1, sp2, places=5)
            self.assertAlmostEqual(kn1, -kn2, places=5)
            self.assertAlmostEqual(km1, -km2, places=5)
            self.assertAlmostEqual(kf1, -kf2, places=5)

    def test_fusion_policy_road_and_occlusion_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / CHECKPOINT_NAME
            _make_dummy_gp4_cnn(p, fusion=True)
            pol = load_gp4_policy(p)
            self.assertIsInstance(pol, GP4FusionPolicy)
            road = np.full((240, 320, 3), 96, dtype=np.uint8)
            road[:90] = (90, 140, 200)
            st, sp = pol.predict(road, 4.0)
            self.assertTrue(-0.4 <= st <= 0.4 and 1.0 <= sp <= 6.8)
            no_road = np.zeros((240, 320, 3), dtype=np.uint8)
            no_road[:, :, 0] = 240
            st2, sp2 = pol.predict(no_road, 3.0)
            self.assertTrue(-0.4 <= st2 <= 0.4 and 1.0 <= sp2 <= 6.8)

    def test_gp4_driver_loads_and_drives_race(self):
        with tempfile.TemporaryDirectory() as tmp:
            wdir = Path(tmp)
            _make_dummy_gp4_cnn(wdir / CHECKPOINT_NAME, fusion=True)
            drv = GP4FusionDriver()
            drv.load(wdir)
            frame = np.full((240, 320, 3), 96, dtype=np.uint8)
            frame[:90] = (90, 140, 200)
            opps = tuple(OpponentReading(True, 3.0, 2.8, 0.2, 1, 2.8, 0.5, 0.4, 0.0, 0.58, 0.31) for _ in range(4))
            sit = RaceSituation(3, 4, 10, 2.8, 3.0, 0.92, True, "none", False, False, "medium", 1.5, ("medium",))
            act = drv.drive(Observation(frame, 4.0, 1, "race", tyre_wear=0.2, situation=sit, opponents=opps, car_state=CarState(0.0, 0.2)))
            self.assertIsInstance(act, Action)
            self.assertTrue(np.isfinite(act.steering_rad) and np.isfinite(act.target_speed_mps))
            self.assertTrue(act.pit_request)


if __name__ == "__main__":
    unittest.main()
