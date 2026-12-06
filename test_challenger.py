"""Unit tests for PING Challenger policies and ChallengerDriver (official ABI compliance)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from simulation.grand_prix.policy import Action, CarState, Observation, OpponentReading, RaceSituation

from participants.challenger_driver import ChallengerDriver
from participants.challenger_policy import (
    CHECKPOINT_NAME,
    FORMAT_HYBRID_RESIDUAL,
    FORMAT_SPATIAL_CNN,
    HybridResidualPolicy,
    SpatialCNNPolicy,
    load_challenger_policy,
)
from participants.rookie_policy import _COEFFICIENTS, _FEATURES


def _make_dummy_spatial_cnn(path: Path, mirror_avg: bool = True) -> None:
    in_h, in_w = 48, 96
    channels = (24, 32, 48, 48)
    trunk_dim, head_dim = 96, 32
    rng = np.random.default_rng(0)
    arrays = {
        "format": np.array(FORMAT_SPATIAL_CNN),
        "in_h": np.array(in_h, dtype=np.int32),
        "in_w": np.array(in_w, dtype=np.int32),
        "channels": np.array(channels, dtype=np.int32),
        "trunk_dim": np.array(trunk_dim, dtype=np.int32),
        "head_dim": np.array(head_dim, dtype=np.int32),
        "mirror_avg": np.array(mirror_avg, dtype=np.bool_),
    }
    c_in = 5
    h, w = in_h, in_w
    for i, c_out in enumerate(channels):
        k = 5 if i == 0 else 3
        arrays[f"conv{i}.weight"] = (rng.standard_normal((k * k * c_in, c_out)) * 0.02).astype(np.float32)
        arrays[f"conv{i}.bias"] = np.zeros((c_out,), dtype=np.float32)
        h = (h + 2 * (k // 2) - k) // 2 + 1
        w = (w + 2 * (k // 2) - k) // 2 + 1
        c_in = c_out
    flat_dim = h * w * c_in
    for name, (d_in, d_out) in (
        ("trunk", (flat_dim + 2, trunk_dim)),
        ("steer_h", (trunk_dim, head_dim)),
        ("steer_out", (head_dim, 1)),
        ("speed_h", (trunk_dim, head_dim)),
        ("speed_out", (head_dim, 1)),
    ):
        arrays[f"{name}.weight"] = (rng.standard_normal((d_in, d_out)) * 0.02).astype(np.float32)
        arrays[f"{name}.bias"] = np.zeros((d_out,), dtype=np.float32)
    np.savez_compressed(path, **arrays)


def _make_dummy_hybrid(path: Path) -> None:
    in_h, in_w = 32, 64
    channels = (16, 24, 32, 32)
    vis_dim, res_dim = 64, 64
    rng = np.random.default_rng(1)
    arrays = {
        "format": np.array(FORMAT_HYBRID_RESIDUAL),
        "in_h": np.array(in_h, dtype=np.int32),
        "in_w": np.array(in_w, dtype=np.int32),
        "channels": np.array(channels, dtype=np.int32),
        "vis_dim": np.array(vis_dim, dtype=np.int32),
        "res_dim": np.array(res_dim, dtype=np.int32),
        "max_delta_steer": np.array(0.18, dtype=np.float32),
        "max_delta_speed": np.array(1.5, dtype=np.float32),
        "rookie_center": np.zeros((_FEATURES,), dtype=np.float64),
        "rookie_scale": np.ones((_FEATURES,), dtype=np.float64),
        "rookie_weights": np.zeros((_COEFFICIENTS, 2), dtype=np.float64),
    }
    c_in = 5
    h, w = in_h, in_w
    for i, c_out in enumerate(channels):
        k = 5 if i == 0 else 3
        arrays[f"conv{i}.weight"] = (rng.standard_normal((k * k * c_in, c_out)) * 0.02).astype(np.float32)
        arrays[f"conv{i}.bias"] = np.zeros((c_out,), dtype=np.float32)
        h = (h + 2 * (k // 2) - k) // 2 + 1
        w = (w + 2 * (k // 2) - k) // 2 + 1
        c_in = c_out
    flat_dim = h * w * c_in
    for name, (d_in, d_out) in (
        ("vis_proj", (flat_dim, vis_dim)),
        ("fb_h", (vis_dim + 2, res_dim)),
        ("fb_out", (res_dim, 2)),
        ("res_h", (vis_dim + 28, res_dim)),
        ("res_out", (res_dim, 2)),
    ):
        arrays[f"{name}.weight"] = (rng.standard_normal((d_in, d_out)) * 0.02).astype(np.float32)
        arrays[f"{name}.bias"] = np.zeros((d_out,), dtype=np.float32)
    np.savez_compressed(path, **arrays)


class TestChallengerPolicies(unittest.TestCase):
    def test_spatial_cnn_load_predict_and_mirror_symmetry(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / CHECKPOINT_NAME
            _make_dummy_spatial_cnn(ckpt, mirror_avg=True)
            pol = load_challenger_policy(ckpt)
            self.assertIsInstance(pol, SpatialCNNPolicy)

            frame = np.random.default_rng(7).integers(0, 255, size=(240, 320, 3), dtype=np.uint8)
            st1, sp1 = pol.predict(frame, 3.2)
            st2, sp2 = pol.predict(frame[:, ::-1, :].copy(), 3.2)
            self.assertAlmostEqual(st1, -st2, places=5)
            self.assertAlmostEqual(sp1, sp2, places=5)

    def test_hybrid_residual_road_and_no_road_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / CHECKPOINT_NAME
            _make_dummy_hybrid(ckpt)
            pol = load_challenger_policy(ckpt)
            self.assertIsInstance(pol, HybridResidualPolicy)

            # Grey road frame
            road_frame = np.full((240, 320, 3), 96, dtype=np.uint8)
            road_frame[:90] = (90, 140, 200)
            st_r, sp_r = pol.predict(road_frame, 3.0)
            self.assertTrue(-0.4 <= st_r <= 0.4)
            self.assertTrue(1.0 <= sp_r <= 6.8)

            # Pure red frame (no road visible -> visual fallback branch)
            no_road = np.zeros((120, 160, 3), dtype=np.uint8)
            no_road[:, :, 0] = 250
            st_n, sp_n = pol.predict(no_road, 2.0)
            self.assertTrue(-0.4 <= st_n <= 0.4)
            self.assertTrue(1.0 <= sp_n <= 6.8)

    def test_challenger_driver_abi_and_safety_integration(self):
        with tempfile.TemporaryDirectory() as tmp:
            wdir = Path(tmp)
            _make_dummy_hybrid(wdir / CHECKPOINT_NAME)
            drv = ChallengerDriver()
            drv.load(wdir)
            self.assertIn(drv.choose_starting_tyre({"total_laps": 10}), ("soft", "medium", "hard"))

            frame = np.full((240, 320, 3), 96, dtype=np.uint8)
            opps = tuple(OpponentReading(True, 2.5, 2.0, 0.0, 1, 2.0, 1.0, 1.0, 0.0, 0.58, 0.31) for _ in range(4))
            sit = RaceSituation(3, 4, 10, 2.0, 3.0, 0.9, True, "none", False, False, "medium", 4.0, ("medium",))
            obs = Observation(frame, 3.2, 1, "race", tyre_wear=0.3, situation=sit,
                              opponents=opps, car_state=CarState(0.1, 0.3))
            act = drv.drive(obs)
            self.assertIsInstance(act, Action)
            self.assertTrue(np.isfinite(act.steering_rad))
            self.assertTrue(np.isfinite(act.target_speed_mps) and act.target_speed_mps >= 0.0)
            self.assertTrue(act.pit_request)
            self.assertIn(act.pit_compound, ("soft", "hard"))

    def test_blended_policy_and_blas_cap(self):
        from participants.challenger_policy import BlendedCNNGeometryPolicy, FORMAT_BLENDED, limit_all_blas_threads
        from participants.rookie_policy import _COEFFICIENTS, _FEATURES

        with tempfile.TemporaryDirectory() as tmp:
            cnn_path = Path(tmp) / "cnn.npz"
            _make_dummy_spatial_cnn(cnn_path)
            data = dict(np.load(cnn_path, allow_pickle=False))
            data["format"] = np.array(FORMAT_BLENDED)
            data["rookie_center"] = np.zeros(_FEATURES, dtype=np.float64)
            data["rookie_scale"] = np.ones(_FEATURES, dtype=np.float64)
            w = np.zeros((_COEFFICIENTS, 2), dtype=np.float64)
            w[0, 1] = 4.0
            data["rookie_weights"] = w
            blended_path = Path(tmp) / CHECKPOINT_NAME
            np.savez_compressed(blended_path, **data)

            pol = load_challenger_policy(blended_path)
            self.assertIsInstance(pol, BlendedCNNGeometryPolicy)
            road = np.full((240, 320, 3), 96, dtype=np.uint8)
            road[:90] = (90, 140, 200)
            st, sp = pol.predict(road, 3.0)
            self.assertTrue(-0.4 <= st <= 0.4 and 1.0 <= sp <= 6.8)
            no_road = np.zeros((120, 160, 3), dtype=np.uint8)
            no_road[:, :, 0] = 250
            st2, sp2 = pol.predict(no_road, 2.0)
            self.assertTrue(-0.4 <= st2 <= 0.4 and 1.0 <= sp2 <= 6.8)
            self.assertGreaterEqual(limit_all_blas_threads(1), 0)

    def test_proactive_cutin_and_alongside_drift_yield(self):
        with tempfile.TemporaryDirectory() as tmp:
            wdir = Path(tmp)
            _make_dummy_hybrid(wdir / CHECKPOINT_NAME)
            drv = ChallengerDriver()
            drv.load(wdir)
            frame = np.full((240, 320, 3), 96, dtype=np.uint8)
            frame[:90] = (90, 140, 200)
            # Opponent alongside on left (lat=+0.45m -> clearance=0.14m) drifting inward (rel_heading=-0.15)
            drifter = OpponentReading(True, 0.46, 0.10, 0.45, 1, 0.10, 0.0, 0.0, -0.15, 0.58, 0.31)
            obs = Observation(frame, 4.5, 1, "race", opponents=(drifter,))
            act = drv.drive(obs)
            # Must actively steer away (right, negative) and yield speed
            self.assertLess(act.steering_rad, 0.0)
            self.assertLess(act.target_speed_mps, 3.0)


if __name__ == "__main__":
    unittest.main()
