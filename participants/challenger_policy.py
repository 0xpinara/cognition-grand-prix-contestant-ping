"""Zero-allocation pure-NumPy inference for PING Challenger policies.

Supports two exported checkpoint formats (single self-contained .npz file):
1. ``ping-spatial-cnn-v1``   — Candidate 1: Compact 4-layer Spatial CNN with CoordConv,
                               full spatial flattening (no global pooling), and separate
                               steering / target-speed heads.
2. ``ping-hybrid-residual-v1`` — Candidate 2: Rookie geometry prior + Tiny Spatial CNN
                                 predicting bounded residual corrections when road is visible
                                 and direct visual recovery when cv_planner loses the road.

Dependencies at inference: NumPy + Python stdlib only.
"""

from __future__ import annotations

import ctypes
from functools import lru_cache
import os
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .rookie_policy import Policy as RookiePolicy, camera_features

CHECKPOINT_NAME = "challenger.weights.npz"
FORMAT_SPATIAL_CNN = "ping-spatial-cnn-v1"
FORMAT_HYBRID_RESIDUAL = "ping-hybrid-residual-v1"
FORMAT_BLENDED = "ping-blended-v1"

MAX_STEER_RAD = 0.4
MAX_SPEED_MPS = 6.8
MIN_SPEED_MPS = 1.0


def limit_all_blas_threads(num_threads: int = 1) -> int:
    """Cap threads across ALL loaded BLAS/OpenMP libraries found in /proc/self/maps.

    Covers NumPy 2 (libscipy_openblas64_*), NumPy 1.26 (libopenblas64_p-*),
    system OpenBLAS, MKL, BLIS, and libgomp/libiomp5.
    """
    mode = getattr(os, "RTLD_NOLOAD", None)
    if mode is None:
        return 0
    libs: set[str] = set()
    try:
        with open("/proc/self/maps", "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 6:
                    continue
                path = parts[-1]
                low = path.lower()
                if ".so" in low and any(k in low for k in ("openblas", "blas", "mkl", "blis", "gomp", "iomp", "omp")):
                    libs.add(path)
    except OSError:
        pass
    bundled = Path(np.__file__).resolve().parents[1] / "numpy.libs"
    if bundled.is_dir():
        for p in bundled.glob("*.so*"):
            if any(k in p.name.lower() for k in ("blas", "omp")):
                libs.add(str(p))

    symbols = (
        "scipy_openblas_set_num_threads64_",
        "scipy_openblas_set_num_threads",
        "openblas_set_num_threads64_",
        "openblas_set_num_threads",
        "MKL_Set_Num_Threads",
        "mkl_set_num_threads",
        "bli_thread_set_num_threads",
        "omp_set_num_threads",
    )
    capped = 0
    for lib_path in libs:
        try:
            handle = ctypes.CDLL(lib_path, mode=mode)
        except OSError:
            continue
        for sym in symbols:
            fn = getattr(handle, sym, None)
            if fn is None:
                continue
            try:
                fn.argtypes = (ctypes.c_int,)
                fn.restype = None
                fn(int(num_threads))
                capped += 1
            except Exception:
                continue
    return capped
CROP_TOP_FRAC = 0.25  # drop top 25% pure sky, keep horizon + road + cars


@lru_cache(maxsize=16)
def _crop_resize_offsets(src_h: int, src_w: int, dst_h: int, dst_w: int) -> np.ndarray:
    """Flat pixel indices mapping bottom 75% of (src_h, src_w) to (dst_h, dst_w)."""
    y0 = int(src_h * CROP_TOP_FRAC)
    crop_h = src_h - y0
    rows = y0 + ((2 * np.arange(dst_h) + 1) * crop_h) // (2 * dst_h)
    cols = ((2 * np.arange(dst_w) + 1) * src_w) // (2 * dst_w)
    return (rows[:, None] * src_w + cols[None, :]).ravel()


def _coord_channels(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """Normalized CoordConv channels in [-1, 1] for (y, x)."""
    ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    return np.broadcast_to(ys, (h, w)).copy(), np.broadcast_to(xs, (h, w)).copy()


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0, out=x)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


class _Conv2D:
    """Zero-allocation 2D convolution via im2col + BLAS SGEMM (channels-last HWC)."""

    def __init__(self, in_shape: tuple[int, int, int], out_ch: int, kernel: int, stride: int = 2) -> None:
        h, w, c = in_shape
        self.pad = pad = kernel // 2
        self.stride = stride
        out_h = (h + 2 * pad - kernel) // stride + 1
        out_w = (w + 2 * pad - kernel) // stride + 1
        self.out = np.empty((out_h, out_w, out_ch), dtype=np.float32)
        self.flat_out = self.out.reshape(out_h * out_w, out_ch)
        self.padded = np.zeros((h + 2 * pad, w + 2 * pad, c), dtype=np.float32)
        self.center = self.padded[pad:pad + h, pad:pad + w]
        # sliding_window_view on axes (0, 1) produces shape (H', W', C, kh, kw)
        # transpose to (H', W', kh, kw, C) to match PyTorch (out, in, kh, kw) -> (kh, kw, in, out)
        self.windows = sliding_window_view(self.padded, (kernel, kernel), axis=(0, 1))[
            ::stride, ::stride
        ].transpose(0, 1, 3, 4, 2)
        self.patches = np.empty(self.windows.shape, dtype=np.float32)
        self.matrix = self.patches.reshape(out_h * out_w, -1)

    def __call__(self, x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
        self.center[:] = x
        np.copyto(self.patches, self.windows)
        np.matmul(self.matrix, weight, out=self.flat_out)
        self.flat_out += bias
        return self.out


class _Linear:
    def __init__(self, out_dim: int) -> None:
        self.out = np.empty((out_dim,), dtype=np.float32)

    def __call__(self, x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
        np.matmul(x, weight, out=self.out)
        self.out += bias
        return self.out


class SpatialCNNPolicy:
    """Candidate 1: Compact 4-layer Spatial CNN with CoordConv and separate steer/speed heads."""

    def __init__(self, weights: dict[str, np.ndarray], in_h: int, in_w: int, channels: tuple[int, ...],
                 trunk_dim: int, head_dim: int, mirror_avg: bool = False) -> None:
        self.weights = weights
        self.in_h, self.in_w = in_h, in_w
        self.channels = channels
        self.mirror_avg = mirror_avg

        self._rgb_flat = np.empty((in_h * in_w, 3), dtype=np.uint8)
        self._rgb = self._rgb_flat.reshape((in_h, in_w, 3))
        self._inp = np.empty((in_h, in_w, 5), dtype=np.float32)
        y_coord, x_coord = _coord_channels(in_h, in_w)
        self._inp[:, :, 3] = y_coord
        self._inp[:, :, 4] = x_coord
        self._x_coord = x_coord
        self._inp_mirror = np.empty((in_h, in_w, 5), dtype=np.float32)
        self._inp_mirror[:, :, 3] = y_coord
        self._inp_mirror[:, :, 4] = x_coord

        self._convs: list[_Conv2D] = []
        shape = (in_h, in_w, 5)
        for i, ch in enumerate(channels):
            k = 5 if i == 0 else 3
            conv = _Conv2D(shape, ch, kernel=k, stride=2)
            self._convs.append(conv)
            shape = conv.out.shape
        self._flat_dim = shape[0] * shape[1] * shape[2]
        self._trunk_in = np.empty((self._flat_dim + 2,), dtype=np.float32)
        self._trunk = _Linear(trunk_dim)
        self._steer_h = _Linear(head_dim)
        self._steer_out = _Linear(1)
        self._speed_h = _Linear(head_dim)
        self._speed_out = _Linear(1)

    def _forward_tensor(self, inp: np.ndarray, speed_mps: float) -> tuple[float, float]:
        w = self.weights
        x = inp
        for i, conv in enumerate(self._convs):
            x = _relu(conv(x, w[f"conv{i}.weight"], w[f"conv{i}.bias"]))
        self._trunk_in[:self._flat_dim] = x.ravel()
        s_norm = np.float32(np.clip(speed_mps / MAX_SPEED_MPS, 0.0, 1.5))
        self._trunk_in[self._flat_dim] = s_norm
        self._trunk_in[self._flat_dim + 1] = s_norm * s_norm

        h = _relu(self._trunk(self._trunk_in, w["trunk.weight"], w["trunk.bias"]))
        sh = _relu(self._steer_h(h, w["steer_h.weight"], w["steer_h.bias"]))
        steer_raw = float(self._steer_out(sh, w["steer_out.weight"], w["steer_out.bias"])[0])
        vh = _relu(self._speed_h(h, w["speed_h.weight"], w["speed_h.bias"]))
        speed_raw = float(self._speed_out(vh, w["speed_out.weight"], w["speed_out.bias"])[0])

        steer = float(np.tanh(steer_raw) * MAX_STEER_RAD)
        speed = float(_sigmoid(np.float32(speed_raw)) * MAX_SPEED_MPS)
        return steer, speed

    def predict(self, frame: np.ndarray, speed_mps: float) -> tuple[float, float]:
        offsets = _crop_resize_offsets(frame.shape[0], frame.shape[1], self.in_h, self.in_w)
        np.take(frame.reshape(-1, 3), offsets, axis=0, out=self._rgb_flat, mode="clip")
        np.multiply(self._rgb, np.float32(1.0 / 255.0), out=self._inp[:, :, :3])
        self._inp[:, :, :3] -= np.float32(0.5)
        self._inp[:, :, :3] *= np.float32(2.0)

        steer, speed = self._forward_tensor(self._inp, speed_mps)
        if self.mirror_avg:
            self._inp_mirror[:, :, :3] = self._inp[:, ::-1, :3]
            m_steer, m_speed = self._forward_tensor(self._inp_mirror, speed_mps)
            steer = 0.5 * (steer - m_steer)
            speed = 0.5 * (speed + m_speed)
        return (
            float(np.clip(steer, -MAX_STEER_RAD, MAX_STEER_RAD)),
            float(np.clip(speed, MIN_SPEED_MPS, MAX_SPEED_MPS)),
        )


class HybridResidualPolicy:
    """Candidate 2: Rookie geometry prior + Tiny Spatial CNN residual & visual fallback."""

    def __init__(self, weights: dict[str, np.ndarray], rookie: RookiePolicy,
                 in_h: int, in_w: int, channels: tuple[int, ...],
                 vis_dim: int, res_dim: int, max_delta_steer: float, max_delta_speed: float) -> None:
        self.weights = weights
        self.rookie = rookie
        self.in_h, self.in_w = in_h, in_w
        self.max_delta_steer = max_delta_steer
        self.max_delta_speed = max_delta_speed

        self._rgb_flat = np.empty((in_h * in_w, 3), dtype=np.uint8)
        self._rgb = self._rgb_flat.reshape((in_h, in_w, 3))
        self._inp = np.empty((in_h, in_w, 5), dtype=np.float32)
        y_coord, x_coord = _coord_channels(in_h, in_w)
        self._inp[:, :, 3] = y_coord
        self._inp[:, :, 4] = x_coord

        self._convs: list[_Conv2D] = []
        shape = (in_h, in_w, 5)
        for i, ch in enumerate(channels):
            k = 5 if i == 0 else 3
            conv = _Conv2D(shape, ch, kernel=k, stride=2)
            self._convs.append(conv)
            shape = conv.out.shape
        self._flat_dim = shape[0] * shape[1] * shape[2]

        self._vis_proj = _Linear(vis_dim)
        # Fallback head: [vis_emb (vis_dim), speed_norm, speed_norm^2] -> res_dim -> 2
        self._fb_in = np.empty((vis_dim + 2,), dtype=np.float32)
        self._fb_h = _Linear(res_dim)
        self._fb_out = _Linear(2)
        # Residual head: [vis_emb (vis_dim), norm_rookie_feat (26), prior_steer/0.4, prior_speed/6.8] -> res_dim -> 2
        self._res_in = np.empty((vis_dim + 28,), dtype=np.float32)
        self._res_h = _Linear(res_dim)
        self._res_out = _Linear(2)

        self._r_center = rookie.center.astype(np.float32)
        self._r_inv_scale = (1.0 / rookie.scale).astype(np.float32)

    def _encode_image(self, frame: np.ndarray) -> np.ndarray:
        offsets = _crop_resize_offsets(frame.shape[0], frame.shape[1], self.in_h, self.in_w)
        np.take(frame.reshape(-1, 3), offsets, axis=0, out=self._rgb_flat, mode="clip")
        np.multiply(self._rgb, np.float32(1.0 / 255.0), out=self._inp[:, :, :3])
        self._inp[:, :, :3] -= np.float32(0.5)
        self._inp[:, :, :3] *= np.float32(2.0)

        w = self.weights
        x = self._inp
        for i, conv in enumerate(self._convs):
            x = _relu(conv(x, w[f"conv{i}.weight"], w[f"conv{i}.bias"]))
        return _relu(self._vis_proj(x.ravel(), w["vis_proj.weight"], w["vis_proj.bias"]))

    def predict(self, frame: np.ndarray, speed_mps: float, occluders: tuple = ()) -> tuple[float, float]:
        w = self.weights
        vis = self._encode_image(frame)
        feats = camera_features(frame, speed_mps, occluders=occluders)
        if feats is None:
            # Visual recovery fallback when cv_planner loses the road
            s_norm = np.float32(np.clip(speed_mps / MAX_SPEED_MPS, 0.0, 1.5))
            self._fb_in[:len(vis)] = vis
            self._fb_in[len(vis)] = s_norm
            self._fb_in[len(vis) + 1] = s_norm * s_norm
            h = _relu(self._fb_h(self._fb_in, w["fb_h.weight"], w["fb_h.bias"]))
            out = self._fb_out(h, w["fb_out.weight"], w["fb_out.bias"])
            steer = float(np.tanh(out[0]) * MAX_STEER_RAD)
            speed = float(_sigmoid(out[1]) * MAX_SPEED_MPS)
            return (
                float(np.clip(steer, -MAX_STEER_RAD, MAX_STEER_RAD)),
                float(np.clip(speed, MIN_SPEED_MPS, MAX_SPEED_MPS)),
            )

        feat_n, feat_r = feats
        prior_steer, prior_speed = self.rookie.predict(feat_n, feat_r)

        n_vis = len(vis)
        self._res_in[:n_vis] = vis
        np.clip((feat_n.astype(np.float32) - self._r_center) * self._r_inv_scale, -6.0, 6.0,
                out=self._res_in[n_vis:n_vis + 26])
        self._res_in[n_vis + 26] = np.float32(prior_steer / MAX_STEER_RAD)
        self._res_in[n_vis + 27] = np.float32(prior_speed / MAX_SPEED_MPS)

        h = _relu(self._res_h(self._res_in, w["res_h.weight"], w["res_h.bias"]))
        out = self._res_out(h, w["res_out.weight"], w["res_out.bias"])

        delta_steer = float(np.tanh(out[0]) * self.max_delta_steer)
        delta_speed = float(np.tanh(out[1]) * self.max_delta_speed)
        steer = prior_steer + delta_steer
        speed = prior_speed + delta_speed
        return (
            float(np.clip(steer, -MAX_STEER_RAD, MAX_STEER_RAD)),
            float(np.clip(speed, MIN_SPEED_MPS, MAX_SPEED_MPS)),
        )


class BlendedCNNGeometryPolicy:
    """Uncertainty-aware fusion of SpatialCNNPolicy and RookiePolicy.

    Uses visible road distance (feats[0][22]) and steering disagreement as a geometric
    uncertainty gate:
      - When cv_planner loses the road or visibility < vis_low_m (occlusion/recovery/traffic),
        trusts SpatialCNN 100%.
      - When road visibility is clean (>= vis_high_m), blends SpatialCNN's smooth steering
        with geometry-calibrated speed so narrow unseen circuits retain full pace without
        sacrificing CNN occlusion/chicane robustness.
    """

    def __init__(
        self,
        cnn: SpatialCNNPolicy,
        rookie: RookiePolicy,
        base_steer_cnn: float = 0.80,
        base_speed_cnn: float = 0.40,
        vis_low_m: float = 3.5,
        vis_high_m: float = 6.5,
        speed_lift_mode: bool = True,
    ) -> None:
        self.cnn = cnn
        self.rookie = rookie
        self.base_steer_cnn = float(base_steer_cnn)
        self.base_speed_cnn = float(base_speed_cnn)
        self.vis_low_m = float(vis_low_m)
        self.vis_high_m = float(vis_high_m)
        self.speed_lift_mode = bool(speed_lift_mode)

    def predict(self, frame: np.ndarray, speed_mps: float, occluders: tuple = ()) -> tuple[float, float]:
        steer_cnn, speed_cnn = self.cnn.predict(frame, speed_mps)
        feats = camera_features(frame, speed_mps, occluders=occluders)
        if feats is None:
            return steer_cnn, speed_cnn
        steer_rk, speed_rk = self.rookie.predict(*feats)
        vis_dist = float(feats[0][22])  # x[-1] in camera_features
        span = max(0.5, self.vis_high_m - self.vis_low_m)
        conf = float(np.clip((vis_dist - self.vis_low_m) / span, 0.0, 1.0))
        if abs(steer_cnn - steer_rk) > 0.12 and vis_dist < self.vis_high_m:
            conf *= 0.25
        w_steer = 1.0 - (1.0 - self.base_steer_cnn) * conf
        w_speed = 1.0 - (1.0 - self.base_speed_cnn) * conf
        steer = w_steer * steer_cnn + (1.0 - w_steer) * steer_rk
        if self.speed_lift_mode:
            # Lift conservative narrow-track CNN speed toward geometry speed when road is clearly visible
            ref_speed = max(speed_cnn, speed_rk)
            speed = w_speed * speed_cnn + (1.0 - w_speed) * ref_speed
        else:
            speed = w_speed * speed_cnn + (1.0 - w_speed) * speed_rk
        return (
            float(np.clip(steer, -MAX_STEER_RAD, MAX_STEER_RAD)),
            float(np.clip(speed, MIN_SPEED_MPS, MAX_SPEED_MPS)),
        )


def load_challenger_policy(path: Path) -> SpatialCNNPolicy | HybridResidualPolicy | BlendedCNNGeometryPolicy:
    with np.load(path, allow_pickle=False) as data:
        fmt = str(data["format"].item())
        meta_keys = {
            "format", "in_h", "in_w", "channels", "trunk_dim", "head_dim",
            "vis_dim", "res_dim", "max_delta_steer", "max_delta_speed",
            "mirror_avg", "rookie_center", "rookie_scale", "rookie_weights",
            "base_steer_cnn", "base_speed_cnn", "vis_low_m", "vis_high_m", "speed_lift_mode",
        }
        weights = {
            k: np.ascontiguousarray(data[k], dtype=np.float32)
            for k in data.files
            if k not in meta_keys
        }
        for k, arr in weights.items():
            if not np.isfinite(arr).all():
                raise ValueError(f"{path}: non-finite parameter {k}")

        in_h = int(data["in_h"].item())
        in_w = int(data["in_w"].item())
        channels = tuple(int(c) for c in data["channels"].tolist())

        if fmt == FORMAT_SPATIAL_CNN:
            return SpatialCNNPolicy(
                weights=weights,
                in_h=in_h,
                in_w=in_w,
                channels=channels,
                trunk_dim=int(data["trunk_dim"].item()),
                head_dim=int(data["head_dim"].item()),
                mirror_avg=bool(data["mirror_avg"].item()) if "mirror_avg" in data else False,
            )
        if fmt == FORMAT_BLENDED:
            cnn = SpatialCNNPolicy(
                weights=weights,
                in_h=in_h,
                in_w=in_w,
                channels=channels,
                trunk_dim=int(data["trunk_dim"].item()),
                head_dim=int(data["head_dim"].item()),
                mirror_avg=bool(data["mirror_avg"].item()) if "mirror_avg" in data else False,
            )
            rookie = RookiePolicy(
                center=np.ascontiguousarray(data["rookie_center"], dtype=np.float64),
                scale=np.ascontiguousarray(data["rookie_scale"], dtype=np.float64),
                weights=np.ascontiguousarray(data["rookie_weights"], dtype=np.float64),
            )
            return BlendedCNNGeometryPolicy(
                cnn=cnn,
                rookie=rookie,
                base_steer_cnn=float(data["base_steer_cnn"].item()) if "base_steer_cnn" in data else 0.80,
                base_speed_cnn=float(data["base_speed_cnn"].item()) if "base_speed_cnn" in data else 0.40,
                vis_low_m=float(data["vis_low_m"].item()) if "vis_low_m" in data else 3.5,
                vis_high_m=float(data["vis_high_m"].item()) if "vis_high_m" in data else 6.5,
                speed_lift_mode=bool(data["speed_lift_mode"].item()) if "speed_lift_mode" in data else True,
            )
        if fmt == FORMAT_HYBRID_RESIDUAL:
            rookie = RookiePolicy(
                center=np.ascontiguousarray(data["rookie_center"], dtype=np.float64),
                scale=np.ascontiguousarray(data["rookie_scale"], dtype=np.float64),
                weights=np.ascontiguousarray(data["rookie_weights"], dtype=np.float64),
            )
            return HybridResidualPolicy(
                weights=weights,
                rookie=rookie,
                in_h=in_h,
                in_w=in_w,
                channels=channels,
                vis_dim=int(data["vis_dim"].item()),
                res_dim=int(data["res_dim"].item()),
                max_delta_steer=float(data["max_delta_steer"].item()),
                max_delta_speed=float(data["max_delta_speed"].item()),
            )
        raise ValueError(f"{path}: unsupported challenger checkpoint format {fmt!r}")
