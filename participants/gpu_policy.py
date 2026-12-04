"""NumPy inference for a CUDA-trained Grand Prix policy. No run-time GPU needed."""

from dataclasses import asdict
from pathlib import Path

import numpy as np

from simulation.grand_prix.policy import Action, Observation

CHECKPOINT = "grand-prix.weights.npz"
IMAGE_SHAPE = (60, 80, 3)
STRIDES = (2, 2, 2)
CONVS = ((16, 3, 5, 5), (32, 16, 3, 3), (48, 32, 3, 3))
NUM_CONTEXT = 12
FLAT = 48 * 6 * 8
SHAPES = {f"conv{i}.{param}": shape for i, dims in enumerate(CONVS)
          for param, shape in (("weight", dims), ("bias", dims[:1]))}
SHAPES.update({"fc.weight": (128, FLAT + NUM_CONTEXT), "fc.bias": (128,),
               "output.weight": (3, 128), "output.bias": (3,)})


def pool_frame(frame: np.ndarray) -> np.ndarray:
    height, width, channels = IMAGE_SHAPE
    input_height, input_width, input_channels = frame.shape
    if input_channels != channels or input_height % height or input_width % width:
        raise ValueError("RGB frame dimensions must be multiples of the policy input dimensions")
    blocks = frame.reshape(height, input_height // height, width, input_width // width, channels)
    return blocks.mean(axis=(1, 3), dtype=np.float32).astype(np.uint8)


def context(speed, wear=None, situation=None):
    if situation is None:
        return np.array([speed / 8, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0], dtype=np.float32)

    def gap(name):
        value = situation[name]
        return 1.0 if value is None else min(1.0, value / 20)

    return np.array([
        speed / 8, 1, wear or 0.0, situation["grip_fraction"],
        situation["lap"] / situation["total_laps"], situation["position"] / 12,
        gap("gap_ahead_m"), gap("gap_behind_m"),
        situation["pit_window_open"], situation["pit_requested"], situation["mandatory_stop_served"],
        situation["pit_status"] == "approach",
    ], dtype=np.float32)


def load_weights(path):
    with np.load(path, allow_pickle=False) as checkpoint:
        if checkpoint["version"].item() != 1:
            raise ValueError("expected Grand Prix checkpoint version 1")
        weights = {key: checkpoint[key] for key in SHAPES}
    if any(w.shape != SHAPES[key] or w.dtype != np.float32 or not np.isfinite(w).all()
           for key, w in weights.items()):
        raise ValueError("invalid Grand Prix weight tensors")
    return weights


def _conv(x, w, b, stride):
    from numpy.lib.stride_tricks import sliding_window_view

    _, channels, kernel, _ = w.shape
    windows = sliding_window_view(x, (kernel, kernel), axis=(1, 2))[:, ::stride, ::stride]
    _, h, width, _, _ = windows.shape
    patches = windows.transpose(1, 2, 0, 3, 4).reshape(h * width, channels * kernel * kernel)
    y = np.einsum("ij,kj->ik", patches, w.reshape(len(w), -1)) + b
    return np.maximum(y, 0).T.reshape(len(w), h, width)


class Driver:
    def load(self, weights_dir: Path | None) -> None:
        if weights_dir is None:
            raise ValueError(f"stage {CHECKPOINT} in the weights directory")
        self.weights = load_weights(weights_dir / CHECKPOINT)

    def predict(self, image, features):
        x = image.transpose(2, 0, 1).astype(np.float32) / 255
        for i, stride in enumerate(STRIDES):
            x = _conv(x, self.weights[f"conv{i}.weight"], self.weights[f"conv{i}.bias"], stride)
        hidden = np.maximum(np.einsum("ij,j->i", self.weights["fc.weight"], np.r_[x.ravel(), features])
                            + self.weights["fc.bias"], 0)
        return np.einsum("ij,j->i", self.weights["output.weight"], hidden) + self.weights["output.bias"]

    def drive(self, observation: Observation) -> Action:
        situation = observation.situation
        features = context(observation.speed_mps, observation.tyre_wear, asdict(situation) if situation else None)
        steer, speed, pit = self.predict(pool_frame(observation.frame), features)
        return Action(float(np.clip(steer, -1, 1)) * 0.4, float(np.clip(speed, 0, 1)) * 8,
                      bool(pit > 0 and situation and situation.pit_window_open
                           and not situation.mandatory_stop_served))
