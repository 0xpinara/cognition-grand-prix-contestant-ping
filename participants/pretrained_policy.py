"""Offline NumPy worker for the truncated ImageNet ResNet-18 starter."""

from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from simulation.grand_prix.policy import Action, Observation

HEIGHT, WIDTH = 64, 96
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
STEER_SCALE, SPEED_SCALE = 0.4, 8.0
FEATURES, HIDDEN = 4 * 6 * 128 + 1, 64
CHECKPOINT = "pretrained.weights.npz"
FORMAT = "resnet18-layer2-v1"
STEM = "conv1"
BLOCKS = (
    ("layer1.0", 64, 64, 1),
    ("layer1.1", 64, 64, 1),
    ("layer2.0", 64, 128, 2),
    ("layer2.1", 128, 128, 1),
)


def resize_frames(frames):
    height, width = frames.shape[-3:-1]
    rows = ((2 * np.arange(HEIGHT) + 1) * height) // (2 * HEIGHT)
    cols = ((2 * np.arange(WIDTH) + 1) * width) // (2 * WIDTH)
    return frames[..., rows[:, None], cols, :]


def weight_shapes():
    shapes = {}

    def layer(name, inputs, outputs):
        shapes[f"{name}.weight"] = (inputs, outputs)
        shapes[f"{name}.bias"] = (outputs,)

    layer(STEM, 7 * 7 * 3, 64)
    for name, inputs, outputs, stride in BLOCKS:
        layer(f"{name}.conv1", 9 * inputs, outputs)
        layer(f"{name}.conv2", 9 * outputs, outputs)
        if stride == 2:
            layer(f"{name}.downsample.0", inputs, outputs)
    layer("head.0", FEATURES, HIDDEN)
    layer("head.2", HIDDEN, 2)
    return shapes


def _affine(x, weights, name):
    return x @ weights[f"{name}.weight"] + weights[f"{name}.bias"]


def _conv(x, weights, name, kernel, stride=1):
    pad = kernel // 2
    if pad:
        x = np.pad(x, ((pad, pad), (pad, pad), (0, 0)))
    windows = sliding_window_view(x, (kernel, kernel), axis=(0, 1))[::stride, ::stride]
    height, width = windows.shape[:2]
    matrix = windows.transpose(0, 1, 3, 4, 2).reshape(height * width, -1)
    return _affine(matrix, weights, name).reshape(height, width, -1)


def _relu(x):
    return np.maximum(x, 0, out=x)


def predict(frame, speed_mps, weights):
    x = (resize_frames(frame).astype(np.float32) / 255 - MEAN) / STD
    x = _relu(_conv(x, weights, STEM, 7, 2))
    padded = np.pad(x, ((1, 1), (1, 1), (0, 0)), constant_values=-np.inf)
    x = sliding_window_view(padded, (3, 3), axis=(0, 1))[::2, ::2].max(axis=(-2, -1))
    for name, _, _, stride in BLOCKS:
        skip = _conv(x, weights, f"{name}.downsample.0", 1, stride) if stride == 2 else x
        x = _relu(_conv(x, weights, f"{name}.conv1", 3, stride))
        x = _relu(_conv(x, weights, f"{name}.conv2", 3) + skip)
    pooled = x.reshape(4, 2, 6, 2, 128).mean(axis=(1, 3))
    features = np.empty(FEATURES, dtype=np.float32)
    features[:-1] = pooled.ravel()
    features[-1] = speed_mps / SPEED_SCALE
    return _affine(_relu(_affine(features, weights, "head.0")), weights, "head.2")


class Driver:
    def load(self, weights_dir: Path | None) -> None:
        if weights_dir is None:
            raise FileNotFoundError(f"Stage {CHECKPOINT} in the weights directory")
        with np.load(weights_dir / CHECKPOINT, allow_pickle=False) as data:
            if data["format"].item() != FORMAT:
                raise ValueError(f"{CHECKPOINT}: unsupported checkpoint format")
            weights = {}
            for name, shape in weight_shapes().items():
                value = data[name]
                if value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all():
                    raise ValueError(f"{CHECKPOINT}: invalid {name}, expected float32 {shape}")
                weights[name] = value
            self.speed_cap = float(data["speed_cap"].item())
            if not 0 < self.speed_cap <= SPEED_SCALE:
                raise ValueError(f"{CHECKPOINT}: invalid speed_cap")
        self.weights = weights
        predict(np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8), 0, self.weights)

    def drive(self, observation: Observation) -> Action:
        steer, speed = predict(observation.frame, observation.speed_mps, self.weights)
        return Action(
            float(np.clip(steer, -1, 1)) * STEER_SCALE,
            float(np.clip(speed * SPEED_SCALE, 0, self.speed_cap)),
        )


drive = Driver()
