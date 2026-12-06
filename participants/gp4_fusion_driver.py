"""GP4–GP6 Driver: GP4FusionPolicy / GP4MultiTaskCNN integrated with frozen GP3 primary (2ef7cae) safety & latency architecture."""
from __future__ import annotations

import gc
from pathlib import Path

from simulation.grand_prix.policy import Observation

from .gp4_fusion_policy import CHECKPOINT_NAME as CHALLENGER_CHECKPOINT, load_gp4_policy
from .ping_driver import Driver, SafetyConfig, _finite
from .pretrained_policy import _limit_blas_threads


class GP4FusionDriver(Driver):
    """Official ``driver:Drive`` entry point supporting ``challenger.weights.npz`` (GP4Fusion/GP4CNN)
    with transparent fallback to ``rookie.weights.npz`` / ``track.weights.npz``."""

    def __init__(self, config: SafetyConfig | None = None) -> None:
        self._challenger = None
        if config is None:
            config = SafetyConfig(
                pace=1.0,
                race_pace=1.0,
                lateral_accel_mps2=5.0,
                race_lateral_accel_mps2=5.0,
                max_speed_mps=6.8,
                race_max_speed_mps=6.8,
            )
        super().__init__(config)

    def load(self, weights_dir: Path | None) -> None:
        if weights_dir is None:
            raise ValueError(f"Supply a weights directory containing {CHALLENGER_CHECKPOINT} or rookie.weights.npz")
        weights_dir = Path(weights_dir)
        challenger_path = weights_dir / CHALLENGER_CHECKPOINT
        if challenger_path.is_file():
            _limit_blas_threads()
            self._challenger = load_gp4_policy(challenger_path)
            self._rookie, self._track = None, None
            self._warm_up()
            gc.collect()
            gc.freeze()
            return
        self._challenger = None
        super().load(weights_dir)

    def _reset_state(self) -> None:
        super()._reset_state()
        if self._challenger is not None and hasattr(self._challenger, "reset"):
            self._challenger.reset()

    def _model(self, observation: Observation) -> tuple[float, float] | None:
        if self._challenger is not None:
            speed = _finite(observation.speed_mps, 0.0)
            occluders = self._occluders(observation)
            return self._challenger.predict(observation.frame, speed, occluders=occluders)
        return super()._model(observation)


Drive = GP4FusionDriver
drive = Drive()
