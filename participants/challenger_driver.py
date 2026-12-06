"""PING Challenger official-ABI driver: learned challenger policy behind the validated safety layer.

Loads ``challenger.weights.npz`` (SpatialCNN or HybridResidual) from ``weights_dir`` and
reuses ``participants.ping_driver.Driver``'s safety, radar, and pit-strategy layer without
modifying the incumbent driver.
"""

from __future__ import annotations

import gc
from pathlib import Path

from simulation.grand_prix.policy import Observation

from .challenger_policy import (
    BlendedCNNGeometryPolicy,
    CHECKPOINT_NAME as CHALLENGER_CHECKPOINT,
    HybridResidualPolicy,
    SpatialCNNPolicy,
    limit_all_blas_threads,
    load_challenger_policy,
)
from .ping_driver import Driver as BaseDriver, SafetyConfig, _finite
from .pretrained_policy import _limit_blas_threads


class ChallengerDriver(BaseDriver):
    """Official ``driver:Drive`` compatible challenger driver."""

    def __init__(self, config: SafetyConfig | None = None) -> None:
        super().__init__(config=config)
        self._challenger: SpatialCNNPolicy | HybridResidualPolicy | BlendedCNNGeometryPolicy | None = None

    def load(self, weights_dir: Path | None) -> None:
        if weights_dir is None:
            raise ValueError(f"Supply a weights directory containing {CHALLENGER_CHECKPOINT}")
        weights_dir = Path(weights_dir)
        ckpt = weights_dir / CHALLENGER_CHECKPOINT
        if ckpt.is_file():
            _limit_blas_threads()
            limit_all_blas_threads(1)
            self._challenger = load_challenger_policy(ckpt)
            self._rookie = None
            self._track = None
            self._warm_up()
            gc.collect()
            gc.freeze()
            return
        # Fallback to incumbent rookie/track checkpoint if challenger weights aren't staged
        self._challenger = None
        super().load(weights_dir)
        limit_all_blas_threads(1)

    def _model(self, observation: Observation) -> tuple[float, float] | None:
        if self._challenger is not None:
            speed = _finite(observation.speed_mps, 0.0)
            if isinstance(self._challenger, (HybridResidualPolicy, BlendedCNNGeometryPolicy)):
                return self._challenger.predict(observation.frame, speed, occluders=self._occluders(observation))
            return self._challenger.predict(observation.frame, speed)
        return super()._model(observation)


Drive = ChallengerDriver
