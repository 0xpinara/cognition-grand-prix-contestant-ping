"""Official entry point: truncated ResNet-18 driver loading pretrained.weights.npz."""

import gc

from participants.pretrained_policy import Driver as ResNetDriver


class Drive(ResNetDriver):
    def load(self, weights_dir):
        # Validates the checkpoint, pins BLAS to one thread and runs warm-up inferences.
        super().load(weights_dir)
        # Keep start-up objects out of future GC passes so a collection cannot stall a tick.
        gc.collect()
        gc.freeze()


drive = Drive()
