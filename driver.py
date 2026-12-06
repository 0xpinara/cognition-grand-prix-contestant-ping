"""Official entry point: truncated ResNet-18 driver (pretrained.weights.npz) with race-craft rules."""

import gc

from simulation.grand_prix.policy import Action

from participants.pretrained_policy import Driver as ResNetDriver
from participants.race_logic import gap_speed_limit, pit_decision, starting_tyre


class Drive(ResNetDriver):
    def load(self, weights_dir):
        # Validates the checkpoint, pins BLAS to one thread and runs warm-up inferences.
        super().load(weights_dir)
        # Keep start-up objects out of future GC passes so a collection cannot stall a tick.
        gc.collect()
        gc.freeze()

    def choose_starting_tyre(self, race_info):
        return starting_tyre(race_info)

    def drive(self, observation):
        action = super().drive(observation)
        try:
            speed = min(action.target_speed_mps, gap_speed_limit(observation.opponents, observation.speed_mps))
            pit_request, pit_compound = pit_decision(observation.situation)
            return Action(action.steering_rad, float(max(0.0, speed)), bool(pit_request), pit_compound)
        except Exception:
            # Race-craft rules must never cost the car its run; fall back to the vision action.
            return action


drive = Drive()
