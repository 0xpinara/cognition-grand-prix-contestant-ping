"""Expose the starter checkpoints through the official Grand Prix worker ABI."""

from collections import deque
from pathlib import Path

from simulation.grand_prix.policy import Action, Observation

from .config import TARGET_SPEED_MPS
from .model import make_policy
from .rookie_policy import CHECKPOINT_NAME as ROOKIE_CHECKPOINT_NAME, Driver as RookieDriver
from .sim_adapter import Observation as ToyObservation, PracticeSim
from .track_model import TrackPolicy, load_track_policy


class Driver:
    def __init__(self) -> None:
        self._recent_track_speeds: deque[float] = deque(maxlen=6)

    def load(self, weights_dir: Path | None) -> None:
        if weights_dir is None:
            raise ValueError(f"Supply a directory containing {ROOKIE_CHECKPOINT_NAME}, track.weights.npz or toy.weights.json")
        rookie_weights = weights_dir / ROOKIE_CHECKPOINT_NAME
        track_weights = weights_dir / "track.weights.npz"
        toy_weights = weights_dir / "toy.weights.json"
        checkpoints = (rookie_weights, track_weights, toy_weights)
        count = sum(path.is_file() for path in checkpoints)
        if not count:
            names = ", ".join(path.name for path in checkpoints)
            raise FileNotFoundError(f"No starter checkpoint in {weights_dir}; expected one of: {names}")
        if count > 1:
            raise ValueError("Supply only one starter checkpoint")
        if rookie_weights.is_file():
            self.policy = RookieDriver()
            self.policy.load(weights_dir)
        elif track_weights.is_file():
            self.policy = load_track_policy(track_weights)
        else:
            self.policy = make_policy(toy_weights)
        self._recent_track_speeds.clear()

    def drive(self, observation: Observation) -> Action:
        if isinstance(self.policy, RookieDriver):
            return self.policy.drive(observation)
        if isinstance(self.policy, TrackPolicy):
            steer, speed = self.policy.act(observation.frame)
            self._recent_track_speeds.append(speed)
            recent_drop = max(self._recent_track_speeds) - speed
            straight_line_bonus = 2.1 * max(0.0, speed - recent_drop - 2.8)
            return Action(steer, min(4.0, speed + straight_line_bonus))
        camera = ToyObservation(observation.frame, observation.speed_mps)
        return Action(
            steering_rad=self.policy.act(camera) * PracticeSim.max_steer_rad,
            target_speed_mps=TARGET_SPEED_MPS,
        )
