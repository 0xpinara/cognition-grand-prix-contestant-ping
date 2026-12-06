"""DIAGNOSTIC ONLY - not a racing policy. Replies instantly with a constant stationary action so the
official end-to-end latency can be measured with (near) zero policy work. Never pits; never drives."""

from simulation.grand_prix.policy import Action

_STOP = Action(0.0, 0.0)


class Drive:
    def load(self, weights_dir):
        return None

    def drive(self, observation):
        return _STOP


drive = Drive()
