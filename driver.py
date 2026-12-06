"""Official entry point: team PING driver (learned road-geometry model + racing-safety layer).

The runner imports ``Drive``, instantiates it with no arguments, calls ``load(weights_dir)`` once
and then ``drive(observation)`` every control tick. Stage exactly one of ``rookie.weights.npz``
(preferred) or ``track.weights.npz`` in the weights repository.
"""

from participants.ping_driver import Driver

Drive = Driver
drive = Drive()
