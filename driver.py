"""Official entry point: team PING GP3 Challenger driver (Blended CNN+Geometry / SpatialCNN / Hybrid + A4+ safety).

The runner imports ``Drive``, instantiates it with no arguments, calls ``load(weights_dir)`` once
and then ``drive(observation)`` every control tick. Stage ``challenger.weights.npz`` (preferred)
or fall back to ``rookie.weights.npz`` / ``track.weights.npz`` in the weights repository.
"""

from participants.challenger_driver import ChallengerDriver

Drive = ChallengerDriver
drive = Drive()
