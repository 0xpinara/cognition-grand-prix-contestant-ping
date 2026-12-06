"""gp-sim entry points for pace sweeps, e.g. --entry-point tools.sweep_entry:Pace090 (local evaluation only)."""
from participants.ping_driver import Driver, SafetyConfig


def _variant(pace: float):
    class Variant(Driver):
        def __init__(self) -> None:
            super().__init__(SafetyConfig(pace=pace, race_pace=pace))
    Variant.__name__ = f"Pace{round(pace * 100):03d}"
    return Variant


Pace085, Pace090, Pace100, Pace110, Pace120, Pace130, Pace140, Pace150 = (
    _variant(p) for p in (0.85, 0.90, 1.00, 1.10, 1.20, 1.30, 1.40, 1.50))
