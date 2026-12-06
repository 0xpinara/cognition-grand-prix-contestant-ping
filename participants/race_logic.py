"""Race-craft rules layered on the vision policy: one guaranteed pit stop and gap keeping.

Organizers: a car that never pits scores zero, and five track-limit or collision strikes
mean a black flag. These rules use only documented observation fields.
"""

from .tyre_strategy import COMPOUNDS, choose_pit_compound, choose_starting_tyre

FALLBACK_ORDER = ("hard", "medium", "soft")
OWN_WIDTH_M = 0.31          # F1TENTH body width; opponents report their own width
LATERAL_MARGIN_M = 0.20     # extra clearance before a car counts as "in our lane"
BUFFER_M = 0.6              # bumper gap kept at standstill
HEADWAY_S = 0.5             # extra gap per m/s of own speed


def starting_tyre(race_info) -> str:
    try:
        compound = choose_starting_tyre(race_info)
    except Exception:
        return "medium"
    return compound if compound in COMPOUNDS else "medium"


def pit_decision(situation) -> tuple[bool, str | None]:
    """Request a stop as soon as the pit window opens until a second compound has been fitted.

    ``compounds_used`` starts with the starting compound, so two distinct entries mean a stop
    with a compound change has been served (which also satisfies the two-compound rule).
    """
    if situation is None or not situation.pit_window_open or situation.pit_requested:
        return False, None
    current = situation.tyre_compound
    used = tuple(situation.compounds_used) or (current,)
    if len(set(used)) >= 2:
        return False, None
    try:
        compound = choose_pit_compound(
            current_compound=current,
            compounds_used=used,
            remaining_laps=max(1, int(situation.total_laps) - int(situation.lap)),
            track_degradation=float(situation.track_degradation),
            total_laps=int(situation.total_laps),
            two_compound_satisfied=False,
        )
    except Exception:
        compound = None
    if compound not in COMPOUNDS or compound in used:
        compound = next((c for c in FALLBACK_ORDER if c not in used), "hard")
    return True, compound


def gap_speed_limit(opponents, speed_mps: float) -> float:
    """Highest safe target speed given cars directly ahead in our lane (inf when clear)."""
    limit = float("inf")
    for reading in opponents or ():
        if not reading.valid or reading.longitudinal_m <= 0:
            continue
        lane_half_width = 0.5 * (reading.width_m or OWN_WIDTH_M) + 0.5 * OWN_WIDTH_M + LATERAL_MARGIN_M
        if abs(reading.lateral_m) > lane_half_width:
            continue
        gap = reading.longitudinal_m - (reading.length_m or 0.58)
        their_speed = max(0.0, speed_mps - reading.closing_speed_mps)
        safe_gap = BUFFER_M + HEADWAY_S * max(0.0, speed_mps)
        if gap < safe_gap:
            limit = min(limit, their_speed * max(0.0, gap / safe_gap))
    return limit
