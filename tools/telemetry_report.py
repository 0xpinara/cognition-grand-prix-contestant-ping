#!/usr/bin/env python3
"""Schema-agnostic report for official practice / race telemetry (.jsonl, .jsonl.gz or .json).

The portal's trace schema is not documented, so fields are discovered from key names. On a new
file run ``--schema`` first: it lists every flattened key and the role each one was mapped to.
Pin a wrong mapping with ``--field role=key`` (repeatable).

Usage:
  python tools/telemetry_report.py TRACE.jsonl.gz              # text report
  python tools/telemetry_report.py TRACE.jsonl.gz --schema     # key inventory + role mapping
  python tools/telemetry_report.py TRACE.jsonl.gz --json       # machine-readable report
  python tools/telemetry_report.py TRACE.jsonl.gz --strict     # exit 2 on any critical issue
  python tools/telemetry_report.py TRACE.jsonl.gz --brief      # verdict + recommendation + actions only
Options: --car PING (select our car in multi-car records), --race / --practice,
         --dt 0.05 (control period when no time field exists), --field latency=worker.latency_ms

Every finding is classified for the candidate decision: SHARED (all candidates affected; switching
does not help), PACE (same logic at lower pace: A2 -> A2-conservative, A -> B), LOGIC (A2-specific:
A2 -> A, A2-conservative -> B) or SETUP (field mapping incomplete: fix it, do not switch).

Exit codes: 0 report produced; 1 unreadable or empty file; with --strict: 2 critical issue found,
3 no telemetry fields recognised (run --schema and pin keys with --field).
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

DEFAULT_DT = 0.05
MAX_STRING = 512
ID_KEY = re.compile(r"^(name|team|team_name|team_id|id|car|car_id|car_name|driver|driver_name|entry|entry_id|label)$",
                    re.I)
RECORD_ID_KEY = re.compile(r"^(name|team|team_name|team_id|car|car_id|car_name|driver|driver_name|entry|entry_id|label)$",
                           re.I)
RECORD_ID_NAMES = frozenset(variant for name in ("name", "team", "team_name", "team_id", "car", "car_id", "car_name",
                                                 "driver", "driver_name", "entry", "entry_id", "label")
                            for variant in (name, name.title(), name.upper()))
EVENT_LIST_KEY = re.compile(r"event|incident|message|log|notice|penalt|flag|warning", re.I)
CORE_ROLES = ("time", "speed", "steering", "strikes", "contacts", "latency", "pit_request", "pit_stops", "tyre_wear")
ROLE_HINTS = {"speed": ("speed", "vel"), "steering": ("steer",), "strikes": ("strike", "limit", "track", "excursion"),
              "contacts": ("contact", "collision", "crash"), "latency": ("lat", "ms", "response", "time"),
              "pit_request": ("pit",), "pit_stops": ("stop",), "tyre_wear": ("wear", "tyre", "tire"),
              "time": ("time", "t", "tick", "step")}

# role, include regex, exclude regex, accepted value kinds (first matching role claims a key)
ROLES = (
    ("time", r"(^|[._])(t|time|time_s|sim_time|sim_time_s|sim_t|elapsed|elapsed_s|timestamp|ts|wall_time|clock|clock_s|t_s)$",
     r"lap_?time|latency|response|tyre|tire|best|last|age", "num"),
    ("tick", r"(^|[._])(tick|step|control_tick|frame_index|frame_id)$", r"", "num"),
    ("lap", r"(^|[._])(lap|lap_index|lap_number|lap_no|current_lap|laps|lap_count|laps_completed|completed_laps)$",
     r"total|age|tyre|tire|valid|remaining|window", "num"),
    ("total_laps", r"total_laps", r"", "num"),
    ("phase", r"(^|[._])(phase|session|session_type)$", r"pit", "str"),
    ("target_speed", r"target_speed|speed_target|commanded_speed|speed_cmd|cmd_speed|speed_command", r"", "num"),
    ("speed", r"(^|[._])(speed|speed_mps|speed_ms|velocity|vel|v|linear_vel|linear_vel_x|linear_vels_x|v_x|vx|ground_speed)$",
     r"target|closing|limit|max|min|request|slipstream|opponent|rival|wind|pit_lane|lead", "num"),
    ("steering", r"steer", r"limit|max_steer|min_steer|rate|veloc", "num"),
    ("contacts", r"contact|collision|crash|impact|(^|[._])hits?$|(^|[._])bump", r"time|_s$|distance|gap|ttc|probab", "numbool"),
    ("strikes", r"strike|track_?limit|excursion|off_?track|out_of_bounds|outside_track",
     r"contact|collision|crash|max|_s$|time", "numbool"),
    ("damage", r"damage", r"cap|limit|speed|rate", "num"),
    ("latency", r"latency|response_ms|response_time|response_s|inference|action_ms|action_time|round_?trip|rtt|reply_ms"
                r"|decision_ms|policy_ms|compute_ms|elapsed_ms|duration_ms|worker_ms|think",
     r"max|p50|p95|p99|mean|avg|median|deadline|timeout|budget|limit|count", "num"),
    ("timeouts", r"timeout|deadline_miss|missed_deadline|deadline_exceeded|late_action|overrun|deadline_violation",
     r"_s$|budget|limit|_ms$", "numbool"),
    ("tyre_wear", r"wear", r"rate|cliff|base|factor|spec", "num"),
    ("grip", r"grip", r"loss|peak|worn|base|spec", "num"),
    ("pit_compound", r"pit.*compound|compound.*request|requested_compound|next_compound", r"", "str"),
    ("compounds_used", r"compounds_used|compound_history|used_compounds", r"", "any"),
    ("compound", r"compound", r"request|used|available|next|history", "str"),
    ("tyre_age", r"(^|[._])(tyre_|tire_)?age(_laps|_s)?$|tyre_age|tire_age", r"", "num"),
    ("pit_request", r"pit_?request(ed)?$|request(ed)?_?pit|(^|[._])pit\.(request|requested|req)$|wants_pit",
     r"compound|count|time|lap", "numbool"),
    ("pit_status", r"pit_?(status|state|phase)$|(^|[._])pit\.(status|state|phase)$", r"", "str"),
    ("pit_stops", r"stop_count|stops_completed|completed_stops|stops_done|num_stops|n_stops|pit_stops|stops_served"
                  r"|stop_number|(^|[._])stops$|completed_stop", r"", "num"),
    ("stop_served", r"stop_served|mandatory_stop|stop_done|(^|[._])served$", r"count", "numbool"),
    ("curvature", r"curvature|kappa", r"", "num"),
    ("position", r"(^|[._])(position|race_position|rank|place)$", r"", "num"),
    ("termination", r"(^|[._])(termination_reason|termination|end_reason|stop_reason|reason|result|outcome"
                    r"|classification|finish_status)$", r"pit", "strbool"),
    ("status", r"(^|[._])(status|state|flag|flags|penalty|penalties|retired|retirement|dnf|black_flag|disqualified|dsq)$",
     r"pit|tyre|tire", "strbool"),
)
ACCEPT = {"num": {"num"}, "numbool": {"num", "bool"}, "str": {"str"}, "strbool": {"str", "bool"},
          "any": {"num", "bool", "str", "seq", "mixed"}}
EVENT_PATTERNS = (
    ("track_limits", re.compile(r"track.?limit|excursion|off.?track|out.?of.?bounds", re.I)),
    ("contact", re.compile(r"contact|collision|crash|impact", re.I)),
    ("black_flag", re.compile(r"black.?flag|disqualif|\bdsq\b", re.I)),
    ("retired", re.compile(r"retire|\bdnf\b|did.?not.?finish|withdraw", re.I)),
    ("timeout", re.compile(r"time.?out|deadline|not.?ready|too.?slow|late.?action", re.I)),
    ("error", re.compile(r"error|exception|traceback|invalid.?action|fail", re.I)),
    ("pit", re.compile(r"pit.?(entry|exit|stop|lane|box|service)|stop.?served|tyre.?change|tire.?change", re.I)),
)
OK_TERMINATION = re.compile(r"complet|classif|finish|success|valid|^ok$|^none$|^null$|^$|running|racing|green|normal",
                            re.I)
FAILURE_STATUS = re.compile(r"retire|dnf|black|disqualif|dsq|time.?out|error|exception|crash|collision|contact"
                            r"|track.?limit|invalid|fail|abort|not.?ready|withdraw|stall|cutoff", re.I)
FAILURE_FLAG_KEY = re.compile(r"retired|retirement|dnf|black_flag|disqualified|dsq", re.I)


# ----------------------------------------------------------------------------- loading
class Table:
    """Columnar store of flattened records: key -> (record indices, values)."""

    def __init__(self) -> None:
        self.cols: dict[str, tuple[list[int], list]] = {}
        self.n = 0
        self.malformed = 0
        self.skipped = 0
        self.ambiguous_cars: set[str] = set()
        self.record_ids: set[str] = set()

    def add(self, flat: dict) -> None:
        i = self.n
        self.n = i + 1
        cols = self.cols
        for key, value in flat.items():
            col = cols.get(key)
            if col is None:
                col = cols[key] = ([], [])
            col[0].append(i)
            col[1].append(value)


def _car_id(item: dict) -> str | None:
    for key, value in item.items():
        if ID_KEY.match(str(key)) and isinstance(value, (str, int)) and not isinstance(value, bool):
            return str(value)
    return None


def _flatten_list(out: dict, prefix: str, value: list, needle: str | None, ambiguous: set[str]) -> None:
    if value and all(type(item) is dict for item in value):
        if EVENT_LIST_KEY.search(prefix):
            kept = [item for item in value if needle is None or _car_id(item) is None
                    or needle in _car_id(item).casefold()]
            out[prefix] = [json.dumps(item, default=str)[:300] for item in kept]
            return
        ids = [_car_id(item) for item in value]
        if all(ids):
            chosen = None
            if needle is not None:
                chosen = next((item for item, ident in zip(value, ids) if needle in ident.casefold()), None)
            elif len(value) == 1:
                chosen = value[0]
            if chosen is not None:
                _flatten_into(out, prefix, chosen, needle, ambiguous)
            else:
                ambiguous.update(ids)
        else:
            out[prefix] = f"<{len(value)} records>"
    elif len(value) <= 32 and all(type(item) not in (dict, list) for item in value):
        out[prefix] = tuple(value)
    else:
        out[prefix] = f"<list[{len(value)}]>"


def _flatten_into(out: dict, prefix: str, obj: dict, needle: str | None, ambiguous: set[str]) -> None:
    # JSON-decoded values have exact builtin types, so `type(x) is ...` is safe and much faster.
    for key, value in obj.items():
        name = f"{prefix}.{key}" if prefix else (key if type(key) is str else str(key))
        kind = type(value)
        if kind is dict:
            _flatten_into(out, name, value, needle, ambiguous)
        elif kind is list:
            _flatten_list(out, name, value, needle, ambiguous)
        elif kind is str and len(value) > MAX_STRING:
            out[name] = f"<str[{len(value)}]>"
        else:
            out[name] = value


def flatten(record: dict, car: str | None, ambiguous: set[str]) -> dict:
    out: dict = {}
    _flatten_into(out, "", record, car.casefold() if car else None, ambiguous)
    return out


def _open_text(path: Path):
    with open(path, "rb") as handle:
        magic = handle.read(2)
    if magic == b"\x1f\x8b":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")


def _largest_record_list(document: dict) -> tuple[list, dict]:
    best_key, best = None, []
    for key, value in document.items():
        candidates = [(key, value)]
        if isinstance(value, dict):
            candidates += [(f"{key}.{k}", v) for k, v in value.items()]
        for name, item in candidates:
            if isinstance(item, list) and len(item) > len(best) and item and all(isinstance(x, dict) for x in item):
                best_key, best = name, item
    rest = {k: v for k, v in document.items() if best_key is None or k != best_key.split(".")[0]}
    return best, rest


def load(path: str | Path, car: str | None = None) -> Table:
    path = Path(path)
    table = Table()
    needle = car.casefold() if car else None

    def ingest(obj) -> None:
        if isinstance(obj, list) and obj and all(isinstance(x, dict) for x in obj):
            for item in obj:
                ingest(item)
            return
        if not isinstance(obj, dict):
            table.malformed += 1
            return
        rid = next((obj[key] for key in RECORD_ID_NAMES.intersection(obj) if isinstance(obj[key], str)), None)
        if rid is not None:
            if len(table.record_ids) < 50:
                table.record_ids.add(rid)
            if needle is not None and needle not in rid.casefold():
                table.skipped += 1
                return
        table.add(flatten(obj, car, table.ambiguous_cars))

    first_char, parsed, first_object = "", 0, None
    with _open_text(path) as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            if not first_char:
                first_char = stripped[0]
            try:
                obj = json.loads(stripped)
            except (json.JSONDecodeError, ValueError, RecursionError):
                table.malformed += 1
                continue
            parsed += 1
            if parsed == 1:
                first_object = obj
            ingest(obj)
    if parsed == 1 and isinstance(first_object, dict):          # one-line whole document
        records, rest = _largest_record_list(first_object)
        if len(records) >= 2:
            malformed = table.malformed
            table = Table()
            table.malformed = malformed
            for record in records:
                ingest(record)
            if rest:
                ingest(rest)
            return table
    if table.n == 0 and first_char in "[{":
        with _open_text(path) as handle:
            try:
                document = json.load(handle)
            except (json.JSONDecodeError, ValueError):
                return table
        table = Table()
        if isinstance(document, dict):
            records, rest = _largest_record_list(document)
            for record in records:
                ingest(record)
            if rest:
                ingest(rest)
        else:
            ingest(document)
    return table


# ----------------------------------------------------------------------------- discovery
def kind_of(values: list) -> str:
    sample = [v for v in values[:500] if v is not None] + [v for v in values[-500:] if v is not None]
    if not sample:
        return "null"
    n = len(sample)
    booleans = sum(isinstance(v, bool) for v in sample)
    numbers = sum(isinstance(v, (int, float)) and not isinstance(v, bool) for v in sample)
    strings = sum(isinstance(v, str) for v in sample)
    sequences = sum(isinstance(v, (tuple, list)) for v in sample)
    if booleans / n >= 0.8:
        return "bool"
    if (numbers + booleans) / n >= 0.8 and numbers:
        return "num"
    if strings / n >= 0.8:
        parsed = 0
        for v in sample[:50]:
            try:
                float(v)
                parsed += 1
            except (TypeError, ValueError):
                pass
        return "num" if parsed >= 0.8 * min(len(sample), 50) else "str"
    if sequences / n >= 0.8:
        return "seq"
    return "mixed"


def discover(table: Table, overrides: dict[str, str] | None = None) -> tuple[dict[str, str], dict[str, str]]:
    kinds = {key: kind_of(values) for key, (_, values) in table.cols.items()}
    roles: dict[str, str] = {}
    used: set[str] = set()
    for role, key in (overrides or {}).items():
        roles[role] = key
        used.add(key)
    for role, include, exclude, accept in ROLES:
        if role in roles:
            continue
        best = None
        for key, (indices, _) in table.cols.items():
            low = key.lower()
            if key in used or kinds[key] not in ACCEPT[accept] or not re.search(include, low):
                continue
            if exclude and re.search(exclude, low):
                continue
            rank = (len(indices), -len(key))
            if best is None or rank > best[0]:
                best = (rank, key)
        if best is not None:
            roles[role] = best[1]
            used.add(best[1])
    return roles, kinds


# ----------------------------------------------------------------------------- helpers
def _to_float(value) -> float:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("true", "yes"):
            return 1.0
        if text in ("false", "no", ""):
            return 0.0 if text else math.nan
        try:
            return float(text)
        except ValueError:
            return math.nan
    return math.nan


def record_array(table: Table, key: str | None) -> np.ndarray:
    out = np.full(table.n, np.nan)
    if key is None or key not in table.cols:
        return out
    indices, values = table.cols[key]
    try:
        converted = np.asarray(values, dtype=float)            # fast path: plain numbers / bools
    except (TypeError, ValueError):
        converted = np.asarray([_to_float(v) for v in values], dtype=float)
    out[np.asarray(indices, dtype=np.int64)] = converted
    return out


def record_strings(table: Table, key: str | None) -> list:
    out: list = [None] * table.n
    if key is None or key not in table.cols:
        return out
    for i, value in zip(*table.cols[key]):
        out[i] = value
    return out


def ffill(values: np.ndarray) -> np.ndarray:
    finite = np.isfinite(values)
    if not finite.any():
        return values.copy()
    index = np.where(finite, np.arange(len(values)), 0)
    np.maximum.accumulate(index, out=index)
    out = values[index]
    first = int(np.argmax(finite))
    out[:first] = values[first]
    return out


def _r(value, digits=3):
    if value is None:
        return None
    if isinstance(value, (float, np.floating)):
        return None if not math.isfinite(float(value)) else round(float(value), digits)
    if isinstance(value, np.integer):
        return int(value)
    return value


def _pct(values: np.ndarray) -> dict:
    if not len(values):
        return {}
    p50, p95, p99 = np.percentile(values, [50, 95, 99])
    return {"p50": _r(p50), "p95": _r(p95), "p99": _r(p99), "max": _r(values.max()), "mean": _r(values.mean())}


def _counter_events(t: np.ndarray, lap: np.ndarray, values: np.ndarray) -> dict | None:
    mask = np.isfinite(values)
    if not mask.any():
        return None
    t, lap, v = t[mask], lap[mask], values[mask]
    monotone = bool(np.all(np.diff(v) >= -1e-9))
    is_flag = set(np.unique(v).tolist()) <= {0.0, 1.0} and not monotone
    if is_flag:
        rises = np.flatnonzero(np.diff(v) > 0.5) + 1
        if v[0] > 0.5:
            rises = np.r_[0, rises]
        count = int(len(rises))
    else:
        rises = np.flatnonzero(np.diff(v) > 0) + 1
        if v[0] > 0:
            rises = np.r_[0, rises]
        count = int(round(float(v.max())))
    events = [{"t_s": _r(t[i]), "lap": _r(lap[i]), "value": _r(v[i])} for i in rises[:50]]
    return {"count": count, "kind": "flag" if is_flag else "counter", "events": events}


# ----------------------------------------------------------------------------- analysis
def analyze(path: str | Path, *, car: str | None = None, overrides: dict[str, str] | None = None,
            race: bool | None = None, dt: float = DEFAULT_DT) -> dict:
    table = load(path, car)
    if table.n == 0:
        raise ValueError(f"no readable records in {path}")
    roles, kinds = discover(table, overrides)
    n = table.n
    notes: list[str] = []
    for role, key in (overrides or {}).items():
        if key not in table.cols:
            notes.append(f"override {role}={key}: key not found")
    if table.ambiguous_cars:
        notes.append("multiple cars in per-car lists; pass --car to select ours: "
                     + ", ".join(sorted(table.ambiguous_cars)[:10]))
    if len(table.record_ids) > 1 and car is None:
        notes.append("records carry several car ids; pass --car: " + ", ".join(sorted(table.record_ids)[:10]))

    # time and lap axes (forward-filled per record)
    time_key = roles.get("time")
    raw_t = record_array(table, time_key)
    if np.isfinite(raw_t).sum() >= 2:
        finite = raw_t[np.isfinite(raw_t)]
        if finite.min() > 1e6:
            raw_t = raw_t - finite.min()
        step = np.median(np.diff(np.sort(raw_t[np.isfinite(raw_t)]))) if finite.size > 2 else 0.0
        if "ms" in time_key.lower() or step > 5:
            raw_t = raw_t / 1000.0
        t = ffill(raw_t)
        time_source = time_key
    elif roles.get("tick") and np.isfinite(record_array(table, roles["tick"])).sum() >= 2:
        t = ffill(record_array(table, roles["tick"]) * dt)
        time_source = f"{roles['tick']} x {dt}s"
    else:
        t = np.arange(n) * dt
        time_source = f"record index x {dt}s"
    lap = ffill(record_array(table, roles.get("lap")))

    phases = [p for p in record_strings(table, roles.get("phase")) if isinstance(p, str)]
    is_race = race if race is not None else any(p.strip().lower() == "race" for p in phases)

    summary = {}
    for key, (indices, values) in table.cols.items():
        if len(indices) <= 2 or "summary" in key.lower() or "operational" in key.lower():
            value = next((v for v in reversed(values) if v is not None), None)
            if not isinstance(value, (dict, list)) and len(summary) < 40:
                summary[key] = value
    report: dict = {
        "file": str(path), "records": n, "malformed_lines": table.malformed, "skipped_other_cars": table.skipped,
        "race": bool(is_race), "fields": roles, "time_source": time_source, "notes": notes,
    }

    # overview
    terminations = {}
    for role in ("termination", "status"):
        key = roles.get(role)
        if key:
            value = next((v for v in reversed(record_strings(table, key)) if v is not None), None)
            terminations[key] = value
    for key in table.cols:
        if key not in terminations and re.search(ROLES[-2][1], key.lower()) and kinds[key] in ("str", "bool") \
                and "pit" not in key.lower():
            terminations[key] = next((v for v in reversed(table.cols[key][1]) if v is not None), None)
    finite_lap = lap[np.isfinite(lap)]
    report["overview"] = {
        "duration_s": _r(t[-1] - t[0]) if n > 1 else 0.0,
        "laps_max": _r(finite_lap.max()) if finite_lap.size else None,
        "phases": sorted(set(phases))[:5],
        "final_status": terminations,
        "summary": {k: _r(v) for k, v in summary.items()},
    }

    # strikes and contacts
    strikes = _counter_events(t, lap, record_array(table, roles.get("strikes"))) if roles.get("strikes") else None
    contacts = _counter_events(t, lap, record_array(table, roles.get("contacts"))) if roles.get("contacts") else None

    # event scan (string transitions and event lists)
    events = {name: {"count": 0, "examples": []} for name, _ in EVENT_PATTERNS}
    for key, (indices, values) in table.cols.items():
        kind = kinds[key]
        if kind not in ("str", "mixed", "seq"):
            continue
        previous = object()
        for i, value in zip(indices, values):
            texts = []
            if isinstance(value, list):
                texts = value
            elif isinstance(value, str) and value != previous:
                texts = [value]
            previous = value
            for text in texts:
                for name, pattern in EVENT_PATTERNS:
                    if pattern.search(text):
                        entry = events[name]
                        entry["count"] += 1
                        if len(entry["examples"]) < 3:
                            entry["examples"].append({"t_s": _r(t[i]), "key": key, "text": text[:120]})
    if strikes is None and events["track_limits"]["count"]:
        strikes = {"count": events["track_limits"]["count"], "kind": "events", "events": events["track_limits"]["examples"]}
    if contacts is None and events["contact"]["count"]:
        contacts = {"count": events["contact"]["count"], "kind": "events", "events": events["contact"]["examples"]}
    total_strikes = (strikes or {}).get("count", 0) + (contacts or {}).get("count", 0)
    report["strikes"] = {"track_limits": strikes, "contacts": contacts, "total": total_strikes,
                         "black_flag_at": 5}
    report["events"] = {k: v for k, v in events.items() if v["count"]}

    # steering instability
    steer_all = record_array(table, roles.get("steering"))
    steering_mask = np.isfinite(steer_all)
    steering = None
    if steering_mask.sum() >= 3:
        s, ts = steer_all[steering_mask], t[steering_mask]
        step = float(np.median(np.diff(ts))) if len(ts) > 2 else dt
        step = step if step > 0 else dt
        d = np.diff(s)
        signs = np.sign(s) * (np.abs(s) > 0.02)
        nonzero = signs[signs != 0]
        crossings = int(np.count_nonzero(np.diff(nonzero) != 0)) if nonzero.size > 1 else 0
        rate_signs = np.sign(d) * (np.abs(d) > 0.005)
        nonzero_rate = rate_signs[rate_signs != 0]
        reversals = int(np.count_nonzero(np.diff(nonzero_rate) != 0)) if nonzero_rate.size > 1 else 0
        duration = max(float(ts[-1] - ts[0]), step)
        window = max(1, int(round(2.0 / step)))
        absd = np.abs(d)
        worst = []
        if absd.size >= window:
            csum = np.r_[0.0, np.cumsum(absd)]
            sums = csum[window:] - csum[:-window]
            for j in np.argsort(sums)[::-1]:
                if all(abs(int(j) - c["_j"]) >= window for c in worst):
                    worst.append({"_j": int(j), "start_s": _r(ts[j]), "end_s": _r(ts[min(j + window, len(ts) - 1)]),
                                  "sum_abs_dsteer_rad": _r(sums[j])})
                if len(worst) == 3:
                    break
        for item in worst:
            item.pop("_j")
        mean_abs = float(absd.mean()) if absd.size else 0.0
        reversal_rate = reversals / duration
        worst_sum = max((w["sum_abs_dsteer_rad"] or 0.0) for w in worst) if worst else 0.0
        steering = {
            "samples": int(s.size), "mean_abs_dsteer_rad": _r(mean_abs, 4),
            "p95_abs_dsteer_rad": _r(np.percentile(absd, 95), 4) if absd.size else None,
            "max_abs_steer_rad": _r(np.abs(s).max()), "zero_crossings_per_s": _r(crossings / duration),
            "rate_reversals_per_s": _r(reversal_rate), "worst_2s_windows": worst,
            "unstable": bool((reversal_rate > 4.0 and mean_abs > 0.02) or worst_sum > 1.5),
        }
    report["steering"] = steering

    # speed through corners and stalls
    speed_all = record_array(table, roles.get("speed"))
    curvature_all = record_array(table, roles.get("curvature"))
    corners = None
    use_curvature = np.isfinite(curvature_all).sum() >= 10
    basis = np.abs(curvature_all) if use_curvature else np.abs(steer_all)
    edges = (0.02, 0.08) if use_curvature else (0.05, 0.15)
    valid = np.isfinite(speed_all) & np.isfinite(basis)
    if valid.sum() >= 3:
        buckets = {}
        for name, lo, hi in (("straight", 0.0, edges[0]), ("bend", edges[0], edges[1]), ("tight", edges[1], math.inf)):
            m = valid & (basis >= lo) & (basis < hi)
            if m.any():
                v = speed_all[m]
                buckets[name] = {"n": int(m.sum()), "median_mps": _r(np.median(v)), "p10_mps": _r(np.percentile(v, 10)),
                                 "p90_mps": _r(np.percentile(v, 90))}
        corners = {"basis": ("curvature_per_m" if use_curvature else "abs_steering_rad"), "edges": edges,
                   "buckets": buckets}
    stalls = []
    speed_mask = np.isfinite(speed_all)
    if speed_mask.sum() >= 2:
        v, ts, laps = speed_all[speed_mask], t[speed_mask], lap[speed_mask]
        slow = v < 0.3
        start = None
        for j, flag in enumerate(np.r_[slow, False]):
            if flag and start is None:
                start = j
            elif not flag and start is not None:
                end = min(j, len(ts) - 1)
                duration = float(ts[end] - ts[start]) if j < len(ts) else float(ts[-1] - ts[start])
                if duration > 1.0:
                    stalls.append({"start_s": _r(ts[start]), "duration_s": _r(duration), "lap": _r(laps[start]),
                                   "launch": start == 0})
                start = None
        report["speed"] = {"max_mps": _r(v.max()), "mean_mps": _r(v.mean()), "corners": corners,
                           "stalls": stalls[:20]}
    else:
        report["speed"] = {"corners": corners, "stalls": []}

    # latency
    latency = None
    latency_key = roles.get("latency")
    lat_all = record_array(table, latency_key)
    lat_mask = np.isfinite(lat_all)
    if lat_mask.any():
        low = latency_key.lower()
        values = lat_all[lat_mask]
        if "ms" in low:
            unit = "ms"
        elif low.endswith("_s") or "sec" in low or np.median(values) < 1.0:
            unit = "s"
        else:
            unit = "ms"
        ms = values * (1000.0 if unit == "s" else 1.0)
        ts, laps = t[lat_mask], lap[lat_mask]
        top = np.argsort(ms)[::-1][:5]
        latency = {"source_unit": unit, "samples": int(ms.size), **_pct(ms),
                   "over_25ms": int((ms > 25).sum()), "over_50ms": int((ms > 50).sum()),
                   "over_100ms": int((ms > 100).sum()),
                   "outliers": [{"t_s": _r(ts[j]), "lap": _r(laps[j]), "ms": _r(ms[j])} for j in top if ms[j] > 25]}
    timeouts = _counter_events(t, lap, record_array(table, roles.get("timeouts"))) if roles.get("timeouts") else None
    summary_latency = {k: _r(v) for k, v in summary.items() if "latency" in k.lower() or "timeout" in k.lower()}
    report["latency"] = {"per_tick": latency, "timeouts": timeouts, "summary": summary_latency}

    # tyres and damage
    wear = record_array(table, roles.get("tyre_wear"))
    if np.isfinite(wear).any() and np.nanmax(wear) > 1.5:
        wear = wear / 100.0
    tyres: dict = {}
    if np.isfinite(wear).any():
        w = wear[np.isfinite(wear)]
        tyres["wear"] = {"start": _r(w[0]), "end": _r(w[-1]), "max": _r(w.max())}
        if np.isfinite(lap).any():
            per_lap = []
            lap_w = lap[np.isfinite(wear)]
            for value in np.unique(lap_w[np.isfinite(lap_w)])[:30]:
                seg = w[lap_w == value]
                per_lap.append({"lap": _r(value), "wear_gain": _r(seg.max() - seg.min())})
            tyres["wear_per_lap"] = per_lap
    compounds = record_strings(table, roles.get("compound"))
    changes, last = [], None
    for i, value in enumerate(compounds):
        if isinstance(value, str) and value != last:
            changes.append({"t_s": _r(t[i]), "lap": _r(lap[i]), "compound": value})
            last = value
    tyres["compound_sequence"] = changes[:20]
    grip = record_array(table, roles.get("grip"))
    if np.isfinite(grip).any():
        g = grip[np.isfinite(grip)]
        tyres["grip"] = {"min": _r(g.min()), "mean": _r(g.mean()), "end": _r(g[-1])}
    age = record_array(table, roles.get("tyre_age"))
    if np.isfinite(age).any():
        tyres["tyre_age_max"] = _r(np.nanmax(age))
    damage_all = record_array(table, roles.get("damage"))
    damage = None
    if np.isfinite(damage_all).any():
        dmask = np.isfinite(damage_all)
        dv, dts = damage_all[dmask], t[dmask]
        jumps = np.flatnonzero(np.diff(dv) > 0.01) + 1
        damage = {"start": _r(dv[0]), "end": _r(dv[-1]), "max": _r(dv.max()),
                  "increases": [{"t_s": _r(dts[j]), "value": _r(dv[j])} for j in jumps[:20]]}
    report["tyres"] = tyres
    report["damage"] = damage

    # pit
    request = record_array(table, roles.get("pit_request"))
    requested = np.isfinite(request) & (request > 0.5)
    first_request = int(np.argmax(requested)) if requested.any() else None
    statuses, last = [], object()
    for i, value in enumerate(record_strings(table, roles.get("pit_status"))):
        if value is not None and value != last:
            statuses.append({"t_s": _r(t[i]), "lap": _r(lap[i]), "status": value})
            last = value
    stops = record_array(table, roles.get("pit_stops"))
    served = record_array(table, roles.get("stop_served"))
    compound_changes = max(0, len(changes) - 1)
    completed = max(int(np.nanmax(stops)) if np.isfinite(stops).any() else 0,
                    1 if (np.isfinite(served) & (served > 0.5)).any() else 0, compound_changes)
    used_values = [v for v in record_strings(table, roles.get("compounds_used")) if v is not None]
    used = list(used_values[-1]) if used_values and isinstance(used_values[-1], (tuple, list)) else (
        [used_values[-1]] if used_values else [c["compound"] for c in changes])
    requested_compounds = sorted({v for v in record_strings(table, roles.get("pit_compound")) if isinstance(v, str)})
    report["pit"] = {
        "first_request": None if first_request is None else {"t_s": _r(t[first_request]), "lap": _r(lap[first_request])},
        "request_records": int(requested.sum()), "requested_compounds": requested_compounds,
        "status_transitions": statuses[:30], "completed_stops": completed,
        "compound_changes": compound_changes, "compounds_used": used,
    }

    # non-finite actions
    non_finite = 0
    for role in ("steering", "target_speed"):
        key = roles.get(role)
        if key:
            values = table.cols[key][1]
            non_finite += sum(1 for v in values if v is None or (isinstance(v, float) and not math.isfinite(v))
                              or (isinstance(v, str) and v.strip().lower() in ("nan", "inf", "-inf", "infinity")))
    report["non_finite_actions"] = non_finite

    # issues, each classified for the candidate decision:
    #   SHARED  affects every candidate equally (same model, code path, host or sim): switching does not help
    #   PACE    speed-related: same logic at lower pace (A2 -> A2-conservative, A -> B)
    #   LOGIC   specific to A2's newer logic: older logic (A2 -> A, A2-conservative -> B)
    #   SETUP   the report itself is incomplete (field mapping): fix the mapping, do not switch
    critical, warning, actions = [], [], []

    def flag(severity: str, category: str, finding: str, action: str) -> None:
        (critical if severity == "critical" else warning).append(finding)
        actions.append({"severity": severity, "category": category, "finding": finding, "action": action})

    to_pace = "speed-related: switch to the same logic at lower pace (A2 -> A2-conservative, A -> B)"
    shared = "shared by all candidates (same model and code path): switching does not help"
    if total_strikes >= 5:
        flag("critical", "PACE", f"{total_strikes} track-limit/contact strikes: black flag territory (5)", to_pace)
    elif total_strikes >= 3:
        flag("critical", "PACE", f"{total_strikes} track-limit/contact strikes (5 = black flag)", to_pace)
    elif total_strikes:
        flag("warning", "PACE", f"{total_strikes} track-limit/contact strike(s)",
             "watch: re-run once; a further strike -> A2 -> A2-conservative")
    if contacts and contacts.get("count"):
        flag("critical", "PACE", f"{contacts['count']} contact/collision event(s)",
             ("contact with traffic: lower pace cuts closing speeds (A2 -> A2-conservative); radar logic is shared "
              "by all candidates, so also review the radar fixes") if is_race else
             "wall contact in a solo run is speed-related: A2 -> A2-conservative")
    if latency:
        if latency["max"] is not None and latency["max"] > 100:
            flag("critical", "SHARED", f"latency max {latency['max']} ms exceeds the 100 ms practice deadline",
                 f"{shared}; check host load, then report to the organizers")
        elif latency["max"] is not None and latency["max"] > 50:
            flag("critical", "SHARED", f"latency max {latency['max']} ms exceeds the 50 ms race deadline",
                 f"{shared}; check host load, then report to the organizers")
        elif latency["p99"] is not None and latency["p99"] > 25:
            flag("warning", "SHARED", f"latency p99 {latency['p99']} ms above 25 ms", f"{shared}; monitor")
    for key, value in summary_latency.items():
        if "max" in key.lower() and isinstance(value, (int, float)):
            limit = value * (1000.0 if key.lower().endswith("_s") else 1.0)
            if limit > 50 and not latency:
                flag("critical", "SHARED", f"{key} = {value} exceeds the 50 ms race deadline",
                     f"{shared}; check host load, then report to the organizers")
    if timeouts and timeouts.get("count"):
        flag("critical", "SHARED", f"{timeouts['count']} timeout/deadline miss(es)",
             f"{shared}; a worker timeout closes the process: escalate to the organizers")
    if events.get("timeout", {}).get("count") and not (timeouts and timeouts.get("count")):
        flag("warning", "SHARED", f"{events['timeout']['count']} timeout-like event message(s)",
             f"{shared}; read the messages")
    if damage and damage["max"] is not None:
        if damage["max"] >= 1.0:
            flag("critical", "PACE", f"damage reached {damage['max']}",
                 "damage comes from contacts/excursions at speed: A2 -> A2-conservative")
        elif damage["max"] >= 0.7:
            flag("warning", "PACE", f"high damage {damage['max']}",
                 "damage comes from contacts/excursions at speed: consider A2 -> A2-conservative")
    strike_times = [e["t_s"] for info in (strikes, contacts) if info for e in info.get("events", [])
                    if e.get("t_s") is not None]
    long_stalls = [s for s in stalls if not s["launch"] and s["duration_s"] and s["duration_s"] > 3.0]
    if long_stalls:
        first = long_stalls[0]
        after_strike = any(first["start_s"] - 3.0 <= ts <= first["start_s"] + 1.0 for ts in strike_times)
        if after_strike:
            flag("warning", "PACE", f"{len(long_stalls)} stall(s) longer than 3 s (first at {first['start_s']} s)",
                 "stall follows a strike/contact (car stuck after an excursion): A2 -> A2-conservative")
        else:
            flag("warning", "SHARED", f"{len(long_stalls)} stall(s) longer than 3 s (first at {first['start_s']} s)",
                 f"no strike nearby: perception/no-road crawl or sim issue, {shared}; inspect the stall times")
    # possible stopped-car pass (A2 waits 6 s, or 18 s while pitting, then creeps round at <= 1 m/s)
    if speed_mask.sum() >= 2 and np.isfinite(steer_all).any():
        for stall in long_stalls:
            if stall["duration_s"] < 5.5:
                continue
            end = stall["start_s"] + stall["duration_s"]
            window = (t > end) & (t <= end + 2.0) & np.isfinite(speed_all) & np.isfinite(steer_all)
            if window.sum() >= 5 and 0.3 <= np.median(speed_all[window]) <= 1.3 \
                    and np.median(np.abs(steer_all[window])) > 0.25:
                flag("warning", "LOGIC", f"possible stopped-car pass manoeuvre after the stall at {stall['start_s']} s",
                     "A2-only logic: if nothing was stopped ahead, the pass misfired -> A2 -> A (A2-conservative -> B)")
                break
    if steering and steering["unstable"]:
        flag("warning", "PACE", "steering oscillation (see worst 2 s windows)",
             "oscillation grows with speed: A2 -> A2-conservative if it coincides with strikes")
    if non_finite:
        flag("critical", "SHARED", f"{non_finite} non-finite or missing action value(s)",
             "every PING candidate clips its outputs the same way: check the worker/recording, do not switch")
    if completed == 0:
        if first_request is not None:
            flag("critical" if is_race else "warning", "SHARED", "pit requested but no completed stop",
                 "all candidates request the stop the same way from the first pit-window lap: check the pit status "
                 "transitions and pit lane (sim side); switching does not help")
        else:
            flag("critical" if is_race else "warning", "SHARED", "never pitted: a car that never pits scores zero",
                 "check whether the pit window opened; every PING candidate requests the stop from its first lap "
                 "(the stock template driver never pits: never deploy it)")
    if completed > 1:
        flag("warning", "LOGIC", f"{completed} completed pit stops (one expected)",
             "A2 makes exactly one stop: repeated stops point at its pit logic -> A2 -> A (A2-conservative -> B)")
    done_times = []
    stop_counter = np.isfinite(stops) & (stops >= 1)
    if stop_counter.any():
        done_times.append(float(t[int(np.argmax(stop_counter))]))
    served_flag = np.isfinite(served) & (served > 0.5)
    if served_flag.any():
        done_times.append(float(t[int(np.argmax(served_flag))]))
    if len(changes) > 1 and changes[1]["t_s"] is not None:
        done_times.append(float(changes[1]["t_s"]))
    if done_times and requested.any():
        late = int((requested & (t > min(done_times) + 2.0)).sum())
        if late:
            flag("warning", "LOGIC", f"pit requests continued for {late} record(s) after the stop was served",
                 "A2's request should end once the stop is served -> A2 -> A (A2-conservative -> B)")
    for key, value in terminations.items():
        if value is None:
            continue
        if isinstance(value, bool):
            if value and FAILURE_FLAG_KEY.search(key):
                category = "PACE" if re.search(r"black|disqualif|dsq", key, re.I) else "SHARED"
                flag("critical", category, f"{key} = True", to_pace if category == "PACE" else
                     f"read the termination reason; {shared} unless it follows strikes")
            continue
        text = str(value)
        termination_like = re.search(ROLES[-2][1], key.lower()) is not None
        if FAILURE_STATUS.search(text) or (termination_like and not OK_TERMINATION.search(text)):
            if re.search(r"black|disqualif|dsq|track.?limit|contact|collision|crash", text, re.I):
                flag("critical", "PACE", f"final {key} = {text!r}", to_pace)
            elif re.search(r"cutoff", text, re.I):
                flag("critical", "SHARED", f"final {key} = {text!r}",
                     "lap longer than the practice cutoff: not a race risk if there were no strikes or stalls "
                     "(the race has no 130 s cap); all candidates share the model's pace profile")
            else:
                flag("critical", "SHARED", f"final {key} = {text!r}",
                     f"worker/sim termination: {shared}; read the reason and escalate if it is a worker error")
    for name in ("black_flag", "retired", "error"):
        if events.get(name, {}).get("count"):
            category = "PACE" if name == "black_flag" else "SHARED"
            flag("critical", category, f"{events[name]['count']} '{name}' event message(s)",
                 to_pace if category == "PACE" else f"{shared}; read the messages")

    matched_core = [role for role in CORE_ROLES if role in roles]
    missing_core = [role for role in CORE_ROLES if role not in roles]
    suggestions = {}
    for role in missing_core:
        hints = ROLE_HINTS.get(role, ())
        keys = [k for k in table.cols if k not in roles.values()
                and any(h == k.lower().split(".")[-1] or (len(h) > 2 and h in k.lower()) for h in hints)]
        if keys:
            suggestions[role] = sorted(keys, key=lambda k: -len(table.cols[k][0]))[:3]
    report["coverage"] = {"matched_core": matched_core, "missing_core": missing_core, "suggestions": suggestions}
    if len(matched_core) <= 1:
        overrides_hint = " ".join(f"--field {role}=<key>" for role in ("speed", "steering", "strikes", "latency",
                                                                      "pit_request"))
        actions.insert(0, {"severity": "warning", "category": "SETUP",
                           "finding": f"no telemetry fields recognised (matched: {matched_core or 'none'})",
                           "action": f"run --schema, then pin keys: {overrides_hint}; do not switch candidates "
                                     "on this report"})

    pace_critical = any(a["category"] == "PACE" and a["severity"] == "critical" for a in actions)
    pace_warning = any(a["category"] == "PACE" and a["severity"] == "warning" for a in actions)
    logic = any(a["category"] == "LOGIC" for a in actions)
    shared_critical = any(a["category"] == "SHARED" and a["severity"] == "critical" for a in actions)
    if len(matched_core) <= 1:
        recommendation = "UNKNOWN: fix the field mapping first (--schema, --field); keep the current candidate"
    elif pace_critical and logic:
        recommendation = "switch to the older logic at lower pace: A2 -> B (A2-conservative -> B)"
    elif pace_critical:
        recommendation = "switch to the same logic at lower pace: A2 -> A2-conservative (A -> B)"
    elif logic:
        recommendation = "switch to the older logic: A2 -> A (A2-conservative -> B)"
    elif shared_critical:
        recommendation = ("keep the current candidate: the critical issues are shared by all candidates; "
                          "fix or escalate instead of switching")
    elif pace_warning:
        recommendation = "keep, re-run once if time allows; another PACE finding -> A2 -> A2-conservative"
    else:
        recommendation = "keep the current candidate"
    report["issues"] = {"critical": critical, "warning": warning}
    report["actions"] = actions
    report["recommendation"] = recommendation
    report["verdict"] = ("UNKNOWN" if len(matched_core) <= 1 else
                         "CRITICAL" if critical else "WARN" if warning else "CLEAN")
    return report


# ----------------------------------------------------------------------------- output
def schema(path: str | Path, *, car: str | None = None, overrides: dict[str, str] | None = None) -> dict:
    table = load(path, car)
    if table.n == 0:
        raise ValueError(f"no readable records in {path}")
    roles, kinds = discover(table, overrides)
    keys = []
    for key in sorted(table.cols):
        indices, values = table.cols[key]
        examples = []
        for value in values:
            text = value if isinstance(value, str) else json.dumps(value, default=str)
            if text not in examples:
                examples.append(text if len(text) <= 60 else text[:57] + "...")
            if len(examples) == 3:
                break
        keys.append({"key": key, "count": len(indices), "kind": kinds[key], "examples": examples})
    unmapped = [role for role, *_ in ROLES if role not in roles]
    return {"file": str(path), "records": table.n, "malformed_lines": table.malformed, "keys": keys,
            "roles": roles, "unmapped_roles": unmapped}


def render_schema(info: dict) -> str:
    lines = [f"Schema of {info['file']}: {info['records']} records, {info['malformed_lines']} malformed lines, "
             f"{len(info['keys'])} keys", f"{'key':48s} {'count':>7s}  {'kind':6s} examples"]
    for item in info["keys"]:
        lines.append(f"{item['key'][:48]:48s} {item['count']:7d}  {item['kind']:6s} {' | '.join(item['examples'])}")
    lines.append("Detected roles (override with --field role=key):")
    for role, key in info["roles"].items():
        lines.append(f"  {role:15s} -> {key}")
    lines.append("Unmapped roles: " + (", ".join(info["unmapped_roles"]) or "none"))
    return "\n".join(lines)


def render_text(r: dict) -> str:
    out = [f"== Telemetry report: {r['file']}",
           f"records {r['records']}, malformed {r['malformed_lines']}, other-car records skipped "
           f"{r['skipped_other_cars']}, mode {'race' if r['race'] else 'practice'}, time from {r['time_source']}"]
    out.append("fields: " + ", ".join(f"{k}={v}" for k, v in r["fields"].items()))
    out += [f"note: {n}" for n in r["notes"]]
    o = r["overview"]
    out.append(f"-- Overview: duration {o['duration_s']} s, laps {o['laps_max']}, phases {o['phases']}")
    if o["final_status"]:
        out.append("   final status: " + ", ".join(f"{k}={v!r}" for k, v in o["final_status"].items()))
    if o["summary"]:
        out.append("   summary: " + ", ".join(f"{k}={v}" for k, v in list(o["summary"].items())[:20]))
    s = r["strikes"]
    out.append(f"-- Strikes: total {s['total']} (black flag at {s['black_flag_at']})")
    for name in ("track_limits", "contacts"):
        info = s[name]
        if info:
            when = ", ".join(f"t={e['t_s']}s lap={e.get('lap')}" for e in info["events"][:10])
            out.append(f"   {name}: {info['count']} ({info['kind']}) {when}")
        else:
            out.append(f"   {name}: no field or events found")
    st = r["steering"]
    if st:
        out.append(f"-- Steering: mean|dsteer| {st['mean_abs_dsteer_rad']} rad/tick, p95 {st['p95_abs_dsteer_rad']}, "
                   f"reversals {st['rate_reversals_per_s']}/s, zero crossings {st['zero_crossings_per_s']}/s, "
                   f"max |steer| {st['max_abs_steer_rad']}, unstable={st['unstable']}")
        for w in st["worst_2s_windows"]:
            out.append(f"   worst window {w['start_s']}-{w['end_s']} s: sum|dsteer| {w['sum_abs_dsteer_rad']} rad")
    else:
        out.append("-- Steering: no steering field")
    sp = r["speed"]
    out.append(f"-- Speed: max {sp.get('max_mps')} m/s, mean {sp.get('mean_mps')} m/s")
    if sp.get("corners"):
        c = sp["corners"]
        out.append(f"   by {c['basis']} (edges {c['edges']}): " + "; ".join(
            f"{k} n={v['n']} median {v['median_mps']} (p10 {v['p10_mps']}, p90 {v['p90_mps']})"
            for k, v in c["buckets"].items()))
    for stall in sp.get("stalls", [])[:5]:
        out.append(f"   stall at {stall['start_s']} s for {stall['duration_s']} s (lap {stall['lap']})"
                   + (" [launch]" if stall["launch"] else ""))
    lat = r["latency"]
    if lat["per_tick"]:
        p = lat["per_tick"]
        out.append(f"-- Latency ({p['samples']} samples, source unit {p['source_unit']}): p50 {p['p50']} ms, "
                   f"p95 {p['p95']}, p99 {p['p99']}, max {p['max']}; >25ms {p['over_25ms']}, >50ms {p['over_50ms']}, "
                   f">100ms {p['over_100ms']}")
        for item in p["outliers"]:
            out.append(f"   outlier {item['ms']} ms at t={item['t_s']} s lap {item['lap']}")
    else:
        out.append("-- Latency: no per-tick field")
    if lat["timeouts"]:
        out.append(f"   timeouts: {lat['timeouts']['count']}")
    if lat["summary"]:
        out.append("   summary: " + ", ".join(f"{k}={v}" for k, v in lat["summary"].items()))
    ty = r["tyres"]
    tyre_parts = ", ".join(filter(None, [
        f"wear {ty['wear']}" if ty.get("wear") else None,
        f"grip {ty['grip']}" if ty.get("grip") else None,
        f"age max {ty['tyre_age_max']}" if ty.get("tyre_age_max") is not None else None,
        "compounds " + " -> ".join(f"{c['compound']}@{c['t_s']}s" for c in ty["compound_sequence"])
        if ty.get("compound_sequence") else None]))
    out.append("-- Tyres: " + (tyre_parts or "no tyre fields"))
    if ty.get("wear_per_lap"):
        out.append("   wear per lap: " + ", ".join(f"L{w['lap']}:{w['wear_gain']}" for w in ty["wear_per_lap"][:15]))
    d = r["damage"]
    out.append(f"-- Damage: {d}" if d else "-- Damage: no damage field")
    pit = r["pit"]
    out.append(f"-- Pit: first request {pit['first_request']}, request records {pit['request_records']}, "
               f"requested {pit['requested_compounds']}, completed stops {pit['completed_stops']}, "
               f"compounds used {pit['compounds_used']}")
    if pit["status_transitions"]:
        out.append("   status: " + " -> ".join(f"{s['status']}@{s['t_s']}s" for s in pit["status_transitions"][:12]))
    if r["events"]:
        out.append("-- Event messages: " + ", ".join(f"{k}={v['count']}" for k, v in r["events"].items()))
    issues = r["issues"]
    out.append("-- Potential retirement causes / critical: " + ("; ".join(issues["critical"]) or "none"))
    out.append("-- Warnings: " + ("; ".join(issues["warning"]) or "none"))
    coverage = r.get("coverage", {})
    if coverage.get("missing_core"):
        hint = "; ".join(f"{role}: {', '.join(keys)}" for role, keys in coverage.get("suggestions", {}).items())
        out.append(f"-- Unmapped core fields: {', '.join(coverage['missing_core'])}"
                   + (f" (candidate keys -> {hint})" if hint else "") + "; pin with --field role=key")
    out += render_actions(r)
    return "\n".join(out)


def render_actions(r: dict) -> list[str]:
    actions = r.get("actions", [])
    counts = {c: sum(a["category"] == c for a in actions) for c in ("PACE", "LOGIC", "SHARED", "SETUP")}
    out = ["-- ACTIONS (SHARED = all candidates affected, switching does not help; PACE = same logic at lower "
           "pace; LOGIC = A2-specific, use older logic):"]
    for a in sorted(actions, key=lambda a: (a["severity"] != "critical", a["category"])):
        out.append(f"   [{a['severity']}][{a['category']}] {a['finding']} -> {a['action']}")
    if not actions:
        out.append("   none")
    out.append(f"RECOMMENDATION: {r.get('recommendation', 'n/a')}")
    out.append(f"VERDICT: {r.get('verdict', 'CLEAN')} ("
               + ", ".join(f"{k} {v}" for k, v in counts.items() if v) + ")" if actions
               else f"VERDICT: {r.get('verdict', 'CLEAN')}")
    return out


def render_brief(r: dict) -> str:
    head = (f"{r['file']}: {r['records']} records, mode {'race' if r['race'] else 'practice'}, "
            f"strikes {r['strikes']['total']}, completed stops {r['pit']['completed_stops']}")
    latency = r["latency"]["per_tick"]
    if latency:
        head += f", latency p99 {latency['p99']} ms max {latency['max']} ms"
    return "\n".join([head] + render_actions(r))


def _parse_overrides(items: list[str]) -> dict[str, str]:
    overrides = {}
    for item in items or []:
        role, sep, key = item.partition("=")
        if not sep or not role or not key:
            raise SystemExit(f"--field expects role=key, got {item!r}")
        overrides[role.strip()] = key.strip()
    return overrides


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("path", type=Path)
    parser.add_argument("--schema", action="store_true", help="print the key inventory and role mapping")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument("--brief", action="store_true", help="only the verdict, recommendation and actions")
    parser.add_argument("--strict", action="store_true",
                        help="exit 2 when any critical issue is found, 3 when no telemetry fields were recognised")
    parser.add_argument("--car", help="substring of our car/team id in multi-car records")
    parser.add_argument("--field", action="append", default=[], help="role=key override (repeatable)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--race", dest="race", action="store_true", default=None)
    mode.add_argument("--practice", dest="race", action="store_false")
    parser.add_argument("--dt", type=float, default=DEFAULT_DT, help="control period if no time field (s)")
    args = parser.parse_args(argv)
    overrides = _parse_overrides(args.field)
    try:
        if args.schema:
            info = schema(args.path, car=args.car, overrides=overrides)
            print(json.dumps(info, indent=1, default=str) if args.json else render_schema(info))
            return 0
        report = analyze(args.path, car=args.car, overrides=overrides, race=args.race, dt=args.dt)
    except (OSError, ValueError, EOFError) as error:
        print(f"error: cannot read telemetry: {error}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report, indent=1, default=str))
    else:
        print(render_brief(report) if args.brief else render_text(report))
    if not args.strict:
        return 0
    if report["verdict"] == "UNKNOWN":
        return 3
    return 2 if report["issues"]["critical"] else 0


if __name__ == "__main__":
    sys.exit(main())
