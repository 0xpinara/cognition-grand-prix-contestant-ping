import gzip
import io
import json
import math
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools import telemetry_report as tr


def nested_trace(n=600, strikes_at=(200, 400), spike=(300, 72.0), pit=True, oscillate=False, contact_at=None,
                 termination="completed"):
    """Nested-group style: t/tick/lap, car.*, action.*, tyre.*, pit.*, plus a summary record."""
    lines = []
    for i in range(n):
        requested = pit and 250 <= i < 320
        served = pit and i >= 320
        record = {
            "t": round(i * 0.05, 3), "tick": i, "lap": 1 + i // 200, "phase": "race",
            "car": {"speed_mps": 4.0 + math.sin(i / 50), "damage_fraction": 0.0},
            "action": {"steering_rad": 0.15 * (-1) ** i if oscillate else 0.2 * math.sin(i / 30),
                       "target_speed_mps": 5.0, "pit_request": requested},
            "latency_ms": spike[1] if i == spike[0] else 3.0 + (i % 7) * 0.1,
            "track_limit_strikes": sum(i >= s for s in strikes_at),
            "tyre": {"compound": "hard" if served else "medium", "wear": round(0.001 * (i % 320), 4),
                     "grip": 1.0 - 0.0005 * (i % 320), "age_laps": (i % 320) / 200},
            "pit": {"requested": requested,
                    "status": "in_pit" if pit and 315 <= i < 320 else ("queued" if requested else "none"),
                    "requested_compound": "hard" if requested else None, "completed_stops": int(served)},
        }
        if contact_at is not None:
            record["contact"] = i == contact_at
        lines.append(json.dumps(record))
    lines.insert(10, "{not json")
    lines.append(json.dumps({"type": "summary", "status": "classified", "termination_reason": termination,
                             "valid_laps": 3, "best_lap_s": 9.8,
                             "telemetry_summary": {"operational": {"action_latency_max_ms": spike[1]}}}))
    return "\n".join(lines) + "\n"


def flat_trace(n=400, contact_at=150, spike=(120, 0.12), end_reason="retired: worker timeout"):
    """Flat style with different names, latency in seconds, tyre wear in percent."""
    rows = [{"time_s": i * 0.05, "step": i, "lap_number": 1 + i // 150, "velocity": 3.5,
             "steer_cmd": 0.1 * math.sin(i / 20), "response_time_s": spike[1] if i == spike[0] else 0.004,
             "off_track_count": int(i >= 300), "collision": i == contact_at, "tire_wear": i / n * 40.0,
             "tire_compound": "soft", "pit_requested": False, "stops_completed": 0} for i in range(n)]
    rows.append({"end_reason": end_reason})
    return "\n".join(json.dumps(row) for row in rows) + "\n"


class TelemetryReportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, text, compress=False):
        path = self.dir / name
        if compress:
            with gzip.open(path, "wt", encoding="utf-8") as handle:
                handle.write(text)
        else:
            path.write_text(text)
        return path

    def run_main(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = tr.main([str(a) for a in args])
        return code, out.getvalue()

    def test_nested_schema_strikes_latency_and_pit(self):
        report = tr.analyze(self.write("nested.jsonl", nested_trace()))
        self.assertEqual(report["malformed_lines"], 1)
        self.assertTrue(report["race"])
        self.assertEqual(report["fields"]["latency"], "latency_ms")
        strikes = report["strikes"]["track_limits"]
        self.assertEqual(strikes["count"], 2)
        self.assertEqual([e["t_s"] for e in strikes["events"]], [10.0, 20.0])
        latency = report["latency"]["per_tick"]
        self.assertEqual(latency["over_50ms"], 1)
        self.assertAlmostEqual(latency["max"], 72.0)
        self.assertEqual(latency["outliers"][0]["t_s"], 15.0)
        pit = report["pit"]
        self.assertEqual(pit["first_request"]["t_s"], 12.5)
        self.assertEqual(pit["completed_stops"], 1)
        self.assertEqual(pit["compounds_used"], ["medium", "hard"])
        self.assertIn("hard", pit["requested_compounds"])
        self.assertTrue(any("50 ms race deadline" in issue for issue in report["issues"]["critical"]))
        self.assertFalse(any("pitted" in issue for issue in report["issues"]["critical"] + report["issues"]["warning"]))
        self.assertEqual(report["overview"]["summary"]["telemetry_summary.operational.action_latency_max_ms"], 72.0)

    def test_flat_gzip_schema_seconds_latency_contact_and_never_pitted(self):
        path = self.write("flat.jsonl.gz", flat_trace(), compress=True)
        report = tr.analyze(path, race=True)
        latency = report["latency"]["per_tick"]
        self.assertEqual(latency["source_unit"], "s")
        self.assertEqual(latency["over_100ms"], 1)
        self.assertAlmostEqual(latency["max"], 120.0)
        self.assertEqual(report["strikes"]["contacts"]["count"], 1)
        self.assertEqual(report["strikes"]["track_limits"]["count"], 1)
        self.assertEqual(report["strikes"]["total"], 2)
        self.assertAlmostEqual(report["tyres"]["wear"]["max"], 0.399, places=3)
        critical = " | ".join(report["issues"]["critical"])
        self.assertIn("never pitted", critical)
        self.assertIn("contact", critical)
        self.assertIn("retired", critical)
        practice = tr.analyze(path, race=False)
        self.assertIn("never pitted: a car that never pits scores zero", practice["issues"]["warning"])

    def test_steering_oscillation_is_detected(self):
        smooth = tr.analyze(self.write("smooth.jsonl", nested_trace()))
        zigzag = tr.analyze(self.write("zigzag.jsonl", nested_trace(oscillate=True)))
        self.assertFalse(smooth["steering"]["unstable"])
        self.assertTrue(zigzag["steering"]["unstable"])
        self.assertGreater(zigzag["steering"]["rate_reversals_per_s"], 10)
        self.assertEqual(len(zigzag["steering"]["worst_2s_windows"]), 3)

    def test_strict_exit_codes(self):
        clean = self.write("clean.jsonl", nested_trace(strikes_at=(), spike=(300, 4.0)))
        bad = self.write("bad.jsonl", nested_trace(contact_at=100))
        code, text = self.run_main(clean, "--strict")
        self.assertEqual(code, 0, text)
        self.assertIn("VERDICT: CLEAN", text)
        self.assertEqual(self.run_main(bad, "--strict")[0], 2)
        self.assertEqual(self.run_main(bad)[0], 0)
        self.assertEqual(self.run_main(self.dir / "missing.jsonl")[0], 1)
        self.assertEqual(self.run_main(self.write("empty.jsonl", "\n"))[0], 1)

    def test_schema_mode_and_json_output(self):
        path = self.write("nested.jsonl", nested_trace())
        code, text = self.run_main(path, "--schema")
        self.assertEqual(code, 0)
        for key in ("tyre.wear", "pit.completed_stops", "action.steering_rad", "Detected roles"):
            self.assertIn(key, text)
        code, text = self.run_main(path, "--json")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(text)["pit"]["completed_stops"], 1)

    def test_field_override_and_termination(self):
        path = self.write("nested.jsonl", nested_trace(termination="cutoff"))
        report = tr.analyze(path, overrides={"latency": "car.speed_mps"})
        self.assertEqual(report["fields"]["latency"], "car.speed_mps")
        self.assertTrue(any("cutoff" in issue for issue in report["issues"]["critical"]))

    def test_actions_classify_pace_shared_and_logic(self):
        pace = tr.analyze(self.write("pace.jsonl", nested_trace(strikes_at=(100, 200, 300), spike=(300, 4.0))))
        self.assertTrue(any(a["category"] == "PACE" and a["severity"] == "critical" for a in pace["actions"]))
        self.assertIn("A2 -> A2-conservative", pace["recommendation"])
        shared = tr.analyze(self.write("shared.jsonl", nested_trace(strikes_at=(), spike=(300, 72.0))))
        self.assertEqual({a["category"] for a in shared["actions"]}, {"SHARED"})
        self.assertIn("keep the current candidate", shared["recommendation"])
        rows = [{"t": i * 0.05, "lap": 1 + i // 100, "phase": "race", "speed_mps": 4.0, "steering_rad": 0.01,
                 "latency_ms": 3.0, "pit": {"requested": 100 <= i < 120 or 200 <= i < 220,
                                            "completed_stops": (i >= 120) + (i >= 220)}} for i in range(300)]
        logic = tr.analyze(self.write("logic.jsonl", "\n".join(json.dumps(r) for r in rows)))
        self.assertEqual(logic["pit"]["completed_stops"], 2)
        findings = [a for a in logic["actions"] if a["category"] == "LOGIC"]
        self.assertTrue(any("completed pit stops" in a["finding"] for a in findings))
        self.assertTrue(any("after the stop was served" in a["finding"] for a in findings))
        self.assertIn("A2 -> A", logic["recommendation"])

    def test_stall_after_strike_is_pace_and_isolated_stall_is_shared(self):
        def trace(strike_at):
            return "\n".join(json.dumps({
                "t": i * 0.05, "phase": "practice", "speed_mps": 0.0 if 200 <= i < 300 else 4.0,
                "steering_rad": 0.01, "latency_ms": 3.0, "track_limit_strikes": int(strike_at is not None and i >= strike_at),
                "pit": {"requested": False, "completed_stops": 0}}) for i in range(400))
        after = tr.analyze(self.write("after.jsonl", trace(195)))
        isolated = tr.analyze(self.write("isolated.jsonl", trace(None)))
        stall = lambda r: next(a for a in r["actions"] if "stall" in a["finding"])  # noqa: E731
        self.assertEqual(stall(after)["category"], "PACE")
        self.assertEqual(stall(isolated)["category"], "SHARED")

    def test_unrecognised_fields_report_unknown_and_suggest_schema(self):
        path = self.write("odd.jsonl", "\n".join(json.dumps({"foo": i, "bar": "x"}) for i in range(50)))
        report = tr.analyze(path)
        self.assertEqual(report["verdict"], "UNKNOWN")
        self.assertEqual(report["actions"][0]["category"], "SETUP")
        code, text = self.run_main(path, "--brief", "--strict")
        self.assertEqual(code, 3)
        self.assertIn("--schema", text)
        self.assertIn("VERDICT: UNKNOWN", text)

    def test_brief_mode_prints_only_verdict_and_actions(self):
        path = self.write("nested.jsonl.gz", nested_trace(strikes_at=(100, 200, 300)), compress=True)
        code, text = self.run_main(path, "--brief", "--strict")
        self.assertEqual(code, 2)
        self.assertIn("RECOMMENDATION:", text)
        self.assertIn("[critical][PACE]", text)
        self.assertNotIn("-- Steering", text)
        self.assertLess(len(text.splitlines()), 12)

    def test_multi_car_records_need_car_selection(self):
        rows = [{"t": i * 0.05, "cars": [{"team": "PING", "speed_mps": 5.0, "steering_rad": 0.01},
                                         {"team": "RIVAL", "speed_mps": 2.0, "steering_rad": -0.01}]}
                for i in range(50)]
        path = self.write("cars.json", json.dumps({"session": "practice", "records": rows}))
        ours = tr.analyze(path, car="ping")
        self.assertEqual(ours["speed"]["max_mps"], 5.0)
        unknown = tr.analyze(path)
        self.assertTrue(any("--car" in note for note in unknown["notes"]))


if __name__ == "__main__":
    unittest.main()
