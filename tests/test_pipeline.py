"""End-to-end: scenario -> pipeline -> logs, alerts and index match the assignment's expected output."""

import json
from datetime import date

from dsa.indexing import FrameQuery
from dsa.pipeline import JsonlSink
from dsa.simulation import build_packets, load_scenario

from .conftest import SCENARIO, TXT_SCENARIO

EXPECTED_ALERTS = [
    ("00:01", "night_loitering"),
    ("02:30", "perimeter_breach"),
    ("02:31", "tampering"),
    ("02:31", "restricted_zone_after_hours"),
    ("17:20", "repeat_vehicle_entry"),
    ("19:01", "low_battery"),
    ("19:40", "fire_smoke"),
    ("21:30", "geofence_breach"),
    ("21:31", "altitude_violation"),
    ("22:45", "unknown_vehicle_night"),
    ("22:51", "vehicle_loitering"),
]


def test_expected_sample_log_line(day_run):
    p, _ = day_run
    messages = [e["message"] for e in p.index.logs()]
    assert "Blue Ford F-150 spotted at Garage, 12:00." in messages  # "Blue Ford F150 spotted at garage, 12:00."


def test_expected_sample_alert(day_run):
    p, _ = day_run
    first = p.index.alerts()[0]
    # assignment sample: "Person loitering at main gate, 00:01."
    assert first["message"] == "Person in dark hoodie loitering at Main Gate, 00:01."


def test_exact_alert_set_no_false_positives(day_run):
    p, _ = day_run
    got = [(a["tod"][:5], a["rule_id"]) for a in p.index.alerts()]
    assert got == EXPECTED_ALERTS


def test_blue_f150_entered_twice(day_run):
    p, _ = day_run
    entries = [e for e in p.index.logs(kind="entry") if "F-150" in e["message"]]
    assert [e["ts"][11:16] for e in entries] == ["07:45", "17:20"]
    assert "entry #2 today" in entries[1]["message"]


def test_entities_persisted(day_run):
    p, stats = day_run
    ents = {e["label"]: e for e in p.index.entities()}
    assert ents["Blue Ford F-150"]["sightings"] == 9
    assert sum(ents["Blue Ford F-150"]["entries"].values()) == 2
    assert stats.frames == 54 and stats.alerts == 11


def test_realtime_latency_is_small(day_run):
    _, stats = day_run
    assert stats.summary()["latency_ms_p95"] < 50  # per-frame processing well under real-time needs


def test_assignment_text_feed(pipeline):
    packets = build_packets(load_scenario(TXT_SCENARIO, day=date(2026, 12, 1)), pipeline.map)
    pipeline.run(packets)
    alerts = [(a["tod"][:5], a["rule_id"]) for a in pipeline.index.alerts()]
    assert ("00:01", "night_loitering") in alerts
    assert ("23:15", "perimeter_breach") in alerts
    trucks = pipeline.index.query_frames(FrameQuery(object_type="truck"))
    assert len(trucks) == 4  # 'Blue truck at gate' is linked to the Blue Ford F-150 afterwards
    assert len({d["entity_id"] for f in trucks for d in f["detections"]}) == 1


def test_jsonl_audit_sink(pipeline, tmp_path):
    sink = JsonlSink(tmp_path / "events.jsonl")
    pipeline.add_sink(sink)
    pipeline.run(build_packets(load_scenario(SCENARIO), pipeline.map))
    sink.close()
    rows = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert sum(r["type"] == "alert" for r in rows) == 11
    assert all("ts" in r and "message" in r for r in rows)


def test_broken_sink_does_not_stop_pipeline(pipeline):
    def bad_sink(_):
        raise RuntimeError("sink down")

    pipeline.add_sink(bad_sink)
    stats = pipeline.run(build_packets(load_scenario(SCENARIO), pipeline.map))
    assert stats.frames == 54
