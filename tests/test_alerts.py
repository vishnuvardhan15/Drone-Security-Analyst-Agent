"""Alert rules: midnight loitering, intrusion, safety, telemetry, cooldown, rule authoring."""

from datetime import datetime, time, timedelta

import pytest
from pydantic import ValidationError

from dsa.alerts import AlertEngine, Observation, Rule, TimeWindow, load_rules
from dsa.alerts.nl_rules import compile_rule_offline
from dsa.models import Detection, DroneMode, ObjectCategory, Severity, Telemetry
from dsa.tracking import EntityTracker

from .conftest import ROOT


@pytest.fixture
def engine(property_map):
    return AlertEngine(load_rules(ROOT / "config" / "alert_rules.yaml"), property_map)


def observe(engine, tracker, det, ts):
    upd = tracker.update(det, ts)
    return engine.evaluate_detection(Observation(det, upd, ts, frame_id=1))


def person(action=None, zone="main_gate", *attrs):
    return Detection(object_type="person", category=ObjectCategory.PERSON, action=action, zone=zone,
                     attributes=list(attrs) or ["dark hoodie"])


def test_rules_file_is_valid():
    rules = load_rules(ROOT / "config" / "alert_rules.yaml")
    assert len(rules) >= 10 and len({r.id for r in rules}) == len(rules)


def test_alert_triggered_at_midnight_for_loitering(engine):
    tr = EntityTracker()
    t0 = datetime(2026, 12, 1, 0, 0, 20)
    assert observe(engine, tr, person("stand"), t0) == []
    assert observe(engine, tr, person("stand"), t0 + timedelta(seconds=30)) == []  # dwell 30 s: not yet
    alerts = observe(engine, tr, person("stand"), t0 + timedelta(seconds=65))  # dwell 65 s at 00:01
    assert [a.rule_id for a in alerts] == ["night_loitering"]
    assert alerts[0].severity == Severity.HIGH
    assert alerts[0].message == "Person in dark hoodie loitering at Main Gate, 00:01."


def test_same_behaviour_in_daytime_is_not_an_alert(engine):
    tr = EntityTracker()
    t0 = datetime(2026, 12, 1, 14, 0)
    observe(engine, tr, person("stand"), t0)
    assert observe(engine, tr, person("loiter"), t0 + timedelta(minutes=2)) == []


def test_explicit_loitering_at_night(engine):
    alerts = observe(engine, EntityTracker(), person("loiter"), datetime(2026, 12, 1, 23, 10))
    assert [a.rule_id for a in alerts] == ["night_loitering"]


def test_perimeter_breach_is_critical_any_time(engine):
    for hour in (3, 15):
        alerts = observe(engine, EntityTracker(), person("climb", "perimeter_fence"), datetime(2026, 12, 1, hour))
        assert [(a.rule_id, a.severity) for a in alerts] == [("perimeter_breach", Severity.CRITICAL)]


def test_tampering_in_restricted_zone_after_hours(engine):
    alerts = observe(engine, EntityTracker(), person("tamper", "warehouse"), datetime(2026, 12, 1, 2, 31))
    assert {a.rule_id for a in alerts} == {"tampering", "restricted_zone_after_hours"}


def test_workers_in_warehouse_during_business_hours_ok(engine):
    det = Detection(object_type="person", category=ObjectCategory.PERSON, action="work", zone="warehouse",
                    attributes=["worker"], count=2)
    assert observe(engine, EntityTracker(), det, datetime(2026, 12, 1, 10)) == []


def test_smoke_is_critical_safety_alert(engine):
    det = Detection(object_type="smoke", category=ObjectCategory.HAZARD, zone="warehouse", action="rise")
    (a,) = observe(engine, EntityTracker(), det, datetime(2026, 12, 1, 19, 40))
    assert a.rule_id == "fire_smoke" and a.severity == Severity.CRITICAL
    assert "smoke detected at Warehouse, 19:40" in a.message
    assert "fire service" in a.evidence["recommendation"]


def test_unknown_vs_known_vehicle_at_night(engine):
    night = datetime(2026, 12, 1, 23, 0)
    unknown = Detection(object_type="car", category=ObjectCategory.VEHICLE, color="black", zone="perimeter_fence")
    known = Detection(object_type="car", category=ObjectCategory.VEHICLE, color="white", make="Toyota",
                      model="Innova", zone="parking_lot")
    assert [a.rule_id for a in observe(engine, EntityTracker(), unknown, night)] == ["unknown_vehicle_night"]
    assert observe(engine, EntityTracker(), known, night) == []


def test_repeat_vehicle_entry(engine):
    tr = EntityTracker()
    f150 = dict(object_type="truck", category=ObjectCategory.VEHICLE, color="blue", make="Ford", model="F-150",
                zone="main_gate")
    assert observe(engine, tr, Detection(action="enter", **f150), datetime(2026, 12, 1, 7, 45)) == []
    observe(engine, tr, Detection(action="exit", **f150), datetime(2026, 12, 1, 14, 10))
    (a,) = observe(engine, tr, Detection(action="enter", **f150), datetime(2026, 12, 1, 17, 20))
    assert a.rule_id == "repeat_vehicle_entry" and a.message == "Blue Ford F-150 entered 2 times today (latest 17:20)."


def test_cooldown_deduplicates(engine):
    tr = EntityTracker()
    t0 = datetime(2026, 12, 1, 2, 30)
    ids = lambda alerts: [a.rule_id for a in alerts]  # noqa: E731
    assert ids(observe(engine, tr, person("climb", "perimeter_fence"), t0)) == ["perimeter_breach"]
    # 3 min later: breach is suppressed by the 10-min cooldown (but 3 min at the fence at night = loitering)
    assert ids(observe(engine, tr, person("climb", "perimeter_fence"), t0 + timedelta(minutes=3))) == [
        "night_loitering"]
    assert "perimeter_breach" in ids(observe(engine, tr, person("climb", "perimeter_fence"),
                                             t0 + timedelta(minutes=11)))


def tel(**kw):
    base = dict(ts=datetime(2026, 12, 1, 19), lat=12.9716, lon=77.5946, altitude_m=35, battery_pct=80,
                mode=DroneMode.PATROL, inside_geofence=True)
    base.update(kw)
    return Telemetry(**base)


def test_telemetry_rules(engine):
    assert engine.evaluate_telemetry(tel()) == []
    assert [a.rule_id for a in engine.evaluate_telemetry(tel(battery_pct=15))] == ["low_battery"]
    assert [a.rule_id for a in engine.evaluate_telemetry(tel(altitude_m=130))] == ["altitude_violation"]
    assert [a.rule_id for a in engine.evaluate_telemetry(tel(inside_geofence=False))] == ["geofence_breach"]


def test_time_window_wraps_midnight():
    w = TimeWindow(start="22:00", end="05:00")
    assert w.contains(time(23, 30)) and w.contains(time(0, 1)) and w.contains(time(4, 59))
    assert not w.contains(time(5, 0)) and not w.contains(time(12, 0))


def test_invalid_rules_are_rejected():
    with pytest.raises(ValidationError):
        Rule(id="Bad Id", message="x")
    with pytest.raises(ValidationError):
        Rule(id="t", scope="telemetry", message="x")  # telemetry rule without a telemetry condition
    with pytest.raises(ValidationError):
        Rule(id="t", message="x", when={"unknown_field": 1})


def test_natural_language_rule_compiler(property_map, engine):
    r = compile_rule_offline("Alert me if anyone is near the warehouse after 10pm", property_map)
    assert r.when.categories == [ObjectCategory.PERSON] and r.when.zones == ["warehouse"]
    assert (r.when.time_window.start, r.when.time_window.end) == (time(22), time(6))

    r = compile_rule_offline("Critical alert when someone climbs the fence", property_map)
    assert r.severity == Severity.CRITICAL and r.when.actions == ["climb"]

    r = compile_rule_offline("Notify me if a vehicle stays at the main gate for more than 5 minutes", property_map)
    assert r.when.min_dwell_seconds == 300 and r.when.zones == ["main_gate"]

    r = compile_rule_offline("Tell me when a red car enters more than 3 times", property_map)
    assert r.when.min_entries_today == 4 and r.when.colors == ["red"]

    with pytest.raises(ValueError):
        compile_rule_offline("make it nice", property_map)

    # a compiled rule plugs straight into the engine
    custom = AlertEngine([compile_rule_offline("alert me if anyone is in the backyard at night", property_map)],
                         property_map)
    det = Detection(object_type="person", category=ObjectCategory.PERSON, zone="backyard")
    upd = EntityTracker().update(det, datetime(2026, 12, 1, 23))
    assert custom.evaluate_detection(Observation(det, upd, datetime(2026, 12, 1, 23)))


def test_suggested_rule_round_trips_through_yaml(property_map):
    import yaml

    from dsa.alerts import RuleSet, rules_to_yaml

    rule = compile_rule_offline("alert me if anyone is near the warehouse after 10pm", property_map)
    reloaded = RuleSet.model_validate(yaml.safe_load(rules_to_yaml([rule]))).rules[0]
    assert reloaded.when.time_window.start == time(22) and reloaded.when.time_window.end == time(6)
