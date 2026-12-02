"""Entity tracker: re-identification, entry counting, dwell time."""

from datetime import datetime, timedelta

from dsa.models import Detection, ObjectCategory
from dsa.tracking import EntityTracker

T0 = datetime(2026, 12, 1, 7, 0)


def veh(**kw):
    return Detection(object_type=kw.pop("object_type", "truck"), category=ObjectCategory.VEHICLE, **kw)


def person(*attrs, zone="main_gate", action=None):
    return Detection(object_type="person", category=ObjectCategory.PERSON, attributes=list(attrs), zone=zone,
                     action=action)


def test_same_vehicle_enters_twice_in_a_day():
    tr = EntityTracker()
    u1 = tr.update(veh(color="blue", make="Ford", model="F-150", action="enter", zone="main_gate"), T0)
    tr.update(veh(color="blue", make="Ford", model="F-150", action="exit", zone="main_gate"), T0 + timedelta(hours=6))
    u2 = tr.update(veh(color="blue", make="Ford", model="F-150", action="enter", zone="main_gate"),
                   T0 + timedelta(hours=9))
    assert u1.entity.entity_id == u2.entity.entity_id
    assert u2.entries_today == 2 and u2.entry_counted and u2.is_new_visit


def test_consecutive_entering_frames_count_once():
    tr = EntityTracker()
    tr.update(veh(color="white", object_type="van", action="enter", zone="main_gate"), T0)
    u = tr.update(veh(color="white", object_type="van", action="enter", zone="driveway"), T0 + timedelta(seconds=40))
    assert u.entries_today == 1 and not u.entry_counted


def test_generic_detection_is_refined():
    tr = EntityTracker()
    u1 = tr.update(veh(color="blue", zone="main_gate"), T0)
    u2 = tr.update(veh(color="blue", make="Ford", model="F-150", zone="garage"), T0 + timedelta(minutes=30))
    assert u1.entity is u2.entity
    assert u2.entity.label == "Blue Ford F-150"


def test_conflicting_attributes_are_different_entities():
    tr = EntityTracker()
    a = tr.update(veh(color="blue", make="Ford", model="F-150"), T0)
    b = tr.update(veh(color="red", make="Ford", model="F-150"), T0 + timedelta(minutes=1))
    assert a.entity.entity_id != b.entity.entity_id


def test_dwell_time_accumulates_and_resets():
    tr = EntityTracker(dwell_gap=timedelta(minutes=5))
    tr.update(person("dark hoodie"), T0)
    u = tr.update(person("dark hoodie"), T0 + timedelta(seconds=65))
    assert u.dwell_seconds == 65
    u = tr.update(person("dark hoodie", zone="backyard"), T0 + timedelta(seconds=90))
    assert u.dwell_seconds == 0  # moved zone
    u = tr.update(person("dark hoodie", zone="backyard"), T0 + timedelta(minutes=20))
    assert u.dwell_seconds == 0  # gap larger than dwell_gap


def test_people_are_not_merged_on_different_descriptions():
    tr = EntityTracker()
    guard = tr.update(person("guard"), T0)
    other = tr.update(person("grey jacket"), T0 + timedelta(minutes=5))
    anon = tr.update(person(), T0 + timedelta(minutes=6))
    assert len({guard.entity.entity_id, other.entity.entity_id, anon.entity.entity_id}) == 3


def test_anonymous_person_matches_only_nearby_in_time_and_zone():
    tr = EntityTracker(visit_gap=timedelta(minutes=30))
    a = tr.update(person(), T0)
    b = tr.update(person(), T0 + timedelta(minutes=1))
    c = tr.update(person(zone="warehouse"), T0 + timedelta(minutes=2))
    d = tr.update(person(), T0 + timedelta(hours=3))
    assert a.entity is b.entity
    assert c.entity is not a.entity and d.entity is not a.entity


def test_prune_bounds_memory():
    tr = EntityTracker()
    tr.update(veh(color="blue"), T0)
    tr.update(veh(color="red", make="Tesla", model="Model 3"), T0 + timedelta(days=10))
    assert tr.prune(T0 + timedelta(days=10)) == 1 and len(tr.entities) == 1
