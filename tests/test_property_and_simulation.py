"""Property map geometry, scenario loading and telemetry simulation."""

from datetime import date

import pytest

from dsa.models import DroneMode
from dsa.property import OUTSIDE
from dsa.simulation import build_packets, generate_scenario, load_scenario, scenario_from_dict, scenario_from_text

from .conftest import SCENARIO, TXT_SCENARIO


def test_zone_resolution_round_trip(property_map):
    for zone_id, zone in property_map.zones.items():
        if zone.radius_m <= 0:
            continue
        lat, lon = property_map.zone_center_latlon(zone_id)
        assert property_map.resolve_zone(lat, lon) == zone_id


def test_perimeter_band_and_geofence(property_map):
    lat, lon = property_map.to_latlon(-97, 0)  # inside, 3 m from the west boundary
    assert property_map.resolve_zone(lat, lon) == "perimeter_fence"
    lat, lon = property_map.to_latlon(0, -110)  # outside the boundary
    assert property_map.resolve_zone(lat, lon) == OUTSIDE
    assert property_map.inside_geofence(lat, lon) is False


def test_zone_aliases(property_map):
    assert property_map.normalise_zone("Gate") == "main_gate"
    assert property_map.normalise_zone("loading dock") == "warehouse"
    assert property_map.find_zones_in_text("climbing the fence near the backyard") == ["perimeter_fence", "backyard"]


def test_known_vehicle_list(property_map):
    assert property_map.is_known_vehicle("white", "toyota", "innova")
    assert not property_map.is_known_vehicle("blue", "ford", "f-150")


def test_json_scenario_loads_sorted(property_map):
    sc = load_scenario(SCENARIO)
    assert len(sc) == 54 and sc.day == date(2026, 12, 1)
    assert all(a.ts <= b.ts for a, b in zip(sc.frames, sc.frames[1:]))


def test_txt_scenario_matches_assignment_format():
    sc = load_scenario(TXT_SCENARIO, day=date(2026, 12, 1))
    first = sc.frames[0]
    assert first.description == "Person standing at gate" and first.zone == "Gate"
    assert first.ts.strftime("%H:%M") == "00:00"


def test_txt_scenario_rejects_bad_lines():
    with pytest.raises(ValueError, match="Line 1"):
        scenario_from_text("this is not a frame")


def test_scenario_validation():
    with pytest.raises(ValueError):
        scenario_from_dict({"frames": [{"time": "25:99", "description": "x"}]})
    with pytest.raises(ValueError):
        scenario_from_dict({"no_frames": []})


def test_telemetry_simulation(property_map):
    packets = build_packets(load_scenario(SCENARIO), property_map)
    by_time = {p.frame.ts.strftime("%H:%M:%S"): p for p in packets}
    assert by_time["19:01:00"].telemetry.battery_pct == 18  # scripted override
    assert by_time["19:01:00"].telemetry.mode == DroneMode.RETURNING
    assert by_time["21:31:00"].telemetry.altitude_m == 135
    lat, lon = by_time["21:30:00"].telemetry.lat, by_time["21:30:00"].telemetry.lon
    assert not property_map.inside_geofence(lat, lon)
    # battery recharges while docked between patrols
    assert by_time["19:40:00"].telemetry.battery_pct > by_time["19:01:00"].telemetry.battery_pct
    # every patrol frame is inside the property unless scripted otherwise
    inside = [p for t, p in by_time.items() if t not in ("21:30:00",)]
    assert all(property_map.inside_geofence(p.telemetry.lat, p.telemetry.lon) for p in inside)


def test_generator_is_deterministic_and_sized():
    a = generate_scenario(n_frames=300, days=2, seed=1, start=date(2026, 1, 1))
    b = generate_scenario(n_frames=300, days=2, seed=1, start=date(2026, 1, 1))
    assert len(a) == 300
    assert [f.description for f in a.frames] == [f.description for f in b.frames]
    assert {f.ts.date() for f in a.frames} >= {date(2026, 1, 1), date(2026, 1, 2)}
