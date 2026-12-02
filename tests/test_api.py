"""REST API (FastAPI TestClient)."""

import json

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    import os

    d = tmp_path_factory.mktemp("api")
    old = {k: os.environ.get(k) for k in ("DSA_DB_PATH", "DSA_LOG_DIR", "DSA_LLM_PROVIDER")}
    os.environ.update({"DSA_DB_PATH": str(d / "api.db"), "DSA_LOG_DIR": str(d / "logs"), "DSA_LLM_PROVIDER": "none"})
    from dsa.api import server

    server._state.clear()
    with TestClient(server.app) as c:
        yield c
    server._state.clear()
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def test_health_autoloads_demo_day(client):
    r = client.get("/api/health").json()
    assert r["status"] == "ok" and r["frames"] == 54 and r["agent"].startswith("offline")


def test_frames_query(client):
    rows = client.get("/api/frames", params={"object": "truck"}).json()
    assert len(rows) == 9
    night = client.get("/api/frames", params={"category": "person", "from": "22:00", "to": "05:00"}).json()
    assert night and all(r["time"] < "05:00" or r["time"] >= "22:00" for r in night)
    assert client.get("/api/frames", params={"from": "99:00"}).status_code == 422


def test_search_and_alerts(client):
    hits = client.get("/api/search", params={"q": "smoke warehouse", "mode": "hybrid"}).json()
    assert hits[0]["description"].startswith("Smoke")
    crit = client.get("/api/alerts", params={"min_severity": "critical"}).json()
    assert len(crit) == 3
    assert client.get("/api/search", params={"q": "x", "mode": "bogus"}).status_code == 422


def test_ask_with_follow_up(client):
    a = client.post("/api/ask", json={"question": "Show all truck events", "session_id": "s1"}).json()
    assert a["intent"] == "search" and len(a["evidence_frames"]) == 9
    b = client.post("/api/ask", json={"question": "When did it leave?", "session_id": "s1"}).json()
    assert b["answer"] == "Blue Ford F-150 left at 14:10."
    assert client.post("/api/ask", json={"question": ""}).status_code == 422


def test_ingest_live_frame_raises_alert(client):
    r = client.post("/api/ingest", json={"description": "Person in red jacket climbing over the perimeter fence",
                                         "ts": "2026-12-01T23:58:00", "zone": "fence"}).json()
    assert r["detections"][0]["label"] == "Person in red jacket"
    assert [a["rule_id"] for a in r["alerts"]] == ["perimeter_breach"]
    assert client.post("/api/ingest", json={"description": "x", "zone": "moon"}).status_code == 422


def test_summary_entities_recommendations_rules(client):
    assert "frames" in client.get("/api/summary").json()["summary"]
    ents = client.get("/api/entities").json()
    assert "vehicle" in ents and any(e["label"] == "Blue Ford F-150" for e in ents["vehicle"])
    assert client.get("/api/entities/VEH-002").json()["entries_total"] == 2
    assert client.get("/api/entities/NOPE-1").status_code == 404
    assert client.get("/api/recommendations").json()[0]["priority"] == 1
    rule = client.post("/api/rules/suggest", json={"text": "alert me if a dog is in the backyard at night"}).json()
    assert rule["when"]["object_types"] == ["dog"]
    assert len(client.get("/api/rules").json()) >= 10
    assert "## ALERTS" in client.get("/api/context", params={"q": "truck"}).json()["context"]


def test_scenario_path_traversal_blocked(client):
    assert client.post("/api/run", json={"scenario": "../../config/property.yaml"}).status_code == 404


def test_run_and_stream(client):
    r = client.post("/api/run", json={"scenario": "assignment_sample.txt"}).json()
    assert r["stats"]["frames"] == 7
    with client.stream("GET", "/api/stream", params={"speed": 100000, "max_delay": 0}) as resp:
        events = [line for line in resp.iter_lines() if line.startswith("event:")]
    assert events.count("event: frame") == 54 and events[-1] == "event: done"
    assert client.get("/api/stats").json()["alerts"] == 11


def test_dashboard_served(client):
    html = client.get("/").text
    assert "Drone Security" in html and "/api/stream" in html


def test_property_endpoint(client):
    prop = client.get("/api/property").json()
    assert {z["id"] for z in prop["zones"]} >= {"main_gate", "warehouse"}
    json.dumps(prop)
