"""Frame-by-frame index: structured queries, time queries, keyword/semantic/hybrid search."""

from datetime import datetime, time

from dsa.indexing import FrameQuery, build_fts_query, hybrid_search, semantic_search


def test_show_all_truck_events(day_run):
    p, _ = day_run
    frames = p.index.query_frames(FrameQuery(object_type="truck"))
    assert len(frames) == 9
    assert all(any(d["object_type"] == "truck" for d in f["detections"]) for f in frames)
    assert [f["tod"][:5] for f in frames][:3] == ["07:45", "07:45", "07:46"]


def test_query_by_absolute_time_range(day_run):
    p, _ = day_run
    frames = p.index.query_frames(FrameQuery(start=datetime(2026, 12, 1, 2), end=datetime(2026, 12, 1, 3)))
    assert len(frames) == 5 and all(f["tod"].startswith("02:3") for f in frames)


def test_query_by_time_of_day_wrapping_midnight(day_run):
    p, _ = day_run
    frames = p.index.query_frames(FrameQuery(category="person", tod_window=(time(22), time(5))))
    assert {f["tod"][:2] for f in frames} == {"00", "02"}


def test_combined_filters_apply_to_same_detection(day_run):
    p, _ = day_run
    blue_at_garage = p.index.query_frames(FrameQuery(color="blue", object_type="truck", zone="garage"))
    assert len(blue_at_garage) == 5
    assert p.index.query_frames(FrameQuery(color="red", object_type="truck")) == []
    assert len(p.index.query_frames(FrameQuery(make="ford", model="f150"))) == 9  # normalised make/model


def test_query_by_entity_and_alerts(day_run):
    p, _ = day_run
    eid = p.index.query_frames(FrameQuery(object_type="truck"))[0]["detections"][0]["entity_id"]
    assert len(p.index.query_frames(FrameQuery(entity_id=eid))) == 9
    alert_frames = p.index.query_frames(FrameQuery(has_alert=True))
    assert len(alert_frames) == 10  # 11 alerts, two of them on the same frame


def test_fts_keyword_search_with_synonyms(day_run):
    p, _ = day_run
    hits = p.index.search_text("pickup", mode="and")
    assert hits and all("F150" in h["description"] or "pickup" in h["description"].lower() for h in hits)
    assert p.index.search_text("smoke warehouse")[0]["description"].startswith("Smoke")


def test_fts_query_is_injection_safe(day_run):
    p, _ = day_run
    q = build_fts_query('truck" OR 1=1; DROP TABLE frames; --')
    assert '"' in q
    p.index.search_text('truck" OR *', mode="and")  # must not raise
    assert p.index.stats()["frames"] == 54


def test_semantic_search_finds_paraphrases(day_run):
    p, _ = day_run
    top = semantic_search(p.index, "someone jumping the fence", limit=3)
    assert any("climbing over the perimeter fence" in f["description"] for f in top)


def test_hybrid_search_ranks_relevant_first(day_run):
    p, _ = day_run
    top = hybrid_search(p.index, "fire smoke at warehouse", limit=3)
    assert top[0]["description"].startswith("Smoke")


def test_stats(day_run):
    p, _ = day_run
    s = p.index.stats()
    assert s["frames"] == 54 and s["alerts"] == 11
    assert s["alerts_by_severity"] == {"critical": 3, "high": 5, "medium": 2, "low": 1}
