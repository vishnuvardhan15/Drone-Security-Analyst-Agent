"""Analyst tools: the agent's only way to look at the data.

Both the offline agent and the LangChain/LLM agent call these same
functions, so answers are always grounded in the index (no hallucinated
frames) and every answer can cite frame ids as evidence. Each tool returns
plain JSON-serialisable data.
"""

from __future__ import annotations

import re
from datetime import datetime, time
from typing import Any, Optional

from ..indexing import FrameIndex, FrameQuery, hybrid_search
from ..models import Frame, ObjectCategory, Severity
from ..perception.text_parser import TextFrameAnalyzer
from ..property import PropertyMap
from ..timeparse import parse_clock_token

GENERIC_CATEGORY_WORDS = {
    "vehicle": "vehicle", "vehicles": "vehicle", "cars": "vehicle",
    "people": "person", "persons": "person", "anyone": "person", "someone": "person", "anybody": "person",
    "somebody": "person", "humans": "person",
    "animal": "animal", "animals": "animal", "wildlife": "animal",
    "hazard": "hazard", "hazards": "hazard",
}


def _hhmm(ts: str) -> str:
    return ts[11:16] if ts and len(ts) >= 16 else ts


def _tod(value: Optional[str]) -> Optional[time]:
    if not value:
        return None
    t = parse_clock_token(value)
    if t is None:
        raise ValueError(f"Invalid time '{value}', use HH:MM")
    return t


class AnalystTools:
    def __init__(self, index: FrameIndex, property_map: PropertyMap):
        self.index = index
        self.map = property_map
        self._parser = TextFrameAnalyzer(property_map)

    # ------------------------------------------------------------- frames
    def search_frames(self, object_type: Optional[str] = None, category: Optional[str] = None,
                      color: Optional[str] = None, make: Optional[str] = None, model: Optional[str] = None,
                      zone: Optional[str] = None, action: Optional[str] = None, entity_id: Optional[str] = None,
                      time_from: Optional[str] = None, time_to: Optional[str] = None, text: Optional[str] = None,
                      only_alerts: bool = False, limit: int = 20) -> list[dict]:
        """Structured search of indexed frames (all filters optional, combined with AND).

        time_from/time_to are times of day (HH:MM) and may wrap midnight (22:00 -> 05:00).
        """
        zone_id = self.map.normalise_zone(zone) if zone else None
        window = None
        if time_from or time_to:
            window = (_tod(time_from) or time(0, 0), _tod(time_to) or time(23, 59, 59))
        q = FrameQuery(object_type=object_type, category=category, color=color, make=make, model=model,
                       zone=zone_id, action=action, entity_id=entity_id, tod_window=window, text=text,
                       has_alert=True if only_alerts else None, limit=limit)
        return [self.frame_brief(f) for f in self.index.query_frames(q)]

    def semantic_search(self, query: str, limit: int = 8) -> list[dict]:
        """Free-text search (BM25 keywords + TF-IDF similarity, fused) over frame descriptions."""
        return [self.frame_brief(f) for f in hybrid_search(self.index, query, limit=limit)]

    def frame_brief(self, f: dict) -> dict:
        return {
            "frame_id": f["frame_id"],
            "time": _hhmm(f["ts"]),
            "ts": f["ts"],
            "zone": self.map.display(f["zone"]),
            "description": f["description"],
            "objects": [d["label"] for d in f.get("detections", [])],
            "entity_ids": [d["entity_id"] for d in f.get("detections", []) if d.get("entity_id")],
            "alerts": f.get("n_alerts", 0),
            **({"score": f["score"]} if "score" in f else {}),
        }

    # ------------------------------------------------------------- alerts
    def list_alerts(self, min_severity: Optional[str] = None, time_from: Optional[str] = None,
                    time_to: Optional[str] = None, limit: int = 50) -> list[dict]:
        """Alerts raised so far, optionally filtered by minimum severity and time of day."""
        window = None
        if time_from or time_to:
            window = (_tod(time_from) or time(0, 0), _tod(time_to) or time(23, 59, 59))
        rows = self.index.alerts(min_severity=min_severity, tod_window=window, limit=limit)
        return [{
            "alert_id": a["alert_id"], "time": _hhmm(a["ts"]), "severity": a["severity"], "rule": a["rule_id"],
            "message": a["message"], "zone": self.map.display(a["zone"]), "frame_id": a["frame_id"],
            "entity_id": a["entity_id"], "recommendation": (a.get("evidence") or {}).get("recommendation"),
        } for a in rows]

    # ----------------------------------------------------------- entities
    def find_entities(self, description: str) -> list[dict]:
        """Tracked entities matching a description such as 'blue F150', 'person in dark hoodie' or 'VEH-002'."""
        ids = re.findall(r"\b(?:VEH|PER|ANI|HAZ|OBJ)-\d{3}\b", description.upper())
        if ids:
            return [e for e in self.index.entities() if e["entity_id"] in ids]
        target = self.parse_target(description)
        return self.entities_matching(target) if target else []

    def entities_matching(self, target: dict) -> list[dict]:
        """Entities compatible with a parsed target (category/type/colour/make/model/attributes)."""
        out = []
        for e in self.index.entities():
            if target.get("category") and e["category"] != target["category"]:
                continue
            if target.get("object_type") and e["object_type"] != target["object_type"] \
                    and "vehicle" not in (e["object_type"], target["object_type"]):
                continue
            ok = True
            for f in ("color", "make", "model"):
                if target.get(f) and (e.get(f) or "").lower() != target[f].lower():
                    ok = False
            attrs = set(target.get("attributes") or [])
            if attrs and not attrs & set(e.get("attributes") or []):
                ok = False
            if ok:
                out.append(e)
        return out

    def entity_report(self, description: str) -> list[dict]:
        """Full history of matching entities: sightings, entries/exits with times, zones, last seen."""
        reports = []
        for e in self.find_entities(description)[:10]:
            logs = self.index.logs(entity_id=e["entity_id"], limit=500)
            reports.append({
                "entity_id": e["entity_id"],
                "label": e["label"],
                "category": e["category"],
                "first_seen": _hhmm(e["first_seen"]),
                "last_seen": _hhmm(e["last_seen"]),
                "last_zone": self.map.display(e.get("last_zone")),
                "last_action": e.get("last_action"),
                "sightings": e["sightings"],
                "visits": e["visits"],
                "entries_total": sum((e.get("entries") or {}).values()),
                "entry_times": [_hhmm(r["ts"]) for r in logs if r["kind"] == "entry"],
                "exit_times": [_hhmm(r["ts"]) for r in logs if r["kind"] == "exit"],
                "zones": {self.map.display(z): n for z, n in (e.get("zones") or {}).items()},
                "timeline": [f"{_hhmm(r['ts'])} {r['message']}" for r in logs][:30],
                "frame_ids": e.get("frame_ids", [])[-20:],
            })
        return reports

    def list_objects(self, category: Optional[str] = None) -> dict[str, list[dict]]:
        """Every distinct object/entity seen, grouped by category."""
        groups: dict[str, list[dict]] = {}
        for e in self.index.entities(category=category):
            groups.setdefault(e["category"], []).append({
                "entity_id": e["entity_id"], "label": e["label"], "sightings": e["sightings"],
                "first_seen": _hhmm(e["first_seen"]), "last_seen": _hhmm(e["last_seen"]),
                "entries": sum((e.get("entries") or {}).values()),
            })
        return groups

    # ----------------------------------------------------------- timeline
    def timeline(self, time_from: Optional[str] = None, time_to: Optional[str] = None, limit: int = 60) -> list[str]:
        """Chronological log lines (detections, entries, exits, alerts) within a time-of-day window."""
        window = None
        if time_from or time_to:
            window = (_tod(time_from) or time(0, 0), _tod(time_to) or time(23, 59, 59))
        rows = self.index.logs(tod_window=window, limit=5000)
        if window and window[0] > window[1]:  # wrap-around: show evening part first
            rows.sort(key=lambda r: (r["ts"][11:19] < window[0].strftime("%H:%M:%S"), r["ts"]))
        return [f"{_hhmm(r['ts'])} {r['message']}" for r in rows[:limit]]

    # -------------------------------------------------------------- drone
    def drone_status(self, at_time: Optional[str] = None) -> dict:
        """Drone telemetry health: battery range, max altitude, geofence breaches, or the sample nearest a time."""
        tel = self.index.telemetry(limit=1_000_000)
        if not tel:
            return {"message": "no telemetry recorded"}
        if at_time:
            t = _tod(at_time)
            day = tel[0]["ts"][:10]
            near = self.index.telemetry_near(datetime.fromisoformat(f"{day}T{t.strftime('%H:%M:%S')}"))
            return {"time": _hhmm(near["ts"]), "battery_pct": near["battery_pct"],
                    "altitude_m": round(near["altitude_m"], 1), "zone": self.map.display(near["zone"]),
                    "mode": near["mode"], "inside_geofence": bool(near["inside_geofence"])}
        low = min(tel, key=lambda r: r["battery_pct"])
        high = max(tel, key=lambda r: r["altitude_m"])
        breaches = [_hhmm(r["ts"]) for r in tel if r["inside_geofence"] == 0]
        return {
            "samples": len(tel),
            "battery_min_pct": low["battery_pct"], "battery_min_at": _hhmm(low["ts"]),
            "altitude_max_m": round(high["altitude_m"], 1), "altitude_max_at": _hhmm(high["ts"]),
            "max_altitude_allowed_m": self.map.max_altitude_m,
            "geofence_breaches": breaches,
            "last": {"time": _hhmm(tel[-1]["ts"]), "battery_pct": tel[-1]["battery_pct"], "mode": tel[-1]["mode"]},
        }

    # -------------------------------------------------------------- parse
    def parse_target(self, text: str) -> Optional[dict[str, Any]]:
        """Extract the object a question is about ('the blue F150', 'people', 'trucks')."""
        dets = self._parser.analyze(Frame(frame_id=0, ts=datetime(2000, 1, 1), description=text))
        if dets:
            d = dets[0]
            target: dict[str, Any] = {"category": d.category.value}
            if d.object_type not in ("vehicle", "person"):
                target["object_type"] = d.object_type
            for f in ("color", "make", "model"):
                if getattr(d, f):
                    target[f] = getattr(d, f)
            if d.attributes:
                target["attributes"] = d.attributes
            return target
        for word in re.findall(r"[a-z]+", text.lower()):
            if word in GENERIC_CATEGORY_WORDS:
                return {"category": GENERIC_CATEGORY_WORDS[word]}
            if word.rstrip("s") in ("truck", "van", "suv", "motorcycle", "dog", "cat"):
                cat = "animal" if word.rstrip("s") in ("dog", "cat") else "vehicle"
                return {"category": cat, "object_type": word.rstrip("s")}
        return None


SEVERITY_ICON = {Severity.CRITICAL.value: "!!!", Severity.HIGH.value: "!!", Severity.MEDIUM.value: "!",
                 Severity.LOW.value: "-", Severity.INFO.value: "-"}
CATEGORY_ORDER = [c.value for c in ObjectCategory]
