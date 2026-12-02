"""Agent recommendations: turn alerts and patterns into prioritised actions.

Recommendations come from two sources:
1. the `recommendation` attached to each fired rule (incident response), and
2. pattern analysis across the whole period (prevention), e.g. repeated
   night-time activity in one zone, repeat unknown vehicles, battery issues.
"""

from __future__ import annotations

from collections import Counter, defaultdict

from ..models import Severity
from .tools import AnalystTools

PRIORITY = {Severity.CRITICAL.value: 1, Severity.HIGH.value: 2, Severity.MEDIUM.value: 3,
            Severity.LOW.value: 4, Severity.INFO.value: 5}


def recommend(tools: AnalystTools) -> list[dict]:
    recs: list[dict] = []
    alerts = tools.list_alerts(limit=1000)

    # 1) incident response, one per rule, using the most severe instance
    by_rule: dict[str, list[dict]] = defaultdict(list)
    for a in alerts:
        by_rule[a["rule"]].append(a)
    for rule, items in by_rule.items():
        worst = min(items, key=lambda a: PRIORITY[a["severity"]])
        if not worst.get("recommendation"):
            continue
        times = ", ".join(a["time"] for a in items[:4])
        recs.append({
            "priority": PRIORITY[worst["severity"]],
            "action": worst["recommendation"],
            "reason": f"{len(items)}x {rule.replace('_', ' ')} ({times}): {worst['message']}",
            "evidence_frames": [a["frame_id"] for a in items if a["frame_id"]][:5],
        })

    # 2) pattern: several night-time alerts in the same zone
    night = [a for a in alerts if a["time"] >= "22:00" or a["time"] < "05:00"]
    zones = Counter(a["zone"] for a in night if a["zone"] and a["rule"] not in
                    ("low_battery", "geofence_breach", "altitude_violation"))
    for zone, n in zones.items():
        if n >= 2:
            recs.append({
                "priority": 2,
                "action": f"Increase night patrol frequency over {zone} (e.g. every 30 min between 22:00 and 05:00) "
                          f"and add motion-activated lighting there.",
                "reason": f"{n} night-time security alerts in {zone}.",
                "evidence_frames": [a["frame_id"] for a in night if a["zone"] == zone][:5],
            })

    # 3) pattern: incidents spread over several zones in one short window = coordinated intrusion
    crit = [a for a in alerts if a["severity"] == Severity.CRITICAL.value and a["entity_id"]]
    by_entity = defaultdict(set)
    for a in crit:
        by_entity[a["entity_id"]].add(a["zone"])
    for eid, zs in by_entity.items():
        if len(zs) >= 2:
            recs.append({
                "priority": 1,
                "action": f"Treat {eid} as an active intruder: share the tracked path ({' -> '.join(sorted(zs))}) "
                          f"with responders and review all frames of that entity.",
                "reason": f"Critical alerts for the same entity in {len(zs)} zones.",
                "evidence_frames": [a["frame_id"] for a in crit if a["entity_id"] == eid][:5],
            })

    # 4) pattern: drone health
    status = tools.drone_status()
    if status.get("battery_min_pct", 100) < 25:
        recs.append({
            "priority": 3,
            "action": "Battery dropped below 25% during a patrol: verify dock charging and shorten long patrol legs.",
            "reason": f"Minimum battery {status['battery_min_pct']:.0f}% at {status['battery_min_at']}.",
            "evidence_frames": [],
        })

    if not recs:
        recs.append({"priority": 5, "action": "No action required: no security or safety alerts in this period.",
                     "reason": "All frames were routine.", "evidence_frames": []})
    # de-duplicate identical actions, keep highest priority
    seen, out = set(), []
    for r in sorted(recs, key=lambda r: r["priority"]):
        if r["action"] not in seen:
            seen.add(r["action"])
            out.append(r)
    return out
