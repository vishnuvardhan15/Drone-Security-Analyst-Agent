"""Video / day summarisation (bonus feature).

`one_sentence` builds a single-sentence summary from index statistics and
the most severe alerts - deterministic, instant and always factually tied
to the data. `detailed` adds key incidents, notable entities, a timeline by
period of day and drone health. When an LLM is configured, the agent can
ask it to rewrite the detailed summary in fluent prose (see agent.py); the
facts still come from here.
"""

from __future__ import annotations

from collections import Counter

from ..models import Severity
from .tools import AnalystTools, _hhmm

PERIODS = [("Night", "00:00", "05:59"), ("Morning", "06:00", "11:59"), ("Afternoon", "12:00", "17:59"),
           ("Evening", "18:00", "23:59")]


def _plural(n: int, word: str) -> str:
    irregular = {"person": "people"}
    return f"{n} {word if n == 1 else irregular.get(word, word + 's')}"


def one_sentence(tools: AnalystTools) -> str:
    stats = tools.index.stats()
    if not stats["frames"]:
        return "No frames have been analysed yet."
    ents = tools.index.entities()
    cats = Counter(e["category"] for e in ents)
    alerts = tools.index.alerts()
    for a in alerts:
        a["zone_display"] = tools.map.display(a["zone"])
    crit = [a for a in alerts if a["severity"] == Severity.CRITICAL.value]
    high = [a for a in alerts if a["severity"] == Severity.HIGH.value]
    seen = ", ".join(_plural(cats[c], w) for c, w in
                     (("vehicle", "vehicle"), ("person", "person"), ("animal", "animal")) if cats.get(c))
    span = f"{_hhmm(stats['first_ts'])}-{_hhmm(stats['last_ts'])}"
    sentence = (f"Across {stats['frames']} frames ({span}) the drone tracked {seen or 'no objects'} "
                f"and raised {_plural(len(alerts), 'alert')}")
    if crit:
        sentence += f" ({len(crit)} critical)"
    top = (crit + high)[:3]
    if top:
        sentence += ", most notably " + _join([f"{SHORT_NAMES.get(a['rule_id'], a['rule_id'].replace('_', ' '))} "
                                                f"at {a['tod'][:5]} ({a['zone_display']})" for a in top])
    repeat = [e for e in ents if sum((e.get("entries") or {}).values()) >= 2]
    if repeat:
        e = repeat[0]
        sentence += f"; the {e['label']} entered {sum(e['entries'].values())} times"
    return sentence + "."


def detailed(tools: AnalystTools) -> str:
    stats = tools.index.stats()
    if not stats["frames"]:
        return "No frames have been analysed yet."
    lines = ["SUMMARY", "  " + one_sentence(tools), ""]
    alerts = tools.list_alerts(min_severity="high", limit=200)
    lines.append("KEY INCIDENTS (high/critical)")
    lines += [f"  {a['time']} [{a['severity'].upper()}] {a['message']}" for a in alerts] or ["  none"]
    lines.append("")
    lines.append("NOTABLE ENTITIES")
    ents = sorted(tools.index.entities(), key=lambda e: -e["sightings"])
    for e in ents[:8]:
        entries = sum((e.get("entries") or {}).values())
        extra = f", entered {entries}x" if entries else ""
        lines.append(f"  {e['entity_id']} {e['label']}: {e['sightings']} sightings "
                     f"{_hhmm(e['first_seen'])}-{_hhmm(e['last_seen'])}{extra}")
    lines.append("")
    lines.append("TIMELINE BY PERIOD")
    for name, start, end in PERIODS:
        frames = tools.search_frames(time_from=start, time_to=end, limit=10_000)
        period_alerts = tools.list_alerts(time_from=start, time_to=end)
        objs = Counter(o for f in frames for o in f["objects"])
        top = ", ".join(k for k, _ in objs.most_common(4)) or "no activity"
        lines.append(f"  {name:<9} {start}-{end}: {len(frames)} frames, {len(period_alerts)} alerts; {top}")
    lines.append("")
    d = tools.drone_status()
    lines.append("DRONE HEALTH")
    lines.append(f"  battery min {d['battery_min_pct']:.0f}% at {d['battery_min_at']}, max altitude "
                 f"{d['altitude_max_m']} m at {d['altitude_max_at']} (limit {d['max_altitude_allowed_m']:.0f} m), "
                 f"geofence breaches: {', '.join(d['geofence_breaches']) or 'none'}")
    return "\n".join(lines)


SHORT_NAMES = {
    "perimeter_breach": "a perimeter breach", "tampering": "a break-in attempt", "fire_smoke": "smoke/fire",
    "night_loitering": "night-time loitering", "restricted_zone_after_hours": "an after-hours restricted-area entry",
    "vehicle_loitering": "an unknown vehicle idling", "unknown_vehicle_night": "an unknown vehicle at night",
    "geofence_breach": "a drone geofence breach", "altitude_violation": "a drone altitude violation",
    "low_battery": "low drone battery", "repeat_vehicle_entry": "a repeat vehicle entry",
}


def _join(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]
