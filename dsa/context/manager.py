"""Context management for the analyst agent.

A day of patrols easily produces thousands of frames - far more than fits in
an LLM prompt. The context manager keeps a *hierarchical memory* that stays
small no matter how long the drone has been flying:

1. **Alerts** - every alert, verbatim (most important, never dropped first).
2. **Entity facts** - one line per tracked entity: first/last seen, entries,
   zones, last action ("VEH-001 Blue Ford F-150: entered 2x ...").
3. **Hourly digest** - per hour: frames, distinct objects, alerts. Hours older
   than `detail_hours` are compressed into a single daily line.
4. **Recent events** - the last N log lines verbatim (short-term memory).

`build()` assembles these sections under a character budget, ranking entity
facts by relevance to the user's question, so the LLM always sees the
important long-range facts plus the fine-grained recent past.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Optional

from ..models import Alert, LogEvent, PipelineResult
from ..property import PropertyMap


@dataclass
class _HourBucket:
    frames: int = 0
    objects: Counter = field(default_factory=Counter)
    alerts: list[str] = field(default_factory=list)
    zones: Counter = field(default_factory=Counter)


class ContextManager:
    def __init__(self, property_map: PropertyMap, recent_size: int = 40, max_chars: int = 6000,
                 detail_hours: int = 24):
        self.map = property_map
        self.max_chars = max_chars
        self.detail_hours = detail_hours
        self.recent: deque[LogEvent] = deque(maxlen=recent_size)
        self.alerts: list[Alert] = []
        self.hours: dict[tuple[date, int], _HourBucket] = defaultdict(_HourBucket)
        self.first_ts: Optional[datetime] = None
        self.last_ts: Optional[datetime] = None
        self.frames = 0

    # ----------------------------------------------------------- updates
    def observe(self, r: PipelineResult) -> None:
        self._observe(r.frame.ts, r.telemetry.zone, [d.label for d in r.detections], r.alerts, r.logs)

    def _observe(self, ts: datetime, zone: Optional[str], labels: list[str], alerts: list[Alert],
                 logs: list[LogEvent]) -> None:
        self.first_ts = self.first_ts or ts
        self.last_ts = ts
        self.frames += 1
        b = self.hours[(ts.date(), ts.hour)]
        b.frames += 1
        if zone:
            b.zones[zone] += 1
        for label in labels:
            b.objects[label] += 1
        for a in alerts:
            b.alerts.append(f"[{a.severity.value}] {a.message}")
            self.alerts.append(a)
        self.recent.extend(logs)
        if len(self.alerts) > 5000:  # bounded memory on very long runs
            self.alerts = self.alerts[-5000:]

    @classmethod
    def from_index(cls, index, property_map: PropertyMap, **kwargs) -> ContextManager:
        """Rebuild the hierarchical memory from the SQLite index (e.g. in a new process)."""
        cm = cls(property_map, **kwargs)
        alerts_by_frame: dict = defaultdict(list)
        for a in index.alerts(limit=100_000):
            alerts_by_frame[a["frame_id"]].append(Alert(**{k: a[k] for k in (
                "alert_id", "rule_id", "severity", "message", "zone", "frame_id", "entity_id", "evidence")},
                ts=datetime.fromisoformat(a["ts"])))
        logs_by_frame: dict = defaultdict(list)
        for row in index.logs(limit=1_000_000):
            logs_by_frame[row["frame_id"]].append(LogEvent(
                ts=datetime.fromisoformat(row["ts"]), kind=row["kind"], message=row["message"],
                frame_id=row["frame_id"], entity_id=row["entity_id"], zone=row["zone"],
                object_type=row["object_type"]))
        # newest 10k frames, replayed oldest-first; older history survives via alerts + entity facts
        for f in reversed(index.query_frames(_recent_frames())):
            cm._observe(datetime.fromisoformat(f["ts"]), f["zone"], [d["label"] for d in f["detections"]],
                        alerts_by_frame.get(f["frame_id"], []), logs_by_frame.get(f["frame_id"], []))
        return cm

    def reset(self) -> None:
        self.__init__(self.map, self.recent.maxlen or 40, self.max_chars, self.detail_hours)

    # ----------------------------------------------------------- sections
    def entity_facts(self, entities: list[dict], question: Optional[str] = None, limit: int = 40) -> list[str]:
        """One line per entity, most relevant to the question first."""
        q_tokens = set(re.findall(r"[a-z0-9]+", (question or "").lower()))

        def relevance(e: dict) -> tuple:
            words = set(re.findall(r"[a-z0-9]+", f"{e['label']} {e['object_type']} {e['category']}".lower()))
            return (len(words & q_tokens), e.get("sightings", 0), e.get("last_seen") or "")

        return [entity_line(e, self.map) for e in sorted(entities, key=relevance, reverse=True)[:limit]]

    def hourly_digest(self) -> list[str]:
        if not self.hours:
            return []
        keys = sorted(self.hours)
        last_day, last_hour = keys[-1]
        cutoff = datetime.combine(last_day, datetime.min.time()).replace(hour=last_hour)
        lines, compressed = [], defaultdict(lambda: [0, Counter(), 0])
        for key in keys:
            d, h = key
            b = self.hours[key]
            age_h = (cutoff - datetime.combine(d, datetime.min.time()).replace(hour=h)).total_seconds() / 3600
            if age_h >= self.detail_hours:
                c = compressed[d]
                c[0] += b.frames
                c[1].update(b.objects)
                c[2] += len(b.alerts)
                continue
            objs = ", ".join(f"{k}" + (f" x{v}" if v > 1 else "") for k, v in b.objects.most_common(6)) or "nothing"
            alerts = f" | ALERTS: {'; '.join(b.alerts[:3])}" if b.alerts else ""
            lines.append(f"{d:%m-%d} {h:02d}:00-{h:02d}:59 | {b.frames} frames | {objs}{alerts}")
        older = [f"{d:%Y-%m-%d} (summary) | {c[0]} frames | top: "
                 + ", ".join(k for k, _ in c[1].most_common(5)) + f" | {c[2]} alerts"
                 for d, c in sorted(compressed.items())]
        return older + lines

    def build(self, entities: list[dict], question: Optional[str] = None) -> str:
        """Assemble the prompt context under `max_chars`."""
        budget = self.max_chars
        header = (f"Property: {self.map.name}. Coverage: "
                  f"{self.first_ts:%Y-%m-%d %H:%M} to {self.last_ts:%Y-%m-%d %H:%M}, {self.frames} frames analysed."
                  if self.first_ts else f"Property: {self.map.name}. No frames analysed yet.")
        sections = [
            ("ALERTS", [f"{a.ts:%H:%M} [{a.severity.value}] {a.message}" for a in self.alerts]),
            ("ENTITIES", self.entity_facts(entities, question)),
            ("HOURLY DIGEST", self.hourly_digest()),
            ("RECENT EVENTS", [f"{e.ts:%H:%M:%S} {e.message}" for e in self.recent]),
        ]
        out = [header]
        used = len(header)
        # Give each section a share of the budget; unused share rolls over.
        shares = [0.25, 0.30, 0.25, 0.20]
        carry = 0
        for (title, lines), share in zip(sections, shares):
            allowance = int(budget * share) + carry
            block, size = [f"\n## {title}"], len(title) + 4
            for line in lines:
                if size + len(line) + 1 > allowance:
                    block.append(f"... ({len(lines) - (len(block) - 1)} more)")
                    break
                block.append(line)
                size += len(line) + 1
            carry = max(allowance - size, 0)
            out.extend(block)
            used += size
        return "\n".join(out)[: self.max_chars + 200]

    def snapshot(self) -> dict:
        return {
            "frames": self.frames,
            "first_ts": self.first_ts.isoformat() if self.first_ts else None,
            "last_ts": self.last_ts.isoformat() if self.last_ts else None,
            "alerts": len(self.alerts),
            "hourly_digest": self.hourly_digest(),
            "recent": [e.model_dump(mode="json") for e in self.recent],
        }


def entity_line(e: dict, property_map: PropertyMap) -> str:
    """Compact fact line for one entity dict (see EntityState.to_dict)."""
    zones = ", ".join(property_map.display(z) for z, _ in
                      sorted((e.get("zones") or {}).items(), key=lambda kv: -kv[1])[:3])
    first, last = (e.get("first_seen") or "")[11:16], (e.get("last_seen") or "")[11:16]
    parts = [f"{e['entity_id']} {e['label']}", f"seen {e.get('sightings', 0)}x {first}-{last}"]
    entries = sum((e.get("entries") or {}).values())
    exits = sum((e.get("exits") or {}).values())
    if entries:
        parts.append(f"entered {entries}x")
    if exits:
        parts.append(f"left {exits}x")
    parts.append(f"zones: {zones or 'n/a'}")
    parts.append(f"last: {property_map.display(e.get('last_zone'))} ({e.get('last_action') or 'seen'})")
    return " | ".join(parts)


def _recent_frames():
    from ..indexing import FrameQuery

    return FrameQuery(limit=10_000, newest_first=True)
