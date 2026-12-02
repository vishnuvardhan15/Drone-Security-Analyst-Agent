"""Rule evaluation engine with per-entity cooldown (alert de-duplication)."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional

from ..models import Alert, Detection, ObjectCategory, Severity, Telemetry
from ..property import PropertyMap
from ..tracking import TrackUpdate
from .rules import Condition, Rule


@dataclass
class Observation:
    """Everything a detection rule can look at."""

    detection: Detection
    update: TrackUpdate
    ts: datetime
    frame_id: Optional[int] = None


def format_duration(seconds: float) -> str:
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds}s"
    m, s = divmod(seconds, 60)
    if m < 60:
        return f"{m}m {s:02d}s" if s else f"{m} min"
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m"


class AlertEngine:
    def __init__(self, rules: list[Rule], property_map: PropertyMap):
        self.rules = [r for r in rules if r.enabled]
        self.map = property_map
        self._last_fired: dict[tuple[str, str], datetime] = {}
        self._ids = itertools.count(1)

    # ------------------------------------------------------------ public
    def evaluate_detection(self, obs: Observation) -> list[Alert]:
        alerts = []
        for rule in self.rules:
            if rule.scope != "detection":
                continue
            if not self._matches(rule.when, obs):
                continue
            if rule.any_of and not any(self._matches(c, obs) for c in rule.any_of):
                continue
            alert = self._fire(rule, obs.ts, obs.detection.entity_id or "anon", self._context(obs),
                               zone=obs.detection.zone, frame_id=obs.frame_id, entity_id=obs.detection.entity_id)
            if alert:
                alerts.append(alert)
        return alerts

    def evaluate_telemetry(self, t: Telemetry, frame_id: Optional[int] = None) -> list[Alert]:
        alerts = []
        for rule in self.rules:
            if rule.scope != "telemetry":
                continue
            hit = False
            if rule.battery_below is not None and t.battery_pct < rule.battery_below:
                hit = True
            if rule.altitude_above is not None:
                limit = self.map.max_altitude_m if rule.altitude_above == "max" else float(rule.altitude_above)
                if t.altitude_m > limit:
                    hit = True
            if rule.outside_geofence and t.inside_geofence is False:
                hit = True
            if not hit:
                continue
            ctx = {
                "time": t.ts.strftime("%H:%M"),
                "battery": f"{t.battery_pct:.0f}",
                "altitude": f"{t.altitude_m:.0f}",
                "zone": self.map.display(t.zone),
            }
            alert = self._fire(rule, t.ts, "drone", ctx, zone=t.zone, frame_id=frame_id,
                               evidence={"lat": t.lat, "lon": t.lon, "altitude_m": t.altitude_m,
                                         "battery_pct": t.battery_pct, "mode": t.mode.value})
            if alert:
                alerts.append(alert)
        return alerts

    def reset(self) -> None:
        self._last_fired.clear()

    # ----------------------------------------------------------- helpers
    def _matches(self, c: Condition, obs: Observation) -> bool:
        d, u = obs.detection, obs.update
        if c.categories and d.category not in c.categories:
            return False
        if c.object_types and d.object_type not in c.object_types:
            return False
        if c.zones and d.zone not in c.zones:
            return False
        if c.restricted_zone is not None:
            restricted = bool(d.zone and d.zone in self.map.zones and self.map.zones[d.zone].restricted)
            if restricted != c.restricted_zone:
                return False
        if c.actions and d.action not in c.actions:
            return False
        if c.colors and d.color not in c.colors:
            return False
        if c.time_window and not c.time_window.contains(obs.ts.time()):
            return False
        if c.min_dwell_seconds is not None and u.dwell_seconds < c.min_dwell_seconds:
            return False
        if c.min_entries_today is not None and u.entries_today < c.min_entries_today:
            return False
        if c.entry_event is not None and u.entry_counted != c.entry_event:
            return False
        if c.unknown_vehicle is not None:
            if d.category != ObjectCategory.VEHICLE:
                return False
            e = u.entity
            known = self.map.is_known_vehicle(e.color, (e.make or "").lower() or None, (e.model or "").lower() or None)
            if known == c.unknown_vehicle:
                return False
        if c.min_count is not None and d.count < c.min_count:
            return False
        if c.new_entity is not None and u.is_new_entity != c.new_entity:
            return False
        return True

    def _context(self, obs: Observation) -> dict:
        d, u = obs.detection, obs.update
        return {
            "label": u.entity.label or d.label,
            "zone": self.map.display(d.zone),
            "time": obs.ts.strftime("%H:%M"),
            "dwell": format_duration(u.dwell_seconds),
            "entries": u.entries_today,
            "object": d.object_type,
            "action": d.action or "present",
            "count": d.count,
        }

    def _fire(self, rule: Rule, ts: datetime, key: str, ctx: dict, *, zone=None, frame_id=None, entity_id=None,
              evidence: Optional[dict] = None) -> Optional[Alert]:
        last = self._last_fired.get((rule.id, key))
        if last is not None and ts - last < timedelta(minutes=rule.cooldown_minutes) and ts >= last:
            return None  # de-duplicate: same rule + same entity within cooldown
        self._last_fired[(rule.id, key)] = ts
        try:
            message = rule.message.format_map(_SafeDict(ctx))
        except (ValueError, IndexError):
            message = rule.message
        ev = dict(evidence or {})
        ev.update({k: v for k, v in ctx.items() if k in ("dwell", "entries", "action", "count")})
        if rule.recommendation:
            ev["recommendation"] = rule.recommendation
        return Alert(
            alert_id=f"ALR-{next(self._ids):05d}",
            ts=ts,
            rule_id=rule.id,
            severity=rule.severity,
            message=message[:1].upper() + message[1:],
            zone=zone,
            frame_id=frame_id,
            entity_id=entity_id,
            evidence=ev,
        )


class _SafeDict(dict):
    def __missing__(self, key):  # unknown placeholders stay visible instead of crashing
        return "{" + key + "}"


def severity_at_least(alerts: list[Alert], minimum: Severity | str) -> list[Alert]:
    m = Severity.parse(minimum)
    return [a for a in alerts if a.severity.rank >= m.rank]
