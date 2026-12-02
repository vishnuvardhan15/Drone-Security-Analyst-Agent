"""Entity tracker: links detections across frames into persistent entities.

Frames are independent snapshots; security questions are about *entities*
over time ("did the blue F-150 come back?", "how long has that person been
at the gate?"). The tracker provides that memory with a lightweight
attribute-based re-identification:

* Two observations are **compatible** if they have the same category and
  object type and no conflicting attributes (colour, make, model, clothing,
  role). Missing attributes never conflict, so "blue truck" can later be
  refined to "blue Ford F-150".
* How far back we are willing to match depends on how **distinctive** the
  detection is: make/model or colour+clothing match across the whole day,
  a colour alone within 2 hours, and a bare "person" only within the visit
  gap in the same zone.

From the matched entity it derives the context the alert rules need:
* **entries today** - counted on "enter" actions, de-duplicated within 10 min;
* **dwell time** - continuous presence in the same zone (frames no further
  apart than `dwell_gap`), used for loitering;
* **new visit** - first sighting, after an exit, or after `visit_gap`.

In production this would be replaced/augmented by appearance embeddings and
licence-plate OCR; the interface would stay the same.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Optional

from ..models import Detection, ObjectCategory

_PREFIX = {
    ObjectCategory.VEHICLE: "VEH",
    ObjectCategory.PERSON: "PER",
    ObjectCategory.ANIMAL: "ANI",
    ObjectCategory.HAZARD: "HAZ",
    ObjectCategory.OBJECT: "OBJ",
}
ENTRY_DEDUP = timedelta(minutes=10)


@dataclass
class EntityState:
    entity_id: str
    category: ObjectCategory
    object_type: str
    color: Optional[str] = None
    make: Optional[str] = None
    model: Optional[str] = None
    attributes: list[str] = field(default_factory=list)
    count: int = 1
    label: str = ""
    first_seen: Optional[datetime] = None
    last_seen: Optional[datetime] = None
    sightings: int = 0
    visits: int = 0
    entries: Counter = field(default_factory=Counter)  # date -> count
    exits: Counter = field(default_factory=Counter)
    zones_seen: Counter = field(default_factory=Counter)
    current_zone: Optional[str] = None
    zone_since: Optional[datetime] = None
    last_action: Optional[str] = None
    last_entry_ts: Optional[datetime] = None
    exited: bool = False
    frame_ids: list[int] = field(default_factory=list)

    def entries_on(self, day: date) -> int:
        return self.entries.get(day, 0)

    def to_dict(self) -> dict:
        return {
            "entity_id": self.entity_id,
            "label": self.label,
            "category": self.category.value,
            "object_type": self.object_type,
            "color": self.color,
            "make": self.make,
            "model": self.model,
            "attributes": list(self.attributes),
            "count": self.count,
            "first_seen": self.first_seen.isoformat() if self.first_seen else None,
            "last_seen": self.last_seen.isoformat() if self.last_seen else None,
            "sightings": self.sightings,
            "visits": self.visits,
            "entries": {d.isoformat(): n for d, n in self.entries.items()},
            "exits": {d.isoformat(): n for d, n in self.exits.items()},
            "zones": dict(self.zones_seen),
            "last_zone": self.current_zone,
            "last_action": self.last_action,
            "frame_ids": self.frame_ids[-50:],
        }


@dataclass
class TrackUpdate:
    entity: EntityState
    is_new_entity: bool
    is_new_visit: bool
    entry_counted: bool
    exit_counted: bool
    dwell_seconds: float
    entries_today: int


class EntityTracker:
    def __init__(self, visit_gap: timedelta = timedelta(minutes=30), dwell_gap: timedelta = timedelta(minutes=5)):
        self.visit_gap = visit_gap
        self.dwell_gap = dwell_gap
        self.entities: dict[str, EntityState] = {}
        self._by_type: dict[tuple, list[str]] = {}
        self._counters: Counter = Counter()

    # ------------------------------------------------------------- public
    def update(self, det: Detection, ts: datetime, frame_id: Optional[int] = None) -> TrackUpdate:
        entity = self._match(det, ts)
        is_new = entity is None
        if entity is None:
            entity = self._create(det, ts)
        else:
            self._refine(entity, det)

        new_visit = is_new or entity.exited or (ts - entity.last_seen) > self.visit_gap
        if new_visit:
            entity.visits += 1
            entity.exited = False

        # dwell: continuous presence in the same zone
        same_place = (
            not new_visit
            and det.zone == entity.current_zone
            and entity.last_seen is not None
            and (ts - entity.last_seen) <= self.dwell_gap
        )
        if not same_place:
            entity.zone_since = ts
        entity.current_zone = det.zone
        dwell = (ts - entity.zone_since).total_seconds() if entity.zone_since else 0.0

        entry = exit_ = False
        if det.action == "enter" and (entity.last_entry_ts is None or ts - entity.last_entry_ts > ENTRY_DEDUP):
            entity.entries[ts.date()] += 1
            entity.last_entry_ts = ts
            entry = True
        if det.action == "exit":
            entity.exits[ts.date()] += 1
            entity.exited = True
            exit_ = True

        entity.last_seen = ts
        entity.sightings += 1
        entity.last_action = det.action
        if det.zone:
            entity.zones_seen[det.zone] += 1
        if frame_id is not None:
            entity.frame_ids.append(frame_id)
            if len(entity.frame_ids) > 500:
                del entity.frame_ids[:-500]
        det.entity_id = entity.entity_id
        return TrackUpdate(
            entity=entity,
            is_new_entity=is_new,
            is_new_visit=new_visit,
            entry_counted=entry,
            exit_counted=exit_,
            dwell_seconds=dwell,
            entries_today=entity.entries_on(ts.date()),
        )

    def get(self, entity_id: str) -> Optional[EntityState]:
        return self.entities.get(entity_id)

    def all(self) -> list[EntityState]:
        return list(self.entities.values())

    def prune(self, now: datetime, retention: timedelta = timedelta(days=7)) -> int:
        """Forget entities not seen for `retention` (bounded memory for long runs)."""
        stale = [eid for eid, e in self.entities.items() if e.last_seen and now - e.last_seen > retention]
        for eid in stale:
            e = self.entities.pop(eid)
            self._by_type[(e.category, e.object_type)].remove(eid)
        return len(stale)

    # ------------------------------------------------------------ matching
    def _match(self, det: Detection, ts: datetime) -> Optional[EntityState]:
        strength = _distinctiveness(det)
        if strength >= 2:
            window = timedelta(hours=24)
        elif strength == 1:
            window = timedelta(hours=2)
        else:
            window = self.visit_gap
        best, best_key = None, None
        for eid in self._candidates(det):
            e = self.entities[eid]
            if e.last_seen is None or ts - e.last_seen > window or not _compatible(e, det):
                continue
            if strength == 0 and e.current_zone != det.zone and e.category != ObjectCategory.VEHICLE:
                continue  # an anonymous "person" elsewhere is probably someone else
            score = _overlap(e, det)
            key = (score, e.last_seen)
            if best_key is None or key > best_key:
                best, best_key = e, key
        return best

    def _candidates(self, det: Detection) -> list[str]:
        keys = [(det.category, det.object_type)]
        if det.category == ObjectCategory.VEHICLE:
            # a generic "vehicle" can match any vehicle type and vice versa
            keys = [k for k in self._by_type if k[0] == ObjectCategory.VEHICLE
                    and (k[1] == det.object_type or "vehicle" in (k[1], det.object_type))]
        out: list[str] = []
        for k in keys:
            out.extend(self._by_type.get(k, []))
        return out

    def _create(self, det: Detection, ts: datetime) -> EntityState:
        self._counters[det.category] += 1
        eid = f"{_PREFIX[det.category]}-{self._counters[det.category]:03d}"
        e = EntityState(
            entity_id=eid, category=det.category, object_type=det.object_type, color=det.color, make=det.make,
            model=det.model, attributes=list(det.attributes), count=det.count, label=det.label, first_seen=ts,
            last_seen=ts,
        )
        self.entities[eid] = e
        self._by_type.setdefault((det.category, det.object_type), []).append(eid)
        return e

    def _refine(self, e: EntityState, det: Detection) -> None:
        """Fill in attributes the entity did not have yet (blue truck -> blue Ford F-150)."""
        changed = False
        for f in ("color", "make", "model"):
            if getattr(e, f) is None and getattr(det, f) is not None:
                setattr(e, f, getattr(det, f))
                changed = True
        for a in det.attributes:
            if a not in e.attributes:
                e.attributes.append(a)
                changed = True
        if e.object_type == "vehicle" and det.object_type != "vehicle":
            old_key = (e.category, e.object_type)
            self._by_type[old_key].remove(e.entity_id)
            e.object_type = det.object_type
            self._by_type.setdefault((e.category, e.object_type), []).append(e.entity_id)
            changed = True
        if changed:
            e.label = Detection(
                object_type=e.object_type, category=e.category, color=e.color, make=e.make, model=e.model,
                attributes=e.attributes, count=e.count,
            ).label


def _distinctiveness(det: Detection) -> int:
    score = 0
    if det.make or det.model:
        score += 2
    if det.color:
        score += 1
    if det.category == ObjectCategory.PERSON:
        if any(" " in a for a in det.attributes):  # clothing such as "dark hoodie"
            score += 2
        elif det.attributes:  # role only, e.g. "guard"
            score += 1
    return score


def _compatible(e: EntityState, det: Detection) -> bool:
    if e.category != det.category:
        return False
    if (e.count > 1) != (det.count > 1):
        return False
    for f in ("color", "make", "model"):
        a, b = getattr(e, f), getattr(det, f)
        if a and b and a.lower() != b.lower():
            return False
    if det.category != ObjectCategory.PERSON:
        return True  # vehicle cues such as "headlights off" change between frames
    e_attrs, d_attrs = set(e.attributes), set(det.attributes)
    # Two described people must share at least one attribute (clothing or role):
    # "guard" and "man in grey jacket" are treated as different people.
    if e_attrs and d_attrs and not (e_attrs & d_attrs):
        return False
    # An anonymous "person" is not glued onto a described one and vice versa.
    if bool(e_attrs) != bool(d_attrs):
        return False
    return True


def _overlap(e: EntityState, det: Detection) -> int:
    score = sum(1 for f in ("color", "make", "model") if getattr(e, f) and getattr(e, f) == getattr(det, f))
    score += len(set(e.attributes) & set(det.attributes))
    if e.current_zone == det.zone:
        score += 1
    return score
