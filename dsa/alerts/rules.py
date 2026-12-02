"""Declarative alert rules.

Rules live in `config/alert_rules.yaml` so security staff can tune them
without touching code. A rule has:

* `scope`  - `detection` (evaluated for every tracked detection) or
  `telemetry` (evaluated for every telemetry sample);
* `when`   - conditions that must ALL hold;
* `any_of` - optional list of condition blocks of which AT LEAST ONE must
  hold (e.g. "explicitly loitering" OR "dwell >= 60 s");
* `message` - a template rendered with the observation context;
* `severity`, `cooldown_minutes` and an optional `recommendation`.
"""

from __future__ import annotations

from datetime import time
from pathlib import Path
from typing import Literal, Optional, Union

import yaml
from pydantic import BaseModel, Field, field_serializer, field_validator, model_validator

from ..models import ObjectCategory, Severity


class TimeWindow(BaseModel):
    """Time-of-day window; may wrap midnight (22:00 -> 05:00)."""

    start: time
    end: time

    @field_validator("start", "end", mode="before")
    @classmethod
    def _parse(cls, v):
        if isinstance(v, str):
            parts = [int(p) for p in v.strip().split(":")]
            return time(parts[0] % 24, parts[1] if len(parts) > 1 else 0)
        if isinstance(v, int):  # YAML 1.1 parses unquoted 22:00 / 06:00:00 as sexagesimal ints
            if v < 24 * 60:
                return time(v // 60, v % 60)  # HH:MM -> minutes
            return time((v // 3600) % 24, (v // 60) % 60)  # HH:MM:SS -> seconds
        return v

    @field_serializer("start", "end")
    def _dump(self, v: time) -> str:
        return v.strftime("%H:%M")

    def contains(self, t: time) -> bool:
        if self.start <= self.end:
            return self.start <= t < self.end
        return t >= self.start or t < self.end

    def __str__(self) -> str:
        return f"{self.start:%H:%M}-{self.end:%H:%M}"


class Condition(BaseModel):
    categories: Optional[list[ObjectCategory]] = None
    object_types: Optional[list[str]] = None
    zones: Optional[list[str]] = None
    restricted_zone: Optional[bool] = None
    actions: Optional[list[str]] = None
    colors: Optional[list[str]] = None
    time_window: Optional[TimeWindow] = None
    min_dwell_seconds: Optional[float] = Field(default=None, ge=0)
    min_entries_today: Optional[int] = Field(default=None, ge=1)
    entry_event: Optional[bool] = None  # true only on the frame where an entry was counted
    unknown_vehicle: Optional[bool] = None  # true -> vehicle not in property.known_vehicles
    min_count: Optional[int] = Field(default=None, ge=1)
    new_entity: Optional[bool] = None

    model_config = {"extra": "forbid"}


class Rule(BaseModel):
    id: str = Field(pattern=r"^[a-z0-9_]+$")
    description: str = ""
    severity: Severity = Severity.MEDIUM
    scope: Literal["detection", "telemetry"] = "detection"
    enabled: bool = True
    when: Condition = Field(default_factory=Condition)
    any_of: list[Condition] = Field(default_factory=list)
    # telemetry conditions
    battery_below: Optional[float] = Field(default=None, ge=0, le=100)
    altitude_above: Optional[Union[float, Literal["max"]]] = None
    outside_geofence: Optional[bool] = None
    message: str
    cooldown_minutes: float = Field(default=10, ge=0)
    recommendation: Optional[str] = None

    model_config = {"extra": "forbid"}

    @field_validator("severity", mode="before")
    @classmethod
    def _sev(cls, v):
        return Severity.parse(v)

    @model_validator(mode="after")
    def _check_scope(self):
        telemetry_fields = (self.battery_below, self.altitude_above, self.outside_geofence)
        if self.scope == "telemetry" and all(f is None for f in telemetry_fields):
            raise ValueError(f"telemetry rule '{self.id}' needs battery_below, altitude_above or outside_geofence")
        if self.scope == "detection" and any(f is not None for f in telemetry_fields):
            raise ValueError(f"detection rule '{self.id}' cannot use telemetry conditions")
        return self


class RuleSet(BaseModel):
    rules: list[Rule]

    @model_validator(mode="after")
    def _unique(self):
        ids = [r.id for r in self.rules]
        dupes = {i for i in ids if ids.count(i) > 1}
        if dupes:
            raise ValueError(f"duplicate rule ids: {sorted(dupes)}")
        return self


def load_rules(path: str | Path) -> list[Rule]:
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return RuleSet.model_validate(data).rules


def rules_to_yaml(rules: list[Rule]) -> str:
    payload = {"rules": [r.model_dump(mode="json", exclude_none=True, exclude_defaults=False) for r in rules]}
    return yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
