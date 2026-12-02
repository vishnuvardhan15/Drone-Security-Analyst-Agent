"""Core data models shared by every layer of the pipeline.

All models are Pydantic v2 models so that data coming from files, the REST API
or an LLM is validated at the boundary, and so every object can be serialised
to JSON for logs, the SQLite index and the dashboard.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator


class Severity(str, Enum):
    """Alert severity. Ordered from least to most urgent."""

    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        return _SEVERITY_ORDER.index(self)

    @classmethod
    def parse(cls, value: str | Severity) -> Severity:
        if isinstance(value, Severity):
            return value
        return cls(str(value).strip().lower())


_SEVERITY_ORDER = [Severity.INFO, Severity.LOW, Severity.MEDIUM, Severity.HIGH, Severity.CRITICAL]


class DroneMode(str, Enum):
    DOCKED = "docked"
    PATROL = "patrol"
    HOVER = "hover"
    RETURNING = "returning"


class ObjectCategory(str, Enum):
    VEHICLE = "vehicle"
    PERSON = "person"
    ANIMAL = "animal"
    HAZARD = "hazard"  # fire, smoke, flooding ... -> safety alerts
    OBJECT = "object"  # package, ladder, bag ...


# --------------------------------------------------------------------------- #
# Raw inputs
# --------------------------------------------------------------------------- #
class Telemetry(BaseModel):
    """A single drone telemetry sample."""

    ts: datetime
    lat: float
    lon: float
    altitude_m: float = Field(ge=-50, le=1000)
    heading_deg: float = 0.0
    speed_mps: float = 0.0
    battery_pct: float = Field(ge=0, le=100)
    mode: DroneMode = DroneMode.PATROL
    zone: Optional[str] = None  # resolved by the pipeline from lat/lon
    inside_geofence: Optional[bool] = None  # resolved by the pipeline


class Frame(BaseModel):
    """A video frame. In simulation the frame *is* its text description;
    with a real camera the description is produced by a VLM captioner."""

    frame_id: int
    ts: datetime
    description: str
    zone_hint: Optional[str] = None  # e.g. "Location: Gate" from the simulated feed
    source: str = "simulated"
    image_path: Optional[str] = None

    @field_validator("description")
    @classmethod
    def _strip(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("frame description must not be empty")
        if len(v) > 2000:
            raise ValueError("frame description too long (max 2000 chars)")
        return v


class SensorPacket(BaseModel):
    """What the drone sends per analysed frame: the frame plus the telemetry
    sample closest to it in time."""

    frame: Frame
    telemetry: Telemetry


# --------------------------------------------------------------------------- #
# Perception output
# --------------------------------------------------------------------------- #
class Detection(BaseModel):
    """One object/activity recognised in a frame."""

    object_type: str  # canonical noun, e.g. "truck", "person", "smoke"
    category: ObjectCategory
    color: Optional[str] = None
    make: Optional[str] = None
    model: Optional[str] = None
    attributes: list[str] = Field(default_factory=list)  # e.g. ["dark hoodie"], ["courier"]
    action: Optional[str] = None  # canonical verb, e.g. "enter", "loiter", "climb"
    zone: Optional[str] = None
    count: int = Field(default=1, ge=1)
    confidence: float = Field(default=0.9, ge=0, le=1)
    entity_id: Optional[str] = None  # filled by the tracker

    @property
    def label(self) -> str:
        """Human readable label, e.g. 'Blue Ford F-150' or 'Person in dark hoodie'."""
        if self.category == ObjectCategory.VEHICLE:
            parts = [p for p in (self.color, self.make, self.model) if p]
            if self.make or self.model:
                text = " ".join(parts)
                if not self.model:
                    text += f" {self.object_type}"
            else:
                text = " ".join(parts + [self.object_type])
            return _capitalise(text)
        noun = self.object_type
        if self.count > 1:
            noun = _plural(noun)
            noun = f"{self.count} {noun}"
        elif self.color and self.category != ObjectCategory.PERSON:
            noun = f"{self.color} {noun}"
        text = noun
        clothing = [a for a in self.attributes if " " in a]
        roles = [a for a in self.attributes if " " not in a]
        if roles and self.category == ObjectCategory.PERSON:
            text = f"{text} ({', '.join(roles)})"
        if clothing:
            text = f"{text} in {' and '.join(clothing)}"
        return _capitalise(text)


def _capitalise(text: str) -> str:
    return text[:1].upper() + text[1:] if text else text


def _plural(noun: str) -> str:
    irregular = {"person": "people", "man": "men", "woman": "women", "child": "children", "deer": "deer"}
    if noun in irregular:
        return irregular[noun]
    if noun.endswith(("s", "x", "ch", "sh")):
        return noun + "es"
    return noun + "s"


# --------------------------------------------------------------------------- #
# Pipeline outputs
# --------------------------------------------------------------------------- #
class LogEvent(BaseModel):
    """A contextual log line, e.g. 'Blue Ford F-150 spotted at Garage, 12:00.'"""

    ts: datetime
    kind: str  # detection | entry | exit | telemetry | system
    message: str
    frame_id: Optional[int] = None
    entity_id: Optional[str] = None
    zone: Optional[str] = None
    object_type: Optional[str] = None


class Alert(BaseModel):
    alert_id: str
    ts: datetime
    rule_id: str
    severity: Severity
    message: str
    zone: Optional[str] = None
    frame_id: Optional[int] = None
    entity_id: Optional[str] = None
    evidence: dict[str, Any] = Field(default_factory=dict)


class PipelineResult(BaseModel):
    """Everything produced while processing one sensor packet."""

    frame: Frame
    telemetry: Telemetry
    detections: list[Detection] = Field(default_factory=list)
    logs: list[LogEvent] = Field(default_factory=list)
    alerts: list[Alert] = Field(default_factory=list)
    latency_ms: float = 0.0
