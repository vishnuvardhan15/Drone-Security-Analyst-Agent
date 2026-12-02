"""Scenario loading and telemetry simulation.

A *scenario* is a timeline of text-described video frames, e.g.

    {"time": "07:45:10", "zone": "main_gate",
     "description": "Blue Ford F150 pickup truck entering through main gate"}

Two input formats are supported:

* JSON  (data/scenarios/*.json) - the rich format used by the demo.
* TXT   one frame per line, in the style used by the assignment brief:
        ``Frame 1: Blue truck at gate | Time: 00:01, Location: Gate``

`TelemetrySimulator` turns each frame into a realistic telemetry sample:
GPS position over the zone (with jitter), altitude, heading, speed, battery
drain while flying and recharge while docked between patrols. Any telemetry
field can be overridden per frame to script anomalies (low battery,
geofence breach, altitude violation).
"""

from __future__ import annotations

import json
import math
import random
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Optional

from ..models import DroneMode, Frame, SensorPacket, Telemetry
from ..property import GROUNDS, OUTSIDE, PropertyMap


@dataclass
class ScenarioFrame:
    ts: datetime
    description: str
    zone: Optional[str] = None
    telemetry: dict[str, Any] = field(default_factory=dict)


@dataclass
class Scenario:
    name: str
    day: date
    frames: list[ScenarioFrame]
    description: str = ""

    def __len__(self) -> int:
        return len(self.frames)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def parse_clock(value: str, day: date) -> datetime:
    """Parse '7:45', '07:45:10' or a full ISO datetime."""
    value = value.strip()
    if "T" in value or len(value) > 8 and "-" in value:
        return datetime.fromisoformat(value)
    parts = [int(p) for p in value.split(":")]
    if len(parts) == 2:
        parts.append(0)
    if len(parts) != 3:
        raise ValueError(f"Invalid time: {value!r}")
    return datetime.combine(day, time(parts[0], parts[1], parts[2]))


def load_scenario(path: str | Path, day: Optional[date] = None) -> Scenario:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Scenario file not found: {path}")
    if path.suffix.lower() == ".json":
        return scenario_from_dict(json.loads(path.read_text(encoding="utf-8")), day=day)
    if path.suffix.lower() in (".txt", ".log"):
        return scenario_from_text(path.read_text(encoding="utf-8"), name=path.stem, day=day)
    raise ValueError(f"Unsupported scenario format: {path.suffix} (use .json or .txt)")


def scenario_from_dict(data: dict, day: Optional[date] = None) -> Scenario:
    if "frames" not in data or not isinstance(data["frames"], list):
        raise ValueError("Scenario JSON must contain a 'frames' list")
    scenario_day = day or date.fromisoformat(data.get("date", date.today().isoformat()))
    frames: list[ScenarioFrame] = []
    for i, raw in enumerate(data["frames"]):
        try:
            frames.append(
                ScenarioFrame(
                    ts=parse_clock(str(raw["time"]), scenario_day),
                    description=str(raw["description"]),
                    zone=raw.get("zone"),
                    telemetry=dict(raw.get("telemetry") or {}),
                )
            )
        except (KeyError, ValueError) as exc:
            raise ValueError(f"Invalid frame #{i + 1} in scenario: {exc}") from exc
    frames.sort(key=lambda f: f.ts)
    return Scenario(
        name=data.get("name", "scenario"),
        day=scenario_day,
        frames=frames,
        description=data.get("description", ""),
    )


_TXT_LINE = re.compile(
    r"^\s*Frame\s*(?P<num>\d+)\s*:\s*(?P<desc>.+?)\s*\|\s*Time\s*:\s*(?P<time>[\d:]+)"
    r"(?:\s*,\s*Location\s*:\s*(?P<loc>.+?))?\s*$",
    re.I,
)


def scenario_from_text(text: str, name: str = "text_scenario", day: Optional[date] = None) -> Scenario:
    """Parse the assignment-style plain-text feed."""
    scenario_day = day or date.today()
    frames: list[ScenarioFrame] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        m = _TXT_LINE.match(line)
        if not m:
            raise ValueError(
                f"Line {lineno}: expected 'Frame N: <description> | Time: HH:MM[:SS], Location: <zone>'"
            )
        frames.append(
            ScenarioFrame(
                ts=parse_clock(m.group("time"), scenario_day),
                description=m.group("desc"),
                zone=(m.group("loc") or None),
            )
        )
    frames.sort(key=lambda f: f.ts)
    return Scenario(name=name, day=scenario_day, frames=frames)


# --------------------------------------------------------------------------- #
# Telemetry simulation
# --------------------------------------------------------------------------- #
class TelemetrySimulator:
    """Generates plausible telemetry for each frame of a scenario."""

    PATROL_ALTITUDE_M = 35.0
    DRAIN_PCT_PER_MIN = 1.2  # while flying
    CHARGE_PCT_PER_MIN = 2.5  # while docked
    DOCK_GAP = timedelta(minutes=10)  # longer gaps mean the drone was docked

    def __init__(self, property_map: PropertyMap, seed: int = 7):
        self.map = property_map
        self.rng = random.Random(seed)
        self.battery = 100.0
        self._last_ts: Optional[datetime] = None
        self._last_xy: Optional[tuple[float, float]] = None

    def next(self, sf: ScenarioFrame) -> Telemetry:
        zone_id = self.map.normalise_zone(sf.zone) if sf.zone else None
        x, y = self._position_for(zone_id)
        overrides = sf.telemetry
        if "offset_m" in overrides:  # scripted drift, e.g. out of the geofence
            dx, dy = overrides["offset_m"]
            x, y = x + float(dx), y + float(dy)

        # battery model: drain while flying, recharge while docked between patrols
        if self._last_ts is not None:
            gap = sf.ts - self._last_ts
            minutes = max(gap.total_seconds() / 60.0, 0.0)
            if gap > self.DOCK_GAP:
                self.battery = min(100.0, self.battery + self.CHARGE_PCT_PER_MIN * minutes)
            else:
                self.battery = max(5.0, self.battery - self.DRAIN_PCT_PER_MIN * minutes - 0.1)
        if "battery_pct" in overrides:
            self.battery = float(overrides["battery_pct"])

        heading, speed = 0.0, 0.0
        if self._last_xy is not None and self._last_ts is not None:
            dx, dy = x - self._last_xy[0], y - self._last_xy[1]
            secs = max((sf.ts - self._last_ts).total_seconds(), 1.0)
            heading = (math.degrees(math.atan2(dx, dy)) + 360) % 360
            speed = min(math.hypot(dx, dy) / secs, 15.0)

        lat, lon = self.map.to_latlon(x, y)
        telemetry = Telemetry(
            ts=sf.ts,
            lat=float(overrides.get("lat", lat)),
            lon=float(overrides.get("lon", lon)),
            altitude_m=float(overrides.get("altitude_m", self.PATROL_ALTITUDE_M + self.rng.uniform(-4, 4))),
            heading_deg=round(heading, 1),
            speed_mps=round(speed, 2),
            battery_pct=round(self.battery, 1),
            mode=DroneMode(overrides.get("mode", DroneMode.PATROL.value)),
        )
        self._last_ts, self._last_xy = sf.ts, (x, y)
        return telemetry

    def _position_for(self, zone_id: Optional[str]) -> tuple[float, float]:
        if zone_id and zone_id in self.map.zones:
            z = self.map.zones[zone_id]
            cx, cy = z.center
            if zone_id == "perimeter_fence":
                jitter = 2.0  # stay inside the perimeter band
            else:
                jitter = min(z.radius_m * 0.4, 6.0)
            return cx + self.rng.uniform(-jitter, jitter), cy + self.rng.uniform(-jitter, jitter)
        return self.rng.uniform(-10, 10), self.rng.uniform(-10, 10)


def build_packets(scenario: Scenario, property_map: PropertyMap, seed: int = 7) -> list[SensorPacket]:
    """Convert a scenario into the (frame, telemetry) stream the pipeline consumes."""
    sim = TelemetrySimulator(property_map, seed=seed)
    packets: list[SensorPacket] = []
    for i, sf in enumerate(scenario.frames, start=1):
        telemetry = sim.next(sf)
        zone_id = property_map.normalise_zone(sf.zone) if sf.zone else None
        packets.append(
            SensorPacket(
                frame=Frame(
                    frame_id=i,
                    ts=sf.ts,
                    description=sf.description,
                    zone_hint=property_map.display(zone_id) if zone_id else None,
                ),
                telemetry=telemetry,
            )
        )
    return packets


def iter_packets(scenarios: Iterable[Scenario], property_map: PropertyMap) -> Iterable[SensorPacket]:
    for sc in scenarios:
        yield from build_packets(sc, property_map)


__all__ = [
    "Scenario",
    "ScenarioFrame",
    "TelemetrySimulator",
    "build_packets",
    "load_scenario",
    "scenario_from_dict",
    "scenario_from_text",
    "parse_clock",
    "GROUNDS",
    "OUTSIDE",
]
