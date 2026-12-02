"""Property map: zones, geofence and coordinate conversion.

The drone reports GPS lat/lon. Security reasoning needs *named zones*
("Main Gate", "Warehouse"), so this module converts GPS -> local metres ->
zone using simple geometry (circle zones + a perimeter band inside the
boundary polygon). An equirectangular projection is accurate to centimetres
over a property-sized area, so no GIS dependency is needed.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

EARTH_RADIUS_M = 6_371_000.0
GROUNDS = "grounds"  # inside the property but not in a named zone
OUTSIDE = "outside_property"


@dataclass
class Zone:
    zone_id: str
    display: str
    center: tuple[float, float]
    radius_m: float
    aliases: list[str] = field(default_factory=list)
    restricted: bool = False
    entry_point: bool = False


@dataclass
class KnownVehicle:
    color: Optional[str]
    make: Optional[str]
    model: Optional[str]
    owner: str = ""


class PropertyMap:
    def __init__(self, config: dict):
        self.name: str = config.get("name", "Property")
        origin = config.get("origin", {"lat": 0.0, "lon": 0.0})
        self.origin_lat = float(origin["lat"])
        self.origin_lon = float(origin["lon"])
        self.max_altitude_m = float(config.get("max_altitude_m", 120))
        self.geofence: list[tuple[float, float]] = [tuple(map(float, p)) for p in config.get("geofence", [])]
        self.perimeter_band_m = float(config.get("perimeter_band_m", 10))
        self.zones: dict[str, Zone] = {}
        for zone_id, z in (config.get("zones") or {}).items():
            self.zones[zone_id] = Zone(
                zone_id=zone_id,
                display=z.get("display", zone_id.replace("_", " ").title()),
                center=tuple(map(float, z.get("center", (0, 0)))),
                radius_m=float(z.get("radius_m", 0)),
                aliases=[a.lower() for a in z.get("aliases", [])],
                restricted=bool(z.get("restricted", False)),
                entry_point=bool(z.get("entry_point", False)),
            )
        self.known_vehicles = [
            KnownVehicle(
                color=(v.get("color") or None),
                make=(v.get("make") or None),
                model=(v.get("model") or None),
                owner=v.get("owner", ""),
            )
            for v in config.get("known_vehicles", [])
        ]
        # Alias regex, longest alias first so "loading dock" wins over "dock".
        pairs = sorted(
            ((alias, zid) for zid, z in self.zones.items() for alias in z.aliases + [zid.replace("_", " ")]),
            key=lambda p: -len(p[0]),
        )
        self._alias_to_zone = {a: z for a, z in pairs}
        self._alias_re = re.compile(r"\b(" + "|".join(re.escape(a) for a, _ in pairs) + r")\b", re.I) if pairs else None

    # ------------------------------------------------------------------ io
    @classmethod
    def load(cls, path: str | Path) -> PropertyMap:
        with open(path, encoding="utf-8") as fh:
            return cls(yaml.safe_load(fh) or {})

    # ------------------------------------------------------- coordinates
    def to_local(self, lat: float, lon: float) -> tuple[float, float]:
        x = math.radians(lon - self.origin_lon) * EARTH_RADIUS_M * math.cos(math.radians(self.origin_lat))
        y = math.radians(lat - self.origin_lat) * EARTH_RADIUS_M
        return x, y

    def to_latlon(self, x: float, y: float) -> tuple[float, float]:
        lat = self.origin_lat + math.degrees(y / EARTH_RADIUS_M)
        lon = self.origin_lon + math.degrees(x / (EARTH_RADIUS_M * math.cos(math.radians(self.origin_lat))))
        return lat, lon

    def zone_center_latlon(self, zone_id: str) -> tuple[float, float]:
        zone = self.zones[zone_id]
        return self.to_latlon(*zone.center)

    # ------------------------------------------------------------ geometry
    def inside_geofence(self, lat: float, lon: float) -> bool:
        if not self.geofence:
            return True
        return _point_in_polygon(self.to_local(lat, lon), self.geofence)

    def resolve_zone(self, lat: float, lon: float) -> str:
        """Return the zone id the drone is currently over."""
        x, y = self.to_local(lat, lon)
        if self.geofence and not _point_in_polygon((x, y), self.geofence):
            return OUTSIDE
        best, best_d = None, float("inf")
        for z in self.zones.values():
            if z.radius_m <= 0:
                continue
            d = math.dist((x, y), z.center)
            if d <= z.radius_m and d < best_d:
                best, best_d = z.zone_id, d
        if best:
            return best
        if self.geofence and "perimeter_fence" in self.zones:
            if _distance_to_polygon_edge((x, y), self.geofence) <= self.perimeter_band_m:
                return "perimeter_fence"
        return GROUNDS

    # --------------------------------------------------------------- text
    def find_zones_in_text(self, text: str) -> list[str]:
        """Zone ids mentioned in free text, in order of appearance."""
        if not self._alias_re:
            return []
        found: list[str] = []
        for m in self._alias_re.finditer(text):
            zid = self._alias_to_zone[m.group(1).lower()]
            if zid not in found:
                found.append(zid)
        return found

    def mask_zones(self, text: str) -> str:
        """Blank out zone names (same length) so they are not parsed as other words."""
        if not self._alias_re:
            return text
        return self._alias_re.sub(lambda m: " " * len(m.group(0)), text)

    def normalise_zone(self, value: Optional[str]) -> Optional[str]:
        """Map 'Gate', 'main gate', 'MAIN_GATE' ... to a zone id."""
        if not value:
            return None
        v = value.strip().lower()
        if v in self.zones or v in (GROUNDS, OUTSIDE):
            return v
        v2 = v.replace("_", " ")
        if v2 in self._alias_to_zone:
            return self._alias_to_zone[v2]
        hits = self.find_zones_in_text(v2)
        return hits[0] if hits else None

    def display(self, zone_id: Optional[str]) -> str:
        if not zone_id:
            return "Unknown location"
        if zone_id in self.zones:
            return self.zones[zone_id].display
        return zone_id.replace("_", " ").title()

    def is_known_vehicle(self, color: Optional[str], make: Optional[str], model: Optional[str]) -> bool:
        for kv in self.known_vehicles:
            if kv.model and model and kv.model == model and (not kv.color or not color or kv.color == color):
                return True
        return False


def _point_in_polygon(pt: tuple[float, float], poly: list[tuple[float, float]]) -> bool:
    """Ray-casting point-in-polygon test."""
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            x_cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_cross:
                inside = not inside
    return inside


def _distance_to_polygon_edge(pt: tuple[float, float], poly: list[tuple[float, float]]) -> float:
    px, py = pt
    best = float("inf")
    for i in range(len(poly)):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % len(poly)]
        dx, dy = x2 - x1, y2 - y1
        seg = dx * dx + dy * dy
        t = 0.0 if seg == 0 else max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / seg))
        best = min(best, math.dist((px, py), (x1 + t * dx, y1 + t * dy)))
    return best
