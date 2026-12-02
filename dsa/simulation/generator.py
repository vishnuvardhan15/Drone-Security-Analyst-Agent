"""Random scenario generator used for scalability tests and extra demo data.

It produces realistic patrol timelines: the drone leaves the dock several
times a day, sweeps a few zones and describes what it sees. Descriptions
are built from templates mixing routine scenes (no activity, parked
resident cars, staff) with occasional incidents (loitering, fence climbing,
smoke, unknown vehicles at night). Output is deterministic for a given seed.
"""

from __future__ import annotations

import random
from datetime import date, datetime, time, timedelta
from typing import Optional

from .scenario import Scenario, ScenarioFrame

ZONES = ["main_gate", "driveway", "parking_lot", "garage", "warehouse", "backyard", "perimeter_fence"]
ZONE_TEXT = {
    "main_gate": "main gate",
    "driveway": "driveway",
    "parking_lot": "parking lot",
    "garage": "garage",
    "warehouse": "warehouse",
    "backyard": "backyard",
    "perimeter_fence": "perimeter fence",
}
COLORS = ["red", "blue", "black", "white", "silver", "grey", "green"]
VEHICLES = [
    ("Ford", "F150"),
    ("Toyota", "Camry"),
    ("Honda", "Civic"),
    ("Mahindra", "Scorpio"),
    ("Tesla", "Model 3"),
    ("Hyundai", "Creta"),
    (None, "van"),
    (None, "motorcycle"),
    (None, "SUV"),
]
CLOTHES = ["red jacket", "dark hoodie", "blue shirt", "black jacket", "yellow vest", "white t-shirt"]

ROUTINE = [
    "{Zone} clear, no activity",
    "No activity at the {zone}",
    "White Toyota Innova parked in parking lot",
    "Security guard walking near the {zone}",
    "Dog running in the backyard",
    "Cat walking along the {zone}",
    "Two workers carrying boxes at the warehouse",
]
DAY_EVENTS = [
    "{color} {vehicle} entering through main gate",
    "{color} {vehicle} parked at the {zone}",
    "{color} {vehicle} leaving through main gate",
    "Courier in yellow vest carrying a package at the {zone}",
    "Person in {clothes} walking across the {zone}",
    "Gardener trimming hedges in the backyard",
]
NIGHT_INCIDENTS = [
    "Person in {clothes} standing near the {zone}",
    "Person in {clothes} loitering at the {zone}",
    "Person in {clothes} climbing over the perimeter fence",
    "{color} {vehicle} with headlights off parked near the perimeter fence",
    "Person in {clothes} trying the door handle at the warehouse",
    "Smoke rising from the warehouse roof",
]


def _vehicle_text(rng: random.Random) -> str:
    make, model = rng.choice(VEHICLES)
    return f"{make} {model}" if make else model


def generate_scenario(
    n_frames: int = 500,
    days: int = 1,
    start: Optional[date] = None,
    seed: int = 42,
    incident_rate: float = 0.08,
) -> Scenario:
    """Generate `n_frames` frames spread over `days` days of patrols."""
    if n_frames <= 0:
        raise ValueError("n_frames must be positive")
    if days <= 0:
        raise ValueError("days must be positive")
    rng = random.Random(seed)
    start_day = start or date.today()
    frames_per_day = max(1, n_frames // days)
    frames: list[ScenarioFrame] = []

    for d in range(days):
        day = start_day + timedelta(days=d)
        remaining = n_frames - len(frames) if d == days - 1 else frames_per_day
        # Spread the day's frames over patrol flights of ~8 frames, 20 s apart.
        n_patrols = max(1, remaining // 8)
        patrol_starts = sorted(rng.sample(range(0, 24 * 60 - 10), k=min(n_patrols, 24 * 60 - 10)))
        produced = 0
        for p_idx, minute in enumerate(patrol_starts):
            ts = datetime.combine(day, time()) + timedelta(minutes=minute)
            per_patrol = 8 if p_idx < len(patrol_starts) - 1 else remaining - produced
            for _ in range(max(per_patrol, 0)):
                if produced >= remaining:
                    break
                zone = rng.choice(ZONES)
                night = ts.hour >= 22 or ts.hour < 5
                roll = rng.random()
                if night and roll < incident_rate:
                    template = rng.choice(NIGHT_INCIDENTS)
                elif roll < 0.35:
                    template = rng.choice(DAY_EVENTS)
                else:
                    template = rng.choice(ROUTINE)
                desc = template.format(
                    zone=ZONE_TEXT[zone],
                    Zone=ZONE_TEXT[zone].capitalize(),
                    color=rng.choice(COLORS).capitalize(),
                    vehicle=_vehicle_text(rng),
                    clothes=rng.choice(CLOTHES),
                )
                frames.append(ScenarioFrame(ts=ts, description=desc, zone=zone))
                ts += timedelta(seconds=20)
                produced += 1
    frames.sort(key=lambda f: f.ts)
    return Scenario(name=f"generated_{n_frames}_seed{seed}", day=start_day, frames=frames)


def scenario_to_dict(sc: Scenario) -> dict:
    return {
        "name": sc.name,
        "date": sc.day.isoformat(),
        "description": sc.description or "Randomly generated patrol timeline",
        "frames": [
            {
                "time": f.ts.isoformat() if f.ts.date() != sc.day else f.ts.strftime("%H:%M:%S"),
                "zone": f.zone,
                "description": f.description,
                **({"telemetry": f.telemetry} if f.telemetry else {}),
            }
            for f in sc.frames
        ],
    }
