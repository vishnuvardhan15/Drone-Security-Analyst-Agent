"""LLM-based frame analyzer (optional).

Uses LangChain's `with_structured_output` so the model must return JSON that
validates against a Pydantic schema - no brittle string parsing. Any error
(timeout, invalid JSON, rate limit) falls back to the offline
`TextFrameAnalyzer`, so one bad LLM call never stops the pipeline.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Optional

from pydantic import BaseModel, Field

from ..models import Detection, Frame, ObjectCategory
from ..property import PropertyMap
from .base import FrameAnalyzer
from .text_parser import TextFrameAnalyzer

log = logging.getLogger(__name__)

CANONICAL_ACTIONS = ["enter", "exit", "park", "idle", "stand", "loiter", "walk", "run", "drive", "pass",
                     "climb", "tamper", "peer", "carry", "deliver", "work", "open", "inspect", "rise", "move"]


class _LLMDetection(BaseModel):
    object_type: str = Field(description="Canonical singular noun: truck, car, van, suv, motorcycle, person, dog, "
                                         "smoke, fire, package ...")
    category: ObjectCategory
    color: Optional[str] = Field(default=None, description="Main colour of a vehicle, lowercase")
    make: Optional[str] = Field(default=None, description="Vehicle make, e.g. Ford")
    model: Optional[str] = Field(default=None, description="Vehicle model, e.g. F-150")
    attributes: list[str] = Field(default_factory=list, description="Clothing or role, e.g. 'dark hoodie', 'courier'")
    action: Optional[str] = Field(default=None, description=f"One of: {', '.join(CANONICAL_ACTIONS)}")
    zone: Optional[str] = Field(default=None, description="Zone id from the list provided, if mentioned")
    count: int = 1


class _LLMFrame(BaseModel):
    detections: list[_LLMDetection] = Field(default_factory=list)


SYSTEM_PROMPT = """You convert one drone security-camera frame description into structured detections.
Rules:
- One detection per distinct object or group (a group of 2 people = one detection with count 2).
- Ignore scenery (gates, fences, roads) and negated objects ("no vehicles").
- Return an empty list for empty scenes ("no activity").
- Use only these zone ids: {zones}.
- Actions must be one of: {actions}."""


class LLMFrameAnalyzer(FrameAnalyzer):
    name = "llm"

    def __init__(self, chat_model, property_map: PropertyMap, fallback: Optional[FrameAnalyzer] = None):
        self.map = property_map
        self.fallback = fallback or TextFrameAnalyzer(property_map)
        self._structured = chat_model.with_structured_output(_LLMFrame)
        self._system = SYSTEM_PROMPT.format(zones=", ".join(property_map.zones), actions=", ".join(CANONICAL_ACTIONS))
        self.calls = 0
        self.failures = 0
        self._cached = lru_cache(maxsize=2048)(self._extract)

    def _extract(self, description: str) -> tuple:
        self.calls += 1
        result = self._structured.invoke([("system", self._system), ("human", description)])
        if isinstance(result, dict):
            result = _LLMFrame.model_validate(result)
        return tuple(result.detections)

    def analyze(self, frame: Frame, telemetry_zone: Optional[str] = None) -> list[Detection]:
        try:
            raw = self._cached(frame.description)
        except Exception as exc:  # noqa: BLE001
            self.failures += 1
            log.warning("LLM analyzer failed on frame %s (%s); using offline parser", frame.frame_id, exc)
            return self.fallback.analyze(frame, telemetry_zone)
        out: list[Detection] = []
        for d in raw:
            zone = self.map.normalise_zone(d.zone) or self.map.normalise_zone(frame.zone_hint) or telemetry_zone
            action = d.action if d.action in CANONICAL_ACTIONS else None
            out.append(
                Detection(
                    object_type=d.object_type.lower().strip(),
                    category=d.category,
                    color=(d.color or None) and d.color.lower(),
                    make=d.make,
                    model=d.model,
                    attributes=[a.lower() for a in d.attributes],
                    action=action,
                    zone=zone,
                    count=max(1, d.count),
                    confidence=0.85,
                )
            )
        return out
