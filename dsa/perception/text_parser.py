"""Offline, deterministic frame analyzer for text descriptions.

How it works (a small rule-based information-extraction pipeline):

1. **Mention detection** - one regex built from the lexicon finds object
   mentions (leftmost-longest): make+model ("ford f150"), distinctive model
   names ("camry"), and object nouns ("pickup truck", "person", "smoke").
   Adjacent make/model + noun mentions are merged ("Ford F150 pickup truck").
2. **Modifiers** - looking *back* from a mention we pick up colour, make and
   count words ("two blue ..."); looking *forward* we pick up clothing
   ("person in dark hoodie") and vehicle cues ("headlights off").
3. **Action** - action phrases between this mention and the next one are
   collected and the most security-relevant one wins (tamper > climb >
   loiter > enter > exit > ...).
4. **Zone** - a zone named near the mention, else anywhere in the frame,
   else the zone the drone was over (from telemetry).
5. **Negation** - "no activity", "no vehicles" and similar produce nothing.

It needs no network, no model weights and runs in ~50 microseconds per
frame, which is why it is the default analyzer. `LLMFrameAnalyzer` produces
the same `Detection` schema when an LLM is configured.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from ..models import Detection, Frame, ObjectCategory
from ..property import PropertyMap
from .base import FrameAnalyzer
from .lexicon import (
    ACTIONS,
    CLOTHING,
    COLORS,
    CONTEXT_ONLY_OBJECTS,
    EMPTY_SCENE_PHRASES,
    MAKE_DISPLAY,
    NUMBER_WORDS,
    OBJECT_NOUNS,
    PERSON_ROLES,
    VEHICLE_MODELS,
)

# Model names that are also ordinary English words need their make in front.
AMBIGUOUS_MODELS = {"city", "ace", "ranger", "explorer", "accord", "swift", "tahoe", "thar",
                    "model 3", "model y", "model s", "verna"}

# Most security-relevant action wins when a mention has several.
ACTION_PRIORITY = ["tamper", "climb", "loiter", "enter", "exit", "peer", "run", "deliver", "carry",
                   "idle", "park", "stand", "pass", "drive", "walk", "open", "inspect", "work",
                   "rise", "move", "graze"]

VEHICLE_CUES = {"headlights off": "headlights off", "lights off": "headlights off",
                "no number plate": "no plates", "no plates": "no plates", "engine running": "engine running"}

_STOP_BACK = {"a", "an", "the", "of", "some"}


@dataclass
class _Mention:
    start: int
    end: int
    object_type: str
    category: ObjectCategory
    make: Optional[str] = None
    model: Optional[str] = None
    surface: str = ""
    role: Optional[str] = None
    attrs: list[str] = field(default_factory=list)


def _alternation(phrases) -> str:
    return "|".join(re.escape(p) for p in sorted(phrases, key=len, reverse=True))


class TextFrameAnalyzer(FrameAnalyzer):
    name = "text"

    def __init__(self, property_map: PropertyMap):
        self.map = property_map
        # Build the mention regex: make+model, distinctive models, nouns.
        self._model_lookup: dict[str, tuple[str, str, str]] = {}  # surface -> (make, model, type)
        surfaces: list[str] = []
        for make, models in VEHICLE_MODELS.items():
            for alias, (model, vtype) in models.items():
                self._model_lookup[f"{make} {alias}"] = (make, model, vtype)
                surfaces.append(f"{make} {alias}")
                if alias not in AMBIGUOUS_MODELS:
                    self._model_lookup[alias] = (make, model, vtype)
                    surfaces.append(alias)
        surfaces.extend(OBJECT_NOUNS.keys())
        self._mention_re = re.compile(r"(?<![\w-])(" + _alternation(set(surfaces)) + r")(?![\w-])")
        self._action_re = re.compile(r"\b(" + _alternation(ACTIONS.keys()) + r")\b")
        self._cue_re = re.compile(r"\b(" + _alternation(VEHICLE_CUES.keys()) + r")\b")
        self._clothing_re = re.compile(
            r"^\s*(?:in|wearing)\s+(?:a|an|the)?\s*((?:[a-z-]+\s+){0,2}?(?:" + _alternation(CLOTHING) + r"))\b"
        )

    # ------------------------------------------------------------------ api
    def analyze(self, frame: Frame, telemetry_zone: Optional[str] = None) -> list[Detection]:
        text = frame.description.lower()
        mentions = self._find_mentions(text)
        if not mentions:
            return []

        frame_zones = self.map.find_zones_in_text(text)
        fallback_zone = frame_zones[0] if frame_zones else (
            self.map.normalise_zone(frame.zone_hint) or telemetry_zone
        )
        detections: list[Detection] = []
        for i, m in enumerate(mentions):
            if m.object_type in CONTEXT_ONLY_OBJECTS:
                continue
            next_start = mentions[i + 1].start if i + 1 < len(mentions) else len(text)
            prev_end = mentions[i - 1].end if i > 0 else 0
            if self._is_negated(text, m.start):
                continue
            color, count = self._back_modifiers(text, prev_end, m)
            span = text[m.end:next_start]
            attrs = list(m.attrs)
            if m.category == ObjectCategory.PERSON:
                cm = self._clothing_re.match(span)
                if cm:
                    attrs.append(cm.group(1).strip())
                if m.role:
                    attrs.insert(0, m.role)
            elif m.category == ObjectCategory.VEHICLE:
                attrs.extend(VEHICLE_CUES[c] for c in self._cue_re.findall(span) if VEHICLE_CUES[c] not in attrs)

            zones_near = self.map.find_zones_in_text(text[m.start:next_start])
            zone = zones_near[0] if zones_near else fallback_zone
            detections.append(
                Detection(
                    object_type=m.object_type,
                    category=m.category,
                    color=color,
                    make=MAKE_DISPLAY.get(m.make) if m.make else None,
                    model=m.model,
                    attributes=attrs,
                    action=self._pick_action(span),
                    zone=zone,
                    count=count,
                    confidence=0.9 if m.category != ObjectCategory.OBJECT else 0.8,
                )
            )
        return _dedupe(detections)

    # -------------------------------------------------------------- helpers
    def _find_mentions(self, text: str) -> list[_Mention]:
        if any(p in text for p in EMPTY_SCENE_PHRASES) and not re.search(r"\bbut\b", text):
            # "Driveway clear, no activity" -> nothing to log
            return []
        mentions: list[_Mention] = []
        for m in self._mention_re.finditer(text):
            surface = m.group(1)
            if surface in self._model_lookup:
                make, model, vtype = self._model_lookup[surface]
                mentions.append(_Mention(m.start(), m.end(), vtype, ObjectCategory.VEHICLE, make, model, surface))
            else:
                otype, cat = OBJECT_NOUNS[surface]
                mentions.append(_Mention(m.start(), m.end(), otype, cat, surface=surface,
                                         role=PERSON_ROLES.get(surface)))
        # merge "ford f150" + "pickup truck" and "ford" + "truck"
        merged: list[_Mention] = []
        for men in mentions:
            if merged:
                prev = merged[-1]
                gap = text[prev.end:men.start]
                if (prev.category == ObjectCategory.VEHICLE and men.category == ObjectCategory.VEHICLE
                        and prev.model and not men.model and re.fullmatch(r"\s*", gap)):
                    prev.end = men.end
                    if men.object_type not in ("vehicle",):
                        prev.object_type = men.object_type
                    continue
                # "security guard" already matched as one noun; "delivery van" likewise.
            merged.append(men)
        # bare make in front of a noun: "a ford truck"
        for men in merged:
            if men.category == ObjectCategory.VEHICLE and not men.make:
                before = text[max(0, men.start - 15):men.start].split()
                if before and before[-1] in VEHICLE_MODELS:
                    men.make = before[-1]
        return merged

    @staticmethod
    def _is_negated(text: str, start: int) -> bool:
        before = text[max(0, start - 12):start].split()
        return bool(before) and before[-1] in {"no", "without", "zero"}

    @staticmethod
    def _back_modifiers(text: str, prev_end: int, m: _Mention) -> tuple[Optional[str], int]:
        """Colour and count words just before the mention (stop at the previous mention)."""
        window = text[prev_end:m.start]
        tokens = re.findall(r"[a-z0-9-]+", window)[-4:]
        color, count = None, 1
        for tok in reversed(tokens):
            if tok in _STOP_BACK or tok in VEHICLE_MODELS:
                continue
            if color is None and tok in COLORS:
                color = COLORS[tok]
                continue
            if tok in NUMBER_WORDS:
                count = NUMBER_WORDS[tok]
                break
            if tok.isdigit() and 1 < int(tok) < 100:
                count = int(tok)
                break
            break
        if m.surface in {"people", "persons", "men", "women", "workers", "birds", "boxes"} and count == 1:
            count = 2
        return color, count

    def _pick_action(self, span: str) -> Optional[str]:
        # Mask zone names first so "parking lot" is not read as the verb "parking".
        span = self.map.mask_zones(span)
        found = [ACTIONS[a] for a in self._action_re.findall(span)]
        if not found:
            return None
        return min(found, key=lambda a: ACTION_PRIORITY.index(a) if a in ACTION_PRIORITY else 99)


def _dedupe(dets: list[Detection]) -> list[Detection]:
    """The same object mentioned twice in one frame is logged once."""
    out: list[Detection] = []
    seen: dict[tuple, Detection] = {}
    for d in dets:
        key = (d.category, d.object_type, d.color, d.make, d.model, tuple(d.attributes))
        if key in seen:
            prev = seen[key]
            if not prev.action and d.action:
                prev.action = d.action
            continue
        seen[key] = d
        out.append(d)
    return out
