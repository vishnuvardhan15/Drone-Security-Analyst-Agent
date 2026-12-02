"""Natural-language rule authoring: "alert me if ..." -> validated `Rule`.

Property owners should not have to write YAML. This compiler turns a plain
English request into a rule using the same lexicon as the frame analyzer.
If an LLM is configured it is asked for the structured `Rule` directly and
the offline compiler is the fallback. Either way the result is validated by
the `Rule` Pydantic model before it can be saved, so a bad generation can
never produce an invalid rule file.

Examples::

    "Alert me if anyone is near the warehouse after 10pm"
    "Critical alert when someone climbs the fence"
    "Notify me if a vehicle stays at the main gate for more than 5 minutes"
    "Tell me when a red car enters more than 3 times in a day"
"""

from __future__ import annotations

import logging
import re
from datetime import time

from ..models import ObjectCategory, Severity
from ..perception.lexicon import ACTIONS, COLORS, OBJECT_NOUNS
from ..property import PropertyMap
from ..timeparse import parse_time_window
from .rules import Condition, Rule, TimeWindow

log = logging.getLogger(__name__)

_GENERIC_PERSON = r"\b(anyone|anybody|someone|somebody|people|person|intruder|man|woman|stranger)\b"
_GENERIC_VEHICLE = r"\b(vehicle|vehicles|car|cars|truck|trucks|van|suv|motorcycle)\b"
_VERB_FORMS = {"climbs": "climb", "climb": "climb", "enters": "enter", "enter": "enter", "loiters": "loiter",
               "loiter": "loiter", "leaves": "exit", "leave": "exit", "tampers": "tamper", "forces": "tamper",
               "stays": None, "parks": "park", "park": "park", "runs": "run"}


def compile_rule(text: str, property_map: PropertyMap, chat_model=None) -> Rule:
    if chat_model is not None:
        try:
            return _compile_with_llm(text, property_map, chat_model)
        except Exception as exc:  # noqa: BLE001
            log.warning("LLM rule compilation failed (%s); using offline compiler", exc)
    return compile_rule_offline(text, property_map)


def compile_rule_offline(text: str, property_map: PropertyMap) -> Rule:
    s = text.lower().strip()
    if not s:
        raise ValueError("Empty rule description")
    cond: dict = {}

    # what
    categories: list[ObjectCategory] = []
    object_types: list[str] = []
    for noun, (otype, cat) in sorted(OBJECT_NOUNS.items(), key=lambda kv: -len(kv[0])):
        if re.search(rf"\b{re.escape(noun)}s?\b", s):
            if cat not in categories:
                categories.append(cat)
            if otype not in ("person", "vehicle") and otype not in object_types:
                object_types.append(otype)
    if re.search(_GENERIC_PERSON, s) and ObjectCategory.PERSON not in categories:
        categories.append(ObjectCategory.PERSON)
    if re.search(_GENERIC_VEHICLE, s) and ObjectCategory.VEHICLE not in categories:
        categories.append(ObjectCategory.VEHICLE)
    if not categories:
        raise ValueError("Could not tell what to watch for (person, vehicle, animal, smoke ...). "
                         "Try e.g. 'alert me if anyone is at the gate after 10pm'.")
    cond["categories"] = categories
    if object_types and set(categories) <= {ObjectCategory.VEHICLE, ObjectCategory.ANIMAL, ObjectCategory.HAZARD,
                                             ObjectCategory.OBJECT}:
        cond["object_types"] = object_types
    colors = sorted({COLORS[c] for c in re.findall(r"\b(" + "|".join(COLORS) + r")\b", s)})
    if colors:
        cond["colors"] = colors

    # where
    zones = property_map.find_zones_in_text(s)
    if zones:
        cond["zones"] = zones
    elif re.search(r"\brestricted\b", s):
        cond["restricted_zone"] = True

    # when
    window = parse_time_window(s, open_end=time(6, 0))
    if window:
        cond["time_window"] = TimeWindow(start=window[0], end=window[1])

    # behaviour
    masked = property_map.mask_zones(s)
    actions = sorted({ACTIONS[a] for a in re.findall(
        r"\b(" + "|".join(re.escape(a) for a in sorted(ACTIONS, key=len, reverse=True)) + r")\b", masked)})
    for word, canon in _VERB_FORMS.items():
        if canon and re.search(rf"\b{word}\b", masked) and canon not in actions:
            actions.append(canon)
    dwell = re.search(r"(?:for|over|longer than|more than)\s+(\d+)\s*(second|sec|minute|min|hour|hr)s?", s)
    if dwell:
        n, unit = int(dwell.group(1)), dwell.group(2)
        cond["min_dwell_seconds"] = n * (3600 if unit.startswith("h") else 60 if unit.startswith("m") else 1)
    times = re.search(r"(more than|over|at least)?\s*(\d+|twice|two|three)\s+times", s)
    if times:
        n = {"twice": 2, "two": 2, "three": 3}.get(times.group(2)) or int(times.group(2))
        if times.group(1) in ("more than", "over"):
            n += 1
        cond["min_entries_today"] = max(n, 1)
        cond["entry_event"] = True
        actions = [a for a in actions if a != "enter"]
    if actions and "min_entries_today" not in cond:
        cond["actions"] = actions
    if re.search(r"\b(unknown|unfamiliar|unrecognised|unrecognized|strange)\b", s) and \
            ObjectCategory.VEHICLE in categories:
        cond["unknown_vehicle"] = True

    # how urgent
    if re.search(r"\b(critical|emergency|urgent|immediately)\b", s):
        severity = Severity.CRITICAL
    elif re.search(r"\b(high|serious|important)\b", s):
        severity = Severity.HIGH
    elif re.search(r"\b(low|minor|fyi|info)\b", s):
        severity = Severity.LOW
    else:
        severity = Severity.MEDIUM

    words, rule_id = re.findall(r"[a-z0-9]+", s), "custom"
    for w in words:
        if len(rule_id) + len(w) + 1 > 48:
            break
        rule_id += "_" + w
    parts = ["{label}"]
    if "min_entries_today" in cond:
        parts.append("entered {entries} times today")
    elif "min_dwell_seconds" in cond:
        parts.append("present for {dwell}")
    elif cond.get("actions"):
        parts.append("({action})")
    parts.append("at {zone}, {time}.")
    return Rule(
        id=rule_id,
        description=text.strip(),
        severity=severity,
        when=Condition(**cond),
        message=" ".join(parts),
        cooldown_minutes=15,
    )


def _compile_with_llm(text: str, property_map: PropertyMap, chat_model) -> Rule:
    structured = chat_model.with_structured_output(Rule)
    prompt = (
        "Convert the user's request into one alert rule. Use scope 'detection'. Zone ids: "
        f"{', '.join(property_map.zones)}. Categories: person, vehicle, animal, hazard, object. "
        "Canonical actions: enter, exit, park, idle, stand, loiter, walk, run, climb, tamper, carry, deliver. "
        "time_window uses HH:MM and may wrap midnight. The message may use {label} {zone} {time} {dwell} "
        "{entries}. Rule id: lowercase snake_case starting with custom_."
    )
    rule = structured.invoke([("system", prompt), ("human", text)])
    return rule if isinstance(rule, Rule) else Rule.model_validate(rule)


__all__ = ["compile_rule", "compile_rule_offline"]
