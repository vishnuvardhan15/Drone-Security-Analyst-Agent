"""Offline analyst agent: intent routing + tools + conversational memory.

Works with no LLM and no network, so the prototype is always demo-able.
Each question is classified into an intent with ordered regex patterns,
slots (target object, zone, time window) are extracted with the same
lexicon the perception layer uses, the matching tool is called and the
result is rendered as a grounded answer that cites frame ids.

Conversational memory keeps the last entities, filters and frames so
follow-ups work: "Show all truck events" -> "When did it leave?" ->
"Where else was it seen?".
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

from ..timeparse import fmt_window, parse_time_window
from . import recommender, summarizer
from .tools import CATEGORY_ORDER, AnalystTools


@dataclass
class AgentAnswer:
    text: str
    intent: str
    mode: str = "offline"
    evidence: list[int] = field(default_factory=list)  # frame ids
    data: Any = None
    tool_calls: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"answer": self.text, "intent": self.intent, "mode": self.mode, "evidence_frames": self.evidence,
                "tool_calls": self.tool_calls}


@dataclass
class ConversationMemory:
    last_entity_ids: list[str] = field(default_factory=list)
    last_target: Optional[dict] = None
    last_frames: list[int] = field(default_factory=list)
    history: list[tuple[str, str]] = field(default_factory=list)


PRONOUN = re.compile(r"\b(it|its|that one|this one|they|them|their|he|she|him|her|that (?:vehicle|truck|car|person|"
                     r"man|woman|guy)|the same (?:one|vehicle|person))\b", re.I)

INTENTS: list[tuple[str, re.Pattern]] = [
    ("help", re.compile(r"^\s*(help|\?|what can you do|commands)\b", re.I)),
    ("recommend", re.compile(r"\b(recommend|suggest|advice|advise|should (?:i|we)|next steps?|what to do|"
                             r"action items?)\b", re.I)),
    ("summary", re.compile(r"\b(summar\w*|overview|recap|brief me|report)\b", re.I)),
    ("drone", re.compile(r"\b(battery|altitude|telemetry|geofence|drone (?:status|health)|flight|signal)\b", re.I)),
    ("alerts", re.compile(r"\b(alerts?|incidents?|threats?|suspicious|unusual|danger\w*|breach\w*|emergenc\w*|"
                          r"intru\w*|anything wrong|security events?)\b", re.I)),
    ("objects", re.compile(r"\b(what (?:objects|things|vehicles|people|animals|entities)|which (?:objects|vehicles|"
                           r"cars|people|animals)|list (?:all )?(?:the )?(?:objects|vehicles|people|entities|"
                           r"animals)|what did (?:you|the drone) see|who (?:was|came)|what was (?:in|seen))\b", re.I)),
    ("count", re.compile(r"\b(how many|how often|number of|count)\b", re.I)),
    ("entity", re.compile(r"\b(when|where|last seen|first seen|leave|left|arriv\w*|come back|came back|path|"
                          r"go|went|history)\b", re.I)),
    ("happened", re.compile(r"\b(what happened|what was going on|activity|timeline|events? (?:between|after|"
                            r"before|at|during))\b", re.I)),
    ("search", re.compile(r"\b(show|find|list|search|any|were there|was there|did .* see|events?)\b", re.I)),
]

HELP_TEXT = """I can answer questions about everything the drone has seen. Try:
  - "Summarize the day"                        - "What objects were in the video?"
  - "Show all truck events"                    - "How many times did the blue F150 enter?"
  - "When did it leave?" (follow-up)           - "Any alerts at night?"
  - "What happened between 2am and 3am?"       - "Where did the person in black jacket go?"
  - "What is the drone battery status?"        - "What do you recommend?"
  - free text such as "smoke near the warehouse" (semantic search)"""


class OfflineAnalystAgent:
    def __init__(self, tools: AnalystTools):
        self.tools = tools

    def ask(self, question: str, memory: ConversationMemory) -> AgentAnswer:
        q = question.strip()
        if not q:
            return AgentAnswer("Please ask a question.", "empty")
        intent = self.classify(q)
        handler = getattr(self, f"_{intent}")
        answer: AgentAnswer = handler(q, memory)
        memory.history.append((q, answer.text))
        if answer.evidence:
            memory.last_frames = answer.evidence
        return answer

    @staticmethod
    def classify(q: str) -> str:
        for name, pattern in INTENTS:
            if pattern.search(q):
                if name == "summary" and re.search(r"\b(happened|activity)\b", q, re.I) is None and \
                        parse_time_window(q) is not None:
                    return "happened"
                return name
        return "fallback"

    # ----------------------------------------------------------- handlers
    def _help(self, q, mem) -> AgentAnswer:
        return AgentAnswer(HELP_TEXT, "help")

    def _summary(self, q, mem) -> AgentAnswer:
        detailed = bool(re.search(r"\b(detail\w*|full|long|report)\b", q, re.I))
        text = summarizer.detailed(self.tools) if detailed else summarizer.one_sentence(self.tools)
        return AgentAnswer(text, "summary", tool_calls=["summarize"])

    def _recommend(self, q, mem) -> AgentAnswer:
        recs = recommender.recommend(self.tools)
        lines = ["Recommended actions (1 = most urgent):"]
        for r in recs:
            lines.append(f"  P{r['priority']}. {r['action']}\n      why: {r['reason']}")
        ev = sorted({f for r in recs for f in r["evidence_frames"]})
        return AgentAnswer("\n".join(lines), "recommend", evidence=ev, data=recs, tool_calls=["recommend"])

    def _drone(self, q, mem) -> AgentAnswer:
        at = re.search(r"\bat\s+(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)", q, re.I)
        s = self.tools.drone_status(at.group(1) if at else None)
        if "samples" not in s:
            if "message" in s:
                return AgentAnswer(s["message"], "drone")
            fence = "inside" if s["inside_geofence"] else "OUTSIDE"
            return AgentAnswer(
                f"At {s['time']} the drone was over {s['zone']} at {s['altitude_m']} m, "
                f"battery {s['battery_pct']:.0f}%, mode {s['mode']}, {fence} the geofence.", "drone",
                data=s, tool_calls=["drone_status"])
        text = (f"Drone health over {s['samples']} telemetry samples: lowest battery {s['battery_min_pct']:.0f}% at "
                f"{s['battery_min_at']}; highest altitude {s['altitude_max_m']} m at {s['altitude_max_at']} "
                f"(limit {s['max_altitude_allowed_m']:.0f} m); geofence breaches: "
                f"{', '.join(s['geofence_breaches']) or 'none'}. Latest sample {s['last']['time']}: battery "
                f"{s['last']['battery_pct']:.0f}%, mode {s['last']['mode']}.")
        return AgentAnswer(text, "drone", data=s, tool_calls=["drone_status"])

    def _alerts(self, q, mem) -> AgentAnswer:
        window = parse_time_window(q)
        sev = None
        for level in ("critical", "high", "medium", "low"):
            if re.search(rf"\b{level}\b", q, re.I):
                sev = level
                break
        if re.search(r"\b(serious|major|important|severe)\b", q, re.I):
            sev = "high"
        alerts = self.tools.list_alerts(min_severity=sev, time_from=window[0].strftime("%H:%M") if window else None,
                                        time_to=window[1].strftime("%H:%M") if window else None)
        scope = f" between {fmt_window(window)}" if window else ""
        if not alerts:
            return AgentAnswer(f"No{' ' + sev if sev else ''} alerts{scope}.", "alerts", tool_calls=["list_alerts"])
        lines = [f"{len(alerts)} alert(s){scope}:"]
        lines += [f"  {a['time']} [{a['severity'].upper()}] {a['message']}  (frame #{a['frame_id']})" for a in alerts]
        mem.last_entity_ids = [a["entity_id"] for a in alerts if a["entity_id"]][-1:]
        return AgentAnswer("\n".join(lines), "alerts", evidence=[a["frame_id"] for a in alerts if a["frame_id"]],
                           data=alerts, tool_calls=["list_alerts"])

    def _objects(self, q, mem) -> AgentAnswer:
        target = self.tools.parse_target(q)
        category = target.get("category") if target and not target.get("object_type") else None
        groups = self.tools.list_objects(category)
        if not groups:
            return AgentAnswer("Nothing has been detected yet.", "objects", tool_calls=["list_objects"])
        lines = []
        total = sum(len(v) for v in groups.values())
        lines.append(f"{total} distinct objects/entities were seen:")
        for cat in CATEGORY_ORDER:
            items = groups.get(cat)
            if not items:
                continue
            lines.append(f"  {cat.upper()}S ({len(items)})")
            for e in items:
                extra = f", entered {e['entries']}x" if e["entries"] else ""
                lines.append(f"    {e['entity_id']} {e['label']} - {e['sightings']} sighting(s) "
                             f"{e['first_seen']}-{e['last_seen']}{extra}")
        return AgentAnswer("\n".join(lines), "objects", data=groups, tool_calls=["list_objects"])

    def _count(self, q, mem) -> AgentAnswer:
        target = self._resolve_target(q, mem)
        if target is None:
            stats = self.tools.index.stats()
            cats = stats["detections_by_category"]
            text = (f"{stats['frames']} frames analysed, {stats['detections']} detections "
                    f"({', '.join(f'{v} {k}' for k, v in cats.items())}), {stats['entities']} distinct entities, "
                    f"{stats['alerts']} alerts.")
            return AgentAnswer(text, "count", data=stats, tool_calls=["stats"])
        reports = self._reports_for(target, q, mem)
        if reports:
            lines = []
            asks_entries = re.search(r"\b(enter\w*|came in|come in|arriv\w*|visit\w*)\b", q, re.I)
            if len(reports) > 1 and not asks_entries:
                lines.append(f"{len(reports)} matching entities:")
            for r in reports:
                if asks_entries:
                    times = ", ".join(r["entry_times"]) or "-"
                    lines.append(f"{r['label']} ({r['entity_id']}) entered {r['entries_total']} time(s) today "
                                 f"(at {times}); left {len(r['exit_times'])} time(s)"
                                 f"{' at ' + ', '.join(r['exit_times']) if r['exit_times'] else ''}. "
                                 f"Seen {r['sightings']} times in total.")
                else:
                    lines.append(f"{r['label']} ({r['entity_id']}): seen {r['sightings']} times between "
                                 f"{r['first_seen']} and {r['last_seen']}, {r['entries_total']} entries.")
            ev = [f for r in reports for f in r["frame_ids"]]
            return AgentAnswer("\n".join(lines), "count", evidence=ev, data=reports, tool_calls=["entity_report"])
        frames = self._search_with(target, q)
        return AgentAnswer(f"{len(frames)} frame(s) match {self._describe(target)}.", "count",
                           evidence=[f["frame_id"] for f in frames], tool_calls=["search_frames"])

    def _entity(self, q, mem) -> AgentAnswer:
        target = self._resolve_target(q, mem)
        if target is None:
            return self._fallback(q, mem)
        reports = self._reports_for(target, q, mem)
        if not reports:
            return self._search(q, mem)
        lines = []
        for r in reports[:3]:
            if re.search(r"\b(leave|left|exit\w*|depart\w*)\b", q, re.I):
                lines.append(f"{r['label']} left at {', '.join(r['exit_times'])}." if r["exit_times"]
                             else f"{r['label']} has not been seen leaving; last seen {r['last_seen']} at "
                                  f"{r['last_zone']} ({r['last_action'] or 'present'}).")
            elif re.search(r"\b(arriv\w*|enter\w*|come|came)\b", q, re.I):
                lines.append(f"{r['label']} entered at {', '.join(r['entry_times'])}." if r["entry_times"]
                             else f"{r['label']} was first seen at {r['first_seen']} (no entry recorded).")
            elif re.search(r"\bfirst\b", q, re.I):
                lines.append(f"{r['label']} was first seen at {r['first_seen']}.")
            elif re.search(r"\b(where|path|go|went|history)\b", q, re.I):
                lines.append(f"{r['label']} ({r['entity_id']}) path:")
                lines += [f"  {t}" for t in r["timeline"]]
            else:
                lines.append(f"{r['label']} was last seen at {r['last_seen']} at {r['last_zone']} "
                             f"({r['last_action'] or 'present'}); first seen {r['first_seen']}.")
        ev = [f for r in reports[:3] for f in r["frame_ids"]]
        return AgentAnswer("\n".join(lines), "entity", evidence=ev, data=reports, tool_calls=["entity_report"])

    def _happened(self, q, mem) -> AgentAnswer:
        window = parse_time_window(q)
        if window is None:
            return self._summary(q, mem)
        lines = self.tools.timeline(window[0].strftime("%H:%M"), window[1].strftime("%H:%M"))
        if not lines:
            return AgentAnswer(f"No activity recorded between {fmt_window(window)}.", "timeline",
                               tool_calls=["timeline"])
        return AgentAnswer(f"Activity between {fmt_window(window)}:\n" + "\n".join(f"  {line}" for line in lines),
                           "timeline", tool_calls=["timeline"])

    def _search(self, q, mem) -> AgentAnswer:
        target = self._resolve_target(q, mem)
        if target is None and not self.tools.map.find_zones_in_text(q) and parse_time_window(q) is None:
            return self._fallback(q, mem)
        frames = self._search_with(target or {}, q)
        desc = self._describe(target or {}, q)
        if not frames:
            return AgentAnswer(f"No frames found for {desc}.", "search", tool_calls=["search_frames"])
        if target:
            mem.last_target = target
            in_frames = {e for f in frames for e in f["entity_ids"]}
            matching = [e["entity_id"] for e in self.tools.entities_matching(target)] if "entity_ids" not in target \
                else target["entity_ids"]
            mem.last_entity_ids = [e for e in matching if e in in_frames] or sorted(in_frames)
        lines = [f"{len(frames)} frame(s) for {desc}:"]
        lines += [f"  #{f['frame_id']:<4} {f['time']}  {f['zone']:<16} {f['description']}" for f in frames]
        return AgentAnswer("\n".join(lines), "search", evidence=[f["frame_id"] for f in frames], data=frames,
                           tool_calls=["search_frames"])

    def _fallback(self, q, mem) -> AgentAnswer:
        frames = self.tools.semantic_search(q, limit=6)
        if not frames:
            return AgentAnswer("I could not find anything related to that. Type 'help' for examples.", "fallback",
                               tool_calls=["semantic_search"])
        lines = ["Closest matching frames (semantic search):"]
        lines += [f"  #{f['frame_id']:<4} {f['time']}  {f['zone']:<16} {f['description']}" for f in frames]
        mem.last_entity_ids = sorted({e for f in frames[:1] for e in f["entity_ids"]})
        return AgentAnswer("\n".join(lines), "semantic_search", evidence=[f["frame_id"] for f in frames],
                           data=frames, tool_calls=["semantic_search"])

    # ------------------------------------------------------------ helpers
    def _resolve_target(self, q: str, mem: ConversationMemory) -> Optional[dict]:
        target = self.tools.parse_target(q)
        if target is None and PRONOUN.search(q):
            if mem.last_entity_ids:
                return {"entity_ids": list(mem.last_entity_ids)}
            if mem.last_target:
                return dict(mem.last_target)
        return target

    def _reports_for(self, target: dict, q: str, mem: ConversationMemory) -> list[dict]:
        if "entity_ids" in target:
            reports = self.tools.entity_report(" ".join(target["entity_ids"]))
        else:
            reports = self.tools.entity_report(q)
        if reports:
            mem.last_entity_ids = [r["entity_id"] for r in reports]
            mem.last_target = target if "entity_ids" not in target else mem.last_target
        return reports

    def _search_with(self, target: dict, q: str) -> list[dict]:
        zones = self.tools.map.find_zones_in_text(q)
        window = parse_time_window(q)
        kwargs: dict[str, Any] = {"limit": 50}
        if "entity_ids" in target:
            out = []
            for eid in target["entity_ids"]:
                out += self.tools.search_frames(entity_id=eid, limit=50)
            return sorted({f["frame_id"]: f for f in out}.values(), key=lambda f: f["ts"])
        for key in ("object_type", "category", "color", "make", "model"):
            if target.get(key):
                kwargs[key] = target[key]
        if zones:
            kwargs["zone"] = zones[0]
        if window:
            kwargs["time_from"], kwargs["time_to"] = window[0].strftime("%H:%M"), window[1].strftime("%H:%M")
        return self.tools.search_frames(**kwargs)

    def _describe(self, target: dict, q: str = "") -> str:
        if "entity_ids" in target:
            return ", ".join(target["entity_ids"])
        parts = [target.get("color"), target.get("make"), target.get("model"),
                 target.get("object_type") or target.get("category")]
        desc = " ".join(p for p in parts if p) or "your query"
        zones = self.tools.map.find_zones_in_text(q)
        if zones:
            desc += f" at {self.tools.map.display(zones[0])}"
        window = parse_time_window(q)
        if window:
            desc += f" ({fmt_window(window)})"
        return desc
