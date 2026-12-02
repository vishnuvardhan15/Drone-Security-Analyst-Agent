"""LangChain tool-calling analyst agent.

Architecture (a ReAct-style loop written directly on langchain-core, so it
works with any chat model that supports tool calling - OpenAI, Anthropic,
Ollama - and does not depend on fast-moving agent-framework APIs):

    system prompt  = role + rules + compact CONTEXT from the ContextManager
    history        = previous turns of this session (follow-up questions)
    loop:  model(bind_tools) -> tool calls? -> run tools -> ToolMessages -> model ...
           until the model answers without tool calls or max_steps is hit

The context gives the model the "big picture" (alerts, entities, hourly
digest) up front; tools let it drill into exact frames. Tool results are
truncated JSON so a broad query cannot blow up the prompt.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool

from . import recommender, summarizer
from .tools import AnalystTools

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are the Drone Security Analyst Agent for {property}.
A docked drone patrols the property and every video frame has been analysed, tracked and indexed.
Answer the property owner's questions about what the drone saw.

Rules:
- Ground every statement in the CONTEXT below or in tool results. Never invent frames, times or objects.
- Use tools for exact lists, counts and times; cite evidence as (frame #id, HH:MM).
- Resolve follow-up references ("it", "that car") using the conversation history.
- For security recommendations, be specific (where, when, what) and prioritise by risk.
- Be concise: short paragraphs or bullet points.

CONTEXT
{context}"""

MAX_TOOL_CHARS = 4000


def build_langchain_tools(tools: AnalystTools) -> list[StructuredTool]:
    def wrap(fn: Callable, name: str, description: str) -> StructuredTool:
        def _run(**kwargs):
            try:
                result = fn(**kwargs)
            except Exception as exc:  # noqa: BLE001 - tool errors are returned to the model
                return f"ERROR: {exc}"
            text = json.dumps(result, default=str)
            return text if len(text) <= MAX_TOOL_CHARS else text[:MAX_TOOL_CHARS] + "...(truncated)"

        return StructuredTool.from_function(func=_run, name=name, description=description,
                                            args_schema=_schema_for(fn, name))

    return [
        wrap(tools.search_frames, "search_frames",
             "Structured search of indexed frames. Filters: object_type (truck, car, van, person, dog, smoke...), "
             "category (vehicle, person, animal, hazard, object), color, make, model, zone, action (enter, exit, "
             "park, loiter, climb, tamper...), entity_id, time_from/time_to (HH:MM, may wrap midnight), text "
             "(keywords), only_alerts, limit."),
        wrap(tools.semantic_search, "semantic_search",
             "Free-text similarity search over frame descriptions, e.g. 'someone near the warehouse door'."),
        wrap(tools.list_alerts, "list_alerts",
             "List alerts. Optional min_severity (low, medium, high, critical) and time_from/time_to (HH:MM)."),
        wrap(tools.entity_report, "entity_report",
             "History of tracked entities matching a description ('blue F150', 'person in dark hoodie', "
             "'VEH-002'): sightings, entry/exit times, zones, timeline, frame ids."),
        wrap(tools.list_objects, "list_objects",
             "All distinct objects/entities seen, grouped by category. Optional category filter."),
        wrap(tools.timeline, "timeline",
             "Chronological log lines within a time-of-day window time_from/time_to (HH:MM)."),
        wrap(tools.drone_status, "drone_status",
             "Drone telemetry health (battery, altitude, geofence) or the sample nearest at_time (HH:MM)."),
        wrap(lambda: summarizer.detailed(tools), "summarize",
             "Factual detailed summary of the whole period (incidents, entities, timeline, drone health)."),
        wrap(lambda: recommender.recommend(tools), "recommend",
             "Prioritised security recommendations derived from alerts and patterns."),
    ]


def _schema_for(fn: Callable, name: str):
    """Pydantic args schema from the function signature (keeps docstrings out of the way)."""
    import inspect

    from pydantic import create_model

    fields = {}
    for pname, p in inspect.signature(fn).parameters.items():
        if pname == "self":
            continue
        ann = p.annotation if p.annotation is not inspect.Parameter.empty else str
        if isinstance(ann, str):  # postponed annotations
            ann = eval(ann, getattr(fn, "__globals__", {}))  # noqa: S307 - our own type hints only
        default = ... if p.default is inspect.Parameter.empty else p.default
        fields[pname] = (ann, default)
    return create_model(f"{name}_args", **fields)


class LLMAnalystAgent:
    def __init__(self, chat_model, tools: AnalystTools, context_fn: Callable[[str], str], max_steps: int = 6,
                 max_history: int = 12):
        self.tools = tools
        self.lc_tools = build_langchain_tools(tools)
        self._by_name = {t.name: t for t in self.lc_tools}
        self.model = chat_model.bind_tools(self.lc_tools)
        self.context_fn = context_fn
        self.max_steps = max_steps
        self.max_history = max_history

    def ask(self, question: str, history: list[BaseMessage]) -> tuple[str, list[str], list[int]]:
        system = SystemMessage(SYSTEM_PROMPT.format(property=self.tools.map.name, context=self.context_fn(question)))
        messages: list[BaseMessage] = [system, *history[-self.max_history:], HumanMessage(question)]
        calls: list[str] = []
        evidence: list[int] = []
        for _ in range(self.max_steps):
            ai: AIMessage = self.model.invoke(messages)
            messages.append(ai)
            if not getattr(ai, "tool_calls", None):
                answer = _text(ai)
                history.extend([HumanMessage(question), AIMessage(answer)])
                return answer, calls, evidence
            for call in ai.tool_calls:
                tool = self._by_name.get(call["name"])
                calls.append(call["name"])
                if tool is None:
                    content = f"ERROR: unknown tool {call['name']}"
                else:
                    content = tool.invoke(call.get("args") or {})
                    evidence.extend(_frame_ids(content))
                messages.append(ToolMessage(content=str(content), tool_call_id=call["id"]))
        answer = "I could not finish the analysis within the step limit; please narrow the question."
        history.extend([HumanMessage(question), AIMessage(answer)])
        return answer, calls, evidence


def _text(msg: AIMessage) -> str:
    if isinstance(msg.content, str):
        return msg.content.strip()
    parts = [p.get("text", "") for p in msg.content if isinstance(p, dict)]  # Anthropic content blocks
    return "\n".join(p for p in parts if p).strip()


def _frame_ids(content: str, limit: int = 30) -> list[int]:
    """Frame ids mentioned in a tool result ("frame_id": 3 or "frame_ids": [3, 4]) -> answer evidence."""
    import re

    ids = [int(x) for x in re.findall(r'"frame_id":\s*(\d+)', content)]
    for group in re.findall(r'"frame_ids":\s*\[([\d,\s]*)\]', content):
        ids += [int(x) for x in re.findall(r"\d+", group)]
    return list(dict.fromkeys(ids))[:limit]


__all__ = ["LLMAnalystAgent", "build_langchain_tools", "SYSTEM_PROMPT"]
