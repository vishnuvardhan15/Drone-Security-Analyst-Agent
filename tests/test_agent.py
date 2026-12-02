"""Analyst agent: Q&A, follow-ups, summary, recommendations, LangChain tool loop, fallbacks."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from dsa.agent import SecurityAnalystAgent
from dsa.agent.offline import OfflineAnalystAgent
from dsa.agent.tools import AnalystTools


@pytest.mark.parametrize("question,intent", [
    ("Summarize the day", "summary"),
    ("What objects were in the video?", "objects"),
    ("Show all truck events", "search"),
    ("How many times did the blue F150 enter?", "count"),
    ("When did it leave?", "entity"),
    ("Any alerts at night?", "alerts"),
    ("What happened between 2am and 3am?", "happened"),
    ("What is the battery status?", "drone"),
    ("What do you recommend?", "recommend"),
    ("smoke near the warehouse", "fallback"),
])
def test_intent_classification(question, intent):
    assert OfflineAnalystAgent.classify(question) == intent


def test_one_sentence_summary(agent):
    s = agent.summary()
    assert s.count(".") >= 1 and "54 frames" in s and "11 alerts" in s and "perimeter breach at 02:30" in s
    assert "Blue Ford F-150 entered 2 times" in s


def test_detailed_summary_sections(agent):
    s = agent.summary(detailed=True)
    for section in ("KEY INCIDENTS", "NOTABLE ENTITIES", "TIMELINE BY PERIOD", "DRONE HEALTH"):
        assert section in s


def test_what_objects_were_in_the_video(agent):
    a = agent.ask("What objects were in the video?", session_id="t1")
    assert "Blue Ford F-150" in a.text and "Smoke" in a.text and "Person in black jacket" in a.text


def test_count_entries_for_specific_vehicle(agent):
    a = agent.ask("How many times did the blue F150 enter today?", session_id="t2")
    assert "entered 2 time(s)" in a.text and "07:45, 17:20" in a.text
    assert 20 in a.evidence  # cites the entering frame


def test_follow_up_questions_use_memory(agent):
    sid = "t3"
    agent.ask("Show all truck events", session_id=sid)
    left = agent.ask("When did it leave?", session_id=sid)
    assert left.text == "Blue Ford F-150 left at 14:10."
    where = agent.ask("Where else was it seen?", session_id=sid)
    assert "Garage" in where.text and "Main Gate" in where.text


def test_follow_up_after_alerts(agent):
    sid = "t4"
    agent.ask("Any critical alerts?", session_id=sid)
    a = agent.ask("Where did they go?", session_id=sid)
    assert a.intent == "entity" and "path" in a.text


def test_time_window_question(agent):
    a = agent.ask("What happened between 2am and 3am?", session_id="t5")
    assert "Perimeter breach" in a.text and "07:45" not in a.text


def test_night_alerts(agent):
    a = agent.ask("Any alerts at night?", session_id="t6")
    assert a.text.startswith("6 alert(s)") and "19:40" not in a.text


def test_recommendations_are_prioritised(agent):
    recs = agent.recommendations()
    assert recs[0]["priority"] == 1
    assert [r["priority"] for r in recs] == sorted(r["priority"] for r in recs)
    assert any("night patrol" in r["action"] for r in recs)


def test_semantic_fallback(agent):
    a = agent.ask("someone jumping over the wall", session_id="t7")
    assert a.evidence and "climbing" in a.text


def test_unknown_entity_is_handled(agent):
    a = agent.ask("When did the purple bus arrive?", session_id="t8")
    assert a.text  # no crash, grounded "not found"-style answer
    assert "purple" not in a.text.lower() or "no frames" in a.text.lower() or "could not" in a.text.lower()


# --------------------------------------------------------------- LangChain agent
class FakeToolChatModel(BaseChatModel):
    """Scripted chat model that supports bind_tools, for testing the tool-calling loop offline."""

    responses: list[Any] = Field(default_factory=list)
    seen: list[Any] = Field(default_factory=list)
    fail: bool = False

    @property
    def _llm_type(self) -> str:
        return "fake-tools"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        if self.fail:
            raise ConnectionError("no network")
        self.seen.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=self.responses.pop(0))])


def test_langchain_agent_calls_tools_and_answers(day_run):
    p, _ = day_run
    model = FakeToolChatModel(responses=[
        AIMessage(content="", tool_calls=[{"name": "entity_report", "args": {"description": "blue F150"},
                                           "id": "call_1"}]),
        AIMessage(content="The blue Ford F-150 entered twice: 07:45 and 17:20 (frames #20, #39)."),
    ])
    agent = SecurityAnalystAgent(p.index, p.map, chat_model=model)
    ans = agent.ask("How many times did the blue truck come in?", session_id="lc")
    assert ans.mode == "llm" and ans.tool_calls == ["entity_report"]
    assert "07:45" in ans.text and 20 in ans.evidence
    # the tool result was fed back to the model
    tool_msgs = [m for m in model.seen[1] if m.type == "tool"]
    assert '"entries_total": 2' in tool_msgs[0].content
    # the system prompt carries the hierarchical context
    system = model.seen[0][0].content
    assert "## ALERTS" in system and "## ENTITIES" in system and "Blue Ford F-150" in system

    # follow-up keeps the conversation history
    model.responses.append(AIMessage(content="It left at 14:10."))
    agent.ask("When did it leave?", session_id="lc")
    assert any(m.type == "human" and "blue truck" in m.content for m in model.seen[-1])


def test_langchain_tool_errors_are_returned_to_model(day_run):
    p, _ = day_run
    model = FakeToolChatModel(responses=[
        AIMessage(content="", tool_calls=[{"name": "search_frames", "args": {"time_from": "99:99"}, "id": "c1"}]),
        AIMessage(content="That time is invalid."),
    ])
    agent = SecurityAnalystAgent(p.index, p.map, chat_model=model)
    agent.ask("frames at 99:99", session_id="err")
    tool_msg = [m for m in model.seen[1] if m.type == "tool"][0]
    assert tool_msg.content.startswith("ERROR")


def test_llm_failure_falls_back_to_offline(day_run):
    p, _ = day_run
    agent = SecurityAnalystAgent(p.index, p.map, chat_model=FakeToolChatModel(fail=True))
    ans = agent.ask("How many times did the blue F150 enter?")
    assert ans.mode == "offline-fallback" and "entered 2 time(s)" in ans.text


def test_context_is_bounded(day_run):
    p, _ = day_run
    agent = SecurityAnalystAgent(p.index, p.map, context_max_chars=1500)
    ctx = agent.context_fn("blue truck")
    assert len(ctx) <= 1700 and "## ALERTS" in ctx


def test_tools_parse_targets(day_run):
    p, _ = day_run
    t = AnalystTools(p.index, p.map)
    assert t.parse_target("the blue F150") == {"category": "vehicle", "object_type": "truck", "color": "blue",
                                               "make": "Ford", "model": "F-150"}
    assert t.parse_target("any people?") == {"category": "person"}
    assert [e["label"] for e in t.find_entities("VEH-002")] == ["Blue Ford F-150"]


def test_tool_schemas_convert_to_provider_formats(day_run):
    """bind_tools() on OpenAI/Anthropic/Ollama models converts tools with these helpers."""
    from langchain_core.utils.function_calling import convert_to_openai_tool

    from dsa.agent.llm_agent import build_langchain_tools

    p, _ = day_run
    tools = build_langchain_tools(AnalystTools(p.index, p.map))
    specs = [convert_to_openai_tool(t) for t in tools]
    names = {s["function"]["name"] for s in specs}
    assert names == {"search_frames", "semantic_search", "list_alerts", "entity_report", "list_objects", "timeline",
                     "drone_status", "summarize", "recommend"}
    search = next(s for s in specs if s["function"]["name"] == "search_frames")["function"]["parameters"]
    assert {"object_type", "color", "zone", "time_from", "time_to", "limit"} <= set(search["properties"])
    assert next(s for s in specs if s["function"]["name"] == "entity_report")["function"]["parameters"][
        "required"] == ["description"]
    # tools are directly invocable with JSON args, as a provider would send them
    out = next(t for t in tools if t.name == "search_frames").invoke({"object_type": "truck", "limit": 2})
    assert '"frame_id": 20' in out
