"""Wiring: builds the pipeline, agent and LLM backend from settings.

Shared by the CLI and the REST API so both behave identically.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Optional

from .agent import SecurityAnalystAgent
from .config import Settings, get_settings
from .llm import build_chat_model, describe_backend
from .pipeline import JsonlSink, RunStats, SecurityPipeline
from .simulation import build_packets, load_scenario


@dataclass
class Runtime:
    settings: Settings
    pipeline: SecurityPipeline
    agent: SecurityAnalystAgent
    chat_model: object = None

    @property
    def backend(self) -> str:
        return describe_backend(self.chat_model)

    @classmethod
    def create(cls, settings: Optional[Settings] = None, reset: bool = False) -> Runtime:
        settings = settings or get_settings()
        chat_model = build_chat_model(settings)
        pipeline = SecurityPipeline.from_settings(settings, reset=reset, chat_model=chat_model)
        agent = SecurityAnalystAgent(pipeline.index, pipeline.map, chat_model=chat_model,
                                     context_max_chars=settings.context_max_chars)
        return cls(settings, pipeline, agent, chat_model)

    def run_scenario(self, path: Optional[str | Path] = None, day: Optional[date] = None, realtime: bool = False,
                     speed: float = 60.0, on_result=None, write_jsonl: bool = True) -> RunStats:
        scenario = load_scenario(path or self.settings.scenario_path, day=day)
        packets = build_packets(scenario, self.pipeline.map)
        sink = None
        if write_jsonl:
            sink = JsonlSink(self.settings.log_dir / "events.jsonl")
            self.pipeline.add_sink(sink)
        try:
            stats = self.pipeline.run(packets, realtime=realtime, speed=speed, on_result=on_result)
        finally:
            if sink:
                sink.close()
                self.pipeline.sinks.remove(sink)
        self.agent.reset_sessions()
        return stats

    def reset(self) -> None:
        """Clear the index and all in-memory state (tracker, context, cooldowns)."""
        self.pipeline.index.clear()
        self.pipeline.tracker.__init__(self.pipeline.tracker.visit_gap, self.pipeline.tracker.dwell_gap)
        self.pipeline.context.reset()
        self.pipeline.engine.reset()
        self.agent.reset_sessions()
