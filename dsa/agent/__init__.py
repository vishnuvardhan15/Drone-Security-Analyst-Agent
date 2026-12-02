"""Security Analyst Agent facade.

`SecurityAnalystAgent` picks the LangChain/LLM agent when a chat model is
configured and the offline agent otherwise. If an LLM call fails at run
time (network, quota, invalid key) the same question is answered by the
offline agent, so the user always gets a grounded answer.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Optional

from ..context import ContextManager
from ..indexing import FrameIndex
from ..property import PropertyMap
from . import recommender, summarizer
from .offline import AgentAnswer, ConversationMemory, OfflineAnalystAgent
from .tools import AnalystTools

log = logging.getLogger(__name__)


class SecurityAnalystAgent:
    def __init__(self, index: FrameIndex, property_map: PropertyMap, chat_model=None,
                 context_fn: Optional[Callable[[str], str]] = None, context_max_chars: int = 6000):
        self.index = index
        self.map = property_map
        self.tools = AnalystTools(index, property_map)
        self.offline = OfflineAnalystAgent(self.tools)
        self._memories: dict[str, ConversationMemory] = {}
        self._histories: dict[str, list] = {}
        self._lock = threading.Lock()
        self._ctx_cache: tuple[int, Optional[ContextManager]] = (-1, None)
        self.context_max_chars = context_max_chars
        self.context_fn = context_fn or self._context_from_index
        self.llm = None
        if chat_model is not None:
            from .llm_agent import LLMAnalystAgent

            self.llm = LLMAnalystAgent(chat_model, self.tools, self.context_fn)

    @property
    def mode(self) -> str:
        return "llm" if self.llm else "offline"

    def ask(self, question: str, session_id: str = "default") -> AgentAnswer:
        with self._lock:
            memory = self._memories.setdefault(session_id, ConversationMemory())
            history = self._histories.setdefault(session_id, [])
        if self.llm is not None:
            try:
                text, calls, evidence = self.llm.ask(question, history)
                return AgentAnswer(text=text, intent="llm", mode="llm", evidence=evidence, tool_calls=calls)
            except Exception as exc:  # noqa: BLE001
                log.warning("LLM agent failed (%s); answering offline", exc)
                ans = self.offline.ask(question, memory)
                ans.mode = "offline-fallback"
                return ans
        return self.offline.ask(question, memory)

    def summary(self, detailed: bool = False) -> str:
        return summarizer.detailed(self.tools) if detailed else summarizer.one_sentence(self.tools)

    def recommendations(self) -> list[dict]:
        return recommender.recommend(self.tools)

    def reset_sessions(self) -> None:
        with self._lock:
            self._memories.clear()
            self._histories.clear()

    def _context_from_index(self, question: str) -> str:
        version, cm = self._ctx_cache
        if cm is None or version != self.index.version:
            cm = ContextManager.from_index(self.index, self.map, max_chars=self.context_max_chars)
            self._ctx_cache = (self.index.version, cm)
        return cm.build(self.index.entities(), question)


__all__ = ["AgentAnswer", "AnalystTools", "ConversationMemory", "SecurityAnalystAgent"]
