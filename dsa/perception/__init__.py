"""Perception layer: turns frames (text or images) into structured detections."""

from __future__ import annotations

import logging

from ..config import Settings
from ..property import PropertyMap
from .base import FrameAnalyzer
from .text_parser import TextFrameAnalyzer

log = logging.getLogger(__name__)


def build_analyzer(settings: Settings, property_map: PropertyMap, chat_model=None) -> FrameAnalyzer:
    """Pick the frame analyzer from settings ('text' or 'llm')."""
    text = TextFrameAnalyzer(property_map)
    if settings.analyzer == "llm":
        if chat_model is None:
            log.warning("DSA_ANALYZER=llm but no LLM is configured; using the offline text analyzer")
            return text
        from .llm_parser import LLMFrameAnalyzer

        return LLMFrameAnalyzer(chat_model, property_map, fallback=text)
    return text


__all__ = ["FrameAnalyzer", "TextFrameAnalyzer", "build_analyzer"]
