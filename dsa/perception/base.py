"""Perception interface.

Every analyzer turns one frame (text description and/or image) into a list
of structured `Detection`s. The rest of the pipeline only depends on this
interface, so the offline parser, an LLM extractor or a VLM-based analyzer
can be swapped without touching tracking, alerting or indexing.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from ..models import Detection, Frame


class FrameAnalyzer(ABC):
    name: str = "base"

    @abstractmethod
    def analyze(self, frame: Frame, telemetry_zone: Optional[str] = None) -> list[Detection]:
        """Return the objects/activities visible in `frame`.

        `telemetry_zone` is the zone the drone was over when the frame was
        captured; analyzers use it when the description names no location.
        """
