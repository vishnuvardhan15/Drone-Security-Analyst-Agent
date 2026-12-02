"""Shared fixtures.

Every test uses an in-memory or temporary SQLite index and the real config
files from config/, so the tests exercise exactly what the demo runs.
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dsa.agent import SecurityAnalystAgent  # noqa: E402
from dsa.config import get_settings  # noqa: E402
from dsa.models import Frame  # noqa: E402
from dsa.perception.text_parser import TextFrameAnalyzer  # noqa: E402
from dsa.pipeline import SecurityPipeline  # noqa: E402
from dsa.property import PropertyMap  # noqa: E402
from dsa.simulation import build_packets, load_scenario  # noqa: E402

SCENARIO = ROOT / "data" / "scenarios" / "day_scenario.json"
TXT_SCENARIO = ROOT / "data" / "scenarios" / "assignment_sample.txt"


@pytest.fixture(scope="session")
def property_map() -> PropertyMap:
    return PropertyMap.load(ROOT / "config" / "property.yaml")


@pytest.fixture(scope="session")
def parser(property_map) -> TextFrameAnalyzer:
    return TextFrameAnalyzer(property_map)


@pytest.fixture
def parse(parser):
    def _parse(text: str, telemetry_zone: str | None = None):
        return parser.analyze(Frame(frame_id=1, ts=datetime(2026, 12, 1, 12, 0), description=text), telemetry_zone)
    return _parse


@pytest.fixture
def settings(tmp_path):
    return get_settings(db_path=":memory:", log_dir=str(tmp_path / "logs"), llm_provider="none", analyzer="text")


@pytest.fixture
def pipeline(settings) -> SecurityPipeline:
    return SecurityPipeline.from_settings(settings)


@pytest.fixture(scope="module")
def day_run(tmp_path_factory):
    """The full demo day processed once per test module (fast: ~50 ms)."""
    s = get_settings(db_path=":memory:", log_dir=str(tmp_path_factory.mktemp("logs")), llm_provider="none",
                     analyzer="text")
    p = SecurityPipeline.from_settings(s)
    packets = build_packets(load_scenario(SCENARIO), p.map)
    stats = p.run(packets)
    return p, stats


@pytest.fixture(scope="module")
def agent(day_run) -> SecurityAnalystAgent:
    p, _ = day_run
    return SecurityAnalystAgent(p.index, p.map)
