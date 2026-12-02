"""Application settings.

Settings are read from environment variables (optionally loaded from a `.env`
file at the project root). Every setting has a safe default so the project
runs out of the box with no configuration and no API keys.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

try:  # python-dotenv is a soft dependency
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env", override=False)
except ImportError:  # pragma: no cover - only hit when dotenv is not installed
    pass


def _path(env: str, default: str) -> Path:
    raw = os.getenv(env, default)
    p = Path(raw).expanduser()
    return p if p.is_absolute() else PROJECT_ROOT / p


def _int(env: str, default: int) -> int:
    try:
        return int(os.getenv(env, str(default)))
    except ValueError:
        return default


@dataclass
class Settings:
    db_path: Path = field(default_factory=lambda: _path("DSA_DB_PATH", "data/dsa.db"))
    rules_path: Path = field(default_factory=lambda: _path("DSA_RULES_PATH", "config/alert_rules.yaml"))
    property_path: Path = field(default_factory=lambda: _path("DSA_PROPERTY_PATH", "config/property.yaml"))
    scenario_path: Path = field(
        default_factory=lambda: _path("DSA_SCENARIO_PATH", "data/scenarios/day_scenario.json")
    )
    log_dir: Path = field(default_factory=lambda: _path("DSA_LOG_DIR", "logs"))

    # Perception: "text" (offline rule-based parser) or "llm" (LLM structured extraction)
    analyzer: str = field(default_factory=lambda: os.getenv("DSA_ANALYZER", "text").lower())

    # Agent LLM: none | openai | anthropic | ollama
    llm_provider: str = field(default_factory=lambda: os.getenv("DSA_LLM_PROVIDER", "none").lower())
    llm_model: str = field(default_factory=lambda: os.getenv("DSA_LLM_MODEL", ""))
    llm_temperature: float = field(default_factory=lambda: float(os.getenv("DSA_LLM_TEMPERATURE", "0")))

    # VLM captioner used for real video (optional extra dependencies)
    vlm_model: str = field(
        default_factory=lambda: os.getenv("DSA_VLM_MODEL", "Salesforce/blip-image-captioning-base")
    )

    # Tracking / context
    visit_gap_minutes: int = field(default_factory=lambda: _int("DSA_VISIT_GAP_MIN", 30))
    dwell_gap_seconds: int = field(default_factory=lambda: _int("DSA_DWELL_GAP_SEC", 300))
    context_max_chars: int = field(default_factory=lambda: _int("DSA_CONTEXT_MAX_CHARS", 6000))

    def ensure_dirs(self) -> None:
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)


def get_settings(**overrides) -> Settings:
    """Build settings from the environment, applying explicit overrides."""
    s = Settings()
    for key, value in overrides.items():
        if value is None:
            continue
        if not hasattr(s, key):
            raise AttributeError(f"Unknown setting: {key}")
        current = getattr(s, key)
        if isinstance(current, Path) and not isinstance(value, Path):
            value = Path(value) if str(value) == ":memory:" else _resolve(value)
        setattr(s, key, value)
    return s


def _resolve(value: str | Path) -> Path:
    p = Path(value).expanduser()
    return p if p.is_absolute() else (Path.cwd() / p)
