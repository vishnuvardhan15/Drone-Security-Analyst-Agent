"""Factory for the optional LLM backend (LangChain chat models).

Supported providers (install the matching extra, see requirements-llm.txt):

=========  ==========================  ===========================
provider   package                     credentials
=========  ==========================  ===========================
openai     langchain-openai            OPENAI_API_KEY
anthropic  langchain-anthropic         ANTHROPIC_API_KEY
ollama     langchain-ollama            local Ollama server (no key)
none       -                           runs fully offline
=========  ==========================  ===========================

`build_chat_model` never raises for a missing package or key: it logs a
warning and returns None so callers fall back to the offline components.
"""

from __future__ import annotations

import logging
import os

from .config import Settings

log = logging.getLogger(__name__)

DEFAULT_MODELS = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-sonnet-5-5",
    "ollama": "llama3.1",
}


def build_chat_model(settings: Settings):  # -> Optional[BaseChatModel]
    provider = (settings.llm_provider or "none").lower()
    if provider in ("", "none", "offline"):
        return None
    model_name = settings.llm_model or DEFAULT_MODELS.get(provider, "")
    try:
        if provider == "openai":
            if not os.getenv("OPENAI_API_KEY"):
                raise RuntimeError("OPENAI_API_KEY is not set")
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(model=model_name, temperature=settings.llm_temperature)
        if provider == "anthropic":
            if not os.getenv("ANTHROPIC_API_KEY"):
                raise RuntimeError("ANTHROPIC_API_KEY is not set")
            from langchain_anthropic import ChatAnthropic

            return ChatAnthropic(model=model_name, temperature=settings.llm_temperature)
        if provider == "ollama":
            from langchain_ollama import ChatOllama

            base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
            return ChatOllama(model=model_name, temperature=settings.llm_temperature, base_url=base_url)
        raise RuntimeError(f"Unknown LLM provider '{provider}' (use openai, anthropic, ollama or none)")
    except ImportError as exc:
        log.warning("LLM provider '%s' unavailable (%s). Falling back to offline mode. "
                    "Install it with: pip install -r requirements-llm.txt", provider, exc)
    except Exception as exc:  # noqa: BLE001 - any config problem -> offline fallback
        log.warning("LLM provider '%s' not configured (%s). Falling back to offline mode.", provider, exc)
    return None


def describe_backend(model) -> str:
    if model is None:
        return "offline (rule-based)"
    name = getattr(model, "model_name", None) or getattr(model, "model", None) or type(model).__name__
    return f"{type(model).__name__}({name})"


__all__ = ["build_chat_model", "describe_backend", "DEFAULT_MODELS"]
