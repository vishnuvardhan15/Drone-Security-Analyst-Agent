"""Optional: runs the BLIP/CLIP adapters on tiny random models when torch + transformers are installed.

Skipped automatically on the core install (requirements-dev.txt)."""

import importlib.util

import pytest

from .conftest import ROOT

pytest.importorskip("torch")
pytest.importorskip("transformers")


def test_vlm_adapters_with_tiny_models():
    spec = importlib.util.spec_from_file_location("vlm_smoke", ROOT / "scripts" / "vlm_offline_smoke.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main() == 0
