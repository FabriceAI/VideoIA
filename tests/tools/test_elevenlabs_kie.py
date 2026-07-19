"""ElevenLabs TTS routed through the Kie.ai gateway."""

from __future__ import annotations

import pytest

from tools.audio.elevenlabs_kie import (
    NARRATION_VOICES,
    ElevenLabsTTSKie,
)
from tools.base_tool import ToolStatus


@pytest.fixture
def tool():
    return ElevenLabsTTSKie()


def test_unavailable_without_kie_key(tool, monkeypatch):
    monkeypatch.delenv("KIE_API_KEY", raising=False)
    assert tool.get_status() == ToolStatus.UNAVAILABLE
    result = tool.execute({"text": "bonjour"})
    assert not result.success
    assert "KIE_API_KEY" in result.error


def test_available_with_kie_key(tool, monkeypatch):
    monkeypatch.setenv("KIE_API_KEY", "k")
    assert tool.get_status() == ToolStatus.AVAILABLE


def test_resolve_voice_accepts_friendly_name(tool):
    assert tool.resolve_voice("benjamin") == NARRATION_VOICES["benjamin"][0]
    assert tool.resolve_voice("BENJAMIN") == NARRATION_VOICES["benjamin"][0]


def test_resolve_voice_passes_through_raw_id(tool):
    assert tool.resolve_voice("EkK5I93UQWFDigLMpZcX") == "EkK5I93UQWFDigLMpZcX"


def test_resolve_voice_defaults_to_deep_male_narrator(tool):
    assert tool.resolve_voice(None) == NARRATION_VOICES["benjamin"][0]


def test_every_curated_voice_id_is_plausible():
    # ElevenLabs voice IDs are 20-character alphanumeric strings.
    for name, (voice_id, gender, _desc) in NARRATION_VOICES.items():
        assert len(voice_id) == 20, f"{name} has a malformed voice ID"
        assert voice_id.isalnum(), f"{name} has a malformed voice ID"
        assert gender in {"male", "female"}


def test_rejects_empty_text(tool, monkeypatch):
    monkeypatch.setenv("KIE_API_KEY", "k")
    result = tool.execute({"text": "   "})
    assert not result.success
    assert "empty" in result.error


def test_rejects_text_over_the_gateway_cap(tool, monkeypatch):
    monkeypatch.setenv("KIE_API_KEY", "k")
    result = tool.execute({"text": "a" * 5001})
    assert not result.success
    assert "5000" in result.error


def test_rejects_unknown_model_id(tool, monkeypatch):
    monkeypatch.setenv("KIE_API_KEY", "k")
    result = tool.execute({"text": "bonjour", "model_id": "eleven_v9"})
    assert not result.success
    assert "Unknown model_id" in result.error


def test_cost_scales_with_character_count(tool):
    cheap = tool.estimate_cost({"text": "a" * 100})
    dear = tool.estimate_cost({"text": "a" * 1000})
    assert dear > cheap > 0


def test_schema_mirrors_direct_elevenlabs_tool_for_selector_routing():
    """tts_selector passes the same keys to either tool, so they must match."""
    from tools.audio.elevenlabs_tts import ElevenLabsTTS

    shared = {"text", "voice_id", "model_id", "stability", "similarity_boost", "style", "speed", "output_path"}
    kie_props = set(ElevenLabsTTSKie.input_schema["properties"])
    direct_props = set(ElevenLabsTTS.input_schema["properties"])
    assert shared <= kie_props
    assert shared <= direct_props
