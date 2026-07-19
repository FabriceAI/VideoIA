"""Suno reaches its API through either sunoapi.org or the Kie.ai gateway."""

from __future__ import annotations

import pytest

from tools.audio.suno_music import SunoMusic
from tools.base_tool import ToolStatus


@pytest.fixture
def tool():
    return SunoMusic()


@pytest.fixture(autouse=True)
def _clear_keys(monkeypatch):
    monkeypatch.delenv("SUNO_API_KEY", raising=False)
    monkeypatch.delenv("KIE_API_KEY", raising=False)


def test_no_key_means_unavailable(tool):
    assert tool._gateway() is None
    assert tool.get_status() == ToolStatus.UNAVAILABLE


def test_direct_suno_key_routes_to_sunoapi(tool, monkeypatch):
    monkeypatch.setenv("SUNO_API_KEY", "direct-key")
    gateway, key, base_url = tool._gateway()
    assert (gateway, key) == ("sunoapi", "direct-key")
    assert base_url == "https://api.sunoapi.org/api/v1"
    assert tool.get_status() == ToolStatus.AVAILABLE


def test_kie_key_alone_routes_through_kie(tool, monkeypatch):
    monkeypatch.setenv("KIE_API_KEY", "kie-key")
    gateway, key, base_url = tool._gateway()
    assert (gateway, key) == ("kie", "kie-key")
    assert base_url == "https://api.kie.ai/api/v1"
    assert tool.get_status() == ToolStatus.AVAILABLE


def test_direct_key_wins_when_both_are_set(tool, monkeypatch):
    monkeypatch.setenv("SUNO_API_KEY", "direct-key")
    monkeypatch.setenv("KIE_API_KEY", "kie-key")
    assert tool._gateway()[0] == "sunoapi"


def test_extract_tracks_reads_sunoapi_envelope(tool):
    payload = {"data": [{"audio_url": "https://x/a.mp3"}]}
    assert tool._extract_tracks(payload) == [{"audio_url": "https://x/a.mp3"}]


def test_extract_tracks_reads_kie_envelope(tool):
    payload = {"response": {"sunoData": [{"audioUrl": "https://x/b.mp3"}]}}
    assert tool._extract_tracks(payload) == [{"audioUrl": "https://x/b.mp3"}]


def test_extract_tracks_handles_empty_and_malformed(tool):
    assert tool._extract_tracks({}) == []
    assert tool._extract_tracks({"data": []}) == []
    assert tool._extract_tracks({"response": None}) == []
    assert tool._extract_tracks({"response": {"sunoData": None}}) == []


def test_submit_sends_a_non_empty_callback_url(tool, monkeypatch):
    """Kie rejects an empty callBackUrl with a 422; sunoapi.org tolerates it."""
    captured = {}

    class _Resp:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {"code": 200, "data": {"taskId": "t1"}}

    def fake_post(url, headers=None, json=None, timeout=None):
        captured["payload"] = json
        return _Resp()

    import requests

    monkeypatch.setattr(requests, "post", fake_post)
    task_id = tool._submit({"prompt": "ambient"}, "key", "https://api.kie.ai/api/v1")
    assert task_id == "t1"
    assert captured["payload"]["callBackUrl"]


def test_submit_surfaces_body_level_error_codes(tool, monkeypatch):
    class _Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"code": 422, "msg": "Please enter callBackUrl.", "data": None}

    import requests

    monkeypatch.setattr(requests, "post", lambda *a, **k: _Resp())
    with pytest.raises(RuntimeError, match="422"):
        tool._submit({"prompt": "ambient"}, "key", "https://api.kie.ai/api/v1")
