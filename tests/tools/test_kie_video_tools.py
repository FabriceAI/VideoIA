"""Contract and routing tests for the Kie.ai video tools.

Covers the selector-dedup contract (same `provider` as the fal twin),
availability via KIE_API_KEY, model-map routing, and a mocked happy path.
No real network traffic.
"""

from __future__ import annotations

import pytest

from tools import _kie_client as kie
from tools.base_tool import ToolStatus
from tools.video.kling_kie import KlingVideoKie
from tools.video.kling_video import KlingVideo
from tools.video.minimax_kie import MinimaxVideoKie
from tools.video.minimax_video import MiniMaxVideo
from tools.video.seedance_kie import SeedanceVideoKie
from tools.video.seedance_video import SeedanceVideo
from tools.video.veo_kie import VeoVideoKie
from tools.video.veo_video import VeoVideo

KIE_TOOLS = [KlingVideoKie, MinimaxVideoKie, SeedanceVideoKie, VeoVideoKie]
TWINS = [
    (KlingVideoKie, KlingVideo),
    (MinimaxVideoKie, MiniMaxVideo),
    (SeedanceVideoKie, SeedanceVideo),
    (VeoVideoKie, VeoVideo),
]


@pytest.mark.parametrize("tool_cls", KIE_TOOLS)
def test_unavailable_without_key(tool_cls, monkeypatch):
    monkeypatch.delenv("KIE_API_KEY", raising=False)
    assert tool_cls().get_status() == ToolStatus.UNAVAILABLE


@pytest.mark.parametrize("tool_cls", KIE_TOOLS)
def test_available_with_key(tool_cls, monkeypatch):
    monkeypatch.setenv("KIE_API_KEY", "test-key")
    assert tool_cls().get_status() == ToolStatus.AVAILABLE


@pytest.mark.parametrize("kie_cls, fal_cls", TWINS)
def test_provider_matches_fal_twin_for_scoring_dedup(kie_cls, fal_cls):
    # The scoring engine deduplicates alternate routes by provider —
    # a mismatch would make both routes run side by side.
    assert kie_cls.provider == fal_cls.provider


@pytest.mark.parametrize("kie_cls, fal_cls", TWINS)
def test_fallback_chains_cross_link_twins(kie_cls, fal_cls):
    assert fal_cls.name in kie_cls.fallback_tools
    assert kie_cls.name in fal_cls().fallback_tools


@pytest.mark.parametrize("tool_cls", KIE_TOOLS)
def test_execute_without_key_fails_cleanly(tool_cls, monkeypatch):
    monkeypatch.delenv("KIE_API_KEY", raising=False)
    result = tool_cls().execute({"prompt": "a cat"})
    assert not result.success
    assert "KIE_API_KEY" in result.error


@pytest.mark.parametrize("tool_cls", KIE_TOOLS)
def test_estimate_cost_positive_for_defaults(tool_cls):
    assert tool_cls().estimate_cost({"prompt": "a cat"}) > 0


def test_kling_model_map_routes_variants():
    tool = KlingVideoKie()
    assert tool._resolve_model("v2.1/master", "text_to_video") == "kling/v2-1-master-text-to-video"
    assert tool._resolve_model("v3-turbo", "image_to_video") == "kling/v3-turbo-image-to-video"
    # v2.1 pro is image-to-video only on Kie
    assert tool._resolve_model("v2.1/pro", "text_to_video") is None


def test_kling_unsupported_combo_reports_supported_variants(monkeypatch):
    monkeypatch.setenv("KIE_API_KEY", "test-key")
    result = KlingVideoKie().execute({
        "prompt": "a cat",
        "operation": "text_to_video",
        "model_variant": "v2.1/pro",
    })
    assert not result.success
    assert "does not support text_to_video" in result.error
    assert "v2.1/master" in result.error


def test_minimax_rejects_overlong_prompt(monkeypatch):
    monkeypatch.setenv("KIE_API_KEY", "test-key")
    result = MinimaxVideoKie().execute({"prompt": "x" * 1501})
    assert not result.success
    assert "1500" in result.error


def test_minimax_hailuo_23_is_i2v_only(monkeypatch):
    monkeypatch.setenv("KIE_API_KEY", "test-key")
    result = MinimaxVideoKie().execute({
        "prompt": "a cat",
        "operation": "text_to_video",
        "model_variant": "hailuo-2.3/pro",
    })
    assert not result.success
    assert "does not support text_to_video" in result.error


def test_kling_execute_happy_path_mocked(monkeypatch, tmp_path):
    monkeypatch.setenv("KIE_API_KEY", "test-key")
    created = {}

    def fake_create_task(model, payload, api_key, callback_url=None):
        created["model"] = model
        created["payload"] = payload
        return "task_1"

    monkeypatch.setattr(kie, "create_task", fake_create_task)
    monkeypatch.setattr(kie, "poll_task", lambda task_id, api_key, **kw: {
        "state": "success",
        "resultJson": '{"resultUrls": ["https://cdn.example/clip.mp4"]}',
    })

    def fake_download(url, output_path, timeout=300):
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"MP4")
        return output_path

    monkeypatch.setattr(kie, "download_binary", fake_download)

    out = tmp_path / "clip.mp4"
    result = KlingVideoKie().execute({
        "prompt": "a cinematic cat",
        "model_variant": "v2.1/master",
        "duration": "5",
        "output_path": str(out),
    })

    assert result.success, result.error
    assert created["model"] == "kling/v2-1-master-text-to-video"
    assert created["payload"]["prompt"] == "a cinematic cat"
    assert out.read_bytes() == b"MP4"
    assert result.data["gateway"] == "kie"
    assert result.data["provider"] == "kling"


def test_seedance_duration_auto_omitted_and_int_forwarded(monkeypatch, tmp_path):
    monkeypatch.setenv("KIE_API_KEY", "test-key")
    payloads = []

    monkeypatch.setattr(kie, "create_task", lambda model, payload, api_key, **kw: (payloads.append(payload), "t")[1])
    monkeypatch.setattr(kie, "poll_task", lambda *a, **kw: {
        "state": "success", "resultJson": '{"resultUrls": ["https://cdn.example/s.mp4"]}',
    })
    monkeypatch.setattr(kie, "download_binary", lambda url, p, timeout=300: (p.parent.mkdir(parents=True, exist_ok=True), p.write_bytes(b"x"), p)[2])

    tool = SeedanceVideoKie()
    tool.execute({"prompt": "p", "duration": "auto", "output_path": str(tmp_path / "a.mp4")})
    assert "duration" not in payloads[0]

    tool.execute({"prompt": "p", "duration": "8", "output_path": str(tmp_path / "b.mp4")})
    assert payloads[1]["duration"] == 8


def test_veo_uses_dedicated_api(monkeypatch, tmp_path):
    monkeypatch.setenv("KIE_API_KEY", "test-key")
    sent = {}

    monkeypatch.setattr(kie, "veo_generate", lambda payload, api_key: (sent.update(payload), "t")[1])
    monkeypatch.setattr(kie, "veo_poll", lambda task_id, api_key, **kw: {
        "successFlag": 1,
        "response": {"resultUrls": ["https://cdn.example/veo.mp4"]},
    })
    monkeypatch.setattr(kie, "download_binary", lambda url, p, timeout=300: (p.parent.mkdir(parents=True, exist_ok=True), p.write_bytes(b"x"), p)[2])

    result = VeoVideoKie().execute({
        "prompt": "a dog",
        "model_variant": "veo3_fast",
        "output_path": str(tmp_path / "veo.mp4"),
    })

    assert result.success, result.error
    assert sent["model"] == "veo3_fast"
    assert sent["generationType"] == "TEXT_2_VIDEO"


def test_registry_discovers_kie_tools():
    from tools.tool_registry import registry

    registry.ensure_discovered()
    names = set(registry.list_all())
    expected = {"kling_video_kie", "minimax_video_kie", "seedance_video_kie", "veo_video_kie"}
    assert expected <= names, f"missing: {expected - names}"
