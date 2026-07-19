"""Unit tests for the shared Kie.ai client (tools/_kie_client.py).

All network calls are stubbed — no real Kie.ai traffic.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from tools import _kie_client as kie


class _FakeResponse:
    def __init__(self, status_code: int = 200, body: dict[str, Any] | None = None, content: bytes = b""):
        self.status_code = status_code
        self._body = body or {}
        self.content = content

    def json(self) -> dict[str, Any]:
        return self._body

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class _FakeRequests:
    """Replays a scripted sequence of responses and records calls."""

    def __init__(self, responses: list[_FakeResponse]):
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def request(self, method, url, headers=None, json=None, params=None, timeout=None):
        self.calls.append({
            "method": method, "url": url, "headers": headers,
            "json": json, "params": params,
        })
        return self.responses.pop(0)

    def get(self, url, timeout=None):
        self.calls.append({"method": "GET", "url": url})
        return self.responses.pop(0)


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr(kie.time, "sleep", lambda _s: None)


def test_create_task_returns_task_id(monkeypatch):
    fake = _FakeRequests([
        _FakeResponse(body={"code": 200, "msg": "success", "data": {"taskId": "task_123"}}),
    ])
    monkeypatch.setattr(kie, "requests", fake)

    task_id = kie.create_task("kling/v2-1-master-text-to-video", {"prompt": "hi"}, "key")

    assert task_id == "task_123"
    call = fake.calls[0]
    assert call["url"] == kie.CREATE_TASK_URL
    assert call["headers"]["Authorization"] == "Bearer key"
    assert call["json"]["model"] == "kling/v2-1-master-text-to-video"
    assert call["json"]["input"] == {"prompt": "hi"}


def test_create_task_raises_on_error_code(monkeypatch):
    fake = _FakeRequests([
        _FakeResponse(body={"code": 401, "msg": "invalid api key"}),
    ])
    monkeypatch.setattr(kie, "requests", fake)

    with pytest.raises(kie.KieError, match="invalid api key"):
        kie.create_task("kling/v2-1-master-text-to-video", {"prompt": "hi"}, "bad-key")


def test_request_retries_on_429_then_succeeds(monkeypatch):
    fake = _FakeRequests([
        _FakeResponse(status_code=429),
        _FakeResponse(status_code=429),
        _FakeResponse(body={"code": 200, "data": {"taskId": "t"}}),
    ])
    monkeypatch.setattr(kie, "requests", fake)

    assert kie.create_task("m", {}, "key") == "t"
    assert len(fake.calls) == 3


def test_poll_task_waits_then_returns_success(monkeypatch):
    result_json = json.dumps({"resultUrls": ["https://cdn.example/video.mp4"]})
    fake = _FakeRequests([
        _FakeResponse(body={"code": 200, "data": {"taskId": "t", "state": "generating"}}),
        _FakeResponse(body={"code": 200, "data": {"taskId": "t", "state": "success", "resultJson": result_json}}),
    ])
    monkeypatch.setattr(kie, "requests", fake)

    record = kie.poll_task("t", "key", timeout=60, interval=0)

    assert record["state"] == "success"
    assert kie.result_urls(record) == ["https://cdn.example/video.mp4"]


def test_poll_task_raises_on_fail_state(monkeypatch):
    fake = _FakeRequests([
        _FakeResponse(body={"code": 200, "data": {
            "taskId": "t", "state": "fail", "failCode": "500", "failMsg": "content policy",
        }}),
    ])
    monkeypatch.setattr(kie, "requests", fake)

    with pytest.raises(kie.KieTaskFailed, match="content policy"):
        kie.poll_task("t", "key", timeout=60, interval=0)


def test_result_urls_handles_missing_and_dict_forms():
    assert kie.result_urls({}) == []
    assert kie.result_urls({"resultJson": {"resultUrls": ["a"]}}) == ["a"]


def test_veo_poll_success_flag_and_urls(monkeypatch):
    fake = _FakeRequests([
        _FakeResponse(body={"code": 200, "data": {"successFlag": 0}}),
        _FakeResponse(body={"code": 200, "data": {
            "successFlag": 1,
            "response": {"resultUrls": ["https://cdn.example/veo.mp4"]},
        }}),
    ])
    monkeypatch.setattr(kie, "requests", fake)

    data = kie.veo_poll("t", "key", timeout=60, interval=0)

    assert kie.veo_result_urls(data) == ["https://cdn.example/veo.mp4"]


def test_veo_poll_raises_on_failure_flags(monkeypatch):
    fake = _FakeRequests([
        _FakeResponse(body={"code": 200, "data": {
            "successFlag": 2, "errorCode": "E1", "errorMessage": "quota exceeded",
        }}),
    ])
    monkeypatch.setattr(kie, "requests", fake)

    with pytest.raises(kie.KieTaskFailed, match="quota exceeded"):
        kie.veo_poll("t", "key", timeout=60, interval=0)


def test_veo_result_urls_fallback_order_and_json_strings():
    data = {"response": {"resultUrls": None, "fullResultUrls": '["https://a/full.mp4"]'}}
    assert kie.veo_result_urls(data) == ["https://a/full.mp4"]
    assert kie.veo_result_urls({"response": {}}) == []


def test_upload_file_returns_file_url(monkeypatch, tmp_path):
    img = tmp_path / "frame.png"
    img.write_bytes(b"\x89PNG fake")
    fake = _FakeRequests([
        _FakeResponse(body={"code": 200, "data": {"fileUrl": "https://files.kie/frame.png"}}),
    ])
    monkeypatch.setattr(kie, "requests", fake)

    url = kie.upload_file(str(img), "key")

    assert url == "https://files.kie/frame.png"
    sent = fake.calls[0]["json"]
    assert sent["fileName"] == "frame.png"
    assert sent["base64Data"].startswith("data:image/png;base64,")


def test_upload_file_missing_path_raises():
    with pytest.raises(FileNotFoundError):
        kie.upload_file("/nonexistent/file.png", "key")


def test_download_binary_writes_output(monkeypatch, tmp_path):
    fake = _FakeRequests([_FakeResponse(content=b"MP4DATA")])
    monkeypatch.setattr(kie, "requests", fake)

    out = tmp_path / "nested" / "out.mp4"
    kie.download_binary("https://cdn.example/v.mp4", out)

    assert out.read_bytes() == b"MP4DATA"
