"""Shared Kie.ai API client helpers.

Kie.ai (https://kie.ai) is a pay-as-you-go multi-model gateway. A single
KIE_API_KEY unlocks Kling, Hailuo (MiniMax), Seedance, Veo, Sora 2, and Wan
cloud video generation, plus Suno music and ElevenLabs TTS routes.

OpenMontage tools use two Kie API surfaces:

1. Unified jobs API (most marketplace models):
     POST https://api.kie.ai/api/v1/jobs/createTask
       {"model": "<family>/<model-slug>", "input": {...}}
     GET  https://api.kie.ai/api/v1/jobs/recordInfo?taskId=...
   Task states: waiting / queuing / generating / success / fail.
   Result URLs live in record["resultJson"], a JSON-encoded string of the
   form {"resultUrls": ["https://..."]}. Result URLs expire after 24 hours —
   always download immediately.

2. Dedicated Veo API:
     POST https://api.kie.ai/api/v1/veo/generate
     GET  https://api.kie.ai/api/v1/veo/record-info?taskId=...
   Status via data["successFlag"]: 0=generating, 1=success, 2/3=failed.
   Result URLs live in data["response"]["resultUrls"] (or fullResultUrls).

File uploads (for image-to-video local inputs) go through Kie's File Upload
API at https://kieai.redpandaai.co — the returned data["fileUrl"] is then
passed as the model's image_url input.

Rate limit: 20 new generation requests per 10 seconds by default. All
requests retry HTTP 429 with exponential backoff.

Model slugs evolve — verify against https://docs.kie.ai before adding new
entries to a tool's model map.
"""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import time
from pathlib import Path
from typing import Any

import requests

KIE_API_BASE = "https://api.kie.ai"
CREATE_TASK_URL = f"{KIE_API_BASE}/api/v1/jobs/createTask"
RECORD_INFO_URL = f"{KIE_API_BASE}/api/v1/jobs/recordInfo"
VEO_GENERATE_URL = f"{KIE_API_BASE}/api/v1/veo/generate"
VEO_RECORD_INFO_URL = f"{KIE_API_BASE}/api/v1/veo/record-info"
VEO_1080P_URL = f"{KIE_API_BASE}/api/v1/veo/get-1080p-video"
FILE_UPLOAD_BASE64_URL = "https://kieai.redpandaai.co/api/file-base64-upload"

KIE_KEY_ENV = "KIE_API_KEY"
INSTALL_INSTRUCTIONS = (
    "Set KIE_API_KEY to your Kie.ai API key.\n"
    "  Get one at https://kie.ai (API Keys section)"
)

# Non-terminal task states on the unified jobs API.
PENDING_STATES = {"waiting", "queuing", "generating"}


class KieError(RuntimeError):
    """Kie.ai API returned an error response."""


class KieTaskFailed(KieError):
    """A Kie.ai generation task reached the `fail` state."""


def kie_api_key() -> str | None:
    return os.environ.get(KIE_KEY_ENV)


def _headers(api_key: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }


def _request(
    method: str,
    url: str,
    api_key: str,
    *,
    json_payload: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
    timeout: int = 30,
    max_attempts: int = 5,
) -> dict[str, Any]:
    """HTTP request with exponential backoff on 429 (20 req / 10 s limit)."""
    delay = 2.0
    for attempt in range(max_attempts):
        resp = requests.request(
            method,
            url,
            headers=_headers(api_key),
            json=json_payload,
            params=params,
            timeout=timeout,
        )
        if resp.status_code == 429:
            if attempt == max_attempts - 1:
                break
            time.sleep(delay)
            delay *= 2
            continue
        resp.raise_for_status()
        return resp.json()
    raise KieError(f"Kie.ai rate limit persisted after {max_attempts} attempts: {url}")


def _check_code(body: dict[str, Any], context: str) -> dict[str, Any]:
    if body.get("code") != 200:
        raise KieError(f"{context} failed: code={body.get('code')} msg={body.get('msg')}")
    return body.get("data") or {}


# ---------------------------------------------------------------------------
# Unified jobs API (marketplace models: kling/*, hailuo/*, bytedance/*, ...)
# ---------------------------------------------------------------------------

def create_task(
    model: str,
    input_payload: dict[str, Any],
    api_key: str,
    callback_url: str | None = None,
) -> str:
    """Submit a generation task. Returns the taskId."""
    payload: dict[str, Any] = {"model": model, "input": input_payload}
    if callback_url:
        payload["callBackUrl"] = callback_url
    body = _request("POST", CREATE_TASK_URL, api_key, json_payload=payload)
    data = _check_code(body, f"createTask({model})")
    task_id = data.get("taskId")
    if not task_id:
        raise KieError(f"createTask({model}) returned no taskId: {body}")
    return task_id


def get_record(task_id: str, api_key: str) -> dict[str, Any]:
    body = _request("GET", RECORD_INFO_URL, api_key, params={"taskId": task_id})
    return _check_code(body, f"recordInfo({task_id})")


def poll_task(
    task_id: str,
    api_key: str,
    timeout: float = 1200.0,
    interval: float = 5.0,
) -> dict[str, Any]:
    """Poll the unified jobs API until the task is terminal.

    Returns the record data on success. Raises KieTaskFailed on `fail`,
    KieError on timeout.
    """
    deadline = time.time() + timeout
    while True:
        record = get_record(task_id, api_key)
        state = record.get("state", "")
        if state == "success":
            return record
        if state == "fail":
            raise KieTaskFailed(
                f"Kie task {task_id} failed: "
                f"[{record.get('failCode', '')}] {record.get('failMsg', 'unknown error')}"
            )
        if state and state not in PENDING_STATES:
            raise KieError(f"Kie task {task_id} returned unknown state: {state!r}")
        if time.time() >= deadline:
            raise KieError(f"Kie task {task_id} timed out after {timeout}s (state={state!r})")
        time.sleep(interval)


def result_urls(record: dict[str, Any]) -> list[str]:
    """Extract result URLs from a successful unified-API record."""
    raw = record.get("resultJson")
    if not raw:
        return []
    parsed = json.loads(raw) if isinstance(raw, str) else raw
    urls = parsed.get("resultUrls") or []
    return [u for u in urls if u]


# ---------------------------------------------------------------------------
# Dedicated Veo API
# ---------------------------------------------------------------------------

def veo_generate(payload: dict[str, Any], api_key: str) -> str:
    body = _request("POST", VEO_GENERATE_URL, api_key, json_payload=payload)
    data = _check_code(body, "veo/generate")
    task_id = data.get("taskId")
    if not task_id:
        raise KieError(f"veo/generate returned no taskId: {body}")
    return task_id


def veo_poll(
    task_id: str,
    api_key: str,
    timeout: float = 1200.0,
    interval: float = 10.0,
) -> dict[str, Any]:
    """Poll the Veo record-info endpoint until terminal.

    successFlag: 0=generating, 1=success, 2=failed, 3=generation failed.
    """
    deadline = time.time() + timeout
    while True:
        body = _request("GET", VEO_RECORD_INFO_URL, api_key, params={"taskId": task_id})
        data = _check_code(body, f"veo/record-info({task_id})")
        flag = data.get("successFlag")
        if flag == 1:
            return data
        if flag in (2, 3):
            raise KieTaskFailed(
                f"Kie Veo task {task_id} failed: "
                f"[{data.get('errorCode', '')}] {data.get('errorMessage', 'unknown error')}"
            )
        if time.time() >= deadline:
            raise KieError(f"Kie Veo task {task_id} timed out after {timeout}s")
        time.sleep(interval)


def veo_result_urls(data: dict[str, Any]) -> list[str]:
    """Extract result URLs from a successful Veo record."""
    response = data.get("response") or {}
    for key in ("resultUrls", "fullResultUrls", "originUrls"):
        urls = response.get(key)
        if isinstance(urls, str):
            # Some responses encode the array as a JSON string.
            try:
                urls = json.loads(urls)
            except (ValueError, TypeError):
                urls = [urls]
        if urls:
            return [u for u in urls if u]
    return []


# ---------------------------------------------------------------------------
# File upload (image-to-video local inputs)
# ---------------------------------------------------------------------------

def upload_file(path_str: str, api_key: str, upload_path: str = "openmontage") -> str:
    """Upload a local file via Kie's File Upload API. Returns the file URL.

    Uploaded files are temporary (~3 days) — meant to be referenced by a
    generation task right away.
    """
    path = Path(path_str)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    mime_type, _ = mimetypes.guess_type(path.name)
    if not mime_type:
        mime_type = "application/octet-stream"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    body = _request(
        "POST",
        FILE_UPLOAD_BASE64_URL,
        api_key,
        json_payload={
            "base64Data": f"data:{mime_type};base64,{encoded}",
            "uploadPath": upload_path,
            "fileName": path.name,
        },
        timeout=120,
    )
    data = _check_code(body, f"file upload ({path.name})")
    file_url = data.get("fileUrl") or data.get("downloadUrl")
    if not file_url:
        raise KieError(f"File upload returned no fileUrl: {body}")
    return file_url


def download_binary(url: str, output_path: Path, timeout: int = 300) -> Path:
    """Download a result file (URLs expire after 24h — call immediately)."""
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(resp.content)
    return output_path
