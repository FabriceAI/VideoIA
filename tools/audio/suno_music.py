"""Suno AI music generation, via sunoapi.org or the Kie.ai gateway.

Generates full songs, instrumentals, and background music. Async flow:
submit a generation request, poll for completion, download the audio file.
Each request produces 2 tracks; the tool returns the first by default.

Both gateways expose the same endpoints (/generate, /generate/record-info),
so only the base URL, the key, and the result envelope differ — sunoapi.org
returns tracks at data.data, Kie at data.response.sunoData.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from tools.base_tool import (
    BaseTool,
    Determinism,
    ExecutionMode,
    ResourceProfile,
    RetryPolicy,
    ToolResult,
    ToolRuntime,
    ToolStability,
    ToolStatus,
    ToolTier,
)


class SunoMusic(BaseTool):
    name = "suno_music"
    version = "0.1.0"
    tier = ToolTier.GENERATE
    capability = "music_generation"
    provider = "suno"
    stability = ToolStability.BETA
    execution_mode = ExecutionMode.ASYNC
    determinism = Determinism.STOCHASTIC
    runtime = ToolRuntime.API

    dependencies = []  # checked dynamically via env var
    install_instructions = (
        "Set either of these environment variables:\n"
        "  SUNO_API_KEY — direct sunoapi.org key (https://sunoapi.org/api-key)\n"
        "  KIE_API_KEY  — Kie.ai key, which bundles Suno with its video models\n"
        "                 on one balance (https://kie.ai)\n"
        "SUNO_API_KEY takes precedence when both are set."
    )

    agent_skills = ["music"]

    capabilities = [
        "generate_background_music",
        "generate_song",
        "generate_instrumental",
    ]
    supports = {
        "instrumental": True,
        "vocals": True,
        "custom_lyrics": True,
        "style_control": True,
        "long_form": True,
    }
    best_for = [
        "full song generation with vocals and lyrics",
        "high-quality instrumental background music",
        "genre-specific music (any genre)",
        "longer tracks up to 8 minutes",
    ]
    not_good_for = [
        "sound effects (use ElevenLabs SFX instead)",
        "sub-10-second stingers (minimum ~30s generation)",
        "offline generation",
    ]

    fallback_tools = ["music_gen"]

    input_schema = {
        "type": "object",
        "required": ["prompt"],
        "properties": {
            "prompt": {
                "type": "string",
                "description": (
                    "In simple mode: a description of desired music (max 500 chars). "
                    "In custom mode: the exact lyrics to sing (max 3000 chars)."
                ),
            },
            "style": {
                "type": "string",
                "description": "Genre/style description, e.g. 'upbeat electronic pop'. Used in custom mode only (max 200 chars).",
            },
            "title": {
                "type": "string",
                "description": "Song title. Used in custom mode only (max 80 chars).",
            },
            "instrumental": {
                "type": "boolean",
                "default": True,
                "description": "True for instrumental only (no vocals), false for vocals.",
            },
            "custom_mode": {
                "type": "boolean",
                "default": False,
                "description": "False = simple mode (prompt is a description, lyrics auto-generated). True = custom mode (prompt is exact lyrics, style/title required).",
            },
            "model": {
                "type": "string",
                "enum": ["V4", "V4_5", "V5"],
                "default": "V4",
                "description": "Suno model version. V4 = 4min max, V4_5/V5 = 8min max.",
            },
            "output_path": {"type": "string"},
            "track_index": {
                "type": "integer",
                "default": 0,
                "enum": [0, 1],
                "description": "Which of the 2 generated tracks to return (0 or 1).",
            },
        },
    }

    resource_profile = ResourceProfile(
        cpu_cores=1, ram_mb=256, vram_mb=0, disk_mb=100, network_required=True
    )
    retry_policy = RetryPolicy(max_retries=2, retryable_errors=["rate_limit", "timeout"])
    idempotency_key_fields = ["prompt", "style", "instrumental", "model"]
    side_effects = ["writes audio file to output_path", "calls Suno API via sunoapi.org"]
    user_visible_verification = [
        "Listen to generated music for mood, genre accuracy, and quality",
    ]

    _BASE_URL = "https://api.sunoapi.org/api/v1"
    _KIE_BASE_URL = "https://api.kie.ai/api/v1"
    _NO_OP_CALLBACK_URL = "https://example.com/no-op-callback"
    _POLL_INTERVAL = 30  # seconds between status checks
    _MAX_WAIT = 300  # 5 minutes max wait

    def _gateway(self) -> tuple[str, str, str] | None:
        """Resolve (gateway, api_key, base_url).

        Suno is reachable through two gateways that share an identical URL
        shape (/generate + /generate/record-info). A direct sunoapi.org key
        wins when present; otherwise a Kie.ai key routes through Kie, which
        bundles Suno alongside its video models under one balance.
        """
        direct = os.environ.get("SUNO_API_KEY")
        if direct:
            return ("sunoapi", direct, self._BASE_URL)
        kie_key = os.environ.get("KIE_API_KEY")
        if kie_key:
            return ("kie", kie_key, self._KIE_BASE_URL)
        return None

    def _get_api_key(self) -> str | None:
        resolved = self._gateway()
        return resolved[1] if resolved else None

    def get_status(self) -> ToolStatus:
        if self._gateway():
            return ToolStatus.AVAILABLE
        return ToolStatus.UNAVAILABLE

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        # Suno credits cost $0.005 each; a generation is roughly 10 credits
        return 0.05

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        resolved = self._gateway()
        if not resolved:
            return ToolResult(
                success=False,
                error="No Suno API key. " + self.install_instructions,
            )
        gateway, api_key, base_url = resolved

        start = time.time()

        try:
            # Step 1: Submit generation request
            task_id = self._submit(inputs, api_key, base_url)

            # Step 2: Poll for completion
            result_data = self._poll(task_id, api_key, base_url)

            # Step 3: Download audio
            track_index = inputs.get("track_index", 0)
            tracks = self._extract_tracks(result_data)
            if not tracks:
                return ToolResult(success=False, error="Suno returned no tracks.")

            track = tracks[min(track_index, len(tracks) - 1)]
            # sunoapi.org returns snake_case; Kie returns camelCase.
            audio_url = track.get("audio_url") or track.get("audioUrl")
            if not audio_url:
                return ToolResult(success=False, error="No audio_url in Suno response.")

            output_path = self._download(audio_url, inputs, api_key)

        except Exception as e:
            return ToolResult(success=False, error=f"Suno generation failed: {e}")

        duration = round(time.time() - start, 2)

        return ToolResult(
            success=True,
            data={
                "provider": "suno",
                "gateway": gateway,
                "model": inputs.get("model", "V4"),
                "prompt": inputs["prompt"],
                "style": inputs.get("style"),
                "title": track.get("title", inputs.get("title")),
                "instrumental": inputs.get("instrumental", True),
                "duration_seconds": track.get("duration"),
                "output": str(output_path),
                "format": "mp3",
                "track_id": track.get("id"),
                "tracks_generated": len(tracks),
            },
            artifacts=[str(output_path)],
            cost_usd=self.estimate_cost(inputs),
            duration_seconds=duration,
            model=f"suno/{inputs.get('model', 'V4')}",
        )

    @staticmethod
    def _extract_tracks(result_data: dict) -> list[dict]:
        """Pull the track list out of either gateway's response shape.

        sunoapi.org nests them at data.data; Kie at data.response.sunoData.
        """
        tracks = result_data.get("data")
        if isinstance(tracks, list) and tracks:
            return tracks
        response = result_data.get("response") or {}
        if isinstance(response, dict):
            suno_data = response.get("sunoData")
            if isinstance(suno_data, list):
                return suno_data
        return []

    def _submit(self, inputs: dict[str, Any], api_key: str, base_url: str) -> str:
        """Submit a generation request and return the taskId."""
        import requests

        custom_mode = inputs.get("custom_mode", False)
        instrumental = inputs.get("instrumental", True)
        model = inputs.get("model", "V4")

        payload: dict[str, Any] = {
            "model": model,
            "customMode": custom_mode,
            "instrumental": instrumental,
            # We poll rather than wait on a webhook, so no real endpoint is
            # needed — but Kie rejects an empty callBackUrl with a 422, while
            # sunoapi.org accepts one. Send a syntactically valid placeholder.
            "callBackUrl": self._NO_OP_CALLBACK_URL,
        }

        if custom_mode:
            payload["prompt"] = inputs["prompt"]  # exact lyrics
            payload["style"] = inputs.get("style", "")
            payload["title"] = inputs.get("title", "")
        else:
            payload["prompt"] = inputs["prompt"][:500]  # description, max 500 chars

        response = requests.post(
            f"{base_url}/generate",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=30,
        )
        response.raise_for_status()
        data = response.json()

        # Both gateways answer HTTP 200 and signal failure in the body, so a
        # bare raise_for_status() would let a 422 through as a None deref.
        if data.get("code") not in (200, None):
            raise RuntimeError(
                f"Suno submit rejected: code={data.get('code')} msg={data.get('msg')}"
            )

        task_id = (data.get("data") or {}).get("taskId") or data.get("taskId")
        if not task_id:
            raise RuntimeError(f"No taskId in Suno response: {data}")

        return task_id

    def _poll(self, task_id: str, api_key: str, base_url: str) -> dict:
        """Poll for task completion and return the result data."""
        import requests

        elapsed = 0
        while elapsed < self._MAX_WAIT:
            time.sleep(self._POLL_INTERVAL)
            elapsed += self._POLL_INTERVAL

            response = requests.get(
                f"{base_url}/generate/record-info",
                params={"taskId": task_id},
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=30,
            )
            response.raise_for_status()
            result = response.json()

            status = result.get("data", {}).get("status") or result.get("status", "")

            if status == "SUCCESS":
                return result.get("data", result)
            elif status in (
                "CREATE_TASK_FAILED",
                "GENERATE_AUDIO_FAILED",
                "SENSITIVE_WORD_ERROR",
            ):
                raise RuntimeError(f"Suno generation failed with status: {status}")

            # PENDING, GENERATING, TEXT_SUCCESS, FIRST_SUCCESS — keep polling

        raise TimeoutError(
            f"Suno generation timed out after {self._MAX_WAIT}s (taskId: {task_id})"
        )

    def _download(self, audio_url: str, inputs: dict[str, Any], api_key: str) -> Path:
        """Download the audio file to the output path."""
        import requests

        output_path = Path(inputs.get("output_path", "suno_output.mp3"))
        output_path.parent.mkdir(parents=True, exist_ok=True)

        response = requests.get(audio_url, timeout=120)
        response.raise_for_status()
        output_path.write_bytes(response.content)

        return output_path
