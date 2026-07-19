"""ElevenLabs text-to-speech via the Kie.ai gateway.

Same voices and models as the direct path (tools/audio/elevenlabs_tts.py),
but billed against KIE_API_KEY alongside Kie's video models rather than a
separate ElevenLabs subscription. Useful when Kie is the only configured
gateway — it turns a 0-provider TTS situation into a premium one.

Runs on Kie's unified jobs API (createTask / recordInfo), so it reuses the
shared client in tools/_kie_client.py.

Model slugs verified against https://docs.kie.ai/market/elevenlabs (2026-07).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from tools import _kie_client as kie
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

_MODEL_MAP = {
    "eleven_multilingual_v2": "elevenlabs/text-to-speech-multilingual-v2",
    "eleven_turbo_v2_5": "elevenlabs/text-to-speech-turbo-2-5",
}

# Kie caps a single text-to-speech request at 5000 characters.
_MAX_TEXT_CHARS = 5000

# A narration-oriented subset of Kie's voice catalog. The full list is at
# https://docs.kie.ai/market/elevenlabs/text-to-speech-multilingual-v2 — any
# voice ID from it works; these are the ones worth reaching for by default.
# multilingual_v2 speaks French, so these serve FR and EN narration alike.
NARRATION_VOICES = {
    "benjamin": ("LruHrtVF6PSyGItzMNHS", "male", "deep, warm, calming"),
    "leon": ("MJ0RnG71ty4LH3dvNfSd", "male", "soothing and grounded"),
    "theodore": ("hqfrgApggtO1785R4Fsn", "male", "serene and grounded"),
    "hank": ("6F5Zhi321D3Oq7v1oNT4", "male", "deep and engaging narrator"),
    "brian": ("nPczCjzI2devNBz1zQrb", "male", "deep, resonant, comforting"),
    "johnny_kid": ("8JVbfL6oEdmuxKn5DK2C", "male", "serious and calm narrator"),
    "tom": ("DYkrAHD8iwork3YSUBbs", "male", "conversations and books"),
    "bella": ("hpp4J3VqNfWAUOO0d1Us", "female", "professional, bright, warm"),
    "cassidy": ("56AoDkrOh6qfVPDXZ7Pt", "female", "crisp, direct, clear"),
    "allison": ("1U02n4nD6AdIZ9CjF053", "female", "calm, soothing, meditative"),
}

# Deep/warm male narrator — the safest default for explainer voiceover.
_DEFAULT_VOICE = NARRATION_VOICES["benjamin"][0]


class ElevenLabsTTSKie(BaseTool):
    name = "elevenlabs_tts_kie"
    version = "0.1.0"
    tier = ToolTier.GENERATE
    capability = "tts"
    provider = "elevenlabs"
    stability = ToolStability.BETA
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.STOCHASTIC
    runtime = ToolRuntime.API

    dependencies = []
    install_instructions = kie.INSTALL_INSTRUCTIONS
    agent_skills = ["elevenlabs", "text-to-speech"]

    capabilities = ["text_to_speech", "multilingual_narration"]
    supports = {
        "voice_cloning": False,
        "multilingual": True,
        "offline": False,
        "native_audio": True,
        "speed_control": True,
    }
    best_for = [
        "natural-sounding narration in French and other non-English languages",
        "premium voiceover when Kie is the only configured gateway",
        "explainer and documentary narration",
    ]
    not_good_for = [
        "offline generation",
        "voice cloning (not exposed on the Kie route)",
        "sub-second stingers",
    ]
    fallback_tools = ["elevenlabs_tts", "openai_tts", "google_tts", "piper_tts"]

    input_schema = {
        "type": "object",
        "required": ["text"],
        # Field names mirror tools/audio/elevenlabs_tts.py so tts_selector can
        # route to either tool without adapting parameters.
        "properties": {
            "text": {
                "type": "string",
                "description": f"Text to speak (max {_MAX_TEXT_CHARS} characters)",
            },
            "voice_id": {
                "type": "string",
                "description": (
                    "ElevenLabs voice ID, or a NARRATION_VOICES key such as "
                    "'benjamin' or 'allison'. Defaults to Benjamin (deep, warm male)."
                ),
            },
            "model_id": {
                "type": "string",
                "enum": sorted(_MODEL_MAP),
                "default": "eleven_multilingual_v2",
                "description": "multilingual_v2 for non-English; turbo_v2_5 for speed",
            },
            "stability": {"type": "number", "minimum": 0, "maximum": 1, "default": 0.5},
            "similarity_boost": {"type": "number", "minimum": 0, "maximum": 1, "default": 0.75},
            "style": {"type": "number", "minimum": 0, "maximum": 1, "default": 0.0},
            "speed": {"type": "number", "minimum": 0.7, "maximum": 1.2, "default": 1.0},
            "language_code": {
                "type": "string",
                "description": "ISO 639-1 code. Honoured by turbo_v2_5 only.",
            },
            "output_path": {"type": "string"},
        },
    }

    resource_profile = ResourceProfile(
        cpu_cores=1, ram_mb=256, vram_mb=0, disk_mb=50, network_required=True
    )
    retry_policy = RetryPolicy(max_retries=2, retryable_errors=["rate_limit", "timeout"])
    idempotency_key_fields = ["text", "voice_id", "model_id", "speed"]
    side_effects = ["writes audio file to output_path", "calls Kie.ai API"]
    user_visible_verification = [
        "Listen for pronunciation, pacing, and that the accent matches the target language",
    ]

    def _get_api_key(self) -> str | None:
        return kie.kie_api_key()

    def get_status(self) -> ToolStatus:
        if self._get_api_key():
            return ToolStatus.AVAILABLE
        return ToolStatus.UNAVAILABLE

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        # Kie bills ElevenLabs per character; ~$0.20 per 1000 chars observed
        # 2026-07. Recheck at https://kie.ai/pricing.
        return round(len(inputs.get("text", "")) / 1000 * 0.20, 4)

    def estimate_runtime(self, inputs: dict[str, Any]) -> float:
        return 20.0

    @staticmethod
    def resolve_voice(voice: str | None) -> str:
        """Accept a friendly name from NARRATION_VOICES or a raw voice ID."""
        if not voice:
            return _DEFAULT_VOICE
        entry = NARRATION_VOICES.get(voice.strip().lower())
        return entry[0] if entry else voice

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        api_key = self._get_api_key()
        if not api_key:
            return ToolResult(
                success=False,
                error="KIE_API_KEY not set. " + self.install_instructions,
            )

        text = inputs.get("text", "")
        if not text.strip():
            return ToolResult(success=False, error="text is empty")
        if len(text) > _MAX_TEXT_CHARS:
            return ToolResult(
                success=False,
                error=(
                    f"text is {len(text)} characters; Kie caps a single request at "
                    f"{_MAX_TEXT_CHARS}. Split the narration into segments and "
                    f"concatenate the audio."
                ),
            )

        model_id = inputs.get("model_id", "eleven_multilingual_v2")
        model = _MODEL_MAP.get(model_id)
        if not model:
            return ToolResult(
                success=False,
                error=f"Unknown model_id {model_id!r}. Supported: {sorted(_MODEL_MAP)}",
            )

        voice_id = self.resolve_voice(inputs.get("voice_id"))

        payload: dict[str, Any] = {"text": text, "voice": voice_id}
        for key in ("stability", "similarity_boost", "style", "speed"):
            if inputs.get(key) is not None:
                payload[key] = inputs[key]
        # language_code is only honoured by the turbo model; sending it to
        # multilingual_v2 is silently ignored, so gate it to keep calls clean.
        if inputs.get("language_code") and model_id == "eleven_turbo_v2_5":
            payload["language_code"] = inputs["language_code"]

        start = time.time()
        try:
            task_id = kie.create_task(model, payload, api_key)
            record = kie.poll_task(task_id, api_key)
            urls = kie.result_urls(record)
            if not urls:
                return ToolResult(
                    success=False,
                    error=f"ElevenLabs TTS succeeded but returned no audio URL (task {task_id})",
                )

            output_path = Path(inputs.get("output_path", "elevenlabs_kie_output.mp3"))
            kie.download_binary(urls[0], output_path)
        except Exception as e:
            return ToolResult(success=False, error=f"ElevenLabs TTS via Kie failed: {e}")

        return ToolResult(
            success=True,
            data={
                "provider": "elevenlabs",
                "gateway": "kie",
                "model": model,
                "voice_id": voice_id,
                "characters": len(text),
                "output": str(output_path),
                "output_path": str(output_path),
                "format": "mp3",
            },
            artifacts=[str(output_path)],
            cost_usd=self.estimate_cost(inputs),
            duration_seconds=round(time.time() - start, 2),
            model=model,
        )
