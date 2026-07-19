"""Google Veo video generation via the Kie.ai dedicated Veo API.

Same model family as the fal.ai path (tools/video/veo_video.py) —
if you have both FAL_KEY and KIE_API_KEY the scoring engine
deduplicates by provider=veo and picks whichever registers first.

Route differences vs fal: Kie's dedicated Veo API supports text_to_video and
image_to_video only (no reference_to_video / first_last_frame_to_video — use
the fal route for those). Models: veo3, veo3_fast, veo3_lite.

Endpoints verified against https://docs.kie.ai/veo3-api (2026-07):
  POST /api/v1/veo/generate       → data.taskId
  GET  /api/v1/veo/record-info    → data.successFlag (0/1/2/3),
                                    data.response.resultUrls
"""

from __future__ import annotations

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
from tools import _kie_client as kie


class VeoVideoKie(BaseTool):
    name = "veo_video_kie"
    version = "0.1.0"
    tier = ToolTier.GENERATE
    capability = "video_generation"
    provider = "veo"
    stability = ToolStability.BETA
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.STOCHASTIC
    runtime = ToolRuntime.API

    dependencies = []
    install_instructions = kie.INSTALL_INSTRUCTIONS
    agent_skills = ["ai-video-gen"]

    capabilities = ["text_to_video", "image_to_video"]
    supports = {
        "text_to_video": True,
        "image_to_video": True,
        "native_audio": True,
        "dialogue_generation": True,
        "ambient_sound": True,
    }
    best_for = [
        "videos with synchronized dialogue and audio",
        "cutting-edge quality from Google DeepMind",
        "ambient sound and music generation built in",
    ]
    not_good_for = [
        "budget projects",
        "offline generation",
        "reference_to_video / first_last_frame_to_video (use veo_video via fal)",
    ]
    fallback_tools = ["veo_video", "kling_video_kie", "minimax_video_kie", "wan_video"]

    input_schema = {
        "type": "object",
        "required": ["prompt"],
        "properties": {
            "prompt": {"type": "string"},
            "operation": {
                "type": "string",
                "enum": ["text_to_video", "image_to_video"],
                "default": "text_to_video",
            },
            "model_variant": {
                "type": "string",
                "enum": ["veo3", "veo3_fast", "veo3_lite"],
                "default": "veo3",
            },
            "duration": {
                "type": "integer",
                "default": 8,
                "description": "Duration in seconds",
            },
            "aspect_ratio": {
                "type": "string",
                "enum": ["16:9", "9:16"],
                "default": "16:9",
            },
            "resolution": {
                "type": "string",
                "enum": ["720p", "1080p"],
                "default": "1080p",
            },
            "image_url": {"type": "string", "description": "Reference image URL for image_to_video"},
            "image_path": {"type": "string", "description": "Local reference image path for image_to_video (uploaded via Kie File Upload API)"},
            "watermark": {"type": "string", "description": "Optional watermark text"},
            "enable_translation": {"type": "boolean", "default": True, "description": "Auto-translate non-English prompts"},
            "output_path": {"type": "string"},
        },
    }

    resource_profile = ResourceProfile(
        cpu_cores=1, ram_mb=512, vram_mb=0, disk_mb=500, network_required=True
    )
    retry_policy = RetryPolicy(max_retries=2, retryable_errors=["rate_limit", "timeout"])
    idempotency_key_fields = ["prompt", "model_variant", "operation", "duration"]
    side_effects = ["writes video file to output_path", "calls Kie.ai API"]
    user_visible_verification = [
        "Watch generated clip for visual quality and motion",
        "Listen for audio synchronization and quality",
    ]

    def _get_api_key(self) -> str | None:
        return kie.kie_api_key()

    def get_status(self) -> ToolStatus:
        if self._get_api_key():
            return ToolStatus.AVAILABLE
        return ToolStatus.UNAVAILABLE

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        # Approximate Kie credit pricing — recheck at https://kie.ai/pricing.
        variant = inputs.get("model_variant", "veo3")
        duration = int(inputs.get("duration", 8))
        per_second = {"veo3": 0.25, "veo3_fast": 0.05, "veo3_lite": 0.03}.get(variant, 0.25)
        return round(per_second * duration, 4)

    def estimate_runtime(self, inputs: dict[str, Any]) -> float:
        variant = inputs.get("model_variant", "veo3")
        if variant != "veo3":
            return 60.0
        return 150.0

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        api_key = self._get_api_key()
        if not api_key:
            return ToolResult(
                success=False,
                error="KIE_API_KEY not set. " + self.install_instructions,
            )

        start = time.time()
        operation = inputs.get("operation", "text_to_video")
        variant = inputs.get("model_variant", "veo3")

        payload: dict[str, Any] = {
            "prompt": inputs["prompt"],
            "model": variant,
        }
        if inputs.get("aspect_ratio"):
            payload["aspect_ratio"] = inputs["aspect_ratio"]
        if inputs.get("resolution"):
            payload["resolution"] = inputs["resolution"]
        if inputs.get("duration"):
            payload["duration"] = int(inputs["duration"])
        if inputs.get("watermark"):
            payload["watermark"] = inputs["watermark"]
        if inputs.get("enable_translation") is not None:
            payload["enableTranslation"] = inputs["enable_translation"]

        try:
            if operation == "image_to_video":
                image_url = inputs.get("image_url")
                if not image_url and inputs.get("image_path"):
                    image_url = kie.upload_file(inputs["image_path"], api_key)
                if not image_url:
                    return ToolResult(
                        success=False,
                        error="image_to_video requires image_url or image_path",
                    )
                payload["imageUrls"] = [image_url]
            else:
                payload["generationType"] = "TEXT_2_VIDEO"

            task_id = kie.veo_generate(payload, api_key)
            data = kie.veo_poll(task_id, api_key)
            urls = kie.veo_result_urls(data)
            if not urls:
                return ToolResult(
                    success=False,
                    error=f"Veo generation succeeded but returned no result URLs (task {task_id})",
                )

            output_path = Path(inputs.get("output_path", "veo_output.mp4"))
            kie.download_binary(urls[0], output_path)

        except Exception as e:
            return ToolResult(success=False, error=f"Veo video generation via Kie failed: {e}")

        from tools.video._shared import probe_output

        probed = probe_output(output_path)
        return ToolResult(
            success=True,
            data={
                "provider": "veo",
                "gateway": "kie",
                "model": variant,
                "prompt": inputs["prompt"],
                "operation": operation,
                "output": str(output_path),
                "output_path": str(output_path),
                "has_audio": True,
                "format": "mp4",
                **probed,
            },
            artifacts=[str(output_path)],
            cost_usd=self.estimate_cost(inputs),
            duration_seconds=round(time.time() - start, 2),
            model=f"kie/{variant}",
        )
