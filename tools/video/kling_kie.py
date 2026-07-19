"""Kling video generation via the Kie.ai gateway.

Same model family as the fal.ai path (tools/video/kling_video.py) —
if you have both FAL_KEY and KIE_API_KEY the scoring engine
deduplicates by provider=kling and picks whichever registers first.

Model slugs verified against https://docs.kie.ai/market (2026-07); Kling
v2.1 pro/standard are image-to-video only on Kie.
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

# (model_variant, operation) → Kie model slug. Combos absent from this map
# are not offered by Kie — execute() reports them with the supported list.
_MODEL_MAP = {
    ("v3-turbo", "text_to_video"): "kling/v3-turbo-text-to-video",
    ("v3-turbo", "image_to_video"): "kling/v3-turbo-image-to-video",
    ("v2.5-turbo/pro", "text_to_video"): "kling/v25-turbo-text-to-video-pro",
    ("v2.5-turbo/pro", "image_to_video"): "kling/v25-turbo-image-to-video-pro",
    ("v2.1/master", "text_to_video"): "kling/v2-1-master-text-to-video",
    ("v2.1/master", "image_to_video"): "kling/v2-1-master-image-to-video",
    ("v2.1/pro", "image_to_video"): "kling/v2-1-pro",
    ("v2.1/standard", "image_to_video"): "kling/v2-1-standard",
}


class KlingVideoKie(BaseTool):
    name = "kling_video_kie"
    version = "0.1.0"
    tier = ToolTier.GENERATE
    capability = "video_generation"
    provider = "kling"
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
        "cinematic_quality": True,
        "negative_prompt": True,
    }
    best_for = [
        "cinematic B-roll with highest visual fidelity",
        "fluid motion and camera direction",
        "professional video clips",
    ]
    not_good_for = ["budget-constrained projects", "offline generation", "quick iteration"]
    fallback_tools = ["kling_video", "minimax_video_kie", "veo_video_kie", "wan_video"]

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
                "enum": ["v3-turbo", "v2.5-turbo/pro", "v2.1/master", "v2.1/pro", "v2.1/standard"],
                "default": "v3-turbo",
            },
            "duration": {
                "type": "string",
                "enum": ["5", "10"],
                "default": "5",
                "description": "Duration in seconds",
            },
            "aspect_ratio": {
                "type": "string",
                "enum": ["16:9", "9:16", "1:1"],
                "default": "16:9",
            },
            "resolution": {
                "type": "string",
                "enum": ["720p", "1080p"],
                "default": "1080p",
                "description": "Kie requires this field on every Kling createTask call",
            },
            "negative_prompt": {"type": "string"},
            "cfg_scale": {"type": "number", "minimum": 0, "maximum": 1},
            "image_url": {"type": "string", "description": "Reference image URL for image_to_video"},
            "image_path": {"type": "string", "description": "Local reference image path for image_to_video (uploaded via Kie File Upload API)"},
            "output_path": {"type": "string"},
        },
    }

    resource_profile = ResourceProfile(
        cpu_cores=1, ram_mb=512, vram_mb=0, disk_mb=500, network_required=True
    )
    retry_policy = RetryPolicy(max_retries=2, retryable_errors=["rate_limit", "timeout"])
    idempotency_key_fields = ["prompt", "model_variant", "operation", "duration"]
    side_effects = ["writes video file to output_path", "calls Kie.ai API"]
    user_visible_verification = ["Watch generated clip for motion coherence and visual quality"]

    def _get_api_key(self) -> str | None:
        return kie.kie_api_key()

    def get_status(self) -> ToolStatus:
        if self._get_api_key():
            return ToolStatus.AVAILABLE
        return ToolStatus.UNAVAILABLE

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        # Approximate Kie credit pricing — recheck at https://kie.ai/pricing.
        variant = inputs.get("model_variant", "v3-turbo")
        duration = int(inputs.get("duration", "5"))
        if "master" in variant:
            return 0.30 * (duration / 5)
        if "v3-turbo" in variant or "v2.5" in variant:
            return 0.35 * (duration / 5)
        if "pro" in variant:
            return 0.20 * (duration / 5)
        return 0.10 * (duration / 5)  # standard

    def estimate_runtime(self, inputs: dict[str, Any]) -> float:
        return 120.0  # ~2 minutes typical

    def _resolve_model(self, variant: str, operation: str) -> str | None:
        return _MODEL_MAP.get((variant, operation))

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        api_key = self._get_api_key()
        if not api_key:
            return ToolResult(
                success=False,
                error="KIE_API_KEY not set. " + self.install_instructions,
            )

        start = time.time()
        operation = inputs.get("operation", "text_to_video")
        variant = inputs.get("model_variant", "v3-turbo")
        model = self._resolve_model(variant, operation)
        if not model:
            supported = sorted({v for v, op in _MODEL_MAP if op == operation})
            return ToolResult(
                success=False,
                error=(
                    f"Kling variant {variant!r} does not support {operation} on Kie.ai. "
                    f"Variants supporting {operation}: {supported}"
                ),
            )

        # prompt / duration / aspect_ratio / resolution are all *required* by
        # Kie — omitting any one returns code=500 "This field is required".
        payload: dict[str, Any] = {
            "prompt": inputs["prompt"],
            "duration": inputs.get("duration", "5"),
            "aspect_ratio": inputs.get("aspect_ratio", "16:9"),
            "resolution": inputs.get("resolution", "1080p"),
        }
        if inputs.get("negative_prompt"):
            payload["negative_prompt"] = inputs["negative_prompt"]
        if inputs.get("cfg_scale") is not None:
            payload["cfg_scale"] = inputs["cfg_scale"]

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
                payload["image_url"] = image_url

            task_id = kie.create_task(model, payload, api_key)
            record = kie.poll_task(task_id, api_key)
            urls = kie.result_urls(record)
            if not urls:
                return ToolResult(
                    success=False,
                    error=f"Kling generation succeeded but returned no result URLs (task {task_id})",
                )

            output_path = Path(inputs.get("output_path", "kling_output.mp4"))
            kie.download_binary(urls[0], output_path)

        except Exception as e:
            return ToolResult(success=False, error=f"Kling video generation via Kie failed: {e}")

        from tools.video._shared import probe_output

        probed = probe_output(output_path)
        return ToolResult(
            success=True,
            data={
                "provider": "kling",
                "gateway": "kie",
                "model": model,
                "prompt": inputs["prompt"],
                "operation": operation,
                "aspect_ratio": inputs.get("aspect_ratio", "16:9"),
                "resolution": inputs.get("resolution", "1080p"),
                "output": str(output_path),
                "output_path": str(output_path),
                "format": "mp4",
                **probed,
            },
            artifacts=[str(output_path)],
            cost_usd=self.estimate_cost(inputs),
            duration_seconds=round(time.time() - start, 2),
            model=model,
        )
