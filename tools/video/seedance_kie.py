"""Seedance 2.0 (ByteDance) video generation via the Kie.ai gateway.

Same model family as the fal.ai path (tools/video/seedance_video.py) and the
Replicate path (tools/video/seedance_replicate.py) — with several routes
configured the scoring engine deduplicates by provider=seedance and picks
whichever registers first.

Kie hosts three tiers: bytedance/seedance-2, seedance-2-fast, and
seedance-2-mini. Model slugs verified against https://docs.kie.ai/market
(2026-07).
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

_TIER_MODELS = {
    "standard": "bytedance/seedance-2",
    "fast": "bytedance/seedance-2-fast",
    "mini": "bytedance/seedance-2-mini",
}


class SeedanceVideoKie(BaseTool):
    name = "seedance_video_kie"
    version = "0.1.0"
    tier = ToolTier.GENERATE
    capability = "video_generation"
    provider = "seedance"
    stability = ToolStability.BETA
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.STOCHASTIC
    runtime = ToolRuntime.API

    dependencies = []
    install_instructions = kie.INSTALL_INSTRUCTIONS
    agent_skills = ["seedance-2-0", "ai-video-gen"]

    capabilities = ["text_to_video", "image_to_video", "reference_to_video"]
    supports = {
        "text_to_video": True,
        "image_to_video": True,
        "reference_to_video": True,
        "first_last_frame": True,
        "native_audio": True,
        "cinematic_quality": True,
        "camera_direction": True,
        "lip_sync": True,
        "multi_shot": True,
        "aspect_ratio": True,
    }
    best_for = [
        "preferred premium video gen when KIE_API_KEY is available",
        "cinematic trailers, teasers, and high-fidelity clips with native synchronized audio",
        "director-level camera control and multi-shot editing in a single generation",
        "lip-sync from quoted dialogue in prompts",
        "consistent character identity across shots",
    ]
    not_good_for = ["offline generation", "budget-constrained projects"]
    fallback_tools = ["seedance_video", "seedance_replicate", "veo_video_kie", "kling_video_kie", "minimax_video_kie"]
    quality_score = 0.95

    input_schema = {
        "type": "object",
        "required": ["prompt"],
        "properties": {
            "prompt": {"type": "string"},
            "operation": {
                "type": "string",
                "enum": ["text_to_video", "image_to_video", "reference_to_video"],
                "default": "text_to_video",
            },
            "model_tier": {
                "type": "string",
                "enum": ["standard", "fast", "mini"],
                "default": "standard",
            },
            "duration": {
                "type": "string",
                "enum": ["auto", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15"],
                "default": "auto",
            },
            "aspect_ratio": {
                "type": "string",
                "enum": ["adaptive", "21:9", "16:9", "4:3", "1:1", "3:4", "9:16"],
                "default": "adaptive",
            },
            "resolution": {
                "type": "string",
                "enum": ["480p", "720p", "1080p", "4k"],
                "default": "720p",
            },
            "generate_audio": {"type": "boolean", "default": True},
            "first_frame_url": {"type": "string", "description": "First-frame image URL for image_to_video"},
            "first_frame_path": {"type": "string", "description": "Local first-frame image path (uploaded via Kie File Upload API)"},
            "last_frame_url": {"type": "string", "description": "Optional last-frame image URL"},
            "reference_image_urls": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Reference image URLs for reference_to_video (max 9 combined with frames)",
            },
            "output_path": {"type": "string"},
        },
    }

    resource_profile = ResourceProfile(
        cpu_cores=1, ram_mb=512, vram_mb=0, disk_mb=500, network_required=True
    )
    retry_policy = RetryPolicy(max_retries=2, retryable_errors=["rate_limit", "timeout"])
    idempotency_key_fields = ["prompt", "model_tier", "operation", "duration", "resolution"]
    side_effects = ["writes video file to output_path", "calls Kie.ai API"]
    user_visible_verification = [
        "Watch generated clip for motion coherence and visual quality",
        "Listen for audio synchronization when generate_audio is enabled",
    ]

    def _get_api_key(self) -> str | None:
        return kie.kie_api_key()

    def get_status(self) -> ToolStatus:
        if self._get_api_key():
            return ToolStatus.AVAILABLE
        return ToolStatus.UNAVAILABLE

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        # Approximate Kie credit pricing — recheck at https://kie.ai/pricing.
        tier = inputs.get("model_tier", "standard")
        duration_raw = inputs.get("duration", "auto")
        duration = 5 if duration_raw == "auto" else int(duration_raw)
        per_second = {"standard": 0.12, "fast": 0.06, "mini": 0.03}.get(tier, 0.12)
        resolution = inputs.get("resolution", "720p")
        multiplier = {"480p": 0.6, "720p": 1.0, "1080p": 1.6, "4k": 3.0}.get(resolution, 1.0)
        return round(per_second * duration * multiplier, 4)

    def estimate_runtime(self, inputs: dict[str, Any]) -> float:
        return 180.0

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        api_key = self._get_api_key()
        if not api_key:
            return ToolResult(
                success=False,
                error="KIE_API_KEY not set. " + self.install_instructions,
            )

        start = time.time()
        operation = inputs.get("operation", "text_to_video")
        model = _TIER_MODELS[inputs.get("model_tier", "standard")]

        payload: dict[str, Any] = {"prompt": inputs["prompt"]}
        duration = inputs.get("duration", "auto")
        if duration and duration != "auto":
            payload["duration"] = int(duration)
        aspect_ratio = inputs.get("aspect_ratio")
        if aspect_ratio:
            payload["aspect_ratio"] = aspect_ratio
        if inputs.get("resolution"):
            payload["resolution"] = inputs["resolution"]
        if inputs.get("generate_audio") is not None:
            payload["generate_audio"] = inputs["generate_audio"]

        try:
            if operation == "image_to_video":
                first_frame = inputs.get("first_frame_url")
                if not first_frame and inputs.get("first_frame_path"):
                    first_frame = kie.upload_file(inputs["first_frame_path"], api_key)
                if not first_frame:
                    return ToolResult(
                        success=False,
                        error="image_to_video requires first_frame_url or first_frame_path",
                    )
                payload["first_frame_url"] = first_frame
                if inputs.get("last_frame_url"):
                    payload["last_frame_url"] = inputs["last_frame_url"]

            if operation == "reference_to_video":
                reference_urls = list(inputs.get("reference_image_urls") or [])
                if not reference_urls:
                    return ToolResult(
                        success=False,
                        error="reference_to_video requires reference_image_urls",
                    )
                payload["reference_image_urls"] = reference_urls

            task_id = kie.create_task(model, payload, api_key)
            record = kie.poll_task(task_id, api_key)
            urls = kie.result_urls(record)
            if not urls:
                return ToolResult(
                    success=False,
                    error=f"Seedance generation succeeded but returned no result URLs (task {task_id})",
                )

            output_path = Path(inputs.get("output_path", "seedance_output.mp4"))
            kie.download_binary(urls[0], output_path)

        except Exception as e:
            return ToolResult(success=False, error=f"Seedance video generation via Kie failed: {e}")

        from tools.video._shared import probe_output

        probed = probe_output(output_path)
        return ToolResult(
            success=True,
            data={
                "provider": "seedance",
                "gateway": "kie",
                "model": model,
                "prompt": inputs["prompt"],
                "operation": operation,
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
