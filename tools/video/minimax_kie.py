"""MiniMax Hailuo video generation via the Kie.ai gateway.

Same model family as the fal.ai path (tools/video/minimax_video.py) —
if you have both FAL_KEY and KIE_API_KEY the scoring engine
deduplicates by provider=minimax and picks whichever registers first.

Coverage differences vs the fal route: Kie does not host the legacy
`video-01` model nor the Hailuo 2.3-fast tier, and Hailuo 2.3 is
image-to-video only. Use the fal route for those.

Model slugs verified against https://docs.kie.ai/market (2026-07).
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

# (model_variant, operation) → Kie model slug.
_MODEL_MAP = {
    ("hailuo-02/pro", "text_to_video"): "hailuo/02-text-to-video-pro",
    ("hailuo-02/pro", "image_to_video"): "hailuo/02-image-to-video-pro",
    ("hailuo-02/standard", "text_to_video"): "hailuo/02-text-to-video-standard",
    ("hailuo-02/standard", "image_to_video"): "hailuo/02-image-to-video-standard",
    ("hailuo-2.3/pro", "image_to_video"): "hailuo/2-3-image-to-video-pro",
    ("hailuo-2.3/standard", "image_to_video"): "hailuo/2-3-image-to-video-standard",
}

_MAX_PROMPT_CHARS = 1500


class MinimaxVideoKie(BaseTool):
    name = "minimax_video_kie"
    version = "0.1.0"
    tier = ToolTier.GENERATE
    capability = "video_generation"
    provider = "minimax"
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
        "end_frame": True,
        "prompt_optimizer": True,
    }
    best_for = [
        "cost-efficient video generation",
        "expressive character motion",
        "stylized and animated looks",
    ]
    not_good_for = ["offline generation", "long prompts (1500 char limit)"]
    fallback_tools = ["minimax_video", "kling_video_kie", "veo_video_kie", "wan_video"]

    input_schema = {
        "type": "object",
        "required": ["prompt"],
        "properties": {
            "prompt": {"type": "string", "maxLength": _MAX_PROMPT_CHARS},
            "operation": {
                "type": "string",
                "enum": ["text_to_video", "image_to_video"],
                "default": "text_to_video",
            },
            "model_variant": {
                "type": "string",
                "enum": [
                    "hailuo-02/pro", "hailuo-02/standard",
                    "hailuo-2.3/pro", "hailuo-2.3/standard",
                ],
                "default": "hailuo-02/pro",
            },
            "prompt_optimizer": {"type": "boolean", "default": True},
            "image_url": {"type": "string", "description": "Input image URL for image_to_video"},
            "image_path": {"type": "string", "description": "Local input image path for image_to_video (uploaded via Kie File Upload API)"},
            "end_image_url": {"type": "string", "description": "Optional final-frame image URL"},
            "output_path": {"type": "string"},
        },
    }

    resource_profile = ResourceProfile(
        cpu_cores=1, ram_mb=512, vram_mb=0, disk_mb=500, network_required=True
    )
    retry_policy = RetryPolicy(max_retries=2, retryable_errors=["rate_limit", "timeout"])
    idempotency_key_fields = ["prompt", "model_variant", "operation"]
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
        variant = inputs.get("model_variant", "hailuo-02/pro")
        if "pro" in variant:
            return 0.45
        return 0.25

    def estimate_runtime(self, inputs: dict[str, Any]) -> float:
        return 120.0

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
        variant = inputs.get("model_variant", "hailuo-02/pro")
        model = self._resolve_model(variant, operation)
        if not model:
            supported = sorted({v for v, op in _MODEL_MAP if op == operation})
            return ToolResult(
                success=False,
                error=(
                    f"Hailuo variant {variant!r} does not support {operation} on Kie.ai. "
                    f"Variants supporting {operation}: {supported}"
                ),
            )

        prompt = inputs["prompt"]
        if len(prompt) > _MAX_PROMPT_CHARS:
            return ToolResult(
                success=False,
                error=f"Hailuo prompts are limited to {_MAX_PROMPT_CHARS} characters (got {len(prompt)})",
            )

        payload: dict[str, Any] = {"prompt": prompt}
        if inputs.get("prompt_optimizer") is not None:
            payload["prompt_optimizer"] = inputs["prompt_optimizer"]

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
                if inputs.get("end_image_url"):
                    payload["end_image_url"] = inputs["end_image_url"]

            task_id = kie.create_task(model, payload, api_key)
            record = kie.poll_task(task_id, api_key)
            urls = kie.result_urls(record)
            if not urls:
                return ToolResult(
                    success=False,
                    error=f"Hailuo generation succeeded but returned no result URLs (task {task_id})",
                )

            output_path = Path(inputs.get("output_path", "minimax_output.mp4"))
            kie.download_binary(urls[0], output_path)

        except Exception as e:
            return ToolResult(success=False, error=f"Hailuo video generation via Kie failed: {e}")

        from tools.video._shared import probe_output

        probed = probe_output(output_path)
        return ToolResult(
            success=True,
            data={
                "provider": "minimax",
                "gateway": "kie",
                "model": model,
                "prompt": prompt,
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
