# Implementation Plan — Kie.ai Provider for OpenMontage

**Goal:** add [Kie.ai](https://kie.ai) as a multi-model gateway *alongside* fal.ai
(not replacing it). One `KIE_API_KEY` unlocks Kling, Hailuo, Seedance, Veo — and
optionally Sora 2, Wan cloud, Suno, ElevenLabs TTS.

**Guiding principle:** follow the repo's selector + provider pattern. The exact
precedent to imitate is `tools/video/seedance_replicate.py`: an alternate route
to the same model family, **same `provider` field** — the scoring engine
deduplicates by provider and picks whichever available route registers first.

## Scope

| Phase | Deliverable | Status |
|-------|-------------|--------|
| 1 | `tools/_kie_client.py` — shared client (jobs API, Veo API, file upload, 429 backoff) | ✅ this patch |
| 2 | `tools/video/kling_kie.py`, `minimax_kie.py`, `seedance_kie.py`, `veo_kie.py` | ✅ this patch |
| 3 | `.env.example`, `docs/PROVIDERS.md`, fallback chains of the fal twins | ✅ this patch |
| 4 | Unit tests (`tests/tools/test_kie_client.py`, `test_kie_video_tools.py`) | ✅ this patch |
| 5 | Optional: `sora_video_kie`, `wan_video_kie`, `flux2_kie`, Suno/ElevenLabs routes | ⬜ follow-up |

## Confirmed API contract (docs.kie.ai, 2026-07)

**Unified jobs API** (marketplace models):

```
POST https://api.kie.ai/api/v1/jobs/createTask
  {"model": "kling/v2-1-master-text-to-video", "input": {"prompt": "...", ...}}
  → {"code": 200, "data": {"taskId": "..."}}

GET  https://api.kie.ai/api/v1/jobs/recordInfo?taskId=...
  → data.state: waiting | queuing | generating | success | fail
  → data.resultJson (JSON string): {"resultUrls": ["https://..."]}
  → data.failCode / data.failMsg on failure
```

**Dedicated Veo API:** `POST /api/v1/veo/generate` (models `veo3`, `veo3_fast`,
`veo3_lite`), poll `GET /api/v1/veo/record-info?taskId=` — `successFlag`
0=generating / 1=success / 2,3=failed; URLs in `data.response.resultUrls`.

**File upload:** `POST https://kieai.redpandaai.co/api/file-base64-upload` →
`data.fileUrl` (used for local image inputs to image-to-video).

Auth everywhere: `Authorization: Bearer $KIE_API_KEY`. Rate limit 20 req/10 s
→ exponential backoff on 429. Result URLs expire after 24 h — download
immediately.

## Model mapping (verify slugs at docs.kie.ai before extending)

| OpenMontage tool | Kie models |
|---|---|
| `kling_video_kie` | `kling/v3-turbo-{text,image}-to-video`, `kling/v25-turbo-{text,image}-to-video-pro`, `kling/v2-1-master-{text,image}-to-video`, `kling/v2-1-pro` (i2v), `kling/v2-1-standard` (i2v) |
| `minimax_video_kie` | `hailuo/02-{text,image}-to-video-{pro,standard}`, `hailuo/2-3-image-to-video-{pro,standard}` |
| `seedance_video_kie` | `bytedance/seedance-2`, `bytedance/seedance-2-fast`, `bytedance/seedance-2-mini` |
| `veo_video_kie` | `veo3`, `veo3_fast`, `veo3_lite` (dedicated API) |

## Known gaps — keep the original keys for these

Not available on Kie.ai: FLUX 1 (`flux_image`), Recraft text-to-image
(`recraft_image`), MiniMax `video-01`, Hailuo 2.3-fast, ElevenLabs Music/SFX
(`music_gen`), Google Cloud TTS, OpenAI TTS, Doubao TTS, HeyGen avatars,
Higgsfield Soul. Do **not** deprecate those tools or their env vars.

## Tool contract rules (applied in this patch)

- `provider` = same value as the fal twin (`kling`, `minimax`, `seedance`,
  `veo`) → selector dedup works out of the box.
- Availability = `KIE_API_KEY` present (checked in `get_status()`, same style
  as the fal twins).
- `fallback_tools` = fal twin first, then the same chain as the twin.
- Fal twins list their `_kie` sibling first in their own `fallback_tools`.
- Cost estimators mirror the twins with approximate Kie pricing — recheck
  against https://kie.ai/pricing when models change.

## Validation

```bash
make lint && make test
python -c "from tools.tool_registry import registry; registry.ensure_discovered(); \
  print([n for n in registry.list_all() if 'kie' in n])"
```

Real smoke test (spends ~$0.20): set `KIE_API_KEY`, keep `config.yaml`
`budget.mode: warn`, then generate one 5 s Kling clip via `kling_video_kie`
and one i2v clip (exercises the file-upload path).
