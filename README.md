# fal.ai Studio Gateway MCP

Production Avemo MCP service for **fal.ai** generative video, image, audio, avatar, vector, and LoRA training workflows — with built-in **USD spend caps & daily budget guards**, **automatic local-file CDN upload**, **batched async queue management**, **SSRF-protected atomic media downloads**, and a **curated 2026 SOTA offline model catalog**.

## Architecture & Security

- **Zero-Secret Discovery & Hot-Refreshable Registry**: `fal_doctor`, `fal_search_models`, `fal_model_schema`, `fal_estimate_cost`, `fal_list_jobs`, and `fal_usage_summary` work immediately with zero secrets configured using the built-in curated 2026 SOTA catalog or an optional hot-synced remote `registry/curated_models.json` (24h local cache). Add `FAL_KEY` to unlock live `/v1/models` catalog/OpenAPI queries, CDN uploads, inference, and queue control.
- **OpenAPI-Driven Schema Payload Adapter**: `fal_run` and `fal_submit_job` automatically adapt inputs (`duration` integer vs `"5s"` vs `"5"`, `prompt` ↔ `text`, `image_url` ↔ `image_urls`/`reference_image_urls`, `tail_image_url` ↔ `last_image_url`, `aspect_ratio` ↔ `image_size`) against each model's cached live OpenAPI 3.0 or curated schema so brand-new fal.ai models run without code updates.
- **Pre-Run USD Budget Guards**: Enforces both `maxCallUsd` (default `$5.00`) and `dailyBudgetUsd` (default `$25.00`) *before* invoking fal.ai inference or submitting async batches — unless `override_budget: true` is explicitly passed.
- **Auto Local-File CDN Upload**: Pass local paths directly in top-level or nested `*_url`, `image`, `audio`, or `video` fields; the gateway transparently uploads them to fal CDN via `fal_client.upload_file` and injects the resulting CDN URLs.
- **Strict Secret Redaction**: `FAL_KEY` (including both `key_id` and `key_secret` components and `Authorization: Key ...` headers) is aggressively scrubbed from all tool outputs, exceptions, tracebacks, and local ledger/job files.
- **Strict SSRF & Atomic Downloads**: Blocks loopback, RFC1918 private, link-local, metadata (`169.254.169.254`, `metadata.google.internal`), and non-`http(s)://` URLs across all HTTP fetches and redirects, writing media atomically via temporary `.part` files with SHA-256 digests.

## All 11 MCP Tools

| Tool | Risk | Capabilities |
|---|---|---|
| `fal_doctor` | `read` | Inspect runtime versions, `fal_key_configured` (never returns key), directories, budget caps, daily spend, tracked jobs, and curated catalog size |
| `fal_search_models` | `read` | Search live fal.ai models via `/v1/models` with automatic curated 2026 SOTA fallback (Veo 3.1, Kling v4/v3, Seedance 2.0, Sand AI MAGI-2 1080p T2V/I2V/R2V, FLUX.2 Pro/Turbo, Kontext, Recraft v3, OmniHuman, FASHN, Sync Lipsync v2, MiniMax Speech 2.8, ElevenLabs v3, FLUX LoRA training) |
| `fal_model_schema` | `read` | Fetch OpenAPI 3.0 input/output schema and live unit pricing for any `endpoint_id` (with curated fallback offline) |
| `fal_estimate_cost` | `read` | Estimate USD cost across 1+ planned calls via fal pricing API or curated table, checking `maxCallUsd` and `dailyBudgetUsd` headroom |
| `fal_upload_file` | `write` | Upload a local file or SSRF-checked public `http(s)://` URL to fal CDN via `fal_client.upload_file`, returning `url`, `filename`, `size_bytes`, `content_type`, and `sha256` |
| `fal_run` | `write` | Run any fal endpoint synchronously (queue submit+poll or fast direct `fal.run`) with auto local-file upload, budget guard, atomic output download, and ledger recording |
| `fal_submit_job` | `write` | Submit 1 async job or a batch of up to 8 jobs to `queue.fal.run` with pre-run budget guard, auto-upload, and persistent handle tracking in `state_dir/jobs.json` |
| `fal_list_jobs` | `read` | List tracked jobs with status/endpoint filters and optional live `refresh_active` status sync |
| `fal_job_status` | `read` | Poll job status by `request_id`; when `COMPLETED`, fetch result from `response_url`, download media atomically, and update `jobs.json` & `ledger.jsonl` |
| `fal_job_cancel` | `write` | Cancel an active job via `PUT {cancel_url}` and update local state to `CANCELLED` |
| `fal_usage_summary` | `read` | Combine official `/v1/models/usage` (degrading gracefully on 401/403 non-admin keys) with local `ledger.jsonl` totals, per-endpoint breakdown, daily series, and recent runs |

## Quick Start

```bash
# Run MCP stdio server directly via uvx (zero local clone needed)
uvx --from git+https://github.com/juliusyolo/fal-studio-gateway-mcp@v1.1.0 fal-studio-gateway-mcp

# Or use the CLI directly
uvx --from git+https://github.com/juliusyolo/fal-studio-gateway-mcp@v1.1.0 fal-studio-gateway doctor
uvx --from git+https://github.com/juliusyolo/fal-studio-gateway-mcp@v1.1.0 fal-studio-gateway search --category text-to-video
uvx --from git+https://github.com/juliusyolo/fal-studio-gateway-mcp@v1.1.0 fal-studio-gateway estimate sand-ai/magi-2/text-to-video --duration 10
```

## Configuration (Environment Variables)

| Variable | Default | Description |
|---|---|---|
| `FAL_KEY` | *(optional)* | fal.ai API key (`key_id:key_secret`) — never logged or exposed |
| `FAL_GATEWAY_OUTPUT_DIR` | `~/fal-studio-outputs` | Default directory for downloaded output media |
| `FAL_GATEWAY_STATE_DIR` | `~/.fal-studio-gateway` | Persistent state directory (`jobs.json`, `ledger.jsonl`) |
| `FAL_GATEWAY_MAX_CALL_USD` | `5.0` | Per-call spend guard cap in USD |
| `FAL_GATEWAY_DAILY_BUDGET_USD` | `25.0` | Daily UTC spend guard cap in USD |
| `FAL_GATEWAY_DEFAULT_TIMEOUT_SEC` | `300` | Default timeout for synchronous runs and polling |
| `FAL_GATEWAY_REGISTRY_URL` | GitHub Raw `registry/curated_models.json` | Optional public JSON registry for hot-updating curated models & offline pricing (24h cache; set `off` to disable) |

## Development & Tests

```bash
uv run --with pytest --with httpx --with fal-client pytest -v
```
