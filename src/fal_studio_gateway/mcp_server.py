"""Production Stdio JSON-RPC 2.0 MCP Server for fal.ai Studio Gateway.

Provides all 11 production tools:
- Diagnostics & Discovery: `fal_doctor`, `fal_search_models`, `fal_model_schema`, `fal_estimate_cost`
- Uploads & Guarded Execution: `fal_upload_file`, `fal_run`, `fal_submit_job`
- Queue Management & Spend Analytics: `fal_list_jobs`, `fal_job_status`, `fal_job_cancel`, `fal_usage_summary`
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from typing import Any, Dict, List, Optional, TextIO

from . import __version__
from .config import BudgetExceededError, FalGatewayError, GatewayConfig, load_config
from .engine import FalStudioGateway

SERVER_NAME = "fal-studio-gateway-mcp"
DEFAULT_PROTOCOL_VERSION = "2024-11-05"

SERVER_INSTRUCTIONS = (
    "fal.ai Studio Gateway is a production Avemo MCP service for fal.ai generative video, image, "
    "audio, avatar, vector, and LoRA training workflows with USD budget guards, auto local-file CDN upload, "
    "batched async queue execution, SSRF-safe atomic media downloads, and persistent spend analytics.\n\n"
    "Key tools:\n"
    "- Diagnostics & Discovery: `fal_doctor`, `fal_search_models` (live API + 2026 SOTA curated fallback), "
    "`fal_model_schema` (OpenAPI 3.0 + pricing), `fal_estimate_cost` (USD estimate + budget headroom).\n"
    "- Uploads & Inference: `fal_upload_file` (local file or public http(s) URL -> fal CDN), "
    "`fal_run` (sync queue/direct run with auto-upload, budget guard & atomic output download), "
    "`fal_submit_job` (single or up to 8 batched async jobs).\n"
    "- Queue & Analytics: `fal_list_jobs`, `fal_job_status` (auto-fetches output & downloads when COMPLETED), "
    "`fal_job_cancel`, `fal_usage_summary` (official billing usage + local ledger)."
)

TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "name": "fal_doctor",
        "description": "Inspect Python/httpx/fal_client versions, fal_key_configured boolean (never exposing keys), output/state directories, budget caps, today's spend, remaining daily USD budget, tracked jobs count, and curated catalog size.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "fal_search_models",
        "description": "Search fal.ai models via GET /v1/models when FAL_KEY is configured, gracefully falling back to a rich built-in curated catalog of 2026 SOTA video, image, audio, avatar, vector, and training models when offline or unauthenticated.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "q": {
                    "type": "string",
                    "description": "Free-text search query matching endpoint_id, display name, description, or benchmark tags.",
                },
                "category": {
                    "type": "string",
                    "description": "Filter by model category (e.g., text-to-video, image-to-video, text-to-image, image-to-image, audio, avatar, vector, training).",
                },
                "endpoint_id": {
                    "type": "string",
                    "description": "Exact or partial fal endpoint_id filter (e.g., fal-ai/veo3.1).",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 100,
                    "description": "Maximum models to return (1-100, default 25).",
                },
                "cursor": {
                    "type": "string",
                    "description": "Pagination cursor returned by a previous search.",
                },
                "include_curated_fallback": {
                    "type": "boolean",
                    "description": "Fall back to curated 2026 SOTA catalog when unauthenticated or offline (default true).",
                },
                "refresh_registry": {
                    "type": "boolean",
                    "description": "Force an immediate refresh of the remote hot-updatable curated registry JSON (default false).",
                },
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "fal_model_schema",
        "description": "Fetch OpenAPI 3.0 input/output schema and live unit pricing for a fal.ai endpoint_id, extracting a simplified input_fields summary and unit price with graceful curated fallback when unauthenticated.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "endpoint_id": {
                    "type": "string",
                    "minLength": 1,
                    "description": "fal.ai model endpoint identifier (e.g., fal-ai/flux-2-pro, fal-ai/veo3.1).",
                },
            },
            "required": ["endpoint_id"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "fal_estimate_cost",
        "description": "Estimate USD cost for 1 or more planned fal.ai calls using the live pricing API (when authenticated) or built-in curated unit-rate table, returning per-item breakdowns and budget cap checks.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 50,
                    "description": "List of planned calls to estimate.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "endpoint_id": {
                                "type": "string",
                                "minLength": 1,
                                "description": "fal.ai endpoint_id to estimate.",
                            },
                            "quantity": {
                                "type": "number",
                                "minimum": 0,
                                "description": "Explicit billing unit quantity override.",
                            },
                            "duration_sec": {
                                "type": "number",
                                "minimum": 0,
                                "description": "Video/audio duration in seconds.",
                            },
                            "num_images": {
                                "type": "integer",
                                "minimum": 1,
                                "description": "Number of images to generate.",
                            },
                            "megapixels": {
                                "type": "number",
                                "minimum": 0,
                                "description": "Megapixels per image (e.g., 1.0 for 1024x1024).",
                            },
                            "characters": {
                                "type": "integer",
                                "minimum": 0,
                                "description": "Character count for TTS audio endpoints.",
                            },
                        },
                        "required": ["endpoint_id"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["items"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "fal_upload_file",
        "description": "Upload a local file or SSRF-checked public http(s):// URL to fal CDN via fal_client.upload_file, returning the CDN url, filename, size_bytes, content_type, and sha256.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Local file path or public http(s):// URL to stage and upload to fal CDN.",
                },
                "content_type": {
                    "type": "string",
                    "description": "Optional explicit MIME content type override.",
                },
                "filename": {
                    "type": "string",
                    "description": "Optional filename override.",
                },
            },
            "required": ["source"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "fal_run",
        "description": "Run any fal.ai endpoint_id synchronously (via queue submit + poll or fast direct fal.run) with auto local-file upload, pre-run USD budget guard, persistent ledger recording, and optional SSRF-safe atomic output media download.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "endpoint_id": {
                    "type": "string",
                    "minLength": 1,
                    "description": "fal.ai model endpoint_id (e.g., fal-ai/flux-2-pro, fal-ai/veo3.1/fast).",
                },
                "input": {
                    "type": "object",
                    "additionalProperties": True,
                    "description": "Model input parameter dictionary passed to fal.ai. Local paths in *_url/image/audio/video fields are auto-uploaded when auto_upload_local_files=true.",
                },
                "auto_upload_local_files": {
                    "type": "boolean",
                    "description": "Automatically upload local file paths found in media input fields to fal CDN (default true).",
                },
                "adapt_input_to_schema": {
                    "type": "boolean",
                    "description": "Automatically normalize input parameters (duration type/format, prompt/text, image_url/reference_image_urls, aspect_ratio/image_size) against the model's live OpenAPI 3.0 or curated schema (default true).",
                },
                "download_outputs": {
                    "type": "boolean",
                    "description": "Automatically download output media URLs atomically into output_dir (default true).",
                },
                "output_dir": {
                    "type": "string",
                    "description": "Optional override directory for downloaded output media.",
                },
                "sync_mode": {
                    "type": "boolean",
                    "description": "Use direct synchronous fal.run endpoint instead of queue submit+poll (default false).",
                },
                "timeout_sec": {
                    "type": "number",
                    "minimum": 5,
                    "maximum": 1800,
                    "description": "Timeout in seconds (defaults to configured defaultTimeoutSec).",
                },
                "poll_interval_sec": {
                    "type": "number",
                    "minimum": 0.2,
                    "maximum": 30,
                    "description": "Queue status polling interval in seconds (default 2.0).",
                },
                "override_budget": {
                    "type": "boolean",
                    "description": "Explicitly bypass max_call_usd and daily_budget_usd guards for this call (default false).",
                },
                "label": {
                    "type": "string",
                    "description": "Optional human-readable label recorded in jobs.json and ledger.jsonl.",
                },
            },
            "required": ["endpoint_id", "input"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "fal_submit_job",
        "description": "Submit 1 async job or a batch of up to 8 jobs to queue.fal.run with auto local-file upload and pre-run USD budget guard, persisting full job handles to state_dir/jobs.json.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "endpoint_id": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Single-job fal.ai endpoint_id (omit when using `batch`).",
                },
                "input": {
                    "type": "object",
                    "additionalProperties": True,
                    "description": "Single-job model input dictionary (omit when using `batch`).",
                },
                "batch": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 8,
                    "description": "Submit 1 to 8 async jobs in a single budget-guarded batch call.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "endpoint_id": {
                                "type": "string",
                                "minLength": 1,
                                "description": "fal.ai endpoint_id for this batch item.",
                            },
                            "input": {
                                "type": "object",
                                "additionalProperties": True,
                                "description": "Model input parameters for this batch item.",
                            },
                            "label": {
                                "type": "string",
                                "description": "Optional job label.",
                            },
                            "webhook_url": {
                                "type": "string",
                                "description": "Optional SSRF-checked public http(s):// webhook callback URL.",
                            },
                        },
                        "required": ["endpoint_id", "input"],
                        "additionalProperties": False,
                    },
                },
                "auto_upload_local_files": {
                    "type": "boolean",
                    "description": "Automatically upload local paths in media input fields to fal CDN (default true).",
                },
                "adapt_input_to_schema": {
                    "type": "boolean",
                    "description": "Automatically normalize input parameters against each endpoint's live OpenAPI 3.0 or curated schema (default true).",
                },
                "override_budget": {
                    "type": "boolean",
                    "description": "Explicitly bypass max_call_usd and daily_budget_usd guards (default false).",
                },
                "label": {
                    "type": "string",
                    "description": "Optional label stored on submitted job handle(s).",
                },
                "webhook_url": {
                    "type": "string",
                    "description": "Optional SSRF-checked public http(s):// webhook callback URL.",
                },
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "fal_list_jobs",
        "description": "List tracked jobs from state_dir/jobs.json with optional status/endpoint_id filters, limit, and optional live refresh_active polling against status_url.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "status": {
                    "type": "string",
                    "enum": ["IN_QUEUE", "IN_PROGRESS", "COMPLETED", "FAILED", "CANCELLED"],
                    "description": "Optional status filter.",
                },
                "endpoint_id": {
                    "type": "string",
                    "description": "Optional endpoint_id filter.",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 500,
                    "description": "Maximum number of jobs to return (default 50).",
                },
                "refresh_active": {
                    "type": "boolean",
                    "description": "When true and FAL_KEY is configured, poll active IN_QUEUE/IN_PROGRESS jobs against their status_url (default false).",
                },
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "fal_job_status",
        "description": "Inspect a fal.ai queue job by request_id; when COMPLETED, fetches the result from response_url, optionally downloads output media atomically with SSRF protection, and updates jobs.json and ledger.jsonl.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "request_id": {
                    "type": "string",
                    "minLength": 1,
                    "description": "fal.ai queue request_id.",
                },
                "endpoint_id": {
                    "type": "string",
                    "description": "Optional endpoint_id (required only if request_id is not already tracked in local jobs.json).",
                },
                "download_outputs": {
                    "type": "boolean",
                    "description": "Download output media files when COMPLETED (default true).",
                },
                "output_dir": {
                    "type": "string",
                    "description": "Optional override output directory for downloaded media.",
                },
                "include_logs": {
                    "type": "boolean",
                    "description": "Request inference logs from queue status endpoint (default true).",
                },
            },
            "required": ["request_id"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "fal_job_cancel",
        "description": "Cancel an active fal.ai queue job via PUT {cancel_url} (using stored or constructed cancel_url) and update local job tracking status to CANCELLED.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "request_id": {
                    "type": "string",
                    "minLength": 1,
                    "description": "fal.ai queue request_id to cancel.",
                },
                "endpoint_id": {
                    "type": "string",
                    "description": "Optional endpoint_id (required only if request_id is not already tracked in local jobs.json).",
                },
            },
            "required": ["request_id"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "fal_usage_summary",
        "description": "Combine official fal.ai GET /v1/models/usage billing data (gracefully degrading with a note on 401/403 non-admin keys) with local ledger.jsonl records to report total_usd, today_spent_usd, remaining_daily_usd, per-endpoint breakdown, daily_series, and recent_runs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "days": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 365,
                    "description": "Lookback window in days (1-365, default 30).",
                },
                "endpoint_id": {
                    "type": "string",
                    "description": "Optional endpoint_id filter.",
                },
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True},
    },
]


class FalStudioGatewayMCPServer:
    """Stdio JSON-RPC 2.0 MCP server for fal.ai Studio Gateway."""

    def __init__(
        self,
        config: GatewayConfig,
        *,
        gateway: Optional[FalStudioGateway] = None,
    ) -> None:
        self.config = config
        self.gateway = gateway or FalStudioGateway(config)

    def _call_tool(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        args = arguments or {}
        if name == "fal_doctor":
            return self.gateway.doctor()
        if name == "fal_search_models":
            return self.gateway.search_models(
                q=args.get("q"),
                category=args.get("category"),
                endpoint_id=args.get("endpoint_id"),
                limit=int(args.get("limit", 25)),
                cursor=args.get("cursor"),
                include_curated_fallback=bool(args.get("include_curated_fallback", True)),
                refresh_registry=bool(args.get("refresh_registry", False)),
            )
        if name == "fal_model_schema":
            if not args.get("endpoint_id"):
                raise ValueError("`endpoint_id` is required for `fal_model_schema`.")
            return self.gateway.model_schema(endpoint_id=str(args["endpoint_id"]))
        if name == "fal_estimate_cost":
            if not args.get("items"):
                raise ValueError("`items` is required for `fal_estimate_cost`.")
            return self.gateway.estimate_cost(items=args["items"])
        if name == "fal_upload_file":
            if not args.get("source"):
                raise ValueError("`source` is required for `fal_upload_file`.")
            return self.gateway.upload_file(
                source=str(args["source"]),
                content_type=args.get("content_type"),
                filename=args.get("filename"),
            )
        if name == "fal_run":
            if not args.get("endpoint_id") or not isinstance(args.get("input"), dict):
                raise ValueError("`endpoint_id` and `input` (object) are required for `fal_run`.")
            return self.gateway.run(
                endpoint_id=str(args["endpoint_id"]),
                input_payload=args["input"],
                auto_upload_local_files=bool(args.get("auto_upload_local_files", True)),
                adapt_input_to_schema=bool(args.get("adapt_input_to_schema", True)),
                download_outputs=bool(args.get("download_outputs", True)),
                output_dir=args.get("output_dir"),
                sync_mode=bool(args.get("sync_mode", False)),
                timeout_sec=args.get("timeout_sec"),
                poll_interval_sec=float(args.get("poll_interval_sec", 2.0)),
                override_budget=bool(args.get("override_budget", False)),
                label=args.get("label"),
            )
        if name == "fal_submit_job":
            return self.gateway.submit_job(
                endpoint_id=args.get("endpoint_id"),
                input_payload=args.get("input"),
                batch=args.get("batch"),
                auto_upload_local_files=bool(args.get("auto_upload_local_files", True)),
                adapt_input_to_schema=bool(args.get("adapt_input_to_schema", True)),
                override_budget=bool(args.get("override_budget", False)),
                label=args.get("label"),
                webhook_url=args.get("webhook_url"),
            )
        if name == "fal_list_jobs":
            return self.gateway.list_jobs(
                status=args.get("status"),
                endpoint_id=args.get("endpoint_id"),
                limit=int(args.get("limit", 50)),
                refresh_active=bool(args.get("refresh_active", False)),
            )
        if name == "fal_job_status":
            if not args.get("request_id"):
                raise ValueError("`request_id` is required for `fal_job_status`.")
            return self.gateway.job_status(
                request_id=str(args["request_id"]),
                endpoint_id=args.get("endpoint_id"),
                download_outputs=bool(args.get("download_outputs", True)),
                output_dir=args.get("output_dir"),
                include_logs=bool(args.get("include_logs", True)),
            )
        if name == "fal_job_cancel":
            if not args.get("request_id"):
                raise ValueError("`request_id` is required for `fal_job_cancel`.")
            return self.gateway.job_cancel(
                request_id=str(args["request_id"]),
                endpoint_id=args.get("endpoint_id"),
            )
        if name == "fal_usage_summary":
            return self.gateway.usage_summary(
                days=int(args.get("days", 30)),
                endpoint_id=args.get("endpoint_id"),
            )
        raise ValueError(f"Unknown tool: {name}")

    def handle_message(self, msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        method = msg.get("method")
        req_id = msg.get("id")
        if method == "notifications/initialized":
            return None
        if method == "initialize":
            params = msg.get("params") or {}
            pv = params.get("protocolVersion") or DEFAULT_PROTOCOL_VERSION
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": pv,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": SERVER_NAME, "version": __version__},
                    "instructions": SERVER_INSTRUCTIONS,
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOL_DEFINITIONS}}
        if method == "tools/call":
            params = msg.get("params") or {}
            tool_name = str(params.get("name") or "")
            tool_args = params.get("arguments") or {}
            try:
                payload = self._call_tool(tool_name, tool_args)
                safe_payload = self.config.redact_data(payload)
                is_err = safe_payload.get("ok") is False
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [
                            {"type": "text", "text": json.dumps(safe_payload, ensure_ascii=False, indent=2)}
                        ],
                        "isError": is_err,
                    },
                }
            except BudgetExceededError as exc:
                err_obj: Dict[str, Any] = {
                    "ok": False,
                    "error": self.config.redact_text(str(exc)),
                    **self.config.redact_data(exc.details),
                }
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [
                            {"type": "text", "text": json.dumps(err_obj, ensure_ascii=False, indent=2)}
                        ],
                        "isError": True,
                    },
                }
            except FalGatewayError as exc:
                err_obj = {
                    "ok": False,
                    "error": self.config.redact_text(str(exc)),
                }
                if exc.code:
                    err_obj["code"] = exc.code
                if exc.status_code is not None:
                    err_obj["status_code"] = exc.status_code
                if exc.details:
                    err_obj.update(self.config.redact_data(exc.details))
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [
                            {"type": "text", "text": json.dumps(err_obj, ensure_ascii=False, indent=2)}
                        ],
                        "isError": True,
                    },
                }
            except (ValueError, FileNotFoundError, FileExistsError) as exc:
                err_obj = {
                    "ok": False,
                    "error": self.config.redact_text(str(exc)),
                }
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [
                            {"type": "text", "text": json.dumps(err_obj, ensure_ascii=False, indent=2)}
                        ],
                        "isError": True,
                    },
                }
            except Exception as exc:
                err_obj = {
                    "ok": False,
                    "error": self.config.redact_text(f"{exc.__class__.__name__}: {exc}"),
                    "traceback": self.config.redact_text(traceback.format_exc()),
                }
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [
                            {"type": "text", "text": json.dumps(err_obj, ensure_ascii=False, indent=2)}
                        ],
                        "isError": True,
                    },
                }
        if req_id is None:
            return None
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve_stdio(self, inp: TextIO = sys.stdin, out: TextIO = sys.stdout) -> int:
        for line in inp:
            raw = line.strip()
            if not raw:
                continue
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError as exc:
                resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                out.write(json.dumps(resp) + "\n")
                out.flush()
                continue
            resp = self.handle_message(msg)
            if resp is not None:
                out.write(json.dumps(resp, ensure_ascii=False) + "\n")
                out.flush()
        return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="fal.ai Studio Gateway stdio MCP server")
    parser.add_argument("--config", default=None, help="Optional JSON config file path")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    return FalStudioGatewayMCPServer(cfg).serve_stdio()


if __name__ == "__main__":
    sys.exit(main())
