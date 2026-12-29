"""Command-line interface for fal.ai Studio Gateway."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List, Optional

from .config import FalGatewayError, load_config
from .engine import FalStudioGateway


def _load_json_arg(raw: str, name: str) -> Any:
    if raw.startswith("@"):
        with open(raw[1:], "r", encoding="utf-8") as fh:
            return json.load(fh)
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"`{name}` must be valid JSON (or @path/to/file.json): {exc}") from exc


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="fal-studio-gateway",
        description="CLI for fal.ai Studio Gateway (search, schema, cost estimation, uploads, guarded inference, queue & usage)",
    )
    parser.add_argument("--config", default=None, help="Optional JSON config file path")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="Inspect dependencies, key presence (redacted), budget caps, and ledger status")

    p_search = sub.add_parser("search", help="Search live or curated 2026 SOTA fal.ai models")
    p_search.add_argument("--q", default=None)
    p_search.add_argument("--category", default=None)
    p_search.add_argument("--endpoint-id", default=None)
    p_search.add_argument("--limit", type=int, default=25)
    p_search.add_argument("--cursor", default=None)
    p_search.add_argument("--no-fallback", action="store_true")
    p_search.add_argument("--refresh-registry", action="store_true")

    p_schema = sub.add_parser("schema", help="Inspect OpenAPI 3.0 schema & unit pricing for an endpoint_id")
    p_schema.add_argument("endpoint_id")

    p_est = sub.add_parser("estimate", help="Estimate USD cost for a planned endpoint call")
    p_est.add_argument("endpoint_id")
    p_est.add_argument("--quantity", type=float, default=None)
    p_est.add_argument("--duration", type=float, default=None)
    p_est.add_argument("--num-images", type=int, default=None)
    p_est.add_argument("--megapixels", type=float, default=None)
    p_est.add_argument("--characters", type=int, default=None)

    p_up = sub.add_parser("upload", help="Upload a local file or public http(s) URL to fal CDN")
    p_up.add_argument("source")
    p_up.add_argument("--content-type", default=None)
    p_up.add_argument("--filename", default=None)

    p_run = sub.add_parser("run", help="Run a fal endpoint synchronously with budget guard")
    p_run.add_argument("endpoint_id")
    p_run.add_argument("--input", required=True, help="JSON object string or @file.json")
    p_run.add_argument("--no-auto-upload", action="store_true")
    p_run.add_argument("--no-adapt-schema", action="store_true")
    p_run.add_argument("--no-download", action="store_true")
    p_run.add_argument("--output-dir", default=None)
    p_run.add_argument("--sync-mode", action="store_true")
    p_run.add_argument("--timeout", type=float, default=None)
    p_run.add_argument("--poll-interval", type=float, default=2.0)
    p_run.add_argument("--override-budget", action="store_true")
    p_run.add_argument("--label", default=None)

    p_sub = sub.add_parser("submit", help="Submit an async job to queue.fal.run")
    p_sub.add_argument("endpoint_id")
    p_sub.add_argument("--input", required=True, help="JSON object string or @file.json")
    p_sub.add_argument("--no-auto-upload", action="store_true")
    p_sub.add_argument("--no-adapt-schema", action="store_true")
    p_sub.add_argument("--override-budget", action="store_true")
    p_sub.add_argument("--label", default=None)
    p_sub.add_argument("--webhook-url", default=None)

    p_jobs = sub.add_parser("jobs", help="List tracked jobs from local jobs.json")
    p_jobs.add_argument("--status", default=None)
    p_jobs.add_argument("--endpoint-id", default=None)
    p_jobs.add_argument("--limit", type=int, default=50)
    p_jobs.add_argument("--refresh", action="store_true")

    p_st = sub.add_parser("status", help="Inspect a job by request_id and download outputs when COMPLETED")
    p_st.add_argument("request_id")
    p_st.add_argument("--endpoint-id", default=None)
    p_st.add_argument("--no-download", action="store_true")
    p_st.add_argument("--output-dir", default=None)
    p_st.add_argument("--no-logs", action="store_true")

    p_can = sub.add_parser("cancel", help="Cancel a queued/running fal job")
    p_can.add_argument("request_id")
    p_can.add_argument("--endpoint-id", default=None)

    p_use = sub.add_parser("usage", help="Summarize official & local USD spend usage")
    p_use.add_argument("--days", type=int, default=30)
    p_use.add_argument("--endpoint-id", default=None)

    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    gw = FalStudioGateway(cfg)

    try:
        if args.cmd == "doctor":
            res = gw.doctor()
        elif args.cmd == "search":
            res = gw.search_models(
                q=args.q,
                category=args.category,
                endpoint_id=args.endpoint_id,
                limit=args.limit,
                cursor=args.cursor,
                include_curated_fallback=not args.no_fallback,
                refresh_registry=args.refresh_registry,
            )
        elif args.cmd == "schema":
            res = gw.model_schema(endpoint_id=args.endpoint_id)
        elif args.cmd == "estimate":
            item: Dict[str, Any] = {"endpoint_id": args.endpoint_id}
            if args.quantity is not None:
                item["quantity"] = args.quantity
            if args.duration is not None:
                item["duration_sec"] = args.duration
            if args.num_images is not None:
                item["num_images"] = args.num_images
            if args.megapixels is not None:
                item["megapixels"] = args.megapixels
            if args.characters is not None:
                item["characters"] = args.characters
            res = gw.estimate_cost(items=[item])
        elif args.cmd == "upload":
            res = gw.upload_file(
                source=args.source,
                content_type=args.content_type,
                filename=args.filename,
            )
        elif args.cmd == "run":
            inp = _load_json_arg(args.input, "input")
            res = gw.run(
                endpoint_id=args.endpoint_id,
                input_payload=inp,
                auto_upload_local_files=not args.no_auto_upload,
                adapt_input_to_schema=not args.no_adapt_schema,
                download_outputs=not args.no_download,
                output_dir=args.output_dir,
                sync_mode=args.sync_mode,
                timeout_sec=args.timeout,
                poll_interval_sec=args.poll_interval,
                override_budget=args.override_budget,
                label=args.label,
            )
        elif args.cmd == "submit":
            inp = _load_json_arg(args.input, "input")
            res = gw.submit_job(
                endpoint_id=args.endpoint_id,
                input_payload=inp,
                auto_upload_local_files=not args.no_auto_upload,
                adapt_input_to_schema=not args.no_adapt_schema,
                override_budget=args.override_budget,
                label=args.label,
                webhook_url=args.webhook_url,
            )
        elif args.cmd == "jobs":
            res = gw.list_jobs(
                status=args.status,
                endpoint_id=args.endpoint_id,
                limit=args.limit,
                refresh_active=args.refresh,
            )
        elif args.cmd == "status":
            res = gw.job_status(
                request_id=args.request_id,
                endpoint_id=args.endpoint_id,
                download_outputs=not args.no_download,
                output_dir=args.output_dir,
                include_logs=not args.no_logs,
            )
        elif args.cmd == "cancel":
            res = gw.job_cancel(request_id=args.request_id, endpoint_id=args.endpoint_id)
        elif args.cmd == "usage":
            res = gw.usage_summary(days=args.days, endpoint_id=args.endpoint_id)
        else:
            raise ValueError(f"Unknown command: {args.cmd}")
    except (FalGatewayError, ValueError, FileNotFoundError, FileExistsError) as exc:
        err_payload: Dict[str, Any] = {"ok": False, "error": cfg.redact_text(str(exc))}
        if isinstance(exc, FalGatewayError) and exc.details:
            err_payload.update(cfg.redact_data(exc.details))
        print(json.dumps(err_payload, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1

    print(json.dumps(cfg.redact_data(res), ensure_ascii=False, indent=2))
    return 0 if res.get("ok", True) else 1


if __name__ == "__main__":
    sys.exit(main())
