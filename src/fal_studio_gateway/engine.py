"""Core orchestration engine implementing all 11 fal.ai Studio Gateway tools."""

from __future__ import annotations

import datetime as dt
import json
import os
import platform
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import fal_client
import httpx

from . import __version__
from .catalog import (
    CURATED_MODELS,
    coerce_input_for_schema,
    estimate_curated_item,
    extract_openapi_fields,
    format_curated_summary,
    get_curated_model,
    infer_estimate_item_from_input,
    merge_curated_models,
    resolve_item_quantity,
    search_curated_models,
)
from .client import (
    FalAPIClient,
    compute_file_sha256,
    guess_content_type,
    is_http_url,
    validate_url_ssrf,
)
from .config import (
    BudgetExceededError,
    FalGatewayError,
    GatewayConfig,
    resolve_dir,
    sanitize_filename,
)
from .ledger import ACTIVE_STATUSES, GatewayLedger, utc_now, utc_now_iso

_MEDIA_EXACT_KEYS = {
    "url",
    "image",
    "images",
    "audio",
    "audios",
    "video",
    "videos",
    "model_image",
    "garment_image",
    "reference_image",
    "reference_images",
    "mask",
    "file",
    "file_path",
    "media",
    "init_image",
    "control_image",
    "tail_image",
    "first_frame",
    "last_frame",
}


def _is_media_key(key: Optional[str]) -> bool:
    if not key:
        return False
    low = key.strip().lower()
    if low in _MEDIA_EXACT_KEYS:
        return True
    return low.endswith(("_url", "_urls", "_image", "_images", "_audio", "_video", "_file", "_path"))


def _looks_like_explicit_local_path(val: str) -> bool:
    s = val.strip()
    if not s or "://" in s or s.startswith("data:"):
        return False
    if s.startswith(("/", "~/", "./", "../")):
        return True
    if len(s) >= 3 and s[1] == ":" and s[2] in ("\\", "/"):
        return True
    return False


def _has_url_scheme(val: str) -> bool:
    parsed = urlparse((val or "").strip())
    # Exclude Windows drive letters like C:\foo
    return bool(parsed.scheme and len(parsed.scheme) > 1 and "://" in val)


def _extract_media_urls(output: Any) -> List[Dict[str, Optional[str]]]:
    """Recursively extract downloadable media URLs from a fal.ai model response payload."""
    found: List[Dict[str, Optional[str]]] = []
    seen: set[str] = set()

    def _add(field_path: str, url: str, filename: Optional[str] = None, content_type: Optional[str] = None) -> None:
        cleaned = url.strip()
        if not is_http_url(cleaned) or cleaned in seen:
            return
        seen.add(cleaned)
        found.append(
            {
                "field": field_path or "output",
                "url": cleaned,
                "filename": filename,
                "content_type": content_type,
            }
        )

    def _walk(node: Any, path: str, parent_key: Optional[str] = None) -> None:
        if isinstance(node, dict):
            url_val = node.get("url")
            if isinstance(url_val, str) and is_http_url(url_val):
                fname = node.get("file_name") or node.get("filename")
                ctype = node.get("content_type")
                _add(
                    path or "url",
                    url_val,
                    str(fname) if isinstance(fname, str) and fname.strip() else None,
                    str(ctype) if isinstance(ctype, str) and ctype.strip() else None,
                )
            for k, v in node.items():
                if k == "url" and isinstance(v, str) and is_http_url(v):
                    continue
                child_path = f"{path}.{k}" if path else str(k)
                _walk(v, child_path, parent_key=str(k))
        elif isinstance(node, list):
            for idx, item in enumerate(node):
                child_path = f"{path}[{idx}]" if path else f"[{idx}]"
                _walk(item, child_path, parent_key=parent_key)
        elif isinstance(node, str) and is_http_url(node):
            if _is_media_key(parent_key):
                _add(path, node)

    _walk(output, "")
    return found


def _normalize_remote_model(
    raw: Dict[str, Any],
    *,
    catalog_models: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    endpoint_id = str(raw.get("endpoint_id") or raw.get("id") or "").strip().strip("/")
    meta = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {}
    curated = get_curated_model(endpoint_id, models=catalog_models)

    display_name = (
        meta.get("display_name")
        or raw.get("display_name")
        or raw.get("title")
        or (curated["display_name"] if curated else endpoint_id)
    )
    category = (
        meta.get("category")
        or raw.get("category")
        or (curated["category"] if curated else "unknown")
    )
    description = (
        meta.get("description")
        or raw.get("description")
        or (curated["description"] if curated else "")
    )
    tags = meta.get("tags") or raw.get("tags") or (curated["tags"] if curated else [])
    status = meta.get("status") or raw.get("status") or "active"

    result: Dict[str, Any] = {
        "endpoint_id": endpoint_id,
        "display_name": str(display_name),
        "category": str(category),
        "description": str(description),
        "tags": list(tags) if isinstance(tags, list) else [],
        "status": str(status),
        "source": "remote",
    }
    if curated:
        result["indicative_pricing"] = {
            "unit_price": curated["unit_price"],
            "unit": curated["unit"],
            "currency": curated["currency"],
            "default_quantity": curated["default_quantity"],
        }
    return result


class FalStudioGateway:
    """High-level production service powering all 11 fal-studio-gateway MCP tools & CLI commands."""

    def __init__(
        self,
        config: GatewayConfig,
        *,
        client: Optional[FalAPIClient] = None,
        ledger: Optional[GatewayLedger] = None,
    ) -> None:
        self.config = config
        self.client = client or FalAPIClient(config)
        self.ledger = ledger or GatewayLedger(config.state_dir, fal_key=config.fal_key)
        self._mem_registry: Optional[Tuple[float, List[Dict[str, Any]], Dict[str, Any]]] = None

    # ------------------------------------------------------------------
    # Dynamic Remote Curated Registry & OpenAPI Schema Cache
    # ------------------------------------------------------------------
    @property
    def _registry_cache_path(self) -> Path:
        return self.config.state_dir / "registry_cache.json"

    @property
    def _schema_cache_path(self) -> Path:
        return self.config.state_dir / "schema_cache.json"

    def _read_json_cache(self, path: Path) -> Optional[Dict[str, Any]]:
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def _write_json_cache(self, path: Path, payload: Dict[str, Any]) -> None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=".fsg_cache_", suffix=".part", dir=str(path.parent))
            tmp_path = Path(tmp_name)
            try:
                safe = self.config.redact_data(payload)
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(safe, fh, ensure_ascii=False, indent=2)
                os.replace(tmp_path, path)
            except Exception:
                tmp_path.unlink(missing_ok=True)
        except Exception:
            pass

    def _get_catalog_models(
        self, *, force_refresh: bool = False
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        reg_url = self.config.registry_url
        if not reg_url:
            return list(CURATED_MODELS), {
                "source": "builtin",
                "updated_at": None,
                "url": None,
            }

        now = time.time()
        ttl = self.config.registry_ttl_sec

        if not force_refresh and self._mem_registry is not None:
            fetched_ts, cached_models, cached_meta = self._mem_registry
            if cached_meta.get("url") == reg_url and (now - fetched_ts) < ttl:
                return list(cached_models), dict(cached_meta)

        disk_cache = self._read_json_cache(self._registry_cache_path)
        if (
            not force_refresh
            and disk_cache is not None
            and disk_cache.get("url") == reg_url
            and isinstance(disk_cache.get("models"), list)
        ):
            fetched_at = float(disk_cache.get("fetched_at") or 0.0)
            if (now - fetched_at) < ttl:
                merged = merge_curated_models(disk_cache["models"])
                meta = {
                    "source": "remote_cache",
                    "updated_at": disk_cache.get("updated_at"),
                    "url": reg_url,
                }
                self._mem_registry = (fetched_at, merged, meta)
                return list(merged), dict(meta)

        try:
            raw_doc = self.client.fetch_public_json(reg_url, timeout_sec=10.0)
            raw_models = raw_doc.get("models") if isinstance(raw_doc, dict) else raw_doc
            if not isinstance(raw_models, list):
                raise ValueError("Remote registry JSON must contain a `models` array.")
            merged = merge_curated_models(raw_models)
            updated_at = (
                str(raw_doc.get("updated_at"))
                if isinstance(raw_doc, dict) and raw_doc.get("updated_at")
                else utc_now_iso()
            )
            self._write_json_cache(
                self._registry_cache_path,
                {
                    "url": reg_url,
                    "fetched_at": now,
                    "updated_at": updated_at,
                    "models": raw_models,
                },
            )
            meta = {
                "source": "remote_registry",
                "updated_at": updated_at,
                "url": reg_url,
            }
            self._mem_registry = (now, merged, meta)
            return list(merged), dict(meta)
        except Exception:
            if disk_cache is not None and isinstance(disk_cache.get("models"), list):
                merged = merge_curated_models(disk_cache["models"])
                meta = {
                    "source": "remote_cache_stale",
                    "updated_at": disk_cache.get("updated_at"),
                    "url": reg_url,
                }
                return list(merged), meta
            return list(CURATED_MODELS), {
                "source": "builtin",
                "updated_at": None,
                "url": reg_url,
            }

    def _get_cached_schema_fields(self, endpoint_id: str) -> Optional[List[Dict[str, Any]]]:
        cache = self._read_json_cache(self._schema_cache_path)
        if not cache:
            return None
        entries = cache.get("schemas")
        if not isinstance(entries, dict):
            return None
        entry = entries.get(endpoint_id)
        if not isinstance(entry, dict):
            return None
        fetched_at = float(entry.get("fetched_at") or 0.0)
        if (time.time() - fetched_at) > self.config.schema_cache_ttl_sec:
            return None
        fields = entry.get("input_fields")
        return list(fields) if isinstance(fields, list) and fields else None

    def _store_cached_schema_fields(
        self, endpoint_id: str, input_fields: List[Dict[str, Any]]
    ) -> None:
        if not endpoint_id or not input_fields:
            return
        cache = self._read_json_cache(self._schema_cache_path) or {}
        schemas = cache.get("schemas") if isinstance(cache.get("schemas"), dict) else {}
        schemas[endpoint_id] = {
            "fetched_at": time.time(),
            "updated_at": utc_now_iso(),
            "input_fields": input_fields,
        }
        # Cap cache size to 250 most-recent endpoints
        if len(schemas) > 250:
            ordered = sorted(
                schemas.items(),
                key=lambda kv: float((kv[1] or {}).get("fetched_at") or 0.0),
                reverse=True,
            )[:250]
            schemas = dict(ordered)
        self._write_json_cache(self._schema_cache_path, {"schemas": schemas})

    def _schema_cache_count(self) -> int:
        cache = self._read_json_cache(self._schema_cache_path)
        if not cache or not isinstance(cache.get("schemas"), dict):
            return 0
        return len(cache["schemas"])

    def _resolve_input_fields_for_adaptation(
        self,
        endpoint_id: str,
        *,
        catalog_models: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        ep = endpoint_id.strip().strip("/")
        cached = self._get_cached_schema_fields(ep)
        if cached:
            return cached

        models = catalog_models if catalog_models is not None else self._get_catalog_models()[0]
        curated = get_curated_model(ep, models=models)
        if curated and isinstance(curated.get("input_fields"), list) and curated["input_fields"]:
            return list(curated["input_fields"])

        if self.config.fal_key:
            try:
                raw_resp = self.client.get_model_schema(ep)
                raw_list = raw_resp.get("models")
                if raw_list is None:
                    raw_list = raw_resp.get("items") or []
                model_obj = None
                if isinstance(raw_list, list):
                    for item in raw_list:
                        if isinstance(item, dict) and str(item.get("endpoint_id") or "").strip("/") == ep:
                            model_obj = item
                            break
                    if model_obj is None and raw_list and isinstance(raw_list[0], dict):
                        model_obj = raw_list[0]
                elif isinstance(raw_resp, dict) and raw_resp.get("endpoint_id"):
                    model_obj = raw_resp
                if model_obj is not None:
                    in_fields, _ = extract_openapi_fields(model_obj.get("openapi"))
                    if in_fields:
                        self._store_cached_schema_fields(ep, in_fields)
                        return in_fields
            except Exception:
                pass
        return []

    # ------------------------------------------------------------------
    # 1. fal_doctor
    # ------------------------------------------------------------------
    def doctor(self) -> Dict[str, Any]:
        counts = self.ledger.job_counts()
        today_spent = self.ledger.today_spent_usd()
        remaining = round(max(0.0, self.config.daily_budget_usd - today_spent), 6)
        catalog_models, reg_meta = self._get_catalog_models()

        notes: List[str] = []
        if not self.config.fal_key:
            notes.append(
                "FAL_KEY is not configured. Read-only curated catalog search, curated schema lookup, "
                "offline cost estimation, local job listing, and local usage summary work immediately; "
                "configure FAL_KEY to enable live API lookups, CDN uploads, and model inference."
            )

        return {
            "ok": True,
            "service": "fal-studio-gateway-mcp",
            "version": __version__,
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "dependencies": {
                "httpx": getattr(httpx, "__version__", "unknown"),
                "fal_client": getattr(fal_client, "__version__", "unknown"),
            },
            "fal_key_configured": bool(self.config.fal_key),
            "output_dir": str(self.config.output_dir),
            "output_dir_exists": self.config.output_dir.exists(),
            "state_dir": str(self.config.state_dir),
            "state_dir_exists": self.config.state_dir.exists(),
            "max_call_usd": self.config.max_call_usd,
            "daily_budget_usd": self.config.daily_budget_usd,
            "default_timeout_sec": self.config.default_timeout_sec,
            "today_spent_usd": today_spent,
            "remaining_daily_usd": remaining,
            "tracked_jobs_count": counts["tracked_jobs_count"],
            "active_jobs_count": counts["active_jobs_count"],
            "curated_catalog_size": len(catalog_models),
            "registry_source": reg_meta["source"],
            "registry_updated_at": reg_meta["updated_at"],
            "schema_cache_entries": self._schema_cache_count(),
            "notes": notes,
        }

    # ------------------------------------------------------------------
    # 2. fal_search_models
    # ------------------------------------------------------------------
    def search_models(
        self,
        *,
        q: Optional[str] = None,
        category: Optional[str] = None,
        endpoint_id: Optional[str] = None,
        limit: int = 25,
        cursor: Optional[str] = None,
        include_curated_fallback: bool = True,
        refresh_registry: bool = False,
    ) -> Dict[str, Any]:
        clamped_limit = max(1, min(100, int(limit)))
        catalog_models, reg_meta = self._get_catalog_models(force_refresh=refresh_registry)

        if self.config.fal_key:
            try:
                raw = self.client.search_models(
                    q=q,
                    category=category,
                    endpoint_id=endpoint_id,
                    limit=clamped_limit,
                    cursor=cursor,
                )
                raw_models = raw.get("models")
                if raw_models is None:
                    raw_models = raw.get("items") or []
                models = [
                    _normalize_remote_model(m, catalog_models=catalog_models)
                    for m in raw_models
                    if isinstance(m, dict)
                ]
                return {
                    "ok": True,
                    "source": "remote",
                    "count": len(models),
                    "models": models,
                    "next_cursor": raw.get("next_cursor"),
                    "has_more": bool(raw.get("has_more", bool(raw.get("next_cursor")))),
                    "registry_source": reg_meta["source"],
                }
            except FalGatewayError as exc:
                if not include_curated_fallback:
                    raise
                curated = search_curated_models(
                    q=q,
                    category=category,
                    endpoint_id=endpoint_id,
                    limit=clamped_limit,
                    cursor=cursor,
                    models=catalog_models,
                    source="curated_fallback",
                )
                return {
                    "ok": True,
                    "source": "curated_fallback",
                    "fallback_reason": self.config.redact_text(str(exc)),
                    "curated_catalog_size": len(catalog_models),
                    "registry_source": reg_meta["source"],
                    "registry_updated_at": reg_meta["updated_at"],
                    **curated,
                }

        if not include_curated_fallback:
            raise FalGatewayError(
                "FAL_KEY is required for live model search when include_curated_fallback=false.",
                code="MISSING_FAL_KEY",
            )

        curated_source = "remote_registry" if reg_meta["source"].startswith("remote") else "curated"
        curated = search_curated_models(
            q=q,
            category=category,
            endpoint_id=endpoint_id,
            limit=clamped_limit,
            cursor=cursor,
            models=catalog_models,
            source=curated_source,
        )
        return {
            "ok": True,
            "source": curated_source,
            "note": (
                "FAL_KEY not configured; returning hot-synced remote curated model registry."
                if curated_source == "remote_registry"
                else "FAL_KEY not configured; returning built-in curated 2026 SOTA model catalog."
            ),
            "curated_catalog_size": len(catalog_models),
            "registry_source": reg_meta["source"],
            "registry_updated_at": reg_meta["updated_at"],
            **curated,
        }

    # ------------------------------------------------------------------
    # 3. fal_model_schema
    # ------------------------------------------------------------------
    def _extract_pricing_map(self, raw_pricing: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        prices = raw_pricing.get("prices")
        if prices is None:
            prices = raw_pricing.get("items") or []
        out: Dict[str, Dict[str, Any]] = {}
        if isinstance(prices, list):
            for entry in prices:
                if not isinstance(entry, dict):
                    continue
                ep = str(entry.get("endpoint_id") or "").strip().strip("/")
                if not ep:
                    continue
                up = entry.get("unit_price")
                if up is None:
                    continue
                try:
                    out[ep] = {
                        "unit_price": float(up),
                        "unit": str(entry.get("unit") or "unit"),
                        "currency": str(entry.get("currency") or "USD"),
                        "source": "api",
                    }
                except (TypeError, ValueError):
                    continue
        return out

    def model_schema(self, endpoint_id: str) -> Dict[str, Any]:
        ep = (endpoint_id or "").strip().strip("/")
        if not ep:
            raise ValueError("`endpoint_id` is required for `fal_model_schema`.")

        catalog_models, _ = self._get_catalog_models()
        curated = get_curated_model(ep, models=catalog_models)
        remote_error: Optional[str] = None

        if self.config.fal_key:
            try:
                raw_models_resp = self.client.get_model_schema(ep)
                raw_list = raw_models_resp.get("models")
                if raw_list is None:
                    raw_list = raw_models_resp.get("items") or []
                model_obj = None
                if isinstance(raw_list, list):
                    for item in raw_list:
                        if isinstance(item, dict) and str(item.get("endpoint_id") or "").strip("/") == ep:
                            model_obj = item
                            break
                    if model_obj is None and raw_list and isinstance(raw_list[0], dict):
                        model_obj = raw_list[0]
                elif isinstance(raw_models_resp, dict) and raw_models_resp.get("endpoint_id"):
                    model_obj = raw_models_resp

                pricing_info: Optional[Dict[str, Any]] = None
                try:
                    raw_pricing = self.client.get_pricing([ep])
                    pricing_map = self._extract_pricing_map(raw_pricing)
                    pricing_info = pricing_map.get(ep)
                except FalGatewayError:
                    pricing_info = None

                if pricing_info is None and curated:
                    pricing_info = {
                        "unit_price": curated["unit_price"],
                        "unit": curated["unit"],
                        "currency": curated["currency"],
                        "source": "curated",
                    }

                if model_obj is not None:
                    openapi_spec = model_obj.get("openapi")
                    in_fields, out_fields = extract_openapi_fields(openapi_spec)
                    if in_fields:
                        self._store_cached_schema_fields(ep, in_fields)
                    elif curated:
                        in_fields = list(curated["input_fields"])
                    norm = _normalize_remote_model(model_obj, catalog_models=catalog_models)
                    return {
                        "ok": True,
                        "source": "remote",
                        "endpoint_id": norm["endpoint_id"] or ep,
                        "display_name": norm["display_name"],
                        "category": norm["category"],
                        "description": norm["description"],
                        "tags": norm["tags"],
                        "pricing": pricing_info,
                        "input_fields": in_fields,
                        "output_fields": out_fields,
                        "has_openapi": isinstance(openapi_spec, dict),
                    }
            except FalGatewayError as exc:
                remote_error = self.config.redact_text(str(exc))

        if curated:
            resp: Dict[str, Any] = {
                "ok": True,
                "source": "curated_fallback" if remote_error else "curated",
                "endpoint_id": curated["endpoint_id"],
                "display_name": curated["display_name"],
                "category": curated["category"],
                "description": curated["description"],
                "tags": list(curated["tags"]),
                "pricing": {
                    "unit_price": curated["unit_price"],
                    "unit": curated["unit"],
                    "currency": curated["currency"],
                    "default_quantity": curated["default_quantity"],
                    "source": "curated",
                },
                "input_fields": list(curated["input_fields"]),
                "output_fields": [],
                "has_openapi": False,
            }
            if remote_error:
                resp["remote_error"] = remote_error
            else:
                resp["note"] = "FAL_KEY not configured; returning curated model schema and indicative pricing."
            return resp

        if remote_error:
            raise FalGatewayError(
                f"Failed to fetch live schema for {ep!r} and endpoint is not in curated catalog: {remote_error}"
            )
        raise FalGatewayError(
            f"Endpoint {ep!r} is not in the built-in curated catalog and FAL_KEY is not configured. "
            "Configure FAL_KEY to inspect live OpenAPI 3.0 schemas for arbitrary endpoints.",
            code="ENDPOINT_NOT_FOUND",
        )

    # ------------------------------------------------------------------
    # 4. fal_estimate_cost
    # ------------------------------------------------------------------
    def estimate_cost(self, items: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not isinstance(items, list) or len(items) == 0:
            raise ValueError("`items` must be a non-empty list of cost estimation objects.")

        cleaned_items: List[Dict[str, Any]] = []
        unique_endpoints: List[str] = []
        for idx, raw_item in enumerate(items):
            if not isinstance(raw_item, dict) or not raw_item.get("endpoint_id"):
                raise ValueError(f"items[{idx}] must be an object containing a non-empty `endpoint_id`.")
            ep = str(raw_item["endpoint_id"]).strip().strip("/")
            item_copy = dict(raw_item)
            item_copy["endpoint_id"] = ep
            cleaned_items.append(item_copy)
            if ep not in unique_endpoints:
                unique_endpoints.append(ep)

        catalog_models, _ = self._get_catalog_models()
        live_prices: Dict[str, Dict[str, Any]] = {}
        api_estimate_fallback: Optional[Dict[str, Any]] = None

        if self.config.fal_key:
            try:
                raw_pricing = self.client.get_pricing(unique_endpoints)
                live_prices = self._extract_pricing_map(raw_pricing)
            except FalGatewayError:
                live_prices = {}

            missing_eps = [ep for ep in unique_endpoints if ep not in live_prices]
            if missing_eps:
                qty_map: Dict[str, float] = {}
                for it in cleaned_items:
                    ep = it["endpoint_id"]
                    if ep in missing_eps:
                        curated = get_curated_model(ep, models=catalog_models)
                        unit = curated["unit"] if curated else "unit"
                        d_qty = float(curated.get("default_quantity", 1.0)) if curated else 1.0
                        qty_map[ep] = qty_map.get(ep, 0.0) + resolve_item_quantity(it, unit, d_qty)
                try:
                    api_estimate_fallback = self.client.estimate_pricing(qty_map)
                except FalGatewayError:
                    api_estimate_fallback = None

        breakdown: List[Dict[str, Any]] = []
        total_est = 0.0

        # Extract optional per-endpoint costs from POST /v1/models/pricing/estimate
        est_endpoints_map: Dict[str, float] = {}
        if isinstance(api_estimate_fallback, dict):
            if isinstance(api_estimate_fallback.get("endpoints"), dict):
                for ep_k, ep_v in api_estimate_fallback["endpoints"].items():
                    if isinstance(ep_v, dict) and ep_v.get("cost") is not None:
                        try:
                            est_endpoints_map[str(ep_k).strip("/")] = float(ep_v["cost"])
                        except (TypeError, ValueError):
                            pass
            elif (
                len(unique_endpoints) == 1
                and unique_endpoints[0] not in live_prices
                and api_estimate_fallback.get("total_cost") is not None
            ):
                try:
                    est_endpoints_map[unique_endpoints[0]] = float(api_estimate_fallback["total_cost"])
                except (TypeError, ValueError):
                    pass

        # Track how many items share an endpoint when splitting est_endpoints_map
        ep_counts: Dict[str, int] = {}
        for it in cleaned_items:
            ep_counts[it["endpoint_id"]] = ep_counts.get(it["endpoint_id"], 0) + 1

        for it in cleaned_items:
            ep = it["endpoint_id"]
            if ep in live_prices:
                lp = live_prices[ep]
                unit = lp["unit"]
                unit_price = float(lp["unit_price"])
                curated = get_curated_model(ep, models=catalog_models)
                default_qty = float(curated.get("default_quantity", 1.0)) if curated else 1.0
                qty = resolve_item_quantity(it, unit, default_qty)
                est = round(unit_price * qty, 6)
                entry = {
                    "endpoint_id": ep,
                    "quantity": round(qty, 6),
                    "unit": unit,
                    "unit_price": unit_price,
                    "currency": lp.get("currency", "USD"),
                    "estimated_usd": est,
                    "pricing_source": "api",
                }
            elif ep in est_endpoints_map:
                curated = get_curated_model(ep, models=catalog_models)
                unit = curated["unit"] if curated else "unit"
                default_qty = float(curated.get("default_quantity", 1.0)) if curated else 1.0
                qty = resolve_item_quantity(it, unit, default_qty)
                est = round(est_endpoints_map[ep] / max(1, ep_counts[ep]), 6)
                unit_price = round(est / qty, 6) if qty > 0 else est
                entry = {
                    "endpoint_id": ep,
                    "quantity": round(qty, 6),
                    "unit": unit,
                    "unit_price": unit_price,
                    "currency": str((api_estimate_fallback or {}).get("currency") or "USD"),
                    "estimated_usd": est,
                    "pricing_source": "api_estimate",
                }
            else:
                entry = estimate_curated_item(it, models=catalog_models)
            breakdown.append(entry)
            total_est += float(entry["estimated_usd"])

        total_est = round(total_est, 6)
        daily_spent = self.ledger.today_spent_usd()
        remaining = round(max(0.0, self.config.daily_budget_usd - daily_spent), 6)
        would_exceed_call = total_est > self.config.max_call_usd
        would_exceed_daily = (daily_spent + total_est) > self.config.daily_budget_usd

        return {
            "ok": True,
            "items": breakdown,
            "total_estimated_usd": total_est,
            "daily_spent_usd": daily_spent,
            "daily_budget_usd": self.config.daily_budget_usd,
            "max_call_usd": self.config.max_call_usd,
            "remaining_daily_usd": remaining,
            "would_exceed_call_cap": would_exceed_call,
            "would_exceed_daily_budget": would_exceed_daily,
        }

    # ------------------------------------------------------------------
    # 5. fal_upload_file
    # ------------------------------------------------------------------
    def upload_file(
        self,
        *,
        source: str,
        content_type: Optional[str] = None,
        filename: Optional[str] = None,
    ) -> Dict[str, Any]:
        src = (source or "").strip()
        if not src:
            raise ValueError("`source` is required for `fal_upload_file`.")

        if not self.config.fal_key:
            raise FalGatewayError(
                "FAL_KEY is required to upload files to fal CDN.",
                code="MISSING_FAL_KEY",
            )

        if _has_url_scheme(src):
            # Strict SSRF & scheme check (blocks file://, ftp://, localhost, private/metadata IPs)
            validate_url_ssrf(src, allow_private_urls=self.config.allow_private_urls)
            with tempfile.TemporaryDirectory(prefix="fsg_upload_") as tmpdir:
                dl = self.client.download_media(
                    src,
                    Path(tmpdir),
                    output_name=filename,
                    timeout_seconds=min(180.0, self.config.default_timeout_sec),
                )
                local_tmp = Path(dl["local_path"])
                cdn_url = self.client.upload_local_file(local_tmp)
                final_ct = content_type.strip() if content_type and content_type.strip() else dl["content_type"]
                return {
                    "ok": True,
                    "url": cdn_url,
                    "filename": dl["filename"],
                    "size_bytes": dl["size_bytes"],
                    "content_type": final_ct,
                    "sha256": dl["sha256"],
                    "source_type": "http_url",
                }

        local_path = Path(os.path.expanduser(src)).resolve()
        if not local_path.is_file():
            raise FileNotFoundError(f"Local file not found: {local_path}")

        sha256_hex, size_bytes = compute_file_sha256(local_path)
        fname = sanitize_filename(filename) if filename and filename.strip() else local_path.name
        ctype = guess_content_type(fname, explicit=content_type)
        cdn_url = self.client.upload_local_file(local_path)
        return {
            "ok": True,
            "url": cdn_url,
            "filename": fname,
            "size_bytes": size_bytes,
            "content_type": ctype,
            "sha256": sha256_hex,
            "source_type": "local",
        }

    # ------------------------------------------------------------------
    # Shared helpers: auto local-file upload, budget guard, media download
    # ------------------------------------------------------------------
    def _prepare_input_payload(
        self,
        payload: Dict[str, Any],
        *,
        auto_upload: bool = True,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        if not auto_upload:
            return dict(payload), []

        uploaded_records: List[Dict[str, Any]] = []
        upload_cache: Dict[str, Dict[str, Any]] = {}

        def _maybe_upload_str(val: str, field_path: str, key_name: Optional[str]) -> str:
            if not _is_media_key(key_name):
                return val
            s = val.strip()
            if not s or is_http_url(s) or s.startswith("data:"):
                return val
            if _has_url_scheme(s):
                # Reject non-http schemes like file:// or ftp:// when passed as media URL
                validate_url_ssrf(s, allow_private_urls=self.config.allow_private_urls)
                return val

            candidate = Path(os.path.expanduser(s)).resolve()
            if candidate.is_file():
                cache_key = str(candidate)
                if cache_key not in upload_cache:
                    upload_cache[cache_key] = self.upload_file(source=cache_key)
                res = upload_cache[cache_key]
                uploaded_records.append(
                    {
                        "field": field_path,
                        "local_path": cache_key,
                        "url": res["url"],
                        "size_bytes": res["size_bytes"],
                        "sha256": res["sha256"],
                    }
                )
                return str(res["url"])

            if _looks_like_explicit_local_path(s):
                raise FileNotFoundError(
                    f"Local file referenced in input field `{field_path}` does not exist: {candidate}"
                )
            return val

        def _transform(node: Any, path: str, key_name: Optional[str] = None) -> Any:
            if isinstance(node, dict):
                out: Dict[str, Any] = {}
                for k, v in node.items():
                    child_path = f"{path}.{k}" if path else str(k)
                    out[k] = _transform(v, child_path, key_name=str(k))
                return out
            if isinstance(node, list):
                return [
                    _transform(item, f"{path}[{i}]", key_name=key_name)
                    for i, item in enumerate(node)
                ]
            if isinstance(node, str):
                return _maybe_upload_str(node, path, key_name)
            return node

        prepared = _transform(payload, "")
        return prepared, uploaded_records

    def _enforce_budget(
        self,
        estimate_items: List[Dict[str, Any]],
        *,
        override_budget: bool = False,
    ) -> Dict[str, Any]:
        est = self.estimate_cost(estimate_items)
        if override_budget:
            return est

        reasons: List[str] = []
        if est["would_exceed_call_cap"]:
            reasons.append(
                f"estimated cost ${est['total_estimated_usd']:.4f} exceeds max_call_usd (${est['max_call_usd']:.2f})"
            )
        if est["would_exceed_daily_budget"]:
            reasons.append(
                f"projected daily spend ${est['daily_spent_usd'] + est['total_estimated_usd']:.4f} "
                f"(today ${est['daily_spent_usd']:.4f} + call ${est['total_estimated_usd']:.4f}) "
                f"exceeds daily_budget_usd (${est['daily_budget_usd']:.2f})"
            )

        if reasons:
            raise BudgetExceededError(
                "Budget guard blocked execution: "
                + "; ".join(reasons)
                + ". Pass `override_budget: true` to explicitly bypass this guard.",
                details={
                    "code": "BUDGET_EXCEEDED",
                    "budget_blocked": True,
                    "estimated_usd": est["total_estimated_usd"],
                    "max_call_usd": est["max_call_usd"],
                    "daily_spent_usd": est["daily_spent_usd"],
                    "daily_budget_usd": est["daily_budget_usd"],
                    "remaining_daily_usd": est["remaining_daily_usd"],
                    "would_exceed_call_cap": est["would_exceed_call_cap"],
                    "would_exceed_daily_budget": est["would_exceed_daily_budget"],
                    "items": est["items"],
                },
            )
        return est

    def _download_output_media(
        self,
        output: Any,
        *,
        request_id: str,
        output_dir: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        urls = _extract_media_urls(output)
        if not urls:
            return []
        dest_dir = resolve_dir(self.config.output_dir, output_dir)
        short_id = sanitize_filename(request_id[:12], fallback="fal")
        downloaded: List[Dict[str, Any]] = []
        used_names: set[str] = set()

        for idx, item in enumerate(urls):
            raw_fname = item.get("filename")
            explicit_name: Optional[str] = None
            if raw_fname:
                clean_name = sanitize_filename(raw_fname)
                candidate = f"{short_id}_{idx + 1}_{clean_name}"
                if candidate in used_names:
                    stem = Path(candidate).stem
                    suf = Path(candidate).suffix
                    candidate = f"{stem}_{idx + 1}{suf}"
                used_names.add(candidate)
                explicit_name = candidate
            else:
                parsed_name = Path(urlparse(str(item["url"])).path).name
                if parsed_name:
                    clean_name = sanitize_filename(parsed_name)
                    candidate = f"{short_id}_{idx + 1}_{clean_name}"
                    used_names.add(candidate)
                    explicit_name = candidate

            dl = self.client.download_media(
                str(item["url"]),
                dest_dir,
                output_name=explicit_name,
                timeout_seconds=min(180.0, self.config.default_timeout_sec),
            )
            downloaded.append(
                {
                    "field": item["field"],
                    "url": item["url"],
                    "local_path": dl["local_path"],
                    "filename": dl["filename"],
                    "size_bytes": dl["size_bytes"],
                    "sha256": dl["sha256"],
                    "content_type": dl["content_type"],
                }
            )
        return downloaded

    def _build_queue_urls(self, endpoint_id: str, request_id: str) -> Dict[str, str]:
        ep = endpoint_id.strip().strip("/")
        base = f"{self.config.queue_base_url}/{ep}/requests/{request_id}"
        return {
            "status_url": f"{base}/status",
            "response_url": base,
            "cancel_url": f"{base}/cancel",
        }

    # ------------------------------------------------------------------
    # 6. fal_run
    # ------------------------------------------------------------------
    def run(
        self,
        *,
        endpoint_id: str,
        input_payload: Dict[str, Any],
        auto_upload_local_files: bool = True,
        adapt_input_to_schema: bool = True,
        download_outputs: bool = True,
        output_dir: Optional[str] = None,
        sync_mode: bool = False,
        timeout_sec: Optional[float] = None,
        poll_interval_sec: float = 2.0,
        override_budget: bool = False,
        label: Optional[str] = None,
    ) -> Dict[str, Any]:
        ep = (endpoint_id or "").strip().strip("/")
        if not ep:
            raise ValueError("`endpoint_id` is required for `fal_run`.")
        if not isinstance(input_payload, dict):
            raise ValueError("`input` must be a JSON object for `fal_run`.")
        if not self.config.fal_key:
            raise FalGatewayError("FAL_KEY is required for `fal_run`.", code="MISSING_FAL_KEY")

        catalog_models, _ = self._get_catalog_models()
        est_item = infer_estimate_item_from_input(ep, input_payload, models=catalog_models)
        est = self._enforce_budget([est_item], override_budget=override_budget)
        estimated_usd = float(est["total_estimated_usd"])
        pricing_source = est["items"][0]["pricing_source"] if est["items"] else "curated"

        schema_adaptations: List[str] = []
        working_input = dict(input_payload)
        if adapt_input_to_schema:
            in_fields = self._resolve_input_fields_for_adaptation(ep, catalog_models=catalog_models)
            working_input, schema_adaptations = coerce_input_for_schema(working_input, in_fields)

        prepared_input, uploaded_inputs = self._prepare_input_payload(
            working_input, auto_upload=auto_upload_local_files
        )

        effective_timeout = float(timeout_sec if timeout_sec is not None else self.config.default_timeout_sec)
        poll_interval = max(0.05, min(30.0, float(poll_interval_sec)))
        started = time.monotonic()

        if sync_mode:
            output, header_req_id = self.client.run_sync(ep, prepared_input, timeout_sec=effective_timeout)
            request_id = header_req_id or f"sync_{uuid.uuid4().hex[:16]}"
            elapsed = round(time.monotonic() - started, 3)
            downloaded = (
                self._download_output_media(output, request_id=request_id, output_dir=output_dir)
                if download_outputs
                else []
            )
            self.ledger.upsert_job(
                request_id,
                {
                    "endpoint_id": ep,
                    "status": "COMPLETED",
                    "mode": "sync",
                    "estimated_usd": estimated_usd,
                    "pricing_source": pricing_source,
                    "elapsed_sec": elapsed,
                    "label": label,
                    "completed_at": utc_now_iso(),
                    "downloaded_files": downloaded,
                    "uploaded_inputs": uploaded_inputs,
                },
            )
            self.ledger.record_entry(
                {
                    "request_id": request_id,
                    "endpoint_id": ep,
                    "mode": "sync",
                    "status": "COMPLETED",
                    "estimated_usd": estimated_usd,
                    "pricing_source": pricing_source,
                    "elapsed_sec": elapsed,
                    "label": label,
                }
            )
            return {
                "ok": True,
                "request_id": request_id,
                "endpoint_id": ep,
                "status": "COMPLETED",
                "mode": "sync",
                "elapsed_sec": elapsed,
                "estimated_usd": estimated_usd,
                "pricing_source": pricing_source,
                "override_budget": override_budget,
                "schema_adaptations": schema_adaptations,
                "uploaded_inputs": uploaded_inputs,
                "output": output,
                "downloaded_files": downloaded,
            }

        # Queue submit + poll until COMPLETED or timeout
        sub = self.client.submit_queue(ep, prepared_input)
        request_id = str(sub.get("request_id") or "").strip()
        if not request_id:
            raise FalGatewayError("fal.ai queue submit response missing `request_id`.")

        fallback_urls = self._build_queue_urls(ep, request_id)
        status_url = str(sub.get("status_url") or fallback_urls["status_url"])
        response_url = str(sub.get("response_url") or fallback_urls["response_url"])
        cancel_url = str(sub.get("cancel_url") or fallback_urls["cancel_url"])
        init_status = str(sub.get("status") or "IN_QUEUE").upper()

        self.ledger.upsert_job(
            request_id,
            {
                "endpoint_id": ep,
                "status": init_status,
                "mode": "queue_sync",
                "status_url": status_url,
                "response_url": response_url,
                "cancel_url": cancel_url,
                "estimated_usd": estimated_usd,
                "pricing_source": pricing_source,
                "label": label,
                "queue_position": sub.get("queue_position"),
                "uploaded_inputs": uploaded_inputs,
            },
        )
        self.ledger.record_entry(
            {
                "request_id": request_id,
                "endpoint_id": ep,
                "mode": "queue_sync",
                "status": init_status,
                "estimated_usd": estimated_usd,
                "pricing_source": pricing_source,
                "label": label,
            }
        )

        deadline = started + effective_timeout
        last_status = init_status
        last_status_payload: Dict[str, Any] = sub

        while last_status != "COMPLETED":
            if time.monotonic() >= deadline:
                self.ledger.upsert_job(request_id, {"status": last_status})
                raise FalGatewayError(
                    f"fal_run timed out after {effective_timeout:.1f}s waiting for job {request_id} "
                    f"(last status: {last_status}). Use `fal_job_status` with request_id={request_id!r} to continue polling.",
                    code="TIMEOUT",
                    details={"request_id": request_id, "endpoint_id": ep, "last_status": last_status},
                )
            st_resp = self.client.get_queue_status(status_url, include_logs=True)
            last_status_payload = st_resp
            last_status = str(st_resp.get("status") or last_status).upper()
            self.ledger.upsert_job(
                request_id,
                {
                    "status": last_status,
                    "queue_position": st_resp.get("queue_position"),
                },
            )
            if last_status == "COMPLETED":
                break
            if last_status in ("FAILED", "CANCELLED", "ERROR"):
                self.ledger.record_entry(
                    {
                        "request_id": request_id,
                        "endpoint_id": ep,
                        "mode": "queue_sync",
                        "status": last_status,
                        "estimated_usd": 0.0 if last_status == "CANCELLED" else estimated_usd,
                        "elapsed_sec": round(time.monotonic() - started, 3),
                        "label": label,
                    }
                )
                raise FalGatewayError(
                    f"fal.ai job {request_id} ended with status {last_status}: {st_resp.get('error') or ''}".strip(),
                    code="JOB_FAILED",
                    details={"request_id": request_id, "endpoint_id": ep, "status": last_status},
                )
            remaining_sec = deadline - time.monotonic()
            if remaining_sec <= 0:
                continue
            time.sleep(min(poll_interval, remaining_sec))

        output = self.client.get_queue_result(response_url)
        elapsed = round(time.monotonic() - started, 3)
        downloaded = (
            self._download_output_media(output, request_id=request_id, output_dir=output_dir)
            if download_outputs
            else []
        )

        self.ledger.upsert_job(
            request_id,
            {
                "status": "COMPLETED",
                "elapsed_sec": elapsed,
                "completed_at": utc_now_iso(),
                "metrics": last_status_payload.get("metrics"),
                "downloaded_files": downloaded,
            },
        )
        self.ledger.record_entry(
            {
                "request_id": request_id,
                "endpoint_id": ep,
                "mode": "queue_sync",
                "status": "COMPLETED",
                "estimated_usd": estimated_usd,
                "pricing_source": pricing_source,
                "elapsed_sec": elapsed,
                "label": label,
            }
        )

        return {
            "ok": True,
            "request_id": request_id,
            "endpoint_id": ep,
            "status": "COMPLETED",
            "mode": "queue_sync",
            "elapsed_sec": elapsed,
            "estimated_usd": estimated_usd,
            "pricing_source": pricing_source,
            "override_budget": override_budget,
            "schema_adaptations": schema_adaptations,
            "uploaded_inputs": uploaded_inputs,
            "output": output,
            "downloaded_files": downloaded,
        }

    # ------------------------------------------------------------------
    # 7. fal_submit_job
    # ------------------------------------------------------------------
    def submit_job(
        self,
        *,
        endpoint_id: Optional[str] = None,
        input_payload: Optional[Dict[str, Any]] = None,
        batch: Optional[List[Dict[str, Any]]] = None,
        auto_upload_local_files: bool = True,
        adapt_input_to_schema: bool = True,
        override_budget: bool = False,
        label: Optional[str] = None,
        webhook_url: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not self.config.fal_key:
            raise FalGatewayError("FAL_KEY is required for `fal_submit_job`.", code="MISSING_FAL_KEY")

        is_batch = batch is not None
        specs: List[Dict[str, Any]] = []
        if is_batch:
            if not isinstance(batch, list) or len(batch) == 0:
                raise ValueError("`batch` must be a non-empty list of 1 to 8 jobs.")
            if len(batch) > 8:
                raise ValueError("`batch` supports at most 8 jobs per `fal_submit_job` call.")
            for idx, item in enumerate(batch):
                if not isinstance(item, dict) or not item.get("endpoint_id") or not isinstance(item.get("input"), dict):
                    raise ValueError(f"batch[{idx}] must include `endpoint_id` (string) and `input` (object).")
                wh = item.get("webhook_url") or webhook_url
                if wh:
                    validate_url_ssrf(str(wh), allow_private_urls=self.config.allow_private_urls)
                specs.append(
                    {
                        "endpoint_id": str(item["endpoint_id"]).strip().strip("/"),
                        "input": item["input"],
                        "label": item.get("label") or label,
                        "webhook_url": str(wh) if wh else None,
                    }
                )
        else:
            ep = (endpoint_id or "").strip().strip("/")
            if not ep or not isinstance(input_payload, dict):
                raise ValueError(
                    "Provide either (`endpoint_id` + `input`) for a single job, or `batch` (1-8 jobs) for `fal_submit_job`."
                )
            if webhook_url:
                validate_url_ssrf(str(webhook_url), allow_private_urls=self.config.allow_private_urls)
            specs.append(
                {
                    "endpoint_id": ep,
                    "input": input_payload,
                    "label": label,
                    "webhook_url": str(webhook_url) if webhook_url else None,
                }
            )

        # Pre-run budget check across entire single or batch submission BEFORE calling fal
        catalog_models, _ = self._get_catalog_models()
        estimate_items = [
            infer_estimate_item_from_input(s["endpoint_id"], s["input"], models=catalog_models)
            for s in specs
        ]
        est = self._enforce_budget(estimate_items, override_budget=override_budget)

        submitted_jobs: List[Dict[str, Any]] = []
        for idx, spec in enumerate(specs):
            ep = spec["endpoint_id"]
            item_est = est["items"][idx]
            item_usd = float(item_est["estimated_usd"])
            item_source = item_est["pricing_source"]

            schema_adaptations: List[str] = []
            working_input = dict(spec["input"])
            if adapt_input_to_schema:
                in_fields = self._resolve_input_fields_for_adaptation(ep, catalog_models=catalog_models)
                working_input, schema_adaptations = coerce_input_for_schema(working_input, in_fields)

            prepared_input, uploaded_inputs = self._prepare_input_payload(
                working_input, auto_upload=auto_upload_local_files
            )
            sub = self.client.submit_queue(ep, prepared_input, webhook_url=spec["webhook_url"])
            request_id = str(sub.get("request_id") or "").strip()
            if not request_id:
                raise FalGatewayError(f"fal.ai queue submit for {ep} returned no `request_id`.")

            fallback_urls = self._build_queue_urls(ep, request_id)
            created_at = utc_now_iso()
            job_record = self.ledger.upsert_job(
                request_id,
                {
                    "endpoint_id": ep,
                    "status": str(sub.get("status") or "IN_QUEUE").upper(),
                    "mode": "queue_async",
                    "status_url": str(sub.get("status_url") or fallback_urls["status_url"]),
                    "response_url": str(sub.get("response_url") or fallback_urls["response_url"]),
                    "cancel_url": str(sub.get("cancel_url") or fallback_urls["cancel_url"]),
                    "created_at": created_at,
                    "estimated_usd": item_usd,
                    "pricing_source": item_source,
                    "label": spec["label"],
                    "queue_position": sub.get("queue_position"),
                    "uploaded_inputs": uploaded_inputs,
                    "schema_adaptations": schema_adaptations,
                },
            )
            self.ledger.record_entry(
                {
                    "request_id": request_id,
                    "endpoint_id": ep,
                    "mode": "queue_async",
                    "status": job_record["status"],
                    "estimated_usd": item_usd,
                    "pricing_source": item_source,
                    "label": spec["label"],
                }
            )
            submitted_jobs.append(job_record)

        if is_batch:
            return {
                "ok": True,
                "batch": True,
                "submitted_count": len(submitted_jobs),
                "total_estimated_usd": est["total_estimated_usd"],
                "override_budget": override_budget,
                "jobs": submitted_jobs,
            }

        job = submitted_jobs[0]
        return {
            "ok": True,
            "batch": False,
            "request_id": job["request_id"],
            "endpoint_id": job["endpoint_id"],
            "status": job["status"],
            "status_url": job["status_url"],
            "response_url": job["response_url"],
            "cancel_url": job["cancel_url"],
            "created_at": job["created_at"],
            "estimated_usd": job["estimated_usd"],
            "label": job.get("label"),
            "override_budget": override_budget,
            "schema_adaptations": job.get("schema_adaptations") or [],
            "uploaded_inputs": job.get("uploaded_inputs") or [],
            "jobs": submitted_jobs,
        }

    # ------------------------------------------------------------------
    # 8. fal_list_jobs
    # ------------------------------------------------------------------
    def list_jobs(
        self,
        *,
        status: Optional[str] = None,
        endpoint_id: Optional[str] = None,
        limit: int = 50,
        refresh_active: bool = False,
    ) -> Dict[str, Any]:
        refreshed_count = 0
        if refresh_active and self.config.fal_key:
            all_jobs = self.ledger.load_jobs()
            ep_filter = endpoint_id.strip().strip("/").lower() if endpoint_id and endpoint_id.strip() else None
            for req_id, job in all_jobs.items():
                cur_status = str(job.get("status") or "").upper()
                if cur_status not in ACTIVE_STATUSES:
                    continue
                if ep_filter and ep_filter not in str(job.get("endpoint_id") or "").lower():
                    continue
                status_url = job.get("status_url")
                if not status_url and job.get("endpoint_id"):
                    status_url = self._build_queue_urls(str(job["endpoint_id"]), req_id)["status_url"]
                if not status_url:
                    continue
                try:
                    st = self.client.get_queue_status(str(status_url), include_logs=False)
                    new_status = str(st.get("status") or cur_status).upper()
                    self.ledger.upsert_job(
                        req_id,
                        {
                            "status": new_status,
                            "queue_position": st.get("queue_position"),
                        },
                    )
                    refreshed_count += 1
                except FalGatewayError as exc:
                    self.ledger.upsert_job(
                        req_id, {"refresh_error": self.config.redact_text(str(exc))}
                    )

        jobs = self.ledger.list_jobs(status=status, endpoint_id=endpoint_id, limit=limit)
        counts = self.ledger.job_counts()
        return {
            "ok": True,
            "count": len(jobs),
            "total_tracked": counts["tracked_jobs_count"],
            "active_jobs_count": counts["active_jobs_count"],
            "refreshed_count": refreshed_count,
            "jobs": jobs,
        }

    # ------------------------------------------------------------------
    # 9. fal_job_status
    # ------------------------------------------------------------------
    def job_status(
        self,
        *,
        request_id: str,
        endpoint_id: Optional[str] = None,
        download_outputs: bool = True,
        output_dir: Optional[str] = None,
        include_logs: bool = True,
    ) -> Dict[str, Any]:
        req_id = (request_id or "").strip()
        if not req_id:
            raise ValueError("`request_id` is required for `fal_job_status`.")
        if not self.config.fal_key:
            raise FalGatewayError("FAL_KEY is required for `fal_job_status`.", code="MISSING_FAL_KEY")

        saved = self.ledger.get_job(req_id) or {}
        ep = (endpoint_id or saved.get("endpoint_id") or "").strip().strip("/")

        status_url = saved.get("status_url")
        response_url = saved.get("response_url")
        cancel_url = saved.get("cancel_url")

        if not status_url or not response_url:
            if not ep:
                raise FalGatewayError(
                    f"Job {req_id!r} was not found in local jobs.json. Provide `endpoint_id` to build queue URLs.",
                    code="JOB_NOT_FOUND",
                )
            built = self._build_queue_urls(ep, req_id)
            status_url = status_url or built["status_url"]
            response_url = response_url or built["response_url"]
            cancel_url = cancel_url or built["cancel_url"]

        st_resp = self.client.get_queue_status(str(status_url), include_logs=include_logs)
        cur_status = str(st_resp.get("status") or saved.get("status") or "UNKNOWN").upper()

        update_fields: Dict[str, Any] = {
            "endpoint_id": ep or saved.get("endpoint_id") or "unknown",
            "status": cur_status,
            "status_url": str(status_url),
            "response_url": str(response_url),
            "cancel_url": str(cancel_url or ""),
            "queue_position": st_resp.get("queue_position"),
        }
        if st_resp.get("metrics") is not None:
            update_fields["metrics"] = st_resp.get("metrics")

        output: Any = None
        downloaded_files: List[Dict[str, Any]] = []
        elapsed_sec: Optional[float] = saved.get("elapsed_sec")

        if cur_status == "COMPLETED":
            output = self.client.get_queue_result(str(response_url))
            if download_outputs:
                downloaded_files = self._download_output_media(
                    output, request_id=req_id, output_dir=output_dir
                )
            metrics = st_resp.get("metrics")
            if isinstance(metrics, dict) and isinstance(metrics.get("inference_time"), (int, float)):
                elapsed_sec = round(float(metrics["inference_time"]), 3)
            elif saved.get("created_at"):
                try:
                    c_dt = dt.datetime.fromisoformat(str(saved["created_at"]).replace("Z", "+00:00"))
                    elapsed_sec = round(max(0.0, (utc_now() - c_dt).total_seconds()), 3)
                except ValueError:
                    pass

            update_fields["completed_at"] = saved.get("completed_at") or utc_now_iso()
            update_fields["elapsed_sec"] = elapsed_sec
            update_fields["downloaded_files"] = downloaded_files

            est_usd = saved.get("estimated_usd")
            if est_usd is None and ep:
                catalog_models, _ = self._get_catalog_models()
                est_usd = estimate_curated_item({"endpoint_id": ep}, models=catalog_models)["estimated_usd"]
                update_fields["estimated_usd"] = est_usd

            self.ledger.record_entry(
                {
                    "request_id": req_id,
                    "endpoint_id": update_fields["endpoint_id"],
                    "mode": saved.get("mode") or "queue_async",
                    "status": "COMPLETED",
                    "estimated_usd": float(est_usd) if est_usd is not None else 0.0,
                    "pricing_source": saved.get("pricing_source") or "curated",
                    "elapsed_sec": elapsed_sec,
                    "label": saved.get("label"),
                }
            )

        updated_job = self.ledger.upsert_job(req_id, update_fields)

        result: Dict[str, Any] = {
            "ok": True,
            "request_id": req_id,
            "endpoint_id": updated_job.get("endpoint_id"),
            "status": cur_status,
            "queue_position": st_resp.get("queue_position"),
            "logs": st_resp.get("logs") if include_logs else None,
            "metrics": st_resp.get("metrics"),
            "estimated_usd": updated_job.get("estimated_usd"),
            "elapsed_sec": elapsed_sec,
            "job": updated_job,
        }
        if cur_status == "COMPLETED":
            result["output"] = output
            result["downloaded_files"] = downloaded_files
        return result

    # ------------------------------------------------------------------
    # 10. fal_job_cancel
    # ------------------------------------------------------------------
    def job_cancel(
        self,
        *,
        request_id: str,
        endpoint_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        req_id = (request_id or "").strip()
        if not req_id:
            raise ValueError("`request_id` is required for `fal_job_cancel`.")
        if not self.config.fal_key:
            raise FalGatewayError("FAL_KEY is required for `fal_job_cancel`.", code="MISSING_FAL_KEY")

        saved = self.ledger.get_job(req_id) or {}
        ep = (endpoint_id or saved.get("endpoint_id") or "").strip().strip("/")
        cancel_url = saved.get("cancel_url")
        if not cancel_url:
            if not ep:
                raise FalGatewayError(
                    f"Job {req_id!r} was not found in local jobs.json. Provide `endpoint_id` to build cancel_url.",
                    code="JOB_NOT_FOUND",
                )
            cancel_url = self._build_queue_urls(ep, req_id)["cancel_url"]

        remote_resp = self.client.cancel_queue_job(str(cancel_url))
        now_iso = utc_now_iso()
        updated = self.ledger.upsert_job(
            req_id,
            {
                "endpoint_id": ep or saved.get("endpoint_id") or "unknown",
                "status": "CANCELLED",
                "cancel_url": str(cancel_url),
                "cancelled_at": now_iso,
            },
        )
        self.ledger.record_entry(
            {
                "request_id": req_id,
                "endpoint_id": updated["endpoint_id"],
                "mode": saved.get("mode") or "queue_async",
                "status": "CANCELLED",
                "estimated_usd": 0.0,
                "label": saved.get("label"),
            }
        )
        return {
            "ok": True,
            "request_id": req_id,
            "endpoint_id": updated["endpoint_id"],
            "status": "CANCELLED",
            "cancel_url": str(cancel_url),
            "remote_response": remote_resp,
            "job": updated,
        }

    # ------------------------------------------------------------------
    # 11. fal_usage_summary
    # ------------------------------------------------------------------
    def _parse_remote_usage(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize official GET /v1/models/usage payload into total_usd and by_endpoint."""
        total = 0.0
        by_ep: Dict[str, Dict[str, Any]] = {}

        def _ingest_records(records: Any) -> None:
            nonlocal total
            if not isinstance(records, list):
                return
            for rec in records:
                if not isinstance(rec, dict):
                    continue
                if isinstance(rec.get("results"), list):
                    _ingest_records(rec["results"])
                    continue
                ep = str(rec.get("endpoint_id") or "unknown")
                qty = float(rec.get("quantity") or 0.0)
                unit_price = rec.get("unit_price")
                cost = rec.get("cost")
                if cost is None and unit_price is not None:
                    cost = qty * float(unit_price)
                cost_f = float(cost or 0.0)
                total += cost_f
                b = by_ep.setdefault(ep, {"endpoint_id": ep, "quantity": 0.0, "total_usd": 0.0})
                b["quantity"] += qty
                b["total_usd"] += cost_f

        if isinstance(raw.get("summary"), list) and raw["summary"]:
            _ingest_records(raw["summary"])
        elif isinstance(raw.get("time_series"), list):
            _ingest_records(raw["time_series"])
        elif isinstance(raw.get("results"), list):
            _ingest_records(raw["results"])

        return {
            "total_usd": round(total, 6),
            "by_endpoint": [
                {
                    "endpoint_id": b["endpoint_id"],
                    "quantity": round(b["quantity"], 6),
                    "total_usd": round(b["total_usd"], 6),
                }
                for b in sorted(by_ep.values(), key=lambda x: -x["total_usd"])
            ],
            "has_more": bool(raw.get("has_more", False)),
        }

    def usage_summary(
        self,
        *,
        days: int = 30,
        endpoint_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        days_clamped = max(1, min(365, int(days)))
        local_summary = self.ledger.summarize(days=days_clamped, endpoint_id=endpoint_id)

        remote_usage_available = False
        remote_usage: Optional[Dict[str, Any]] = None
        remote_usage_note: Optional[str] = None

        if self.config.fal_key:
            end_dt = utc_now()
            start_dt = end_dt - dt.timedelta(days=days_clamped)
            try:
                raw_usage = self.client.get_usage(
                    start=start_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    end=end_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    endpoint_id=endpoint_id,
                )
                remote_usage = self._parse_remote_usage(raw_usage)
                remote_usage_available = True
            except FalGatewayError as exc:
                if exc.status_code in (401, 403):
                    remote_usage_note = (
                        f"Official /v1/models/usage returned HTTP {exc.status_code} "
                        "(FAL_KEY likely lacks Admin/billing scope); returning local ledger summary."
                    )
                else:
                    remote_usage_note = (
                        f"Official /v1/models/usage unavailable ({self.config.redact_text(str(exc))}); "
                        "returning local ledger summary."
                    )
        else:
            remote_usage_note = "FAL_KEY not configured; returning local ledger summary."

        today_spent = local_summary["today_spent_usd"]
        remaining_daily = round(max(0.0, self.config.daily_budget_usd - today_spent), 6)

        if remote_usage_available and remote_usage is not None and (
            remote_usage["total_usd"] > 0 or local_summary["total_usd"] == 0
        ):
            combined_total = remote_usage["total_usd"]
            total_source = "remote_usage_api"
        else:
            combined_total = local_summary["total_usd"]
            total_source = "local_ledger"

        return {
            "ok": True,
            "window_days": local_summary["window_days"],
            "start_date": local_summary["start_date"],
            "end_date": local_summary["end_date"],
            "endpoint_filter": endpoint_id,
            "total_usd": combined_total,
            "total_usd_source": total_source,
            "local_total_usd": local_summary["total_usd"],
            "today_spent_usd": today_spent,
            "daily_budget_usd": self.config.daily_budget_usd,
            "max_call_usd": self.config.max_call_usd,
            "remaining_daily_usd": remaining_daily,
            "local_run_count": local_summary["run_count"],
            "by_endpoint": local_summary["by_endpoint"],
            "daily_series": local_summary["daily_series"],
            "recent_runs": local_summary["recent_runs"],
            "remote_usage_available": remote_usage_available,
            "remote_usage": remote_usage,
            "remote_usage_note": remote_usage_note,
        }
