"""Comprehensive test suite for fal-studio-gateway-mcp.

Covers:
- ASP v1 manifest schema & exact parity with MCP tools/list (all 11 actions)
- Strict additionalProperties schema validation
- Secret redaction (redact_secrets helper, tool outputs, errors, tracebacks, jobs.json, ledger.jsonl)
- Budget guards (max_call_usd, daily_budget_usd, batch guard, explicit override_budget)
- Curated 2026 SOTA catalog + mocked remote search, OpenAPI 3.0 schema, and pricing/estimate
- Local & HTTP URL uploads via fal_client.upload_file + recursive auto_upload_local_files
- Queue lifecycle: fal_submit_job (single + batch) -> fal_list_jobs (refresh_active) -> fal_job_status (COMPLETED + atomic download) -> fal_job_cancel
- Synchronous fal_run (queue submit+poll & direct sync_mode)
- Local ledger deduplication, daily_series, by_endpoint, and fal_usage_summary (200 OK & 401/403 graceful degradation)
- Strict SSRF blocking (loopback, RFC1918, link-local, metadata, IPv6-mapped, DNS rebinding, redirect to private IP, non-http schemes)
- Full stdio JSON-RPC 2.0 MCP handshake, tool dispatch, error codes, and CLI smoke tests
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import socket
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest import mock

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fal_studio_gateway import __version__  # noqa: E402
from fal_studio_gateway.catalog import CATEGORIES, CURATED_MODELS  # noqa: E402
from fal_studio_gateway.cli import main as cli_main  # noqa: E402
from fal_studio_gateway.client import FalAPIClient, validate_url_ssrf  # noqa: E402
from fal_studio_gateway.config import (  # noqa: E402
    REDACTED_PLACEHOLDER,
    BudgetExceededError,
    FalGatewayError,
    GatewayConfig,
    load_config,
    redact_data,
    redact_secrets,
)
from fal_studio_gateway.engine import FalStudioGateway  # noqa: E402
from fal_studio_gateway.ledger import GatewayLedger  # noqa: E402
from fal_studio_gateway.mcp_server import (  # noqa: E402
    SERVER_NAME,
    TOOL_DEFINITIONS,
    FalStudioGatewayMCPServer,
)

EXPECTED_ACTIONS: Dict[str, Tuple[str, Optional[int]]] = {
    "fal_doctor": ("read", None),
    "fal_search_models": ("read", None),
    "fal_model_schema": ("read", None),
    "fal_estimate_cost": ("read", None),
    "fal_upload_file": ("write", 180000),
    "fal_run": ("write", 300000),
    "fal_submit_job": ("write", 120000),
    "fal_list_jobs": ("read", None),
    "fal_job_status": ("read", 120000),
    "fal_job_cancel": ("write", None),
    "fal_usage_summary": ("read", None),
}

REQUIRED_CURATED_ENDPOINTS = {
    "fal-ai/veo3.1",
    "fal-ai/veo3.1/fast",
    "fal-ai/veo3.1/image-to-video",
    "kling/v4/text-to-video",
    "kling/v4/image-to-video",
    "fal-ai/kling-video/v3/standard/image-to-video",
    "bytedance/seedance-2.0/fast/text-to-video",
    "bytedance/seedance-2.0/us/image-to-video",
    "sand-ai/magi-2/text-to-video",
    "sand-ai/magi-2/image-to-video",
    "sand-ai/magi-2/reference-to-video",
    "fal-ai/flux-2-pro",
    "fal-ai/flux-2-pro/edit",
    "fal-ai/flux-2/turbo",
    "fal-ai/flux-pro/kontext",
    "fal-ai/flux-pro/kontext/max",
    "fal-ai/recraft/v3/text-to-image",
    "fal-ai/recraft/vectorize",
    "fal-ai/bytedance/omnihuman",
    "fal-ai/fashn/tryon/v1.6",
    "fal-ai/sync-lipsync/v2/pro",
    "fal-ai/minimax/speech-2.8-hd",
    "fal-ai/elevenlabs/tts/eleven-v3",
    "fal-ai/flux-lora-fast-training",
}


def _strip_descriptions(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_descriptions(v) for k, v in obj.items() if k != "description"}
    if isinstance(obj, list):
        return [_strip_descriptions(x) for x in obj]
    return obj


def _assert_strict_schemas(schema: Any, path: str = "root") -> None:
    if isinstance(schema, dict):
        if schema.get("type") == "object":
            # Free-form fal model `input` parameter explicitly permits arbitrary model params
            is_freeform_model_input = path.endswith(".properties.input")
            if is_freeform_model_input:
                assert schema.get("additionalProperties") is True
            else:
                assert schema.get("additionalProperties") is False, (
                    f"{path} must declare additionalProperties: false"
                )
        for k, v in schema.items():
            _assert_strict_schemas(v, f"{path}.{k}")
    elif isinstance(schema, list):
        for idx, item in enumerate(schema):
            _assert_strict_schemas(item, f"{path}[{idx}]")


def _make_config(tmp_path: Path, **overrides: Any) -> GatewayConfig:
    defaults: Dict[str, Any] = {
        "fal_key": None,
        "output_dir": tmp_path / "outputs",
        "state_dir": tmp_path / "state",
        "max_call_usd": 5.0,
        "daily_budget_usd": 25.0,
        "default_timeout_sec": 300.0,
        "allow_private_urls": False,
    }
    defaults.update(overrides)
    return GatewayConfig(**defaults).validate()


def _mock_public_dns(host: str, port: Any, *args: Any, **kwargs: Any) -> List[Any]:
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", int(port or 443)))]


def _call_mcp(
    server: FalStudioGatewayMCPServer,
    name: str,
    arguments: Dict[str, Any],
) -> Tuple[Dict[str, Any], bool]:
    resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }
    )
    assert resp is not None
    result = resp["result"]
    payload = json.loads(result["content"][0]["text"])
    return payload, bool(result.get("isError"))


# ---------------------------------------------------------------------------
# 1. Manifest schema & MCP tools/list parity
# ---------------------------------------------------------------------------
def test_manifest_schema_and_mcp_parity() -> None:
    manifest_path = ROOT / "manifest.avemo.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["schemaVersion"] == "1"
    assert manifest["slug"] == "fal-studio-gateway"
    assert manifest["version"] == __version__ == "1.1.0"
    assert manifest["name"] == "fal.ai Studio Gateway"
    assert manifest["category"] == "automation"
    assert manifest["homepageUrl"] == "https://github.com/juliusyolo/fal-studio-gateway-mcp"
    assert manifest["docsUrl"] == "https://github.com/juliusyolo/fal-studio-gateway-mcp#readme"

    driver = manifest["driver"]
    assert driver["kind"] == "mcp"
    assert driver["transport"] == "stdio"
    assert driver["command"] == "uvx"
    assert driver["timeoutMs"] == 300000
    assert driver["args"] == [
        "--quiet",
        "--from",
        "git+https://github.com/juliusyolo/fal-studio-gateway-mcp@v1.1.0",
        "fal-studio-gateway-mcp",
    ]
    assert driver["env"] == {
        "FAL_KEY": "{{secret.falKey}}",
        "FAL_GATEWAY_OUTPUT_DIR": "{{config.outputDir}}",
        "FAL_GATEWAY_STATE_DIR": "{{config.stateDir}}",
        "FAL_GATEWAY_MAX_CALL_USD": "{{config.maxCallUsd}}",
        "FAL_GATEWAY_DAILY_BUDGET_USD": "{{config.dailyBudgetUsd}}",
        "FAL_GATEWAY_DEFAULT_TIMEOUT_SEC": "{{config.defaultTimeoutSec}}",
        "FAL_GATEWAY_REGISTRY_URL": "{{config.registryUrl}}",
    }

    cfg_schema = manifest["configSchema"]
    assert cfg_schema["outputDir"]["defaultValue"] == "~/fal-studio-outputs"
    assert cfg_schema["stateDir"]["defaultValue"] == "~/.fal-studio-gateway"
    assert cfg_schema["maxCallUsd"]["defaultValue"] == 5.0
    assert cfg_schema["dailyBudgetUsd"]["defaultValue"] == 25.0
    assert cfg_schema["defaultTimeoutSec"]["defaultValue"] == 300
    assert cfg_schema["registryUrl"]["defaultValue"] == (
        "https://raw.githubusercontent.com/juliusyolo/fal-studio-gateway-mcp/main/registry/curated_models.json"
    )

    sec_schema = manifest["secretsSchema"]
    assert "falKey" in sec_schema
    assert sec_schema["falKey"]["required"] is False

    manifest_actions = manifest["actions"]
    assert len(manifest_actions) == 11
    assert len(TOOL_DEFINITIONS) == 11

    m_by_name = {a["name"]: a for a in manifest_actions}
    t_by_name = {t["name"]: t for t in TOOL_DEFINITIONS}

    assert set(m_by_name.keys()) == set(EXPECTED_ACTIONS.keys())
    assert set(t_by_name.keys()) == set(EXPECTED_ACTIONS.keys())

    for name, (expected_risk, expected_timeout) in EXPECTED_ACTIONS.items():
        ma = m_by_name[name]
        ta = t_by_name[name]
        assert ma["risk"] == expected_risk
        assert ma.get("timeoutMs") == expected_timeout
        assert _strip_descriptions(ma["inputSchema"]) == _strip_descriptions(ta["inputSchema"])
        _assert_strict_schemas(ma["inputSchema"], path=f"manifest.{name}")
        _assert_strict_schemas(ta["inputSchema"], path=f"mcp.{name}")
        assert ta["annotations"]["readOnlyHint"] is (expected_risk == "read")


# ---------------------------------------------------------------------------
# 2. Config loading & secret redaction
# ---------------------------------------------------------------------------
def test_config_ignores_unexpanded_avemo_templates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAL_KEY", "{{secret.falKey}}")
    monkeypatch.setenv("FAL_GATEWAY_OUTPUT_DIR", "{{config.outputDir}}")
    monkeypatch.setenv("FAL_GATEWAY_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("FAL_GATEWAY_MAX_CALL_USD", "{{config.maxCallUsd}}")
    monkeypatch.setenv("FAL_GATEWAY_DAILY_BUDGET_USD", "40.5")
    monkeypatch.setenv("FAL_GATEWAY_DEFAULT_TIMEOUT_SEC", "180")
    monkeypatch.delenv("FAL_KEY_ID", raising=False)
    monkeypatch.delenv("FAL_KEY_SECRET", raising=False)

    cfg = load_config()
    assert cfg.fal_key is None
    assert cfg.max_call_usd == 5.0
    assert cfg.daily_budget_usd == 40.5
    assert cfg.default_timeout_sec == 180.0
    assert cfg.state_dir == (tmp_path / "state").resolve()


def test_secret_redaction_everywhere(tmp_path: Path) -> None:
    secret_key = "fal_key_id_998877:super_secret_token_xyz123456"
    raw = (
        f"Request failed with Authorization: Key {secret_key} and "
        f"id=fal_key_id_998877 secret=super_secret_token_xyz123456 FAL_KEY=other_token_abc"
    )
    redacted = redact_secrets(raw, secret_key)
    assert secret_key not in redacted
    assert "fal_key_id_998877" not in redacted
    assert "super_secret_token_xyz123456" not in redacted
    assert "other_token_abc" not in redacted
    assert REDACTED_PLACEHOLDER in redacted

    nested = redact_data(
        {"msg": f"bad {secret_key}", "items": [{"a": "super_secret_token_xyz123456"}]},
        secret_key,
    )
    dumped = json.dumps(nested)
    assert secret_key not in dumped
    assert "super_secret_token_xyz123456" not in dumped

    # Verify doctor, error responses, jobs.json, and ledger.jsonl never leak FAL_KEY
    def _boom_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            text=f"Unauthorized for Authorization: Key {secret_key}",
        )

    cfg = _make_config(tmp_path, fal_key=secret_key)
    client = FalAPIClient(cfg, transport=httpx.MockTransport(_boom_handler))
    gw = FalStudioGateway(cfg, client=client)
    server = FalStudioGatewayMCPServer(cfg, gateway=gw)

    doc_payload, is_err = _call_mcp(server, "fal_doctor", {})
    assert not is_err
    assert doc_payload["fal_key_configured"] is True
    assert secret_key not in json.dumps(doc_payload)
    assert "super_secret_token_xyz123456" not in json.dumps(doc_payload)

    err_payload, is_err = _call_mcp(
        server,
        "fal_search_models",
        {"q": "veo", "include_curated_fallback": False},
    )
    assert is_err
    err_json = json.dumps(err_payload)
    assert secret_key not in err_json
    assert "super_secret_token_xyz123456" not in err_json
    assert REDACTED_PLACEHOLDER in err_json

    # Verify ledger & jobs files scrub any accidental secret in label
    gw.ledger.upsert_job("req_secret_test", {"endpoint_id": "fal-ai/flux-2-pro", "label": f"key={secret_key}"})
    gw.ledger.record_entry(
        {"request_id": "req_secret_test", "endpoint_id": "fal-ai/flux-2-pro", "label": secret_key, "estimated_usd": 0.05}
    )
    assert secret_key not in gw.ledger.jobs_path.read_text(encoding="utf-8")
    assert "super_secret_token_xyz123456" not in gw.ledger.jobs_path.read_text(encoding="utf-8")
    assert secret_key not in gw.ledger.ledger_path.read_text(encoding="utf-8")
    assert "super_secret_token_xyz123456" not in gw.ledger.ledger_path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 3. Curated catalog & mocked remote search / schema / estimate
# ---------------------------------------------------------------------------
def test_curated_catalog_completeness_and_offline_search(tmp_path: Path) -> None:
    curated_ids = {m["endpoint_id"] for m in CURATED_MODELS}
    assert REQUIRED_CURATED_ENDPOINTS.issubset(curated_ids)
    curated_cats = {m["category"] for m in CURATED_MODELS}
    assert set(CATEGORIES).issubset(curated_cats)

    gw = FalStudioGateway(_make_config(tmp_path, fal_key=None))
    all_res = gw.search_models(limit=50)
    assert all_res["ok"] is True
    assert all_res["source"] == "curated"
    assert all_res["count"] >= 24

    vid_res = gw.search_models(category="text-to-video")
    assert vid_res["count"] >= 5
    assert all(m["category"] == "text-to-video" for m in vid_res["models"])

    q_res = gw.search_models(q="kontext")
    assert {m["endpoint_id"] for m in q_res["models"]} == {
        "fal-ai/flux-pro/kontext",
        "fal-ai/flux-pro/kontext/max",
    }

    # Cursor pagination
    page1 = gw.search_models(limit=5)
    assert page1["count"] == 5
    assert page1["has_more"] is True
    page2 = gw.search_models(limit=5, cursor=page1["next_cursor"])
    assert page2["count"] == 5
    assert page1["models"][0]["endpoint_id"] != page2["models"][0]["endpoint_id"]

    # Offline curated schema
    sch = gw.model_schema("fal-ai/veo3.1")
    assert sch["ok"] is True
    assert sch["source"] == "curated"
    assert sch["pricing"]["unit_price"] == 0.40
    assert any(f["name"] == "prompt" and f["required"] for f in sch["input_fields"])

    # Offline curated cost estimation
    est = gw.estimate_cost(
        items=[
            {"endpoint_id": "fal-ai/veo3.1", "duration_sec": 8},
            {"endpoint_id": "fal-ai/flux-2-pro", "num_images": 4, "megapixels": 1.0},
            {"endpoint_id": "fal-ai/elevenlabs/tts/eleven-v3", "characters": 2500},
        ]
    )
    assert est["ok"] is True
    assert est["items"][0]["estimated_usd"] == pytest.approx(3.20, rel=1e-4)
    assert est["items"][1]["estimated_usd"] == pytest.approx(0.18, rel=1e-4)
    assert est["items"][2]["estimated_usd"] == pytest.approx(0.25, rel=1e-4)
    assert est["total_estimated_usd"] == pytest.approx(3.63, rel=1e-4)
    assert est["would_exceed_call_cap"] is False
    assert est["would_exceed_daily_budget"] is False


def test_mocked_remote_search_schema_and_pricing_estimate(tmp_path: Path) -> None:
    seen_auth: List[Optional[str]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("authorization"))
        path = request.url.path
        if path == "/v1/models" and request.url.params.get("expand") == "openapi-3.0":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "endpoint_id": "fal-ai/flux-2-pro",
                            "metadata": {
                                "display_name": "FLUX.2 Pro Live",
                                "category": "text-to-image",
                                "description": "Live OpenAPI schema description",
                                "tags": ["flux", "live"],
                            },
                            "openapi": {
                                "openapi": "3.0.4",
                                "paths": {
                                    "/fal-ai/flux-2-pro": {
                                        "post": {
                                            "requestBody": {
                                                "content": {
                                                    "application/json": {
                                                        "schema": {"$ref": "#/components/schemas/FluxInput"}
                                                    }
                                                }
                                            },
                                            "responses": {
                                                "200": {
                                                    "content": {
                                                        "application/json": {
                                                            "schema": {"$ref": "#/components/schemas/FluxOutput"}
                                                        }
                                                    }
                                                }
                                            },
                                        }
                                    }
                                },
                                "components": {
                                    "schemas": {
                                        "FluxInput": {
                                            "type": "object",
                                            "required": ["prompt"],
                                            "properties": {
                                                "prompt": {"type": "string", "description": "Main prompt"},
                                                "num_images": {
                                                    "type": "integer",
                                                    "default": 1,
                                                    "minimum": 1,
                                                    "maximum": 4,
                                                },
                                            },
                                        },
                                        "FluxOutput": {
                                            "type": "object",
                                            "properties": {
                                                "images": {"type": "array", "description": "Generated images"}
                                            },
                                        },
                                    }
                                },
                            },
                        }
                    ]
                },
            )
        if path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "endpoint_id": "fal-ai/custom-live-model",
                            "metadata": {
                                "display_name": "Custom Live Model",
                                "category": "text-to-video",
                                "description": "Returned from remote fal API",
                                "tags": ["live"],
                            },
                        }
                    ],
                    "next_cursor": "cur_2",
                    "has_more": True,
                },
            )
        if path == "/v1/models/pricing":
            eps = request.url.params.get_list("endpoint_id")
            prices = []
            if "fal-ai/flux-2-pro" in eps:
                prices.append(
                    {
                        "endpoint_id": "fal-ai/flux-2-pro",
                        "unit_price": 0.055,
                        "unit": "megapixel",
                        "currency": "USD",
                    }
                )
            return httpx.Response(200, json={"prices": prices})
        if path == "/v1/models/pricing/estimate":
            return httpx.Response(
                200,
                json={
                    "total_cost": 1.25,
                    "currency": "USD",
                    "endpoints": {"fal-ai/custom-live-model": {"cost": 1.25}},
                },
            )
        return httpx.Response(404, json={"detail": "not found"})

    cfg = _make_config(tmp_path, fal_key="id123456:sec987654")
    client = FalAPIClient(cfg, transport=httpx.MockTransport(_handler))
    gw = FalStudioGateway(cfg, client=client)

    sr = gw.search_models(q="custom")
    assert sr["source"] == "remote"
    assert sr["models"][0]["endpoint_id"] == "fal-ai/custom-live-model"
    assert sr["next_cursor"] == "cur_2"
    assert all(a == "Key id123456:sec987654" for a in seen_auth)

    sc = gw.model_schema("fal-ai/flux-2-pro")
    assert sc["source"] == "remote"
    assert sc["has_openapi"] is True
    assert sc["pricing"]["unit_price"] == 0.055
    assert sc["pricing"]["source"] == "api"
    assert [f["name"] for f in sc["input_fields"]] == ["prompt", "num_images"]
    assert [f["name"] for f in sc["output_fields"]] == ["images"]

    est = gw.estimate_cost(
        items=[
            {"endpoint_id": "fal-ai/flux-2-pro", "megapixels": 2.0, "num_images": 2},
            {"endpoint_id": "fal-ai/custom-live-model", "quantity": 5},
        ]
    )
    assert est["items"][0]["pricing_source"] == "api"
    assert est["items"][0]["estimated_usd"] == pytest.approx(0.22, rel=1e-4)
    assert est["items"][1]["pricing_source"] == "api_estimate"
    assert est["items"][1]["estimated_usd"] == pytest.approx(1.25, rel=1e-4)
    assert est["total_estimated_usd"] == pytest.approx(1.47, rel=1e-4)


# ---------------------------------------------------------------------------
# 4. Budget guard rejection & override
# ---------------------------------------------------------------------------
def test_budget_guard_call_cap_daily_budget_and_override(tmp_path: Path) -> None:
    api_calls: List[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        api_calls.append(f"{request.method} {request.url.path}")
        if request.url.path == "/v1/models/pricing":
            return httpx.Response(200, json={"prices": []})
        if request.url.path == "/v1/models/pricing/estimate":
            return httpx.Response(404, json={"detail": "use curated"})
        if request.url.host == "fal.run":
            return httpx.Response(
                200,
                json={"video": {"url": "https://cdn.example.com/out.mp4"}},
                headers={"x-fal-request-id": "sync_req_overridden"},
            )
        return httpx.Response(404)

    # max_call_usd = $2.00, daily_budget_usd = $4.00
    # fal-ai/veo3.1 @ 8s = $3.20 -> exceeds max_call_usd!
    cfg = _make_config(
        tmp_path,
        fal_key="id_budget:sec_budget_123",
        max_call_usd=2.0,
        daily_budget_usd=4.0,
    )
    client = FalAPIClient(cfg, transport=httpx.MockTransport(_handler))
    gw = FalStudioGateway(cfg, client=client)

    with pytest.raises(BudgetExceededError) as exc_info:
        gw.run(
            endpoint_id="fal-ai/veo3.1",
            input_payload={"prompt": "cinematic ocean", "duration": "8s"},
            sync_mode=True,
            download_outputs=False,
        )
    assert exc_info.value.details["would_exceed_call_cap"] is True
    assert not any("veo3.1" in c for c in api_calls)

    # Override budget succeeds!
    res = gw.run(
        endpoint_id="fal-ai/veo3.1",
        input_payload={"prompt": "cinematic ocean", "duration": "8s"},
        sync_mode=True,
        download_outputs=False,
        override_budget=True,
    )
    assert res["ok"] is True
    assert res["estimated_usd"] == pytest.approx(3.20, rel=1e-4)
    assert res["override_budget"] is True

    # Today's spend is now $3.20; remaining daily budget is $0.80.
    # A $1.60 call (veo3.1 4s) fits max_call_usd ($2.00) but exceeds daily_budget_usd ($4.00)!
    with pytest.raises(BudgetExceededError) as exc2:
        gw.submit_job(
            endpoint_id="fal-ai/veo3.1",
            input_payload={"prompt": "second clip", "duration": "4s"},
        )
    assert exc2.value.details["would_exceed_call_cap"] is False
    assert exc2.value.details["would_exceed_daily_budget"] is True

    # Batch > 8 rejected cleanly
    with pytest.raises(ValueError, match="at most 8"):
        gw.submit_job(
            batch=[{"endpoint_id": "fal-ai/flux-2/turbo", "input": {"prompt": f"p{i}"}} for i in range(9)]
        )


# ---------------------------------------------------------------------------
# 5. Upload & auto local-file upload + Queue lifecycle (submit -> list -> status -> download -> cancel)
# ---------------------------------------------------------------------------
def test_queue_lifecycle_auto_upload_download_and_cancel(tmp_path: Path) -> None:
    # Create local media files to verify recursive auto-upload
    img_path = tmp_path / "keyframe.png"
    img_bytes = b"\x89PNG\r\n\x1a\nFAKEPNGDATA12345"
    img_path.write_bytes(img_bytes)

    audio_path = tmp_path / "voice.wav"
    audio_bytes = b"RIFF0000WAVEfmt "
    audio_path.write_bytes(audio_bytes)

    out_video_bytes = b"\x00\x00\x00\x18ftypmp42FAKEVIDEO"
    expected_video_sha = hashlib.sha256(out_video_bytes).hexdigest()

    submitted_payloads: List[Dict[str, Any]] = []
    job_states: Dict[str, List[str]] = {}
    cancelled_urls: List[str] = []
    req_counter = [0]

    def _handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        path = request.url.path
        if host == "api.fal.ai":
            if path == "/v1/models/pricing":
                return httpx.Response(200, json={"prices": []})
            return httpx.Response(404)
        if host == "queue.fal.run":
            if request.method == "POST":
                req_counter[0] += 1
                rid = f"req_{req_counter[0]}"
                body = json.loads(request.content.decode("utf-8"))
                submitted_payloads.append({"path": path, "body": body})
                ep_clean = path.strip("/")
                # First job transitions IN_QUEUE -> COMPLETED; second stays IN_QUEUE to test cancel
                job_states[rid] = ["IN_QUEUE", "COMPLETED"] if rid == "req_1" else ["IN_QUEUE", "IN_PROGRESS"]
                return httpx.Response(
                    200,
                    json={
                        "request_id": rid,
                        "status": "IN_QUEUE",
                        "queue_position": 1,
                        "status_url": f"https://queue.fal.run/{ep_clean}/requests/{rid}/status",
                        "response_url": f"https://queue.fal.run/{ep_clean}/requests/{rid}",
                        "cancel_url": f"https://queue.fal.run/{ep_clean}/requests/{rid}/cancel",
                    },
                )
            if request.method == "GET" and path.endswith("/status"):
                rid = path.split("/requests/")[1].split("/")[0]
                seq = job_states[rid]
                st = seq.pop(0) if len(seq) > 1 else seq[0]
                return httpx.Response(
                    200,
                    json={
                        "status": st,
                        "queue_position": 0 if st != "IN_QUEUE" else 2,
                        "logs": [{"message": f"state={st}"}],
                        "metrics": {"inference_time": 4.25} if st == "COMPLETED" else None,
                    },
                )
            if request.method == "GET" and "/requests/" in path:
                return httpx.Response(
                    200,
                    json={
                        "video": {
                            "url": "https://v3.fal.media/files/generated/clip_final.mp4",
                            "content_type": "video/mp4",
                            "file_name": "clip_final.mp4",
                        }
                    },
                )
            if request.method == "PUT" and path.endswith("/cancel"):
                cancelled_urls.append(str(request.url))
                return httpx.Response(200, json={"status": "CANCELLATION_REQUESTED"})
        if host == "v3.fal.media":
            return httpx.Response(
                200,
                content=out_video_bytes,
                headers={"Content-Type": "video/mp4"},
            )
        return httpx.Response(404)

    cfg = _make_config(tmp_path, fal_key="id_q:sec_q_123456")
    transport = httpx.MockTransport(_handler)
    client = FalAPIClient(cfg, transport=transport, download_transport=transport)
    gw = FalStudioGateway(cfg, client=client)

    uploaded_files_seen: List[str] = []

    def _fake_upload(path: str) -> str:
        uploaded_files_seen.append(Path(path).name)
        return f"https://v3.fal.media/uploads/{Path(path).name}"

    with mock.patch("fal_client.upload_file", side_effect=_fake_upload), mock.patch(
        "socket.getaddrinfo", side_effect=_mock_public_dns
    ):
        # Batch submit 2 jobs with top-level & nested local paths
        sub_res = gw.submit_job(
            batch=[
                {
                    "endpoint_id": "fal-ai/bytedance/omnihuman",
                    "input": {
                        "image_url": str(img_path),
                        "audio_url": str(audio_path),
                    },
                    "label": "avatar-take-1",
                },
                {
                    "endpoint_id": "fal-ai/flux-2-pro/edit",
                    "input": {
                        "prompt": "make studio lighting",
                        "image_urls": [str(img_path)],
                        "extra": {"reference_image": str(img_path)},
                    },
                    "label": "edit-take-2",
                },
            ]
        )
        assert sub_res["ok"] is True
        assert sub_res["batch"] is True
        assert sub_res["submitted_count"] == 2

        # Verify local file paths were replaced with fal CDN URLs before POSTing to queue.fal.run
        assert submitted_payloads[0]["body"]["image_url"] == "https://v3.fal.media/uploads/keyframe.png"
        assert submitted_payloads[0]["body"]["audio_url"] == "https://v3.fal.media/uploads/voice.wav"
        assert submitted_payloads[1]["body"]["image_urls"] == ["https://v3.fal.media/uploads/keyframe.png"]
        assert (
            submitted_payloads[1]["body"]["extra"]["reference_image"]
            == "https://v3.fal.media/uploads/keyframe.png"
        )

        # List jobs with refresh_active=True
        listed = gw.list_jobs(refresh_active=True)
        assert listed["ok"] is True
        assert listed["count"] == 2
        assert listed["refreshed_count"] == 2

        # Poll job req_1 -> transitions to COMPLETED, fetches result, downloads video atomically
        st1 = gw.job_status(request_id="req_1", download_outputs=True)
        assert st1["ok"] is True
        assert st1["status"] == "COMPLETED"
        assert st1["elapsed_sec"] == 4.25
        assert len(st1["downloaded_files"]) == 1
        dl = st1["downloaded_files"][0]
        assert Path(dl["local_path"]).is_file()
        assert Path(dl["local_path"]).read_bytes() == out_video_bytes
        assert dl["sha256"] == expected_video_sha

        # Cancel job req_2
        can2 = gw.job_cancel(request_id="req_2")
        assert can2["ok"] is True
        assert can2["status"] == "CANCELLED"
        assert len(cancelled_urls) == 1
        assert cancelled_urls[0].endswith("/requests/req_2/cancel")

        # Verify ledger did NOT double-count req_1 (submit + complete) AND zeroed cancelled req_2
        summary = gw.usage_summary(days=7)
        assert summary["ok"] is True
        # req_1 (omnihuman default 5s * $0.16 = $0.80); req_2 cancelled -> $0.00
        assert summary["local_total_usd"] == pytest.approx(0.80, rel=1e-4)
        assert summary["today_spent_usd"] == pytest.approx(0.80, rel=1e-4)


def test_fal_upload_file_local_and_public_url(tmp_path: Path) -> None:
    local_img = tmp_path / "logo.png"
    local_bytes = b"PNG-BYTES-LOCAL"
    local_img.write_bytes(local_bytes)

    remote_bytes = b"REMOTE-MEDIA-CONTENT"

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=remote_bytes,
            headers={"Content-Type": "image/jpeg"},
        )

    cfg = _make_config(tmp_path, fal_key="id_up:sec_up_123456")
    client = FalAPIClient(cfg, transport=httpx.MockTransport(_handler))
    gw = FalStudioGateway(cfg, client=client)

    with mock.patch("fal_client.upload_file", return_value="https://v3.fal.media/files/uploaded.bin"), mock.patch(
        "socket.getaddrinfo", side_effect=_mock_public_dns
    ):
        r1 = gw.upload_file(source=str(local_img))
        assert r1["ok"] is True
        assert r1["url"] == "https://v3.fal.media/files/uploaded.bin"
        assert r1["filename"] == "logo.png"
        assert r1["size_bytes"] == len(local_bytes)
        assert r1["content_type"] == "image/png"
        assert r1["sha256"] == hashlib.sha256(local_bytes).hexdigest()

        r2 = gw.upload_file(source="https://assets.example.com/photo.jpg")
        assert r2["ok"] is True
        assert r2["source_type"] == "http_url"
        assert r2["size_bytes"] == len(remote_bytes)
        assert r2["sha256"] == hashlib.sha256(remote_bytes).hexdigest()


# ---------------------------------------------------------------------------
# 6. fal_run queue polling mode
# ---------------------------------------------------------------------------
def test_fal_run_queue_poll_and_download(tmp_path: Path) -> None:
    polls = [0]
    img_bytes = b"GENERATED-IMAGE-DATA"

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.fal.ai":
            return httpx.Response(404)
        if request.url.host == "queue.fal.run":
            if request.method == "POST":
                return httpx.Response(
                    200,
                    json={
                        "request_id": "run_q_1",
                        "status": "IN_QUEUE",
                        "status_url": "https://queue.fal.run/fal-ai/flux-2-pro/requests/run_q_1/status",
                        "response_url": "https://queue.fal.run/fal-ai/flux-2-pro/requests/run_q_1",
                        "cancel_url": "https://queue.fal.run/fal-ai/flux-2-pro/requests/run_q_1/cancel",
                    },
                )
            if request.url.path.endswith("/status"):
                polls[0] += 1
                st = "IN_PROGRESS" if polls[0] == 1 else "COMPLETED"
                return httpx.Response(200, json={"status": st})
            return httpx.Response(
                200,
                json={"images": [{"url": "https://v3.fal.media/out/render.png", "content_type": "image/png"}]},
            )
        if request.url.host == "v3.fal.media":
            return httpx.Response(200, content=img_bytes, headers={"Content-Type": "image/png"})
        return httpx.Response(404)

    cfg = _make_config(tmp_path, fal_key="id_run:sec_run_123456")
    transport = httpx.MockTransport(_handler)
    gw = FalStudioGateway(cfg, client=FalAPIClient(cfg, transport=transport, download_transport=transport))

    with mock.patch("socket.getaddrinfo", side_effect=_mock_public_dns):
        res = gw.run(
            endpoint_id="fal-ai/flux-2-pro",
            input_payload={"prompt": "alpine cabin at dusk"},
            poll_interval_sec=0.05,
        )
    assert res["ok"] is True
    assert res["request_id"] == "run_q_1"
    assert res["mode"] == "queue_sync"
    assert polls[0] == 2
    assert len(res["downloaded_files"]) == 1
    assert Path(res["downloaded_files"][0]["local_path"]).read_bytes() == img_bytes


# ---------------------------------------------------------------------------
# 7. Usage summary (official API 200 OK + graceful 401/403 degradation)
# ---------------------------------------------------------------------------
def test_usage_summary_remote_and_403_degradation(tmp_path: Path) -> None:
    ledger = GatewayLedger(tmp_path / "state")
    ledger.record_entry(
        {
            "timestamp": "2026-12-26T12:00:00Z",
            "date": "2026-12-26",
            "request_id": "r_old",
            "endpoint_id": "fal-ai/flux-2-pro",
            "status": "COMPLETED",
            "estimated_usd": 0.045,
            "elapsed_sec": 2.0,
        }
    )
    ledger.record_entry(
        {
            "timestamp": "2026-12-27T10:00:00Z",
            "date": "2026-12-27",
            "request_id": "r_new",
            "endpoint_id": "fal-ai/veo3.1",
            "status": "COMPLETED",
            "estimated_usd": 3.20,
            "elapsed_sec": 35.0,
        }
    )

    # Case A: 403 non-admin inference key -> graceful degradation, ok=True
    cfg_403 = _make_config(tmp_path, fal_key="id_std:sec_std_123456")
    client_403 = FalAPIClient(
        cfg_403,
        transport=httpx.MockTransport(lambda req: httpx.Response(403, json={"detail": "Admin scope required"})),
    )
    gw_403 = FalStudioGateway(cfg_403, client=client_403, ledger=ledger)
    u403 = gw_403.usage_summary(days=30)
    assert u403["ok"] is True
    assert u403["remote_usage_available"] is False
    assert "403" in (u403["remote_usage_note"] or "")
    assert u403["local_total_usd"] == pytest.approx(3.245, rel=1e-4)
    assert u403["total_usd"] == pytest.approx(3.245, rel=1e-4)
    assert len(u403["by_endpoint"]) == 2
    assert u403["by_endpoint"][0]["endpoint_id"] == "fal-ai/veo3.1"
    assert len(u403["daily_series"]) == 2
    assert len(u403["recent_runs"]) == 2

    # Case B: 200 OK official usage response
    def _ok_usage(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "summary": [
                    {"endpoint_id": "fal-ai/veo3.1", "quantity": 10, "unit_price": 0.40, "cost": 4.00},
                    {"endpoint_id": "fal-ai/flux-2-pro", "quantity": 2, "unit_price": 0.045, "cost": 0.09},
                ],
                "has_more": False,
            },
        )

    client_ok = FalAPIClient(cfg_403, transport=httpx.MockTransport(_ok_usage))
    gw_ok = FalStudioGateway(cfg_403, client=client_ok, ledger=ledger)
    uok = gw_ok.usage_summary(days=30)
    assert uok["ok"] is True
    assert uok["remote_usage_available"] is True
    assert uok["total_usd_source"] == "remote_usage_api"
    assert uok["total_usd"] == pytest.approx(4.09, rel=1e-4)
    assert uok["local_total_usd"] == pytest.approx(3.245, rel=1e-4)


# ---------------------------------------------------------------------------
# 8. Strict SSRF protection
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad_url",
    [
        "http://127.0.0.1/secret",
        "http://localhost:8080/internal",
        "http://sub.localhost/test",
        "http://169.254.169.254/latest/meta-data/",
        "http://metadata.google.internal/computeMetadata/v1/",
        "http://10.0.0.1/admin",
        "http://172.16.0.5/private",
        "http://192.168.1.10/router",
        "http://[::1]/loopback",
        "http://[::ffff:127.0.0.1]/mapped",
        "http://[::ffff:169.254.169.254]/mapped-meta",
        "file:///etc/passwd",
        "ftp://example.com/file.png",
        "gopher://example.com/1",
    ],
)
def test_ssrf_blocks_dangerous_urls(bad_url: str) -> None:
    with pytest.raises(FalGatewayError) as exc:
        validate_url_ssrf(bad_url, allow_private_urls=False)
    assert exc.value.code == "SSRF_BLOCKED"


def test_ssrf_blocks_dns_to_private_and_redirect_to_metadata(tmp_path: Path) -> None:
    # DNS resolution returning private IP
    with mock.patch(
        "socket.getaddrinfo",
        return_value=[(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.1.2.3", 443))],
    ):
        with pytest.raises(FalGatewayError) as exc:
            validate_url_ssrf("https://rebind.example.com/img.png")
        assert exc.value.code == "SSRF_BLOCKED"

    # Redirect from public host to cloud metadata endpoint must be blocked!
    def _redirect_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            302,
            headers={"Location": "http://169.254.169.254/latest/meta-data/iam/security-credentials/"},
        )

    cfg = _make_config(tmp_path, fal_key="id_ssrf:sec_ssrf_123456")
    client = FalAPIClient(cfg, transport=httpx.MockTransport(_redirect_handler))
    gw = FalStudioGateway(cfg, client=client)

    with mock.patch("socket.getaddrinfo", side_effect=_mock_public_dns):
        with pytest.raises(FalGatewayError) as exc2:
            gw.upload_file(source="https://public.example.com/redirect.png")
        assert exc2.value.code == "SSRF_BLOCKED"


# ---------------------------------------------------------------------------
# 9. Full Stdio JSON-RPC 2.0 MCP handshake/dispatch & CLI smoke test
# ---------------------------------------------------------------------------
def test_stdio_mcp_full_handshake_and_calls(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, fal_key=None)
    server = FalStudioGatewayMCPServer(cfg)

    messages = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "ping"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "fal_doctor", "arguments": {}}},
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "fal_search_models", "arguments": {"category": "avatar"}},
        },
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "fal_estimate_cost",
                "arguments": {"items": [{"endpoint_id": "fal-ai/veo3.1/fast", "duration_sec": 6}]},
            },
        },
        {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "unknown_tool", "arguments": {}}},
        {"jsonrpc": "2.0", "id": 8, "method": "nonexistent/method"},
    ]

    raw_input = "\n".join(json.dumps(m) for m in messages) + "\n{invalid json\n"
    inp = io.StringIO(raw_input)
    out = io.StringIO()

    rc = server.serve_stdio(inp=inp, out=out)
    assert rc == 0

    responses = [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
    # 8 request ids + 1 parse error (notification produces no response)
    assert len(responses) == 9

    by_id = {r["id"]: r for r in responses if r["id"] is not None}
    assert by_id[1]["result"]["serverInfo"] == {"name": SERVER_NAME, "version": __version__}
    assert by_id[2]["result"] == {}
    assert len(by_id[3]["result"]["tools"]) == 11

    doc = json.loads(by_id[4]["result"]["content"][0]["text"])
    assert by_id[4]["result"]["isError"] is False
    assert doc["ok"] is True
    assert doc["curated_catalog_size"] >= 24

    avatars = json.loads(by_id[5]["result"]["content"][0]["text"])
    assert avatars["ok"] is True
    assert avatars["count"] >= 2

    est = json.loads(by_id[6]["result"]["content"][0]["text"])
    assert est["total_estimated_usd"] == pytest.approx(0.90, rel=1e-4)

    assert by_id[7]["result"]["isError"] is True
    assert by_id[8]["error"]["code"] == -32601

    parse_errors = [r for r in responses if r["id"] is None]
    assert len(parse_errors) == 1
    assert parse_errors[0]["error"]["code"] == -32700


def test_cli_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("FAL_GATEWAY_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("FAL_GATEWAY_OUTPUT_DIR", str(tmp_path / "outputs"))
    monkeypatch.delenv("FAL_KEY", raising=False)

    assert cli_main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["ok"] is True
    assert doc["fal_key_configured"] is False

    assert cli_main(["search", "--category", "vector"]) == 0
    sr = json.loads(capsys.readouterr().out)
    assert sr["models"][0]["endpoint_id"] == "fal-ai/recraft/vectorize"

    assert cli_main(["estimate", "fal-ai/veo3.1", "--duration", "5"]) == 0
    est = json.loads(capsys.readouterr().out)
    assert est["total_estimated_usd"] == pytest.approx(2.0, rel=1e-4)

    assert cli_main(["usage", "--days", "7"]) == 0
    use = json.loads(capsys.readouterr().out)
    assert use["ok"] is True


def test_untracked_job_status_and_cancel_constructed_urls(tmp_path: Path) -> None:
    seen: List[Tuple[str, str]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, str(request.url)))
        if request.method == "GET" and request.url.path.endswith("/status"):
            return httpx.Response(200, json={"status": "IN_PROGRESS", "queue_position": 0})
        if request.method == "PUT" and request.url.path.endswith("/cancel"):
            return httpx.Response(200, json={"status": "CANCELLATION_REQUESTED"})
        return httpx.Response(404)

    cfg = _make_config(tmp_path, fal_key="id_untr:sec_untr_123456")
    gw = FalStudioGateway(cfg, client=FalAPIClient(cfg, transport=httpx.MockTransport(_handler)))

    st = gw.job_status(request_id="ext_req_42", endpoint_id="fal-ai/veo3.1/fast")
    assert st["ok"] is True
    assert st["status"] == "IN_PROGRESS"
    assert any(
        m == "GET" and u.startswith("https://queue.fal.run/fal-ai/veo3.1/fast/requests/ext_req_42/status")
        for m, u in seen
    )

    can = gw.job_cancel(request_id="ext_req_99", endpoint_id="fal-ai/veo3.1/fast")
    assert can["ok"] is True
    assert can["status"] == "CANCELLED"
    assert any(
        m == "PUT" and u == "https://queue.fal.run/fal-ai/veo3.1/fast/requests/ext_req_99/cancel"
        for m, u in seen
    )


def test_ssrf_blocks_malicious_output_download_url_in_fal_run(tmp_path: Path) -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.fal.ai":
            return httpx.Response(404)
        if request.url.host == "fal.run":
            return httpx.Response(
                200,
                json={"images": [{"url": "http://169.254.169.254/latest/meta-data/"}]},
                headers={"x-fal-request-id": "sync_evil_1"},
            )
        return httpx.Response(404)

    cfg = _make_config(tmp_path, fal_key="id_evil:sec_evil_123456")
    transport = httpx.MockTransport(_handler)
    gw = FalStudioGateway(cfg, client=FalAPIClient(cfg, transport=transport, download_transport=transport))

    with pytest.raises(FalGatewayError) as exc:
        gw.run(
            endpoint_id="fal-ai/flux-2/turbo",
            input_payload={"prompt": "test"},
            sync_mode=True,
            download_outputs=True,
        )
    assert exc.value.code == "SSRF_BLOCKED"


def test_remote_search_500_fallback_401_usage_and_mcp_budget_error(tmp_path: Path) -> None:
    secret_key = "id_mcp_guard:sec_mcp_guard_999"

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(500, text=f"Upstream error {secret_key}")
        if request.url.path == "/v1/models/usage":
            return httpx.Response(401, text="Unauthorized billing scope")
        return httpx.Response(404)

    cfg = _make_config(tmp_path, fal_key=secret_key, max_call_usd=1.0, daily_budget_usd=5.0)
    gw = FalStudioGateway(cfg, client=FalAPIClient(cfg, transport=httpx.MockTransport(_handler)))
    server = FalStudioGatewayMCPServer(cfg, gateway=gw)

    # Search gracefully falls back to curated catalog and redacts key from fallback_reason
    sr, is_err = _call_mcp(server, "fal_search_models", {"q": "veo"})
    assert not is_err
    assert sr["source"] == "curated_fallback"
    assert secret_key not in json.dumps(sr)
    assert sr["count"] >= 3

    # Usage gracefully degrades on 401
    us, is_err = _call_mcp(server, "fal_usage_summary", {"days": 7})
    assert not is_err
    assert us["remote_usage_available"] is False
    assert "401" in (us["remote_usage_note"] or "")

    # Budget guard error via MCP returns structured budget_blocked details
    br, is_err = _call_mcp(
        server,
        "fal_run",
        {"endpoint_id": "fal-ai/veo3.1", "input": {"prompt": "epic shot", "duration": "8s"}},
    )
    assert is_err is True
    assert br["ok"] is False
    assert br["budget_blocked"] is True
    assert br["would_exceed_call_cap"] is True
    assert secret_key not in json.dumps(br)


def test_magi2_curated_models_pricing_and_auto_upload(tmp_path: Path) -> None:
    """Verify Sand AI MAGI-2 T2V/I2V/R2V catalog entries, integer duration pricing, and multi-ref auto-upload."""
    gw_offline = FalStudioGateway(_make_config(tmp_path, fal_key=None))
    res = gw_offline.search_models(q="magi-2")
    assert res["ok"] is True
    assert res["source"] == "curated"
    found_ids = {m["endpoint_id"] for m in res["models"]}
    assert found_ids == {
        "sand-ai/magi-2/text-to-video",
        "sand-ai/magi-2/image-to-video",
        "sand-ai/magi-2/reference-to-video",
    }

    # Verify curated OpenAPI-like field summary & $0.10/s pricing
    r2v_schema = gw_offline.model_schema("sand-ai/magi-2/reference-to-video")
    assert r2v_schema["ok"] is True
    assert r2v_schema["pricing"]["unit_price"] == pytest.approx(0.10, rel=1e-4)
    assert r2v_schema["pricing"]["unit"] == "second"
    field_by_name = {f["name"]: f for f in r2v_schema["input_fields"]}
    assert field_by_name["duration"]["type"] == "integer"
    assert field_by_name["duration"]["minimum"] == 4
    assert field_by_name["duration"]["maximum"] == 30
    assert field_by_name["generate_audio"]["default"] is True
    assert "reference_image_urls" in field_by_name
    assert "reference_video_urls" in field_by_name
    assert "reference_audio_urls" in field_by_name

    # Verify 5s ($0.50), 10s ($1.00), and 30s ($3.00) pricing
    est = gw_offline.estimate_cost(
        items=[
            {"endpoint_id": "sand-ai/magi-2/text-to-video", "duration_sec": 5},
            {"endpoint_id": "sand-ai/magi-2/image-to-video", "duration_sec": 10},
            {"endpoint_id": "sand-ai/magi-2/reference-to-video", "duration_sec": 30},
        ]
    )
    assert est["ok"] is True
    assert est["items"][0]["estimated_usd"] == pytest.approx(0.50, rel=1e-4)
    assert est["items"][1]["estimated_usd"] == pytest.approx(1.00, rel=1e-4)
    assert est["items"][2]["estimated_usd"] == pytest.approx(3.00, rel=1e-4)
    assert est["total_estimated_usd"] == pytest.approx(4.50, rel=1e-4)

    # Verify auto-upload on last_image_url, reference_image_urls, reference_video_urls, reference_audio_urls
    # and integer duration inference during fal_submit_job
    start_img = tmp_path / "start.png"
    end_img = tmp_path / "end.png"
    ref_vid = tmp_path / "motion.mp4"
    ref_aud = tmp_path / "voice.wav"
    for f in (start_img, end_img, ref_vid, ref_aud):
        f.write_bytes(b"MAGI2-TEST-BYTES")

    submitted_bodies: List[Dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.fal.ai":
            return httpx.Response(404)
        if request.url.host == "queue.fal.run" and request.method == "POST":
            body = json.loads(request.content.decode("utf-8"))
            submitted_bodies.append({"path": request.url.path, "body": body})
            rid = f"req_magi2_{len(submitted_bodies)}"
            ep = request.url.path.strip("/")
            return httpx.Response(
                200,
                json={
                    "request_id": rid,
                    "status": "IN_QUEUE",
                    "status_url": f"https://queue.fal.run/{ep}/requests/{rid}/status",
                    "response_url": f"https://queue.fal.run/{ep}/requests/{rid}",
                    "cancel_url": f"https://queue.fal.run/{ep}/requests/{rid}/cancel",
                },
            )
        return httpx.Response(404)

    cfg = _make_config(tmp_path, fal_key="id_magi2:sec_magi2_999")
    gw = FalStudioGateway(cfg, client=FalAPIClient(cfg, transport=httpx.MockTransport(_handler)))

    def _fake_upload(path: str) -> str:
        return f"https://v3.fal.media/uploads/{Path(path).name}"

    with mock.patch("fal_client.upload_file", side_effect=_fake_upload):
        sub = gw.submit_job(
            batch=[
                {
                    "endpoint_id": "sand-ai/magi-2/image-to-video",
                    "input": {
                        "prompt": "Slow macro dolly with ocean surf audio",
                        "image_url": str(start_img),
                        "last_image_url": str(end_img),
                        "duration": 8,
                        "generate_audio": True,
                    },
                },
                {
                    "endpoint_id": "sand-ai/magi-2/reference-to-video",
                    "input": {
                        "prompt": "@Image1 walks forward with camera style from @Video1",
                        "reference_image_urls": [str(start_img)],
                        "reference_video_urls": [str(ref_vid)],
                        "reference_audio_urls": [str(ref_aud)],
                        "duration": 10,
                        "generate_audio": True,
                    },
                },
            ]
        )

    assert sub["ok"] is True
    assert sub["submitted_count"] == 2
    assert sub["total_estimated_usd"] == pytest.approx(1.80, rel=1e-4)
    assert submitted_bodies[0]["body"]["duration"] == 8
    assert isinstance(submitted_bodies[0]["body"]["duration"], int)
    assert submitted_bodies[0]["body"]["image_url"] == "https://v3.fal.media/uploads/start.png"
    assert submitted_bodies[0]["body"]["last_image_url"] == "https://v3.fal.media/uploads/end.png"
    assert submitted_bodies[1]["body"]["duration"] == 10
    assert submitted_bodies[1]["body"]["reference_image_urls"] == ["https://v3.fal.media/uploads/start.png"]
    assert submitted_bodies[1]["body"]["reference_video_urls"] == ["https://v3.fal.media/uploads/motion.mp4"]
    assert submitted_bodies[1]["body"]["reference_audio_urls"] == ["https://v3.fal.media/uploads/voice.wav"]


def test_remote_registry_hot_sync_and_ttl_cache(tmp_path: Path) -> None:
    """Verify remote curated registry hot-updates models/pricing, caches to disk, and supports forced refresh."""
    fetches = [0]
    remote_version = [1]

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "raw.githubusercontent.com":
            assert "authorization" not in {k.lower() for k in request.headers.keys()}
            fetches[0] += 1
            price = 0.07 if remote_version[0] == 1 else 0.05
            return httpx.Response(
                200,
                json={
                    "schema_version": "1",
                    "updated_at": f"2026-12-29T10:0{remote_version[0]}:00Z",
                    "models": [
                        {
                            "endpoint_id": "future-labs/cinema-v9/text-to-video",
                            "display_name": "Future Labs Cinema v9 (Hot Registry)",
                            "category": "text-to-video",
                            "description": "Hot-injected model without code release.",
                            "tags": ["hot-sync", "cinema"],
                            "unit_price": price,
                            "unit": "second",
                            "currency": "USD",
                            "default_quantity": 6.0,
                            "input_fields": [
                                {"name": "prompt", "type": "string", "required": True},
                                {"name": "duration", "type": "integer", "default": 6, "minimum": 4, "maximum": 20},
                            ],
                        },
                        {
                            "endpoint_id": "sand-ai/magi-2/text-to-video",
                            "display_name": "Sand AI MAGI-2 1080p (Text-to-Video + Audio)",
                            "category": "text-to-video",
                            "unit_price": 0.08,
                            "unit": "second",
                        },
                    ],
                },
            )
        return httpx.Response(404)

    reg_url = "https://raw.githubusercontent.com/juliusyolo/fal-studio-gateway-mcp/main/registry/curated_models.json"
    cfg = _make_config(tmp_path, fal_key=None, registry_url=reg_url, registry_ttl_sec=3600.0)
    gw = FalStudioGateway(cfg, client=FalAPIClient(cfg, transport=httpx.MockTransport(_handler)))

    with mock.patch("socket.getaddrinfo", side_effect=_mock_public_dns):
        sr = gw.search_models(q="cinema-v9")
        assert sr["ok"] is True
        assert sr["source"] == "remote_registry"
        assert sr["count"] == 1
        assert sr["models"][0]["endpoint_id"] == "future-labs/cinema-v9/text-to-video"
        assert fetches[0] == 1

        # Second call + new Gateway instance hits disk cache (0 additional HTTP fetches!)
        gw2 = FalStudioGateway(cfg, client=FalAPIClient(cfg, transport=httpx.MockTransport(_handler)))
        est = gw2.estimate_cost(
            items=[
                {"endpoint_id": "future-labs/cinema-v9/text-to-video", "duration_sec": 10},
                {"endpoint_id": "sand-ai/magi-2/text-to-video", "duration_sec": 5},
            ]
        )
        assert est["items"][0]["estimated_usd"] == pytest.approx(0.70, rel=1e-4)
        assert est["items"][1]["estimated_usd"] == pytest.approx(0.40, rel=1e-4)
        assert fetches[0] == 1

        # Force refresh picks up updated remote price ($0.05/s)
        remote_version[0] = 2
        sr2 = gw2.search_models(q="cinema-v9", refresh_registry=True)
        assert sr2["models"][0]["indicative_pricing"]["unit_price"] == pytest.approx(0.05, rel=1e-4)
        assert fetches[0] == 2


def test_schema_driven_input_adaptation_curated_and_brand_new_live_model(tmp_path: Path) -> None:
    """Verify adapt_input_to_schema normalizes duration/prompt/media fields for both curated and live OpenAPI models."""
    local_img = tmp_path / "hero_ref.png"
    local_img.write_bytes(b"PNG-REF-BYTES")

    submitted: List[Dict[str, Any]] = []
    openapi_fetches = [0]

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.fal.ai" and request.url.path == "/v1/models":
            if request.url.params.get("expand") == "openapi-3.0":
                ep = request.url.params.get("endpoint_id")
                openapi_fetches[0] += 1
                if ep == "future-labs/brand-new-v9":
                    return httpx.Response(
                        200,
                        json={
                            "models": [
                                {
                                    "endpoint_id": "future-labs/brand-new-v9",
                                    "metadata": {"display_name": "Brand New v9", "category": "image-to-video"},
                                    "openapi": {
                                        "openapi": "3.0.4",
                                        "components": {
                                            "schemas": {
                                                "BrandNewInput": {
                                                    "type": "object",
                                                    "required": ["text", "first_frame_url"],
                                                    "properties": {
                                                        "text": {"type": "string"},
                                                        "first_frame_url": {"type": "string"},
                                                        "duration": {
                                                            "type": "integer",
                                                            "minimum": 4,
                                                            "maximum": 12,
                                                            "default": 6,
                                                        },
                                                        "generate_audio": {"type": "boolean", "default": True},
                                                    },
                                                }
                                            }
                                        },
                                    },
                                }
                            ]
                        },
                    )
            return httpx.Response(404)
        if request.url.host == "api.fal.ai":
            return httpx.Response(404)
        if request.url.host == "queue.fal.run" and request.method == "POST":
            body = json.loads(request.content.decode("utf-8"))
            submitted.append({"path": request.url.path, "body": body})
            rid = f"req_adapt_{len(submitted)}"
            ep = request.url.path.strip("/")
            return httpx.Response(
                200,
                json={
                    "request_id": rid,
                    "status": "IN_QUEUE",
                    "status_url": f"https://queue.fal.run/{ep}/requests/{rid}/status",
                    "response_url": f"https://queue.fal.run/{ep}/requests/{rid}",
                    "cancel_url": f"https://queue.fal.run/{ep}/requests/{rid}/cancel",
                },
            )
        return httpx.Response(404)

    cfg = _make_config(tmp_path, fal_key="id_adapt:sec_adapt_123")
    gw = FalStudioGateway(cfg, client=FalAPIClient(cfg, transport=httpx.MockTransport(_handler)))

    def _fake_upload(path: str) -> str:
        return f"https://v3.fal.media/uploads/{Path(path).name}"

    with mock.patch("fal_client.upload_file", side_effect=_fake_upload):
        # 1. Curated MAGI-2 R2V given string "5s" + image_url local path -> int 5 + reference_image_urls CDN URL!
        res1 = gw.submit_job(
            endpoint_id="sand-ai/magi-2/reference-to-video",
            input_payload={
                "prompt": "Orbit @Image1 with cinema audio",
                "image_url": str(local_img),
                "duration": "5s",
            },
        )
        assert res1["ok"] is True
        assert submitted[0]["body"]["duration"] == 5
        assert isinstance(submitted[0]["body"]["duration"], int)
        assert submitted[0]["body"]["reference_image_urls"] == ["https://v3.fal.media/uploads/hero_ref.png"]
        assert "image_url" not in submitted[0]["body"]
        assert len(res1["schema_adaptations"]) >= 2

        # 2. Brand-new unknown live model fetched via OpenAPI 3.0 -> prompt->text, image_url->first_frame_url, "7s"->7
        res2 = gw.submit_job(
            endpoint_id="future-labs/brand-new-v9",
            input_payload={
                "prompt": "Golden hour studio macro",
                "image_url": str(local_img),
                "duration": "7s",
                "generate_audio": "true",
            },
        )
        assert res2["ok"] is True
        assert openapi_fetches[0] == 1
        assert submitted[1]["body"]["text"] == "Golden hour studio macro"
        assert "prompt" not in submitted[1]["body"]
        assert submitted[1]["body"]["first_frame_url"] == "https://v3.fal.media/uploads/hero_ref.png"
        assert submitted[1]["body"]["duration"] == 7
        assert isinstance(submitted[1]["body"]["duration"], int)
        assert submitted[1]["body"]["generate_audio"] is True

        # 3. Second call to the same brand-new model hits disk schema_cache.json (0 extra OpenAPI fetches!)
        res3 = gw.submit_job(
            endpoint_id="future-labs/brand-new-v9",
            input_payload={"prompt": "Second take", "image_url": str(local_img), "duration": "20s"},
        )
        assert res3["ok"] is True
        assert openapi_fetches[0] == 1
        assert submitted[2]["body"]["duration"] == 12  # clamped to OpenAPI maximum=12!
        assert gw.doctor()["schema_cache_entries"] >= 1



