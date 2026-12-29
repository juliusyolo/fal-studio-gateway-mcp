"""Cross-platform configuration loader, budget caps, path helpers, and strict secret redaction for fal.ai Studio Gateway."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

REDACTED_PLACEHOLDER = "***REDACTED***"

_AUTH_HEADER_RE = re.compile(
    r"(?i)(authorization['\"]?\s*[:=]\s*['\"]?(?:key|bearer)\s+)([^\s'\",;}\]]+)"
)
_INLINE_KEY_RE = re.compile(r"(?i)\b(fal_key\s*[:=]\s*['\"]?)([^\s'\",;}\]]+)")


class FalGatewayError(RuntimeError):
    """Domain error raised by fal.ai Studio Gateway operations."""

    def __init__(
        self,
        message: str,
        *,
        code: Optional[str] = None,
        status_code: Optional[int] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code
        self.details: Dict[str, Any] = dict(details or {})


class BudgetExceededError(FalGatewayError):
    """Raised when a planned call or batch exceeds configured per-call or daily USD spend caps."""

    def __init__(self, message: str, *, details: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(message, code="BUDGET_EXCEEDED", details=details)


def _clean_env_val(raw: Optional[str]) -> Optional[str]:
    if raw is None:
        return None
    s = raw.strip()
    if not s or (s.startswith("{{") and s.endswith("}}")):
        return None
    return s


def _parse_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    cleaned = _clean_env_val(str(value))
    if cleaned is None:
        return default
    low = cleaned.lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    return default


def _parse_float(value: Any, default: float, name: str) -> float:
    if value is None:
        return default
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    cleaned = _clean_env_val(str(value))
    if cleaned is None:
        return default
    try:
        return float(cleaned)
    except ValueError as exc:
        raise ValueError(f"`{name}` must be a valid number (got {value!r}).") from exc


def _default_output_dir() -> Path:
    return Path.home() / "fal-studio-outputs"


def _default_state_dir() -> Path:
    return Path.home() / ".fal-studio-gateway"


def _expand_key_tokens(key: Optional[str]) -> List[str]:
    """Return full FAL_KEY and any sensitive colon-separated parts (key_id:key_secret) sorted longest-first."""
    if not key or not isinstance(key, str):
        return []
    cleaned = key.strip()
    if not cleaned:
        return []
    tokens = {cleaned}
    if ":" in cleaned:
        parts = [p.strip() for p in cleaned.split(":") if p.strip()]
        for idx, part in enumerate(parts):
            # Always redact the secret segment (idx >= 1, len >= 4) and longer key_id segments (len >= 6)
            if (idx >= 1 and len(part) >= 4) or len(part) >= 6:
                tokens.add(part)
    return sorted((t for t in tokens if len(t) >= 3), key=len, reverse=True)


def redact_secrets(text: str, key: Optional[str] = None) -> str:
    """Scrub FAL_KEY (including key_id/key_secret parts) and Authorization Key tokens from text."""
    if not text or not isinstance(text, str):
        return text
    result = text
    for token in _expand_key_tokens(key):
        if token in result:
            result = result.replace(token, REDACTED_PLACEHOLDER)
    result = _AUTH_HEADER_RE.sub(rf"\1{REDACTED_PLACEHOLDER}", result)
    result = _INLINE_KEY_RE.sub(rf"\1{REDACTED_PLACEHOLDER}", result)
    return result


def redact_data(obj: Any, key: Optional[str] = None) -> Any:
    """Recursively redact configured secret values across strings, dicts, lists, and tuples."""
    if isinstance(obj, str):
        return redact_secrets(obj, key)
    if isinstance(obj, list):
        return [redact_data(item, key) for item in obj]
    if isinstance(obj, tuple):
        return [redact_data(item, key) for item in obj]
    if isinstance(obj, dict):
        return {
            (redact_secrets(k, key) if isinstance(k, str) else k): redact_data(v, key)
            for k, v in obj.items()
        }
    return obj


@dataclass
class GatewayConfig:
    """Runtime configuration for fal.ai Studio Gateway."""

    fal_key: Optional[str] = None
    output_dir: Path = field(default_factory=_default_output_dir)
    state_dir: Path = field(default_factory=_default_state_dir)
    max_call_usd: float = 5.0
    daily_budget_usd: float = 25.0
    default_timeout_sec: float = 300.0
    api_base_url: str = "https://api.fal.ai"
    queue_base_url: str = "https://queue.fal.run"
    run_base_url: str = "https://fal.run"
    allow_private_urls: bool = False
    registry_url: Optional[str] = None
    registry_ttl_sec: float = 86400.0
    schema_cache_ttl_sec: float = 86400.0

    def validate(self) -> "GatewayConfig":
        self.fal_key = _clean_env_val(self.fal_key)
        self.output_dir = Path(os.path.expanduser(str(self.output_dir))).resolve()
        self.state_dir = Path(os.path.expanduser(str(self.state_dir))).resolve()

        self.max_call_usd = float(self.max_call_usd)
        self.daily_budget_usd = float(self.daily_budget_usd)
        self.default_timeout_sec = float(self.default_timeout_sec)

        if self.max_call_usd < 0:
            raise ValueError(f"`max_call_usd` must be >= 0 (got {self.max_call_usd}).")
        if self.daily_budget_usd < 0:
            raise ValueError(f"`daily_budget_usd` must be >= 0 (got {self.daily_budget_usd}).")
        if self.default_timeout_sec <= 0:
            raise ValueError(f"`default_timeout_sec` must be > 0 (got {self.default_timeout_sec}).")

        self.api_base_url = (self.api_base_url or "https://api.fal.ai").strip().rstrip("/")
        self.queue_base_url = (self.queue_base_url or "https://queue.fal.run").strip().rstrip("/")
        self.run_base_url = (self.run_base_url or "https://fal.run").strip().rstrip("/")
        reg_clean = _clean_env_val(self.registry_url)
        if reg_clean and reg_clean.lower() in ("off", "none", "false", "disabled"):
            reg_clean = None
        self.registry_url = reg_clean
        self.registry_ttl_sec = max(60.0, float(self.registry_ttl_sec))
        self.schema_cache_ttl_sec = max(60.0, float(self.schema_cache_ttl_sec))
        return self

    def redact_text(self, text: str) -> str:
        return redact_secrets(text, self.fal_key)

    def redact_data(self, data: Any) -> Any:
        return redact_data(data, self.fal_key)

    def to_safe_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable view of configuration with secrets strictly excluded."""
        return {
            "fal_key_configured": bool(self.fal_key),
            "output_dir": str(self.output_dir),
            "state_dir": str(self.state_dir),
            "max_call_usd": self.max_call_usd,
            "daily_budget_usd": self.daily_budget_usd,
            "default_timeout_sec": self.default_timeout_sec,
            "api_base_url": self.api_base_url,
            "queue_base_url": self.queue_base_url,
            "run_base_url": self.run_base_url,
            "allow_private_urls": self.allow_private_urls,
            "registry_url": self.registry_url,
            "registry_ttl_sec": self.registry_ttl_sec,
            "schema_cache_ttl_sec": self.schema_cache_ttl_sec,
        }


def load_config(config_path: Optional[str] = None) -> GatewayConfig:
    """Load configuration from optional JSON config file + environment variable overrides."""
    cfg = GatewayConfig()

    chosen_file: Optional[Path] = None
    explicit_cfg = _clean_env_val(config_path)
    if explicit_cfg:
        chosen_file = Path(os.path.expanduser(explicit_cfg)).resolve()
        if not chosen_file.is_file():
            raise FileNotFoundError(f"Config file not found: {chosen_file}")
    else:
        env_cfg = _clean_env_val(os.environ.get("FAL_GATEWAY_CONFIG"))
        if env_cfg:
            chosen_file = Path(os.path.expanduser(env_cfg)).resolve()
            if not chosen_file.is_file():
                raise FileNotFoundError(f"Config file not found: {chosen_file}")
        else:
            user_cfg = Path.home() / ".fal-studio-gateway" / "config.json"
            if user_cfg.is_file():
                chosen_file = user_cfg

    if chosen_file:
        data = json.loads(chosen_file.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Config file must be a JSON object: {chosen_file}")

        def _get(*keys: str) -> Any:
            for key in keys:
                if key in data and data[key] is not None:
                    return data[key]
            return None

        val = _get("fal_key", "falKey")
        if val is not None:
            cfg.fal_key = _clean_env_val(str(val))
        val = _get("output_dir", "outputDir")
        if val is not None:
            cleaned = _clean_env_val(str(val))
            if cleaned:
                cfg.output_dir = Path(os.path.expanduser(cleaned))
        val = _get("state_dir", "stateDir")
        if val is not None:
            cleaned = _clean_env_val(str(val))
            if cleaned:
                cfg.state_dir = Path(os.path.expanduser(cleaned))
        val = _get("max_call_usd", "maxCallUsd")
        if val is not None:
            cfg.max_call_usd = _parse_float(val, cfg.max_call_usd, "max_call_usd")
        val = _get("daily_budget_usd", "dailyBudgetUsd")
        if val is not None:
            cfg.daily_budget_usd = _parse_float(val, cfg.daily_budget_usd, "daily_budget_usd")
        val = _get("default_timeout_sec", "defaultTimeoutSec")
        if val is not None:
            cfg.default_timeout_sec = _parse_float(val, cfg.default_timeout_sec, "default_timeout_sec")
        val = _get("api_base_url", "apiBaseUrl")
        if val is not None:
            cleaned = _clean_env_val(str(val))
            if cleaned:
                cfg.api_base_url = cleaned
        val = _get("queue_base_url", "queueBaseUrl")
        if val is not None:
            cleaned = _clean_env_val(str(val))
            if cleaned:
                cfg.queue_base_url = cleaned
        val = _get("run_base_url", "runBaseUrl")
        if val is not None:
            cleaned = _clean_env_val(str(val))
            if cleaned:
                cfg.run_base_url = cleaned
        val = _get("allow_private_urls", "allowPrivateUrls")
        if val is not None:
            cfg.allow_private_urls = _parse_bool(val, cfg.allow_private_urls)
        val = _get("registry_url", "registryUrl")
        if val is not None:
            cfg.registry_url = _clean_env_val(str(val))
        val = _get("registry_ttl_sec", "registryTtlSec")
        if val is not None:
            cfg.registry_ttl_sec = _parse_float(val, cfg.registry_ttl_sec, "registry_ttl_sec")
        val = _get("schema_cache_ttl_sec", "schemaCacheTtlSec")
        if val is not None:
            cfg.schema_cache_ttl_sec = _parse_float(val, cfg.schema_cache_ttl_sec, "schema_cache_ttl_sec")

    # Environment overrides
    def _env(*names: str) -> Optional[str]:
        for name in names:
            v = _clean_env_val(os.environ.get(name))
            if v is not None:
                return v
        return None

    if (v := _env("FAL_KEY")) is not None:
        cfg.fal_key = v
    else:
        key_id = _env("FAL_KEY_ID")
        key_secret = _env("FAL_KEY_SECRET")
        if key_id and key_secret:
            cfg.fal_key = f"{key_id}:{key_secret}"

    if (v := _env("FAL_GATEWAY_OUTPUT_DIR")) is not None:
        cfg.output_dir = Path(os.path.expanduser(v))
    if (v := _env("FAL_GATEWAY_STATE_DIR")) is not None:
        cfg.state_dir = Path(os.path.expanduser(v))
    if (v := _env("FAL_GATEWAY_MAX_CALL_USD")) is not None:
        cfg.max_call_usd = _parse_float(v, cfg.max_call_usd, "FAL_GATEWAY_MAX_CALL_USD")
    if (v := _env("FAL_GATEWAY_DAILY_BUDGET_USD")) is not None:
        cfg.daily_budget_usd = _parse_float(v, cfg.daily_budget_usd, "FAL_GATEWAY_DAILY_BUDGET_USD")
    if (v := _env("FAL_GATEWAY_DEFAULT_TIMEOUT_SEC")) is not None:
        cfg.default_timeout_sec = _parse_float(
            v, cfg.default_timeout_sec, "FAL_GATEWAY_DEFAULT_TIMEOUT_SEC"
        )
    if (v := _env("FAL_GATEWAY_API_BASE_URL")) is not None:
        cfg.api_base_url = v
    if (v := _env("FAL_GATEWAY_QUEUE_BASE_URL")) is not None:
        cfg.queue_base_url = v
    if (v := _env("FAL_GATEWAY_RUN_BASE_URL")) is not None:
        cfg.run_base_url = v
    if (v := _env("FAL_GATEWAY_ALLOW_PRIVATE_URLS")) is not None:
        cfg.allow_private_urls = _parse_bool(v, cfg.allow_private_urls)
    if (v := _env("FAL_GATEWAY_REGISTRY_URL")) is not None:
        cfg.registry_url = v
    if (v := _env("FAL_GATEWAY_REGISTRY_TTL_SEC")) is not None:
        cfg.registry_ttl_sec = _parse_float(v, cfg.registry_ttl_sec, "FAL_GATEWAY_REGISTRY_TTL_SEC")
    if (v := _env("FAL_GATEWAY_SCHEMA_CACHE_TTL_SEC")) is not None:
        cfg.schema_cache_ttl_sec = _parse_float(
            v, cfg.schema_cache_ttl_sec, "FAL_GATEWAY_SCHEMA_CACHE_TTL_SEC"
        )

    return cfg.validate()


def sanitize_filename(name: str, fallback: str = "output.bin") -> str:
    """Return a safe basename without directory traversal or illegal path characters."""
    raw = (name or "").replace("\\", "/").strip()
    base = Path(raw).name if raw else ""
    base = re.sub(r"[\x00-\x1f<>:\"/\\|?*]+", "_", base).strip(" .")
    if not base or base in (".", ".."):
        return fallback
    return base


def resolve_dir(default_dir: Path, override: Optional[str] = None) -> Path:
    """Resolve and create a target local directory."""
    if override and str(override).strip():
        target = Path(os.path.expanduser(str(override).strip())).resolve()
    else:
        target = Path(os.path.expanduser(str(default_dir))).resolve()
    target.mkdir(parents=True, exist_ok=True)
    return target
