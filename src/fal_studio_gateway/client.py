"""HTTP/fal.ai API client, fal_client CDN upload wrapper, SSRF validation, and atomic media downloads."""

from __future__ import annotations

import hashlib
import ipaddress
import mimetypes
import os
import re
import socket
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import unquote, urljoin, urlparse

import fal_client
import httpx

from . import __version__
from .config import FalGatewayError, GatewayConfig, redact_secrets, sanitize_filename

USER_AGENT = f"fal-studio-gateway-mcp/{__version__}"
CHUNK_SIZE = 1024 * 1024  # 1 MiB
MAX_REDIRECTS = 10
RETRYABLE_STATUS_CODES = {408, 425, 429, 500, 502, 503, 504}
BLOCKED_HOSTNAMES = {
    "localhost",
    "ip6-localhost",
    "ip6-loopback",
    "metadata.google.internal",
    "metadata.goog",
    "metadata",
}

_FAL_ENV_LOCK = threading.Lock()


def is_http_url(value: str) -> bool:
    low = (value or "").strip().lower()
    return low.startswith("http://") or low.startswith("https://")


def guess_content_type(path_or_name: str, explicit: Optional[str] = None) -> str:
    if explicit and explicit.strip():
        return explicit.strip()
    guessed, _ = mimetypes.guess_type(path_or_name)
    if guessed:
        return guessed
    ext = Path(path_or_name).suffix.lower()
    extra = {
        ".webp": "image/webp",
        ".svg": "image/svg+xml",
        ".mp4": "video/mp4",
        ".webm": "video/webm",
        ".mkv": "video/x-matroska",
        ".mov": "video/quicktime",
        ".mp3": "audio/mpeg",
        ".wav": "audio/wav",
        ".flac": "audio/flac",
        ".m4a": "audio/mp4",
        ".ogg": "audio/ogg",
        ".safetensors": "application/octet-stream",
        ".zip": "application/zip",
        ".json": "application/json",
    }
    return extra.get(ext, "application/octet-stream")


def compute_file_sha256(path: Path) -> Tuple[str, int]:
    """Stream-compute SHA-256 hex digest and byte size of a local file."""
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(CHUNK_SIZE)
            if not chunk:
                break
            h.update(chunk)
            total += len(chunk)
    return h.hexdigest(), total


def _is_blocked_ip(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return bool(
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_url_ssrf(url: str, allow_private_urls: bool = False) -> str:
    """Validate an http(s):// URL and block loopback, private, link-local, and metadata IPs/hosts."""
    cleaned = (url or "").strip()
    parsed = urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise FalGatewayError(
            f"Unsupported URL scheme {scheme!r}; only http:// and https:// are allowed.",
            code="SSRF_BLOCKED",
        )
    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        raise FalGatewayError("URL must contain a valid hostname.", code="SSRF_BLOCKED")

    if allow_private_urls:
        return cleaned

    if (
        hostname in BLOCKED_HOSTNAMES
        or hostname.endswith(".localhost")
        or hostname.endswith(".local")
        or hostname.endswith(".internal")
    ):
        raise FalGatewayError(
            f"Blocked private/local/metadata URL host {hostname!r} (SSRF protection).",
            code="SSRF_BLOCKED",
        )

    try:
        ipaddress.ip_address(hostname)
        is_literal_ip = True
    except ValueError:
        is_literal_ip = False

    if is_literal_ip:
        if _is_blocked_ip(hostname):
            raise FalGatewayError(
                f"Blocked private/loopback/link-local/metadata IP address {hostname!r} (SSRF protection).",
                code="SSRF_BLOCKED",
            )
        return cleaned

    port = parsed.port or (443 if scheme == "https" else 80)
    try:
        infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise FalGatewayError(f"Could not resolve hostname {hostname!r}: {exc}", code="DNS_ERROR") from exc

    if not infos:
        raise FalGatewayError(f"Hostname {hostname!r} resolved to no IP addresses.", code="DNS_ERROR")

    for info in infos:
        addr = str(info[4][0]).split("%", 1)[0]
        if _is_blocked_ip(addr):
            raise FalGatewayError(
                f"Blocked URL host {hostname!r} resolving to private/loopback/link-local IP {addr!r} "
                "(SSRF protection).",
                code="SSRF_BLOCKED",
            )

    return cleaned


def _extract_filename_from_cd(content_disposition: Optional[str]) -> Optional[str]:
    if not content_disposition:
        return None
    m_ext = re.search(r"filename\*\s*=\s*(?:UTF-8''|utf-8'')([^;\r\n]+)", content_disposition)
    if m_ext:
        return unquote(m_ext.group(1).strip().strip('"'))
    m_plain = re.search(r'filename\s*=\s*"([^"]+)"|filename\s*=\s*([^;\r\n]+)', content_disposition)
    if m_plain:
        raw = m_plain.group(1) or m_plain.group(2)
        if raw:
            return raw.strip().strip('"')
    return None


def derive_filename_from_url(
    url: str,
    content_disposition: Optional[str] = None,
    content_type: Optional[str] = None,
    fallback: str = "output.bin",
) -> str:
    cd_name = _extract_filename_from_cd(content_disposition)
    if cd_name:
        return sanitize_filename(cd_name, fallback=fallback)
    parsed = urlparse(url)
    path_part = unquote(parsed.path or "").rstrip("/")
    if path_part:
        candidate = Path(path_part).name
        if candidate and candidate not in (".", ".."):
            clean = sanitize_filename(candidate, fallback=fallback)
            if "." not in clean and content_type:
                ext = mimetypes.guess_extension(content_type.split(";", 1)[0].strip().lower()) or ""
                if ext:
                    clean = f"{clean}{ext}"
            return clean
    if content_type:
        ct_clean = content_type.split(";", 1)[0].strip().lower()
        ext = mimetypes.guess_extension(ct_clean) or ""
        if ext:
            return sanitize_filename(f"output{ext}", fallback=fallback)
    return sanitize_filename(fallback, fallback="output.bin")


def download_url_to_path(
    url: str,
    dest_dir: Path,
    *,
    output_name: Optional[str] = None,
    timeout_seconds: float = 120.0,
    allow_private_urls: bool = False,
    max_retries: int = 3,
    transport: Optional[httpx.BaseTransport] = None,
    fal_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Stream-download an HTTP(S) URL with strict SSRF checks on every hop and atomic .part write."""
    target_url = validate_url_ssrf(url, allow_private_urls=allow_private_urls)
    dest_dir.mkdir(parents=True, exist_ok=True)
    req_headers = {"User-Agent": USER_AGENT}

    last_err: Optional[Exception] = None
    timeout = httpx.Timeout(connect=30.0, read=timeout_seconds, write=timeout_seconds, pool=30.0)

    for attempt in range(max_retries):
        tmp_path: Optional[Path] = None
        try:
            client_kwargs: Dict[str, Any] = {
                "http2": False,
                "follow_redirects": False,
                "timeout": timeout,
            }
            if transport is not None:
                client_kwargs["transport"] = transport
            with httpx.Client(**client_kwargs) as client:
                current_url = target_url
                redirects = 0
                while True:
                    with client.stream("GET", current_url, headers=req_headers) as resp:
                        if resp.status_code in (301, 302, 303, 307, 308) and resp.headers.get("location"):
                            redirects += 1
                            if redirects > MAX_REDIRECTS:
                                raise FalGatewayError(f"Too many redirects (>{MAX_REDIRECTS}).")
                            next_url = urljoin(current_url, resp.headers["location"])
                            current_url = validate_url_ssrf(next_url, allow_private_urls=allow_private_urls)
                            continue

                        if resp.status_code in RETRYABLE_STATUS_CODES and attempt < max_retries - 1:
                            time.sleep(0.3 * (2**attempt))
                            break

                        if resp.status_code >= 400:
                            snippet = ""
                            try:
                                snippet = resp.read().decode("utf-8", errors="replace")[:300]
                            except Exception:
                                pass
                            raise FalGatewayError(
                                redact_secrets(
                                    f"HTTP download failed with status {resp.status_code}: {snippet}".strip(),
                                    fal_key,
                                ),
                                status_code=resp.status_code,
                            )

                        final_name = (
                            sanitize_filename(output_name)
                            if output_name and output_name.strip()
                            else derive_filename_from_url(
                                current_url,
                                content_disposition=resp.headers.get("content-disposition"),
                                content_type=resp.headers.get("content-type"),
                            )
                        )
                        final_path = (dest_dir / final_name).resolve()
                        if not final_path.is_relative_to(dest_dir.resolve()):
                            raise ValueError("Output filename escapes target directory.")

                        fd, tmp_name = tempfile.mkstemp(
                            prefix=".fsg_dl_", suffix=".part", dir=str(dest_dir)
                        )
                        tmp_path = Path(tmp_name)
                        hasher = hashlib.sha256()
                        total_bytes = 0
                        with os.fdopen(fd, "wb") as fh:
                            for chunk in resp.iter_bytes(chunk_size=CHUNK_SIZE):
                                if chunk:
                                    fh.write(chunk)
                                    hasher.update(chunk)
                                    total_bytes += len(chunk)

                        digest = hasher.hexdigest()
                        os.replace(tmp_path, final_path)
                        tmp_path = None
                        ctype = (
                            (resp.headers.get("content-type") or "").split(";", 1)[0].strip()
                            or guess_content_type(str(final_path))
                        )
                        return {
                            "local_path": str(final_path),
                            "filename": final_path.name,
                            "final_url": current_url,
                            "http_status": resp.status_code,
                            "size_bytes": total_bytes,
                            "sha256": digest,
                            "content_type": ctype,
                        }
        except (httpx.TransportError, httpx.TimeoutException) as exc:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            last_err = exc
            if attempt < max_retries - 1:
                time.sleep(0.3 * (2**attempt))
                continue
            raise FalGatewayError(
                redact_secrets(f"HTTP download failed after {max_retries} attempts: {exc}", fal_key)
            ) from exc
        except Exception:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            raise

    raise FalGatewayError(redact_secrets(f"HTTP download failed: {last_err}", fal_key))


class FalAPIClient:
    """Typed HTTP client for fal.ai Platform API v1, Queue API, Run API, and fal_client CDN uploads."""

    def __init__(
        self,
        config: GatewayConfig,
        *,
        transport: Optional[httpx.BaseTransport] = None,
        download_transport: Optional[httpx.BaseTransport] = None,
    ) -> None:
        self.config = config
        self._transport = transport
        self._download_transport = download_transport if download_transport is not None else transport

    def _auth_headers(self, *, require_key: bool = False) -> Dict[str, str]:
        headers: Dict[str, str] = {
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
        }
        if self.config.fal_key:
            headers["Authorization"] = f"Key {self.config.fal_key}"
        elif require_key:
            raise FalGatewayError(
                "FAL_KEY is required for this operation. Configure the `falKey` secret or set the FAL_KEY environment variable.",
                code="MISSING_FAL_KEY",
            )
        return headers

    def _make_client(self, timeout_sec: float) -> httpx.Client:
        timeout = httpx.Timeout(connect=30.0, read=timeout_sec, write=timeout_sec, pool=30.0)
        kwargs: Dict[str, Any] = {"http2": False, "follow_redirects": True, "timeout": timeout}
        if self._transport is not None:
            kwargs["transport"] = self._transport
        return httpx.Client(**kwargs)

    def _request_json(
        self,
        method: str,
        url: str,
        *,
        params: Optional[Any] = None,
        json_body: Optional[Dict[str, Any]] = None,
        require_key: bool = False,
        timeout_sec: Optional[float] = None,
    ) -> Tuple[Any, httpx.Headers]:
        headers = self._auth_headers(require_key=require_key)
        if json_body is not None:
            headers["Content-Type"] = "application/json"
        timeout = float(timeout_sec if timeout_sec is not None else self.config.default_timeout_sec)

        try:
            with self._make_client(timeout) as client:
                resp = client.request(method, url, params=params, json=json_body, headers=headers)
        except (httpx.TransportError, httpx.TimeoutException) as exc:
            raise FalGatewayError(
                redact_secrets(f"fal.ai HTTP {method} request failed: {exc}", self.config.fal_key),
                code="HTTP_TRANSPORT_ERROR",
            ) from exc

        if resp.status_code >= 400:
            body_preview = ""
            try:
                body_preview = resp.text[:500]
            except Exception:
                pass
            raise FalGatewayError(
                redact_secrets(
                    f"fal.ai API {method} {url} returned HTTP {resp.status_code}: {body_preview}".strip(),
                    self.config.fal_key,
                ),
                code="FAL_HTTP_ERROR",
                status_code=resp.status_code,
            )

        if not resp.content:
            return {}, resp.headers
        try:
            return resp.json(), resp.headers
        except ValueError:
            return {"raw_text": redact_secrets(resp.text, self.config.fal_key)}, resp.headers

    # ------------------------------------------------------------------
    # Platform API v1: Models, OpenAPI schema, Pricing, Usage
    # ------------------------------------------------------------------
    def search_models(
        self,
        *,
        q: Optional[str] = None,
        category: Optional[str] = None,
        endpoint_id: Optional[str] = None,
        limit: int = 25,
        cursor: Optional[str] = None,
    ) -> Dict[str, Any]:
        params: Dict[str, Any] = {"limit": max(1, min(100, int(limit)))}
        if q and q.strip():
            params["q"] = q.strip()
        if category and category.strip():
            params["category"] = category.strip()
        if endpoint_id and endpoint_id.strip():
            params["endpoint_id"] = endpoint_id.strip().strip("/")
        if cursor and cursor.strip():
            params["cursor"] = cursor.strip()
        data, _ = self._request_json(
            "GET",
            f"{self.config.api_base_url}/v1/models",
            params=params,
            require_key=False,
            timeout_sec=30.0,
        )
        return data if isinstance(data, dict) else {"models": data}

    def get_model_schema(self, endpoint_id: str) -> Dict[str, Any]:
        ep = endpoint_id.strip().strip("/")
        data, _ = self._request_json(
            "GET",
            f"{self.config.api_base_url}/v1/models",
            params={"endpoint_id": ep, "expand": "openapi-3.0"},
            require_key=False,
            timeout_sec=30.0,
        )
        return data if isinstance(data, dict) else {"models": data}

    def get_pricing(self, endpoint_ids: Sequence[str]) -> Dict[str, Any]:
        cleaned = [ep.strip().strip("/") for ep in endpoint_ids if ep and ep.strip()]
        params: List[Tuple[str, str]] = [("endpoint_id", ep) for ep in cleaned]
        data, _ = self._request_json(
            "GET",
            f"{self.config.api_base_url}/v1/models/pricing",
            params=params,
            require_key=True,
            timeout_sec=30.0,
        )
        return data if isinstance(data, dict) else {"prices": data}

    def estimate_pricing(self, endpoints_quantities: Dict[str, float]) -> Dict[str, Any]:
        body = {
            "estimate_type": "unit_price",
            "endpoints": {ep: {"unit_quantity": qty} for ep, qty in endpoints_quantities.items()},
        }
        data, _ = self._request_json(
            "POST",
            f"{self.config.api_base_url}/v1/models/pricing/estimate",
            json_body=body,
            require_key=True,
            timeout_sec=30.0,
        )
        return data if isinstance(data, dict) else {"result": data}

    def get_usage(
        self,
        *,
        start: str,
        end: str,
        endpoint_id: Optional[str] = None,
        limit: int = 100,
    ) -> Dict[str, Any]:
        params: Dict[str, Any] = {
            "start": start,
            "end": end,
            "limit": max(1, min(500, int(limit))),
            "expand": "summary",
        }
        if endpoint_id and endpoint_id.strip():
            params["endpoint_id"] = endpoint_id.strip().strip("/")
        data, _ = self._request_json(
            "GET",
            f"{self.config.api_base_url}/v1/models/usage",
            params=params,
            require_key=True,
            timeout_sec=30.0,
        )
        return data if isinstance(data, dict) else {"time_series": data}

    # ------------------------------------------------------------------
    # Queue & Direct Run APIs
    # ------------------------------------------------------------------
    def submit_queue(
        self,
        endpoint_id: str,
        payload: Dict[str, Any],
        *,
        webhook_url: Optional[str] = None,
    ) -> Dict[str, Any]:
        ep = endpoint_id.strip().strip("/")
        params = {"fal_webhook": webhook_url} if webhook_url else None
        data, _ = self._request_json(
            "POST",
            f"{self.config.queue_base_url}/{ep}",
            params=params,
            json_body=payload,
            require_key=True,
            timeout_sec=60.0,
        )
        return data if isinstance(data, dict) else {"raw": data}

    def get_queue_status(self, status_url: str, *, include_logs: bool = True) -> Dict[str, Any]:
        params = {"logs": "1"} if include_logs else None
        data, _ = self._request_json(
            "GET",
            status_url,
            params=params,
            require_key=True,
            timeout_sec=30.0,
        )
        return data if isinstance(data, dict) else {"status": str(data)}

    def get_queue_result(self, response_url: str) -> Any:
        data, _ = self._request_json(
            "GET",
            response_url,
            require_key=True,
            timeout_sec=60.0,
        )
        return data

    def cancel_queue_job(self, cancel_url: str) -> Dict[str, Any]:
        data, _ = self._request_json(
            "PUT",
            cancel_url,
            require_key=True,
            timeout_sec=30.0,
        )
        return data if isinstance(data, dict) else {"result": data}

    def run_sync(
        self,
        endpoint_id: str,
        payload: Dict[str, Any],
        *,
        timeout_sec: Optional[float] = None,
    ) -> Tuple[Any, Optional[str]]:
        ep = endpoint_id.strip().strip("/")
        data, headers = self._request_json(
            "POST",
            f"{self.config.run_base_url}/{ep}",
            json_body=payload,
            require_key=True,
            timeout_sec=timeout_sec or self.config.default_timeout_sec,
        )
        req_id = headers.get("x-fal-request-id") or headers.get("x-request-id")
        return data, req_id

    # ------------------------------------------------------------------
    # CDN Upload via fal_client.upload_file & SSRF-Safe Media Downloads
    # ------------------------------------------------------------------
    def upload_local_file(self, path: Path) -> str:
        if not self.config.fal_key:
            raise FalGatewayError(
                "FAL_KEY is required to upload files to fal CDN.",
                code="MISSING_FAL_KEY",
            )
        if not path.is_file():
            raise FileNotFoundError(f"Local file not found: {path}")

        with _FAL_ENV_LOCK:
            prev_key = os.environ.get("FAL_KEY")
            needs_override = prev_key != self.config.fal_key
            if needs_override:
                os.environ["FAL_KEY"] = self.config.fal_key
            try:
                url = fal_client.upload_file(str(path))
            except Exception as exc:
                raise FalGatewayError(
                    redact_secrets(f"fal CDN upload failed: {exc}", self.config.fal_key),
                    code="UPLOAD_FAILED",
                ) from exc
            finally:
                if needs_override:
                    if prev_key is None:
                        os.environ.pop("FAL_KEY", None)
                    else:
                        os.environ["FAL_KEY"] = prev_key
        return str(url)

    def download_media(
        self,
        url: str,
        dest_dir: Path,
        *,
        output_name: Optional[str] = None,
        timeout_seconds: float = 120.0,
    ) -> Dict[str, Any]:
        return download_url_to_path(
            url,
            dest_dir,
            output_name=output_name,
            timeout_seconds=timeout_seconds,
            allow_private_urls=self.config.allow_private_urls,
            transport=self._download_transport,
            fal_key=self.config.fal_key,
        )

    def fetch_public_json(self, url: str, *, timeout_sec: float = 10.0) -> Any:
        """Fetch a public JSON document (e.g., remote curated registry) with strict SSRF checks and no FAL_KEY header."""
        target_url = validate_url_ssrf(url, allow_private_urls=self.config.allow_private_urls)
        headers = {
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
        }
        timeout = httpx.Timeout(connect=10.0, read=timeout_sec, write=timeout_sec, pool=10.0)
        client_kwargs: Dict[str, Any] = {
            "http2": False,
            "follow_redirects": False,
            "timeout": timeout,
        }
        if self._transport is not None:
            client_kwargs["transport"] = self._transport

        current_url = target_url
        redirects = 0
        try:
            with httpx.Client(**client_kwargs) as client:
                while True:
                    resp = client.get(current_url, headers=headers)
                    if resp.status_code in (301, 302, 303, 307, 308) and resp.headers.get("location"):
                        redirects += 1
                        if redirects > MAX_REDIRECTS:
                            raise FalGatewayError(f"Too many redirects (>{MAX_REDIRECTS}) fetching {url}.")
                        next_url = urljoin(current_url, resp.headers["location"])
                        current_url = validate_url_ssrf(
                            next_url, allow_private_urls=self.config.allow_private_urls
                        )
                        continue
                    if resp.status_code >= 400:
                        raise FalGatewayError(
                            f"Remote JSON fetch {current_url} returned HTTP {resp.status_code}.",
                            code="REGISTRY_HTTP_ERROR",
                            status_code=resp.status_code,
                        )
                    return resp.json()
        except FalGatewayError:
            raise
        except (httpx.TransportError, httpx.TimeoutException, ValueError) as exc:
            raise FalGatewayError(
                redact_secrets(f"Failed to fetch remote JSON from {url}: {exc}", self.config.fal_key),
                code="REGISTRY_FETCH_ERROR",
            ) from exc
