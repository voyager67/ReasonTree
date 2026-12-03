"""Small standard-library HTTP client with normalized, secret-safe errors."""

from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

from reasontree.providers.base import ProviderRequestError


def _retry_after_seconds(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value.strip()))
    except ValueError:
        pass
    try:
        target = parsedate_to_datetime(value)
        if target.tzinfo is None:
            target = target.replace(tzinfo=timezone.utc)
        return max(0.0, (target - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError, OverflowError):
        return None


def request_json(
    url: str,
    *,
    provider: str,
    method: str = "POST",
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout_seconds: float = 60.0,
    cancellation_token: Any | None = None,
) -> dict[str, Any]:
    if cancellation_token is not None:
        cancellation_token.raise_if_cancelled()
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(
        url,
        data=data,
        headers=headers or {"Accept": "application/json"},
        method=method,
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            raw = response.read(8_000_001)
            if len(raw) > 8_000_000:
                raise ProviderRequestError(
                    f"{provider} response exceeded the 8 MB safety limit", provider=provider
                )
        if cancellation_token is not None:
            cancellation_token.raise_if_cancelled()
        try:
            body = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProviderRequestError(
                f"{provider} returned invalid JSON", provider=provider
            ) from exc
        if not isinstance(body, dict):
            raise ProviderRequestError(
                f"{provider} returned a non-object JSON response", provider=provider
            )
        return body
    except urllib.error.HTTPError as exc:
        excerpt = exc.read(2048).decode("utf-8", errors="replace")
        retryable = exc.code in {408, 425, 429} or 500 <= exc.code <= 599
        raise ProviderRequestError(
            f"{provider} returned HTTP {exc.code}",
            provider=provider,
            status_code=exc.code,
            retryable=retryable,
            response_excerpt=excerpt,
            retry_after_seconds=_retry_after_seconds(exc.headers.get("Retry-After") if exc.headers else None),
        ) from exc
    except urllib.error.URLError as exc:
        reason = exc.reason
        retryable = isinstance(reason, (TimeoutError, socket.timeout, ConnectionError)) or any(
            marker in str(reason).lower()
            for marker in ("timed out", "temporarily unavailable", "connection reset", "connection refused", "network is unreachable")
        )
        raise ProviderRequestError(
            f"{provider} endpoint could not be reached: {type(reason).__name__}",
            provider=provider,
            retryable=retryable,
        ) from exc
    except TimeoutError as exc:
        raise ProviderRequestError(
            f"{provider} request timed out", provider=provider, retryable=True
        ) from exc
    except ConnectionError as exc:
        raise ProviderRequestError(
            f"{provider} connection failed", provider=provider, retryable=True
        ) from exc


def validate_api_base_url(base_url: str, *, provider: str, has_api_key: bool) -> None:
    """Reject credential-bearing remote HTTP endpoints and URL-embedded secrets."""
    from urllib.parse import urlsplit

    parsed = urlsplit(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError(f"{provider} base_url must be an absolute HTTP(S) URL")
    if parsed.username or parsed.password:
        raise ValueError(f"{provider} base_url must not embed credentials")
    if parsed.query or parsed.fragment:
        raise ValueError(f"{provider} base_url must not contain a query string or fragment")
    loopback = parsed.hostname.lower() in {"127.0.0.1", "localhost", "::1"}
    if has_api_key and parsed.scheme != "https" and not loopback:
        raise ValueError(f"{provider} API keys require HTTPS except for loopback development endpoints")
