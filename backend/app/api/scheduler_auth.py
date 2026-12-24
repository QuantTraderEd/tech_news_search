"""Cloud Scheduler OIDC token check for the scheduled sync endpoint (F4-1)."""

from __future__ import annotations

import time
import threading
from typing import Any, Mapping, Callable

CERTS_TIMEOUT_SECONDS = 10.0
CERTS_TTL_SECONDS = 600.0


class SchedulerAuthError(Exception):
    """The bearer token is not a valid OIDC token of the configured scheduler account.

    The message is one word that is safe to log: the verifier's exception class or the failed claim check.
    """


def looks_like_jwt(token: str) -> bool:
    """True for three non-empty dot-separated parts, so plain app tokens never reach the OIDC verifier."""
    parts = token.split(".")
    return len(parts) == 3 and all(parts)


def _google_request(url: str, **kwargs: Any) -> Any:
    from google.auth.transport.requests import Request

    return Request()(url, **kwargs)


class CachedCertsTransport:
    """google-auth transport that limits each request to 10 seconds and keeps a 200 answer for 600 seconds.

    The endpoint is public, so any JWT-shaped bearer reaches the verifier: without this, every anonymous call would
    fetch Google's certs again and hold a worker thread for up to the 120 s default. Failed answers are not kept.
    """

    def __init__(
        self, transport: Callable[..., Any] = _google_request, *, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._transport = transport
        self._clock = clock
        self._lock = threading.Lock()
        self._kept: dict[str, tuple[float, Any]] = {}  # url -> (fetched at, response)

    def __call__(self, url: str, method: str = "GET", **kwargs: Any) -> Any:
        with self._lock:
            kept = self._kept.get(url)
        if method == "GET" and kept is not None and self._clock() - kept[0] < CERTS_TTL_SECONDS:
            return kept[1]
        # Fetch outside the lock: while Google is slow, callers must not queue behind each other's timeouts.
        response = self._transport(url, method=method, **{"timeout": CERTS_TIMEOUT_SECONDS, **kwargs})
        if method == "GET" and response.status == 200:
            with self._lock:
                self._kept[url] = (self._clock(), response)
        return response


_certs_transport = CachedCertsTransport()


def verify_google_oidc_token(token: str, audience: str) -> Mapping[str, Any]:
    """Return the claims after Google's signature, expiry, issuer, and audience checks (needs Google's certs)."""
    from google.oauth2 import id_token

    return id_token.verify_oauth2_token(token, _certs_transport, audience)


def authorize_scheduler_token(
    token: str,
    *,
    audience: str,
    service_account: str,
    verifier: Callable[[str, str], Mapping[str, Any]],
) -> None:
    """Raise SchedulerAuthError unless `token` verifies and belongs to `service_account`."""
    try:
        claims = verifier(token, audience)
    except Exception as exc:
        # Verifier messages can quote the token, so keep the class name only and drop the exception chain.
        raise SchedulerAuthError(type(exc).__name__) from None
    if str(claims.get("email") or "").lower() != service_account.lower():
        raise SchedulerAuthError("EmailMismatch")
    if claims.get("email_verified") is not True:
        raise SchedulerAuthError("EmailNotVerified")
