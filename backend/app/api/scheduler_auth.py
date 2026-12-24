"""Cloud Scheduler OIDC token check for the scheduled sync endpoint (F4-1)."""

from __future__ import annotations

from typing import Any, Mapping, Callable


class SchedulerAuthError(Exception):
    """The bearer token is not a valid OIDC token of the configured scheduler account.

    The message is one word that is safe to log: the verifier's exception class or the failed claim check.
    """


def looks_like_jwt(token: str) -> bool:
    """True for three non-empty dot-separated parts, so plain app tokens never reach the OIDC verifier."""
    parts = token.split(".")
    return len(parts) == 3 and all(parts)


def verify_google_oidc_token(token: str, audience: str) -> Mapping[str, Any]:
    """Return the claims after Google's signature, expiry, issuer, and audience checks (fetches Google's certs)."""
    from google.oauth2 import id_token
    from google.auth.transport.requests import Request

    return id_token.verify_oauth2_token(token, Request(), audience)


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
