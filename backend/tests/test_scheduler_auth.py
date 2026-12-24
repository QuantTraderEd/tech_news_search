"""Unit tests for the Cloud Scheduler OIDC check and its settings (F4-1)."""

from __future__ import annotations

import pytest

from app.config import get_settings
from app.api.scheduler_auth import (
    SchedulerAuthError,
    looks_like_jwt,
    verify_google_oidc_token,
    authorize_scheduler_token,
)

SA = "sa-sched@example-project.iam.gserviceaccount.com"
AUD = "https://search-api.example.run.app"


def _verifier(claims=None, exc=None):
    calls = []

    def verify(token, audience):
        calls.append((token, audience))
        if exc is not None:
            raise exc
        return claims

    return verify, calls


def test_authorize_accepts_the_configured_account():
    verify, calls = _verifier({"email": SA.upper(), "email_verified": True})
    authorize_scheduler_token("a.b.c", audience=AUD, service_account=SA, verifier=verify)
    assert calls == [("a.b.c", AUD)]


@pytest.mark.parametrize(
    "claims",
    [
        {"email": "other@example-project.iam.gserviceaccount.com", "email_verified": True},
        {"email": SA, "email_verified": False},
        {"email": SA},
        {"email_verified": True},
    ],
)
def test_authorize_rejects_wrong_identity(claims):
    verify, _ = _verifier(claims)
    with pytest.raises(SchedulerAuthError):
        authorize_scheduler_token("a.b.c", audience=AUD, service_account=SA, verifier=verify)


def test_authorize_wraps_verifier_errors_without_leaking_the_token():
    verify, _ = _verifier(exc=ValueError("Token expired: secret.token.value"))
    with pytest.raises(SchedulerAuthError) as info:
        authorize_scheduler_token("secret.token.value", audience=AUD, service_account=SA, verifier=verify)
    assert str(info.value) == "ValueError"


@pytest.mark.parametrize(
    ("token", "expected"), [("a.b.c", True), ("a.b", False), ("a..c", False), ("", False), ("plain-token", False)]
)
def test_looks_like_jwt(token, expected):
    assert looks_like_jwt(token) is expected


def test_verify_google_oidc_token_passes_the_audience(monkeypatch):
    seen = {}

    def fake(token, request, audience=None, clock_skew_in_seconds=0):
        seen.update(token=token, audience=audience)
        return {"email": SA, "email_verified": True}

    monkeypatch.setattr("google.oauth2.id_token.verify_oauth2_token", fake)
    assert verify_google_oidc_token("a.b.c", AUD)["email"] == SA
    assert seen == {"token": "a.b.c", "audience": AUD}


def test_oidc_is_enabled_only_with_both_settings(monkeypatch):
    monkeypatch.setenv("SCHEDULED_SYNC_OIDC_SERVICE_ACCOUNT", SA)
    monkeypatch.delenv("SCHEDULED_SYNC_OIDC_AUDIENCE", raising=False)
    assert get_settings().scheduled_sync_oidc_enabled is False
    monkeypatch.setenv("SCHEDULED_SYNC_OIDC_AUDIENCE", f" {AUD}/ ")
    cfg = get_settings()
    assert cfg.scheduled_sync_oidc_enabled is True and cfg.scheduled_sync_oidc_audience == AUD
