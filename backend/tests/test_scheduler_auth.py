"""Unit tests for the Cloud Scheduler OIDC check and its settings (F4-1)."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from app.config import get_settings
from app.api.scheduler_auth import (
    SchedulerAuthError,
    CachedCertsTransport,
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
        {"email": SA, "email_verified": "true"},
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
    # A chained verifier exception would put the token into a traceback.
    assert info.value.__cause__ is None and info.value.__suppress_context__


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


CERTS_URL = "https://certs.example.com/v1"


class _FakeTransport:
    """Stands in for google.auth.transport.requests.Request: records each request and answers with `status`."""

    def __init__(self, status: int = 200) -> None:
        self.status = status
        self.calls: list[tuple[str, str, object]] = []

    def __call__(self, url, method="GET", body=None, headers=None, timeout=None, **kwargs):
        self.calls.append((url, method, timeout))
        return SimpleNamespace(status=self.status, headers={}, data=f"certs {len(self.calls)}".encode())


def test_certs_are_fetched_once_until_they_expire():
    now = [1000.0]
    inner = _FakeTransport()
    transport = CachedCertsTransport(inner, clock=lambda: now[0])
    assert transport(CERTS_URL, method="GET").data == b"certs 1"
    now[0] += 599.0
    assert transport(CERTS_URL, method="GET").data == b"certs 1"
    assert inner.calls == [(CERTS_URL, "GET", 10.0)]
    now[0] += 1.0
    assert transport(CERTS_URL, method="GET").data == b"certs 2"
    assert transport(CERTS_URL, method="GET").data == b"certs 2"
    assert len(inner.calls) == 2

    # Another address has its own entry.
    transport(CERTS_URL + "/other", method="GET")
    assert len(inner.calls) == 3


def test_failed_cert_responses_are_not_kept():
    inner = _FakeTransport(status=503)
    transport = CachedCertsTransport(inner, clock=lambda: 1000.0)
    assert [transport(CERTS_URL).status for _ in range(2)] == [503, 503]
    assert len(inner.calls) == 2
    inner.status = 200
    assert [transport(CERTS_URL).status for _ in range(2)] == [200, 200]
    assert len(inner.calls) == 3


def test_a_slow_cert_request_does_not_block_other_threads():
    entered, release = threading.Event(), threading.Event()

    def inner(url, **_kwargs):
        if url == CERTS_URL + "/slow":
            entered.set()
            assert release.wait(10)
        return SimpleNamespace(status=200, data=b"{}")

    transport = CachedCertsTransport(inner)
    slow = threading.Thread(target=transport, args=(CERTS_URL + "/slow",))
    slow.start()
    try:
        assert entered.wait(10)
        other = threading.Thread(target=transport, args=(CERTS_URL,), daemon=True)
        other.start()
        other.join(5)
        assert not other.is_alive()
    finally:
        release.set()
        slow.join(10)


def test_verify_google_oidc_token_shares_one_cert_transport(monkeypatch):
    seen = []
    monkeypatch.setattr(
        "google.oauth2.id_token.verify_oauth2_token", lambda token, request, audience=None: seen.append(request) or {}
    )
    verify_google_oidc_token("a.b.c", AUD)
    verify_google_oidc_token("d.e.f", AUD)
    assert isinstance(seen[0], CachedCertsTransport)
    assert seen[0] is seen[1]


def test_oidc_is_enabled_only_with_both_settings(monkeypatch):
    monkeypatch.setenv("SCHEDULED_SYNC_OIDC_SERVICE_ACCOUNT", SA)
    monkeypatch.delenv("SCHEDULED_SYNC_OIDC_AUDIENCE", raising=False)
    assert get_settings().scheduled_sync_oidc_enabled is False
    monkeypatch.setenv("SCHEDULED_SYNC_OIDC_AUDIENCE", f" {AUD}/ ")
    cfg = get_settings()
    assert cfg.scheduled_sync_oidc_enabled is True and cfg.scheduled_sync_oidc_audience == AUD


@pytest.mark.parametrize("blank", ["SCHEDULED_SYNC_OIDC_SERVICE_ACCOUNT", "SCHEDULED_SYNC_OIDC_AUDIENCE"])
def test_oidc_is_off_when_a_setting_is_only_whitespace(monkeypatch, blank):
    monkeypatch.setenv("SCHEDULED_SYNC_OIDC_SERVICE_ACCOUNT", SA)
    monkeypatch.setenv("SCHEDULED_SYNC_OIDC_AUDIENCE", AUD)
    assert get_settings().scheduled_sync_oidc_enabled is True
    monkeypatch.setenv(blank, "  ")
    assert get_settings().scheduled_sync_oidc_enabled is False
