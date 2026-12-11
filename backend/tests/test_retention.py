"""I5-6 retention roll: settings, floor, schema, plan, execute, failure injection, snapshot upload guard.

Test ids T1 ~ T14 and invariants R1 ~ R13 refer to doc/plans/DEV_PLAN_I5_6_RETENTION_ROLLING_20261211.md §7.1 / §5.1.
No real GCS or Gemini call: GCS is tests/fake_gcs.py, embeddings are arbitrary bytes.
"""

from __future__ import annotations

import pytest

from app.config import DEFAULT_RETENTION_MONTHS, get_settings

# ---------------------------------------------------------------------------------------------
# T2 settings
# ---------------------------------------------------------------------------------------------


def test_t2_retention_settings_defaults_and_range(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RETENTION_ENABLED", raising=False)
    monkeypatch.delenv("RETENTION_MONTHS", raising=False)
    cfg = get_settings()
    assert (cfg.retention_enabled, cfg.retention_months) == (True, 12) and DEFAULT_RETENTION_MONTHS == 12
    for value, expected in (("6", 6), ("120", 120), (" 18 ", 18), ("", 12)):
        monkeypatch.setenv("RETENTION_MONTHS", value)
        assert get_settings().retention_months == expected
    for bad in ("5", "121", "abc", "0", "-12"):
        monkeypatch.setenv("RETENTION_MONTHS", bad)
        with pytest.raises(ValueError):
            get_settings()
    monkeypatch.delenv("RETENTION_MONTHS")
    for value, expected in (("false", False), ("0", False), ("true", True), ("", True)):
        monkeypatch.setenv("RETENTION_ENABLED", value)
        assert get_settings().retention_enabled is expected
    monkeypatch.setenv("RETENTION_ENABLED", "maybe")
    with pytest.raises(ValueError):
        get_settings()
