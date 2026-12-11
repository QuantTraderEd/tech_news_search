"""I5-5 monthly archive: settings, format, hashes, export, verify, GCS store (fake) and local restore.

Test ids T1 ~ T35 refer to doc/plans/DEV_PLAN_I5_5_MONTHLY_ARCHIVE_EXPORT_RESTORE_20261211.md §7.1.
No real GCS or Gemini call: GCS is tests/fake_gcs.py, embeddings are arbitrary bytes.
"""

from __future__ import annotations

import pytest

from app.config import DEFAULT_GCS_ARCHIVE_PREFIX, get_settings

# ---------------------------------------------------------------------------------------------
# T1 settings
# ---------------------------------------------------------------------------------------------


def test_t1_archive_prefix_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    """T1: GCS_ARCHIVE_PREFIX default, normalisation, unsafe values and overlap with the snapshot object."""
    monkeypatch.delenv("GCS_ARCHIVE_PREFIX", raising=False)
    monkeypatch.delenv("GCS_SNAPSHOT_BLOB", raising=False)
    assert DEFAULT_GCS_ARCHIVE_PREFIX == "search_db/archive/v1"
    assert get_settings().gcs_archive_prefix == "search_db/archive/v1"

    for raw, expected in (("/a/b/", "a/b"), ("  x/y  ", "x/y"), ("", DEFAULT_GCS_ARCHIVE_PREFIX)):
        monkeypatch.setenv("GCS_ARCHIVE_PREFIX", raw)
        assert get_settings().gcs_archive_prefix == expected, raw

    for bad in ("a//b", "a/../b", "a b", "./a", "a/\tb"):
        monkeypatch.setenv("GCS_ARCHIVE_PREFIX", bad)
        with pytest.raises(ValueError, match="GCS_ARCHIVE_PREFIX"):
            get_settings()

    # The snapshot object must never sit under the archive prefix (either way round).
    monkeypatch.delenv("GCS_ARCHIVE_PREFIX")
    monkeypatch.setenv("GCS_SNAPSHOT_BLOB", "search_db/archive/v1/x.zst")
    with pytest.raises(ValueError, match="snapshot object"):
        get_settings()
    monkeypatch.setenv("GCS_SNAPSHOT_BLOB", "/search_db/archive/v1/x.zst")
    with pytest.raises(ValueError, match="snapshot object"):
        get_settings()
    monkeypatch.delenv("GCS_SNAPSHOT_BLOB")
    monkeypatch.setenv("GCS_ARCHIVE_PREFIX", "search_db")
    with pytest.raises(ValueError, match="snapshot object"):
        get_settings()
    monkeypatch.setenv("GCS_ARCHIVE_PREFIX", "search_db/news_search.db.zst")
    with pytest.raises(ValueError, match="snapshot object"):
        get_settings()
    # A sibling prefix that merely shares the leading characters is fine.
    monkeypatch.setenv("GCS_ARCHIVE_PREFIX", "search_db/news")
    assert get_settings().gcs_archive_prefix == "search_db/news"
