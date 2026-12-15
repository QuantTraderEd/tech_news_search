"""I5-6 second verification round (2026-12-15): a gap left by the mutation run on the fixed HEAD.

Dropping all of ``upload_new``'s per-month file removal (the two ``unlink`` calls and the ``finally``) survived every
I5-6 test: the work folder is removed at the end of the roll, so the end state hid it. A roll over many months would
then keep every month's raw export and compressed object on the instance disk until the roll ends.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.db import retention
from tests.test_retention import assert_invariants, standard_env


def _work_files(db: Path) -> list[str]:
    return sorted(
        f"{d.name}/{f.relative_to(d)}"
        for d in db.parent.iterdir()
        if d.is_dir() and d.name.startswith(".retention_")
        for f in d.rglob("*")
        if f.is_file()
    )


def test_each_month_leaves_no_file_in_the_work_folder_before_the_next_month(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = standard_env(tmp_path)  # 2025-10 verify_existing, 2025-11 and 2025-12 upload_new
    seen: dict[tuple[str, str | None], list[str]] = {}

    def hook(step: str, month: str | None) -> None:
        if step in ("verify", "export", "finalize"):
            seen[(step, month)] = _work_files(env.db)

    monkeypatch.setattr(retention, "_before_step", hook)
    report = env.roll()
    assert report.status == "completed" and report.deleted_count == 7
    assert set(seen) >= {("verify", "2025-10"), ("export", "2025-11"), ("export", "2025-12"), ("finalize", None)}
    assert seen == {key: [] for key in seen}
    assert_invariants(env)
