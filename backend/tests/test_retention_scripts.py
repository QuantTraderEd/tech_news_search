"""I5-6 scripts: static checks only (supplement 9). scripts/retention_prod.sh is never executed here.

The response shape the script reads is fixed by tests/test_retention_api.py; these checks pin the request side.
"""

from __future__ import annotations

import re
import stat
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RETENTION_SCRIPT = PROJECT_ROOT / "scripts" / "retention_prod.sh"
SYNC_SCRIPT = PROJECT_ROOT / "scripts" / "sync_prod.sh"


def _block(text: str, start: str, end: str) -> str:
    match = re.search(re.escape(start) + r".*?" + re.escape(end), text, re.S)
    assert match, f"block {start!r} .. {end!r} not found"
    return match.group(0)


def _function(text: str, name: str) -> str:
    match = re.search(rf"^{name}\(\) \{{.*?^\}}$", text, re.M | re.S)
    assert match, f"function {name} not found"
    return match.group(0)


def test_retention_script_is_executable_and_parses() -> None:
    mode = stat.S_IMODE(RETENTION_SCRIPT.stat().st_mode)
    assert mode & 0o111 == 0o111, oct(mode)
    text = RETENTION_SCRIPT.read_text(encoding="utf-8")
    assert text.startswith("#!/usr/bin/env bash\n") and "set -euo pipefail" in text
    for script in (RETENTION_SCRIPT, SYNC_SCRIPT):
        assert subprocess.run(["bash", "-n", str(script)], capture_output=True, timeout=30).returncode == 0


def test_retention_script_gets_url_and_tokens_like_sync_prod() -> None:
    text = RETENTION_SCRIPT.read_text(encoding="utf-8")
    sync = SYNC_SCRIPT.read_text(encoding="utf-8")
    for start, end in (
        ("GCLOUD_ARGS=()", 'API_URL="${API_URL%/}"'),
        ("read_secret() {", "unset app_token sync_token"),
    ):
        assert _block(text, start, end) == _block(sync, start, end)
    for name in ("CLOUD_RUN_SERVICE", "CLOUD_RUN_REGION", "APP_TOKEN_SECRET", "SYNC_TOKEN_SECRET", "REQUEST_TIMEOUT"):
        line = re.search(rf"^{name}=.*$", sync, re.M).group(0)
        assert re.search(rf"^{re.escape(line)}", text, re.M), name
    assert '-H @"${HEADER_FILE}"' in text  # tokens never on the command line


def test_retention_script_previews_first_and_sends_the_preview_values() -> None:
    text = RETENTION_SCRIPT.read_text(encoding="utf-8")
    assert "/api/v1/retention/roll" in text
    body = _function(text, "request_body")
    # Execution bodies carry expected_floor and expected_rows (the server refuses dry_run=false without them).
    assert "expected_floor: $expected_floor" in body and "expected_rows: ($expected_rows | tonumber)" in body
    assert "force_snapshot_upload: $force" in body
    # Every execution call is preceded by a preview that the expected values are read from.
    calls = [m.start() for m in re.finditer(r'call_roll "\$\(request_body false', text)]
    assert len(calls) == 1
    loop = text[text.index("round=0") :]
    assert 'expected_floor="$(jq -r \'.floor_after\' "${PREVIEW_FILE}")"' in loop
    assert 'expected_rows="$(jq -r \'.total_rows\' "${PREVIEW_FILE}")"' in loop
    assert text.index("preview || rc=$?") < text.index("round=0")
    assert "has_more_months" in loop and loop.count("preview || rc=$?") == 1  # re-preview before continuing
    # stopped -> exit 1; the lock 409 is retried, other 409s (plan_changed) are not.
    assert re.search(r'"stopped" \]\]; then\n.*\n\s+exit 1', loop)
    assert "LOCK_DETAIL" in _function(text, "call_roll")


def test_retention_script_help_says_dry_run_calls_the_api_read_only() -> None:
    text = RETENTION_SCRIPT.read_text(encoding="utf-8")
    usage = _function(text, "usage")
    assert "-n 도 운영 API 를 읽기 전용으로 부릅니다" in usage
    for option in ("-n, --dry-run", "-y, --yes", "--floor", "--max-months", "--upload-snapshot", "-h, --help"):
        assert option in usage
    # No bucket, project or token value is written in the script.
    assert not re.search(r"gs://|ya29\.|AIza", text)


def test_sync_script_prints_the_retention_line_only_with_a_floor() -> None:
    text = SYNC_SCRIPT.read_text(encoding="utf-8")
    report = _function(text, "report_response")
    assert "(.skipped_retention // 0), (.retention_floor // \"\")" in report
    assert re.search(r'if \[\[ -n "\$\{floor\}" \]\]; then\n\s+echo "  보관 기간 밖 제외 \$\{skipped_retention\}건 \(하한일 \$\{floor\}\)"', report)
    assert 'if [[ -n "${RETENTION_FLOOR}" ]]; then' in text
