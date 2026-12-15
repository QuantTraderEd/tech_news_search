"""Consistency tests for container, Cloud Build, Firebase Hosting, Compose, and .env deployment configs."""

from __future__ import annotations

import os
import re
import json
import shutil
import tomllib
import subprocess
from typing import Any, Iterator
from pathlib import Path, PurePosixPath

import yaml
import pytest

import app.config as app_config
from app.config import get_settings

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"

BACKEND_DOCKERFILE = BACKEND_DIR / "Dockerfile"
BACKEND_DOCKERIGNORE = BACKEND_DIR / ".dockerignore"
BACKEND_ENTRYPOINT = BACKEND_DIR / "docker-entrypoint.sh"
CLOUDBUILD_YML = BACKEND_DIR / "cloudbuild.yml"
FRONTEND_CLOUDBUILD_YML = FRONTEND_DIR / "cloudbuild.yml"
FIREBASE_JSON = PROJECT_ROOT / "firebase.json"
COMPOSE_YML = PROJECT_ROOT / "docker-compose.yml"
ENV_EXAMPLE = PROJECT_ROOT / ".env.example"
FRONTEND_DOCKERFILE = FRONTEND_DIR / "Dockerfile"
FRONTEND_DOCKERIGNORE = FRONTEND_DIR / ".dockerignore"
NGINX_CONF = FRONTEND_DIR / "nginx.conf"
VITE_CONFIG = FRONTEND_DIR / "vite.config.ts"
FRONTEND_PACKAGE_JSON = FRONTEND_DIR / "package.json"

FIREBASE_CLI_IMAGE = "us-docker.pkg.dev/firebase-cli/us/firebase"
# Every non-API, non-asset path: "/", "/index.html", SPA routes served by the "**" fallback, favicon.
SPA_NO_CACHE_SOURCE = "!/@(api|assets)/**"

IMAGE_REPO = "asia-northeast3-docker.pkg.dev/$PROJECT_ID/$_REPO_NAME/$_IMAGE_NAME"
LATEST_IMAGE_URI = f"{IMAGE_REPO}:latest"
CI_IMAGE = "$_IMAGE_NAME:ci-$BUILD_ID"  # Build 스텝이 붙이는 로컬 전용 태그 = Test 스텝 이미지
TEST_PROJECT_ID = "test-project"
EXPANDED_IMAGE_REPO = f"asia-northeast3-docker.pkg.dev/{TEST_PROJECT_ID}/gar-pvt-pjt-repository/tech-news-search-api"
IMAGE_TAG_FILE = ".cloudbuild-image-tag"
CLOUDBUILD_STEP_IDS = ["Build", "Test", "Push", "Deploy"]
RUFF_TOML = PROJECT_ROOT / "ruff.toml"
BACKEND_REQUIREMENTS = BACKEND_DIR / "requirements.txt"
# test_deployment_configs.py reads these repository-root files; the Test step checks them before running it.
CI_ROOT_MARKER_FILES = (
    "firebase.json",
    "docker-compose.yml",
    ".env.example",
    "frontend/cloudbuild.yml",
    "frontend/package.json",
)
DEPLOYMENT_CONFIG_TEST_IGNORE = "--ignore=tests/test_deployment_configs.py"
FAKE_CI_TOOLS = ("docker", "gcloud", "pip", "ruff", "pytest", "setpriv")
# Non-root runtime user of the production container (Dockerfile useradd / docker-entrypoint.sh APP_UID).
RUNTIME_UID = "10001"
EXPECTED_SUBSTITUTIONS = {
    "_REPO_NAME": "gar-pvt-pjt-repository",
    "_IMAGE_NAME": "tech-news-search-api",
    "_CLOUD_RUN_SERVICE_NAME": "tech-news-search-api",
    "_CLOUD_RUN_REGION": "asia-northeast3",
    "_CLOUD_RUN_SERVICE_ACCOUNT": "sa-pvt-pjt-cloudrun-tnsearch",
    "_GCS_BUCKET_NAME": "gcs-private-pjt-data",
    "_GCS_NEWS_DATA_PREFIX": "news_data",
    "_GCS_SNAPSHOT_BLOB": "search_db/news_search.db.zst",
    "_IMAGE_TAG": "",
    "_RUFF_VERSION": "0.11.11",
}
CLOUD_BUILD_BUILTINS = {
    "PROJECT_ID",
    "PROJECT_NUMBER",
    "BUILD_ID",
    "LOCATION",
    "COMMIT_SHA",
    "SHORT_SHA",
    "REVISION_ID",
    "REPO_NAME",
    "REPO_FULL_NAME",
    "BRANCH_NAME",
    "TAG_NAME",
    "TRIGGER_NAME",
    "TRIGGER_BUILD_CONFIG_PATH",
    "SERVICE_ACCOUNT_EMAIL",
    "SERVICE_ACCOUNT",
}
COMPOSE_PASSTHROUGH_KEYS = (
    "GCS_BUCKET_NAME",
    "GCS_NEWS_DATA_PREFIX",
    "GCS_SNAPSHOT_BLOB",
    "GEMINI_API_KEY",
    "GEMINI_EMBEDDING_MODEL",
    "GEMINI_RAG_MODEL",
    "SYNC_API_TOKEN",
    "APP_ACCESS_TOKEN",
    "CORS_ORIGINS",
)


# ---------------------------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------------------------


def _dockerfile_instructions(path: Path) -> list[tuple[str, str]]:
    """Return (INSTRUCTION, arguments) pairs with line continuations joined and comments dropped."""
    instructions: list[tuple[str, str]] = []
    buffer = ""
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not buffer and (not stripped or stripped.startswith("#")):
            continue
        if stripped.endswith("\\"):
            buffer += stripped[:-1].strip() + " "
            continue
        buffer += stripped
        keyword, _, args = buffer.partition(" ")
        instructions.append((keyword.upper(), args.strip()))
        buffer = ""
    return instructions


def _instruction_args(instructions: list[tuple[str, str]], keyword: str) -> list[str]:
    return [args for kw, args in instructions if kw == keyword]


def _load_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict), f"{path.name} must be a YAML mapping"
    return data


def _iter_strings(node: Any) -> Iterator[str]:
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for key, value in node.items():
            yield from _iter_strings(key)
            yield from _iter_strings(value)
    elif isinstance(node, list):
        for value in node:
            yield from _iter_strings(value)


def _cloudbuild_steps_by_id(path: Path = CLOUDBUILD_YML) -> dict[str, dict[str, Any]]:
    steps = _load_yaml(path)["steps"]
    return {step["id"]: step for step in steps}


def _apply_cloudbuild_substitutions(text: str, values: dict[str, str]) -> str:
    """Emulate Cloud Build substitution: $VAR / ${VAR} replaced, $$ unescaped to a literal $."""
    placeholder = "\x00"
    escaped = text.replace("$$", placeholder)
    substituted = re.sub(
        r"\$\{?([A-Z_][A-Z0-9_]*)\}?",
        lambda match: values[match.group(1)],
        escaped,
    )
    return substituted.replace(placeholder, "$")


def _dockerignore_patterns(path: Path) -> list[str]:
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    return [line for line in lines if line and not line.startswith("#")]


def _dockerignore_regex(pattern: str) -> re.Pattern[str]:
    body = pattern.strip().strip("/")
    parts: list[str] = []
    index = 0
    while index < len(body):
        if body.startswith("**/", index):
            parts.append("(?:.*/)?")
            index += 3
        elif body.startswith("**", index):
            parts.append(".*")
            index += 2
        elif body[index] == "*":
            parts.append("[^/]*")
            index += 1
        elif body[index] == "?":
            parts.append("[^/]")
            index += 1
        elif body[index] == "[":
            end = body.index("]", index)
            parts.append(body[index : end + 1])
            index = end + 1
        else:
            parts.append(re.escape(body[index]))
            index += 1
    return re.compile("".join(parts))


def _is_docker_ignored(rel_path: str, patterns: list[str]) -> bool:
    """Approximate Docker's .dockerignore semantics (path or any parent directory match, last rule wins)."""
    segments = rel_path.split("/")
    candidates = ["/".join(segments[: n + 1]) for n in range(len(segments))]
    ignored = False
    for raw in patterns:
        negate = raw.startswith("!")
        regex = _dockerignore_regex(raw[1:] if negate else raw)
        if any(regex.fullmatch(candidate) for candidate in candidates):
            ignored = not negate
    return ignored


def _parse_env_example() -> tuple[dict[str, str], set[str]]:
    """Return (active KEY=VALUE assignments, all documented keys incl. commented-out examples)."""
    active: dict[str, str] = {}
    documented: set[str] = set()
    for raw_line in ENV_EXAMPLE.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^(#\s*)?([A-Z][A-Z0-9_]*)=(.*)$", raw_line.strip())
        if not match:
            continue
        key = match.group(2)
        documented.add(key)
        if match.group(1) is None:
            active[key] = match.group(3).strip()
    return active, documented


def _config_env_keys() -> set[str]:
    source = Path(app_config.__file__).read_text(encoding="utf-8")
    return set(re.findall(r"os\.environ\.get\(\s*\"([A-Z][A-Z0-9_]*)\"", source))


def _nginx_location_block(text: str, location: str) -> str:
    """Return the body of `location <location> { ... }`, skipping ${VAR} template placeholders."""
    match = re.search(r"location\s+" + re.escape(location) + r"\s*\{", text)
    assert match, f"nginx.conf is missing `location {location}` block"
    depth, index = 1, match.end()
    while depth and index < len(text):
        if text.startswith("${", index):
            index = text.index("}", index) + 1
            continue
        depth += {"{": 1, "}": -1}.get(text[index], 0)
        index += 1
    assert depth == 0, f"unbalanced braces in `location {location}` block"
    return text[match.end() : index - 1]


def _nginx_cache_control(block: str) -> str:
    match = re.search(r'add_header\s+Cache-Control\s+"([^"]+)"', block)
    assert match, "Cache-Control add_header not found"
    return match.group(1)


def _firebase_header(source: str, key: str) -> str:
    hosting = json.loads(FIREBASE_JSON.read_text(encoding="utf-8"))["hosting"]
    for rule in hosting["headers"]:
        if rule["source"] == source:
            for header in rule["headers"]:
                if header["key"] == key:
                    return header["value"]
    raise AssertionError(f"firebase.json header {key} for {source} not found")


def _write_executable(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(0o755)


# ---------------------------------------------------------------------------------------------
# backend/Dockerfile · .dockerignore · docker-entrypoint.sh
# ---------------------------------------------------------------------------------------------


def test_backend_dockerfile_base_image_env_and_layout() -> None:
    instructions = _dockerfile_instructions(BACKEND_DOCKERFILE)
    assert _instruction_args(instructions, "FROM") == ["python:3.14-slim"]

    env_args = " ".join(_instruction_args(instructions, "ENV"))
    assert "PYTHONDONTWRITEBYTECODE=1" in env_args
    assert "PYTHONUNBUFFERED=1" in env_args

    assert _instruction_args(instructions, "WORKDIR") == ["/app/backend"]
    copies = _instruction_args(instructions, "COPY")
    assert "requirements.txt ./" in copies
    assert "app ./app" in copies
    runs = _instruction_args(instructions, "RUN")
    assert any("pip install" in args and "-r requirements.txt" in args for args in runs)
    assert any("mkdir -p /app/data" in args for args in runs)
    assert _instruction_args(instructions, "EXPOSE") == ["8080"]


def test_container_project_root_resolves_to_app_and_default_local_db() -> None:
    """config.py uses parents[2]; with WORKDIR /app/backend + COPY app ./app, PROJECT_ROOT must be /app."""
    config_rel = Path(app_config.__file__).resolve().relative_to(BACKEND_DIR)
    assert config_rel.as_posix() == "app/config.py"
    assert app_config.PROJECT_ROOT == PROJECT_ROOT

    container_config = PurePosixPath("/app/backend") / config_rel.as_posix()
    container_root = container_config.parents[2]
    assert container_root == PurePosixPath("/app")
    assert container_root / "data" / "news_search.db" == PurePosixPath("/app/data/news_search.db")


def test_settings_default_port_matches_container_port(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("API_PORT", raising=False)
    monkeypatch.delenv("PORT", raising=False)
    assert get_settings().api_port == 8080

    monkeypatch.setenv("PORT", "9090")  # Cloud Run injected port
    assert get_settings().api_port == 9090


def test_backend_storage_modes_resolve_expected_db_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DB_PATH", raising=False)
    monkeypatch.setenv("STORAGE_MODE", "local")
    assert get_settings().db_path == app_config.PROJECT_ROOT / "data" / "news_search.db"

    monkeypatch.setenv("STORAGE_MODE", "cloud_run_snapshot")
    assert get_settings().db_path == Path("/tmp/news_search.db")


def test_backend_dockerfile_cmd_uses_dynamic_port() -> None:
    instructions = _dockerfile_instructions(BACKEND_DOCKERFILE)
    cmds = _instruction_args(instructions, "CMD")
    assert len(cmds) == 1
    cmd = json.loads(cmds[0])
    assert cmd[:2] == ["sh", "-c"]
    assert cmd[2] == "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}"

    entrypoints = _instruction_args(instructions, "ENTRYPOINT")
    assert json.loads(entrypoints[0]) == ["/usr/local/bin/docker-entrypoint.sh"]
    assert "docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh" in _instruction_args(instructions, "COPY")


@pytest.mark.skipif(shutil.which("sh") is None, reason="POSIX sh is required")
@pytest.mark.parametrize(("port_env", "expected_port"), [(None, "8080"), ("9123", "9123")])
def test_backend_cmd_expands_cloud_run_port(
    tmp_path: Path,
    port_env: str | None,
    expected_port: str,
) -> None:
    cmd = json.loads(_instruction_args(_dockerfile_instructions(BACKEND_DOCKERFILE), "CMD")[0])
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    _write_executable(fake_bin / "uvicorn", '#!/bin/sh\necho "UVICORN $*"\n')

    env = {k: v for k, v in os.environ.items() if k != "PORT"}
    env["PATH"] = f"{fake_bin}{os.pathsep}{env.get('PATH', '')}"
    if port_env is not None:
        env["PORT"] = port_env

    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True, timeout=10)
    assert proc.stdout.strip() == f"UVICORN app.main:app --host 0.0.0.0 --port {expected_port}"


def test_backend_healthcheck_uses_stdlib_urllib_and_health_endpoint() -> None:
    healthchecks = _instruction_args(_dockerfile_instructions(BACKEND_DOCKERFILE), "HEALTHCHECK")
    assert len(healthchecks) == 1
    check = healthchecks[0]
    assert "CMD python -c" in check
    assert "urllib.request" in check
    assert "/api/v1/health" in check
    assert "os.environ.get('PORT')" in check and "'8080'" in check
    assert "curl" not in check and "wget" not in check


def test_backend_dockerignore_excludes_artifacts_but_keeps_runtime_sources() -> None:
    patterns = _dockerignore_patterns(BACKEND_DOCKERIGNORE)
    must_exclude = [
        "app/__pycache__/config.cpython-312.pyc",
        "app/db/__pycache__",
        "stray.pyc",
        ".pytest_cache/v/cache/lastfailed",
        "tests/test_api.py",
        ".env",
        ".env.local",
        "data/news_search.db",
        "news_search.db",
        "news_search.db-wal",
        "news_search.db-shm",
        "news_search.db.zst",
        "nested/dir/snapshot.db.gz",
    ]
    must_keep = [
        "requirements.txt",
        "docker-entrypoint.sh",
        "app/__init__.py",
        "app/main.py",
        "app/config.py",
        "app/db/connection.py",
        "app/db/schema.sql",
        "app/db/snapshot.py",
        "app/api/routes.py",
        "app/ingestion/sync_service.py",
        "app/rag/service.py",
        "app/search/repository.py",
    ]
    for rel_path in must_exclude:
        assert _is_docker_ignored(rel_path, patterns), f"{rel_path} should be excluded from the build context"
    for rel_path in must_keep:
        assert not _is_docker_ignored(rel_path, patterns), f"{rel_path} must stay in the build context"
        assert (BACKEND_DIR / rel_path).exists(), f"{rel_path} is missing from backend/"


def test_frontend_dockerignore_excludes_node_artifacts() -> None:
    patterns = _dockerignore_patterns(FRONTEND_DOCKERIGNORE)
    for rel_path in ("node_modules/react/index.js", "dist/index.html", ".vite/deps/x.js", ".env", ".env.local"):
        assert _is_docker_ignored(rel_path, patterns), rel_path
    for rel_path in ("package.json", "package-lock.json", "nginx.conf", "index.html", "src/main.tsx", ".env.example"):
        assert not _is_docker_ignored(rel_path, patterns), rel_path


def test_entrypoint_script_is_executable_and_valid_sh() -> None:
    assert os.access(BACKEND_ENTRYPOINT, os.X_OK), "docker-entrypoint.sh must be executable"
    text = BACKEND_ENTRYPOINT.read_text(encoding="utf-8")
    assert text.startswith("#!/bin/sh")
    assert 'exec "$@"' in text
    if shutil.which("sh"):
        subprocess.run(["sh", "-n", str(BACKEND_ENTRYPOINT)], check=True, timeout=10)


@pytest.mark.skipif(shutil.which("sh") is None, reason="POSIX sh is required")
@pytest.mark.parametrize(
    ("storage_mode", "use_tmp_db_dir", "stat_values", "expected"),
    [
        # docker-compose ./data bind mount owned by the host user -> run as that host UID/GID
        ("local", True, ("1001", "1002", "755"), "SETPRIV --reuid=1001 --regid=1002 --clear-groups -- echo started"),
        # Cloud Run snapshot mode: /tmp (root, 1777) -> unprivileged app user (10001)
        (
            "cloud_run_snapshot",
            False,
            ("0", "0", "1777"),
            "SETPRIV --reuid=10001 --regid=10001 --clear-groups -- echo started",
        ),
        # Root-owned non-shared directory (e.g. auto-created by Docker) -> keep root
        ("local", True, ("0", "0", "755"), "started"),
    ],
)
def test_entrypoint_drops_privileges_to_db_directory_owner(
    tmp_path: Path,
    storage_mode: str,
    use_tmp_db_dir: bool,
    stat_values: tuple[str, str, str],
    expected: str,
) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    _write_executable(fake_bin / "id", '#!/bin/sh\n[ "$1" = "-u" ] && echo 0\n')
    _write_executable(
        fake_bin / "stat",
        "#!/bin/sh\n"
        'case "$2" in\n'
        '  %u) echo "$FAKE_UID" ;;\n'
        '  %g) echo "$FAKE_GID" ;;\n'
        '  %a) echo "$FAKE_MODE" ;;\n'
        "esac\n",
    )
    _write_executable(fake_bin / "setpriv", '#!/bin/sh\necho "SETPRIV $*"\n')

    env = {k: v for k, v in os.environ.items() if k not in {"DB_PATH", "STORAGE_MODE"}}
    env.update(
        {
            "PATH": f"{fake_bin}{os.pathsep}{env.get('PATH', '')}",
            "STORAGE_MODE": storage_mode,
            "FAKE_UID": stat_values[0],
            "FAKE_GID": stat_values[1],
            "FAKE_MODE": stat_values[2],
        }
    )
    if use_tmp_db_dir:
        env["DB_PATH"] = str(tmp_path / "data" / "news_search.db")

    proc = subprocess.run(
        ["sh", str(BACKEND_ENTRYPOINT), "echo", "started"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    assert proc.stdout.strip() == expected
    if use_tmp_db_dir:
        assert (tmp_path / "data").is_dir()


@pytest.mark.skipif(shutil.which("sh") is None, reason="POSIX sh is required")
def test_entrypoint_runs_command_directly_when_not_root(tmp_path: Path) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    _write_executable(fake_bin / "id", "#!/bin/sh\necho 1001\n")
    _write_executable(fake_bin / "setpriv", '#!/bin/sh\necho "SETPRIV $*"\n')
    env = dict(os.environ, PATH=f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}")

    proc = subprocess.run(
        ["sh", str(BACKEND_ENTRYPOINT), "echo", "direct"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    assert proc.stdout.strip() == "direct"


# ---------------------------------------------------------------------------------------------
# backend/cloudbuild.yml
# ---------------------------------------------------------------------------------------------


# --- Cloud Build step emulation helpers ------------------------------------------------------
# Each step script is run with `bash -c` after Cloud Build substitution, with fake docker/gcloud/pip/ruff/pytest
# binaries on PATH that log every call (tool, working directory, arguments) and exit with FAKE_<TOOL>_EXIT.


def _cloudbuild_values(**overrides: str) -> dict[str, str]:
    """Substitution values: built-ins of a manual `gcloud builds submit` (empty SHORT_SHA) + declared defaults."""
    values = {"PROJECT_ID": TEST_PROJECT_ID, "BUILD_ID": "build-99", "SHORT_SHA": "", **EXPECTED_SUBSTITUTIONS}
    values.update(overrides)
    return values


def _cloudbuild_step_script(step_id: str, values: dict[str, str]) -> str:
    step = _cloudbuild_steps_by_id()[step_id]
    assert step["entrypoint"] == "bash" and step["args"][0] == "-c" and len(step["args"]) == 2, step_id
    return _apply_cloudbuild_substitutions(step["args"][1], values)


def _make_ci_workspace(tmp_path: Path, layout: str) -> Path:
    """Emulate /workspace for: project root submit (trigger), root submit missing root files, backend/ submit."""
    workspace = tmp_path / "workspace"
    if layout in {"project_root", "project_root_partial"}:
        backend = workspace / "backend"
        (backend / "app").mkdir(parents=True)
        (backend / "tests").mkdir()
        (backend / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")
        (backend / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
        (workspace / "frontend").mkdir()
        markers = CI_ROOT_MARKER_FILES if layout == "project_root" else CI_ROOT_MARKER_FILES[1:]
        for rel_path in markers:
            (workspace / rel_path).write_text("{}\n", encoding="utf-8")
    elif layout == "backend_dir":
        (workspace / "app").mkdir(parents=True)
        (workspace / "tests").mkdir()
        (workspace / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")
        (workspace / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    elif layout == "invalid":
        workspace.mkdir()
    else:  # pragma: no cover - test bug guard
        raise ValueError(layout)
    return workspace


def _fake_ci_env(tmp_path: Path, *, uid: str = "1000", **exit_codes: int) -> tuple[dict[str, str], Path]:
    """Fake CI tools on PATH. `id -u` reports `uid` (Cloud Build steps run as root: uid="0").

    The fake setpriv logs its options and then runs the wrapped command (everything after `--`).
    """
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir(exist_ok=True)
    calls_log = tmp_path / "calls.log"
    for tool in FAKE_CI_TOOLS:
        run_wrapped = 'while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do shift; done\nshift\nexec "$@"\n'
        _write_executable(
            fake_bin / tool,
            "#!/bin/sh\n"
            f"{{ printf '%s\\t%s' '{tool}' \"$PWD\"; for arg in \"$@\"; do printf '\\t%s' \"$arg\"; done; echo; }}"
            ' >> "$FAKE_CALLS_LOG"\n'
            f'code="${{FAKE_{tool.upper()}_EXIT:-0}}"\n'
            '[ "$code" = 0 ] || exit "$code"\n' + (run_wrapped if tool == "setpriv" else ""),
        )
    _write_executable(fake_bin / "id", '#!/bin/sh\n[ "$1" = "-u" ] && echo "$FAKE_ID_UID"\n')
    env = {k: v for k, v in os.environ.items() if not k.startswith("FAKE_")}
    env["PATH"] = f"{fake_bin}{os.pathsep}{env.get('PATH', '')}"
    env["FAKE_CALLS_LOG"] = str(calls_log)
    env["FAKE_ID_UID"] = uid
    for tool, code in exit_codes.items():
        env[f"FAKE_{tool.upper()}_EXIT"] = str(code)
    return env, calls_log


def _read_calls(calls_log: Path) -> list[tuple[str, Path, list[str]]]:
    if not calls_log.exists():
        return []
    calls = []
    for line in calls_log.read_text(encoding="utf-8").splitlines():
        tool, cwd, *args = line.split("\t")
        calls.append((tool, Path(cwd).resolve(), args))
    return calls


def _run_cloudbuild_step(
    step_id: str, workspace: Path, values: dict[str, str], env: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", "-c", _cloudbuild_step_script(step_id, values)],
        cwd=workspace,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )


def _run_cloudbuild_pipeline(workspace: Path, values: dict[str, str], env: dict[str, str]) -> dict[str, int]:
    """Run steps in declared order and stop at the first failure, like Cloud Build (no waitFor)."""
    results: dict[str, int] = {}
    for step in _load_yaml(CLOUDBUILD_YML)["steps"]:
        proc = _run_cloudbuild_step(step["id"], workspace, values, env)
        results[step["id"]] = proc.returncode
        if proc.returncode != 0:
            break
    return results


def _test_step_ruff_args() -> list[str]:
    script = _cloudbuild_steps_by_id()["Test"]["args"][1]
    lines = [line.strip() for line in script.splitlines() if line.strip().startswith("ruff check")]
    assert len(lines) == 1, "the Test step must run exactly one `ruff check` command"
    return lines[0].split()[1:]


requires_bash = pytest.mark.skipif(
    shutil.which("bash") is None, reason="bash is required (Cloud Build docker/gcloud steps use bash)"
)


# --- static structure -------------------------------------------------------------------------


def test_cloudbuild_substitutions_logging_and_images() -> None:
    config = _load_yaml(CLOUDBUILD_YML)
    assert config["substitutions"] == EXPECTED_SUBSTITUTIONS
    assert config["options"]["logging"] == "CLOUD_LOGGING_ONLY"
    # images: is a static list pushed after every step succeeds; a $SHORT_SHA entry would become an empty
    # tag ("image:") on manual submits, so only the always-valid :latest (same digest) is recorded there.
    assert config["images"] == [LATEST_IMAGE_URI]
    assert not any("SHORT_SHA" in image or "IMAGE_TAG" in image for image in config["images"])
    assert [step["id"] for step in config["steps"]] == CLOUDBUILD_STEP_IDS


def test_cloudbuild_test_gate_runs_before_push_and_deploy() -> None:
    steps = _load_yaml(CLOUDBUILD_YML)["steps"]
    order = [step["id"] for step in steps]
    assert order.index("Build") < order.index("Test") < order.index("Push") < order.index("Deploy")
    # waitFor would let Push/Deploy start in parallel with (and regardless of) the Test gate.
    assert not any("waitFor" in step for step in steps)
    for step in steps:
        assert step["entrypoint"] == "bash" and step["args"][0] == "-c", step["id"]
        assert step["args"][1].lstrip().startswith("set -euo pipefail"), f"{step['id']} must fail fast"


def test_cloudbuild_test_step_reuses_built_runtime_image() -> None:
    steps = _cloudbuild_steps_by_id()
    assert steps["Build"]["name"] == "gcr.io/cloud-builders/docker"
    assert steps["Push"]["name"] == "gcr.io/cloud-builders/docker"
    assert steps["Deploy"]["name"] == "gcr.io/cloud-builders/gcloud"
    # The Test step runs inside the image the Build step just built (local-only, per-build unique tag).
    assert steps["Test"]["name"] == CI_IMAGE
    assert f'-t "{CI_IMAGE}"' in steps["Build"]["args"][1]
    assert "/" not in CI_IMAGE.split(":")[0], "the CI tag must not carry a registry host (never pushed)"
    assert "dir" not in steps["Test"], "the Test step auto-detects the backend directory itself"

    # The runtime image already ships pytest/httpx/PyYAML, so the gate needs no dependency reinstall.
    requirements = BACKEND_REQUIREMENTS.read_text(encoding="utf-8").lower()
    for package in ("pytest", "httpx", "pyyaml"):
        assert re.search(rf"^{package}\b", requirements, re.MULTILINE), package
    # ruff is CI-only: installed (version pinned) in the Test step, never baked into the runtime image.
    assert not re.search(r"^ruff\b", requirements, re.MULTILINE)
    assert re.fullmatch(r"\d+\.\d+\.\d+", EXPECTED_SUBSTITUTIONS["_RUFF_VERSION"])
    assert '"ruff==$_RUFF_VERSION"' in steps["Test"]["args"][1]


def test_cloudbuild_test_step_ruff_command_matches_repo_ruff_config() -> None:
    ruff_config = tomllib.loads(RUFF_TOML.read_text(encoding="utf-8"))
    args = _test_step_ruff_args()
    assert args[-1] == ".", "ruff must check the auto-detected backend directory"

    def option(name: str) -> str:
        return args[args.index(name) + 1]

    # Explicit flags keep `cd backend && gcloud builds submit` (no ruff.toml uploaded) identical to root submits.
    assert option("--line-length") == str(ruff_config["line-length"])
    assert option("--target-version") == ruff_config["target-version"]
    assert set(option("--select").split(",")) == set(ruff_config["lint"]["select"])
    # Only E501 (pre-existing long lines) is waived; syntax/import/unused-name checks stay enforced.
    assert option("--ignore") == "E501"
    # The import-order settings that change results are passed too (a backend-only submit has no ruff.toml).
    length_sort = ruff_config["lint"]["isort"].get("length-sort", False)
    assert ("--config" in args and option("--config") == "lint.isort.length-sort=true") == length_sort
    assert "--no-cache" in args, "ruff must not write .ruff_cache into /workspace"
    assert not {"--fix", "--exit-zero", "--unsafe-fixes"} & set(args)


@pytest.mark.parametrize("path", [CLOUDBUILD_YML, FRONTEND_CLOUDBUILD_YML], ids=["backend", "frontend"])
def test_cloudbuild_references_only_declared_substitutions(path: Path) -> None:
    """Unescaped $VARs must be built-ins or declared; every declared substitution must be used."""
    config = _load_yaml(path)
    referenced: set[str] = set()
    for text in _iter_strings(config):
        unescaped = text.replace("$$", "")
        referenced.update(re.findall(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?", unescaped))

    user_refs = {name for name in referenced if name.startswith("_")}
    builtin_refs = referenced - user_refs
    unknown_refs = builtin_refs - CLOUD_BUILD_BUILTINS
    assert not unknown_refs, f"Unescaped shell variables (use $$VAR) found: {unknown_refs}"
    assert user_refs == set(config["substitutions"]), "Declared and referenced substitutions differ"


# --- Build step: context auto-detection and immutable tag --------------------------------------


@requires_bash
@pytest.mark.parametrize("layout", ["project_root", "backend_dir", "invalid"])
def test_cloudbuild_build_step_autodetects_context(tmp_path: Path, layout: str) -> None:
    workspace = _make_ci_workspace(tmp_path, layout)
    env, calls_log = _fake_ci_env(tmp_path)

    proc = _run_cloudbuild_step("Build", workspace, _cloudbuild_values(SHORT_SHA="abc1234"), env)
    if layout == "invalid":
        assert proc.returncode != 0
        assert _read_calls(calls_log) == []
        assert not (workspace / IMAGE_TAG_FILE).exists()
        return

    assert proc.returncode == 0, proc.stderr
    expected_context = "backend" if layout == "project_root" else "."
    assert _read_calls(calls_log) == [
        (
            "docker",
            workspace.resolve(),
            [
                "build",
                "-t",
                f"{EXPANDED_IMAGE_REPO}:abc1234",
                "-t",
                f"{EXPANDED_IMAGE_REPO}:latest",
                "-t",
                "tech-news-search-api:ci-build-99",
                expected_context,
            ],
        )
    ]
    assert (workspace / IMAGE_TAG_FILE).read_text(encoding="utf-8") == "abc1234\n"


@requires_bash
@pytest.mark.parametrize(
    ("image_tag", "short_sha", "build_id", "expected"),
    [
        ("", "abc1234", "build-99", "abc1234"),  # GitHub trigger build
        ("", "", "build-99", "manual-build-99"),  # manual `gcloud builds submit` (SHORT_SHA is empty)
        ("v1.2.3", "abc1234", "build-99", "v1.2.3"),  # explicit --substitutions=_IMAGE_TAG=...
        ("deadbee", "", "0f8e7c1a-1b2c-4d5e-8f90-123456789abc", "deadbee"),
        ("", "", "0f8e7c1a-1b2c-4d5e-8f90-123456789abc", "manual-0f8e7c1a-1b2c-4d5e-8f90-123456789abc"),
    ],
    ids=["trigger", "manual", "override", "override-manual", "manual-uuid"],
)
def test_cloudbuild_build_step_resolves_immutable_tag(
    tmp_path: Path, image_tag: str, short_sha: str, build_id: str, expected: str
) -> None:
    workspace = _make_ci_workspace(tmp_path, "project_root")
    env, calls_log = _fake_ci_env(tmp_path)
    values = _cloudbuild_values(_IMAGE_TAG=image_tag, SHORT_SHA=short_sha, BUILD_ID=build_id)

    proc = _run_cloudbuild_step("Build", workspace, values, env)
    assert proc.returncode == 0, proc.stderr
    assert (workspace / IMAGE_TAG_FILE).read_text(encoding="utf-8") == f"{expected}\n"
    ((_, _, args),) = _read_calls(calls_log)
    assert args[1:5] == ["-t", f"{EXPANDED_IMAGE_REPO}:{expected}", "-t", f"{EXPANDED_IMAGE_REPO}:latest"]
    assert args[5:7] == ["-t", f"tech-news-search-api:ci-{build_id}"]


@requires_bash
@pytest.mark.parametrize(
    ("image_tag", "short_sha", "build_id"),
    [
        ("latest", "abc1234", "build-99"),  # mutable tag must never be used as the deploy tag
        ("bad/tag", "", "build-99"),
        ("-leading-dash", "", "build-99"),
        ("x" * 129, "", "build-99"),
        ("", "", ""),  # nothing to derive a tag from -> refuse instead of building "image:"
    ],
    ids=["latest", "slash", "leading-dash", "too-long", "empty"],
)
def test_cloudbuild_build_step_rejects_invalid_or_mutable_tag(
    tmp_path: Path, image_tag: str, short_sha: str, build_id: str
) -> None:
    workspace = _make_ci_workspace(tmp_path, "project_root")
    env, calls_log = _fake_ci_env(tmp_path)
    values = _cloudbuild_values(_IMAGE_TAG=image_tag, SHORT_SHA=short_sha, BUILD_ID=build_id)

    proc = _run_cloudbuild_step("Build", workspace, values, env)
    assert proc.returncode != 0
    assert _read_calls(calls_log) == []
    assert not (workspace / IMAGE_TAG_FILE).exists()


# --- Test step: ruff + pytest gate -------------------------------------------------------------


@requires_bash
@pytest.mark.parametrize(
    ("layout", "backend_subdir", "runs_deployment_config_tests"),
    [
        ("project_root", "backend", True),  # trigger / `gcloud builds submit --config=backend/cloudbuild.yml .`
        ("project_root_partial", "backend", False),  # root submit whose upload lacks a root file
        ("backend_dir", "", False),  # `cd backend && gcloud builds submit --config=cloudbuild.yml .`
    ],
)
def test_cloudbuild_test_step_runs_ruff_then_pytest_per_layout(
    tmp_path: Path, layout: str, backend_subdir: str, runs_deployment_config_tests: bool
) -> None:
    workspace = _make_ci_workspace(tmp_path, layout)
    env, calls_log = _fake_ci_env(tmp_path)

    proc = _run_cloudbuild_step("Test", workspace, _cloudbuild_values(), env)
    assert proc.returncode == 0, proc.stderr

    calls = _read_calls(calls_log)
    assert [tool for tool, _, _ in calls] == ["pip", "ruff", "pytest"]
    (_, _, pip_args), (_, ruff_cwd, ruff_args), (_, pytest_cwd, pytest_args) = calls
    assert pip_args[0] == "install" and "ruff==0.11.11" in pip_args

    backend_dir = (workspace / backend_subdir).resolve()
    assert ruff_cwd == backend_dir and pytest_cwd == backend_dir
    assert ruff_args == _test_step_ruff_args()
    assert "-p" in pytest_args and "no:cacheprovider" in pytest_args
    if runs_deployment_config_tests:
        assert DEPLOYMENT_CONFIG_TEST_IGNORE not in pytest_args
        assert "test_deployment_configs.py" not in proc.stderr
    else:
        assert pytest_args.count(DEPLOYMENT_CONFIG_TEST_IGNORE) == 1
        assert "test_deployment_configs.py" in proc.stderr, "skipping the config tests must be logged"


@requires_bash
@pytest.mark.parametrize("uid", ["0", "1000"], ids=["root-cloud-build", "non-root"])
def test_cloudbuild_test_step_runs_pytest_as_runtime_user(tmp_path: Path, uid: str) -> None:
    """pytest runs as the production non-root user: root SQLite fchowns the WAL on open (ctime changes)."""
    workspace = _make_ci_workspace(tmp_path, "project_root")
    env, calls_log = _fake_ci_env(tmp_path, uid=uid)

    proc = _run_cloudbuild_step("Test", workspace, _cloudbuild_values(), env)
    assert proc.returncode == 0, proc.stderr

    calls = _read_calls(calls_log)
    tools = [tool for tool, _, _ in calls]
    if uid == "0":
        assert tools == ["pip", "ruff", "setpriv", "pytest"], "pip/ruff run as root, pytest as the runtime user"
        setpriv_args, pytest_args = calls[2][2], calls[3][2]
        assert setpriv_args[: setpriv_args.index("--") + 1] == [
            f"--reuid={RUNTIME_UID}",
            f"--regid={RUNTIME_UID}",
            "--clear-groups",
            "--",
        ]
        assert setpriv_args[setpriv_args.index("--") + 1 :] == ["pytest", *pytest_args]
    else:
        assert tools == ["pip", "ruff", "pytest"]

    # Same UID/GID as the container runtime user the entrypoint drops to.
    entrypoint = BACKEND_ENTRYPOINT.read_text(encoding="utf-8")
    assert f"APP_UID={RUNTIME_UID}" in entrypoint and f"APP_GID={RUNTIME_UID}" in entrypoint
    runs = " ".join(_instruction_args(_dockerfile_instructions(BACKEND_DOCKERFILE), "RUN"))
    assert f"--uid {RUNTIME_UID}" in runs and f"--gid {RUNTIME_UID}" in runs


@requires_bash
@pytest.mark.parametrize("uid", ["0", "1000"], ids=["root-cloud-build", "non-root"])
def test_cloudbuild_test_step_requires_sqlite_dbpage_in_pytest_env(tmp_path: Path, uid: str) -> None:
    """I5-4: pytest (also behind setpriv) sees REQUIRE_SQLITE_DBPAGE=1, so dbpage tests fail instead of skip."""
    script = _cloudbuild_steps_by_id()["Test"]["args"][1]
    assert "export REQUIRE_SQLITE_DBPAGE=1" in script

    workspace = _make_ci_workspace(tmp_path, "project_root")
    env, calls_log = _fake_ci_env(tmp_path, uid=uid)
    env.pop("REQUIRE_SQLITE_DBPAGE", None)  # the value must come from the step script, not the caller
    seen_env = tmp_path / "pytest_env.txt"
    _write_executable(
        tmp_path / "bin" / "pytest",
        f'#!/bin/sh\nprintf "%s" "${{REQUIRE_SQLITE_DBPAGE-unset}}" > "{seen_env}"\n',
    )

    proc = _run_cloudbuild_step("Test", workspace, _cloudbuild_values(), env)
    assert proc.returncode == 0, proc.stderr
    assert seen_env.read_text(encoding="utf-8") == "1"
    tools = [tool for tool, _, _ in _read_calls(calls_log)]
    assert tools == (["pip", "ruff", "setpriv"] if uid == "0" else ["pip", "ruff"])


@requires_bash
@pytest.mark.parametrize(
    ("failing_tool", "expected_tools"),
    [
        ("pip", ["pip"]),
        ("ruff", ["pip", "ruff"]),  # lint failure stops before pytest
        ("pytest", ["pip", "ruff", "pytest"]),
    ],
)
@pytest.mark.parametrize("layout", ["project_root", "backend_dir"])
def test_cloudbuild_test_step_fails_fast_when_ruff_or_pytest_fails(
    tmp_path: Path, layout: str, failing_tool: str, expected_tools: list[str]
) -> None:
    workspace = _make_ci_workspace(tmp_path, layout)
    env, calls_log = _fake_ci_env(tmp_path, **{failing_tool: 1})

    proc = _run_cloudbuild_step("Test", workspace, _cloudbuild_values(), env)
    assert proc.returncode != 0
    assert [tool for tool, _, _ in _read_calls(calls_log)] == expected_tools


@requires_bash
def test_cloudbuild_test_step_fails_without_test_sources(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    (workspace / "backend" / "app").mkdir(parents=True)
    (workspace / "backend" / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")
    env, calls_log = _fake_ci_env(tmp_path)

    proc = _run_cloudbuild_step("Test", workspace, _cloudbuild_values(), env)
    assert proc.returncode != 0, "a build without test sources must not reach Push/Deploy"
    assert _read_calls(calls_log) == []


# --- Push / Deploy: dual tags pushed, immutable tag deployed ------------------------------------


@requires_bash
@pytest.mark.parametrize(
    ("short_sha", "build_id", "expected_tag"),
    [("abc1234", "0f8e7c1a-uuid", "abc1234"), ("", "build-99", "manual-build-99")],
    ids=["trigger", "manual-submit"],
)
@pytest.mark.parametrize("layout", ["project_root", "backend_dir"])
def test_cloudbuild_pipeline_pushes_both_tags_and_deploys_immutable_tag(
    tmp_path: Path, layout: str, short_sha: str, build_id: str, expected_tag: str
) -> None:
    workspace = _make_ci_workspace(tmp_path, layout)
    env, calls_log = _fake_ci_env(tmp_path, uid="0")  # Cloud Build steps run as root
    values = _cloudbuild_values(SHORT_SHA=short_sha, BUILD_ID=build_id)

    assert _run_cloudbuild_pipeline(workspace, values, env) == dict.fromkeys(CLOUDBUILD_STEP_IDS, 0)

    calls = [call for call in _read_calls(calls_log) if call[0] != "setpriv"]
    assert [tool for tool, _, _ in calls] == ["docker", "pip", "ruff", "pytest", "docker", "docker", "gcloud"]
    immutable = f"{EXPANDED_IMAGE_REPO}:{expected_tag}"
    latest = f"{EXPANDED_IMAGE_REPO}:latest"

    build_args = calls[0][2]
    ci_image = _apply_cloudbuild_substitutions(_cloudbuild_steps_by_id()["Test"]["name"], values)
    assert build_args[:7] == ["build", "-t", immutable, "-t", latest, "-t", ci_image]
    assert ci_image == f"tech-news-search-api:ci-{build_id}", "Test must run the image built in this build"

    # Immutable tag first, then move :latest.
    assert [calls[4][2], calls[5][2]] == [["push", immutable], ["push", latest]]
    images = [_apply_cloudbuild_substitutions(image, values) for image in _load_yaml(CLOUDBUILD_YML)["images"]]
    assert images == [latest]

    deploy_args = calls[6][2]
    assert deploy_args[:3] == ["run", "deploy", "tech-news-search-api"]
    image_args = [arg for arg in deploy_args if arg.startswith("--image=")]
    assert image_args == [f"--image={immutable}"], "Cloud Run must deploy the immutable tag, never :latest"
    assert not any(arg.endswith(":latest") for arg in deploy_args)


@requires_bash
@pytest.mark.parametrize("failing_tool", ["ruff", "pytest"])
def test_cloudbuild_gate_failure_blocks_push_and_deploy(tmp_path: Path, failing_tool: str) -> None:
    workspace = _make_ci_workspace(tmp_path, "project_root")
    env, calls_log = _fake_ci_env(tmp_path, uid="0", **{failing_tool: 1})

    results = _run_cloudbuild_pipeline(workspace, _cloudbuild_values(SHORT_SHA="abc1234"), env)
    assert results["Build"] == 0 and results["Test"] != 0
    assert "Push" not in results and "Deploy" not in results

    calls = _read_calls(calls_log)
    assert not any(tool == "docker" and args[0] == "push" for tool, _, args in calls)
    assert not any(tool == "gcloud" for tool, _, _ in calls)


@requires_bash
@pytest.mark.parametrize("tag_file_content", [None, "", "\n"], ids=["missing", "empty", "blank-line"])
@pytest.mark.parametrize("step_id", ["Push", "Deploy"])
def test_cloudbuild_push_and_deploy_fail_without_tag_file(
    tmp_path: Path, step_id: str, tag_file_content: str | None
) -> None:
    workspace = _make_ci_workspace(tmp_path, "project_root")
    if tag_file_content is not None:
        (workspace / IMAGE_TAG_FILE).write_text(tag_file_content, encoding="utf-8")
    env, calls_log = _fake_ci_env(tmp_path)

    proc = _run_cloudbuild_step(step_id, workspace, _cloudbuild_values(SHORT_SHA="abc1234"), env)
    assert proc.returncode != 0
    assert _read_calls(calls_log) == [], "nothing may be pushed/deployed with an empty image tag"


@requires_bash
def test_cloudbuild_cloud_run_deploy_options(tmp_path: Path) -> None:
    workspace = _make_ci_workspace(tmp_path, "project_root")
    (workspace / IMAGE_TAG_FILE).write_text("abc1234\n", encoding="utf-8")
    env, calls_log = _fake_ci_env(tmp_path)

    proc = _run_cloudbuild_step("Deploy", workspace, _cloudbuild_values(SHORT_SHA="abc1234"), env)
    assert proc.returncode == 0, proc.stderr
    ((tool, _, args),) = _read_calls(calls_log)
    assert tool == "gcloud"
    assert args[:3] == ["run", "deploy", "tech-news-search-api"]
    for flag in (
        f"--image={EXPANDED_IMAGE_REPO}:abc1234",
        "--region=asia-northeast3",
        "--platform=managed",
        f"--service-account=sa-pvt-pjt-cloudrun-tnsearch@{TEST_PROJECT_ID}.iam.gserviceaccount.com",
        "--port=8080",
        "--min-instances=0",
        "--max-instances=1",
        "--cpu-boost",
        "--memory=4Gi",
        "--timeout=600",
    ):
        assert flag in args, f"missing Cloud Run option {flag}"

    # The build SA only has roles/run.developer (no run.services.setIamPolicy): the public invoker
    # binding is a one-time manual step, so the pipeline must not try to change the IAM policy.
    assert not any(arg.startswith(("--allow-unauthenticated", "--no-allow-unauthenticated")) for arg in args)

    # --set-env-vars would wipe GEMINI_API_KEY / SYNC_API_TOKEN / APP_ACCESS_TOKEN registered on the service.
    assert not any(arg.startswith(("--set-env-vars", "--env-vars-file", "--clear-env-vars")) for arg in args)
    env_args = [arg for arg in args if arg.startswith("--update-env-vars=")]
    assert len(env_args) == 1
    pairs = dict(item.split("=", 1) for item in env_args[0].split("=", 1)[1].split(","))
    assert pairs == {
        "STORAGE_MODE": "cloud_run_snapshot",
        "GCS_BUCKET_NAME": "gcs-private-pjt-data",
        "GCS_NEWS_DATA_PREFIX": "news_data",
        "GCS_SNAPSHOT_BLOB": "search_db/news_search.db.zst",
    }
    assert set(pairs) <= _config_env_keys(), "Cloud Run env vars must be read by backend/app/config.py"
    # The GCS values come from the substitutions (overridable with --substitutions), not hard-coded.
    deploy_script = _cloudbuild_steps_by_id()["Deploy"]["args"][1]
    for key in ("GCS_BUCKET_NAME", "GCS_NEWS_DATA_PREFIX", "GCS_SNAPSHOT_BLOB"):
        assert f"{key}=$_{key}" in deploy_script


# ---------------------------------------------------------------------------------------------
# frontend/cloudbuild.yml
# ---------------------------------------------------------------------------------------------


def test_frontend_cloudbuild_installs_tests_and_builds_before_deploy() -> None:
    config = _load_yaml(FRONTEND_CLOUDBUILD_YML)
    assert [step["id"] for step in config["steps"]] == ["Install", "Test", "Build", "Deploy"]
    assert config["options"]["logging"] == "CLOUD_LOGGING_ONLY"
    assert "images" not in config, "Hosting deploys push nothing to Artifact Registry"

    steps = _cloudbuild_steps_by_id(FRONTEND_CLOUDBUILD_YML)
    container_build_image = _instruction_args(_dockerfile_instructions(FRONTEND_DOCKERFILE), "FROM")[0].split()[0]
    for step_id in ("Install", "Test", "Build"):
        step = steps[step_id]
        assert step["name"] == container_build_image, "CI must use the same Node toolchain as frontend/Dockerfile"
        assert step["dir"] == "frontend"
        assert step["entrypoint"] == "npm"
    assert steps["Install"]["args"] == ["ci", "--no-audit", "--no-fund"]
    assert steps["Test"]["args"] == ["test"]
    assert steps["Build"]["args"] == ["run", "build"]


def test_frontend_npm_scripts_are_ci_safe_and_node_image_satisfies_engines() -> None:
    package = json.loads(FRONTEND_PACKAGE_JSON.read_text(encoding="utf-8"))
    assert package["scripts"]["test"] == "vitest run", "watch mode would hang the Cloud Build Test step"
    assert package["scripts"]["build"] == "tsc --noEmit && vite build"

    engines = re.fullmatch(r">=(\d+)\.\d+\.\d+", package["engines"]["node"])
    assert engines, "engines.node must be a >=MAJOR.MINOR.PATCH range"
    node_image = _cloudbuild_steps_by_id(FRONTEND_CLOUDBUILD_YML)["Build"]["name"]
    image_major = re.fullmatch(r"node:(\d+)(?:-alpine)?", node_image)
    assert image_major and image_major.group(1) == engines.group(1)


def test_frontend_cloudbuild_build_output_feeds_firebase_hosting() -> None:
    config = _load_yaml(FRONTEND_CLOUDBUILD_YML)
    build = _cloudbuild_steps_by_id(FRONTEND_CLOUDBUILD_YML)["Build"]
    hosting = json.loads(FIREBASE_JSON.read_text(encoding="utf-8"))["hosting"]
    assert f"{build['dir']}/dist" == hosting["public"]

    # Empty by default: the bundle calls relative /api/v1 and relies on the /api/** -> Cloud Run rewrite.
    assert build["env"] == ["VITE_API_BASE_URL=$_VITE_API_BASE_URL"]
    assert config["substitutions"]["_VITE_API_BASE_URL"] == ""


def test_frontend_cloudbuild_deploys_hosting_with_pinned_cli_and_build_sa_credentials() -> None:
    config = _load_yaml(FRONTEND_CLOUDBUILD_YML)
    deploy = _cloudbuild_steps_by_id(FRONTEND_CLOUDBUILD_YML)["Deploy"]
    assert deploy["name"] == f"{FIREBASE_CLI_IMAGE}:$_FIREBASE_CLI_VERSION"
    assert "entrypoint" not in deploy, "the firebase builder image's entrypoint is the firebase CLI"
    assert "dir" not in deploy, "firebase.json lives at the repository root"
    assert deploy["args"] == ["deploy", "--only=hosting", "--project=$PROJECT_ID", "--non-interactive"]
    assert re.fullmatch(r"\d+\.\d+\.\d+", config["substitutions"]["_FIREBASE_CLI_VERSION"])

    # The build service account authenticates through ADC: no CI token, key file or secret wiring.
    values = list(_iter_strings(config))
    for forbidden in ("FIREBASE_TOKEN", "--token", "GOOGLE_APPLICATION_CREDENTIALS"):
        assert not any(forbidden in value for value in values), forbidden
    assert "availableSecrets" not in config
    assert not any("secretEnv" in step for step in config["steps"])


# ---------------------------------------------------------------------------------------------
# firebase.json
# ---------------------------------------------------------------------------------------------


def test_firebase_hosting_public_dir_matches_vite_build_output() -> None:
    hosting = json.loads(FIREBASE_JSON.read_text(encoding="utf-8"))["hosting"]
    assert hosting["public"] == "frontend/dist"
    assert hosting["ignore"] == ["firebase.json", "**/.*", "**/node_modules/**"]
    assert re.search(r"outDir:\s*'dist'", VITE_CONFIG.read_text(encoding="utf-8"))


def test_firebase_rewrites_api_to_cloud_run_before_spa_fallback() -> None:
    rewrites = json.loads(FIREBASE_JSON.read_text(encoding="utf-8"))["hosting"]["rewrites"]
    sources = [rule["source"] for rule in rewrites]
    assert sources.index("/api/**") < sources.index("**"), "/api/** must be matched before the SPA fallback"

    api_rule = rewrites[sources.index("/api/**")]
    substitutions = _load_yaml(CLOUDBUILD_YML)["substitutions"]
    assert api_rule["run"] == {
        "serviceId": substitutions["_CLOUD_RUN_SERVICE_NAME"],
        "region": substitutions["_CLOUD_RUN_REGION"],
    }
    assert api_rule["run"] == {"serviceId": "tech-news-search-api", "region": "asia-northeast3"}
    assert rewrites[sources.index("**")] == {"source": "**", "destination": "/index.html"}
    assert sources[-1] == "**"


def test_firebase_cache_headers_match_nginx() -> None:
    # Hosting matches header rules against the original request path (before rewrites), so a rule for
    # "/index.html" alone misses "/" and SPA routes, which then get the default 1-hour browser cache.
    # Use two complementary rules that never overlap (the docs do not define which of two matching
    # rules wins) and leave /api/** to the backend's own headers (e.g. SSE Cache-Control: no-cache).
    headers = json.loads(FIREBASE_JSON.read_text(encoding="utf-8"))["hosting"]["headers"]
    assert [rule["source"] for rule in headers] == ["/assets/**", SPA_NO_CACHE_SOURCE]

    nginx = NGINX_CONF.read_text(encoding="utf-8")
    assets_value = _firebase_header("/assets/**", "Cache-Control")
    spa_value = _firebase_header(SPA_NO_CACHE_SOURCE, "Cache-Control")
    assert assets_value == "public, max-age=31536000, immutable"
    assert spa_value == "no-cache, no-store, must-revalidate"
    assert _nginx_cache_control(_nginx_location_block(nginx, "/assets/")) == assets_value
    # nginx serves "/" and SPA routes through an internal redirect to /index.html, so this block covers them.
    assert _nginx_cache_control(_nginx_location_block(nginx, "= /index.html")) == spa_value


# ---------------------------------------------------------------------------------------------
# docker-compose.yml
# ---------------------------------------------------------------------------------------------


def test_compose_backend_service() -> None:
    backend = _load_yaml(COMPOSE_YML)["services"]["backend"]
    assert backend["build"]["context"] == "./backend"
    assert backend["ports"] == ["${API_PORT:-8080}:8080"]
    assert "./data:/app/data" in backend["volumes"]

    env = backend["environment"]
    assert env["STORAGE_MODE"] == "${STORAGE_MODE:-local}"
    assert env["DB_PATH"] == "/app/data/news_search.db"
    for key in COMPOSE_PASSTHROUGH_KEYS:
        assert key in env, f"{key} must be passed through to the backend container"
        assert env[key] is None or str(env[key]).startswith("${"), f"{key} must not hard-code a value"

    health_cmd = " ".join(backend["healthcheck"]["test"])
    assert "/api/v1/health" in health_cmd and "127.0.0.1:8080" in health_cmd


def test_compose_backend_starts_without_host_collector_dirs() -> None:
    """Only repository-relative bind mounts may be active so `docker compose up` works on any host."""
    backend = _load_yaml(COMPOSE_YML)["services"]["backend"]
    for volume in backend["volumes"]:
        source = volume.split(":", 1)[0]
        assert source.startswith("./"), f"active bind mount {source} depends on host-specific paths"
    env = backend["environment"]
    for key in ("MCP_LOCAL_DATA_DIR", "TELEGRAM_LOCAL_DATA_DIR"):
        assert str(env[key]).startswith("/mnt/"), f"{key} must point at an in-container mount path"
    for service in _load_yaml(COMPOSE_YML)["services"].values():
        assert "container_name" not in service, "fixed container names break `docker compose -p` isolation"


def test_compose_frontend_service_proxies_to_backend() -> None:
    services = _load_yaml(COMPOSE_YML)["services"]
    frontend = services["frontend"]
    assert frontend["build"]["context"] == "./frontend"
    assert frontend["ports"] == ["${WEB_PORT:-5173}:80"]
    assert frontend["environment"]["API_UPSTREAM"] == "http://backend:8080"
    assert frontend["depends_on"] == {"backend": {"condition": "service_healthy"}}
    assert "backend" in services


# ---------------------------------------------------------------------------------------------
# frontend/Dockerfile · nginx.conf
# ---------------------------------------------------------------------------------------------


def test_frontend_dockerfile_builds_spa_and_serves_with_nginx_template() -> None:
    instructions = _dockerfile_instructions(FRONTEND_DOCKERFILE)
    froms = _instruction_args(instructions, "FROM")
    assert len(froms) == 2
    assert froms[0].startswith("node:22") and froms[0].endswith("AS build")
    assert froms[1].startswith("nginx:")

    assert any("npm ci" in args for args in _instruction_args(instructions, "RUN"))
    assert any("npm run build" in args for args in _instruction_args(instructions, "RUN"))
    copies = _instruction_args(instructions, "COPY")
    assert "nginx.conf /etc/nginx/templates/default.conf.template" in copies
    assert "--from=build /app/dist /usr/share/nginx/html" in copies
    assert "API_UPSTREAM=http://backend:8080" in " ".join(_instruction_args(instructions, "ENV"))
    assert _instruction_args(instructions, "EXPOSE") == ["80"]


def test_nginx_conf_spa_fallback_and_api_sse_proxy() -> None:
    nginx = NGINX_CONF.read_text(encoding="utf-8")
    assert re.search(r"listen\s+80;", nginx)
    # Only ${API_UPSTREAM} may be rendered by the nginx image's envsubst template step.
    assert set(re.findall(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", nginx)) == {"API_UPSTREAM"}

    api_block = _nginx_location_block(nginx, "/api/")
    assert re.search(r"proxy_pass\s+\$\{API_UPSTREAM\};", api_block)
    assert re.search(r"proxy_http_version\s+1\.1;", api_block)
    assert re.search(r"proxy_buffering\s+off;", api_block), "SSE (RAG streaming) requires proxy_buffering off"
    read_timeout = re.search(r"proxy_read_timeout\s+(\d+)s;", api_block)
    assert read_timeout and int(read_timeout.group(1)) >= 600

    assert re.search(r"try_files\s+\$uri\s+\$uri/\s+/index\.html;", _nginx_location_block(nginx, "/"))


# ---------------------------------------------------------------------------------------------
# .env.example
# ---------------------------------------------------------------------------------------------


def test_env_example_documents_every_config_and_compose_variable() -> None:
    _, documented = _parse_env_example()
    config_keys = _config_env_keys()
    assert {"STORAGE_MODE", "DB_PATH", "GEMINI_API_KEY", "GCS_SNAPSHOT_BLOB"} <= config_keys
    missing_config = sorted(config_keys - documented)
    assert not missing_config, f".env.example is missing config.py variables: {missing_config}"

    compose = _load_yaml(COMPOSE_YML)
    compose_keys = set(compose["services"]["backend"]["environment"]) | {"API_PORT", "WEB_PORT"}
    missing_compose = sorted(compose_keys - documented)
    assert not missing_compose, f".env.example is missing docker-compose variables: {missing_compose}"


def test_env_example_active_values_match_runtime_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in _config_env_keys():
        monkeypatch.delenv(key, raising=False)
    defaults = get_settings()
    expected = {
        "STORAGE_MODE": defaults.storage_mode,
        "API_HOST": defaults.api_host,
        "API_PORT": str(defaults.api_port),
        "CORS_ORIGINS": ",".join(defaults.cors_origins),
        "APP_ACCESS_TOKEN": "",
        "SYNC_API_TOKEN": "",
        "GCS_BUCKET_NAME": defaults.gcs_bucket_name,
        "GCS_NEWS_DATA_PREFIX": defaults.gcs_news_data_prefix,
        "GCS_SNAPSHOT_BLOB": defaults.gcs_snapshot_blob,
        "GEMINI_API_KEY": "",
        "GEMINI_EMBEDDING_MODEL": defaults.gemini_embedding_model,
        "GEMINI_EMBEDDING_DIM": str(defaults.gemini_embedding_dim),
        "GEMINI_RAG_MODEL": defaults.gemini_rag_model,
        "GEMINI_RAG_MAX_OUTPUT_TOKENS": str(defaults.gemini_rag_max_output_tokens),
        "GEMINI_RAG_THINKING_LEVEL": defaults.gemini_rag_thinking_level or "",
        "WEB_PORT": "5173",
    }
    active, _ = _parse_env_example()
    unexpected = sorted(set(active) - set(expected))
    assert not unexpected, f"Unreviewed active assignments in .env.example: {unexpected}"
    for key, value in active.items():
        assert value == expected[key], f".env.example {key}={value!r} differs from runtime default {expected[key]!r}"

    # Secrets must never be committed with real values.
    for secret_key in ("GEMINI_API_KEY", "APP_ACCESS_TOKEN", "SYNC_API_TOKEN"):
        assert active.get(secret_key, "") == ""


def test_env_example_ports_match_compose_defaults() -> None:
    active, _ = _parse_env_example()
    services = _load_yaml(COMPOSE_YML)["services"]
    assert services["backend"]["ports"] == [f"${{API_PORT:-{active['API_PORT']}}}:8080"]
    assert services["frontend"]["ports"] == [f"${{WEB_PORT:-{active['WEB_PORT']}}}:80"]
