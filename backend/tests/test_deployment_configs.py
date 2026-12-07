"""Consistency tests for container, Cloud Build, Firebase Hosting, Compose, and .env deployment configs."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path, PurePosixPath
from typing import Any, Iterator

import pytest
import yaml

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

IMAGE_URI = "asia-northeast3-docker.pkg.dev/$PROJECT_ID/$_REPO_NAME/$_IMAGE_NAME:latest"
EXPECTED_SUBSTITUTIONS = {
    "_REPO_NAME": "gar-pvt-pjt-repository",
    "_IMAGE_NAME": "tech-news-search-api",
    "_CLOUD_RUN_SERVICE_NAME": "tech-news-search-api",
    "_CLOUD_RUN_REGION": "asia-northeast3",
    "_CLOUD_RUN_SERVICE_ACCOUNT": "sa-pvt-pjt-cloudrun-tnsearch",
    "_GCS_BUCKET_NAME": "gcs-private-pjt-data",
    "_GCS_NEWS_DATA_PREFIX": "news_data",
    "_GCS_SNAPSHOT_BLOB": "search_db/news_search.db.zst",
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
    assert _instruction_args(instructions, "FROM") == ["python:3.12-slim"]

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


def test_cloudbuild_substitutions_logging_and_images() -> None:
    config = _load_yaml(CLOUDBUILD_YML)
    assert config["substitutions"] == EXPECTED_SUBSTITUTIONS
    assert config["options"]["logging"] == "CLOUD_LOGGING_ONLY"
    assert config["images"] == [IMAGE_URI]
    assert [step["id"] for step in config["steps"]] == ["Build", "Push", "Deploy"]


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


def test_cloudbuild_push_and_deploy_use_artifact_registry_image() -> None:
    steps = _cloudbuild_steps_by_id()
    assert steps["Build"]["name"] == "gcr.io/cloud-builders/docker"
    assert steps["Push"]["name"] == "gcr.io/cloud-builders/docker"
    assert f"docker push {IMAGE_URI}" in steps["Push"]["args"][-1]
    assert steps["Deploy"]["name"] == "gcr.io/cloud-builders/gcloud"
    assert steps["Deploy"]["entrypoint"] == "gcloud"
    assert f"--image={IMAGE_URI}" in steps["Deploy"]["args"]


def test_cloudbuild_cloud_run_deploy_options() -> None:
    args = _cloudbuild_steps_by_id()["Deploy"]["args"]
    assert args[:3] == ["run", "deploy", "$_CLOUD_RUN_SERVICE_NAME"]
    for flag in (
        "--region=$_CLOUD_RUN_REGION",
        "--platform=managed",
        "--service-account=$_CLOUD_RUN_SERVICE_ACCOUNT@$PROJECT_ID.iam.gserviceaccount.com",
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
        "GCS_BUCKET_NAME": "$_GCS_BUCKET_NAME",
        "GCS_NEWS_DATA_PREFIX": "$_GCS_NEWS_DATA_PREFIX",
        "GCS_SNAPSHOT_BLOB": "$_GCS_SNAPSHOT_BLOB",
    }
    assert set(pairs) <= _config_env_keys(), "Cloud Run env vars must be read by backend/app/config.py"


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash is required (Cloud Build docker step uses bash)")
@pytest.mark.parametrize("layout", ["project_root", "backend_dir", "invalid"])
def test_cloudbuild_build_step_autodetects_context(tmp_path: Path, layout: str) -> None:
    step = _cloudbuild_steps_by_id()["Build"]
    assert step["entrypoint"] == "bash" and step["args"][0] == "-c"
    script = _apply_cloudbuild_substitutions(
        step["args"][1],
        {"PROJECT_ID": "test-project", **EXPECTED_SUBSTITUTIONS},
    )

    workspace = tmp_path / "workspace"
    if layout == "project_root":
        (workspace / "backend" / "app").mkdir(parents=True)
        (workspace / "backend" / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")
    elif layout == "backend_dir":
        (workspace / "app").mkdir(parents=True)
        (workspace / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")
    else:
        workspace.mkdir()

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    calls_file = tmp_path / "docker_calls.txt"
    _write_executable(fake_bin / "docker", f'#!/bin/sh\nprintf "%s\\n" "$@" > "{calls_file}"\n')
    env = dict(os.environ, PATH=f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}")

    proc = subprocess.run(
        ["bash", "-c", script],
        cwd=workspace,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )
    if layout == "invalid":
        assert proc.returncode != 0
        assert not calls_file.exists()
        return

    assert proc.returncode == 0, proc.stderr
    expected_image = "asia-northeast3-docker.pkg.dev/test-project/gar-pvt-pjt-repository/tech-news-search-api:latest"
    expected_context = "backend" if layout == "project_root" else "."
    assert calls_file.read_text(encoding="utf-8").split() == ["build", "-t", expected_image, expected_context]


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
