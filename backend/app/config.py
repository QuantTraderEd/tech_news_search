"""Application configuration and canonical source metadata mappings."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = PROJECT_ROOT / "backend"

# Load optional .env files without overriding already-exported process environment variables.
load_dotenv(PROJECT_ROOT / ".env", override=False)
load_dotenv(BACKEND_ROOT / ".env", override=False)

StorageMode = Literal["local", "cloud_run_snapshot"]

# News media display labels and source file -> (media_code, category_label) mapping
NEWS_MEDIA_LABELS: dict[str, str] = {
    "zdnet": "ZDNet Korea",
    "thelec": "디일렉",
    "etnews": "전자신문",
}

NEWS_FILE_METADATA: dict[str, tuple[str, str]] = {
    "zdnet_semiconductor_articles.json": ("zdnet", "반도체"),
    "zdnet_automotive_articles.json": ("zdnet", "자동차"),
    "zdnet_battery_articles.json": ("zdnet", "배터리"),
    "zdnet_computing_articles.json": ("zdnet", "컴퓨팅"),
    "thelec_semiconductor_articles.json": ("thelec", "반도체"),
    "thelec_automotive_articles.json": ("thelec", "자동차"),
    "thelec_battery_articles.json": ("thelec", "배터리"),
    "etnews_electronics_articles.json": ("etnews", "전자"),
    "etnews_software_articles.json": ("etnews", "SW"),
    "etnews_it_articles.json": ("etnews", "IT"),
}

# Tracked X(Twitter) accounts synced from tech_news_summary_mcp/src/services/tweet_scrapper_post.py
TWITTER_GROUP_1ST: tuple[str, ...] = (
    "semi_journal_jp",
    "Aaronwei3n",
    "insane_analyst",
    "BenBajarin",
    "OmerCheema",
    "lithos_graphein",
    "DrFrederickChen",
    "SKundojjala",
    "SemiAnalysis_",
    "artificialanlys",
    "EpochAIResearch",
    "scaling01",
    "mweinbach",
    "danielnewmanUV",
    "sssjeffpu",
    "wallstengine",
)

TWITTER_GROUP_2ND: tuple[str, ...] = (
    "rwang07",
    "dnystedt",
    "mems6934",
    "IanCutress",
    "mingchikuo",
    "sean_________",
    "pequityresearch",
    "semivision_tw",
    "kimmonismus",
    "The_AI_Investor",
    "DrNHJ",
    "SawyerMerritt",
)

_TWITTER_CANONICAL_MAP: dict[str, tuple[str, str]] = {
    **{handle.lower(): (handle, "1st") for handle in TWITTER_GROUP_1ST},
    **{handle.lower(): (handle, "2nd") for handle in TWITTER_GROUP_2ND},
}

# Tracked Telegram channels synced from tech_news_telegram/telegram_scrap_test.py
# lowercase_key -> (canonical_channel_name, display_label)
TELEGRAM_CHANNEL_META: dict[str, tuple[str, str]] = {
    "samsung_global_ai_sw": ("Samsung_Global_AI_SW", "Samsung Global AI/SW (@Samsung_Global_AI_SW)"),
    "samsungpe": ("samsungpe", "삼성 일본주식 (@samsungpe)"),
    "ss_global_aerospace": ("ss_global_aerospace", "삼성 글로벌 우주항공 (@ss_global_aerospace)"),
    "s_esthermobility": ("s_esthermobility", "삼성 자동차/모빌리티 (@s_esthermobility)"),
    "growth_semi": ("growth_semi", "그로스리서치 반도체 (@growth_semi)"),
    "aethersemiconductor": ("aethersemiconductor", "Aether Semiconductor (@aethersemiconductor)"),
    "bumgore": ("bumgore", "시장이야기 by 제이슨 (@bumgore)"),
    "bornlupin": ("bornlupin", "루팡 (@bornlupin)"),
    "d_ticker": ("d_ticker", "딘스티커 (@d_ticker)"),
    "cahier_de_market": ("cahier_de_market", "카이에 de market (@cahier_de_market)"),
    "kkkontemp": ("kkkontemp", "KK Kontemporaries (@kkkontemp)"),
    "one_going": ("one_going", "요약하는 고잉 (@one_going)"),
    "badonions": ("Badonions", "나쁜양파 (@Badonions)"),
    "valjuman": ("valjuman", "지엘리서치 (@valjuman)"),
}

# Channels that re-posted a previous channel's history after a channel migration. Each re-posted message
# starts with a "🗓 YYYY.MM.DD 원문" or "↪️ {source} 에서 전달 · YYYY.MM.DD" header (KST date), so the
# original posting date is restored for these channels only (see app/ingestion/telegram_archive.py).
# new channel key (lowercase) -> previous channel key (lowercase) or None
TELEGRAM_ARCHIVE_MIGRATIONS: dict[str, str | None] = {
    "aethersemiconductor": "aetherjapanresearch",
}

# Previous channels are skipped during sync so the same posts are not indexed twice.
TELEGRAM_EXCLUDED_CHANNELS: frozenset[str] = frozenset(
    previous for previous in TELEGRAM_ARCHIVE_MIGRATIONS.values() if previous
)


def resolve_news_source(media_code: str) -> tuple[str, str]:
    """Return (normalized_media_code, display_label)."""
    key = (media_code or "").strip().lower()
    label = NEWS_MEDIA_LABELS.get(key, media_code.strip() or "Unknown")
    return key, label


def resolve_twitter_source(raw_handle: str) -> tuple[str, str, str, str]:
    """Return (normalized_source_lower, display_label, canonical_handle, source_group)."""
    cleaned = (raw_handle or "").strip().lstrip("@")
    lower = cleaned.lower()
    if lower in _TWITTER_CANONICAL_MAP:
        canonical, group = _TWITTER_CANONICAL_MAP[lower]
    else:
        canonical = cleaned or "unknown"
        group = "extra"
    return lower or "unknown", f"@{canonical}", canonical, group


def resolve_telegram_source(raw_channel: str) -> tuple[str, str, str]:
    """Return (normalized_source_lower, display_label, canonical_channel)."""
    cleaned = (raw_channel or "").strip().lstrip("@")
    lower = cleaned.lower()
    if lower in TELEGRAM_CHANNEL_META:
        canonical, label = TELEGRAM_CHANNEL_META[lower]
    else:
        canonical = cleaned or "unknown"
        label = f"@{canonical}"
    return lower or "unknown", label, canonical


def _parse_csv(raw_value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in raw_value.split(",") if item.strip())


def _parse_int(raw_value: str | None, default: int) -> int:
    if raw_value is None or not raw_value.strip():
        return default
    return int(raw_value.strip())


# Gemini 3 thinking levels accepted by GEMINI_RAG_THINKING_LEVEL (support varies per model;
# e.g. gemini-3.8-flash rejects "minimal" with HTTP 400).
GEMINI_THINKING_LEVELS: frozenset[str] = frozenset({"minimal", "low", "medium", "high", "xhigh"})


def _parse_thinking_level(raw_value: str | None, default: str | None) -> str | None:
    """Unset -> default, empty / "default" -> None (model default), otherwise a validated level."""
    if raw_value is None:
        return default
    value = raw_value.strip().lower()
    if not value or value == "default":
        return None
    if value not in GEMINI_THINKING_LEVELS:
        raise ValueError(
            f"Unsupported GEMINI_RAG_THINKING_LEVEL '{raw_value}'. "
            f"Expected one of {sorted(GEMINI_THINKING_LEVELS)} or empty for the model default."
        )
    return value


# SQLite page sizes accepted by SQLITE_PAGE_SIZE. 4096 is the SQLite default; larger pages pack the
# ~1.66KB content_embeddings rows densely (I2-2). Values below 4096 are rejected on purpose: they would
# push every 1,536B float16 vector into overflow pages.
SQLITE_PAGE_SIZES: tuple[int, ...] = (4096, 8192, 16384, 32768, 65536)
# Default page size for newly created databases and compact_database() (chosen from the I2-2 benchmark
# on a copy of the 55,913-row production DB, see doc/DEV_PLAN_I2_2_SQLITE_PAGE_SIZE_20261208.md).
DEFAULT_SQLITE_PAGE_SIZE = 16384


def _parse_page_size(raw_value: str | None, default: int = DEFAULT_SQLITE_PAGE_SIZE) -> int:
    """Unset/empty -> default, otherwise one of SQLITE_PAGE_SIZES (anything else raises ValueError)."""
    if raw_value is None or not raw_value.strip():
        return default
    try:
        value = int(raw_value.strip())
    except ValueError:
        value = -1
    if value not in SQLITE_PAGE_SIZES:
        raise ValueError(
            f"Unsupported SQLITE_PAGE_SIZE '{raw_value}'. Expected one of {list(SQLITE_PAGE_SIZES)}."
        )
    return value


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables."""

    project_root: Path
    storage_mode: StorageMode
    db_path: Path
    mcp_local_data_dir: Path
    telegram_local_data_dir: Path
    gcs_bucket_name: str
    gcs_news_data_prefix: str
    gcs_snapshot_blob: str
    api_host: str
    api_port: int
    cors_origins: tuple[str, ...]
    sync_api_token: str | None
    app_access_token: str | None
    gemini_api_key: str | None
    gemini_fallback_config_path: Path | None
    gemini_embedding_model: str
    gemini_embedding_dim: int
    gemini_rag_model: str
    # Output cap for RAG generation. Thinking tokens count toward it, so keep generous headroom.
    gemini_rag_max_output_tokens: int
    # Gemini thinking level for RAG generation (None = model default).
    gemini_rag_thinking_level: str | None
    sqlite_busy_timeout_ms: int
    sqlite_cache_size_kb: int
    sqlite_mmap_size_bytes: int
    # Page size applied when a new database file is created (existing files keep theirs until
    # compact_database() rebuilds them). Defaulted so Settings(...) call sites stay compatible.
    sqlite_page_size: int = DEFAULT_SQLITE_PAGE_SIZE

    @property
    def is_cloud_run_snapshot_mode(self) -> bool:
        return self.storage_mode == "cloud_run_snapshot"

    def resolve_gemini_api_key(self) -> str | None:
        """Return GEMINI_API_KEY from env, optionally falling back to local config.json."""
        if self.gemini_api_key:
            return self.gemini_api_key
        if self.gemini_fallback_config_path and self.gemini_fallback_config_path.is_file():
            try:
                data = json.loads(self.gemini_fallback_config_path.read_text(encoding="utf-8"))
                key = data.get("GEMINI_API_KEY")
                if isinstance(key, str) and key.strip():
                    return key.strip()
            except (OSError, ValueError):
                return None
        return None


def get_settings() -> Settings:
    """Construct Settings dynamically from current environment variables."""
    raw_mode = os.environ.get("STORAGE_MODE", "local").strip().lower()
    if raw_mode not in ("local", "cloud_run_snapshot"):
        raise ValueError(
            f"Unsupported STORAGE_MODE '{raw_mode}'. Expected 'local' or 'cloud_run_snapshot'."
        )
    storage_mode: StorageMode = raw_mode  # type: ignore[assignment]

    env_db_path = os.environ.get("DB_PATH", "").strip()
    if env_db_path:
        db_path = Path(env_db_path).expanduser()
    elif storage_mode == "cloud_run_snapshot":
        db_path = Path("/tmp/news_search.db")
    else:
        db_path = PROJECT_ROOT / "data" / "news_search.db"

    mcp_dir = Path(
        os.environ.get("MCP_LOCAL_DATA_DIR", str(Path.home() / "tech_news_summary_mcp" / "data"))
    ).expanduser()
    tele_dir = Path(
        os.environ.get("TELEGRAM_LOCAL_DATA_DIR", str(Path.home() / "tech_news_telegram" / "data"))
    ).expanduser()

    raw_port = os.environ.get("API_PORT") or os.environ.get("PORT")
    api_port = _parse_int(raw_port, 8080)

    cors_raw = os.environ.get(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173",
    )

    sync_token = os.environ.get("SYNC_API_TOKEN", "").strip() or None
    app_token = os.environ.get("APP_ACCESS_TOKEN", "").strip() or None
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip() or None

    raw_fallback_cfg = os.environ.get("GEMINI_FALLBACK_CONFIG_PATH")
    if raw_fallback_cfg is None:
        fallback_cfg: Path | None = Path.home() / "tech_news_summary_mcp" / "config.json"
    elif not raw_fallback_cfg.strip():
        fallback_cfg = None
    else:
        fallback_cfg = Path(raw_fallback_cfg).expanduser()

    return Settings(
        project_root=PROJECT_ROOT,
        storage_mode=storage_mode,
        db_path=db_path,
        mcp_local_data_dir=mcp_dir,
        telegram_local_data_dir=tele_dir,
        gcs_bucket_name=os.environ.get("GCS_BUCKET_NAME", "gcs-private-pjt-data").strip(),
        gcs_news_data_prefix=os.environ.get("GCS_NEWS_DATA_PREFIX", "news_data").strip().strip("/"),
        gcs_snapshot_blob=os.environ.get("GCS_SNAPSHOT_BLOB", "search_db/news_search.db.zst")
        .strip()
        .lstrip("/"),
        api_host=os.environ.get("API_HOST", "0.0.0.0").strip(),
        api_port=api_port,
        cors_origins=_parse_csv(cors_raw),
        sync_api_token=sync_token,
        app_access_token=app_token,
        gemini_api_key=gemini_key,
        gemini_fallback_config_path=fallback_cfg,
        gemini_embedding_model=os.environ.get("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001").strip(),
        gemini_embedding_dim=_parse_int(os.environ.get("GEMINI_EMBEDDING_DIM"), 768),
        gemini_rag_model=os.environ.get("GEMINI_RAG_MODEL", "gemini-3.8-flash").strip(),
        gemini_rag_max_output_tokens=_parse_int(os.environ.get("GEMINI_RAG_MAX_OUTPUT_TOKENS"), 8192),
        gemini_rag_thinking_level=_parse_thinking_level(os.environ.get("GEMINI_RAG_THINKING_LEVEL"), "low"),
        sqlite_busy_timeout_ms=_parse_int(os.environ.get("SQLITE_BUSY_TIMEOUT_MS"), 5000),
        sqlite_cache_size_kb=_parse_int(os.environ.get("SQLITE_CACHE_SIZE_KB"), 64000),
        sqlite_mmap_size_bytes=_parse_int(os.environ.get("SQLITE_MMAP_SIZE_BYTES"), 268435456),
        sqlite_page_size=_parse_page_size(os.environ.get("SQLITE_PAGE_SIZE")),
    )
