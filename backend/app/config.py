"""Application configuration and canonical source metadata mappings."""

from __future__ import annotations

import os
import json
from typing import Literal
from pathlib import Path
from dataclasses import field, dataclass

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
    "thelec_materials_equipment_articles.json": ("thelec", "소재장비"),
    "thelec_automotive_articles.json": ("thelec", "자동차"),
    "thelec_battery_articles.json": ("thelec", "배터리"),
    "thelec_display_articles.json": ("thelec", "디스플레이"),
    "thelec_defense_energy_articles.json" : ("thelec", "방산‧에너지"),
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
    "news2082680",  # TrendForce Insight News
    "kimmonismus",
    "The_AI_Investor",
    "DrNHJ",
    "SawyerMerritt",
    "kakashiii111",
)

_TWITTER_CANONICAL_MAP: dict[str, tuple[str, str]] = {
    **{handle.lower(): (handle, "1st") for handle in TWITTER_GROUP_1ST},
    **{handle.lower(): (handle, "2nd") for handle in TWITTER_GROUP_2ND},
}

# Tracked Telegram channels synced from tech_news_telegram/telegram_scrap_run.py (CHANNEL_URLS)
# lowercase_key -> (canonical_channel_name, display_label)
TELEGRAM_CHANNEL_META: dict[str, tuple[str, str]] = {
    "samsung_global_ai_sw": ("Samsung_Global_AI_SW", "Samsung Global AI/SW (@Samsung_Global_AI_SW)"),
    "samsungpe": ("samsungpe", "삼성 일본주식 (@samsungpe)"),
    "ss_global_aerospace": ("ss_global_aerospace", "삼성 글로벌 우주항공 (@ss_global_aerospace)"),
    "s_esthermobility": ("s_esthermobility", "삼성 자동차/모빌리티 (@s_esthermobility)"),
    "meritz_tech": ("merITz_tech", "메리츠 Tech (@merITz_tech)"),
    "growth_semi": ("growth_semi", "그로스리서치 반도체 (@growth_semi)"),
    "aethersemiconductor": ("aethersemiconductor", "Aether Semiconductor (@aethersemiconductor)"),
    "ahnttena": ("ahnttena", "안테나 (@ahnttena)"),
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
# on a copy of the 55,913-row production DB, see doc/plans/DEV_PLAN_I2_2_SQLITE_PAGE_SIZE_20261208.md).
DEFAULT_SQLITE_PAGE_SIZE = 16384

# I5-4 follow-up: post-sync FTS5 maintenance mode and bounded incremental merge page budget,
# see doc/plans/DEV_PLAN_I5_4_FOLLOWUP_FTS_OPTIMIZE_20261220.md. Positive page budgets advance in-progress
# or upper-level automerge work without rewriting the large bottom-level segment; <= 0 is rejected because
# SQLite FTS5 treats negative merge arguments as starting a new cross-level merge on every call.
DEFAULT_SYNC_FTS_MAINTENANCE_MODE = "merge"
SYNC_FTS_MAINTENANCE_MODES: tuple[str, ...] = ("merge", "optimize", "none")
DEFAULT_SYNC_FTS_MERGE_PAGES = 256
SYNC_FTS_MERGE_PAGES_RANGE: tuple[int, int] = (1, 10000)

# I3-3 follow-up: one X post can be in the files of two days with two translations. When on, a translated record from a
# day before the last day the row was collected in does not replace the stored translation, title or summary (the later
# day wins), see doc/plans/DEV_PLAN_I3_3_FOLLOWUP_X_LATER_DAY_WINS_20261228.md. SYNC_X_LATER_DAY_WINS_ENABLED=false
# brings back "the file read last wins". Posts written in Korean are not covered.
DEFAULT_SYNC_X_LATER_DAY_WINS_ENABLED = True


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


def _parse_sync_fts_maintenance_mode(
    raw_value: str | None, default: str = DEFAULT_SYNC_FTS_MAINTENANCE_MODE
) -> str:
    """Unset/empty -> default, otherwise one of SYNC_FTS_MAINTENANCE_MODES (case-insensitive)."""
    if raw_value is None or not raw_value.strip():
        return default
    value = raw_value.strip().lower()
    if value not in SYNC_FTS_MAINTENANCE_MODES:
        raise ValueError(
            f"Unsupported SYNC_FTS_MAINTENANCE_MODE '{raw_value}'. "
            f"Expected one of {list(SYNC_FTS_MAINTENANCE_MODES)}."
        )
    return value


def _parse_sync_fts_merge_pages(
    raw_value: str | int | None, default: int = DEFAULT_SYNC_FTS_MERGE_PAGES
) -> int:
    """Unset/empty -> default, otherwise an integer within SYNC_FTS_MERGE_PAGES_RANGE (rejects bool and <= 0)."""
    low, high = SYNC_FTS_MERGE_PAGES_RANGE
    if raw_value is None:
        return default
    if isinstance(raw_value, bool):
        raise ValueError(
            f"Unsupported SYNC_FTS_MERGE_PAGES '{raw_value}'. Expected an integer in [{low}, {high}]."
        )
    if isinstance(raw_value, str):
        stripped = raw_value.strip()
        if not stripped:
            return default
        try:
            value = int(stripped)
        except ValueError as exc:
            raise ValueError(
                f"Unsupported SYNC_FTS_MERGE_PAGES '{raw_value}'. Expected an integer in [{low}, {high}]."
            ) from exc
    elif isinstance(raw_value, int):
        value = raw_value
    else:
        raise ValueError(
            f"Unsupported SYNC_FTS_MERGE_PAGES '{raw_value}'. Expected an integer in [{low}, {high}]."
        )
    if not low <= value <= high:
        raise ValueError(
            f"Unsupported SYNC_FTS_MERGE_PAGES '{raw_value}'. Expected an integer in [{low}, {high}]."
        )
    return value


# I5-5: monthly archive objects live under gs://<GCS_BUCKET_NAME>/<GCS_ARCHIVE_PREFIX>/YYYY-MM/part-<G>.sqlite.zst
# (same bucket as the snapshot, G = source snapshot generation),
# see doc/plans/DEV_PLAN_I5_5_MONTHLY_ARCHIVE_EXPORT_RESTORE_20261211.md.
DEFAULT_GCS_ARCHIVE_PREFIX = "search_db/archive/v1"


def _parse_archive_prefix(raw_value: str | None, snapshot_blob: str) -> str:
    """Unset/empty -> default; strips blanks and slashes; rejects unsafe paths and any overlap with the snapshot.

    The snapshot object must never sit under the archive prefix: listing and naming rules of the archive tools would
    then see (and could act on) the snapshot.
    """
    value = (raw_value or "").strip().strip("/")
    if not value:
        value = DEFAULT_GCS_ARCHIVE_PREFIX
    parts = value.split("/")
    if any(not part or part in (".", "..") for part in parts) or any(ch.isspace() or ord(ch) < 32 for ch in value):
        raise ValueError(
            f"Unsupported GCS_ARCHIVE_PREFIX '{raw_value}'. Expected slash-separated names without '//', "
            "whitespace, control characters or '.'/'..' segments."
        )
    blob = (snapshot_blob or "").strip().lstrip("/")
    if blob == value or blob.startswith(value + "/"):
        raise ValueError(
            f"Unsupported GCS_ARCHIVE_PREFIX '{raw_value}': the snapshot object '{blob}' would be inside it."
        )
    return value


# -----------------------------------------------------------------------------
# I1-2 / I1-3: RAG retrieval re-ranking (recency decay + near-duplicate suppression)
# Defaults were tuned on a copy of the 56,256-row production DB, see
# doc/plans/DEV_PLAN_I1_2_I1_3_RECENCY_MMR_20261209.md. Every knob is an env var so operators can disable or
# retune either stage without a code change.
# -----------------------------------------------------------------------------
DEFAULT_RAG_RECENCY_HALF_LIFE_DAYS = 14.0
DEFAULT_RAG_RECENCY_WEIGHT = 0.4
DEFAULT_RAG_DEDUP_SIMILARITY = 0.94
DEFAULT_RAG_DEDUP_TITLE_SIMILARITY = 0.90
DEFAULT_RAG_DEDUP_WINDOW_DAYS = 2
# I1 follow-up (retrieval re-rank): FTS-only candidates whose stored-embedding cosine to the question is more than
# this margin below the weakest vector candidate are demoted to last-resort fillers,
# see doc/plans/DEV_PLAN_I1_FOLLOWUP_RETRIEVAL_RERANK_20261209.md.
DEFAULT_RAG_RELEVANCE_FLOOR_MARGIN = 0.10

# I1-1 phase 2: long-document chunk embeddings (content_chunks),
# see doc/plans/DEV_PLAN_I1_1_PHASE2_CONTENT_CHUNKS_20261209.md.
# Using stored chunk vectors costs nothing (same single query embedding); generating them is paid and never happens
# unless RAG_CHUNK_EMBED_ON_SYNC=true or the explicit CLI (python -m app.rag.chunks --execute) runs.
DEFAULT_RAG_CHUNK_SCORE_MARGIN = 0.0

# I1 follow-up (prompt excerpt): when a long body is excerpted (head + gap + keyword/chunk window), let the head run on
# toward the window by up to this many chars so the lead's figures are not dropped, see
# doc/plans/DEV_PLAN_I1_FOLLOWUP_PROMPT_EXCERPT_20261209.md. Bodies that are not excerpted are unaffected.
DEFAULT_RAG_EXCERPT_HEAD_EXTRA_CHARS = 550
MAX_RAG_EXCERPT_HEAD_EXTRA_CHARS = 1100  # the body budget: the head then always reaches the historical prefix end

# F1-1: RAG multi-turn follow-up questions, see doc/plans/DEV_PLAN_F1_1_RAG_FOLLOWUP_MULTITURN_20261211.md.
# RAG_FOLLOWUP_ENABLED=false makes the API ignore `conversation` (same as a backend without the feature). The
# suggestion chips cost one extra generation call per answer; these constants are the single source of the defaults.
DEFAULT_RAG_FOLLOWUP_ENABLED = True
DEFAULT_RAG_FOLLOWUP_MAX_TURNS = 5  # first question included
RAG_FOLLOWUP_MAX_TURNS_RANGE = (2, 8)
DEFAULT_RAG_FOLLOWUP_MAX_DOCS = 20  # documents of a follow-up turn's prompt (the first turn keeps top_k)
RAG_FOLLOWUP_MAX_DOCS_RANGE = (12, 40)
DEFAULT_RAG_FOLLOWUP_SUGGESTIONS_ENABLED = True

# F1-2: RAG subject comparison ("A vs B"), see doc/plans/DEV_PLAN_F1_2_PHASE1_SUBJECT_COMPARE_20261225.md.
# RAG_COMPARE_ENABLED=false makes the service ignore `compare` (same as a backend without the feature).
DEFAULT_RAG_COMPARE_ENABLED = True
# RAG_COMPARE_JOINT_EXTRA_DOCS: documents the whole-question (joint) group gets on top of its share of `top_k`
# (12 -> 4 / 4 / 8). The plain split (0 -> 4 / 4 / 4) drops recent and side-by-side articles from its lower ranks.
DEFAULT_RAG_COMPARE_JOINT_EXTRA_DOCS = 4
RAG_COMPARE_JOINT_EXTRA_DOCS_RANGE = (0, 8)

# I5-6: retention roll (POST /api/v1/retention/roll) and the sync floor check,
# see doc/plans/DEV_PLAN_I5_6_RETENTION_ROLLING_20261211.md. RETENTION_ENABLED=false turns both off (the stored floor is
# kept). The lower bound of RETENTION_MONTHS keeps a typo (e.g. 1) from deleting eleven months.
DEFAULT_RETENTION_ENABLED = True
DEFAULT_RETENTION_MONTHS = 12
RETENTION_MONTHS_RANGE = (6, 120)

# F2-1: "related posts from other sources" (GET /api/v1/contents/{id}/similar) from stored embeddings only,
# see doc/plans/DEV_PLAN_F2_1_SIMILAR_CONTENTS_20261216.md. SIMILAR_CONTENTS_ENABLED=false answers `disabled` without
# loading the vector cache (the web UI hides the section). The date window and length gates stay in app/rag/similar.py.
DEFAULT_SIMILAR_CONTENTS_ENABLED = True
DEFAULT_SIMILAR_MIN_SCORE = 0.85
SIMILAR_MIN_SCORE_RANGE = (0.5, 0.99)

# F1-3: trend briefing (GET /api/v1/briefing) from stored embeddings and its per-issue Gemini summaries
# (POST /api/v1/briefing/summary), see doc/plans/DEV_PLAN_F1_3_TREND_BRIEFING_20261223.md. BRIEFING_ENABLED=false answers
# `disabled` on both without loading the vector cache. The summaries are paid Gemini generations (one per issue, again
# after every new instance), so they are off until BRIEFING_SUMMARY_ENABLED=true; the issue list works without them.
DEFAULT_BRIEFING_ENABLED = True
DEFAULT_BRIEFING_SUMMARY_ENABLED = False

# F4-1: GCS object (in GCS_BUCKET_NAME) holding the last scheduled run and the notices not delivered yet.
DEFAULT_SCHEDULED_SYNC_STATE_BLOB = "batch_state/tech_news_search.json"

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})


def _parse_bool(name: str, raw_value: str | None, default: bool) -> bool:
    """Unset/empty -> default; 1/true/yes/on or 0/false/no/off (case-insensitive), anything else raises."""
    if raw_value is None or not raw_value.strip():
        return default
    value = raw_value.strip().lower()
    if value in _TRUE_VALUES:
        return True
    if value in _FALSE_VALUES:
        return False
    raise ValueError(f"Unsupported {name} '{raw_value}'. Expected one of true/false/1/0/yes/no/on/off.")


def _parse_float_range(name: str, raw_value: str | None, default: float, *, low: float, high: float) -> float:
    """Unset/empty -> default, otherwise a float within [low, high] (anything else raises ValueError)."""
    if raw_value is None or not raw_value.strip():
        return default
    try:
        value = float(raw_value.strip())
    except ValueError:
        value = float("nan")
    if not low <= value <= high:  # also rejects NaN
        raise ValueError(f"Unsupported {name} '{raw_value}'. Expected a number in [{low}, {high}].")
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
    # I5-4 follow-up: post-sync FTS5 maintenance mode ("merge" | "optimize" | "none") and merge page cap.
    sync_fts_maintenance_mode: str = DEFAULT_SYNC_FTS_MAINTENANCE_MODE
    sync_fts_merge_pages: int = DEFAULT_SYNC_FTS_MERGE_PAGES
    # I3-3 follow-up: an earlier day's translated X record does not replace what a later day's file gave.
    sync_x_later_day_wins_enabled: bool = DEFAULT_SYNC_X_LATER_DAY_WINS_ENABLED
    # I5-4: snapshot upload streams DB pages (sqlite_dbpage) straight into the compressor instead of first writing
    # a full staging copy to /tmp (RAM on Cloud Run). False, or a SQLite build without sqlite_dbpage, keeps the copy.
    snapshot_direct_compress_enabled: bool = True
    # I5-8: snapshot download decompresses the GCS byte stream straight into the restored DB file instead of first
    # saving the compressed object to /tmp (RAM on Cloud Run). False keeps the compressed temp file (method=file).
    snapshot_stream_download_enabled: bool = True
    # I5-5: GCS prefix of the monthly archive objects (archive_cli export/upload/list/verify/restore). Cloud Run only
    # reads it; nothing in the service path writes there.
    gcs_archive_prefix: str = DEFAULT_GCS_ARCHIVE_PREFIX
    # I1-2: recency bonus applied to the RRF score when the question has time intent ("최근", "latest", ...).
    rag_recency_enabled: bool = True
    # Age (days before the newest candidate) at which the recency decay term halves: 1 / (1 + age / half_life).
    rag_recency_half_life_days: float = DEFAULT_RAG_RECENCY_HALF_LIFE_DAYS
    # Maximum fractional penalty for old documents: score *= (1 - weight) + weight * decay.
    rag_recency_weight: float = DEFAULT_RAG_RECENCY_WEIGHT
    # I1-3: defer near-duplicates (stored-embedding cosine >= similarity, published within window days).
    rag_dedup_enabled: bool = True
    rag_dedup_similarity: float = DEFAULT_RAG_DEDUP_SIMILARITY
    # Lower cosine bar for candidates whose normalized title equals a selected doc's (cross-channel reposts).
    rag_dedup_title_similarity: float = DEFAULT_RAG_DEDUP_TITLE_SIMILARITY
    rag_dedup_window_days: int = DEFAULT_RAG_DEDUP_WINDOW_DAYS
    # I1 follow-up: demote FTS-only candidates whose question cosine (stored embedding) is more than the margin below
    # the weakest vector candidate behind every other candidate (they only fill slots the pool cannot fill otherwise).
    rag_relevance_floor_enabled: bool = True
    rag_relevance_floor_margin: float = DEFAULT_RAG_RELEVANCE_FLOOR_MARGIN
    # I1-1 phase 2: score documents by max(doc cosine, best stored chunk cosine - margin) in vector retrieval.
    rag_chunks_enabled: bool = True
    rag_chunk_score_margin: float = DEFAULT_RAG_CHUNK_SCORE_MARGIN
    # Paid: syncs with embed=true also embed chunks of new/changed long documents.
    rag_chunk_embed_on_sync: bool = False
    # I1 follow-up: extra head chars of excerpted prompt bodies (0 or disabled = fixed 1,100-char excerpt as before).
    rag_excerpt_head_extra_enabled: bool = True
    rag_excerpt_head_extra_chars: int = DEFAULT_RAG_EXCERPT_HEAD_EXTRA_CHARS
    # I3-2: include the collector's AI summary line of Telegram references in RAG prompts (off = Telegram line omitted).
    rag_telegram_summary_enabled: bool = True
    # F1-1: multi-turn follow-up questions (off = `conversation` is ignored) and the suggested-question chips.
    rag_followup_enabled: bool = DEFAULT_RAG_FOLLOWUP_ENABLED
    rag_followup_max_turns: int = DEFAULT_RAG_FOLLOWUP_MAX_TURNS
    rag_followup_max_docs: int = DEFAULT_RAG_FOLLOWUP_MAX_DOCS
    rag_followup_suggestions_enabled: bool = DEFAULT_RAG_FOLLOWUP_SUGGESTIONS_ENABLED
    # F1-2: per-side retrieval and comparison prompt for "A vs B" questions (off = `compare` is ignored).
    rag_compare_enabled: bool = DEFAULT_RAG_COMPARE_ENABLED
    rag_compare_joint_extra_docs: int = DEFAULT_RAG_COMPARE_JOINT_EXTRA_DOCS
    # I5-6: retention roll and sync floor check (false = 42b4a9a behaviour), months kept in the search DB.
    retention_enabled: bool = DEFAULT_RETENTION_ENABLED
    retention_months: int = DEFAULT_RETENTION_MONTHS
    # F2-1: similar-documents endpoint switch and the cosine floor of what it shows.
    similar_contents_enabled: bool = DEFAULT_SIMILAR_CONTENTS_ENABLED
    similar_min_score: float = DEFAULT_SIMILAR_MIN_SCORE
    # F1-3: trend briefing switch, and the switch of its per-issue Gemini summaries alone.
    briefing_enabled: bool = DEFAULT_BRIEFING_ENABLED
    briefing_summary_enabled: bool = DEFAULT_BRIEFING_SUMMARY_ENABLED
    # F4-1: Cloud Scheduler account and token audience accepted by the scheduled sync (either unset = OIDC off).
    scheduled_sync_oidc_service_account: str | None = None
    scheduled_sync_oidc_audience: str | None = None
    # F4-1: incoming webhook for scheduled sync notices (a secret, kept out of repr) and the notice state object.
    mattermost_webhook_url: str | None = field(default=None, repr=False)
    scheduled_sync_state_blob: str = DEFAULT_SCHEDULED_SYNC_STATE_BLOB

    @property
    def is_cloud_run_snapshot_mode(self) -> bool:
        return self.storage_mode == "cloud_run_snapshot"

    @property
    def scheduled_sync_oidc_enabled(self) -> bool:
        return bool(self.scheduled_sync_oidc_service_account and self.scheduled_sync_oidc_audience)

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
        sync_fts_maintenance_mode=_parse_sync_fts_maintenance_mode(os.environ.get("SYNC_FTS_MAINTENANCE_MODE")),
        sync_fts_merge_pages=_parse_sync_fts_merge_pages(os.environ.get("SYNC_FTS_MERGE_PAGES")),
        sync_x_later_day_wins_enabled=_parse_bool(
            "SYNC_X_LATER_DAY_WINS_ENABLED",
            os.environ.get("SYNC_X_LATER_DAY_WINS_ENABLED"),
            DEFAULT_SYNC_X_LATER_DAY_WINS_ENABLED,
        ),
        snapshot_direct_compress_enabled=_parse_bool(
            "SNAPSHOT_DIRECT_COMPRESS_ENABLED", os.environ.get("SNAPSHOT_DIRECT_COMPRESS_ENABLED"), True
        ),
        snapshot_stream_download_enabled=_parse_bool(
            "SNAPSHOT_STREAM_DOWNLOAD_ENABLED", os.environ.get("SNAPSHOT_STREAM_DOWNLOAD_ENABLED"), True
        ),
        gcs_archive_prefix=_parse_archive_prefix(
            os.environ.get("GCS_ARCHIVE_PREFIX"), os.environ.get("GCS_SNAPSHOT_BLOB", "search_db/news_search.db.zst")
        ),
        **_rag_rerank_settings(),
        **_rag_chunk_settings(),
        **_rag_excerpt_settings(),
        **_rag_followup_settings(),
        **_rag_compare_settings(),
        **_retention_settings(),
        **_similar_settings(),
        **_briefing_settings(),
        **_scheduled_sync_settings(),
    )


def _rag_rerank_settings() -> dict[str, bool | float | int]:
    """I1-2 / I1-3 retrieval re-ranking knobs (see the block above Settings)."""
    env = os.environ.get
    window = _parse_int(env("RAG_DEDUP_WINDOW_DAYS"), DEFAULT_RAG_DEDUP_WINDOW_DAYS)
    if window < 0:
        raise ValueError(f"Unsupported RAG_DEDUP_WINDOW_DAYS '{window}'. Expected an integer >= 0.")
    return {
        "rag_recency_enabled": _parse_bool("RAG_RECENCY_ENABLED", env("RAG_RECENCY_ENABLED"), True),
        "rag_recency_half_life_days": _parse_float_range(
            "RAG_RECENCY_HALF_LIFE_DAYS",
            env("RAG_RECENCY_HALF_LIFE_DAYS"),
            DEFAULT_RAG_RECENCY_HALF_LIFE_DAYS,
            low=0.5,
            high=3650.0,
        ),
        "rag_recency_weight": _parse_float_range(
            "RAG_RECENCY_WEIGHT", env("RAG_RECENCY_WEIGHT"), DEFAULT_RAG_RECENCY_WEIGHT, low=0.0, high=1.0
        ),
        "rag_dedup_enabled": _parse_bool("RAG_DEDUP_ENABLED", env("RAG_DEDUP_ENABLED"), True),
        "rag_dedup_similarity": _parse_float_range(
            "RAG_DEDUP_SIMILARITY", env("RAG_DEDUP_SIMILARITY"), DEFAULT_RAG_DEDUP_SIMILARITY, low=0.5, high=1.0
        ),
        "rag_dedup_title_similarity": _parse_float_range(
            "RAG_DEDUP_TITLE_SIMILARITY",
            env("RAG_DEDUP_TITLE_SIMILARITY"),
            DEFAULT_RAG_DEDUP_TITLE_SIMILARITY,
            low=0.5,
            high=1.0,
        ),
        "rag_dedup_window_days": window,
        "rag_relevance_floor_enabled": _parse_bool(
            "RAG_RELEVANCE_FLOOR_ENABLED", env("RAG_RELEVANCE_FLOOR_ENABLED"), True
        ),
        "rag_relevance_floor_margin": _parse_float_range(
            "RAG_RELEVANCE_FLOOR_MARGIN",
            env("RAG_RELEVANCE_FLOOR_MARGIN"),
            DEFAULT_RAG_RELEVANCE_FLOOR_MARGIN,
            low=0.0,
            high=1.0,
        ),
    }


def _rag_chunk_settings() -> dict[str, bool | float]:
    """I1-1 phase 2 chunk retrieval / generation knobs (see the block above Settings)."""
    return {
        "rag_chunks_enabled": _parse_bool("RAG_CHUNKS_ENABLED", os.environ.get("RAG_CHUNKS_ENABLED"), True),
        "rag_chunk_score_margin": _parse_float_range(
            "RAG_CHUNK_SCORE_MARGIN",
            os.environ.get("RAG_CHUNK_SCORE_MARGIN"),
            DEFAULT_RAG_CHUNK_SCORE_MARGIN,
            low=0.0,
            high=0.2,
        ),
        "rag_chunk_embed_on_sync": _parse_bool(
            "RAG_CHUNK_EMBED_ON_SYNC", os.environ.get("RAG_CHUNK_EMBED_ON_SYNC"), False
        ),
    }


def _rag_excerpt_settings() -> dict[str, bool | int]:
    """I1 follow-up prompt excerpt knobs and the I3-2 Telegram summary line switch (see the block above Settings)."""
    env = os.environ.get
    extra = _parse_int(env("RAG_EXCERPT_HEAD_EXTRA_CHARS"), DEFAULT_RAG_EXCERPT_HEAD_EXTRA_CHARS)
    if not 0 <= extra <= MAX_RAG_EXCERPT_HEAD_EXTRA_CHARS:
        raise ValueError(
            f"Unsupported RAG_EXCERPT_HEAD_EXTRA_CHARS '{extra}'. "
            f"Expected an integer in [0, {MAX_RAG_EXCERPT_HEAD_EXTRA_CHARS}]."
        )
    return {
        "rag_excerpt_head_extra_enabled": _parse_bool(
            "RAG_EXCERPT_HEAD_EXTRA_ENABLED", env("RAG_EXCERPT_HEAD_EXTRA_ENABLED"), True
        ),
        "rag_excerpt_head_extra_chars": extra,
        "rag_telegram_summary_enabled": _parse_bool(
            "RAG_TELEGRAM_SUMMARY_ENABLED", env("RAG_TELEGRAM_SUMMARY_ENABLED"), True
        ),
    }


def _rag_followup_settings() -> dict[str, bool | int]:
    """F1-1 follow-up question knobs (see the block above Settings)."""
    env = os.environ.get
    ranges = {
        "RAG_FOLLOWUP_MAX_TURNS": (DEFAULT_RAG_FOLLOWUP_MAX_TURNS, RAG_FOLLOWUP_MAX_TURNS_RANGE),
        "RAG_FOLLOWUP_MAX_DOCS": (DEFAULT_RAG_FOLLOWUP_MAX_DOCS, RAG_FOLLOWUP_MAX_DOCS_RANGE),
    }
    values: dict[str, int] = {}
    for name, (default, (low, high)) in ranges.items():
        value = _parse_int(env(name), default)
        if not low <= value <= high:
            raise ValueError(f"Unsupported {name} '{value}'. Expected an integer in [{low}, {high}].")
        values[name] = value
    return {
        "rag_followup_enabled": _parse_bool(
            "RAG_FOLLOWUP_ENABLED", env("RAG_FOLLOWUP_ENABLED"), DEFAULT_RAG_FOLLOWUP_ENABLED
        ),
        "rag_followup_max_turns": values["RAG_FOLLOWUP_MAX_TURNS"],
        "rag_followup_max_docs": values["RAG_FOLLOWUP_MAX_DOCS"],
        "rag_followup_suggestions_enabled": _parse_bool(
            "RAG_FOLLOWUP_SUGGESTIONS_ENABLED",
            env("RAG_FOLLOWUP_SUGGESTIONS_ENABLED"),
            DEFAULT_RAG_FOLLOWUP_SUGGESTIONS_ENABLED,
        ),
    }


def _rag_compare_settings() -> dict[str, bool | int]:
    """F1-2 comparison knobs (see the block above Settings)."""
    low, high = RAG_COMPARE_JOINT_EXTRA_DOCS_RANGE
    joint_extra = _parse_int(os.environ.get("RAG_COMPARE_JOINT_EXTRA_DOCS"), DEFAULT_RAG_COMPARE_JOINT_EXTRA_DOCS)
    if not low <= joint_extra <= high:
        raise ValueError(
            f"Unsupported RAG_COMPARE_JOINT_EXTRA_DOCS '{joint_extra}'. Expected an integer in [{low}, {high}]."
        )
    return {
        "rag_compare_enabled": _parse_bool(
            "RAG_COMPARE_ENABLED", os.environ.get("RAG_COMPARE_ENABLED"), DEFAULT_RAG_COMPARE_ENABLED
        ),
        "rag_compare_joint_extra_docs": joint_extra,
    }


def _retention_settings() -> dict[str, bool | int]:
    """I5-6 retention knobs (see the block above Settings)."""
    low, high = RETENTION_MONTHS_RANGE
    months = _parse_int(os.environ.get("RETENTION_MONTHS"), DEFAULT_RETENTION_MONTHS)
    if not low <= months <= high:
        raise ValueError(f"Unsupported RETENTION_MONTHS '{months}'. Expected an integer in [{low}, {high}].")
    return {
        "retention_enabled": _parse_bool(
            "RETENTION_ENABLED", os.environ.get("RETENTION_ENABLED"), DEFAULT_RETENTION_ENABLED
        ),
        "retention_months": months,
    }


def _similar_settings() -> dict[str, bool | float]:
    """F2-1 similar-documents knobs (see the block above Settings)."""
    low, high = SIMILAR_MIN_SCORE_RANGE
    return {
        "similar_contents_enabled": _parse_bool(
            "SIMILAR_CONTENTS_ENABLED", os.environ.get("SIMILAR_CONTENTS_ENABLED"), DEFAULT_SIMILAR_CONTENTS_ENABLED
        ),
        "similar_min_score": _parse_float_range(
            "SIMILAR_MIN_SCORE", os.environ.get("SIMILAR_MIN_SCORE"), DEFAULT_SIMILAR_MIN_SCORE, low=low, high=high
        ),
    }


def _briefing_settings() -> dict[str, bool]:
    """F1-3 trend briefing switches (see the block above Settings)."""
    return {
        "briefing_enabled": _parse_bool(
            "BRIEFING_ENABLED", os.environ.get("BRIEFING_ENABLED"), DEFAULT_BRIEFING_ENABLED
        ),
        "briefing_summary_enabled": _parse_bool(
            "BRIEFING_SUMMARY_ENABLED", os.environ.get("BRIEFING_SUMMARY_ENABLED"), DEFAULT_BRIEFING_SUMMARY_ENABLED
        ),
    }


def _scheduled_sync_settings() -> dict[str, str | None]:
    """F4-1 scheduled sync settings; the audience is the Cloud Run service URL without a trailing slash."""
    service_account = os.environ.get("SCHEDULED_SYNC_OIDC_SERVICE_ACCOUNT", "").strip()
    audience = os.environ.get("SCHEDULED_SYNC_OIDC_AUDIENCE", "").strip().rstrip("/")
    webhook_url = os.environ.get("MATTERMOST_WEBHOOK_URL", "").strip()
    state_blob = os.environ.get("SCHEDULED_SYNC_STATE_BLOB", "").strip().lstrip("/")
    return {
        "scheduled_sync_oidc_service_account": service_account or None,
        "scheduled_sync_oidc_audience": audience or None,
        "mattermost_webhook_url": webhook_url or None,
        "scheduled_sync_state_blob": state_blob or DEFAULT_SCHEDULED_SYNC_STATE_BLOB,
    }
