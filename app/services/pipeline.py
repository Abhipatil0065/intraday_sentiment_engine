"""
PIPELINE ORCHESTRATOR (section 26).

  INGESTION -> NEWS EXTRACTION -> TODAY FILTER -> DEDUP -> CLASSIFY
  -> RECENCY -> ASSET IMPACT -> AGGREGATE -> PREP/WRAP -> PERSIST

This module owns the end-to-end control flow. The background scheduler calls
``run_once``; the API and dashboard read the results it persists.
"""

from __future__ import annotations

import asyncio
import atexit
import os
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from sqlalchemy import and_, delete, exists, func, or_, select
from sqlalchemy.orm import selectinload

from app.analysis import llm_client, release_surprise
from app.analysis.cue_rules import detect_category, detect_importance
from app.analysis.economic_impact import (
    CalendarSignal,
    signals_for_events,
    to_calendar_summary,
)
from app.analysis.cue_rules import detect_category, detect_importance
from app.analysis.economic_impact import (
    headline as calendar_headline,
)
from app.analysis.event_deduplication import EventDeduplicator
from app.analysis.fj_sessions import (
    FINANCIAL_JUICE_SOURCE,
    is_fj_session_report_row,
    session_report_asset_allowed,
)
from app.analysis.news_classifier import analyze_article, is_section_b_verdict
from app.analysis.sentiment_engine import WeightedSignal, remember_bias
from app.analysis.sentiment_engine import compute_timeframes
from app.analysis.signal_factory import build_bleed_signal, build_signal
from app.config import settings
from app.database import session_scope
from app.ingestion.base import RawArticle
from app.ingestion.economic_calendar import fetch_calendar
from app.ingestion.news_fetcher import fetch_all_news
from app.logging_conf import get_logger
from app.market import market_prep, market_wrap
from app.market import regime as regime_mod
from app.market.session_detector import (
    detect_session,
    session_relevance,
    asset_session_multiplier,
)
from app.models.db_models import (
    ArticleEvent,
    AssetImpact,
    DroppedArticle,
    NewsArticle,
    NewsEvent,
    PipelineRun,
    SentimentSnapshot,
)
from app.models.enums import (
    Asset,
    Direction,
    EconomicImportance,
    ImpactStrength,
    NewsCategory,
    ReportKind,
    SessionName,
)
from app.services.bias_snapshots import AssetVerdict
from app.utils import timeutils as T
from app.utils.timestamp_parse import (
    age_hours,
    parse_timestamp,
    within_max_age,
    within_rolling_window,
)

log = get_logger(__name__)

# Shared across runs so dedup survives within a process session.
_dedup = EventDeduplicator()
# Boot reseed latch: the index is rebuilt from the DB exactly once per process
# (STEP 9.2), not on every 180s tick.
_dedup_seeded = False
_last_update: datetime | None = None
_last_successful_tick: str | None = None
_news_since_update = 0
_running = False
_last_regime = None  # RegimeAssessment from the most recent recompute
# Economic-calendar signals from the most recent fetch, shared with the API.
_calendar_signals: list[CalendarSignal] = []
# The raw calendar events behind those signals. Kept separately because the
# imminent-release EVENT RISK warning must see un-released events too, even
# though only RELEASED prints become signals (calendar_include_upcoming).
_calendar_events: list = []

# Down-weight news that duplicates a calendar release.
CALENDAR_NEWS_DUP_FACTOR = 0.35
# Session-aware global equity card from the most recent recompute (NOW-only).
_last_equity_card: dict | None = None
_last_equity_region_cards: dict[str, dict] | None = None
_PRECOMPUTED_LLM: ContextVar[dict[str, tuple] | None] = ContextVar("_PRECOMPUTED_LLM", default=None)
_SUPPRESSED_TODAY_GUIDS: ContextVar[set[str] | None] = ContextVar("_SUPPRESSED_TODAY_GUIDS", default=None)
# The weighted signals that produced it, kept so the API can re-score the
# equity card the instant a session opens without waiting for the next tick.
# A session boundary must not cost a full poll interval (180s) of a stale
# region/title/bias on the card.
_last_equity_signals: list = []

# Cached health metrics - written by the pipeline, read by /api/health without
# touching the database so the endpoint stays instant even while a tick runs.
_health_metrics: dict = {
    "last_article_utc": None,
    "last_snapshot_utc": None,
    "per_source": {},
}

# Tick start time for hung-tick detection
_tick_started_at: datetime | None = None

# Maximum tick duration before considering it hung (10 minutes)
MAX_TICK_DURATION_SECONDS = 600

# No successful tick in this many minutes => the API reports the pipeline as
# STALE (degraded). Lives next to the state it evaluates so /api/health and
# the /api/dashboard payload builder can never drift apart on freshness.
HEALTH_STALE_MINUTES = 15

# Hard cap on LLM classifications started within a single tick. Beyond this the
# classifier falls back to deterministic heuristics, keeping every tick under
# the ~120s budget even when the LLM endpoint is degraded.
LLM_BATCH_LIMIT = 15

# Background LLM worker: processes queued articles asynchronously so the cycle
# never waits on the model. The cycle saves a heuristic (keyword) result and
# queues the article; the worker calls the LLM and replaces the provisional
# verdict. Never counted twice - stats are recorded once when the LLM result
# lands.
_LLM_WORKER_QUEUE: asyncio.Queue | None = None
_LLM_WORKER_TASK: asyncio.Task | None = None
_LLM_WORKER_STARTED = False

# Source-quality tiers, ordered best-first. The priority sort below uses this to
# rank a batch before the LLM cap is applied, so the 15 most trustworthy /
# freshest articles get model attention and the tail falls back to heuristics.
_SOURCE_QUALITY_RANK = {
    "TIER_1_OFFICIAL": 0,
    "TIER_2_MAJOR": 1,
    "TIER_3_CRYPTO": 2,
    "TIER_4_OTHER": 3,
}


def _make_aware(dt: datetime | None) -> datetime | None:
    """Force a datetime to aware UTC before it touches the database.

    SQLite strips ``tzinfo`` on write and read, so a naive timestamp stored
    today comes back naive tomorrow and every downstream subtraction against an
    aware clock raises TypeError. This guard makes the write path safe by
    construction instead of relying on every caller to remember.
    """
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def _safe_int_setting(name: str, default: int) -> int:
    val = getattr(settings, name, default)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return default
    return int(val)


def _fresh_cutoff_seconds() -> float:
    return max(60.0, float(_safe_int_setting("llm_queue_expiry_minutes", 120)) * 60.0)


def _is_stale_for_llm(published: datetime | None, now_utc: datetime) -> bool:
    if published is None:
        return False
    return (now_utc - _make_aware(published)).total_seconds() > _fresh_cutoff_seconds()


_PRIORITY_IMPORTANCE_RANK = {
    EconomicImportance.VERY_HIGH: 0,
    EconomicImportance.HIGH: 1,
    EconomicImportance.MEDIUM: 2,
    EconomicImportance.LOW: 3,
}


def _priority_sort_articles(articles: list, *, now: datetime | None = None) -> list:
    """
    Sort a fetched batch so fresh high-impact articles reach the LLM cap first.

    Order, in priority:
      1. freshness      - within the LLM freshness window before stale backlog.
      2. est_importance - VERY_HIGH / HIGH cues before MEDIUM / LOW chatter.
      3. source_quality - TIER_1_OFFICIAL first, then TIER_2_MAJOR, etc.
      4. published_at   - newest first (parsed from published_raw).
      5. title          - stable tiebreaker so the sort is deterministic.
    """
    ref_now = _make_aware(now) if now is not None else T.now_utc()
    ref_epoch = ref_now.timestamp()
    cutoff_sec = _fresh_cutoff_seconds()

    def _key(art):
        title = getattr(art, "title", "") or ""
        quality_rank = _SOURCE_QUALITY_RANK.get(
            (getattr(art, "source_quality", "") or "").upper(), 99)
        published = getattr(art, "published_raw", None)
        try:
            pub_ts = _parse_timestamp_rank(published)
        except Exception:
            pub_ts = 0.0
        is_stale = 0 if (pub_ts > 0.0 and (ref_epoch - pub_ts) <= cutoff_sec) else 1
        cat = detect_category(title)
        imp = detect_importance(title, cat)
        # Central bank decisions rank at least as high as a signal or preview
        # of one: a CENTRAL_BANK headline sorts at VERY_HIGH level even when
        # detect_importance returns only HIGH (e.g. "Fed holds rates steady").
        if cat is NewsCategory.CENTRAL_BANK:
            imp_rank = 0  # VERY_HIGH
        else:
            imp_rank = _PRIORITY_IMPORTANCE_RANK.get(imp, 2)
        ts_rank = -pub_ts if pub_ts > 0.0 else 999.0
        return (is_stale, imp_rank, quality_rank, ts_rank, title.lower())

    return sorted(articles, key=_key)


def _parse_timestamp_rank(value: str | None) -> float:
    """
    A sort key for a raw publication timestamp: higher = more recent.

    Prefers an ISO-8601 string (the shape every source emits). Falls back to a
    numeric epoch so a bare-number timestamp still sorts rather than raising.
    """
    if not value:
        return 0.0
    text = str(value).strip()
    try:
        return float(datetime.fromisoformat(text).timestamp())
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return 0.0

# ONE-SHOT LLM POLICY: articles are classified at MOST ONCE.
#
# The backlog re-classification loop that used to live here (re-sending up to
# 5 previously-heuristic articles per tick) is GONE. It re-sent rows the
# ingest path had already judged, and it re-classified them WITHOUT the
# one-shot fate rule - a row it called LOW would have stayed in the feed
# instead of being deleted and suppressed. The single LLM call an article
# gets is the one at ingest (see ``_ingest_article``), where the verdict also
# decides whether the row is stored in Section B or deleted.
#
# ``overnight.classify_articles`` keeps its catch-up pass for rows the
# pipeline never got a model verdict for (batch cap / circuit breaker), and
# applies the same keep-or-delete rule when it judges them.


def _current_market_day_key() -> str:
    """The market-local trading day as the suppression table's key."""
    return T.market_today().isoformat()


def _final_weight_key(signal) -> tuple:
    """Content identity of a signal for post-cluster final_weight routing."""
    return (
        signal.asset,
        signal.title,
        signal.direction,
        signal.published_at,
        signal.event_key,
        signal.cluster_id,
    )


def seed_dedup_index_from_db(session) -> int:
    """
    Rebuild the in-process dedup index from stored headlines (STEP 9.2).

    A restart starts with an empty ``EventDeduplicator``, which would admit
    today's headlines as brand-new events and double-count them. This reseed is
    latched by ``_dedup_seeded`` so it runs exactly once per process.

    Rows without a ``published_at_utc`` cannot be placed in the 12h prune
    window, so they are skipped rather than seeded with a bogus timestamp.
    Returns the number of titles seeded.
    """
    global _dedup_seeded
    if _dedup_seeded:
        return 0

    rows = session.execute(
        select(NewsArticle.title)
        .where(
            NewsArticle.published_at_utc.is_not(None),
            NewsArticle.is_today.is_(True),
        )
        .order_by(NewsArticle.id)
    ).scalars().all()

    titles = [t for t in rows if t]
    if titles:
        # Use one clock for the whole rebuild: the tick clock. Individual seed
        # rows keep their own stored timestamps only for overlap scoring;
        # the window is absolute from here.
        _dedup.seed_from_titles(titles, T.now_utc())

    _dedup_seeded = True
    return len(titles)


def _load_suppressed_today_guids(session) -> set[str]:
    return {
        g for (g,) in session.execute(
            select(DroppedArticle.guid).where(
                DroppedArticle.dropped_day == _current_market_day_key(),
            )
        ).all()
    }


def _guid_suppressed(session, guid: str) -> bool:
    """
    True when this guid was deleted earlier TODAY under the one-shot policy.

    The check that makes "never comes back" real. ``news_article`` is deduped
    on ``guid``, so once a dropped article's row is gone the guid looks brand
    new on the next feed poll; without this the engine would pay for the same
    headline and delete it again on every tick.

    Scoped to the current trading day, so a new day re-admits the story.
    """
    cached = _SUPPRESSED_TODAY_GUIDS.get()
    if cached is not None:
        return guid in cached
    found = session.scalar(
        select(DroppedArticle.dropped_day).where(
            DroppedArticle.guid == guid,
            DroppedArticle.dropped_day == _current_market_day_key(),
        )
    )
    return found is not None


def _drop_low_impact_article(session, row, analysis,
                             stats: "IngestStats | None" = None) -> None:
    """
    Delete one low-impact article and suppress its guid for the trading day.

    Called from every path that has just obtained a MEDIUM/LOW verdict from a
    real model call (the ingest path in ``_ingest_article`` and the overnight
    catch-up pass). Deleting the ``NewsArticle`` row cascades its
    ``asset_impact`` and ``article_event`` links (both declare
    ``cascade="all, delete-orphan"``), and no ``NewsEvent`` cluster is created
    for it here at all.

    The suppression row is flushed in the same transaction, so a second copy of
    the same story inside the same tick is already covered.

    ``stats`` may be None for callers that keep their own tally (the overnight
    pass); the row is deleted and suppressed either way.
    """
    if stats is not None:
        stats.llm_new_dropped_low += 1
        # A deleted article was still processed: new_today counts articles the
        # pipeline judged this tick, not only the ones it kept.
        stats.new_today += 1
    log.info(
        "ONE-SHOT DROP: %r guid=%s importance=%s mode=%s - deleted and "
        "suppressed for trading day %s",
        (row.title or "")[:80], row.guid, analysis.importance.value,
        analysis.mode, _current_market_day_key(),
    )
    session.delete(row)
    # MERGE, not add: the same guid can be condemned on two different trading
    # days while its first suppression row is still inside the retention
    # window. A plain INSERT would then break the guid primary key; a merge
    # simply refreshes the row to the new day.
    session.merge(DroppedArticle(
        guid=row.guid,
        dropped_day=_current_market_day_key(),
        title=(row.title or "")[:300],
        source=row.source or "",
        importance=analysis.importance.value,
        llm_used=bool(row.llm_used),
    ))
    session.flush()


def runtime_state() -> dict:
    return {
        "running": _running,
        "last_updated": T.stamp() if _last_update else None,
        "last_successful_tick": _last_successful_tick,
        "new_news_since_last_update": _news_since_update,
        "regime": _last_regime,
        "health_metrics": _health_metrics,
        "tick_started_at": _tick_started_at.isoformat() if _tick_started_at else None,
    }


def compute_stale(
    stale_after_minutes: int = HEALTH_STALE_MINUTES,
) -> tuple[bool, str | None]:
    """Single source of truth for pipeline freshness (STALE / DEGRADED).

    Reads only in-memory state (no DB, no lock), so it is cheap enough for
    ``/api/health`` to call while a tick holds the SQLite write lock.

    A freshly restarted process has ``last_successful_tick = None`` until
    its first tick completes. ``/api/health`` has always treated "a tick is
    running and is not hung" as healthy in that window; the dashboard
    payload builder used its own inline rule that did NOT, so every restart
    flashed a red STALE banner for the first few minutes of legitimate
    work. Both callers now share this helper, so they can never disagree.

    Returns ``(stale, stale_reason)`` where reason is one of
    ``tick_hung`` / ``no_successful_tick`` / ``no_tick_completed`` /
    ``parse_error`` (stale) or ``None`` (healthy).
    """
    state = runtime_state()
    tick_running = state.get("running", False)
    tick_started = state.get("tick_started_at")
    last_poll_ok = state.get("last_successful_tick")

    # A tick running past the hard cap is hung. The scheduler has
    # max_instances=1, so a hung tick also blocks every future tick - it is
    # stale no matter how fresh the last completed tick was.
    if tick_running and tick_started:
        try:
            tick_start_dt = datetime.fromisoformat(tick_started)
            tick_age = datetime.now(timezone.utc) - tick_start_dt
            if tick_age > timedelta(seconds=MAX_TICK_DURATION_SECONDS):
                return True, "tick_hung"
        except (ValueError, TypeError):
            pass

    if last_poll_ok:
        try:
            last_dt = datetime.fromisoformat(last_poll_ok)
            age = datetime.now(timezone.utc) - last_dt
            if age > timedelta(minutes=stale_after_minutes):
                return True, "no_successful_tick"
            return False, None
        except (ValueError, TypeError):
            return True, "parse_error"

    # No tick has ever completed in this process. If one is running right now
    # (and is not hung, per the check above) the startup tick is still in
    # flight - that is normal startup, not staleness.
    if tick_running:
        return False, None
    return True, "no_tick_completed"


def last_successful_tick() -> str | None:
    """ISO timestamp of the most recent tick that finished without raising."""
    return _last_successful_tick


def get_health_metrics() -> dict:
    """Snapshot of cached health data (no DB hit required)."""
    return dict(_health_metrics)


def reset_running_flag() -> None:
    """Unstick the pipeline if a previous process was killed mid-tick.

    Called from atexit so a SIGTERM/SIGKILL from the watchdog does not leave
    the in-process flag stuck on ``True`` for the NEXT process in the same
    worktree (e.g. a long-running test worker).  Each fresh process starts with
    ``_running`` already False, but the handler makes that invariant explicit
    and visible to any in-process caller.
    """
    global _running
    if _running:
        log.info("Resetting _running flag on process exit")
        _running = False


def check_and_release_hung_tick() -> bool:
    """
    Check if the current tick has exceeded MAX_TICK_DURATION_SECONDS.
    If so, release the running flag and return True.
    Returns False if no tick is running or tick is within time limit.
    """
    global _running, _tick_started_at
    if not _running or _tick_started_at is None:
        return False
    elapsed = (T.now_utc() - _tick_started_at).total_seconds()
    if elapsed > MAX_TICK_DURATION_SECONDS:
        log.warning("Tick hung for %.0fs (limit %ds) - releasing running flag",
                    elapsed, MAX_TICK_DURATION_SECONDS)
        _running = False
        _tick_started_at = None
        return True
    return False


atexit.register(reset_running_flag)


def reset_counter() -> None:
    """Called by the API so 'new since last update' tracks the dashboard view."""
    global _news_since_update
    _news_since_update = 0


def _parse_article_time(art: RawArticle) -> tuple[datetime | None, datetime | None, str | None]:
    published, label = parse_timestamp(art.published_raw)
    updated, _ = parse_timestamp(art.updated_raw)
    return published, updated, label


def _is_update_article(published: datetime | None, updated: datetime | None) -> bool:
    """
    Section 19: an old article re-stamped today is NOT automatically a new event.

    If the source bumped the item within UPDATE_WINDOW_HOURS of its original
    publication, it is flagged as an update.
    """
    if published is None or updated is None:
        return False
    delta_h = abs((updated - published).total_seconds()) / 3600.0
    return delta_h <= settings.update_window_hours


@dataclass
class IngestStats:
    fetched: int = 0
    new_today: int = 0
    rejected: int = 0
    duplicates: int = 0
    # New-article LLM outcomes (sum must equal new_today)
    llm_new_ok: int = 0
    llm_new_failed: int = 0
    llm_new_skipped_batch: int = 0
    llm_new_skipped_breaker: int = 0
    llm_new_skipped_prefilter: int = 0
    llm_queue_upgraded: int = 0
    llm_queue_expired: int = 0
    # One-shot policy: the model DID judge it and the verdict was MEDIUM /
    # LOW, so the article was deleted and suppressed for the trading day.
    llm_new_dropped_low: int = 0
    # Articles skipped without any model call because their guid was already
    # suppressed earlier today (a source re-serving a dropped story).
    skipped_dropped: int = 0
    # Backlog re-classification - RETIRED with the one-shot policy. The fields
    # stay (schema back-compat, always 0) so no reader has to change today.
    llm_backlog_ok: int = 0
    llm_backlog_failed: int = 0
    llm_backlog_reclassified: int = 0
    calendar_events: int = 0
    calendar_signals: int = 0
    skipped_unroutable: int = 0
    # FJ session-report impacts dropped at signal build because the asset is
    # not on the allowlist (gold / silver / bitcoin). The article row stays in
    # the database for the FinancialJuice five-box section - only its effect on
    # those cards is removed.
    skipped_fj_session: int = 0
    errors: list[str] = field(default_factory=list)
    purged: dict = field(default_factory=dict)

    def verify_new_article_counters(self) -> bool:
        """Assert that the five new-article LLM buckets sum to new_today.

        The buckets are mutually exclusive: each new article is counted in
        exactly one of llm_new_ok / llm_new_failed / llm_new_skipped_breaker /
        llm_new_skipped_batch / llm_new_dropped_low. Their sum must therefore
        equal new_today exactly.

        ``llm_new_dropped_low`` is the one-shot fate rule: a model verdict of
        MEDIUM/LOW impact is still a verdict, and the article still counts -
        it just counts as DELETED.
        """
        total = (self.llm_new_ok + self.llm_new_failed +
                 self.llm_new_skipped_batch +
                 self.llm_new_skipped_breaker +
                 self.llm_new_skipped_prefilter +
                 self.llm_new_dropped_low)
        return total == self.new_today


def _importance_weight(importance: EconomicImportance) -> float:
    return {
        EconomicImportance.VERY_HIGH: 1.0,
        EconomicImportance.HIGH: 0.70,
        EconomicImportance.MEDIUM: 0.42,
        EconomicImportance.LOW: 0.18,
    }.get(importance, 0.42)


async def _is_fj_session_report(art: RawArticle) -> bool:
    """True when this article is one of the five FinancialJuice session reports.

    Imported lazily so the analysis layer stays free of any pipeline dependency.
    """
    from app.analysis.fj_sessions import (
        classify_fj_session,
        is_financial_juice,
    )

    if not is_financial_juice(art.source):
        return False
    return classify_fj_session(art.title or "", art.body or "") is not None


def _is_fj_session_report_sync(art: RawArticle) -> bool:
    """Synchronous twin of ``_is_fj_session_report`` for use in the ingest loop.

    ``classify_fj_session`` is pure-Python, so no await is needed; the async
    wrapper exists only to keep the public surface consistent.
    """
    from app.analysis.fj_sessions import (
        classify_fj_session,
        is_financial_juice,
    )

    if not is_financial_juice(art.source):
        return False
    return classify_fj_session(art.title or "", art.body or "") is not None


def _fj_session_report_is_admissible(published: datetime,
                                    now: datetime | None = None) -> bool:
    """
    Admit a FinancialJuice session report on the INDIAN trading date.

    The general TODAY filter is anchored to MARKET_TIMEZONE (America/New_York)
    because the sentiment engine trades US hours. FJ session reports are not
    aligned to those hours: the Asia wrap lands around 11:00 IST (01:00 EDT,
    same day) but the US wrap lands ~01:05 IST, which is 15:35 EDT on the
    PREVIOUS day. Applying the market-timezone filter therefore threw the US
    wrap away every single evening - the report was published, scraped and
    then discarded before it could ever reach the FJ section.

    Only the IST date decides admission here, mirroring the rule the FJ
    section itself applies when rendering (today, plus one lookback day for
    the US Market Wrap). Nothing else about the TODAY filter changes, and no
    non-FJ article is affected.

    ``now`` is injectable so the test suite can pin "today" instead of
    depending on the wall clock. It defaults to the real clock in production,
    so behaviour is unchanged.
    """
    from app.analysis.fj_sessions import india_date_of, india_today

    report_date = india_date_of(published)
    if report_date is None:
        return False
    age_days = (india_today(now) - report_date).days
    return 0 <= age_days <= 1


def _prefilter_skip_reason(art: RawArticle, dedupe, is_fj: bool) -> str | None:
    """Return skip reason when an article does not need an LLM call."""
    if is_fj:
        return None
    from app.analysis.event_clustering import is_correction_or_retraction

    if is_correction_or_retraction(art.title):
        return None
    if not dedupe.is_new_event:
        return "duplicate"
    from app.analysis import text_quality as tq
    from app.analysis.news_classifier import heuristic_analyze
    from app.analysis.transmission_map import EventType, detect_event_types

    text = f"{art.title} {art.body}".strip()
    h = heuristic_analyze(art.title, art.body)
    has_ev = any(
        e is not EventType.GENERAL_MACRO
        for e in detect_event_types(text, h.category)
    )
    if tq.is_pure_price_derived(text, has_news_event=has_ev) and not h.assets:
        return "irrelevant"
    if h.category is NewsCategory.OTHER and not h.assets:
        return "irrelevant"
    return None


def compute_llm_fallback_metrics(session) -> dict:
    """Return today's LLM fallback percentage and queue counts (non-FJ news)."""
    try:
        rows = session.execute(
            select(NewsArticle.source, NewsArticle.analysis_mode, NewsArticle.analysis_note)
            .where(news_day_predicate())
        ).all()
    except Exception:
        return {"total": 0, "fallback": 0, "queued": 0, "pct": 0.0}

    from app.analysis.fj_sessions import FINANCIAL_JUICE_SOURCE
    total = fallback = queued = 0
    for src, mode, note in rows:
        flat = "".join(ch for ch in (src or "").lower() if ch.isalnum())
        if FINANCIAL_JUICE_SOURCE in flat and "session" in (note or "").lower():
            continue
        total += 1
        if str(mode or "heuristic").lower() != "llm":
            fallback += 1
            low_note = (note or "").lower()
            if "queued for llm" in low_note or "batch cap reached" in low_note:
                queued += 1
    pct = round(100.0 * fallback / total, 1) if (total > 0 and settings.has_llm) else 0.0
    return {"total": total, "fallback": fallback, "queued": queued, "pct": pct}


_QUEUE_IMPORTANCE_RANK = {
    "VERY_HIGH": 0,
    "HIGH": 1,
    "MEDIUM": 2,
    "LOW": 3,
}


def _queue_priority_key(row: NewsArticle):
    """Order active queued rows with fresh high-impact news first."""
    imp_rank = _QUEUE_IMPORTANCE_RANK.get(str(row.importance or "MEDIUM").upper(), 2)
    src_rank = _SOURCE_QUALITY_RANK.get(str(row.source_quality or "").upper(), 99)
    rel_rank = -float(row.relevance_score or 0.0)
    ts_rank = (
        -row.published_at_utc.replace(tzinfo=None).timestamp()
        if row.published_at_utc is not None else 0.0
    )
    return (imp_rank, src_rank, rel_rank, ts_rank)


async def _process_llm_overflow_queue(session, stats: IngestStats, budget: int) -> int:
    """Expire stale queued items, then upgrade fresh high-impact queued rows first."""
    candidates = session.scalars(
        select(NewsArticle)
        .where(news_day_predicate())
        .where(NewsArticle.analysis_mode != "llm")
        .where(
            or_(
                NewsArticle.analysis_note.ilike("%queued for llm%"),
                NewsArticle.analysis_note.ilike("%batch cap reached%"),
            )
        )
    ).all()
    if not candidates:
        return 0

    now_naive = T.now_utc().replace(tzinfo=None)
    max_age_min = max(1, int(getattr(settings, "llm_queue_expiry_minutes", 120)))
    active: list[NewsArticle] = []
    expired = 0
    for row in candidates:
        pub = row.published_at_utc
        age_min = (
            (now_naive - pub.replace(tzinfo=None)).total_seconds() / 60.0
            if pub is not None else float(max_age_min + 1)
        )
        if age_min >= max_age_min:
            row.analysis_note = f"LLM queue expired (stale >{max_age_min}m); heuristic kept."
            stats.llm_queue_expired += 1
            expired += 1
        else:
            active.append(row)

    if budget <= 0 or not settings.has_llm or llm_client.circuit_breaker().is_open:
        if expired:
            session.flush()
        return 0

    active.sort(key=_queue_priority_key)
    candidates = active[:budget]
    upgraded = 0
    current_session = detect_session()
    for row in candidates:
        if llm_client.circuit_breaker().is_open:
            break
        analysis, llm_ok, skip_reason = await analyze_article(row.title, row.body)
        if not llm_ok:
            if skip_reason != "circuit_breaker":
                row.analysis_note = analysis.note
            continue

        is_fj = is_fj_session_report_row(row)
        if not is_fj and not is_section_b_verdict(analysis, llm_used=True):
            _drop_low_impact_article(session, row, analysis, stats=None)
            stats.llm_queue_upgraded += 1
            upgraded += 1
            continue

        event_id = session.scalar(
            select(ArticleEvent.event_id).where(ArticleEvent.article_id == row.id)
        )
        # Remove provisional keyword impacts before writing LLM impacts (no double counting).
        session.execute(delete(AssetImpact).where(AssetImpact.article_id == row.id))

        row.category = analysis.category.value
        row.importance = analysis.importance.value
        row.report_kind = analysis.report_kind.value
        row.verification = analysis.verification.value
        row.relevance_score = analysis.relevance_score
        row.analysis_mode = analysis.mode
        row.analysis_note = analysis.note
        row.llm_used = True
        for asset_analysis in analysis.assets:
            session.add(
                AssetImpact(
                    article_id=row.id,
                    event_id=event_id,
                    asset=asset_analysis.asset.value,
                    direction=asset_analysis.direction.value,
                    strength=asset_analysis.strength.value,
                    relevance=asset_analysis.relevance,
                    persistence=asset_analysis.persistence,
                    reason=asset_analysis.reason,
                    transmission=asset_analysis.transmission,
                    metal_character=asset_analysis.metal_character,
                    speaker_tier=asset_analysis.speaker_tier,
                    session=current_session.value,
                    importance_weight=_importance_weight(analysis.importance),
                )
            )
        stats.llm_queue_upgraded += 1
        upgraded += 1
    if upgraded or expired:
        session.flush()
    return upgraded


async def _ingest_article(art: RawArticle, session, stats: IngestStats,
                          use_llm: bool = True,
                          allow_prefilter: bool = False,
                          llm_slot_used: list | None = None):
    """Apply the TODAY filter, classify, cluster and store one article.

    ONE-SHOT: this is the only place an article is ever classified, and the
    verdict also decides its fate - HIGH/VERY_HIGH impact is stored in the
    Section B feed, MEDIUM/LOW is deleted here and suppressed for the rest of
    the trading day (``_drop_low_impact_article`` / ``_guid_suppressed``).
    """
    published, updated, tz_label = _parse_article_time(art)
    is_fj = _is_fj_session_report_sync(art)

    # --- ONE-SHOT SUPPRESSION ---
    # A guid deleted earlier today is skipped before ANY work is done: no
    # model call, no row, no counters. FinancialJuice session reports are
    # never dropped by the policy, so they are never suppressed either.
    if not is_fj and _guid_suppressed(session, art.guid):
        stats.skipped_dropped += 1
        log.debug("ONE-SHOT SKIP (suppressed today): %r guid=%s",
                  (art.title or "")[:80], art.guid)
        return None

    # --- ROLLING-WINDOW FILTER (improvement item 3) ---
    # Replaces the "same market-timezone calendar date" gate. Admitting news on
    # RECENCY rather than on which calendar day it landed in means the overnight
    # US wrap (~01:05 IST) passes on age alone, so the old FinancialJuice / IST
    # date carve-out below is no longer needed for ordinary headline flow.
    if published is None:
        stats.rejected += 1
        if is_fj:
            log.info("FJ-SESSION REJECT (no published time): %r", art.title[:80])
        return None
    now_ref = T.now_utc()
    if not within_rolling_window(published, now=now_ref) or not within_max_age(published, now=now_ref):
        stats.rejected += 1
        if is_fj:
            log.info(
                "FJ-SESSION REJECT (outside window): %r published=%s age_h=%.1f "
                "rolling=%s max_age=%s",
                art.title[:80], published,
                (published - now_ref).total_seconds() / 3600.0,
                within_rolling_window(published, now=now_ref), within_max_age(published, now=now_ref),
            )
        return None
    if is_fj:
        # Session reports still get their own IST-date rule on top, because a
        # US wrap published ~15:35 ET the previous day must be able to appear on
        # the Indian trading date the dashboard renders it under.
        if not _fj_session_report_is_admissible(published):
            stats.rejected += 1
            log.info(
                "FJ-SESSION REJECT (not IST-admissible): %r published=%s",
                art.title[:80], published,
            )
            return None
        log.info(
            "FJ-SESSION ADMITTED: %r guid=%s published=%s",
            art.title[:80], art.guid, published,
        )

    # --- EVENT DEDUPLICATION (section 16) ---
    # STEP 9.1: pass the tick's clock, so the prune window is absolute rather
    # than the incoming article's own timestamp drifting it forward.
    now_utc = T.now_utc()
    dedupe = _dedup.match(art.title, published, now=now_utc)
    if is_fj:
        log.info(
            "FJ-SESSION DEDUP: %r -> event_key=%s is_new=%s score=%.2f",
            art.title[:80], dedupe.event_key, dedupe.is_new_event, dedupe.score,
        )

    row = NewsArticle(
        guid=art.guid,
        source=art.source,
        source_quality=art.source_quality,
        url=art.url,
        title=art.title,
        body=(art.body or "")[: settings.article_fetch_max_chars],
        summary=art.summary or "",
        published_at_utc=_make_aware(published),
        published_tz_label=tz_label,
        updated_at_source=_make_aware(updated),
        is_today=True,
        is_updated_article=_is_update_article(published, updated),
    )

    # --- NLP / LLM ANALYSIS ---
    # Commit the article row BEFORE contacting the LLM endpoint. A live
    # SQLite write transaction blocks every other writer (the watchdog's
    # legacy-snapshot migration on restart included), and a slow or
    # rate-limited LLM endpoint would hold that lock for minutes.
    # expire_on_commit=False keeps the ORM object usable; session.merge
    # re-attaches it for the field updates below.
    session.add(row)
    session.flush()
    session.commit()
    row = session.merge(row)
    prefilter_kind = _prefilter_skip_reason(art, dedupe, is_fj) if allow_prefilter else None
    if (
        prefilter_kind is None
        and allow_prefilter
        and use_llm
        and not is_fj
        and _is_stale_for_llm(published, now_utc)
    ):
        prefilter_kind = "stale"

    # Always compute a heuristic (keyword) result first - this is the
    # provisional verdict the dashboard shows immediately.
    from app.analysis.news_classifier import heuristic_analyze
    heuristic_result = heuristic_analyze(art.title, art.body)

    llm_ok = False
    effective_use_llm = False

    if prefilter_kind is not None:
        if prefilter_kind == "stale":
            # Stale backlog is queued for background LLM (not skipped outright)
            # so the overflow queue can pick it up later.
            heuristic_result.note = "Stale backlog queued for LLM; heuristic provisional."
            skip_reason = "batch_cap"
        elif prefilter_kind == "duplicate":
            heuristic_result.note = "Duplicate event skipped LLM; heuristic used."
            skip_reason = "prefilter"
        else:  # "irrelevant"
            heuristic_result.note = "Irrelevant/pure-price item skipped LLM; heuristic used."
            skip_reason = "prefilter"
        analysis = heuristic_result
    elif use_llm:
        # Passed prefilter and LLM is enabled: attempt a synchronous model call.
        # When called from run_once, use_llm=False after the batch cap so the
        # cycle never blocks on more than LLM_BATCH_LIMIT model calls.
        try:
            if llm_slot_used is not None:
                llm_slot_used.append(True)
            analysis, llm_ok, skip_reason = await analyze_article(art.title, art.body)
        except Exception:  # noqa: BLE001 - fallback is mandatory
            analysis = heuristic_result
            llm_ok = False
            skip_reason = "error"
        effective_use_llm = llm_ok
    else:
        # LLM disabled or cycle mode: queue for background LLM.
        heuristic_result.note = "Queued for LLM; heuristic provisional."
        skip_reason = "batch_cap"
        analysis = heuristic_result
    for asset_analysis in getattr(analysis, "assets", ()):
        asset_analysis.market_label = T.market_status_label(asset_analysis.asset, published)

    # --- ONE-SHOT FATE: keep in Section B, or delete and suppress ---
    # Decided BEFORE the outcome bucket is chosen, so the buckets stay
    # mutually exclusive: a dropped article is counted in exactly one of them
    # (llm_new_dropped_low), never also in llm_new_ok / llm_new_failed.
    # Runs before any event/impact row is created, so a dropped article leaves
    # no cluster behind. Exempt: the FinancialJuice session reports (Section A)
    # are the prep/wrap boxes, not news, and the policy does not apply.
    from app.analysis.event_clustering import is_correction_or_retraction

    if (
        not is_fj
        and not is_correction_or_retraction(art.title)
        and not is_section_b_verdict(analysis, llm_used=llm_ok)
    ):
        _drop_low_impact_article(session, row, analysis, stats)
        return None

    if skip_reason == "prefilter":
        stats.llm_new_skipped_prefilter += 1
    elif llm_ok:
        stats.llm_new_ok += 1
    elif skip_reason == "circuit_breaker":
        stats.llm_new_skipped_breaker += 1
    elif skip_reason == "batch_cap":
        # Queued for background LLM - provisional heuristic result stored.
        stats.llm_new_skipped_batch += 1
    else:
        # LLM error/timeout/no-key - heuristic kept, counted as failed.
        stats.llm_new_failed += 1

    row.category = analysis.category.value
    row.importance = analysis.importance.value
    row.report_kind = analysis.report_kind.value
    row.verification = analysis.verification.value
    row.relevance_score = analysis.relevance_score
    row.analysis_mode = analysis.mode
    row.analysis_note = analysis.note
    row.llm_used = llm_ok

    session.flush()

    # --- EVENT CLUSTERING ---
    event = session.scalar(
        select(NewsEvent).where(NewsEvent.event_key == dedupe.event_key)
    )
    if event is None:
        event = NewsEvent(
            event_key=dedupe.event_key,
            canonical_headline=dedupe.canonical_title,
            summary=analysis.event_summary,
            category=analysis.category.value,
            importance=analysis.importance.value,
            verification=analysis.verification.value,
            first_seen_utc=_make_aware(published),
            last_updated_utc=_make_aware(published),
            article_count=1,
        )
        session.add(event)
        session.flush()
    else:
        event.article_count += 1
        event.last_updated_utc = _make_aware(published)
        event.confirmed_by_followup = True
        rank = {EconomicImportance.LOW: 0, EconomicImportance.MEDIUM: 1,
                EconomicImportance.HIGH: 2, EconomicImportance.VERY_HIGH: 3}
        if rank.get(analysis.importance, 0) > rank.get(
                EconomicImportance(event.importance), 0):
            event.importance = analysis.importance.value

    session.add(ArticleEvent(article_id=row.id, event_id=event.id,
                             similarity=dedupe.score))
    if not dedupe.is_new_event:
        stats.duplicates += 1

    # --- ASSET IMPACT ---
    current_session = detect_session()
    for asset_analysis in analysis.assets:
        session.add(
            AssetImpact(
                article_id=row.id,
                event_id=event.id,
                asset=asset_analysis.asset.value,
                direction=asset_analysis.direction.value,
                strength=asset_analysis.strength.value,
                relevance=asset_analysis.relevance,
                persistence=asset_analysis.persistence,
                reason=asset_analysis.reason,
                transmission=asset_analysis.transmission,
                metal_character=asset_analysis.metal_character,
                speaker_tier=asset_analysis.speaker_tier,
                session=current_session.value,
                importance_weight=_importance_weight(analysis.importance),
            )
        )

    stats.new_today += 1
    return row


def _last_signal_age_min(signals, now: datetime) -> float | None:
    """
    Minutes since the NEWEST signal that actually carried weight.

    "Carried weight" means a signal that survived ``_signal_weight``'s decay
    floor - a headline already decayed to zero is not evidence of a recent
    view, so counting it would make a stale asset look fresh.

    Returns None when the asset has no usable signal at all, which phase 4
    treats as maximally stale and the snapshot log records as NULL.

    Derived from news timestamps only. No price is involved.
    """
    ages = []
    for s in signals:
        if s.published_at is None or s.final_weight <= 0:
            continue
        hours = age_hours(s.published_at, now=now)
        if hours is None:
            continue
        ages.append(max(0.0, float(hours) * 60.0))
    return round(min(ages), 2) if ages else None


def _decision_log():
    """Lazy singleton for the item-11 audit log (never blocks the pipeline)."""
    global _DECISION_LOG
    if _DECISION_LOG is None:
        from app.analysis.decision_log import get_decision_log
        _DECISION_LOG = get_decision_log()
    return _DECISION_LOG


_DECISION_LOG = None


def _price_note(asset: Asset) -> str:
    from app.market.price_data import UNAVAILABLE_NOTE
    if not settings.price_data_enabled:
        return UNAVAILABLE_NOTE
    return "Price module enabled - see price-action panel."


def _calendar_signal_to_weighted(sig: CalendarSignal) -> WeightedSignal:
    """
    Convert one calendar signal into an aggregator input.

    This is what makes the economic calendar count towards the bullish /
    bearish verdict: the same ``WeightedSignal`` shape the news feed produces,
    fed into the same ``compute()`` weighting, so there is exactly one place
    where a direction is decided.
    """
    event = sig.event
    return build_signal(
        asset=sig.asset,
        title=calendar_headline(event, sig),
        direction=sig.direction,
        strength=sig.strength,
        importance=sig.importance,
        published_at=event.when_utc,
        relevance=sig.relevance,
        persistence=sig.persistence,
        # Official statistical releases are primary sources.
        source_quality="TIER_1_OFFICIAL",
        source_name=event.provider,
        # Phase 1: a scheduled print decays on its own category's half-life,
        # same as a news article. Without this it used the 6h default.
        category=sig.profile.category,
        session_multiplier=1.0,
        is_primary=True,
        event_key=event.event_key,
        reason=sig.reason,
        transmission=sig.transmission,
        # Upcoming prints are forward-looking; released prints are facts.
        # This keeps PREP and WRAP honest.
        report_kind=(ReportKind.GENERAL
                     if event.is_released else ReportKind.PREP),
    )


def _suppress_previews(signals: list[WeightedSignal]) -> list[WeightedSignal]:
    """
    Task 5b: When a scheduled release (ACTUAL_DATA) arrives for an indicator,
    earlier preview or forecast headlines for the same indicator family and
    same day stop counting (weight 0). Match by indicator family and date,
    not by exact text.

    Modifies signals in place by setting relevance=0 for suppressed signals.
    """
    from app.analysis.release_surprise import indicator_family
    from app.config import settings

    if not settings.preview_suppression_enabled:
        return signals

    # Collect ACTUAL signals by (indicator_family, date)
    actual_keys = set()
    for s in signals:
        if s.report_kind is ReportKind.ACTUAL:
            family = indicator_family(s.title)
            if family != "unknown":
                date_key = s.published_at.date() if s.published_at else None
                if date_key:
                    actual_keys.add((family, date_key))

    # Suppress PREP/GENERAL signals that match an ACTUAL
    for s in signals:
        if s.report_kind in (ReportKind.PREP, ReportKind.GENERAL):
            family = indicator_family(s.title)
            if family != "unknown":
                date_key = s.published_at.date() if s.published_at else None
                if date_key and (family, date_key) in actual_keys:
                    s.relevance = 0.0  # Weight will be 0 in _signal_weight
                    s.persistence = 0.0  # Extra safety

    return signals


def _downweight_news_duplicating_calendar(signals: list[WeightedSignal]) -> list[WeightedSignal]:
    """
    Down-weight news signals that duplicate a calendar release.

    Calendar signals have a non-empty event_key and published_at <= now.
    For each other signal s with empty event_key, same asset, same direction
    (BULLISH or BEARISH only), same indicator family (and != "unknown"),
    and published within 60 minutes of the calendar signal:
    apply s.relevance *= CALENDAR_NEWS_DUP_FACTOR (once per signal, even
    if several calendar signals match).
    """
    now = datetime.now(timezone.utc)
    from app.analysis.release_surprise import indicator_family

    def _as_aware_utc(dt: datetime) -> datetime:
        """Ensure datetime is timezone-aware UTC for safe comparison."""
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)

    # Collect calendar signals: non-empty event_key, released (published_at <= now)
    calendar_signals = [
        s for s in signals
        if s.event_key and s.published_at and _as_aware_utc(s.published_at) <= now
    ]

    if not calendar_signals:
        return signals

    # Group calendar signals by (asset, family, time window)
    # For each calendar signal, find matching news signals
    downweighted: set[int] = set()

    for cal in calendar_signals:
        cal_family = indicator_family(cal.title)
        if cal_family == "unknown":
            continue

        cal_asset = cal.asset
        cal_direction = cal.direction
        cal_time = cal.published_at

        for i, s in enumerate(signals):
            if i in downweighted:
                continue
            # Skip calendar signals themselves
            if s.event_key:
                continue
            # Same asset
            if s.asset != cal_asset:
                continue
            # Same direction (only BULLISH or BEARISH)
            if s.direction not in (Direction.BULLISH, Direction.BEARISH):
                continue
            if s.direction != cal_direction:
                continue
            # Same indicator family
            s_family = indicator_family(s.title)
            if s_family == "unknown" or s_family != cal_family:
                continue
            # Within 60 minutes
            if s.published_at is None:
                continue
            s_pub = _as_aware_utc(s.published_at)
            cal_time_aware = _as_aware_utc(cal_time)
            delta = abs(s_pub - cal_time_aware)
            if delta.total_seconds() <= 3600:  # 60 minutes
                s.relevance *= CALENDAR_NEWS_DUP_FACTOR
                downweighted.add(i)

    return signals


def calendar_summary(asset: Asset, limit: int = 8) -> list[dict]:
    """Dashboard rows for one asset's economic calendar."""
    return to_calendar_summary(_calendar_signals, asset, limit=limit)


def current_calendar_signals() -> list[CalendarSignal]:
    """
    Read-only view of the most recent economic-calendar signals.

    Returned as a copy so a caller cannot mutate the module-level state that
    the scheduler owns.
    """
    return list(_calendar_signals)


def _recompute_sentiment(session, stats: IngestStats, *,
                         now: datetime | None = None):
    """
    Rebuild every asset's CURRENT / PREP / WRAP sentiment from today's rows.

    Runs 24/7 across all five assets. Impact decay (section 17) always ages
    normally from each headline's publication time unless an overnight catch-up
    window explicitly admitted it.
    """
    ref_now = _make_aware(now) if now is not None else T.now_utc()

    # IMPROVEMENT 4: detect a session change at the start of this tick.
    # The reweight itself happens below, after the in-memory signal list
    # is built, so the new multipliers feed the same aggregation that runs
    # on every other tick.
    current_session = detect_session(ref_now)
    previous_session = getattr(_recompute_sentiment, '_last_session', None)
    session_changed = (previous_session is not None and
                       previous_session != current_session)
    _recompute_sentiment._last_session = current_session

    from app.analysis.sentiment_engine import compute as compute_sentiment
    from app.analysis.sentiment_engine import compute_timeframes
    from app.analysis.sentiment_engine import _signal_weight

    rows = session.scalars(
        select(NewsArticle)
        .where(news_day_predicate(ref_now))
        .options(
            selectinload(NewsArticle.impacts),
            selectinload(NewsArticle.event_links).selectinload(ArticleEvent.event),
        )
    ).all()

    # Overnight admission: rows the morning brief judged while the laptop was
    # off are in the day's rows, but their age must be measured from the
    # moment the engine came back (the window's end), not from a publication
    # the operator could not act on - otherwise TRADING_DAY_CUTOFF_HOURS
    # zeroes the entire batch and it never reaches a score. Live rows keep
    # publication-time ageing (age_ref is None for them).
    from app.services.overnight import admit_window

    window = admit_window()
    overnight_age_ref = (window.end
                         if window is not None
                         and settings.overnight_counts_as_fresh
                         else None)

    signals: list[WeightedSignal] = []
    category_weights: dict = {}
    # TASK 1: remember which AssetImpact row each signal was built from, so
    # final_weight can be persisted AFTER clustering from the signal's actual
    # weight rather than before it.
    _weight_targets: dict[int, object] = {}
    _weight_targets_by_content: dict[tuple, list] = {}
    # Phase 2: verdicts collected per asset, logged once after the loop so the
    # snapshot rows are written after every asset's verdict is persisted.
    verdicts: list = []
    journal_observations: list = []

    for row in rows:
        if row.published_at_utc is None:
            continue
        event = row.event_links[0].event if row.event_links else None
        is_primary = (event.article_count <= 1) if event else True

        try:
            cat_enum = NewsCategory(row.category)
        except ValueError:
            cat_enum = NewsCategory.OTHER

        # Overnight admission: this row was published inside the covered
        # off-window, so age it from the boot (the window's end) instead of
        # its publication stamp. Anything else keeps None = live ageing.
        age_reference_utc = (
            overnight_age_ref
            if overnight_age_ref is not None
            and row.published_at_utc is not None
            and window.contains(row.published_at_utc)
            else None
        )

        # Task 3: an ACTUAL scheduled-data report also carries a surprise
        # weight - its direction was already fixed at ingest from the
        # surprise sign, this is only how LARGE the surprise was.
        kind = ReportKind(row.report_kind)
        release_text = f"{row.title} {row.body}"
        printed = (release_surprise.parse(release_text)
                   if kind is ReportKind.ACTUAL else None)

        # One classification per article (not per impact): true for the five
        # FinancialJuice session reports - the prep/wrap summaries. Their home
        # is the FJ five-box section; the only multi-source card they may shape
        # is the one on SESSION_REPORT_ALLOWED_ASSETS (today: EQUITY, the
        # region's own tape).
        is_session_report = is_fj_session_report_row(row)

        # Map every impact row on this article by asset so a signal's bleed
        # copy (same headline, other half of a precious-metals pair) still
        # knows which AssetImpact row it must publish its final weight to.
        impacts_by_asset = {}
        for _imp in row.impacts:
            try:
                impacts_by_asset.setdefault(Asset(_imp.asset), _imp)
            except ValueError:
                continue

        for impact in row.impacts:
            # Phase 1: category drives the decay half-life, and the event key
            # is the cluster identity - both were previously left at their
            # dataclass defaults, which pinned every article to the 6h "Other"
            # half-life and left corroboration at 1.0.
            #
            # HARDENING (2026-10-07): Asset() is no longer allowed to take the
            # recompute down with it. A legacy row whose asset string is not a
            # member of the Asset enum (e.g. "USOIL" after the OIL card was
            # retired in commit 31bf524) is skipped and counted, instead of
            # raising ValueError and killing the whole tick. The offending row
            # stays in the DB (it is still readable by the feed) but stops
            # poisoning every future sentiment computation.
            try:
                asset_enum = Asset(impact.asset)
            except ValueError:
                stats.skipped_unroutable += 1
                log.debug(
                    "Skipping unroutable impact asset %r on article %d (%s)",
                    impact.asset, row.id, row.title[:80],
                )
                continue
            # FJ SESSION REPORTS: a session prep/wrap is a SUMMARY, not a
            # trade signal, so it may only shape the cards on
            # fj_sessions.SESSION_REPORT_ALLOWED_ASSETS (today: EQUITY, the
            # region's own tape). Dropping the impact here removes it from
            # gold / silver / bitcoin at the ONE choke point every verdict
            # passes through: no bullish/bearish weight, no TOP DRIVERS or
            # strongest-conflict box, no burst bonus, no binary tie-break.
            # The article row itself is untouched - it still feeds the
            # FinancialJuice five-box section, which reads rows directly.
            if is_session_report and not session_report_asset_allowed(asset_enum):
                stats.skipped_fj_session += 1
                log.debug(
                    "Skipping FJ session report impact for %s on article %d "
                    "(%s) - session reports stay in their five boxes",
                    asset_enum.value, row.id, row.title[:80],
                )
                continue
            signal = build_signal(
                asset=asset_enum,
                title=row.title,
                direction=Direction(impact.direction),
                strength=ImpactStrength(impact.strength),
                importance=EconomicImportance(row.importance),
                published_at=row.published_at_utc,
                relevance=impact.relevance,
                persistence=impact.persistence,
                source_quality=row.source_quality,
                source_name=row.source,
                category=cat_enum,
                is_primary=is_primary,
                event_key=event.event_key if event else "",
                # An event covered by several outlets is corroborated; a
                # single-source story is not.
                independent_sources=(event.article_count if event else 1),
                reason=impact.reason,
                transmission=impact.transmission,
                report_kind=kind,
                # Step 3: carry the article's own analysis mode so the card
                # reads "llm" / "mixed" instead of always "heuristic".
                mode=(row.analysis_mode or "heuristic"),
                surprise_weight=release_surprise.surprise_weight(
                    printed, release_text),
                session_multiplier=asset_session_multiplier(
                    asset_enum.value, current_session, cat_enum.value,
                    now=ref_now),
                # Section 7: silver's dual-nature character, carried from
                # the AssetImpact row so the weight path can reward a
                # characterised XAGUSD story on every recompute.
                metal_character=impact.metal_character,
                # Central bank speaker tier multiplier.
                speaker_tier=getattr(impact, "speaker_tier", 1.0),
                # Overnight admission freshness (None for live rows).
                age_reference_utc=age_reference_utc,
            )
            signals.append(signal)
            _weight_targets[id(signal)] = impacts_by_asset.get(signal.asset, impact)
            _weight_targets_by_content.setdefault(
                _final_weight_key(signal), []
            ).append(impacts_by_asset.get(signal.asset, impact))

            # IMPROVEMENT 5: gold/silver cross-asset bleed. A high-relevance,
            # high-strength macro story lands on both precious metals; the
            # secondary copy is auto-filtered to XAUUSD/XAGUSD only, so
            # Bitcoin and the equity proxy (Asset.BITCOIN) never reach it.
            bleed = build_bleed_signal(signal)
            if bleed is not None:
                signals.append(bleed)
                # A bleed copy has its own asset. If this article did not store
                # an impact row for that asset, it must NOT be routed back to
                # the primary impact row: it would overwrite the primary's
                # final_weight with the bleed's (different) weight.
                bleed_target = impacts_by_asset.get(bleed.asset)
                if bleed_target is not None:
                    _weight_targets[id(bleed)] = bleed_target
                    _weight_targets_by_content.setdefault(
                        _final_weight_key(bleed), []
                    ).append(bleed_target)
            category_weights[cat_enum] = (
                category_weights.get(cat_enum, 0.0) + impact.relevance
            )

    assessment = regime_mod.detect_regime(category_weights)

    # Economic calendar joins the same aggregation as the news flow, so the
    # bullish/bearish verdict reflects scheduled macro risk too.
    for sig in _calendar_signals:
        cal_signal = _calendar_signal_to_weighted(sig)
        signals.append(cal_signal)
        # IMPROVEMENT 5: calendar bleed too - a high-impact FOMC/CPI print
        # moves both metals; the secondary copy is auto-filtered to the
        # XAUUSD/XAGUSD pair and is a no-op for every other asset.
        bleed = build_bleed_signal(cal_signal)
        if bleed is not None:
            signals.append(bleed)
        category_weights[sig.profile.category] = (
            category_weights.get(sig.profile.category, 0.0) + sig.relevance
        )

    # IMPROVEMENT 4, Step 2: on the tick where the session changed, rewrite
    # every signal's session_multiplier IN MEMORY so the aggregation that
    # follows uses the new session's relevance weights. The new value is
    # clamped to [0.5, 1.5] so a session flip can never swing a verdict by
    # more than a factor of 1.5x in either direction.
    #
    # This is a per-tick in-memory adjustment ONLY. The DB rows (news_article
    # / asset_impact / the WeightedSignal built from them) keep their
    # original session_multiplier; nothing is written back. The reweight is
    # recomputed from scratch on every tick, so a later tick in the same
    # session starts from the stored value again.
    if session_changed:
        for s in signals:
            new_mult = asset_session_multiplier(s.asset.value, current_session, s.category.value)
            new_mult = max(0.5, min(1.5, new_mult))
            s.session_multiplier = new_mult
        log.info(
            "Session changed %s→%s: reweighted %d signals",
            previous_session, current_session, len(signals),
        )

    global _last_regime
    _last_regime = assessment

    # Task 5b: suppress preview/forecast headlines when actual release arrives
    signals = _suppress_previews(signals)

    # Down-weight news that duplicates a calendar release
    signals = _downweight_news_duplicating_calendar(signals)

    # Near-duplicate clustering at scoring time (item 1 fix)
    # Corrections/retractions supersede older matching stories before clustering.
    from app.analysis.event_clustering import (
        cluster_signals,
        is_correction_or_retraction,
        supersede_corrected_signals,
    )

    extra_retractions = [
        (
            r.title,
            _make_aware(r.published_at_utc),
            (r.event_links[0].event.event_key if r.event_links else ""),
        )
        for r in rows
        if is_correction_or_retraction(r.title) and r.published_at_utc is not None
    ]
    signals = supersede_corrected_signals(signals, extra_retractions=extra_retractions)
    signals = cluster_signals(signals, window_hours=0.5, run_supersede=False)

    # TASK 1: persist the weight the aggregation actually summed. Writing this
    # before cluster_signals() would publish the pre-cluster weight, so the
    # feed and the score could disagree when a near-duplicate dominated the
    # raw list. Now every surviving impact row receives its own post-cluster
    # _signal_weight; recency_weight mirrors it because the score path
    # recomputes the same single weight and nothing else is stored for it.
    recompute_now = ref_now
    for surviving in signals:
        # The surviving object is usually the mapped signal itself, but
        # cluster_signals() may return a freshly constructed representative
        # when a cluster had several copies. Fall back to the signal's content
        # so the impact row the score actually used still receives the weight.
        targets = []
        direct = _weight_targets.get(id(surviving))
        if direct is not None:
            targets.append(direct)
        else:
            targets.extend(_weight_targets_by_content.get(
                _final_weight_key(surviving), ()))
        if not targets:
            continue
        final_weight = _signal_weight(surviving, recompute_now)
        if final_weight and final_weight > 0.0:
            for impact in targets:
                impact.final_weight = final_weight
                impact.recency_weight = final_weight

    # Item 8: an imminent high-impact release makes any standing bias unreliable.
    # Read from the RAW event list, not from the signals: only RELEASED prints
    # become signals, but an unreleased high-impact print is exactly the thing
    # the trader must be warned about.
    at_risk, risk_note = (False, "")
    try:
        from app.analysis.calendar_risk import event_risk_check
        at_risk, risk_note = event_risk_check(_calendar_events)
    except Exception as exc:  # noqa: BLE001 - never break the recompute
        log.debug("event_risk_check failed: %s", exc)

    for asset_str in settings.supported_assets:
        try:
            asset = Asset(asset_str)
        except ValueError:
            log.debug("Skipping unsupported asset %r", asset_str)
            continue
        asset_signals = [s for s in signals if s.asset is asset]

        # P3: compute bias for intraday/session/day timeframes.
        tf_results = compute_timeframes(
            asset_signals, asset, now=ref_now, session=current_session,
            event_risk=at_risk, event_risk_note=risk_note)
        current_result = tf_results["day"]
        intraday_result = tf_results["intraday"]
        session_result = tf_results["session"]
        prep = market_prep.build(asset_signals, category_weights, asset,
                                 session=current_session, now=ref_now)
        wrap = market_wrap.build(asset_signals, asset, session=current_session,
                                 now=ref_now)

        # Item 11: persist every published bias so it can be scored later.
        try:
            _decision_log().record_bias(current_result)
        except Exception as exc:  # noqa: BLE001 - auditing is best-effort
            log.debug("decision log write failed: %s", exc)

        # Binary bias: carry-forward history must equal the PUBLISHED (CURRENT)
        # verdict. market_prep/market_wrap computed their own views above via
        # compute() and would otherwise be the last write to the shared
        # per-asset state.
        if (not current_result.stale
                and getattr(current_result.bias, "value", current_result.bias) in ("BULLISH", "BEARISH")
                and current_result.confidence > 0.0
                and current_result.confidence_label != "LOW"):
            # P2: remember bias per (asset, session, timeframe) so session-scoped
            # bias persists across ticks. Matches the key format used inside
            # compute() when session is provided.
            bias_key = f"{asset.value}:{current_session.value}:day" \
                if current_session else asset.value
            remember_bias(bias_key, current_result.bias)

        # P3: persist intraday/session/day timeframes as CURRENT scope snapshots.
        current_scope_results = (
            ("CURRENT", current_result, "day"),
            ("CURRENT", intraday_result, "intraday"),
            ("CURRENT", session_result, "session"),
            ("MARKET_PREP", prep.sentiment, "day"),
            ("MARKET_WRAP", wrap.sentiment, "day"),
        )
        for scope, result, tf in current_scope_results:
            # TASK 2: collect bull/bear on every snapshot row for every asset,
            # including EQUITY and all three scopes, so historical r is
            # reconstructable. EQUITY still has its own top-level card in
            # build_payload, but its snapshots are no longer suppressed.
            session.add(
                SentimentSnapshot(
                    asset=asset.value,
                    scope=scope,
                    score=result.score,
                    raw_score=result.raw_score,
                    confidence=result.confidence,
                    bias=result.bias.value,
                    mode=result.mode,
                    delta_60m=result.delta_60m,
                    event_risk=result.event_risk,
                    event_risk_note=result.event_risk_note,
                    damped_score=result.damped_score,
                    drivers=[{"title": d.title, "contribution": d.contribution,
                              "direction": d.direction, "weight": d.weight,
                              "market_label": getattr(d, "market_label", "")}
                             for d in result.drivers],
                    bull_drivers=[{"title": d.title,
                                   "contribution": d.contribution,
                                   "direction": d.direction, "weight": d.weight,
                                   "market_label": getattr(d, "market_label", "")}
                                  for d in result.bull_drivers],
                    bear_drivers=[{"title": d.title,
                                   "contribution": d.contribution,
                                   "direction": d.direction, "weight": d.weight,
                                   "market_label": getattr(d, "market_label", "")}
                                  for d in result.bear_drivers],
                    conflict=({"title": result.conflict.title,
                               "contribution": result.conflict.contribution,
                               "direction": result.conflict.direction,
                               "weight": result.conflict.weight}
                              if result.conflict else None),
                    note=result.note,
                    contributing_articles=result.contributing_articles,
                    signal_count=result.signal_count,
                    contradiction_detected=result.contradiction_detected,
                    burst_bull=result.burst_bull,
                    burst_bear=result.burst_bear,
                    stale=result.stale,
                    confidence_label=result.confidence_label,
                    price_note=_price_note(asset),
                    session=current_session.value if current_session else None,
                    timeframe=tf,
                    bull=result.bull_weight,
                    bear=result.bear_weight,
            )
            )
        log.info(
            "%s: %s score=%+.1f (n=%d conf=%.2f event_risk=%s)",
            asset.value, current_result.bias.value, current_result.score,
            current_result.contributing_articles, current_result.confidence,
            at_risk,
        )
        verdicts.append(AssetVerdict(
            asset=asset,
            score=current_result.score,
            confidence=current_result.confidence,
            bias=current_result.bias.value,
            article_count=current_result.contributing_articles,
            last_signal_age_min=_last_signal_age_min(
                asset_signals, ref_now),
            bull_drivers=current_result.bull_drivers,
            bear_drivers=current_result.bear_drivers,
        ))
        if asset is not Asset.EQUITY:
            from app.services.signal_journal import (
                JournalObservation,
                extract_top_headlines,
                normalize_analysis_source,
            )
            closed_label = (
                current_result.market_label
                or T.market_status_label(asset, ref_now)
            )
            is_closed = closed_label == T.MARKET_CLOSED_LABEL
            journal_observations.append(JournalObservation(
                asset=asset.value,
                signal=current_result.bias.value,
                score=float(current_result.score),
                headline_count=int(current_result.contributing_articles or 0),
                top_headlines=extract_top_headlines(
                    current_result.drivers,
                    current_result.bull_drivers,
                    current_result.bear_drivers,
                ),
                analysis_source=normalize_analysis_source(current_result.mode),
                market_closed=is_closed,
                market_status=closed_label if is_closed else "",
            ))

    # Phase 2: append-only validation log, written AFTER every verdict is
    # already persisted. Wrapped so it can never break or slow a poll.
    try:
        from app.services.bias_snapshots import write_bias_snapshots

        written = write_bias_snapshots(session, verdicts)
        if written:
            log.debug("bias_snapshots: %d row(s) appended", written)
    except Exception as exc:  # noqa: BLE001 - diagnostics never break a poll
        log.warning("bias snapshot stage skipped: %s", exc)

    # Session-aware global equity card: NOW-only, in-memory, never persisted.
    # No SentimentSnapshot / BiasSnapshot rows - the frontend keys flip state
    # by the region field in the payload.
    global _last_equity_card, _last_equity_signals, _last_equity_region_cards
    equity_region_cards = None
    try:
        from app.analysis.equity_card import (
            build_all_equity_cards,
            build_equity_card,
            region_signals,
            to_payload,
        )
        _last_equity_signals = list(signals)
        _last_equity_card = to_payload(build_equity_card(signals, now=ref_now))
        equity_region_cards = build_all_equity_cards(signals, now=ref_now)
        _last_equity_region_cards = equity_region_cards
    except Exception as exc:  # noqa: BLE001 - equity card never breaks a poll
        log.debug("equity card build failed: %s", exc)
        _last_equity_card = None
        _last_equity_region_cards = None

    # Signal Journal: append-only log when any tracked asset or Equity region
    # transitions between BULLISH, BEARISH, and NEUTRAL. Never alters scoring.
    try:
        from app.services.signal_journal import (
            JournalObservation,
            extract_top_headlines,
            normalize_analysis_source,
            record_signal_changes,
        )
        if equity_region_cards:
            for reg_sess in (SessionName.US, SessionName.EUROPE, SessionName.ASIA):
                card = equity_region_cards.get(reg_sess.value) or {}
                reg_sigs = sorted(
                    region_signals(signals, reg_sess),
                    key=lambda s: float(getattr(s, "final_weight", 0.0) or 0.0),
                    reverse=True,
                )
                cnt = int(card.get("contributing_articles") or 0)
                fallback_titles = [s.title for s in reg_sigs if s.title] if cnt > 0 else []
                closed_label = (
                    card.get("market_label")
                    or T.market_status_label(Asset.EQUITY, ref_now)
                )
                is_closed = closed_label == T.MARKET_CLOSED_LABEL
                journal_observations.append(JournalObservation(
                    asset=f"EQUITY_{reg_sess.value}",
                    signal=str(card.get("bias") or "NEUTRAL"),
                    score=float(card.get("score") or 0.0),
                    headline_count=cnt,
                    top_headlines=extract_top_headlines(
                        card.get("drivers") or (),
                        fallback_titles=fallback_titles,
                    ),
                    analysis_source=normalize_analysis_source(card.get("mode")),
                    market_closed=is_closed,
                    market_status=closed_label if is_closed else "",
                ))
        record_signal_changes(session, journal_observations, now=ref_now)
    except Exception as exc:  # noqa: BLE001 - signal journal never breaks a poll
        log.warning("signal journal stage skipped: %s", exc)

    return signals, assessment


def current_equity_signals() -> list:
    """Copy of the signal list behind the most recent equity card."""
    return list(_last_equity_signals)


def current_equity_card() -> dict | None:
    """Read-only view of the most recent equity card (a copied dict)."""
    return dict(_last_equity_card) if _last_equity_card else None


def current_equity_region_cards() -> dict[str, dict] | None:
    """Cached regional equity payloads (US/EUROPE/ASIA) from last recompute."""
    if not _last_equity_region_cards:
        return None
    return {k: dict(v) for k, v in _last_equity_region_cards.items()}


def _is_article_today_query(published: datetime | None) -> bool:
    """
    The TODAY test, re-evaluated NOW rather than trusting a stored flag.

    ``NewsArticle.is_today`` is written once at ingest time and never
    recomputed, so on a long-running process it drifts: every article ever
    ingested stays flagged True, and the feed keeps re-serving yesterday's
    headlines as today's news. Re-deriving the day from the stored publication
    time against the single boundary in ``timeutils.market_day_start_utc`` is
    what keeps "today" meaning today.
    """
    if published is None:
        return False
    return T.is_within_market_day(published)


def news_day_predicate(now: datetime | None = None):
    """
    SQLAlchemy predicate matching the rows that count as TODAY right now.

    Shared by every reader (dashboard feed, sentiment recompute, article
    counters) so no consumer can disagree about which day it is looking at.

    FinancialJuice session reports are deliberately excluded from the
    publication-time test: they are admitted on the INDIAN trading date (see
    ``_fj_session_report_is_admissible``), and the US Market Wrap legitimately
    lands on the previous ET day. Applying the ET test to them would throw that
    report away every evening, exactly the regression the IST carve-out exists
    to prevent. They stay governed by ``is_today``, which is the flag ingest set
    for them.

    OVERNIGHT ADMISSION: a laptop that was powered off over the ET midnight
    boundary leaves its last headlines stamped on the PREVIOUS market day, so
    the plain ``published_at >= day_start`` test would drop every one of them
    from the morning's boxes - the model may have just judged them in the
    morning brief and they would still never reach a score. When the brief has
    covered an off-window today, rows published inside that window are
    admitted too (``overnight.admit_window``); the window lapses at the next
    market midnight, so it can never re-serve yesterday as today.

    MONDAY WEEKEND CARRYOVER (IST): when today in IST is Monday, weekend news
    collected since Saturday 00:00 IST (and early Monday Asian-session rows)
    remains admitted so weekday assets can score relevant weekend news.
    """

    day_start = T.market_day_start_utc(now).replace(tzinfo=None)

    def _is_fj_source(col):
        """
        SQL twin of ``fj_sessions.is_financial_juice``.

        That helper matches by stripping separators and lowercasing, so a
        config rename ("Financial Juice" vs "financialjuice") still matches.
        Mirror that normalisation here instead of hard-coding one spelling,
        otherwise the carve-out silently stops applying after a source rename.
        """
        flat = func.lower(col)
        for ch in (" ", "-", "_", ".", "'"):
            flat = func.replace(flat, ch, "")
        return flat.contains(FINANCIAL_JUICE_SOURCE)

    # Best-effort: an unreadable/expired admission simply yields None and the
    # predicate degrades to the plain market-day filter.
    from app.services.overnight import admit_window

    window = admit_window()

    clauses = [
        NewsArticle.published_at_utc >= day_start,
        _is_fj_source(NewsArticle.source),
    ]
    if window is not None:
        clauses.append(and_(
            NewsArticle.published_at_utc >= window.start.replace(tzinfo=None),
            NewsArticle.published_at_utc <= window.end.replace(tzinfo=None),
        ))

    return and_(
        NewsArticle.is_today.is_(True),
        or_(*clauses),
    )


def _load_existing_guids(session) -> set[str]:
    return {g for (g,) in session.execute(select(NewsArticle.guid)).all()}


def purge_old_news(session, *, keep_days: int | None = None,
                   now: datetime | None = None) -> dict:
    """
    Delete news older than the retention window (section 19a).

    Keeps the last ``keep_days`` calendar days *in the market timezone* -
    with the default of 2 that means today plus the previous day, and anything
    older is removed on the next pipeline pass.

    On Mondays in IST, extends retention back to Saturday 00:00 IST so
    relevant weekend news remains available for Monday's weekday reopen.

    Why the market timezone and not UTC: an article's trading day is decided by
    the same market-local test the ingest filter uses (``T.is_today``). Cutting
    on a UTC midnight boundary would keep part of two-day-old news and discard
    part of yesterday's, because ET midnight is 04:00/05:00 UTC.

    Child rows go with it: ``asset_impact``, ``article_event`` and ``alert``
    all declare ``ondelete="CASCADE"`` on ``article_id``, so deleting the
    parent removes them. ``news_event`` does NOT cascade from the article - it
    is a separate cluster row that many articles share - so events left with no
    articles are swept separately, otherwise they would accumulate forever.

    ``dropped_article`` (the one-shot suppression log) is trimmed on the same
    window: a suppression only has to outlive the trading day that wrote it.

    Never raises: a retention failure must not take the pipeline down.
    """
    keep = settings.news_retention_days if keep_days is None else keep_days
    result = {"articles": 0, "events": 0, "dropped_articles": 0, "cutoff": None}
    if keep <= 0:
        return result  # purging disabled

    try:
        from datetime import datetime as _dt
        from datetime import timedelta, timezone

        ref_now = _make_aware(now) if now is not None else T.now_utc()
        tz = T.market_tz()
        today_local = ref_now.astimezone(tz).date()
        cutoff_date = today_local - timedelta(days=keep - 1)
        cutoff = _dt.combine(cutoff_date, _dt.min.time(), tzinfo=tz)
        cutoff_utc = cutoff.astimezone(timezone.utc).replace(tzinfo=None)
        result["cutoff"] = cutoff_utc

        # Articles with no usable timestamp cannot be placed on a day, so they
        # are kept rather than silently destroyed - ingest rejects them anyway.
        stale = session.execute(
            select(NewsArticle.id).where(
                NewsArticle.published_at_utc.isnot(None),
                NewsArticle.published_at_utc < cutoff_utc,
            )
        ).all()
        if stale:
            ids = [r[0] for r in stale]
            session.execute(
                delete(NewsArticle).where(NewsArticle.id.in_(ids))
            )
            result["articles"] = len(ids)

        # One-shot suppression rows follow the same window. A suppression only
        # has to outlive the trading day that wrote it; keeping them past the
        # retention window would let the table grow without bound for no gain.
        stale_drops = session.execute(
            delete(DroppedArticle).where(DroppedArticle.created_at < cutoff_utc)
        )
        result["dropped_articles"] = stale_drops.rowcount or 0

        # FLUSH BEFORE looking for orphans. This purge runs in the same session
        # and transaction as ingestion, so brand-new articles have ArticleEvent
        # and AssetImpact rows still pending in the unit of work. The orphan
        # query below is raw SQL and can only see rows already in the database -
        # pending inserts are invisible to it, so a freshly created event looks
        # orphaned, gets deleted, and the subsequent flush then fails with
        # "FOREIGN KEY constraint failed" when its impact row lands. Flushing
        # first makes the orphan query truthful.
        session.flush()

        # Events are only meaningful while an article still points at them.
        orphan_events = session.execute(
            select(NewsEvent.id).where(
                ~exists().where(ArticleEvent.event_id == NewsEvent.id)
            )
        ).all()
        if orphan_events:
            eids = [r[0] for r in orphan_events]
            session.execute(delete(NewsEvent).where(NewsEvent.id.in_(eids)))
            result["events"] = len(eids)

        session.flush()
        if result["articles"] or result["events"]:
            log.info(
                "Retention: removed %d article(s) and %d orphaned event(s) "
                "published before %s (keeping %d day(s))",
                result["articles"], result["events"], cutoff_date, keep,
            )
    except Exception as exc:  # noqa: BLE001 - never break the pipeline
        log.warning("News retention purge skipped: %s", exc)
        result["error"] = str(exc)
    return result


def _purge_unroutable_impacts(session) -> int:
    """
    Delete ``asset_impact`` rows whose asset string is not a member of the
    ``Asset`` enum.

    Hardening added 2026-10-07 after commit 31bf524 retired ``Asset.OIL`` while
    399 legacy rows still carried ``asset='USOIL'``. ``_recompute_sentiment``
    called ``Asset(impact.asset)`` on every one of them and raised
    ``ValueError``, which killed every pipeline tick (the scheduler itself
    never died - ``run_once`` catches and logs it).

    The rows are dropped here, before the recompute, so the enum lookup can
    never see them again. Deleting is safe: the parent ``news_article`` row is
    unaffected (it is still served by the feed), and the article's impact on
    the three supported assets is re-derived from its text on every recompute.

    Also cleans stale ``sentiment_snapshot`` rows whose asset string is not a
    member of the ``Asset`` enum (e.g. legacy ``asset='USOIL'`` snapshots left
    behind by pre-fix pipeline runs). These are harmless but accumulate and
    clutter the DB.
    """
    from sqlalchemy import delete

    valid = tuple(a.value for a in Asset)
    try:
        res = session.execute(
            delete(AssetImpact).where(~AssetImpact.asset.in_(valid))
        )
        session.flush()
        impact_count = res.rowcount or 0
        # Also clean stale snapshots for non-Asset strings.
        snap_count = session.execute(
            delete(SentimentSnapshot).where(~SentimentSnapshot.asset.in_(valid))
        ).rowcount or 0
        session.flush()
        return impact_count
    except Exception as exc:  # noqa: BLE001 - cleanup must not break a poll
        log.warning("Unroutable impact cleanup skipped: %s", exc)
        return 0


def _prepare_tick_context_sync() -> tuple[set[str], set[str]]:
    """Short read session: ensure dedup seeded and snapshot existing/dropped guids."""
    with session_scope() as session:
        seed_dedup_index_from_db(session)
        existing = _load_existing_guids(session)
        suppressed = _load_suppressed_today_guids(session)
    return existing, suppressed


def _plan_llm_candidates(
    articles: list,
    existing: set[str],
    suppressed: set[str],
    max_slots: int,
    now_utc: datetime,
) -> list[RawArticle]:
    """Pick up to ``max_slots`` fresh high-impact non-duplicate articles before LLM calls."""
    if max_slots <= 0 or not articles:
        return []
    shadow = _dedup.clone()
    now_ref = T.now_utc()
    selected: list[RawArticle] = []
    for art in articles:
        if len(selected) >= max_slots:
            break
        if art.guid in existing:
            continue
        is_fj = _is_fj_session_report_sync(art)
        if not is_fj and art.guid in suppressed:
            continue
        published, _label = parse_timestamp(art.published_raw)
        if published is None:
            continue
        if is_fj:
            if not _fj_session_report_is_admissible(published):
                continue
        else:
            if not within_rolling_window(published, now=now_ref) or not within_max_age(published, now=now_ref):
                continue
            if _is_stale_for_llm(published, now_utc):
                continue
        dedupe = shadow.match(art.title, _make_aware(published), now=now_utc)
        if _prefilter_skip_reason(art, dedupe, is_fj) is not None:
            continue
        selected.append(art)
    return selected


def _finalize_tick_sync(
    run_id: int | None,
    stats: IngestStats,
) -> tuple[datetime, dict]:
    """Run retention, cleanup, alerts, sentiment recompute, and health cache off the event loop."""
    with session_scope() as session:
        stats.purged = purge_old_news(session)
        unroutable = _purge_unroutable_impacts(session)
        log.info("Removed %d unroutable asset_impact rows", unroutable)

        from app.services.alerts import evaluate_and_emit
        evaluate_and_emit(session, stats)

        _recompute_sentiment(session, stats)

        if run_id is not None:
            run_row = session.get(PipelineRun, run_id)
            if run_row is not None:
                run_row.articles_new = stats.new_today
                run_row.articles_rejected = stats.rejected
                run_row.llm_errors = stats.llm_new_failed + stats.llm_backlog_failed
                run_row.status = "ok"
                run_row.finished_at = T.now_utc()

        metrics: dict = {}
        try:
            last_art = session.query(func.max(NewsArticle.published_at_utc)).scalar()
            last_snap = session.query(func.max(SentimentSnapshot.computed_at)).scalar()
            metrics = {
                "last_article_utc": last_art.isoformat() if last_art else None,
                "last_snapshot_utc": last_snap.isoformat() if last_snap else None,
                "llm_fallback": compute_llm_fallback_metrics(session),
            }
        except Exception as exc:  # noqa: BLE001
            log.debug("health metrics cache update skipped: %s", exc)

    return T.now_utc(), metrics


async def run_once() -> IngestStats:
    """
    Execute one full pipeline pass.

    Never raises - errors are logged and returned in ``stats.errors`` so the
    scheduler keeps running.
    """
    global _running, _last_update, _last_successful_tick, _news_since_update, _calendar_signals, _calendar_events, _tick_started_at, _health_metrics

    from app.database import assert_not_live_db
    assert_not_live_db()

    if _running:
        log.debug("Pipeline already running; skipping this tick")
        return IngestStats(errors=["pipeline already running"])

    # Reset LLM circuit breaker at the start of each tick so a degraded
    # endpoint gets a fresh chance on the next poll.
    await llm_client.reset_circuit_breaker()

    _running = True
    _tick_started_at = T.now_utc()
    stats = IngestStats()
    started = _tick_started_at
    run_id = None

    try:
        # 1) INGESTION (async network I/O, no DB lock) --------------------
        report = await fetch_all_news()
        stats.fetched = len(report.articles)
        stats.errors.extend(report.errors)

        # Economic calendar: optional enrichment, never fatal. Failures are
        # recorded and the pipeline continues with news-only sentiment.
        events, calendar_errors = await fetch_calendar()
        stats.errors.extend(calendar_errors)
        _calendar_events = events
        _calendar_signals = signals_for_events(
            events, horizon_hours=settings.economic_calendar_horizon_hours
        )
        stats.calendar_events = len(events)
        stats.calendar_signals = len(_calendar_signals)

        # 2) READ CONTEXT (short read session off the event loop) --------
        existing, suppressed = await asyncio.to_thread(_prepare_tick_context_sync)

        plan_now = T.now_utc()
        report.articles = _priority_sort_articles(report.articles, now=plan_now)

        # 3) LLM pre-classification is handled by the background worker
        #    (see _llm_worker_loop). The cycle saves heuristic results and
        #    queues articles for background LLM - it never waits on the model.

        # 4a) FAST INGEST (bounded LLM calls in cycle; rest handled by
        #    background worker) ------------------------------------------
        sup_tok = _SUPPRESSED_TODAY_GUIDS.set(suppressed)
        new_articles: list[NewsArticle] = []
        llm_calls = 0
        try:
            with session_scope() as session:
                try:
                    run_row = PipelineRun(
                        started_at=started, status="running",
                        articles_fetched=stats.fetched,
                        detail={"sources_polled": report.sources_polled,
                                "sources_ok": report.sources_ok},
                    )
                    session.add(run_row)
                    session.flush()
                    run_id = run_row.id
                except Exception as exc:  # noqa: BLE001 - bookkeeping is best-effort
                    log.warning("Pipeline run row skipped (best-effort): %s", exc)
                    run_id = None

                for art in report.articles:
                    if art.guid in existing:
                        if _is_fj_session_report_sync(art):
                            log.debug(
                                "FJ-SESSION DUP (guid already in DB): %r guid=%s",
                                art.title[:80], art.guid,
                            )
                        continue
                    use_llm = settings.has_llm and llm_calls < LLM_BATCH_LIMIT
                    slot_used: list[bool] = []
                    try:
                        row = await _ingest_article(
                            art, session, stats, use_llm,
                            allow_prefilter=True, llm_slot_used=slot_used,
                        )
                        if slot_used:
                            llm_calls += 1
                        if row is not None:
                            existing.add(art.guid)
                            new_articles.append(row)
                        elif _is_fj_session_report_sync(art):
                            log.debug(
                                "FJ-SESSION REJECTED by _ingest_article: %r guid=%s",
                                art.title[:80], art.guid,
                            )
                    except Exception as exc:
                        log.exception("Failed to ingest: %s", art.title[:80])
                        stats.errors.append(f"ingest: {type(exc).__name__}: {exc}")
                        try:
                            session.rollback()
                        except Exception:
                            pass
                        if "UNIQUE constraint" in str(exc):
                            with session_scope() as probe:
                                from app.models.db_models import NewsArticle as _NA
                                from sqlalchemy import select as _sel, func as _fn
                                cnt = probe.scalar(
                                    _sel(_fn.count()).where(_NA.guid == art.guid))
                                log.error(
                                    "GUID-COLLISION DIAG: guid=%s in_existing=%s "
                                    "db_count=%s source=%s",
                                    art.guid, art.guid in existing, cnt, art.source,
                                )
        finally:
            _SUPPRESSED_TODAY_GUIDS.reset(sup_tok)

        # Bounded overflow queue processing: upgrade queued fresh high-impact
        # rows with the LLM. Budget is whatever slot capacity remains after the
        # sync calls above (usually 0 during normal ticks; the background
        # worker handles the rest between ticks).
        if settings.has_llm and LLM_BATCH_LIMIT - llm_calls > 0:
            with session_scope() as overflow_session:
                await _process_llm_overflow_queue(
                    overflow_session, stats,
                    budget=max(0, LLM_BATCH_LIMIT - llm_calls),
                )

        _news_since_update += len(new_articles)
        stats.articles_new = len(new_articles)

        # 4b) RETENTION + ALERTS + RECOMPUTE + HEALTH (off event loop) ---
        done_ts, partial_metrics = await asyncio.to_thread(
            _finalize_tick_sync, run_id, stats,
        )
        if partial_metrics:
            partial_metrics["per_source"] = report.source_stats
            _health_metrics = partial_metrics

        _last_update = done_ts
        _last_successful_tick = _last_update.isoformat()
        log.info(
            "Pipeline complete: fetched=%d new=%d rejected=%d dup=%d "
            "llm_new_ok=%d llm_new_fail=%d llm_new_skip_batch=%d llm_new_skip_breaker=%d "
            "dropped_low=%d skipped_dropped=%d purged=%d unroutable=%d",
            stats.fetched, stats.new_today, stats.rejected, stats.duplicates,
            stats.llm_new_ok, stats.llm_new_failed, stats.llm_new_skipped_batch,
            stats.llm_new_skipped_breaker,
            stats.llm_new_dropped_low, stats.skipped_dropped,
            stats.purged.get("articles", 0),
            stats.skipped_unroutable,
        )
        return stats
    except Exception as exc:
        log.exception("Pipeline run failed")
        stats.errors.append(f"pipeline: {type(exc).__name__}: {exc}")
        try:
            with session_scope() as session:
                row = session.get(PipelineRun, run_id) if run_id is not None else None
                if row is not None:
                    row.status = "error"
                    row.finished_at = T.now_utc()
                    row.detail = {"error": str(exc)}
        except Exception:  # noqa: BLE001
            pass
        return stats
    finally:
        _running = False
        _tick_started_at = None


# ============================================================================
# Background LLM worker - processes queued articles asynchronously
# ============================================================================

def ensure_llm_worker() -> None:
    """Start the background LLM worker task if not already running."""
    global _LLM_WORKER_QUEUE, _LLM_WORKER_TASK
    if _LLM_WORKER_TASK is not None and not _LLM_WORKER_TASK.done():
        return  # Worker already running on this loop
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return  # No event loop yet - worker will start on first tick
    _LLM_WORKER_QUEUE = asyncio.Queue()
    _LLM_WORKER_TASK = loop.create_task(_llm_worker_loop())
    log.debug("LLM background worker started")


async def _llm_worker_loop() -> None:
    """
    Continuously processes the LLM overflow queue in the background.

    The cycle saves heuristic results and queues articles; this worker calls
    the LLM for each queued article and replaces the provisional verdict with
    the model result. Runs independently of pipeline ticks so the cycle never
    waits on the model.
    """
    from app.database import session_scope as _session_scope

    while True:
        try:
            # Wait for a signal or timeout - poll every 5 seconds so the
            # worker stays alive between ticks.
            try:
                await asyncio.wait_for(_LLM_WORKER_QUEUE.get(), timeout=5.0)
            except asyncio.TimeoutError:
                pass

            # Process the overflow queue: expire stale items, upgrade fresh
            # high-impact queued rows first. Budget = full batch limit since
            # the worker runs between ticks.
            with _session_scope() as session:
                await _process_llm_overflow_queue(
                    session, IngestStats(), budget=LLM_BATCH_LIMIT,
                )
        except asyncio.CancelledError:
            break
        except RuntimeError as exc:
            # Event loop closed (e.g. asyncio.run() completed in a test) -
            # worker cannot continue; exit cleanly.
            if "closed" in str(exc).lower():
                break
            log.warning("LLM background worker error: %s", exc)
            await asyncio.sleep(5.0)
        except Exception as exc:  # noqa: BLE001 - worker must never die
            log.warning("LLM background worker error: %s", exc)
            await asyncio.sleep(5.0)
