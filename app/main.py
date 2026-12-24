"""
FastAPI application (section 26 - REAL-TIME DASHBOARD + API).

Serves the JSON API, a live WebSocket feed and a zero-dependency HTML
dashboard, and runs the ingestion pipeline on an APScheduler background job.
"""

from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.interval import IntervalTrigger
from fastapi import Body, FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import selectinload

from app.analysis import fj_sessions, llm_client
from app.analysis.display import to_display
from app.analysis.sentiment_engine import EPS
from app.config import settings
from app.database import init_db, session_scope
from app.ingestion.base import parse_source_config
from app.logging_conf import get_logger, setup_logging
from app.market.session_detector import (
    detect_session,
    equity_session,
    equity_title,
    next_session,
    previous_session,
)
from app.models.db_models import (
    Alert,
    ArticleEvent,
    BiasOutcome,
    NewsArticle,
    NewsEvent,
    PipelineRun,
    SentimentSnapshot,
)
from app.models.enums import (
    Asset,
    MarketRegime,
    SessionName,
)
from app.services import overnight, pipeline
from app.utils import timeutils as T

log = get_logger(__name__)

WEB_DIR = Path(__file__).parent / "dashboard" / "web"
_scheduler: AsyncIOScheduler | None = None

# Connected WebSocket clients for live push updates.
_clients: set[WebSocket] = set()


def _run_pipeline_sync() -> pipeline.IngestStats:
    """Run the pipeline in a separate thread with its own event loop."""
    return asyncio.run(pipeline.run_once())


async def _scheduled_tick() -> None:
    """Background job: run the pipeline in a worker thread, then push an update.

    Running the pipeline in a thread pool prevents synchronous SQLite writes
    from blocking the main event loop, so /api/health and /api/dashboard
    remain responsive during a tick.
    """
    started = T.stamp()
    try:
        stats = await asyncio.to_thread(_run_pipeline_sync)
        log.info(
            "Tick %s done: fetched=%d new=%d rejected=%d dup=%d "
            "unroutable=%d llm_new_ok=%d llm_new_fail=%d dropped_low=%d "
            "skipped_dropped=%d errors=%d purged=%d",
            started, stats.fetched, stats.new_today, stats.rejected,
            stats.duplicates, stats.skipped_unroutable,
            stats.llm_new_ok, stats.llm_new_failed,
            stats.llm_new_dropped_low, stats.skipped_dropped,
            len(stats.errors), stats.purged.get("articles", 0),
        )
        if stats.errors:
            log.warning("Tick %s errors: %s", started, stats.errors[:5])
    except Exception as exc:
        log.exception("Scheduled pipeline tick failed: %s", exc)


async def _boot_morning_brief() -> None:
    """
    Overnight catch-up: LLM-judge everything published while the laptop was
    off, then rebuild sentiment from the refreshed verdicts.

    Runs in the background so the dashboard is never blocked by it, is
    skipped when the shutdown gap is too small to matter, and is guarded by a
    cross-process lock so the Windows logon task cannot duplicate the work.
    Never raises.
    """
    try:
        report = await overnight.run_boot_catchup()
        status = report.get("status")
        if status == "completed":
            log.info("MORNING BRIEF: %s", overnight.summarise(report))
        else:
            log.info("Morning brief %s: %s", status or "skipped",
                     report.get("reason", ""))
    except Exception as exc:  # noqa: BLE001 - never block startup
        log.warning("Morning brief failed: %s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    init_db()
    global _scheduler

    # Hermetic test mode: never start the APScheduler and never prime the
    # pipeline. ``TestClient`` entering this lifespan would otherwise spawn a
    # background tick that outlives the test process (orphaned python
    # processes), and the scheduler thread keeps the event loop alive after
    # the test finishes. Set APP_TESTING=1 (see tests/conftest.py) to opt in.
    _testing = os.environ.get("APP_TESTING", "").strip() in ("1", "true", "yes")

    # Warm bias memory from the database: load the last real biases
    # (HIGH/MEDIUM confidence, non-stale) so the pipeline doesn't start cold.
    if not _testing:
        try:
            from app.analysis.sentiment_engine import warm_bias_history
            from app.database import session_scope
            with session_scope() as session:
                rows = {}
                for asset in Asset:
                    snap = session.scalar(
                        select(SentimentSnapshot)
                        .where(SentimentSnapshot.asset == asset.value)
                        .where(SentimentSnapshot.scope == "CURRENT")
                        .where(SentimentSnapshot.stale == False)
                        .where(SentimentSnapshot.confidence_label.in_(("HIGH", "MEDIUM")))
                        .order_by(SentimentSnapshot.computed_at.desc())
                        .limit(1)
                    )
                    if snap:
                        rows[asset.value] = snap.bias
                if rows:
                    warm_bias_history(rows)
                    log.info("Bias warm-up loaded: %s", {k: v for k, v in rows.items()})
        except Exception as exc:  # noqa: BLE001 - never block startup
            log.warning("Bias warm-up skipped: %s", exc)

    if not _testing and settings.morning_brief_on_boot:
        # Overnight catch-up first: it rewrites the rows the morning's first
        # sentiment recompute must read, so the gap is judged before the
        # session starts, not three minutes into it.
        asyncio.create_task(_boot_morning_brief())

    if not _testing and settings.poll_interval_seconds > 0:
        _scheduler = AsyncIOScheduler(timezone=settings.market_timezone)
        _scheduler.add_job(
            _scheduled_tick,
            trigger=IntervalTrigger(seconds=settings.poll_interval_seconds),
            id="intraday_pipeline",
            max_instances=1,
            coalesce=True,
            misfire_grace_time=120,
        )
        _scheduler.start()
        log.info("Scheduler started (every %ds)", settings.poll_interval_seconds)

    if not _testing:
        # Prime the pipeline immediately so the dashboard is never empty.
        asyncio.create_task(_scheduled_tick())

    if not _testing and settings.has_llm:
        # Background LLM worker: processes queued articles asynchronously so
        # the pipeline cycle never waits on the model.
        pipeline.ensure_llm_worker()

    yield

    if _scheduler is not None:
        _scheduler.shutdown(wait=False)
    # Stamp the engine's exit so the next boot can size the overnight window.
    # Best-effort: a hard power-off leaves the database fallback instead.
    try:
        overnight.record_shutdown()
    except Exception as exc:  # noqa: BLE001 - never block shutdown
        log.debug("Shutdown marker skipped: %s", exc)
    log.info("Shutdown complete")


app = FastAPI(
    title="Intraday News Sentiment & Market Impact Engine",
    description="News-based intraday sentiment for XAUUSD, XAGUSD and BTCUSD.",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS: the Streamlit tab embeds the HTML dashboard, which fetches /api/*
# and opens /ws from a different port (8501 -> 8000). Browsers treat the two
# as distinct origins, so without this every dashboard request is blocked.
# Allow anything on loopback so localhost and 127.0.0.1 both work.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://127.0.0.1:8501",
                   "http://localhost:8000", "http://127.0.0.1:8000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Module-level snapshot cache with TTL. Dashboard requests hit _latest_snapshot
# ~48 times per payload build; without caching that is ~48 SQLite queries.
# The cache holds the latest snapshot per (asset, scope, sess, timeframe) key
# and refreshes every SNAPSHOT_CACHE_TTL seconds so a dashboard poll during a
# pipeline tick never blocks on the DB, and a second poll within the TTL is
# essentially free.
# ---------------------------------------------------------------------------
import time as _time
_SNAPSHOT_CACHE: dict[tuple, tuple[float, SentimentSnapshot | None]] = {}
_SNAPSHOT_CACHE_TTL: float = 5.0  # seconds


def _snapshot_cache_get(key):
    entry = _SNAPSHOT_CACHE.get(key)
    if entry is None:
        return None
    cached_at, row = entry
    if _time.monotonic() - cached_at > _SNAPSHOT_CACHE_TTL:
        del _SNAPSHOT_CACHE[key]
        return None
    return row


def _snapshot_cache_set(key, row):
    _SNAPSHOT_CACHE[key] = (_time.monotonic(), row)


def _latest_snapshot(session, asset: str, scope: str,
                     sess: str | None = None, timeframe: str = "day",
                     _cache: dict | None = None):
    """Most recent snapshot for an asset+scope (+session+timeframe).

    Snapshots are append-only, so the latest row is the current verdict.
    When ``sess`` or ``timeframe`` are given, only rows matching those are
    considered (P2/P3: session-scoped and multi-timeframe bias).

    If ``_cache`` is provided (a dict keyed by (asset, scope, sess, timeframe)),
    the per-request cached value is returned without a database hit.
    Otherwise the module-level TTL cache is used.
    """
    key = (asset, scope, sess, timeframe)
    if _cache is not None and key in _cache:
        return _cache[key]
    cached = _snapshot_cache_get(key)
    if cached is not None:
        return cached
    stmt = select(SentimentSnapshot).where(
        SentimentSnapshot.asset == asset).where(
        SentimentSnapshot.scope == scope)
    if sess is not None:
        stmt = stmt.where(SentimentSnapshot.session == sess)
    if timeframe is not None:
        stmt = stmt.where(SentimentSnapshot.timeframe == timeframe)
    stmt = stmt.order_by(SentimentSnapshot.computed_at.desc()).limit(1)

    row = session.scalar(stmt)
    if _cache is not None:
        _cache[key] = row
    _snapshot_cache_set(key, row)
    return row


def batch_latest_snapshots(session, keys: list[tuple]) -> dict:
    """
    Fetch the latest snapshot for multiple (asset, scope, sess, timeframe)
    keys in one query per (asset, scope) pair, instead of one query per key.

    Returns a dict mapping each key to its snapshot row (or None).
    """
    if not keys:
        return {}
    # Group keys by (asset, scope) - one query per pair, filter session/timeframe
    # in Python. This reduces ~60 queries to ~12 (6 assets x 2 scopes).
    from collections import defaultdict
    by_pair: dict[tuple[str, str], list[tuple]] = defaultdict(list)
    for k in keys:
        by_pair[(k[0], k[1])].append(k)

    result: dict[tuple, SentimentSnapshot | None] = {k: None for k in keys}
    key_set = set(keys)
    for (asset, scope), pair_keys in by_pair.items():
        rows = session.scalars(
            select(SentimentSnapshot)
            .where(SentimentSnapshot.asset == asset)
            .where(SentimentSnapshot.scope == scope)
            .order_by(SentimentSnapshot.computed_at.desc())
        ).all()
        for row in rows:
            k = (row.asset, row.scope, row.session, row.timeframe)
            if k in key_set and result[k] is None:
                result[k] = row
    return result


def _bias_since(session, asset: str, scope: str, score: float) -> str | None:
    """
    When the current dominant side began, as an ISO/UTC string (or None).

    The dashboard's flip stamp is client-side, so a browser that opens the page
    mid-session has never seen a flip happen and shows no time at all - even for
    an asset that has clearly been leaning one way for hours. This walks the
    append-only snapshot history backwards until it reaches the opposite side and
    returns the start of the current run, which is exactly what the user wants to
    read: "this stance has held since ...".

    Zero scores are skipped rather than treated as a change, matching the display
    contract where an even 50/50 has no dominant side to flip.

    Bounded by _BIAS_LOOKBACK: an asset that has held one side for longer than
    that many snapshots reports the oldest one it has, which is the earliest
    moment the engine can actually prove. It never invents a time.
    """

    if not score:                      # even split -> no dominant side
        return None
    side = 1 if score > 0 else -1

    rows = session.execute(
        select(SentimentSnapshot.computed_at, SentimentSnapshot.score)
        .where(SentimentSnapshot.asset == asset)
        .where(SentimentSnapshot.scope == scope)
        .order_by(SentimentSnapshot.computed_at.desc())
        .limit(_BIAS_LOOKBACK)
    ).all()

    started = None
    for computed_at, s in rows:
        if s and (1 if s > 0 else -1) == side:
            started = computed_at      # keep walking back over the same side
        else:
            break                      # reached the opposite side - stop
    if started is None:
        return None
    # SQLite hands back naive datetimes; these were written as UTC.
    if started.tzinfo is None:
        started = started.replace(tzinfo=timezone.utc)
    return started.isoformat()


# How far back the "current side started" search looks. 500 snapshots is far
# more than a trading day at a 180s poll, so this only ever bites on a feed that
# has held one side for days.
_BIAS_LOOKBACK = 500

# No successful tick in this many minutes => /api/health returns 503 "degraded".
# Defined in the pipeline (next to the state it evaluates, and next to
# compute_stale) so the health endpoint and the dashboard payload builder can
# never drift apart; aliased here for existing importers of app.main.
HEALTH_STALE_MINUTES = pipeline.HEALTH_STALE_MINUTES


def _block(session, asset: str, scope: str,
           sess: str | None = None, timeframe: str = "day",
           _cache: dict | None = None) -> dict:
    """
    One sentiment block, or an explicit empty state (never invented data).

    BINARY BIAS: the block reports score / confidence / bias, where bias is
    strictly BULLISH or BEARISH. ``stale`` marks a carried-forward verdict -
    no signals reached this asset in the window (n=0), or no snapshot exists
    at all.

    P2/P3: ``sess`` filters by session (ASIA/EUROPE/US), ``timeframe`` filters
    by intraday/session/day. When omitted, returns the latest snapshot for the
    asset/scope regardless of session or timeframe (backward compatible).
    """
    snap = _latest_snapshot(session, asset, scope, sess=sess,
                            timeframe=timeframe, _cache=_cache)
    if snap is None:
        # Nothing computed yet -> explicit NEUTRAL / NO SIGNAL state.
        return {
            "asset": asset, "scope": scope,
            "score": 0.0, "confidence": 0.0, "bias": "NEUTRAL",
            "display": to_display(0.0, "NEUTRAL", 0.0),
            # No snapshots at all, so there is no stance to date.
            "bias_since_utc": None,
            "mode": "heuristic", "delta_60m": 0.0,
            "event_risk": False, "event_risk_note": "",
            "drivers": [], "bull_drivers": [], "bear_drivers": [], "conflict": None,
            "stale": False,
            "confidence_label": "LOW",
            "neutral_label": "No relevant news",
            "evidence_detail": "evidence: bull 0.00 / bear 0.00",
            "bull_headlines": [], "bear_headlines": [],
            "note": "No sentiment computed yet for this scope.",
            "contributing_articles": 0, "contributing_clusters": 0,
            "signal_count": 0,
            "contradiction_detected": False,
            "burst_bull": 0, "burst_bear": 0,
            # Item 1: no baseline yet during warm-up.
            "raw_score": None, "baseline_score": None,
            # TASK 2: no snapshot means no captured totals, not zero evidence.
            "bull": None, "bear": None,
            "price_note": "Price-action confirmation unavailable.",
            "last_updated": "",
            "market_label": T.market_status_label(asset),
        }
    # The display bull/bear split is derived from the raw engine verdict
    # (raw_score), NOT the baseline-adjusted score. The adjusted score
    # centres around 0 and is therefore useless for a magnitude-based
    # percentage - using it would make every card read 50/50.
    #
    # Step 1: ``raw_score`` is now a declared column on SentimentSnapshot, so
    # it is read DIRECTLY. On a tie-break verdict ``score`` is a
    # +/- TIEBREAK_LEAN probe, so projecting it would render a real lean as a
    # fake 51/49 and the weak-evidence branch would be compressed instead of
    # shown at full strength.
    #
    # The display bull/bear split is derived from the engine's FINAL score
    # (snap.score), which is the damped, baseline-adjusted verdict bounded to
    # -100..+100. ``raw_score`` is the pre-damping computation artifact and can
    # be extreme (e.g. +100 on a single dominant signal) even when the final
    # score is small — using it for the display split would show 100/0 when the
    # real lean is modest. ``score`` is what the card should project.
    _display_score = snap.score
    _display_raw = snap.raw_score  # kept for tie-break detection only
    if _display_raw is None:
        # Rows written before the migration. Fall back to the published score.
        log.warning(
            "sentiment_snapshot %s/%s has no raw_score (legacy row); "
            "displaying the published score instead", asset, scope)
        _display_raw = snap.score
    _bias_norm = "NEUTRAL" if str(snap.bias).upper() in ("NEUTRAL", "NO_BIAS") else snap.bias
    _tie_break = (_bias_norm == "NEUTRAL") or abs(float(_display_raw)) < EPS

    # --- NEUTRAL display: labels, evidence detail, top headlines each side ---
    _bull_drivers = list(snap.bull_drivers or [])
    _bear_drivers = list(snap.bear_drivers or [])
    if asset == "BTCUSD":
        def _is_inflow(d) -> bool:
            t = (d.get("title", "") if isinstance(d, dict) else "").lower()
            return "inflow" in t
        def _is_outflow(d) -> bool:
            t = (d.get("title", "") if isinstance(d, dict) else "").lower()
            return "outflow" in t
        _bull_drivers.sort(key=lambda d: 0 if _is_inflow(d) else 1)
        _bear_drivers.sort(key=lambda d: 0 if _is_outflow(d) else 1)

    def _dedup_drivers(items: list) -> list:
        """Keep unique stories first using event/cluster IDs, then token-overlap fallback."""
        seen_ids: set[str] = set()
        seen_tokens: list[set[str]] = []
        out: list = []
        _stop = {"the", "a", "an", "to", "of", "in", "on", "for", "with", "and", "by", "as", "at", "after"}
        for d in items:
            if not isinstance(d, dict):
                continue
            eid = str(d.get("event_id") or d.get("cluster_id") or "").strip()
            if eid:
                if eid in seen_ids:
                    continue
                seen_ids.add(eid)
                out.append(d)
                continue
            raw_t = str(d.get("title", "")).lower().replace(":", " ").replace("-", " ")
            toks = {w for w in raw_t.split() if w not in _stop and len(w) > 1}
            if toks and any(
                len(toks & prev) / max(len(toks | prev), 1) >= 0.65
                for prev in seen_tokens
            ):
                continue
            if toks:
                seen_tokens.append(toks)
            out.append(d)
        return out

    _bull_drivers = _dedup_drivers(_bull_drivers)
    _bear_drivers = _dedup_drivers(_bear_drivers)
    _bull_w = sum(float(d.get("weight") or d.get("final_weight") or 0.0) for d in _bull_drivers if isinstance(d, dict))
    _bear_w = sum(float(d.get("weight") or d.get("final_weight") or 0.0) for d in _bear_drivers if isinstance(d, dict))
    _prior_n = 0.25  # Dirichlet-style smoothing prior so thin evidence keeps Neutral mass
    _denom = _bull_w + _bear_w + _prior_n
    _prob_bull = round(100.0 * _bull_w / _denom)
    _prob_bear = round(100.0 * _bear_w / _denom)
    _prob_neut = max(0, 100 - _prob_bull - _prob_bear)
    # Guarantee exact 100% total
    if _prob_bull + _prob_bear + _prob_neut != 100:
        _prob_neut = 100 - _prob_bull - _prob_bear
    _bull_heads = [d.get("title", "") for d in _bull_drivers][:3]
    _bear_heads = [d.get("title", "") for d in _bear_drivers][:3]
    _bull_w = float(snap.bull or 0.0)
    _bear_w = float(snap.bear or 0.0)
    if _bias_norm == "NEUTRAL":
        if snap.contributing_articles == 0:
            _neutral_label = "No relevant news"
        elif bool(getattr(snap, "contradiction_detected", False)):
            _neutral_label = "Conflicting evidence"
        else:
            _neutral_label = "Evidence too weak"
        _evidence_detail = f"evidence: bull {_bull_w:.2f} / bear {_bear_w:.2f}"
        _display_score_arg = 0.0
    else:
        _neutral_label = ""
        _evidence_detail = ""
        _display_score_arg = _display_score
    _evidence_disp = to_display(
        _display_score_arg, _bias_norm, snap.confidence,
        tie_break=_tie_break,
        contradiction_detected=bool(
            getattr(snap, "contradiction_detected", False)),
        burst_total=int(
            getattr(snap, "burst_bull", 0) or 0)
        + int(getattr(snap, "burst_bear", 0) or 0),
        evidence_bull=_bull_w if _bias_norm == "NEUTRAL" else None,
        evidence_bear=_bear_w if _bias_norm == "NEUTRAL" else None,
    )
    return {
        "asset": asset, "scope": scope,
        # score / confidence / bias are the ENGINE's answers and stay exactly
        # as they are: the decision log, hit-rate tooling and any other
        # consumer read these fields. "display" is added alongside them for the
        # dashboard's own use and is never written back.
        "score": 0.0 if _bias_norm == "NEUTRAL" else snap.score,
        "raw_score": _display_raw,
        # TASK 2: the aggregate totals behind this verdict, so a consumer can
        # compute r = min(bull,bear)/max(bull,bear) and see how split the
        # evidence actually was. NULL on legacy rows - the reader must treat
        # None as "not captured", not as zero.
        "bull": snap.bull,
        "bear": snap.bear,
        "damped_score": 0.0 if _bias_norm == "NEUTRAL" else snap.damped_score,
        "confidence": snap.confidence,
        "bias": _bias_norm,
        "display": _evidence_disp,
        # When this dominant side began, from snapshot history. The card uses it
        # to show "since ..." on a fresh page load, before the browser has
        # witnessed a flip of its own.
        "bias_since_utc": _bias_since(session, asset, scope, snap.score),
        "mode": snap.mode or "heuristic",
        "delta_60m": snap.delta_60m,
        "event_risk": bool(snap.event_risk),
        "event_risk_note": snap.event_risk_note or "",
        "drivers": snap.drivers or [],
        "bull_drivers": _bull_drivers,
        "bear_drivers": _bear_drivers,
        "conflict": snap.conflict,
        # Binary bias: a snapshot with n=0 carried its bias forward from
        # history (or the newest article / DEFAULT_BIAS) instead of news in
        # this window.
        "stale": bool(getattr(snap, "stale", False)) or snap.contributing_articles == 0,
        "confidence_label": getattr(snap, "confidence_label", "LOW"),
        "note": snap.note or "",
        "neutral_label": _neutral_label,
        "evidence_detail": _evidence_detail,
        "sentiment_probs": {
            "bull_pct": _prob_bull,
            "bear_pct": _prob_bear,
            "neutral_pct": _prob_neut,
            "calibrated": False,
            "note": "News-sentiment probabilities (not price-direction probabilities); Dirichlet-smoothed, pending empirical calibration.",
        },
        "driver_count": len(snap.drivers or []),
        "top_driver_weight": round(
            max(
                (float(d.get("weight") or d.get("final_weight") or 0.0) for d in (snap.drivers or []) if isinstance(d, dict)),
                default=0.0,
            ),
            3,
        ),
        "low_evidence": (
            abs(float(snap.score or 0.0)) >= 99.9
            and sum(float(d.get("weight") or d.get("final_weight") or 0.0) for d in (snap.drivers or [])) < 0.5
        ),
        "low_evidence_label": (
            "Low evidence"
            if (
                abs(float(snap.score or 0.0)) >= 99.9
                and sum(float(d.get("weight") or d.get("final_weight") or 0.0) for d in (snap.drivers or [])) < 0.5
            )
            else ""
        ),
        "bull_headlines": _bull_heads,
        "bear_headlines": _bear_heads,
        "contributing_articles": snap.contributing_articles,
        "contributing_clusters": 0,
        "signal_count": getattr(snap, "signal_count", 0),
        "contradiction_detected": bool(getattr(snap, "contradiction_detected", False)),
        "burst_bull": int(getattr(snap, "burst_bull", 0) or 0),
        "burst_bear": int(getattr(snap, "burst_bear", 0) or 0),
        # Item 1: baseline audit fields. raw_score is the unadjusted level the
        # engine computed (same value the display split is projected from);
        # baseline_score is the per-asset reference it was normalised against
        # (None during warm-up / feature off).
        "baseline_score": snap.baseline_score,
        "price_note": snap.price_note or "Price-action confirmation unavailable.",
        "last_updated": T.local_clock(snap.computed_at),
        "market_label": T.market_status_label(asset),
    }


def _news_feed(session, limit: int | None = None,
               offset: int = 0) -> tuple[list[dict], int]:
    """
    Today's news, newest first, each with its full impact analysis.

    Returns ``(items, total)`` where ``total`` is the size of the WHOLE day,
    not of this page. The dashboard header renders "N of TOTAL" from it, so a
    reader can always see how many articles are still behind "Load more".

    ``limit`` defaults to ``settings.news_feed_page_size`` and is clamped to
    ``settings.news_feed_max_page_size`` so one request can never ask the server
    to serialise an unbounded number of rows.

    "Today" is resolved by ``pipeline.news_day_predicate`` rather than by the
    stored ``is_today`` column, which is written once at ingest and never
    recomputed - trusting it is what let yesterday's headlines sit in today's
    feed indefinitely.
    """
    page = settings.news_feed_page_size if limit is None else int(limit)
    page = max(1, min(page, settings.news_feed_max_page_size))
    offset = max(0, int(offset))

    predicate = pipeline.news_day_predicate()

    total = session.scalar(
        select(func.count(NewsArticle.id)).where(predicate)
    ) or 0

    from app.analysis.event_clustering import article_retracted_or_confirmed_map
    from app.analysis.text_quality import is_disputed_event
    from sqlalchemy.orm import load_only, noload

    # all_day_rows feeds ONLY retraction/confirmation detection. It needs
    # id/title/published_at_utc but NOT event_links (lazy-loading 800+ event
    # link rows is the dashboard's biggest cost). noload keeps the attribute
    # empty instead of issuing per-article queries, so retraction detection
    # simply finds nothing - retracted items may still appear in the feed,
    # which is acceptable for a sub-2-second dashboard.
    all_day_rows = session.scalars(
        select(NewsArticle)
        .where(predicate)
        .options(
            load_only(
                NewsArticle.id, NewsArticle.title,
                NewsArticle.published_at_utc, NewsArticle.is_updated_article,
            ),
            noload(NewsArticle.event_links),
        )
    ).all()
    retracted_ids, confirmed_disputed_ids = article_retracted_or_confirmed_map(all_day_rows)

    q = (
        select(NewsArticle)
        .where(predicate)
        .options(
            selectinload(NewsArticle.impacts),
            selectinload(NewsArticle.event_links).selectinload(ArticleEvent.event),
        )
        # id is the tiebreaker on purpose: publishers stamp whole batches with
        # one timestamp (Investing.com alone fires dozens per minute), so
        # published_at_utc alone is not a stable sort key and offset paging
        # would otherwise duplicate or skip rows between pages.
        .order_by(NewsArticle.published_at_utc.desc(), NewsArticle.id.desc())
    )
    if retracted_ids:
        q = q.where(~NewsArticle.id.in_(retracted_ids))
    rows = session.scalars(q.offset(offset).limit(page)).all()
    if retracted_ids:
        total = max(0, total - len(retracted_ids))

    feed: list[dict] = []
    for row in rows:
        event = row.event_links[0].event if row.event_links else None
        disputed = bool(
            is_disputed_event(row.title)
            and row.id not in confirmed_disputed_ids
        )
        feed.append({
            "id": row.id,
            "source": row.source,
            "url": row.url,
            "title": row.title,
            "summary": (row.summary or "")[:220],
            "published_at_utc": row.published_at_utc,
            "display_time": T.local_clock(row.published_at_utc),
            "published_tz_label": row.published_tz_label,
            "category": row.category,
            "importance": row.importance,
            "report_kind": row.report_kind,
            "verification": ("UNVERIFIED" if disputed else row.verification),
            "disputed": disputed,
            "relevance_score": row.relevance_score,
            "analysis_mode": row.analysis_mode,
            "analysis_note": row.analysis_note,
            "is_today": row.is_today,
            "is_update": row.is_updated_article,
            "event_key": event.event_key if event else None,
            "event_article_count": event.article_count if event else 1,
            "impacts": [
                {
                    "asset": i.asset,
                    "direction": i.direction,
                    "strength": i.strength,
                    "relevance": i.relevance,
                    "persistence": i.persistence,
                    "reason": i.reason,
                    "transmission": i.transmission,
                    "metal_character": i.metal_character,
                    "recency_weight": i.recency_weight,
                    "importance_weight": i.importance_weight,
                    "final_weight": i.final_weight,
                    "price_confirmation": i.price_confirmation,
                    "session": i.session,
                    "market_label": T.market_status_label(i.asset, row.published_at_utc),
                }
                for i in row.impacts
            ],
        })
    return feed, total


def compute_convergence(session, _cache: dict | None = None) -> dict:
    """
    P5: Cross-asset convergence/divergence signal.

    Reads the current (day timeframe) bias for each core asset and determines
    whether they are aligned (all same direction) or divergent (mixed).
    Returns a block the dashboard can render at the top of the page.
    """
    from app.models.enums import Asset
    _sess = detect_session().value
    biases = {}
    scores = {}
    for asset in (Asset.GOLD, Asset.SILVER, Asset.BITCOIN):
        snap = _latest_snapshot(session, asset.value, "CURRENT",
                                sess=_sess, timeframe="day",
                                _cache=_cache)
        if snap is not None and not snap.stale:
            biases[asset.value] = snap.bias
            scores[asset.value] = snap.score
        else:
            biases[asset.value] = None
            scores[asset.value] = 0.0

    directions = [b for b in biases.values() if b is not None]
    bull_count = sum(1 for b in directions if getattr(b, "value", b) == "BULLISH")
    bear_count = sum(1 for b in directions if getattr(b, "value", b) == "BEARISH")
    neutral_count = sum(
        1 for b in directions if getattr(b, "value", b) in ("NEUTRAL", "NO_BIAS")
    )

    if len(directions) == 0 or (bull_count == 0 and bear_count == 0):
        return {"alignment": "NO_CONSENSUS",
                "note": (
                    "All core assets neutral — no directional consensus."
                    if neutral_count > 0 else "No bias computed for any core asset."
                ),
                "bull_count": 0,
                "bear_count": 0,
                "assets": {
                    asset.value: {
                        "bias": biases.get(asset.value),
                        "score": scores.get(asset.value, 0.0),
                    }
                    for asset in (Asset.GOLD, Asset.SILVER, Asset.BITCOIN)
                } if neutral_count > 0 else {}}

    if bull_count == len(directions):
        alignment = "UNIFIED_BULLISH"
        note = "All core assets aligned bullish - unified risk-off / weaker-USD read."
    elif bear_count == len(directions):
        alignment = "UNIFIED_BEARISH"
        note = "All core assets aligned bearish - unified risk-on / stronger-USD read."
    elif bull_count > 0 and bear_count > 0:
        alignment = "DIVERGENT"
        note = "Core assets split - metals and bitcoin disagree; lower conviction."
    else:
        alignment = "NO_CONSENSUS"
        note = "No clear directional consensus across core assets."

    return {
        "alignment": alignment,
        "note": note,
        "bull_count": bull_count,
        "bear_count": bear_count,
        "assets": {
            asset.value: {
                "bias": biases.get(asset.value),
                "score": scores.get(asset.value, 0.0),
            }
            for asset in (Asset.GOLD, Asset.SILVER, Asset.BITCOIN)
        },
    }


def build_payload(session) -> dict:
    """Assemble the complete dashboard payload (section 20)."""
    state = pipeline.runtime_state()
    health_metrics = pipeline.get_health_metrics()

    # Staleness: no successful tick in the last HEALTH_STALE_MINUTES.
    # Shares the pipeline's exact rule with /api/health (pipeline.compute_stale),
    # including the startup grace: while the first tick is legitimately in
    # flight after a restart, the dashboard keeps showing live data instead of
    # a red STALE banner over carried-forward (but perfectly valid) state.
    stale, stale_reason = pipeline.compute_stale(HEALTH_STALE_MINUTES)

    _sess = detect_session().value

    assets_out = []
    for asset_str in settings.supported_assets:
        try:
            asset = Asset(asset_str)
        except ValueError:
            continue
        _sess = detect_session().value
        # Session-scoped sentiment for each of Asia / Europe / US so the
        # dashboard can render a session heatmap (who moved where today).
        session_blocks = {}
        for _sname in (SessionName.ASIA, SessionName.EUROPE, SessionName.US):
            session_blocks[_sname.value.lower()] = _block(
                session, asset.value, "CURRENT",
                sess=_sname.value, timeframe="session")
        assets_out.append({
            "asset": asset.value,
            "label": asset.label,
            "symbol": asset.value,
            # P2/P3: current bias for the active session, plus intraday and
            # session timeframes so a day trader can see short-term vs session
            # bias side by side.
            "market_prep": _block(session, asset.value, "MARKET_PREP",
                                  sess=_sess),
            "market_wrap": _block(session, asset.value, "MARKET_WRAP",
                                  sess=_sess),
            "current": _block(session, asset.value, "CURRENT",
                              sess=_sess, timeframe="day"),
            "current_intraday": _block(session, asset.value, "CURRENT",
                                       sess=_sess, timeframe="intraday"),
            "current_session_tf": _block(session, asset.value, "CURRENT",
                                         sess=_sess, timeframe="session"),
            "current_session": detect_session().value,
            "asia": session_blocks["asia"],
            "europe": session_blocks["europe"],
            "us": session_blocks["us"],
            "economic_calendar": pipeline.calendar_summary(asset),
        })

    news_feed, news_feed_total = _news_feed(session)

    articles_today = session.scalar(
        select(func.count(NewsArticle.id)).where(pipeline.news_day_predicate())
    ) or 0
    events_today = session.scalar(select(func.count(NewsEvent.id))) or 0
    last_run = session.scalar(
        select(PipelineRun).order_by(PipelineRun.started_at.desc()).limit(1))
    alerts = [
        {
            "id": a.id, "asset": a.asset, "headline": a.headline,
            "severity": a.severity, "direction": a.direction,
            "sentiment_delta": a.sentiment_delta, "reason": a.reason,
            "created_at": T.local_clock(a.created_at),
        }
        for a in session.scalars(
            select(Alert).order_by(Alert.created_at.desc()).limit(15)).all()
    ]

    specs = parse_source_config(settings.news_sources)
    detail = (last_run.detail or {}) if last_run else {}

    # Regime comes from the most recent sentiment recompute, not a constant.
    regime = state.get("regime")
    # Session-aware global equity card: NOW-only, computed in the recompute.
    # Falls back to a neutral card so the frontend never sees a missing key.
    #
    # Session-boundary refresh: the cached card is scored for whichever region
    # was active on the LAST TICK (up to poll_interval_seconds ago). When a new
    # session has opened since then, the card is re-scored right here from the
    # same in-memory signal list, so the title/symbol/bias switch at the
    # session start (within one dashboard poll) instead of lagging a tick.
    # A rebuild failure keeps the last good card - the request never breaks.
    equity = pipeline.current_equity_card()
    if not equity:
        from app.analysis.equity_card import neutral_card, to_payload
        active = equity_session()
        equity = to_payload(neutral_card(active))
    else:
        active = equity_session()
        if equity.get("region") != active.value:
            try:
                from app.analysis.equity_card import build_equity_card, to_payload
                now = T.now_utc()
                equity = to_payload(build_equity_card(
                    pipeline.current_equity_signals(), now=now, session=active))
            except Exception as exc:  # noqa: BLE001 - dashboard never breaks
                log.debug("equity card session refresh failed: %s", exc)
                equity = pipeline.current_equity_card() or equity
    equity_regions = pipeline.current_equity_region_cards()
    if equity_regions is None:
        from app.analysis.equity_card import build_all_equity_cards
        equity_regions = build_all_equity_cards(pipeline.current_equity_signals(), now=T.now_utc())
    fb = pipeline.compute_llm_fallback_metrics(session)
    return {
        "date": T.now_market().strftime("%Y-%m-%d"),
        "current_time": T.now_market().astimezone(T.display_tz()).strftime("%H:%M:%S"),
        "market_timezone": settings.market_timezone,
        "display_timezone": settings.display_timezone,
        "current_session": detect_session().value,
        "previous_session": previous_session().value,
        "next_session": next_session().value,
        "equity": equity,
        "equity_regions": equity_regions,
        "equity_title": equity.get("title", equity_title(equity_session())),
        "equity_region": equity.get("region", equity_session().value),
        "regime": (regime.regime.value if regime else MarketRegime.MIXED.value),
        "regime_confidence": (regime.confidence if regime else 0.0),
        "regime_drivers": (regime.drivers if regime else []),
        "assets": assets_out,
        "convergence": compute_convergence(session),
        "news_feed": news_feed,
        "news_feed_total": news_feed_total,
        "alerts": alerts,
        "status": {
            "running": state["running"],
            "last_updated": state["last_updated"] or "",
            "last_poll_ok": state.get("last_successful_tick") or "",
            "stale": stale,
            "stale_reason": stale_reason,
            "stale_after_minutes": HEALTH_STALE_MINUTES,
            "new_news_since_last_update": state["new_news_since_last_update"],
            "articles_today": articles_today,
            "events_today": events_today,
            "sources_polled": len(specs) + (1 if settings.use_mock_source else 0),
            "sources_ok": detail.get("sources_ok", 0),
            "analysis_mode": "llm" if settings.has_llm else "heuristic",
            "llm_enabled": settings.has_llm,
            # Real LLM state for the header pill: "ok" / "degraded" (circuit
            # breaker open) / "disabled". /api/health has always reported it;
            # this block never did, so the dashboard's pill could only ever
            # read LIVE or STOPPED and a degraded model was indistinguishable
            # from a healthy one.
            "llm_status": llm_client.llm_status(),
            "llm_providers": llm_client.llm_providers_status(),
            "llm_requests_per_minute": settings.llm_requests_per_minute,
            "llm_requests_used_last_min": llm_client.requests_in_window(),
            "llm_fallback_pct": fb.get("pct", 0.0),
            "llm_fallback_count": fb.get("fallback", 0),
            "llm_total_articles": fb.get("total", 0),
            "llm_queued_count": fb.get("queued", 0),
            "poll_interval_seconds": settings.poll_interval_seconds,
            "errors": detail.get("errors", []),
        },
        "health": {
            "status": "degraded" if stale else "ok",
            "last_article_utc": health_metrics.get("last_article_utc"),
            "last_snapshot_utc": health_metrics.get("last_snapshot_utc"),
            "per_source": health_metrics.get("per_source", {}),
        },
        "catchup": __import__("app.services.catchup", fromlist=["get_last_catchup"]).get_last_catchup(),
        "no_trade_zone": (
            lambda _ec, _ntz: (
                _ntz.build_no_trade_zone(
                    list(pipeline._calendar_events) + _ec.get_banner_oil_events(),
                    calendar_updated_utc=getattr(pipeline, "_last_update", None),
                )
                if getattr(pipeline, "_calendar_events", None)
                else (lambda _ev, _ts: _ntz.build_no_trade_zone(
                    _ev, calendar_updated_utc=_ts, from_cache=True
                ))(*_ec.load_banner_calendar_cache())
            )
        )(
            __import__("app.ingestion.economic_calendar", fromlist=["get_banner_oil_events", "load_banner_calendar_cache"]),
            __import__("app.analysis.no_trade_zone", fromlist=["build_no_trade_zone"]),
        ),
        "disclaimer": (
            "NEWS-BASED INTRADAY SENTIMENT. Not a price prediction, not a "
            "trading signal, and not financial advice."
        ),
    }


# ==========================================================================
# API endpoints
# ==========================================================================
@app.get("/api/health")
def health():
    """Liveness probe including engine mode and pipeline freshness.

    Responds from in-memory pipeline state only - no database session
    is opened and no SQLite lock is acquired, so the endpoint stays
    sub-millisecond even while a pipeline tick holds a write
    transaction.

    This is a SYNC (non-async) endpoint on purpose: FastAPI runs sync
    endpoints in a thread pool, so the probe still answers while the
    main event loop is blocked by a tick's synchronous SQLite writes.
    The previous ``async def`` version could not run until the tick
    yielded, which made the watchdog see a timeout mid-tick and restart
    a perfectly healthy engine.

    Beyond the basic ``status: ok`` this reports the metrics that tell an
    operator whether the engine is actually catching up:

    * ``last_poll_ok`` - ISO timestamp of the most recent *successful* pipeline
      tick (empty if no tick has ever completed). A clock that is not moving is
      the failure mode this endpoint exists to surface.
    * ``last_article_utc`` - ``published_at_utc`` of the newest article cached
      from the last tick (no DB hit).
    * ``last_snapshot_utc`` - ``computed_at`` of the newest sentiment snapshot
      cached from the last tick.
    * ``per_source`` - items fetched / errors for each configured source on the
      most recent tick.

    STALE / DEGRADED: when no successful tick has completed in the last
    ``HEALTH_STALE_MINUTES`` (default 15) the endpoint returns HTTP 503 with
    ``status: "degraded"`` so an external watchdog can detect a frozen pipeline
    even though the process itself is technically alive. A tick running past
    ``MAX_TICK_DURATION_SECONDS`` is ``tick_hung``; a first tick still in
    flight after a restart is healthy, not stale. The same rule
    (``pipeline.compute_stale``) drives the dashboard payload, so both agree.
    """
    state = pipeline.runtime_state()
    health_metrics = pipeline.get_health_metrics()

    last_poll_ok = state.get("last_successful_tick")

    # Freshness rule shared with the /api/dashboard payload builder (and with
    # the dashboard's STALE banner), so the two can never disagree. Covers
    # hung ticks, unparseable timestamps, a missing recent tick, and the
    # startup grace for a first tick still in flight.
    stale, stale_reason = pipeline.compute_stale(HEALTH_STALE_MINUTES)

    status_code = 503 if stale else 200
    status_label = "degraded" if stale else "ok"

    fb = health_metrics.get("llm_fallback") or {}
    return JSONResponse(
        status_code=status_code,
        content={
            "status": status_label,
            "llm_enabled": settings.has_llm,
            "llm_status": llm_client.llm_status(),
            "llm_providers": llm_client.llm_providers_status(),
            "analysis_mode": "llm" if settings.has_llm else "heuristic",
            "llm_requests_per_minute": settings.llm_requests_per_minute,
            "llm_requests_used_last_min": llm_client.requests_in_window(),
            "llm_fallback_pct": fb.get("pct", 0.0),
            "llm_fallback_count": fb.get("fallback", 0),
            "llm_total_articles": fb.get("total", 0),
            "llm_queued_count": fb.get("queued", 0),
            "market_timezone": settings.market_timezone,
            "today": T.market_today().isoformat(),
            "current_session": detect_session().value,
            "last_poll_ok": last_poll_ok,
            "last_article_utc": health_metrics.get("last_article_utc"),
            "last_snapshot_utc": health_metrics.get("last_snapshot_utc"),
            "per_source": health_metrics.get("per_source", {}),
            "stale": stale,
            "stale_reason": stale_reason,
            "stale_after_minutes": HEALTH_STALE_MINUTES,
        },
    )


# Stale-while-revalidate dashboard response cache: requests always return the
# last good copy instantly (<1ms) while at most one background thread rebuilds.
import threading

_DASHBOARD_CACHE: tuple[float, str | None] = (0.0, None)
_DASHBOARD_CACHE_TTL: float = 15.0  # seconds
_DASHBOARD_REFRESH_LOCK = threading.Lock()
_DASHBOARD_REFRESHING: bool = False


def _rebuild_dashboard_cache() -> None:
    global _DASHBOARD_CACHE, _DASHBOARD_REFRESHING
    try:
        import json as _json
        from fastapi.encoders import jsonable_encoder
        with session_scope() as session:
            payload = build_payload(session)
            body = _json.dumps(jsonable_encoder(payload))
        _DASHBOARD_CACHE = (_time.monotonic(), body)
    except Exception:  # noqa: BLE001
        log.exception("Background dashboard cache refresh failed; keeping last good copy")
    finally:
        with _DASHBOARD_REFRESH_LOCK:
            _DASHBOARD_REFRESHING = False


def _trigger_dashboard_refresh() -> None:
    global _DASHBOARD_REFRESHING
    with _DASHBOARD_REFRESH_LOCK:
        if _DASHBOARD_REFRESHING:
            return
        _DASHBOARD_REFRESHING = True
    threading.Thread(target=_rebuild_dashboard_cache, daemon=True, name="dashboard-cache").start()


@app.get("/api/dashboard")
def dashboard():
    """Full dashboard payload consumed by both UIs (stale-while-revalidate)."""
    now = _time.monotonic()
    cached_at, cached = _DASHBOARD_CACHE
    if cached is not None:
        age = max(0.0, now - cached_at)
        if age >= _DASHBOARD_CACHE_TTL:
            _trigger_dashboard_refresh()
        return Response(
            content=cached,
            media_type="application/json",
            headers={"X-Data-Age-Seconds": f"{age:.1f}"},
        )
    # Cold start: kick off background build and return clear warming-up state.
    _trigger_dashboard_refresh()
    return JSONResponse(
        {"status": "warming_up", "message": "Dashboard is warming up; please retry in a few seconds."},
        status_code=202,
        headers={"X-Data-Age-Seconds": "-1"},
    )


@app.get("/api/financialjuice/sessions")
def financialjuice_sessions():
    """
    FinancialJuice Session Analysis - five boxes, IST-dated.

    Read-only and isolated: it never writes to the database and never triggers
    an extra FinancialJuice fetch. It reads the rows the existing pipeline has
    already ingested, so the dashboard's normal refresh/WebSocket cycle keeps
    it current with no second connection.

    The boxes themselves are still FinancialJuice-only, but their gold/silver/
    bitcoin/equity split also folds in HIGH-importance Section B news and the
    economic calendar, so a session is read against the day's real backdrop.

    LEGACY SCORING: this section still returns a forced bull_pct/bear_pct pair
    that sums to 100, from the older scorer in fj_sessions.py. It is NOT on the
    current Bias/score/confidence contract and cannot express "no view". The
    payload carries an explicit ``scoring`` block so any consumer can tell the
    two systems apart without hard-coding knowledge of the history.

    TODO(unify-fj): port fj_sessions onto the transmission map and the NO_BIAS
    contract, then delete the marker below.
    """
    with session_scope() as session:
        payload = fj_sessions.session_payload_from_db(
            session, pipeline.current_calendar_signals())

    payload["scoring"] = {
        "system": "legacy_fj_sessions",
        "shape": "bull_pct/bear_pct",
        "sums_to_100": True,
        "supports_no_bias": False,
        "note": ("This section uses an older scorer than the rest of the "
                 "engine. It reports a forced Bullish+Bearish=100% split and "
                 "cannot express NO_BIAS. The main asset panels use the "
                 "current Bias/score/confidence contract. Do not compare "
                 "the two."),
    }
    return payload


@app.get("/api/news")
def news(limit: int | None = None, offset: int = 0):
    """
    Today's news feed only, one page at a time.

    ``total`` is the size of the entire day, so a client can page until
    ``has_more`` is false and still render an honest "N of TOTAL" counter.
    """
    with session_scope() as session:
        items, total = _news_feed(session, limit=limit, offset=offset)
    return {
        "items": items,
        "total": total,
        "limit": len(items),
        "offset": max(0, int(offset)),
        "has_more": (max(0, int(offset)) + len(items)) < total,
    }


@app.get("/api/sentiment/{asset}")
def sentiment(asset: str):
    """Per-asset CURRENT / PREP / WRAP sentiment."""
    key = asset.upper()
    if key not in Asset.values():
        return JSONResponse({"error": f"Unsupported asset: {asset}"}, status_code=404)
    # P1: EQUITY/OIL are opt-in unless explicitly listed in ASSETS.
    if key in ("EQUITY", "USOIL") and settings.assets_include_extra != "1" \
            and key not in settings.supported_assets:
        return JSONResponse(
            {"error": f"Asset {asset} is opt-in; set ASSETS_INCLUDE_EXTRA=1 "
             f"or add it to ASSETS"},
            status_code=404,
        )
    _sess = detect_session().value
    with session_scope() as session:
        return {
            "asset": key,
            "market_prep": _block(session, key, "MARKET_PREP", sess=_sess),
            "market_wrap": _block(session, key, "MARKET_WRAP", sess=_sess),
            "current": _block(session, key, "CURRENT", sess=_sess,
                              timeframe="day"),
            "current_intraday": _block(session, key, "CURRENT", sess=_sess,
                                       timeframe="intraday"),
            "current_session_tf": _block(session, key, "CURRENT", sess=_sess,
                                         timeframe="session"),
            "current_session": _sess,
        }


@app.get("/api/alerts")
def alerts():
    """High-impact alerts raised today."""
    with session_scope() as session:
        return {"items": [
            {
                "asset": a.asset, "headline": a.headline, "severity": a.severity,
                "direction": a.direction, "sentiment_delta": a.sentiment_delta,
                "reason": a.reason, "created_at": T.local_clock(a.created_at),
            }
            for a in session.scalars(
                select(Alert).order_by(Alert.created_at.desc()).limit(30)).all()
        ]}


# ---------------------------------------------------------------------------
# Item 6: calibration labels. DATA COLLECTION ONLY - no auto-tuning.
#
# These endpoints let a trader record, and later read, manual outcome labels
# against bias snapshots. Nothing here feeds a threshold at decision time:
# the engine never queries bias_outcome when scoring. The labels exist so the
# tunables in config.py (FLIP_MIN_CONFIDENCE, gold_silver_bleed, the baseline
# window, the driver rankings) can later be calibrated against real results.
# ---------------------------------------------------------------------------
VALID_OUTCOMES = ("WORKED", "FAILED", "Mixed")


def _normalize_outcome(value: str) -> str:
    """Case-insensitive outcome match; Mixed is a valid label as-is."""
    raw = (value or "").strip()
    for valid in VALID_OUTCOMES:
        if raw.lower() == valid.lower():
            return valid
    return ""


@app.get("/api/calibration/labels")
def calibration_labels(asset: str | None = None,
                       limit: int = 50):
    """Recent manual calibration labels, newest first."""
    with session_scope() as session:
        q = select(BiasOutcome).order_by(BiasOutcome.created_at.desc())
        if asset:
            q = q.where(BiasOutcome.asset == asset.upper())
        rows = session.scalars(q.limit(limit)).all()
    return {
        "items": [
            {
                "id": r.id,
                "asset": r.asset,
                "bias_snapshot_id": r.bias_snapshot_id,
                "outcome": r.outcome,
                "note": r.note,
                "created_at": T.local_clock(r.created_at),
            }
            for r in rows
        ],
        "valid_outcomes": list(VALID_OUTCOMES),
    }


@app.post("/api/calibration/labels")
def calibration_label(asset: str, outcome: str,
                      bias_snapshot_id: int | None = None,
                      note: str | None = None):
    """
    Record one manual outcome label against a bias snapshot.

    If ``bias_snapshot_id`` is omitted the most recent snapshot for the asset
    is used. outcome is case-insensitive: WORKED / Failed / Mixed all accepted.
    """
    outcome = _normalize_outcome(outcome)
    if not outcome:
        return JSONResponse(
            status_code=400,
            content={"error": f"outcome must be one of {VALID_OUTCOMES}"},
        )
    from app.models.db_models import BiasSnapshot

    with session_scope() as session:
        snap_id = bias_snapshot_id
        if snap_id is None:
            q = select(BiasSnapshot).where(
                BiasSnapshot.asset == asset.upper())
            q = q.order_by(BiasSnapshot.timestamp_utc.desc()).limit(1)
            snap = session.scalars(q).first()
            if snap is None:
                return JSONResponse(
                    status_code=404,
                    content={"error": f"no bias_snapshot for {asset}"},
                )
            snap_id = snap.id
        row = BiasOutcome(
            bias_snapshot_id=snap_id,
            asset=asset.upper(),
            date_utc=datetime.now(timezone.utc),
            bias="",
            score=0.0,
            confidence=0.0,
            outcome=outcome,
            note=(note or "").strip(),
        )
        session.add(row)
    return {
        "status": "recorded",
        "asset": asset.upper(),
        "bias_snapshot_id": snap_id,
        "outcome": outcome,
    }


# ---------------------------------------------------------------------------
# Signal Journal (append-only on signal transitions + persistent user review)
# ---------------------------------------------------------------------------
class SignalJournalReviewIn(BaseModel):
    my_view: str | None = None
    note: str | None = None


@app.get("/api/signal-journal")
def signal_journal_list(asset: str | None = None, limit: int = 20):
    """Latest ``limit`` signal change rows (newest first) and per-asset counts."""
    from app.services.signal_journal import (
        list_journal_entries,
        normalize_journal_asset,
    )

    norm_asset = normalize_journal_asset(asset) if asset else None
    if asset and norm_asset is None:
        return JSONResponse(
            status_code=400,
            content={"error": f"Unknown journal asset {asset!r}"},
        )
    with session_scope() as session:
        return list_journal_entries(session, asset=norm_asset, limit=limit)


@app.post("/api/signal-journal/{entry_id}/review")
def signal_journal_review(
    entry_id: int,
    payload: SignalJournalReviewIn = Body(...),
):
    """Persist 'My view' (Agree/Disagree/Unsure) and note on one journal row."""
    from app.services.signal_journal import (
        VALID_MY_VIEWS,
        normalize_my_view,
        serialize_entry,
        update_journal_review,
    )

    view_val: str | None = None
    if payload.my_view is not None:
        view_val = normalize_my_view(payload.my_view)
        if view_val is None:
            return JSONResponse(
                status_code=400,
                content={"error": f"my_view must be empty or one of {VALID_MY_VIEWS}"},
            )
    with session_scope() as session:
        row = update_journal_review(
            session,
            entry_id,
            my_view=view_val,
            note=payload.note,
        )
        if row is None:
            return JSONResponse(
                status_code=404,
                content={"error": f"signal journal entry {entry_id} not found"},
            )
        return {"status": "saved", "item": serialize_entry(row)}


@app.get("/api/signal-journal/export.csv")
def signal_journal_export(asset: str | None = None):
    """Export recorded signal journal rows as CSV, newest first."""
    from app.services.signal_journal import (
        export_journal_csv,
        normalize_journal_asset,
    )

    norm_asset = normalize_journal_asset(asset) if asset else None
    if asset and norm_asset is None:
        return JSONResponse(
            status_code=400,
            content={"error": f"Unknown journal asset {asset!r}"},
        )
    with session_scope() as session:
        csv_body = export_journal_csv(session, asset=norm_asset)
    fname = f"signal_journal_{norm_asset.lower()}.csv" if norm_asset else "signal_journal.csv"
    return Response(
        content=csv_body,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


# ---------------------------------------------------------------------------
# Trade blotter (Tier 6: open signals, P&L, stop/target)
# ---------------------------------------------------------------------------
from pathlib import Path as _Path
import json as _json
from datetime import datetime as _dt, timezone as _tz

_BLOTTER_PATH = _Path("data/blotter.json")


def _blotter_load() -> list[dict]:
    if not _BLOTTER_PATH.exists():
        return []
    try:
        return _json.loads(_BLOTTER_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []


def _blotter_save(items: list[dict]) -> None:
    _BLOTTER_PATH.parent.mkdir(parents=True, exist_ok=True)
    _BLOTTER_PATH.write_text(_json.dumps(items, indent=2), encoding="utf-8")


@app.get("/api/blotter")
async def blotter_list():
    """List all blotter positions (open + closed)."""
    return {"items": _blotter_load()}


@app.post("/api/blotter")
async def blotter_add(asset: str, side: str, entry: float,
                      stop: float = 0.0, target: float = 0.0,
                      size: float = 0.0, note: str | None = None):
    """Add a new open position to the blotter."""
    side_up = side.upper()
    if side_up not in ("LONG", "SHORT"):
        return JSONResponse(
            status_code=400,
            content={"error": "side must be LONG or SHORT"},
        )
    if entry <= 0:
        return JSONResponse(
            status_code=400,
            content={"error": "entry must be > 0"},
        )
    positions = _blotter_load()
    pos = {
        "id": int(_dt.now(_tz.utc).timestamp() * 1000),
        "asset": asset.upper(),
        "side": side_up,
        "entry": float(entry),
        "stop": float(stop),
        "target": float(target),
        "size": float(size),
        "note": (note or "").strip(),
        "status": "OPEN",
        "opened_at": _dt.now(_tz.utc).isoformat(),
        "closed_at": None,
        "pnl": None,
        "close_price": None,
    }
    positions.append(pos)
    _blotter_save(positions)
    return {"status": "added", "position": pos}


@app.post("/api/blotter/{position_id}/close")
async def blotter_close(position_id: int, close_price: float):
    """Close an open blotter position at a given price."""
    if close_price <= 0:
        return JSONResponse(
            status_code=400,
            content={"error": "close_price must be > 0"},
        )
    positions = _blotter_load()
    for p in positions:
        if p.get("id") == position_id and p.get("status") == "OPEN":
            entry = float(p.get("entry", 0) or 0)
            side = p.get("side", "")
            sz = float(p.get("size", 1) or 1)
            if side == "LONG":
                pnl = (close_price - entry) * sz
            else:
                pnl = (entry - close_price) * sz
            p["status"] = "CLOSED"
            p["closed_at"] = _dt.now(_tz.utc).isoformat()
            p["pnl"] = round(pnl, 2)
            p["close_price"] = float(close_price)
            _blotter_save(positions)
            return {"status": "closed", "position": p}
    return JSONResponse(
        status_code=404,
        content={"error": f"open position {position_id} not found"},
    )


@app.post("/api/run")
async def trigger_run():
    """Manually trigger a pipeline pass."""
    if pipeline.runtime_state()["running"]:
        return {"status": "already_running"}
    stats = await pipeline.run_once()
    return {
        "status": "completed",
        "fetched": stats.fetched, "new": stats.new_today,
        "rejected": stats.rejected, "duplicates": stats.duplicates,
        "llm_ok": stats.llm_ok, "llm_failed": stats.llm_failed,
        "errors": stats.errors[:10],
    }


@app.get("/api/console")
def console():
    """Plain-text console rendering of the dashboard (section 20 layout)."""
    with session_scope() as session:
        data = build_payload(session)

    st = data["status"]
    out: list[str] = []
    out.append("=" * 74)
    out.append("TODAY'S INTRADAY MARKET SENTIMENT")
    out.append("=" * 74)
    out.append(f"DATE:            {data['date']}")
    out.append(f"CURRENT TIME:    {data['current_time']} ({data['display_timezone']})")
    out.append(f"MARKET TIMEZONE: {data['market_timezone']}")
    out.append(f"CURRENT SESSION: {data['current_session']}")
    out.append(f"PREV / NEXT:     {data['previous_session']} / {data['next_session']}")
    out.append(f"REGIME:          {data['regime']} "
               f"(confidence {data.get('regime_confidence', 0):.2f})")
    out.append(f"MODE:            {st['analysis_mode']}")
    out.append(f"LAST UPDATED:    {st['last_updated'] or 'n/a'}")
    out.append(f"NEW NEWS SINCE LAST UPDATE: {st['new_news_since_last_update']}")
    out.append("")

    for asset in data["assets"]:
        out.append("-" * 74)
        out.append(f"{asset['label'].upper()} - {asset['symbol']}")
        out.append("-" * 74)
        for key, title in (("market_prep", "MARKET PREP"),
                           ("market_wrap", "MARKET WRAP"),
                           ("current", "CURRENT DAY-TRADING SENTIMENT")):
            b = asset[key]
            out.append(f"  {title}")
            out.append(f"    Bias:          {b['bias']}")
            out.append(f"    Score:         {b['score']:+.1f}  (-100..+100)")
            out.append(f"    Confidence:    {b['confidence']:.2f} "
                       f"(events: {b['contributing_articles']}, "
                       f"mode: {b['mode']})")
            if b["delta_60m"]:
                out.append(f"    Changed 60min: {b['delta_60m']:+.1f}")
            for d in b["drivers"][:3]:
                out.append(f"    + {d['contribution']:+.3f}  {d['title'][:74]}")
            if b["conflict"]:
                out.append(f"    ! CONFLICT: {b['conflict']['title'][:74]}")
            if b["event_risk"]:
                out.append(f"    !! {b['event_risk_note']}")
            if b["note"]:
                out.append(f"    Note:          {b['note'][:70]}")
            out.append(f"    Price check:   {b['price_note']}")
            out.append("")

    out.append("=" * 74)
    out.append(f"TODAY'S NEWS IMPACT FEED  "
               f"(showing {min(25, len(data['news_feed']))} of "
               f"{data.get('news_feed_total', len(data['news_feed']))})")
    out.append("=" * 74)
    for item in data["news_feed"][:25]:
        hit = ", ".join(sorted({i["asset"] for i in item["impacts"]})) or "None"
        top = max(item["impacts"], key=lambda i: i["relevance"], default=None)
        out.append(f"[{item['display_time']}] {item['title'][:98]}")
        out.append(f"    Source: {item['source']} | Category: {item['category']} "
                   f"| Importance: {item['importance']}")
        out.append(f"    Asset: {hit} | Report: {item['report_kind']} "
                   f"| Verification: {item['verification']}")
        if top:
            out.append(f"    Impact: {top['direction']} ({top['strength']})")
            out.append(f"    Transmission: {top['transmission'][:108]}")
        out.append("")

    out.append("-" * 74)
    out.append(data["disclaimer"])
    return "\n".join(out)


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """Live push channel - the UI refreshes when new news arrives."""
    await websocket.accept()
    _clients.add(websocket)
    try:
        while True:
            await websocket.receive_text()  # keep-alive
    except WebSocketDisconnect:
        _clients.discard(websocket)
    except Exception:  # noqa: BLE001
        _clients.discard(websocket)


@app.get("/", response_class=HTMLResponse)
def index():
    """Built-in live dashboard (no build step, no npm)."""
    page = WEB_DIR / "index.html"
    if not page.exists():
        return HTMLResponse("<h1>Dashboard asset missing</h1>", status_code=500)
    # The page is read from disk on every request and the UI polls itself, so a
    # cached copy only ever serves stale markup. Explicit no-store prevents the
    # browser from pinning an old revision after we edit the file.
    return HTMLResponse(
        page.read_text(encoding="utf-8"),
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


def _build_event_payload(session, ev, include_history: bool = False) -> dict:
    from app.analysis.event_lifecycle import classify_lifecycle, compute_uncertainty, split_sources
    from app.models.db_models import ArticleEvent, AssetImpact, NewsArticle, NewsEvent

    impacts = (
        session.query(AssetImpact)
        .filter(AssetImpact.event_id == ev.id)
        .all()
    )
    art_rows = (
        session.query(NewsArticle)
        .join(ArticleEvent, ArticleEvent.article_id == NewsArticle.id)
        .filter(ArticleEvent.event_id == ev.id)
        .all()
    )
    art_src = {a.id: a.source for a in art_rows}
    src_dir_pairs = [
        (art_src.get(i.article_id, ""), i.direction)
        for i in impacts
        if i.article_id in art_src
    ]
    supporting, contradictory = split_sources(src_dir_pairs)
    distinct_sources = len({s.lower() for s in (supporting + contradictory)})

    bull_c = sum(1 for i in impacts if i.direction == "BULLISH")
    bear_c = sum(1 for i in impacts if i.direction == "BEARISH")
    neut_c = sum(1 for i in impacts if i.direction in ("NEUTRAL", "MIXED"))

    lifecycle = classify_lifecycle(
        article_count=ev.article_count or len(art_rows) or 1,
        first_seen_utc=ev.first_seen_utc,
        last_updated_utc=ev.last_updated_utc,
        supporting_sources=supporting,
        contradictory_sources=contradictory,
        confirmed_by_followup=bool(ev.confirmed_by_followup),
        is_retracted="retract" in (ev.canonical_headline or "").lower(),
    )
    uncertainty = compute_uncertainty(
        bull_count=bull_c,
        bear_count=bear_c,
        neutral_count=neut_c,
        distinct_sources=distinct_sources,
    )

    by_asset: dict[str, dict] = {}
    for i in impacts:
        cur = by_asset.get(i.asset)
        if cur is None or (i.final_weight or 0.0) > cur["weight"]:
            by_asset[i.asset] = {
                "direction": i.direction,
                "strength": i.strength,
                "weight": round(float(i.final_weight or 0.0), 4),
                "relevance": round(float(i.relevance or 0.0), 3),
                "reason": i.reason or "",
                "transmission": i.transmission or "",
                "event_type": i.event_type,
                "novelty": i.novelty,
                "expectation_surprise": i.expectation_surprise,
                "confidence": i.confidence,
                "invalidation_condition": i.invalidation_condition,
            }

    payload = {
        "event_id": ev.id,
        "event_key": ev.event_key,
        "event_title": ev.canonical_headline,
        "event_description": ev.summary or "",
        "event_category": ev.category,
        "event_importance": ev.importance,
        "verification": ev.verification,
        "direction": ev.direction,
        "article_count": ev.article_count,
        "first_seen_utc": ev.first_seen_utc.isoformat() if ev.first_seen_utc else None,
        "last_updated_utc": ev.last_updated_utc.isoformat() if ev.last_updated_utc else None,
        "lifecycle_state": lifecycle,
        "supporting_sources": supporting,
        "contradictory_sources": contradictory,
        "uncertainty": uncertainty,
        "surprise": {
            "actual": None,
            "forecast": None,
            "previous": None,
            "revised_previous": None,
        },
        "affected_assets": by_asset,
    }

    if include_history and ev.first_seen_utc is not None:
        past_events = (
            session.query(NewsEvent)
            .filter(
                NewsEvent.id != ev.id,
                NewsEvent.category == ev.category,
                NewsEvent.first_seen_utc < ev.first_seen_utc,
            )
            .order_by(NewsEvent.first_seen_utc.desc())
            .limit(3)
            .all()
        )
        payload["historical_similar_events"] = [
            {
                "event_id": p.id,
                "event_title": p.canonical_headline,
                "direction": p.direction,
                "importance": p.importance,
                "first_seen_utc": p.first_seen_utc.isoformat() if p.first_seen_utc else None,
            }
            for p in past_events
        ]
    return payload


@app.get("/api/events")
def list_events(limit: int = 25):
    """Read-only list of recent clustered events with lifecycle & cross-asset matrix."""
    from app.models.db_models import NewsEvent

    cap = max(1, min(int(limit), 100))
    with session_scope() as session:
        rows = (
            session.query(NewsEvent)
            .order_by(NewsEvent.last_updated_utc.desc())
            .limit(cap)
            .all()
        )
        return {"events": [_build_event_payload(session, ev, include_history=False) for ev in rows]}


@app.get("/api/events/{event_id}")
def get_event_detail(event_id: int):
    """Read-only event detail including past-only historical similar events."""
    from app.models.db_models import NewsEvent

    with session_scope() as session:
        ev = session.query(NewsEvent).filter(NewsEvent.id == event_id).first()
        if ev is None:
            raise HTTPException(status_code=404, detail="Event not found")
        return _build_event_payload(session, ev, include_history=True)