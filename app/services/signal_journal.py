"""
Persistent Signal Journal (news-only).

Records a row ONLY when an asset's published signal changes between
BULLISH, BEARISH, and NEUTRAL. Never invents backfill rows, never alters
scoring weights, and holds no price inputs.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.logging_conf import get_logger
from app.models.db_models import SignalJournalEntry, SignalJournalState, utcnow
from app.utils import timeutils as T

log = get_logger(__name__)

JOURNAL_ASSETS: tuple[tuple[str, str], ...] = (
    ("XAUUSD", "Gold"),
    ("XAGUSD", "Silver"),
    ("BTCUSD", "Bitcoin"),
    ("EQUITY_US", "Equities · US"),
    ("EQUITY_EUROPE", "Equities · Europe"),
    ("EQUITY_ASIA", "Equities · Asia"),
    ("USOIL", "Oil"),
)
JOURNAL_ASSET_LABELS: dict[str, str] = dict(JOURNAL_ASSETS)
VALID_JOURNAL_ASSETS: frozenset[str] = frozenset(JOURNAL_ASSET_LABELS.keys())
VALID_SIGNALS: frozenset[str] = frozenset({"BULLISH", "BEARISH", "NEUTRAL"})
VALID_MY_VIEWS: tuple[str, ...] = ("AGREE", "DISAGREE", "UNSURE")


@dataclass(frozen=True)
class JournalObservation:
    """Single current verdict observed after a recompute pass."""

    asset: str
    signal: str
    score: float
    headline_count: int = 0
    top_headlines: list[str] = field(default_factory=list)
    analysis_source: str = "keyword"
    market_closed: bool = False
    market_status: str = ""


def asset_label(asset_key: str) -> str:
    return JOURNAL_ASSET_LABELS.get(asset_key, asset_key)


def normalize_journal_asset(raw: str | None) -> str | None:
    if not raw:
        return None
    key = raw.strip().upper()
    if key in VALID_JOURNAL_ASSETS:
        return key
    aliases = {
        "GOLD": "XAUUSD",
        "SILVER": "XAGUSD",
        "BITCOIN": "BTCUSD",
        "BTC": "BTCUSD",
        "OIL": "USOIL",
        "US": "EQUITY_US",
        "EUROPE": "EQUITY_EUROPE",
        "ASIA": "EQUITY_ASIA",
    }
    return aliases.get(key)


def normalize_signal(raw: object) -> str:
    val = str(getattr(raw, "value", raw) or "").strip().upper()
    if val in ("BULLISH", "BEARISH"):
        return val
    return "NEUTRAL"


def normalize_analysis_source(mode: str | None) -> str:
    val = (mode or "").strip().lower()
    if val == "llm":
        return "LLM"
    if val == "mixed":
        return "LLM + keyword"
    return "keyword"


def normalize_my_view(raw: str | None) -> str | None:
    if raw is None:
        return ""
    cleaned = raw.strip().upper()
    if cleaned == "":
        return ""
    if cleaned in VALID_MY_VIEWS:
        return cleaned
    return None


def format_time_ist(utc_dt: datetime) -> str:
    """Format an instant in Asia/Kolkata IST with date + 24h time."""
    ref = utc_dt
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=timezone.utc)
    return ref.astimezone(T.IST).strftime("%Y-%m-%d %H:%M:%S IST")


def _driver_title(d: object) -> str:
    if isinstance(d, dict):
        return str(d.get("title") or "").strip()
    return str(getattr(d, "title", "") or "").strip()


def _driver_strength(d: object) -> float:
    if isinstance(d, dict):
        return abs(float(d.get("contribution") or d.get("weight") or 0.0))
    return abs(float(getattr(d, "contribution", 0.0) or getattr(d, "weight", 0.0) or 0.0))


def extract_top_headlines(
    drivers: Sequence = (),
    bull_drivers: Sequence = (),
    bear_drivers: Sequence = (),
    fallback_titles: Sequence[str] = (),
    limit: int = 3,
) -> list[str]:
    """Return up to ``limit`` unique real headlines without inventing items."""
    out: list[str] = []
    seen: set[str] = set()

    def _add(title: str) -> None:
        cleaned = (title or "").strip()
        if not cleaned:
            return
        k = cleaned.lower()
        if k in seen:
            return
        seen.add(k)
        out.append(cleaned)

    for d in drivers or ():
        _add(_driver_title(d))
        if len(out) >= limit:
            return out

    opposing = sorted(
        list(bull_drivers or ()) + list(bear_drivers or ()),
        key=_driver_strength,
        reverse=True,
    )
    for d in opposing:
        _add(_driver_title(d))
        if len(out) >= limit:
            return out

    for t in fallback_titles or ():
        _add(t)
        if len(out) >= limit:
            return out

    return out


def record_signal_changes(
    session: Session,
    observations: Sequence[JournalObservation],
    now: datetime | None = None,
) -> list[SignalJournalEntry]:
    """
    Compare current observations against stored state and append journal rows
    ONLY when a signal transitions between BULLISH, BEARISH, and NEUTRAL.

    First-ever observation for an asset seeds ``signal_journal_state`` without
    writing a journal entry so past rows are never fabricated.
    """
    ts = now or T.now_utc()
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)

    existing_states = {
        row.asset: row
        for row in session.scalars(select(SignalJournalState)).all()
    }
    created: list[SignalJournalEntry] = []

    for obs in observations:
        if obs.asset not in VALID_JOURNAL_ASSETS:
            continue
        new_sig = normalize_signal(obs.signal)
        state = existing_states.get(obs.asset)
        if state is None:
            state = SignalJournalState(
                asset=obs.asset,
                current_signal=new_sig,
                updated_at_utc=ts,
            )
            session.add(state)
            existing_states[obs.asset] = state
            continue

        old_sig = normalize_signal(state.current_signal)
        if old_sig == new_sig:
            continue

        closed = bool(obs.market_closed)
        status = (obs.market_status or (T.MARKET_CLOSED_LABEL if closed else "")).strip()
        entry = SignalJournalEntry(
            changed_at_utc=ts,
            time_ist=format_time_ist(ts),
            asset=obs.asset,
            old_signal=old_sig,
            new_signal=new_sig,
            score=round(float(obs.score), 2),
            headline_count=max(0, int(obs.headline_count)),
            top_headlines=[str(h).strip() for h in (obs.top_headlines or [])[:3] if str(h).strip()],
            analysis_source=(obs.analysis_source or "keyword").strip(),
            market_closed=closed,
            market_status=status if closed else "",
            my_view="",
            note="",
        )
        session.add(entry)
        state.current_signal = new_sig
        state.updated_at_utc = ts
        created.append(entry)

    session.flush()
    return created


def serialize_entry(entry: SignalJournalEntry) -> dict:
    changed = entry.changed_at_utc
    if changed and changed.tzinfo is None:
        changed = changed.replace(tzinfo=timezone.utc)
    rev_at = entry.review_updated_at_utc
    if rev_at and rev_at.tzinfo is None:
        rev_at = rev_at.replace(tzinfo=timezone.utc)
    return {
        "id": entry.id,
        "changed_at_utc": changed.isoformat() if changed else None,
        "time_ist": entry.time_ist or (format_time_ist(changed) if changed else ""),
        "asset": entry.asset,
        "asset_label": asset_label(entry.asset),
        "old_signal": entry.old_signal,
        "new_signal": entry.new_signal,
        "score": round(float(entry.score), 2),
        "headline_count": int(entry.headline_count or 0),
        "top_headlines": list(entry.top_headlines or [])[:3],
        "analysis_source": entry.analysis_source or "keyword",
        "market_closed": bool(entry.market_closed),
        "market_status": entry.market_status or (T.MARKET_CLOSED_LABEL if entry.market_closed else ""),
        "my_view": entry.my_view or "",
        "note": entry.note or "",
        "review_updated_at_utc": rev_at.isoformat() if rev_at else None,
    }


def list_journal_entries(
    session: Session,
    asset: str | None = None,
    limit: int = 20,
) -> dict:
    """Return latest ``limit`` journal rows (newest first) plus per-asset counts."""
    clamped_limit = max(1, min(int(limit or 20), 200))
    count_rows = session.execute(
        select(SignalJournalEntry.asset, func.count(SignalJournalEntry.id))
        .group_by(SignalJournalEntry.asset)
    ).all()
    counts: dict[str, int] = {k: 0 for k, _ in JOURNAL_ASSETS}
    for asset_key, cnt in count_rows:
        if asset_key in counts:
            counts[asset_key] = int(cnt or 0)

    q = select(SignalJournalEntry).order_by(
        SignalJournalEntry.changed_at_utc.desc(),
        SignalJournalEntry.id.desc(),
    )
    if asset:
        q = q.where(SignalJournalEntry.asset == asset)
    rows = session.scalars(q.limit(clamped_limit)).all()
    return {
        "assets": [{"key": k, "label": lbl} for k, lbl in JOURNAL_ASSETS],
        "counts": counts,
        "total": sum(counts.values()),
        "items": [serialize_entry(r) for r in rows],
    }


def update_journal_review(
    session: Session,
    entry_id: int,
    *,
    my_view: str | None = None,
    note: str | None = None,
) -> SignalJournalEntry | None:
    """Update persistent user review (my_view + note) on an existing journal row."""
    entry = session.get(SignalJournalEntry, entry_id)
    if entry is None:
        return None
    if my_view is not None:
        entry.my_view = my_view
    if note is not None:
        entry.note = note.strip()
    entry.review_updated_at_utc = utcnow()
    session.flush()
    return entry


def export_journal_csv(session: Session, asset: str | None = None) -> str:
    """Render recorded signal journal entries as CSV, newest first."""
    q = select(SignalJournalEntry).order_by(
        SignalJournalEntry.changed_at_utc.desc(),
        SignalJournalEntry.id.desc(),
    )
    if asset:
        q = q.where(SignalJournalEntry.asset == asset)
    rows = session.scalars(q).all()

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "Time (IST)",
        "Asset",
        "Asset Label",
        "Old Signal",
        "New Signal",
        "Score",
        "Headline Count",
        "Top Headline 1",
        "Top Headline 2",
        "Top Headline 3",
        "Source (LLM/Keyword)",
        "Market Status",
        "My View",
        "Note",
    ])
    for r in rows:
        heads = list(r.top_headlines or [])
        while len(heads) < 3:
            heads.append("")
        status = r.market_status or (T.MARKET_CLOSED_LABEL if r.market_closed else "")
        note = r.note or ""
        if str(r.new_signal).upper() == "NEUTRAL":
            note = f"{note} | split: bull 50% / bear 50%".strip(" |")
        writer.writerow([
            r.time_ist or format_time_ist(r.changed_at_utc),
            r.asset,
            asset_label(r.asset),
            r.old_signal,
            r.new_signal,
            f"{float(r.score):.2f}",
            int(r.headline_count or 0),
            heads[0],
            heads[1],
            heads[2],
            r.analysis_source or "keyword",
            status,
            r.my_view or "",
            note,
        ])
    return buf.getvalue()
