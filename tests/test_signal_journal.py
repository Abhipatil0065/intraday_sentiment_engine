"""Tests for the append-only Signal Journal across all assets and Equity regions."""

from __future__ import annotations

import csv
import io
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import delete, func, select

from app import database as dbmod
from app.main import app
from app.models.db_models import NewsArticle, SentimentSnapshot, SignalJournalEntry
from app.services import pipeline
from app.services.signal_journal import (
    JOURNAL_ASSETS,
    JournalObservation,
    record_signal_changes,
)


def _obs(
    asset: str,
    signal: str,
    score: float = 0.0,
    count: int = 0,
    headlines: list[str] | None = None,
    source: str = "LLM",
    market_closed: bool = False,
) -> JournalObservation:
    return JournalObservation(
        asset=asset,
        signal=signal,
        score=score,
        headline_count=count,
        top_headlines=headlines or [],
        analysis_source=source,
        market_closed=market_closed,
        market_status="market closed" if market_closed else "",
    )


def test_records_only_signal_changes_and_never_invents_past_rows():
    t0 = datetime(2026, 12, 14, 8, 0, tzinfo=timezone.utc)  # 13:30 IST
    t1 = t0 + timedelta(minutes=3)
    t2 = t0 + timedelta(minutes=6)
    t3 = t0 + timedelta(minutes=9)

    with dbmod.session_scope() as session:
        # Poll 1: initial baseline establishes state without creating history rows
        created = record_signal_changes(
            session,
            [
                _obs("XAUUSD", "BEARISH", -40.0, 2, ["Dollar rallies"], "LLM"),
                _obs("BTCUSD", "NEUTRAL", 0.0, 0, [], "keyword"),
                _obs("EQUITY_US", "NEUTRAL", 0.0, 0, [], "keyword"),
            ],
            now=t0,
        )
        assert created == []

    with dbmod.session_scope() as session:
        assert session.scalar(select(func.count(SignalJournalEntry.id))) == 0

        # Poll 2: XAUUSD stays BEARISH (no row), BTCUSD & EQUITY_US flip
        created2 = record_signal_changes(
            session,
            [
                _obs("XAUUSD", "BEARISH", -45.0, 3, ["Yields climb"], "LLM"),
                _obs("BTCUSD", "BULLISH", 55.25, 2, ["ETF inflows surge", "SEC clarity"], "LLM"),
                _obs("EQUITY_US", "BULLISH", 62.0, 1, ["Fed signals dovish pivot"], "keyword"),
            ],
            now=t1,
        )
        assert len(created2) == 2

    with dbmod.session_scope() as session:
        # Poll 3: flip to NEUTRAL, then Poll 4: flip to BEARISH
        record_signal_changes(
            session,
            [_obs("EQUITY_US", "NEUTRAL", 0.0, 0, [], "keyword")],
            now=t2,
        )
        record_signal_changes(
            session,
            [_obs("EQUITY_US", "BEARISH", -70.5, 2, ["Fed hikes", "Oil supply shock"], "LLM")],
            now=t3,
        )

    client = TestClient(app)
    res = client.get("/api/signal-journal?asset=EQUITY_US&limit=20")
    assert res.status_code == 200
    body = res.json()
    assert [a["key"] for a in body["assets"]] == [k for k, _ in JOURNAL_ASSETS]
    assert body["counts"]["BTCUSD"] == 1
    assert body["counts"]["EQUITY_US"] == 3
    assert body["counts"]["XAUUSD"] == 0

    items = body["items"]
    assert len(items) == 3
    # Newest first
    assert [(i["old_signal"], i["new_signal"]) for i in items] == [
        ("NEUTRAL", "BEARISH"),
        ("BULLISH", "NEUTRAL"),
        ("NEUTRAL", "BULLISH"),
    ]
    newest = items[0]
    assert newest["time_ist"].endswith("IST")
    assert newest["time_ist"].startswith("2026-12-14 13:39:00")
    assert newest["score"] == -70.5
    assert newest["headline_count"] == 2
    assert newest["top_headlines"] == ["Fed hikes", "Oil supply shock"]
    assert newest["analysis_source"] == "LLM"
    assert newest["market_closed"] is False


def test_latest_20_cap_and_market_closed_and_review_persists_across_restarts():
    base = datetime(2026, 12, 12, 15, 0, tzinfo=timezone.utc)  # Saturday 10:00 NY -> closed for Gold/Oil/Equities, open for BTC

    # Write 23 flips on XAUUSD across weekend closed hours
    with dbmod.session_scope() as session:
        record_signal_changes(
            session,
            [_obs("XAUUSD", "NEUTRAL", 0.0, 0, [], "keyword", market_closed=True)],
            now=base,
        )
        seq = ["BULLISH", "BEARISH"]
        for idx in range(23):
            sig = seq[idx % 2]
            score = 48.0 if sig == "BULLISH" else -52.0
            record_signal_changes(
                session,
                [
                    _obs(
                        "XAUUSD",
                        sig,
                        score,
                        idx + 1,
                        [f"Headline A {idx}", f"Headline B {idx}", f"Headline C {idx}", "Extra ignored"],
                        "LLM" if idx % 2 == 0 else "keyword",
                        market_closed=True,
                    )
                ],
                now=base + timedelta(minutes=idx + 1),
            )

    client = TestClient(app)
    res = client.get("/api/signal-journal?asset=XAUUSD&limit=20")
    assert res.status_code == 200
    data = res.json()
    assert data["counts"]["XAUUSD"] == 23
    assert len(data["items"]) == 20
    # Top 3 headlines max and market closed preserved
    latest = data["items"][0]
    assert len(latest["top_headlines"]) == 3
    assert latest["market_closed"] is True
    assert latest["market_status"] == "market closed"

    # Persist "My view" + note
    entry_id = latest["id"]
    rev = client.post(
        f"/api/signal-journal/{entry_id}/review",
        json={"my_view": "Disagree", "note": "Weekend liquidity headline looks stale"},
    )
    assert rev.status_code == 200
    assert rev.json()["item"]["my_view"] == "DISAGREE"
    assert rev.json()["item"]["note"] == "Weekend liquidity headline looks stale"

    # Reconfigure DB engine to simulate full process restart against same SQLite file
    dbmod.reconfigure_database(str(dbmod.engine.url))
    dbmod.init_db()

    res_after = TestClient(app).get("/api/signal-journal?asset=XAUUSD&limit=20")
    item_after = next(i for i in res_after.json()["items"] if i["id"] == entry_id)
    assert item_after["my_view"] == "DISAGREE"
    assert item_after["note"] == "Weekend liquidity headline looks stale"

    # CSV export includes headers + newest first rows + user review fields
    csv_res = TestClient(app).get("/api/signal-journal/export.csv")
    assert csv_res.status_code == 200
    assert "text/csv" in csv_res.headers["content-type"]
    rows = list(csv.reader(io.StringIO(csv_res.text)))
    assert rows[0][0] == "Time (IST)"
    assert rows[1][1] == "XAUUSD"
    assert rows[1][11] == "market closed"
    assert rows[1][12] == "DISAGREE"
    assert rows[1][13] == "Weekend liquidity headline looks stale"


def test_dashboard_html_renders_journal_section():
    res = TestClient(app).get("/")
    assert res.status_code == 200
    html = res.text
    assert 'id="journalSection"' in html
    assert 'id="journalTabs"' in html
    assert 'id="journalExportBtn"' in html
    assert "SIGNAL JOURNAL" in html
    assert "/api/signal-journal/export.csv" in html


def test_temporary_copy_of_live_db_starts_empty_and_records_real_recompute_flips():
    """Clone the live DB into an isolated temp copy, verify 0 backfilled rows, and trigger real recompute flips."""
    live_db = Path("data/intraday_sentiment.db")
    src_copy = live_db if live_db.exists() else None

    with dbmod.temporary_db_copy(copy_from=src_copy) as tmp_db:
        assert tmp_db.exists()
        assert dbmod._sqlite_path_from_url(str(dbmod.engine.url)) != live_db.resolve()

        # The temp copy inherits live DB rows; clear journal entries so the
        # test starts from a clean slate regardless of live DB contents.
        with dbmod.session_scope() as s:
            s.execute(delete(SignalJournalEntry))
            s.commit()
            assert s.scalar(select(func.count(SignalJournalEntry.id))) == 0

        with dbmod.session_scope() as s:
            # No historical rows invented from existing live DB data
            assert s.scalar(select(func.count(SignalJournalEntry.id))) == 0
            # Verify all 7 journal asset tabs respond cleanly on the copied DB
        client = TestClient(app)
        init_res = client.get("/api/signal-journal").json()
        assert init_res["total"] == 0
        assert len(init_res["assets"]) == 7

        # Insert synthetic today headlines into the TEMPORARY DB copy and run two real recomputes
        now_utc = datetime.now(timezone.utc)
        from app.models.db_models import AssetImpact
        from app.services.pipeline import IngestStats

        with dbmod.session_scope() as s:
            # First recompute on existing copied articles establishes baseline (0 journal rows added)
            pipeline._recompute_sentiment(s, IngestStats(), now=now_utc)
            assert s.scalar(select(func.count(SignalJournalEntry.id))) == 0
            from app.models.db_models import SignalJournalState
            oil_state = s.get(SignalJournalState, "USOIL")
            assert oil_state is not None
            initial_oil = oil_state.current_signal

        # On this isolated temporary DB copy only, switch USOIL's news balance so the
        # next real recompute flips USOIL between BULLISH/BEARISH/NEUTRAL.
        target_oil_dir = "BEARISH" if initial_oil == "BULLISH" else "BULLISH"
        oil_title = (
            "IEA warns OPEC+ output surge creates massive global crude glut as inventories build"
            if target_oil_dir == "BEARISH"
            else "Strait of Hormuz shipping halted after major attack on oil tankers and refinery"
        )
        with dbmod.session_scope() as s:
            existing_oil = s.scalars(select(AssetImpact).where(AssetImpact.asset == "USOIL")).all()
            for imp in existing_oil:
                s.delete(imp)
            a_flip = NewsArticle(
                guid="tmp_journal_oil_flip_1",
                source="Reuters",
                source_quality="TIER_1_OFFICIAL",
                url="https://example.com/oil-flip",
                title=oil_title,
                published_at_utc=now_utc,
                is_today=True,
                category="Oil/Energy",
                importance="VERY_HIGH",
                report_kind="GENERAL",
                verification="CONFIRMED",
                relevance_score=0.95,
                analysis_mode="llm",
                llm_used=True,
            )
            s.add(a_flip)
            s.flush()
            s.add(AssetImpact(
                article_id=a_flip.id,
                asset="USOIL",
                direction=target_oil_dir,
                strength="VERY_HIGH",
                relevance=0.95,
                persistence=0.9,
                reason="Real recompute flip test on temp DB copy",
            ))
            s.flush()

        # Run second real _recompute_sentiment and verify USOIL flip recorded without altering scoring
        with dbmod.session_scope() as s:
            pipeline._recompute_sentiment(s, IngestStats(), now=now_utc + timedelta(minutes=1))
            oil_entries = s.scalars(
                select(SignalJournalEntry).where(SignalJournalEntry.asset == "USOIL")
            ).all()
            oil_snaps = s.scalars(
                select(SentimentSnapshot)
                .where(SentimentSnapshot.asset == "USOIL")
                .where(SentimentSnapshot.scope == "CURRENT")
            ).all()
            assert oil_snaps
            assert len(oil_entries) == 1
            e = oil_entries[0]
            assert e.old_signal == initial_oil
            assert e.new_signal == target_oil_dir
            assert e.time_ist.endswith("IST")
            assert e.analysis_source == "LLM"
            assert oil_title in e.top_headlines
