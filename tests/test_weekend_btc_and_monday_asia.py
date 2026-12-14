"""Tests for weekend Bitcoin collection/scoring and IST Monday Asian-session continuity."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from app.config import settings
from app.ingestion.base import RawArticle
from app.ingestion.news_fetcher import FetchReport
from app.market.session_detector import asset_session_multiplier
from app.models.db_models import Alert, AssetImpact, Base, NewsArticle, SentimentSnapshot
from app.models.enums import Asset, SessionName
from app.services import alerts, pipeline
from app.utils import timeutils as T

IST = ZoneInfo("Asia/Kolkata")


def _setup_test_db(tmp_path):
    db_path = tmp_path / "weekend_test.db"
    engine = create_engine(f"sqlite:///{db_path}")
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, expire_on_commit=False)


def test_ist_weekday_never_skips_monday_asian_session(monkeypatch):
    # Even when MARKET_TIMEZONE is America/New_York (as in .env), weekday checks use IST.
    monkeypatch.setattr(settings, "market_timezone", "America/New_York", raising=False)
    monkeypatch.setattr(settings, "news_weekdays_only", True, raising=False)

    # Monday 00:05 IST = Sunday 18:35 UTC = Sunday 13:35 EST
    mon_early_ist = datetime(2026, 12, 14, 0, 5, tzinfo=IST).astimezone(timezone.utc)
    # Monday 05:30 IST = Monday 00:00 UTC = Sunday 19:00 EST (Tokyo open / Asian session)
    mon_asia_open = datetime(2026, 12, 14, 5, 30, tzinfo=IST).astimezone(timezone.utc)
    # Monday 09:15 IST = Monday 03:45 UTC = Sunday 22:45 EST
    mon_india_open = datetime(2026, 12, 14, 9, 15, tzinfo=IST).astimezone(timezone.utc)

    for ts in (mon_early_ist, mon_asia_open, mon_india_open):
        assert T.is_market_weekday(ts) is True
        assert pipeline.is_weekend_btc_only_mode(ts) is False
        assert pipeline.weekend_carryover_window(ts) is not None

    # Monday 04:00 IST is Sunday 22:30 UTC; metal multiplier must use IST (no weekend discount).
    mon_0400_ist = datetime(2026, 12, 14, 4, 0, tzinfo=IST).astimezone(timezone.utc)
    sun_0400_ist = datetime(2026, 12, 13, 4, 0, tzinfo=IST).astimezone(timezone.utc)
    assert asset_session_multiplier("XAUUSD", SessionName.ASIA, "Geopolitics", now=mon_0400_ist) > (
        asset_session_multiplier("XAUUSD", SessionName.ASIA, "Geopolitics", now=sun_0400_ist)
    )

    # Saturday 00:05 IST and Sunday 15:00 IST are weekend in IST.
    sat_ist = datetime(2026, 12, 12, 0, 5, tzinfo=IST).astimezone(timezone.utc)
    sun_ist = datetime(2026, 12, 13, 15, 0, tzinfo=IST).astimezone(timezone.utc)
    for ts in (sat_ist, sun_ist):
        assert T.is_market_weekday(ts) is False
        assert pipeline.is_weekend_btc_only_mode(ts) is True


def test_weekend_collects_all_relevant_news_but_scores_only_bitcoin(tmp_path, monkeypatch):
    SessionLocal = _setup_test_db(tmp_path)
    sat_utc = datetime(2026, 12, 12, 9, 30, tzinfo=timezone.utc)  # Sat 15:00 IST

    monkeypatch.setattr(settings, "news_weekdays_only", True, raising=False)
    monkeypatch.setattr(settings, "market_timezone", "America/New_York", raising=False)
    monkeypatch.setattr(settings, "llm_api_key", "", raising=False)
    @contextmanager
    def _session_scope():
        with SessionLocal() as sess:
            try:
                yield sess
                sess.commit()
            except Exception:
                sess.rollback()
                raise

    monkeypatch.setattr(pipeline, "session_scope", _session_scope)
    monkeypatch.setattr(T, "now_utc", lambda: sat_utc)
    monkeypatch.delenv("APP_TESTING", raising=False)

    # Patch assert_not_live_db cleanly for this isolated tmp DB test and feed mock articles.
    import app.database as db_mod
    monkeypatch.setattr(db_mod, "assert_not_live_db", lambda: None)

    btc_art = RawArticle(
        guid="wknd-btc-1",
        source="Kitco",
        source_quality="TIER_2_MAJOR",
        url="https://example.com/btc",
        title="Spot Bitcoin ETF inflows surge as institutional adoption jumps",
        body="Large spot bitcoin ETF buying lifted demand over the weekend.",
        published_raw=(sat_utc - timedelta(minutes=10)).isoformat(),
    )
    oil_gold_art = RawArticle(
        guid="wknd-oil-1",
        source="Kitco",
        source_quality="TIER_2_MAJOR",
        url="https://example.com/oil",
        title="OPEC+ agrees to extend deep oil output cuts after tanker attack in Strait of Hormuz",
        body="Crucial Strait of Hormuz tanker shipping and crude supply threatened.",
        published_raw=(sat_utc - timedelta(minutes=15)).isoformat(),
    )

    async def fake_fetch_all_news():
        return FetchReport(articles=[btc_art, oil_gold_art], sources_polled=1, sources_ok=1)

    async def fake_fetch_calendar():
        return [], []

    monkeypatch.setattr(pipeline, "fetch_all_news", fake_fetch_all_news)
    monkeypatch.setattr(pipeline, "fetch_calendar", fake_fetch_calendar)
    monkeypatch.setattr(pipeline, "_running", False)

    stats = asyncio.run(pipeline.run_once())
    assert stats.fetched == 2
    assert stats.new_today == 2

    with SessionLocal() as session:
        stored_guids = {r.guid for r in session.scalars(select(NewsArticle)).all()}
        assert stored_guids == {"wknd-btc-1", "wknd-oil-1"}

        snaps = session.scalars(select(SentimentSnapshot)).all()
        snap_assets = {s.asset for s in snaps}
        assert snap_assets == {"BTCUSD"}
        btc_day = [s for s in snaps if s.scope == "CURRENT" and s.timeframe == "day"][0]
        assert btc_day.bias == "BULLISH"

        alert_assets = {a.asset for a in session.scalars(select(Alert)).all()}
        assert "XAUUSD" not in alert_assets
        assert "USOIL" not in alert_assets


def test_monday_keeps_and_scores_weekend_news_for_other_assets(tmp_path, monkeypatch):
    SessionLocal = _setup_test_db(tmp_path)
    monkeypatch.setattr(settings, "news_weekdays_only", True, raising=False)
    monkeypatch.setattr(settings, "market_timezone", "America/New_York", raising=False)
    monkeypatch.setattr(settings, "news_retention_days", 2, raising=False)
    monkeypatch.delenv("APP_TESTING", raising=False)

    sat_art_time = datetime(2026, 12, 12, 10, 0, tzinfo=IST).astimezone(timezone.utc)
    sun_art_time = datetime(2026, 12, 13, 16, 0, tzinfo=IST).astimezone(timezone.utc)
    mon_early_asia_time = datetime(2026, 12, 14, 7, 30, tzinfo=IST).astimezone(timezone.utc)

    with SessionLocal() as session:
        # Saturday BTC news (should NOT re-score freshly for 24/7 BTC on Monday)
        btc_row = NewsArticle(
            guid="sat-btc-old",
            source="Kitco",
            source_quality="TIER_2_MAJOR",
            url="https://example.com/sat-btc",
            title="Spot Bitcoin ETF inflows surge on Saturday",
            body="Weekend BTC flows.",
            published_at_utc=sat_art_time.replace(tzinfo=None),
            is_today=True,
            category="Bitcoin ETF Flows",
            importance="VERY_HIGH",
            report_kind="GENERAL",
            verification="CONFIRMED",
            relevance_score=0.95,
            analysis_mode="llm",
            llm_used=True,
        )
        # Sunday Oil + Gold weekend news (MUST be preserved and scored on Monday for Oil & Gold)
        oil_gold_row = NewsArticle(
            guid="sun-opec-hormuz",
            source="FinancialJuice",
            source_quality="TIER_1",
            url="https://example.com/sun-oil",
            title="2 More Oil Tankers Attacked Near Strait of Hormuz",
            body="Shipping disrupted over the weekend.",
            published_at_utc=sun_art_time.replace(tzinfo=None),
            is_today=True,
            category="Geopolitics",
            importance="VERY_HIGH",
            report_kind="GENERAL",
            verification="CONFIRMED",
            relevance_score=0.95,
            analysis_mode="llm",
            llm_used=True,
        )
        # Monday early Asian session headline (published before 00:00 EST / 10:30 IST)
        mon_asia_row = NewsArticle(
            guid="mon-asia-1",
            source="Kitco",
            source_quality="TIER_2_MAJOR",
            url="https://example.com/mon-asia",
            title="China manufacturing PMI expands sharply as industrial demand rises",
            body="Asian session data.",
            published_at_utc=mon_early_asia_time.replace(tzinfo=None),
            is_today=True,
            category="China",
            importance="HIGH",
            report_kind="ACTUAL_DATA",
            verification="CONFIRMED",
            relevance_score=0.85,
            analysis_mode="llm",
            llm_used=True,
        )
        session.add_all([btc_row, oil_gold_row, mon_asia_row])
        session.flush()
        session.add_all([
            AssetImpact(
                article_id=btc_row.id, asset="BTCUSD", direction="BULLISH",
                strength="VERY_HIGH", relevance=0.95, persistence=0.85,
                reason="Weekend BTC ETF inflow", transmission="Inflow -> BTC",
            ),
            AssetImpact(
                article_id=oil_gold_row.id, asset="USOIL", direction="BULLISH",
                strength="VERY_HIGH", relevance=0.95, persistence=0.85,
                reason="Hormuz tanker attack threatens oil shipping",
                transmission="Shipping risk -> USOIL",
            ),
            AssetImpact(
                article_id=oil_gold_row.id, asset="XAUUSD", direction="BULLISH",
                strength="VERY_HIGH", relevance=0.90, persistence=0.85,
                reason="Major escalation near Strait of Hormuz",
                transmission="Safe-haven -> Gold",
            ),
            AssetImpact(
                article_id=mon_asia_row.id, asset="XAGUSD", direction="BULLISH",
                strength="HIGH", relevance=0.85, persistence=0.80,
                reason="China industrial demand lifts silver",
                transmission="China PMI -> Silver",
            ),
        ])
        session.commit()

    # Check Monday 11:00 IST (past 00:00 EST NY midnight -> 05:30 UTC):
    mon_1100_ist = datetime(2026, 12, 14, 11, 0, tzinfo=IST).astimezone(timezone.utc)
    monkeypatch.setattr(T, "now_utc", lambda: mon_1100_ist)

    with SessionLocal() as session:
        purged = pipeline.purge_old_news(session, keep_days=2, now=mon_1100_ist)
        assert purged["articles"] == 0

        visible_guids = {
            r.guid for r in session.scalars(
                select(NewsArticle).where(pipeline.news_day_predicate(mon_1100_ist))
            ).all()
        }
        assert {"sat-btc-old", "sun-opec-hormuz", "mon-asia-1"} <= visible_guids

        pipeline._recompute_sentiment(session, pipeline.IngestStats(), now=mon_1100_ist)
        session.commit()

        by_asset = {
            s.asset: s
            for s in session.scalars(
                select(SentimentSnapshot)
                .where(SentimentSnapshot.scope == "CURRENT")
                .where(SentimentSnapshot.timeframe == "day")
            ).all()
        }
        assert by_asset["USOIL"].bias == "BULLISH"
        assert by_asset["USOIL"].contributing_articles >= 1
        assert by_asset["XAUUSD"].bias == "BULLISH"
        assert by_asset["XAGUSD"].bias == "BULLISH"
        # Saturday BTC article is > 40h old and BTC already traded weekends live, so it must NOT stay BULLISH
        assert by_asset["BTCUSD"].bias == "NEUTRAL"
        assert by_asset["BTCUSD"].contributing_articles == 0

    # On Tuesday past market midnight, weekend carryover window lapses and weekend rows purge cleanly.
    tue_1200_ist = datetime(2026, 12, 15, 12, 0, tzinfo=IST).astimezone(timezone.utc)
    assert pipeline.weekend_carryover_window(tue_1200_ist) is None
    with SessionLocal() as session:
        purged_tue = pipeline.purge_old_news(session, keep_days=2, now=tue_1200_ist)
        assert purged_tue["articles"] >= 2
