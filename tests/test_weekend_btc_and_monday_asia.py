"""Tests for 24/7 multi-asset scoring, normal aging, NY weekend 'market closed' labeling, and singleton lock."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from app.analysis import news_classifier as nc
from app.analysis import sentiment_engine as se
from app.analysis.equity_card import build_equity_card, to_payload
from app.analysis.signal_factory import build_signal
from app.config import settings
from app.ingestion.base import RawArticle
from app.ingestion.news_fetcher import FetchReport
from app.main import _block, _news_feed
from app.models.db_models import Base, NewsArticle, SentimentSnapshot
from app.models.enums import Asset, Direction, EconomicImportance, ImpactStrength, NewsCategory
from app.services import pipeline
from app.utils import timeutils as T
from app.utils.instance_lock import InstanceLock, read_lock_pid

NY = ZoneInfo("America/New_York")


def _setup_test_db(tmp_path):
    db_path = tmp_path / "test_24x7.db"
    engine = create_engine(f"sqlite:///{db_path}")
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, expire_on_commit=False)


def test_ny_market_closed_window_boundaries_and_asset_labels():
    fri_open = datetime(2026, 12, 11, 16, 59, tzinfo=NY)
    fri_closed = datetime(2026, 12, 11, 17, 0, tzinfo=NY)
    sat_midday = datetime(2026, 12, 12, 12, 0, tzinfo=NY)
    sun_closed = datetime(2026, 12, 13, 17, 59, tzinfo=NY)
    sun_reopen = datetime(2026, 12, 13, 18, 0, tzinfo=NY)

    assert T.is_ny_market_closed(fri_open) is False
    assert T.is_ny_market_closed(fri_closed) is True
    assert T.is_ny_market_closed(sat_midday) is True
    assert T.is_ny_market_closed(sun_closed) is True
    assert T.is_ny_market_closed(sun_reopen) is False

    for closed_ts in (fri_closed, sat_midday, sun_closed):
        for asset in (Asset.GOLD, Asset.SILVER, Asset.OIL, Asset.EQUITY):
            assert T.market_status_label(asset, closed_ts) == "market closed"
        assert T.market_status_label(Asset.BITCOIN, closed_ts) == ""

    for open_ts in (fri_open, sun_reopen):
        for asset in Asset:
            assert T.market_status_label(asset, open_ts) == ""


def test_market_closed_label_only_does_not_alter_scoring_keyword_or_llm(monkeypatch):
    sat_closed = datetime(2026, 12, 12, 14, 0, tzinfo=NY).astimezone(timezone.utc)
    tue_open = datetime(2026, 12, 15, 14, 0, tzinfo=NY).astimezone(timezone.utc)

    headline = "2 More Oil Tankers Attacked Near Strait of Hormuz"
    kw_closed = nc.heuristic_analyze(headline, published_at=sat_closed)
    kw_labels = {a.asset: a.market_label for a in kw_closed.assets}
    assert kw_labels[Asset.GOLD] == "market closed"
    assert kw_labels[Asset.SILVER] == "market closed"
    assert kw_labels[Asset.OIL] == "market closed"
    assert kw_labels[Asset.BITCOIN] == ""

    async def fake_llm(_sys, _usr):
        return {
            "category": "Geopolitics",
            "importance": "VERY_HIGH",
            "verification": "CONFIRMED",
            "event_title": "Hormuz tanker attacks",
            "event_summary": "Tankers attacked near Strait of Hormuz.",
            "relevance_score": 0.95,
            "assets": [
                {"asset": "XAUUSD", "direction": "BULLISH", "magnitude": 0.85},
                {"asset": "XAGUSD", "direction": "BULLISH", "magnitude": 0.80},
                {"asset": "USOIL", "direction": "BULLISH", "magnitude": 0.90},
                {"asset": "EQUITY", "direction": "BEARISH", "magnitude": 0.70},
                {"asset": "BTCUSD", "direction": "BEARISH", "magnitude": 0.60},
            ],
        }

    monkeypatch.setattr(nc, "_llm_call", fake_llm)
    llm_closed = asyncio.run(nc.llm_analyze(headline, published_at=sat_closed))
    llm_labels = {a.asset: a.market_label for a in llm_closed.assets}
    assert llm_labels == {
        Asset.GOLD: "market closed",
        Asset.SILVER: "market closed",
        Asset.OIL: "market closed",
        Asset.EQUITY: "market closed",
        Asset.BITCOIN: "",
    }

    # Verify identical numeric score, raw_score, and bias whether market closed or open.
    for asset, direc in (
        (Asset.GOLD, Direction.BULLISH),
        (Asset.SILVER, Direction.BULLISH),
        (Asset.OIL, Direction.BULLISH),
        (Asset.EQUITY, Direction.BEARISH),
        (Asset.BITCOIN, Direction.BEARISH),
    ):
        sig_closed = build_signal(
            asset=asset,
            title=headline,
            direction=direc,
            strength=ImpactStrength.VERY_HIGH,
            importance=EconomicImportance.VERY_HIGH,
            published_at=sat_closed - timedelta(minutes=5),
            relevance=0.9,
            persistence=0.85,
            category=NewsCategory.GEOPOLITICS,
            mode="llm",
        )
        sig_open = build_signal(
            asset=asset,
            title=headline,
            direction=direc,
            strength=ImpactStrength.VERY_HIGH,
            importance=EconomicImportance.VERY_HIGH,
            published_at=tue_open - timedelta(minutes=5),
            relevance=0.9,
            persistence=0.85,
            category=NewsCategory.GEOPOLITICS,
            mode="llm",
        )
        expected_label = "" if asset is Asset.BITCOIN else "market closed"
        assert sig_closed.market_label == expected_label
        assert sig_open.market_label == ""

        se.clear_bias_history()
        res_closed = se.compute([sig_closed], asset, now=sat_closed)
        se.clear_bias_history()
        res_open = se.compute([sig_open], asset, now=tue_open)

        assert res_closed.market_label == expected_label
        assert res_open.market_label == ""
        assert res_closed.bias == res_open.bias
        assert res_closed.score == pytest.approx(res_open.score)
        assert res_closed.raw_score == pytest.approx(res_open.raw_score)
        if res_closed.drivers:
            assert res_closed.drivers[0].market_label == expected_label

    # EquityCard carries the label on weekend NY hours too.
    eq_sig = build_signal(
        asset=Asset.EQUITY,
        title="S&P 500 futures slip on Hormuz escalation",
        direction=Direction.BEARISH,
        strength=ImpactStrength.VERY_HIGH,
        importance=EconomicImportance.VERY_HIGH,
        published_at=sat_closed - timedelta(minutes=5),
        relevance=0.9,
        persistence=0.85,
        category=NewsCategory.GEOPOLITICS,
    )
    se.clear_bias_history()
    eq_card = build_equity_card([eq_sig], now=sat_closed)
    assert to_payload(eq_card)["market_label"] == "market closed"


def test_engine_runs_24_7_all_five_assets_on_weekends_even_if_legacy_flag_set(tmp_path, monkeypatch):
    SessionLocal = _setup_test_db(tmp_path)
    sat_utc = datetime(2026, 12, 12, 15, 0, tzinfo=NY).astimezone(timezone.utc)

    # Even if .env still sets NEWS_WEEKDAYS_ONLY=true, runtime must collect and score 24/7 for all 5 assets.
    monkeypatch.setattr(settings, "news_weekdays_only", True, raising=False)
    monkeypatch.setattr(settings, "llm_api_key", "", raising=False)
    monkeypatch.setattr(T, "now_utc", lambda: sat_utc)
    monkeypatch.delenv("APP_TESTING", raising=False)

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
    import app.database as db_mod
    monkeypatch.setattr(db_mod, "assert_not_live_db", lambda: None)

    articles = [
        RawArticle(
            guid="sat-all-1",
            source="Kitco",
            source_quality="TIER_2_MAJOR",
            url="https://example.com/sat-oil-gold",
            title="OPEC+ agrees to extend deep oil output cuts after tanker attack in Strait of Hormuz",
            body="Crude output cuts and tanker disruption in Strait of Hormuz.",
            published_raw=(sat_utc - timedelta(minutes=10)).isoformat(),
        ),
        RawArticle(
            guid="sat-all-2",
            source="Kitco",
            source_quality="TIER_2_MAJOR",
            url="https://example.com/sat-esc",
            title="Missile strike widens as sanctions bite amid escalating conflict",
            body="Major geopolitical escalation drives safe-haven gold and silver demand.",
            published_raw=(sat_utc - timedelta(minutes=8)).isoformat(),
        ),
        RawArticle(
            guid="sat-all-3",
            source="Kitco",
            source_quality="TIER_2_MAJOR",
            url="https://example.com/sat-btc-spx",
            title="Spot Bitcoin ETF inflows surge while S&P 500 futures fall",
            body="BTC inflows rise while stocks slide.",
            published_raw=(sat_utc - timedelta(minutes=5)).isoformat(),
        ),
    ]

    async def fake_fetch_all_news():
        return FetchReport(articles=articles, sources_polled=1, sources_ok=1)

    async def fake_fetch_calendar():
        return [], []

    monkeypatch.setattr(pipeline, "fetch_all_news", fake_fetch_all_news)
    monkeypatch.setattr(pipeline, "fetch_calendar", fake_fetch_calendar)
    monkeypatch.setattr(pipeline, "_running", False)

    stats = asyncio.run(pipeline.run_once())
    assert stats.fetched == 3
    assert stats.new_today == 3

    with SessionLocal() as session:
        snaps = {
            s.asset: s
            for s in session.scalars(
                select(SentimentSnapshot)
                .where(SentimentSnapshot.scope == "CURRENT")
                .where(SentimentSnapshot.timeframe == "day")
            ).all()
        }
        assert set(snaps.keys()) == {"XAUUSD", "XAGUSD", "BTCUSD", "EQUITY", "USOIL"}
        assert snaps["USOIL"].bias == "BULLISH"
        assert snaps["XAUUSD"].bias == "BULLISH"
        assert snaps["BTCUSD"].bias == "BULLISH"

        assert _block(session, "USOIL", "CURRENT", timeframe="day")["market_label"] == "market closed"
        assert _block(session, "XAUUSD", "CURRENT", timeframe="day")["market_label"] == "market closed"
        assert _block(session, "BTCUSD", "CURRENT", timeframe="day")["market_label"] == ""

        feed, _ = _news_feed(session)
        assert feed
        first_impacts = {imp["asset"]: imp["market_label"] for imp in feed[0]["impacts"]}
        if "BTCUSD" in first_impacts:
            assert first_impacts["BTCUSD"] == ""
        for a in ("XAUUSD", "XAGUSD", "USOIL", "EQUITY"):
            if a in first_impacts:
                assert first_impacts[a] == "market closed"


def test_old_weekend_news_ages_normally_and_is_not_rejuvenated_on_monday(tmp_path, monkeypatch):
    SessionLocal = _setup_test_db(tmp_path)
    monkeypatch.setattr(settings, "market_timezone", "America/New_York", raising=False)
    monkeypatch.setattr(settings, "news_retention_days", 2, raising=False)

    # Old Saturday headline (> 36h before Monday morning)
    sat_old = datetime(2026, 12, 12, 12, 0, tzinfo=NY).astimezone(timezone.utc)
    # Monday morning recompute
    mon_morning = datetime(2026, 12, 14, 9, 0, tzinfo=NY).astimezone(timezone.utc)
    monkeypatch.setattr(T, "now_utc", lambda: mon_morning)

    sig_old_sat = build_signal(
        asset=Asset.OIL,
        title="OPEC+ extends output cuts",
        direction=Direction.BULLISH,
        strength=ImpactStrength.VERY_HIGH,
        importance=EconomicImportance.VERY_HIGH,
        published_at=sat_old,
        relevance=0.95,
        persistence=0.9,
        category=NewsCategory.OIL_ENERGY,
    )
    sig_fresh_mon = build_signal(
        asset=Asset.OIL,
        title="OPEC+ agrees to boost crude output sharply",
        direction=Direction.BEARISH,
        strength=ImpactStrength.HIGH,
        importance=EconomicImportance.HIGH,
        published_at=mon_morning - timedelta(minutes=10),
        relevance=0.95,
        persistence=0.9,
        category=NewsCategory.OIL_ENERGY,
    )
    se.clear_bias_history()
    res = se.compute([sig_old_sat, sig_fresh_mon], Asset.OIL, now=mon_morning)
    assert sig_old_sat.age_reference_utc is None
    # Old Saturday news decayed to DECAY_FLOOR so fresh Monday news wins decisively.
    assert res.bias is se.Bias.BEARISH

    # Pipeline retention drops Saturday rows once cutoff passes (normal age retention).
    with SessionLocal() as session:
        old_row = NewsArticle(
            guid="sat-old-row",
            source="Kitco",
            source_quality="TIER_2_MAJOR",
            url="https://example.com/sat-old",
            title="Saturday oil headline",
            body="Old.",
            published_at_utc=sat_old.replace(tzinfo=None),
            is_today=True,
        )
        session.add(old_row)
        session.commit()

        purged = pipeline.purge_old_news(session, keep_days=2, now=mon_morning)
        assert purged["articles"] == 1


def test_single_instance_lock_prevents_second_copy_and_releases_cleanly(tmp_path):
    lock_file = tmp_path / "engine_api.lock"
    first = InstanceLock(lock_file)
    second = InstanceLock(lock_file)
    try:
        assert first.acquire() is True
        assert read_lock_pid(lock_file).isdigit()
        assert second.acquire() is False
    finally:
        first.release()

    assert second.acquire() is True
    second.release()


def test_windows_autostart_and_watchdog_scripts_exist():
    root = Path(__file__).resolve().parent.parent
    ps1 = (root / "scripts" / "register_engine_task.ps1").read_text(encoding="utf-8")
    bat = (root / "start_server.bat").read_text(encoding="utf-8")

    assert "--watchdog" in bat
    assert "MultipleInstances IgnoreNew" in ps1
    assert "RestartCount 999" in ps1
    assert "--api --watchdog" in ps1
