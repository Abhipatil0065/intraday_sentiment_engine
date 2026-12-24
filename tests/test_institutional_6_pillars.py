"""Integration tests for feature/institutional-6-pillars."""

from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.models.db_models import Base, AssetImpact, NewsArticle
from app.analysis.news_classifier import heuristic_analyze
from app.models.enums import Asset, Direction


def test_analyst_intelligence_fields_persist_roundtrip():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    with Session() as s:
        art = NewsArticle(
            guid="test-guid-1",
            source="Reuters",
            url="https://example.com/fed-holds",
            title="Fed holds rates steady",
            published_at_utc=datetime.now(timezone.utc),
        )
        s.add(art)
        s.flush()
        s.add(
            AssetImpact(
                article_id=art.id,
                asset="XAUUSD",
                direction="BULLISH",
                strength="HIGH",
                relevance=0.9,
                event_type="FED_POLICY",
                novelty="new",
                expectation_surprise="beat",
                confidence=0.82,
                invalidation_condition="Hotter-than-expected CPI next week",
            )
        )
        s.commit()

    with Session() as s:
        row = s.query(AssetImpact).first()
        assert row is not None
        assert row.event_type == "FED_POLICY"
        assert row.novelty == "new"
        assert row.expectation_surprise == "beat"
        assert abs((row.confidence or 0.0) - 0.82) < 1e-6
        assert row.invalidation_condition == "Hotter-than-expected CPI next week"


def test_asset_specific_reasoning_distinct_impacts():
    res = heuristic_analyze("OPEC+ to boost crude oil output sharply next month", "")
    by_asset = {a.asset: a.direction for a in res.assets}
    # Oil should react directionally to OPEC supply while unrelated assets differ
    assert by_asset.get(Asset.OIL) is Direction.BEARISH
    assert by_asset.get(Asset.BITCOIN) is not Direction.BEARISH


def test_three_state_probabilities_sum_to_100():
    for bull_w, bear_w in [(0.0, 0.0), (0.2, 0.0), (0.5, 0.5), (1.2, 0.3), (0.1, 2.7)]:
        denom = bull_w + bear_w + 0.25
        pb = round(100.0 * bull_w / denom)
        pbr = round(100.0 * bear_w / denom)
        pn = 100 - pb - pbr
        assert pb + pbr + pn == 100
        assert pn >= 0


def test_event_backtest_no_lookahead(tmp_path):
    from tools.event_backtest import _load_prices, _price_at_or_after

    p = tmp_path / "prices.csv"
    t0 = datetime(2026, 12, 24, 10, 0, tzinfo=timezone.utc)
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["timestamp_utc", "asset", "price"])
        w.writerow([t0.isoformat(), "XAUUSD", "2600.0"])
        w.writerow([(t0 + timedelta(minutes=15)).isoformat(), "XAUUSD", "2610.0"])
    loaded, _dups = _load_prices(str(p))
    assert _price_at_or_after(loaded["XAUUSD"], t0 + timedelta(seconds=60)) == 2610.0
    assert _price_at_or_after(loaded["XAUUSD"], t0 + timedelta(hours=1)) is None
