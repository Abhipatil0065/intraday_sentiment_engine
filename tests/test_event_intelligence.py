"""Unit and persistence tests for Batch 1: event lifecycle & cross-asset API."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.analysis.event_lifecycle import classify_lifecycle, compute_uncertainty, split_sources
from app.main import _build_event_payload
from app.models.db_models import ArticleEvent, AssetImpact, Base, NewsArticle, NewsEvent


def test_lifecycle_transitions_and_missing_data():
    now = datetime(2026, 12, 24, 15, 0, tzinfo=timezone.utc)
    # NEW single source
    assert classify_lifecycle(
        article_count=1,
        first_seen_utc=now - timedelta(minutes=10),
        last_updated_utc=now - timedelta(minutes=10),
        supporting_sources=["Reuters"],
        contradictory_sources=[],
        now_utc=now,
    ) == "NEW"
    # CONFIRMED by >=2 distinct supporting sources
    assert classify_lifecycle(
        article_count=2,
        first_seen_utc=now - timedelta(minutes=30),
        last_updated_utc=now - timedelta(minutes=5),
        supporting_sources=["Reuters", "Bloomberg"],
        contradictory_sources=[],
        now_utc=now,
    ) == "CONFIRMED"
    # CONTRADICTED when both sides have sources
    assert classify_lifecycle(
        article_count=2,
        first_seen_utc=now - timedelta(minutes=30),
        last_updated_utc=now - timedelta(minutes=5),
        supporting_sources=["Reuters"],
        contradictory_sources=["Bloomberg"],
        now_utc=now,
    ) == "CONTRADICTED"
    # RESOLVED when retracted
    assert classify_lifecycle(
        article_count=1,
        first_seen_utc=now,
        last_updated_utc=now,
        supporting_sources=["Reuters"],
        contradictory_sources=[],
        is_retracted=True,
        now_utc=now,
    ) == "RESOLVED"
    # OLD when stale
    assert classify_lifecycle(
        article_count=1,
        first_seen_utc=now - timedelta(hours=20),
        last_updated_utc=now - timedelta(hours=18),
        supporting_sources=["Reuters"],
        contradictory_sources=[],
        now_utc=now,
    ) == "OLD"
    # UPDATED when same source updates >60s later
    assert classify_lifecycle(
        article_count=2,
        first_seen_utc=now - timedelta(minutes=20),
        last_updated_utc=now - timedelta(minutes=5),
        supporting_sources=["Reuters"],
        contradictory_sources=[],
        now_utc=now,
    ) == "UPDATED"
    # Missing timestamps safe
    assert classify_lifecycle(
        article_count=1,
        first_seen_utc=None,
        last_updated_utc=None,
        supporting_sources=[],
        contradictory_sources=[],
        now_utc=now,
    ) == "NEW"


def test_split_sources_deduplicates_syndicated_and_keeps_conflicts():
    sup, con = split_sources([
        ("Reuters", "BULLISH"),
        ("reuters", "BULLISH"),
        ("Bloomberg", "BEARISH"),
    ])
    assert sup == ["Reuters"]
    assert con == ["Bloomberg"]


def test_uncertainty_breakdown_uncalibrated():
    empty = compute_uncertainty(bull_count=0, bear_count=0, neutral_count=0, distinct_sources=0)
    assert empty["score"] == 1.0 and empty["calibrated"] is False

    conflict = compute_uncertainty(bull_count=2, bear_count=2, neutral_count=0, distinct_sources=4)
    assert conflict["conflict_ratio"] == 1.0 and conflict["calibrated"] is False

    clear = compute_uncertainty(bull_count=3, bear_count=0, neutral_count=0, distinct_sources=3)
    assert clear["level"] == "LOW" and clear["calibrated"] is False


def test_build_event_payload_past_only_history_and_null_surprise():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    t_past = datetime(2026, 12, 20, 10, 0, tzinfo=timezone.utc)
    t_now = datetime(2026, 12, 24, 10, 0, tzinfo=timezone.utc)
    t_future = datetime(2026, 12, 25, 10, 0, tzinfo=timezone.utc)

    with Session() as s:
        e_past = NewsEvent(event_key="k1", canonical_headline="Past Fed event", category="Central Bank", first_seen_utc=t_past, last_updated_utc=t_past)
        e_cur = NewsEvent(event_key="k2", canonical_headline="Current Fed event", category="Central Bank", first_seen_utc=t_now, last_updated_utc=t_now)
        e_fut = NewsEvent(event_key="k3", canonical_headline="Future Fed event", category="Central Bank", first_seen_utc=t_future, last_updated_utc=t_future)
        a1 = NewsArticle(guid="g1", source="Reuters", url="https://example.com/1", title="Fed holds", published_at_utc=t_now)
        s.add_all([e_past, e_cur, e_fut, a1])
        s.flush()
        s.add(ArticleEvent(article_id=a1.id, event_id=e_cur.id, similarity=1.0))
        s.add(AssetImpact(article_id=a1.id, event_id=e_cur.id, asset="XAUUSD", direction="BULLISH", strength="HIGH", final_weight=0.5, event_type="FED_POLICY", novelty="new"))
        s.commit()

        payload = _build_event_payload(s, e_cur, include_history=True)
        assert payload["surprise"] == {"actual": None, "forecast": None, "previous": None, "revised_previous": None}
        assert payload["affected_assets"]["XAUUSD"]["event_type"] == "FED_POLICY"
        hist_ids = [h["event_id"] for h in payload["historical_similar_events"]]
        assert e_past.id in hist_ids
        assert e_fut.id not in hist_ids  # strictly no look-ahead bias


def test_dashboard_cross_asset_matrix_markup():
    from pathlib import Path

    html = Path("app/dashboard/web/index.html").read_text(encoding="utf-8")
    for token in (
        'id="intel-panel"',
        'id="intel-briefing"',
        'id="intel-matrix"',
        'id="intel-modal"',
        "/api/events?limit=15",
        "/api/events/",
        "uncalibrated",
        "Supporting sources",
        "Contradictory sources",
        "Historical similar events",
    ):
        assert token in html, f"missing expected UI token: {token}"
