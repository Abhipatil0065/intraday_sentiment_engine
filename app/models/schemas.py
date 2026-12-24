"""Pydantic schemas - the API contract between engine and dashboard."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from app.models.enums import (
    Asset,
    Direction,
    EconomicImportance,
    ImpactStrength,
    MarketRegime,
    NewsCategory,
    PriceConfirmation,
    ReportKind,
    SessionName,
    Verification,
)


class NewsItemIn(BaseModel):
    """A freshly ingested, pre-analysis news item."""

    guid: str
    source: str
    source_quality: str = "TIER_4_OTHER"
    url: str
    title: str
    body: str = ""
    summary: str = ""
    published_at_utc: datetime | None = None
    published_tz_label: str | None = None
    updated_at_source: datetime | None = None


class AssetImpactOut(BaseModel):
    model_config = ConfigDict(use_enum_values=True)

    asset: Asset
    direction: Direction
    strength: ImpactStrength
    relevance: float = 0.0
    persistence: float = 0.5
    reason: str = ""
    transmission: str = ""
    metal_character: str | None = None
    # Institutional analyst-note fields (optional defaults for backward compatibility)
    event_type: str | None = None
    novelty: str | None = None
    expectation_surprise: str | None = None
    confidence: float | None = None
    invalidation_condition: str | None = None
    recency_weight: float = 0.0
    importance_weight: float = 0.0
    final_weight: float = 0.0
    signed_contribution: float = 0.0
    price_confirmation: PriceConfirmation = PriceConfirmation.UNAVAILABLE
    session: SessionName = SessionName.OFF_HOURS
    market_label: str = ""


class NewsItemOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    source: str
    url: str
    title: str
    summary: str = ""
    published_at_utc: datetime | None = None
    published_tz_label: str | None = None
    display_time: str = ""
    category: NewsCategory = NewsCategory.OTHER
    importance: EconomicImportance = EconomicImportance.LOW
    report_kind: ReportKind = ReportKind.GENERAL
    verification: Verification = Verification.CONFIRMED
    relevance_score: float = 0.0
    analysis_mode: str = "heuristic"
    analysis_note: str = ""
    is_today: bool = True
    impacts: list[AssetImpactOut] = Field(default_factory=list)
    event_key: str | None = None
    event_article_count: int = 1


class DriverOut(BaseModel):
    """One headline's contribution to an asset's score (item 10)."""

    title: str
    contribution: float = 0.0
    direction: str = ""
    weight: float = 0.0
    market_label: str = ""


class SentimentBlock(BaseModel):
    """
    One asset's directional read for a scope.

    BIAS: ``bias`` is BULLISH, BEARISH, or NEUTRAL (the sign of the
    net news score). NEUTRAL indicates the engine withheld a verdict
    (no directional signal). ``stale`` marks a carried-forward verdict
    (no signals in the window).
    """

    asset: Asset
    scope: str = "CURRENT"
    score: float = 0.0            # -100 .. +100
    confidence: float = 0.0       # 0 .. 1
    bias: str = "NEUTRAL"         # BULLISH | BEARISH | NEUTRAL
    mode: str = "heuristic"       # LLM/heuristic stamp on every result
    drivers: list[DriverOut] = Field(default_factory=list)
    conflict: DriverOut | None = None
    delta_60m: float = 0.0        # score movement in the last hour
    event_risk: bool = False
    event_risk_note: str = ""
    contributing_articles: int = 0
    contributing_clusters: int = 0
    signal_count: int = 0       # signals that reached this asset in the window
    stale: bool = False           # bias carried forward (no signals in window)
    note: str = ""
    price_note: str = ""
    last_updated: str = ""
    market_label: str = ""


class CalendarEventOut(BaseModel):
    """One scheduled/released macro print and how it reads for one asset."""

    title: str
    country: str = ""
    when_utc: datetime
    impact: str = ""
    mode: str = "EXPECTED"          # RELEASED (actual known) / EXPECTED
    direction: Direction = Direction.NEUTRAL
    strength: ImpactStrength = ImpactStrength.MEDIUM
    importance: EconomicImportance = EconomicImportance.MEDIUM
    forecast: float | None = None
    previous: float | None = None
    actual: float | None = None
    surprise: float | None = None
    reason: str = ""
    transmission: str = ""


class EquityCard(BaseModel):
    """One session-aware global equity card (NOW-only, never persisted).

    ``region`` is ASIA / EUROPE / US so the frontend can key flip state by
    region even when the title string changes; ``no_data`` marks the empty
    50/50 fallback when no regional EQUITIES signals matched. BIAS:
    ``bias`` is BULLISH, BEARISH, or NEUTRAL - on an empty region it carries
    the region's last published bias forward, with ``stale`` set. NEUTRAL
    indicates the engine withheld a verdict for this region.
    """

    region: str = "US"
    title: str = "US EQUITY"
    symbol: str = "SPX / NDX"
    score: float = 0.0            # -100 .. +100
    confidence: float = 0.0       # 0 .. 1
    bias: str = "NEUTRAL"         # BULLISH | BEARISH | NEUTRAL
    mode: str = "heuristic"
    drivers: list[DriverOut] = Field(default_factory=list)
    contributing_articles: int = 0
    no_data: bool = True
    stale: bool = False           # bias carried forward (region had no news)
    note: str = ""
    last_updated: str = ""
    market_label: str = ""


class AssetView(BaseModel):
    """Full dashboard payload for one asset: PREP + WRAP + CURRENT."""

    asset: Asset
    label: str
    symbol: str
    market_prep: SentimentBlock
    market_wrap: SentimentBlock
    current: SentimentBlock
    economic_calendar: list[CalendarEventOut] = Field(default_factory=list)


class AlertOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    asset: str = ""
    headline: str = ""
    severity: str = "HIGH"
    direction: str = "NEUTRAL"
    sentiment_delta: float = 0.0
    reason: str = ""
    created_at: datetime


class PipelineStatus(BaseModel):
    running: bool = False
    last_run: str | None = None
    last_updated: str = ""
    new_news_since_last_update: int = 0
    articles_today: int = 0
    events_today: int = 0
    sources_polled: int = 0
    sources_ok: int = 0
    analysis_mode: str = "heuristic"
    llm_enabled: bool = False
    poll_interval_seconds: int = 0
    errors: list[str] = Field(default_factory=list)


class DashboardPayload(BaseModel):
    date: str
    current_time: str
    market_timezone: str
    display_timezone: str
    current_session: SessionName
    previous_session: SessionName
    next_session: SessionName
    regime: MarketRegime
    regime_confidence: float = 0.0
    regime_drivers: list[str] = Field(default_factory=list)
    assets: list[AssetView] = Field(default_factory=list)
    equity: EquityCard | None = None
    equity_title: str = ""
    equity_region: str = ""
    news_feed: list[NewsItemOut] = Field(default_factory=list)
    # Size of the WHOLE day, not of news_feed (which is one page). The header
    # renders "showing N of TOTAL" from this, so a reader can always tell how
    # many articles are still behind the "Load more" button.
    news_feed_total: int = 0
    alerts: list[AlertOut] = Field(default_factory=list)
    status: PipelineStatus
    disclaimer: str = (
        "NEWS-BASED INTRADAY SENTIMENT. Not a price prediction, not a trading "
        "signal, and not financial advice."
    )