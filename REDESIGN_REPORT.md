# Report: Redesigning the Engine as an Institutional News Desk
**Scope:** Gold (XAUUSD), Silver (XAGUSD), Bitcoin (BTCUSD), Equities (US/Europe/Asia), Oil (USOIL/WTI). News only — no price inputs.  
**Method:** Every claim below is read from the codebase and marked **[CONFIRMED]** (verified in source) or **[INFERRED]** (deduced from structure/comments, not directly verified).  
**Constraint honored:** No code, config, database, or running process was modified.

---

## 1. Current Architecture — End-to-End Map

### Stage 0 — Configuration & entry points (CONFIRMED)

| Component | File | Role |
|---|---|---|
| Settings / `.env` | `app/config.py` (`Settings`, `settings`) | All env-driven config: LLM key/rate caps, poll interval (180s), news window (18h), max age (26h), retention (2 days), assets (XAUUSD/XAGUSD/BTCUSD default; EQUITY/USOIL opt-in via `ASSETS_INCLUDE_EXTRA`), calendar, decay tables, driver rankings |
| Entry point | `run.py` | `--api` (FastAPI + background pipeline), `--once` (one pipeline pass), `--streamlit`, `--morning-brief`, `--check-llm`, `--demo` |
| FastAPI app | `app/main.py` (`app`) | REST API + WebSocket + APScheduler background job (`_scheduled_tick` every `POLL_INTERVAL_SECONDS`) + lifespan that primes the pipeline and starts the LLM background worker |
| Streamlit UI | `app/dashboard/dashboard.py` | Secondary dashboard front end |

### Stage 1 — Ingestion (CONFIRMED)

| Component | File / function | Role |
|---|---|---|
| Source fan-out | `app/ingestion/news_fetcher.py` → `fetch_all_news()` | Polls every source in `settings.news_sources` (`Name\|type\|url\|weight\|quality_tier`); returns `RawArticle`s + per-source stats |
| RSS source | `app/ingestion/rss_reader.py` | `RssSource.fetch()` — RSS/Atom polls |
| HTML scraping | `app/ingestion/website_monitor.py` | `WebsiteSource.fetch()` — polite one-request-per-page scrape |
| Kitco / TradingView / mock | `app/ingestion/kitco.py`, `tradingview.py`, `mock_source.py` | Source-specific fetchers |
| Economic calendar | `app/ingestion/economic_calendar.py` → `fetch_calendar()` | Faireconomy keyless calendar feed |
| FinancialJuice | `app/ingestion/financialjuice.py`, `fj_calendar.py` | FJ session reports + JS-rendered calendar (Chromium, locked by `chromium_lock.py`) |

**Sources configured (CONFIRMED from `.env.example`):** CNBC Economy, Investing.com, CoinDesk, Cointelegraph, Financial Juice, CNBC Finance, Reuters, Bloomberg Markets, Kitco, MarketWatch, Fed Press Releases, FXStreet, Wolf Street, Benzinga, FT Markets, Investing Economy, SCMP Business, OilPrice.com, Kitco Metals, FXStreet Gold, Investing Metals (+ more). Quality tiers `TIER_1_OFFICIAL` … `TIER_4_OTHER`.

**Rate/cadence (CONFIRMED):** `POLL_INTERVAL_SECONDS=180`; LLM `LLM_REQUESTS_PER_MINUTE=40` (rolling 60s, client-side `RateLimiter` in `llm_client.py`); `LLM_MAX_CONCURRENT=2`; per-call timeout 60s; circuit breaker opens after 3 consecutive failures and resets each tick.

### Stage 2 — Today filter / rolling window (CONFIRMED)

| Component | File / function | Role |
|---|---|---|
| Rolling window | `pipeline.py` `_ingest_article()` → `within_rolling_window()` / `within_max_age()` | `NEWS_WINDOW_HOURS=18.0` plus `MAX_ARTICLE_AGE_HOURS=26` hard cap |
| Market-day boundary | `app/utils/timeutils.py` | `market_today()`, `market_day_start_utc()` — anchored to `MARKET_TIMEZONE` (default `America/New_York`) |
| FJ exception | `pipeline.py` `_fj_session_report_is_admissible()` | FinancialJuice session reports admitted on Indian trading date (US wrap lands on previous ET day) |
| Reject unparseable timestamps | `app/utils/timestamp_parse.py` → `parse_timestamp()` | Never fabricates a publish time |

### Stage 3 — Event deduplication (ingestion time) (CONFIRMED)

| Component | File / function | Role |
|---|---|---|
| Title dedup | `app/analysis/event_deduplication.py` `EventDeduplicator.match()` | Token-set Jaccard + containment on normalized titles within `DEDUP_TIME_WINDOW_HOURS=12`; threshold `0.72`; numbers stripped so "CPI 3.2%" ≡ "CPI 3.4%" |
| Release signatures | `event_deduplication.py` `extract_release_signature()` | Canonical (series, country, cadence) key so MoM/YoY variants don't merge incorrectly |
| Cluster index reseed | `pipeline.py` `seed_dedup_index_from_db()` | Rebuilds in-memory dedup index from today's stored headlines once per process (STEP 9.2) |

### Stage 4 — Classification: LLM or heuristic (CONFIRMED)

| Component | File / function | Role |
|---|---|---|
| Entry point | `app/analysis/news_classifier.py` `analyze_article()` | Tries LLM first (if key configured), falls back to `heuristic_analyze()` on any failure; returns `ArticleAnalysis` + `llm_ok` + `skip_reason` |
| LLM engine | `news_classifier.py` `llm_analyze()` → `llm_client.chat_json()` | System prompt + user prompt → strict JSON; validated by `app/analysis/llm_schema.py` `validate_llm_payload()` (`LLMAnalysisSchema`); one retry, then raise → heuristic fallback |
| Heuristic engine | `news_classifier.py` `heuristic_analyze()` | `detect_category()` / `detect_importance()` (`cue_rules.py`) → `measure_cue_magnitude()` + `resolve()` (`transmission_map.py`) per-asset direction → strength/persistence/reason/transmission |
| LLM client | `app/analysis/llm_client.py` `chat_json()` | Provider-neutral (OpenAI-compatible: NVIDIA NIM, DeepSeek, OpenRouter, Groq, Ollama); `response_format=json_object`; `enable_thinking=False`; retries w/ backoff; circuit breaker; rate limiter |
| Output schema | `app/analysis/llm_schema.py` | `LLMAnalysisSchema` (category, importance, verification, event_title, event_summary, relevance_score, assets[] of `LLMAssetResult`) |

**One-shot policy (CONFIRMED):** An article is classified at most once at ingest. HIGH/VERY_HIGH importance (or any HIGH/VERY_HIGH per-asset strength) → kept in Section B feed. MEDIUM/LOW → deleted, guid suppressed in `dropped_article` for the trading day (`_drop_low_impact_article()`), unless `only_llm_verdict_may_drop` protects heuristic rows. Re-serving the same guid today is skipped for free (`_guid_suppressed()`).

### Stage 5 — Asset impact / transmission (CONFIRMED)

| Component | File / function | Role |
|---|---|---|
| Relevance matrix | `app/analysis/asset_relevance.py` `relevance_for()` / `relevant_assets()` | Category×asset base relevance (e.g. Central Bank→Gold 0.90, Oil→Oil 1.00); explicit asset mention adds +0.25 per token; `MIN_RELEVANCE=0.20` gate; OTHER category below gate routes out unless asset named |
| Per-asset transmission map | `app/analysis/transmission_map.py` `resolve()` + `app/config/transmission_map.json` | `event_type × asset → (sign, magnitude)`; sign +1/-1/0, magnitude 0.0-1.5; same headline can be bullish gold and bearish bitcoin; `CATEGORY_FALLBACK` now maps to `GENERAL_MACRO` (sign 0) so unclassifiable headlines yield NEUTRAL, never a guess |
| Event detection | `transmission_map.py` `detect_event_types()` | `EVENT_SIGNALS` (keyword→event) + `event_polarity.py` `resolve_all()` (subject+verb polarity, e.g. "dollar FELL" → WEAK_USD) + reversed expectations (`text_quality.py`) + `CATEGORY_FALLBACK` |
| Negation/denial guards | `app/analysis/text_quality.py` + `news_classifier.py` `_apply_negation_and_denial_guards()` | `is_denied_report()`, `is_disputed_event()`, `is_pure_retraction()`, `detect_reversed_expectations()` ("rate cut hopes fade" → hawkish), `certainty_multiplier()`, `priced_in_multiplier()`, `directional_multiplier()` (news-only = 0.0 for pure price-derived items) |
| Actual-data surprise | `app/analysis/release_surprise.py` `parse_all()` / `combine_prints_for_asset()` / `direction_for()` / `surprise_weight()` | Article-reporting-an-actual-print takes direction from surprise sign per indicator (CPI/PPI/NFP/yields hot = bearish metals; unemployment/claims cool = inverted); crude inventory signed draws/builds (EIA/API); `MAX_SURPRISE_WEIGHT=2.0` cap; no price data read anywhere |
| Crude inventory guards | `release_surprise.py` `resolve_crude_inventory()` / `_extract_crude_inventory_print()` | Signed actual vs forecast for USOIL; refined-product-only stocks → NEUTRAL; API inventory ×0.60 multiplier |
| Signal factory | `app/analysis/signal_factory.py` `build_signal()` / `build_bleed_signal()` | Builds `WeightedSignal` with category (decay half-life) and corroboration filled in; gold↔silver bleed (relevance×0.40, persistence×0.40, `is_primary=False`, only central-bank/rates/inflation/USD/treasury/banking categories) |

### Stage 6 — Calendar enrichment (CONFIRMED)

| Component | File / function | Role |
|---|---|---|
| Calendar merge | `app/analysis/calendar_merge.py` `merge_events()` | Cross-provider dedup (FinancialJuice + Faireconomy) by country + title similarity (≥0.85) + time (±5 min); first provider wins conflicts, never averages |
| Calendar signals | `app/analysis/economic_impact.py` `resolve_calendar_signals()` → `CalendarSignal` | Per-asset signal from RELEASED prints (actual vs forecast, standardised z-score = (actual-forecast)/std) or EXPECTED (consensus only); polarity inversion for unemployment/claims; m/m+y/y dedupe; awaiting-release damp/drop; composite release cap (1.30 per asset) |
| Calendar→signal | `pipeline.py` `_calendar_signal_to_weighted()` | Converts `CalendarSignal` → `WeightedSignal` (TIER_1_OFFICIAL, report_kind PREP/RELEASED) so calendar joins the same aggregation as news |
| Event risk | `app/analysis/calendar_risk.py` `event_risk_check()` | Imminent high-impact release (45 min lookahead) → `event_risk=true` note; standing bias about to be invalidated |

### Stage 7 — Sentiment aggregation (CONFIRMED)

| Component | File / function | Role |
|---|---|---|
| Weight formula | `app/analysis/sentiment_engine.py` `_signal_weight()` | `weight = decay × relevance × persistence × source_quality × session × corroboration × surprise × tier(event) × metal_mult × earnings_mult × asset_sensitivity × speaker_tier × news_only_mult × api_mult` |
| Decay | `decay_weight()` | `0.5 ** (age_hours / half_life(tier, asset))`; tier half-lives TIER_1=3h/TIER_2=1.5h/TIER_3=0.5h; asset multiplier (BTC 1.25); `TRADING_DAY_CUTOFF_HOURS=8` → floor 0.05; overnight admission ages from window end |
| Aggregate | `_aggregate()` | Bull/bear totals per asset; burst bonus (same-direction headlines in last 15 min); superseded/rumour-dup/conflict-dup ID removal |
| Score | `_score_from()` | `100 × (bull−bear)/(bull+bear)` → −100..+100; contradiction dampener (×0.5 when min/max > 0.6) |
| Confidence | `_confidence_from()` | Blend: 0.40 conviction + 0.28 breadth + 0.22 agreement × certainty; calibrated via `confidence_calibration.py` (identity until fitted) |
| Three-state verdict | `compute()` | BULLISH/BEARISH (|raw| ≥ EPS=12.0) or NEUTRAL (withheld, score 0.0); no forced tie-break; flip stability gates (cooling 10min, hold 5min, margin 8, Tier-1 override, event-risk suppression) |
| Multi-timeframe | `compute_timeframes()` | intraday / session / day bias per asset |

### Stage 8 — Prep / Wrap / Equity card (CONFIRMED)

| Component | File / function | Role |
|---|---|---|
| Market Prep | `app/market/market_prep.py` `build()` | Forward-looking setup per asset/session |
| Market Wrap | `app/market/market_wrap.py` `build()` | What happened in session |
| Equity card | `app/analysis/equity_card.py` `build_equity_card()` / `build_all_equity_cards()` | Session-aware (US/Europe/Asia) equity card; `EQUITY_RELEVANCE` own matrix; `EQUITY_CATEGORIES`; global-shock carryover ×0.45; `_collapse_cross_asset()` one-story-one-vote; binary bias, never NO_BIAS |

### Stage 9 — Persistence (CONFIRMED)

| Table | File (`app/models/db_models.py`) | Stored fields |
|---|---|---|
| `news_article` | `NewsArticle` | guid, source, source_quality, url, title, body, summary, published_at_utc, is_today, is_updated_article, category, importance, report_kind, verification, relevance_score, analysis_mode, analysis_note, llm_used, created_at |
| `news_event` | `NewsEvent` | event_key, canonical_headline, summary, category, importance, verification, direction, article_count, first_seen_utc, last_updated_utc, confirmed_by_followup |
| `article_event` | `ArticleEvent` | article_id ↔ event_id, similarity |
| `asset_impact` | `AssetImpact` | article_id, event_id, asset, direction, strength, relevance, persistence, reason, transmission, metal_character, speaker_tier, recency_weight, importance_weight, final_weight, signed_contribution, price_confirmation, session, created_at |
| `sentiment_snapshot` | `SentimentSnapshot` | asset, scope (CURRENT/PREP/WRAP), score, raw_score, bull, bear, baseline_score, confidence, bias, mode, delta_60m, event_risk, drivers, bull_drivers, bear_drivers, conflict, note, contributing_articles, signal_count, contradiction_detected, burst_bull, burst_bear, session, timeframe, stale, confidence_label, price_note, computed_at |
| `bias_snapshots` | `BiasSnapshot` | timestamp_utc, timestamp_ist, asset, bias, score, confidence, bullish_pct, bearish_pct, article_count, last_signal_age_min, bull_drivers, bear_drivers, raw_score, baseline_score, adjusted |
| `bias_outcome` | `BiasOutcome` | bias_snapshot_id (FK → bias_snapshots), asset, date_utc, bias, score, confidence, outcome (WORKED/FAILED/Mixed), note, created_at |
| `signal_journal_state` | `SignalJournalState` | asset (PK), current_signal, updated_at_utc |
| `signal_journal` | `SignalJournalEntry` | changed_at_utc, time_ist, asset, old_signal, new_signal, score, headline_count, top_headlines(JSON), analysis_source, market_closed, market_status, my_view, note, review_updated_at_utc |
| `alert` | `Alert` | article_id, asset, headline, severity, direction, sentiment_delta, reason, created_at |
| `pipeline_run` | `PipelineRun` | started_at, finished_at, status, articles_fetched/new/rejected, llm_errors, detail(JSON) |
| `dropped_article` | `DroppedArticle` | guid (PK), dropped_day, title, source, importance, llm_used, created_at |

**Per-article data stored (CONFIRMED):** guid, source, source_quality, url, title, body (≤4000 chars), summary, published_at_utc, is_today, is_updated_article, category, importance, report_kind, verification, relevance_score, analysis_mode ("llm"/"heuristic"/"mixed"), analysis_note, llm_used (bool).

**Per asset-impact data stored (CONFIRMED):** asset, direction, strength, relevance, persistence, reason, transmission, metal_character (silver PRECIOUS/INDUSTRIAL/BOTH/null), speaker_tier, recency_weight, importance_weight, final_weight, signed_contribution, price_confirmation, session.

### Stage 10 — API / dashboard (CONFIRMED)

| Endpoint | File (`app/main.py`) | Role |
|---|---|---|
| `GET /` | HTML dashboard | Live HTML + WebSocket auto-refresh |
| `GET /api/health` | `health()` | Liveness, LLM status, pipeline freshness (503 when stale) |
| `GET /api/dashboard` | `dashboard()` → `build_payload()` | Full payload: assets[] (each with market_prep/market_wrap/current + intraday/session/session_tf blocks), equity, equity_regions, convergence, news_feed, alerts, status, health |
| `GET /api/news?limit=&offset=` | `news()` | Paged today's news feed (page size 60, max 200) |
| `GET /api/sentiment/{asset}` | `sentiment()` | Per-asset CURRENT/PREP/WRAP |
| `GET /api/alerts` | `alerts()` | High-impact alerts |
| `POST /api/run` | pipeline trigger | On-demand pipeline pass |
| `WS /ws` | WebSocket | Push channel |
| `GET/POST /api/calibration/labels` | `calibration_labels()` / `calibration_label()` | Manual outcome labels (WORKED/FAILED/Mixed) against `BiasSnapshot` — data collection only, never feeds scoring |
| `GET /api/financialjuice/sessions` | `financialjuice_sessions()` | FJ five boxes (legacy scorer, bull_pct/bear_pct=100) |

**Display projection:** `app/analysis/display.py` `to_display()` — `bull_pct = round(50 + score/2)`, conviction tiers (WEAK/MODERATE/STRONG), NEUTRAL on exact 50/50 or NO_BIAS.

---

## 2. Full LLM Prompt, Output Schema, and Keyword Fallback

### LLM system prompt (verbatim, [CONFIRMED] from `app/analysis/news_classifier.py` `SYSTEM_PROMPT`)

The prompt casts the model as "an intraday market microstructure analyst specialising in XAUUSD (gold), XAGUSD (silver), BTCUSD (bitcoin), EQUITY (S&P 500) and USOIL (WTI crude oil)." Key rules (verbatim paraphrase):

1. Classify HOW news transmits to the asset price, not just tone.
2. If relevance is weak, say so (don't force every item to affect assets).
3. Relationships contextual, not absolute ("hawkish Fed" usually bearish gold but not when a recession shock triggers safe-haven buying).
4. Gold drivers: Fed, rate expectations, REAL yields, Treasury yields, USD/DXY, inflation, employment, recession risk, MAJOR new geopolitical escalations (never routine battlefield updates), safe-haven demand, central-bank purchases, gold ETF flows, China/India demand, risk sentiment.
5. Silver = precious + industrial; decide PRECIOUS/INDUSTRIAL/BOTH/NEITHER; geopolitics only to major escalations.
6. Bitcoin: monetary policy, real yields, USD, liquidity, equities/Nasdaq, spot BTC ETF flows, regulation, exchange hacks/failures, withdrawal freezes, stablecoin depegs, institutional/retail adoption. Do not auto risk-on/risk-off.
7. Oil (USOIL) reacts ONLY to: oil supply & balance (OPEC/OPEC+ cuts/hikes, EIA/API inventory draws/builds — signed actual vs forecast; actual above forecast = BEARISH, below = BULLISH; no forecast → NEUTRAL; never use Previous as forecast; never read gasoline/distillate as crude), refinery/pipeline/field outages, sanctions/embargoes on oil exports/tankers, oil demand-growth revisions; geopolitics ONLY when crude production/infrastructure/shipping explicitly threatened; demand & macro stress (China/industrial demand bullish when strengthening, banking/credit stress bearish, recession bearish); ZERO cross-asset leakage (no broad risk-on/off, USD/DXY, central bank policy, Treasury/real yields, CPI, jobs/NFP, liquidity, metals/crypto/equity news directly to USOIL).
8. Equities (US S&P 500/Nasdaq, Europe DAX/STOXX50/FTSE, Asia Nikkei/HSI/Nifty): dovish policy/liquidity easing/falling yields/cool inflation/earnings-beats-or-raises/de-escalation/risk-on → BULLISH; hawkish policy/QT/rising yields/hot inflation/recession-driven cuts/earnings misses-or-cuts/risk-off/banking stress/major geopolitical escalation/oil supply shocks → BEARISH; strong/weak jobs alone → MIXED; oil glut/surplus and USD/DXY alone → NEUTRAL (magnitude 0.0).
9. Routine war/battlefield rule: routine updates with no major escalation or market link → NEUTRAL (magnitude 0.0) or `assets: []`; major escalations still score. Canonical `event_title` per conflict theater for dedup.
10. Only intraday/day-trading relevance for TODAY.
11. Negation/reversals/denials/corrections: reversed expectations score the opposite meaning; self-denials → NEUTRAL; disputed attacks → UNVERIFIED but scored directionally at low weight; corrections/retractions → judge corrected state or NEUTRAL; rumours/hedged modals → UNVERIFIED.
12. Never invent numbers/prices/data not in text.
13. NEWS-ONLY hard rule: do NOT score price moves alone, ratios, VIX/Fear & Greed, chart/technical levels (SMA/RSI/VWAP/fibonacci), options/futures positioning (0DTE, gamma squeeze, call/put walls, max pain, open interest, funding rates, short squeezes), or market/on-chain flow (liquidations, whale alerts, exchange inflows/outflows, stablecoin mints/redemptions). Valid crypto news that still scores: exchange hacks/failures/bankruptcies, withdrawal freezes, stablecoin depegs, ETF inflows/outflows, adoption/demand. If item ONLY reports excluded price-derived/flow signals with no fundamental catalyst → `assets: []`. Causal extraction: "Price Forecast"/"Outlook" wrapper or price move + fundamental cause → ignore price framing, score only the fundamental catalyst.

### Output schema (verbatim, [CONFIRMED] from prompt + `app/analysis/llm_schema.py`)

```json
{
  "category": "Central Bank|Interest Rates|Inflation|Employment|GDP|Treasury Yields|USD/DXY|Geopolitics|Risk Sentiment|ETF Flows|Commodity Supply/Demand|Industrial Demand|China|Crypto Regulation|Bitcoin ETF Flows|Crypto Market Flows|Oil/Energy|Equities|Banking/Financial Stress|Other",
  "importance": "VERY_HIGH|HIGH|MEDIUM|LOW",
  "verification": "CONFIRMED|UNVERIFIED",
  "event_title": "canonical EVENT name (not a restatement of the headline)",
  "event_summary": "one sentence describing what happened",
  "relevance_score": 0.0-1.0,
  "assets": [
    {
      "asset": "XAUUSD|XAGUSD|BTCUSD|EQUITY|USOIL",
      "direction": "BULLISH|BEARISH|NEUTRAL|MIXED",
      "magnitude": 0.0-1.0,
      "horizon": "intraday|session|multi_day",
      "priced_in": true|false,
      "reason": "one line WHY",
      "transmission": "causal CHAIN with -> arrows (under 40 words)",
      "metal_character": "PRECIOUS|INDUSTRIAL|BOTH|null"
    }
  ]
}
```

Schema constraints [CONFIRMED from `llm_schema.py`]: `assets` max 5 entries, unique assets only, `magnitude` clamped 0-1 and rounded to 4dp, `horizon` enum, `metal_character` accepts "null"/"none"/"" → None, `priced_in` bool. `assets: []` is explicitly valid ("no material intraday impact").

**Downcast at ingest (CONFIRMED from `news_classifier.py` `llm_analyze()`):** The model's `relevance_score` is NOT trusted for the aggregate — `relevance_for(category, asset, title)` (category matrix + explicit mention) replaces it. `priced_in` is stored on the schema but is a constant that never scales strength/weight/score (news-only rule). `magnitude` → `ImpactStrength` via bands (≥0.75 VERY_HIGH, ≥0.50 HIGH, ≥0.25 MEDIUM, else LOW). `horizon` → `persistence` (intraday 0.45 / session 0.75 / multi_day 0.95).

**Current LLM target (CONFIRMED from `.env.example`):** `nvidia/nemotron-3-ultra-550b-a55b` at `https://integrate.api.nvidia.com/v1`; DeepSeek models retired (EOL 2026-08-07), nemotron-3-super-120b retired (HTTP 410). `LLM_MAX_TOKENS=3000` in `.env.example` (code default 1024). Intermittent 503s expected; client retries then falls back.

### Keyword (heuristic) fallback (CONFIRMED)

`heuristic_analyze()` in `news_classifier.py`:
- `detect_category(text)` — category keywords whole-word/stem matching; earliest keyword breaks ties.
- `detect_importance(text, category)` — VERY_HIGH triggers / LOW triggers / category defaults.
- `measure_cue_magnitude(text)` — single cue magnitude from `BULLISH_CUES`/`BEARISH_CUES` + intensity cues, normalised 0-1 (CUE_SATURATION=9.0).
- `resolve(text, category, cue_magnitude)` — `transmission_map.py` per-asset `(sign, magnitude)` summed across detected event types; flow events take sign from flow wording; demand events flip on "down" verbs.
- `_strength_from(cue_magnitude, relevance, importance)` — strength band.
- `_persistence_from(category)` — `CATEGORY_PERSISTENCE` table (Central Bank 0.90 … Other 0.40).
- Guards applied to BOTH paths: `_apply_release_surprise`, `_apply_crude_inventory_rules`, `_apply_geopolitical_guards`, `_apply_equity_rules`, `_apply_negation_and_denial_guards`, `_apply_market_status_labels`.

**Fallback triggers (CONFIRMED):** no `LLM_API_KEY` → heuristic only; circuit breaker open → heuristic; timeout (60s) → heuristic; any exception/malformed JSON → heuristic after one retry. `analysis_mode` stored as "llm" / "heuristic" / "mixed" so output is never misrepresented.

---

## 3. Proposed Analyst-Note Schema (per article, per asset)

This is the core redesign artifact. Every article that clears the keep bar produces **one analyst note per routed asset**. The note replaces the current flat `AssetImpact` + `WeightedSignal` with a structured, human-readable, auditable record that the LLM writes and the aggregate consumes.

Proposed schema (new table `analyst_note`, one row per `article_id × asset`):

| Field | Type | Provenance | Purpose |
|---|---|---|---|
| `note_id` | PK | system | |
| `article_id` | FK → news_article | system | |
| `event_id` | FK → news_event | system | clusters variants of one event |
| `asset` | enum (XAUUSD/XAGUSD/BTCUSD/EQUITY_US/EQUITY_EU/EQUITY_ASIA/USOIL) | LLM or heuristic | Equities split into 3 regions (new) |
| `analysis_source` | "llm"\|"heuristic"\|"mixed" | system | audit |
| `event_type` | enum (see below) | LLM primary | the causal mechanism (not the topic) |
| `what_happened` | text (1-2 sentences) | LLM | the fact pattern |
| `why_it_matters` | text (1-2 sentences) | LLM | transmission rationale for this asset |
| `direction` | BULLISH/BEARISH/NEUTRAL/MIXED | LLM | directional call for this asset |
| `magnitude` | 0.0-1.0 | LLM | conviction for this asset |
| `time_horizon` | intraday/session/multi_day | LLM | how long the view holds |
| `confidence` | 0.0-1.0 | LLM | self-rated certainty |
| `novelty` | new\|repeat\|update\|rumour\|denied | LLM (+ guards) | information state |
| `source_reliability` | TIER_1..4 | source config | trust weight |
| `expectation_comparison` | "above\|below\|in-line\|no-figure" (+ actual/forecast/previous numbers) | LLM or release_surprise | when figures exist |
| `view_changer` | text | LLM | what new evidence would flip the view |
| `weight` | float | computed | final aggregate weight |
| `contribution` | float | computed | signed contribution to score |
| `created_at` | timestamp | system | |

**Event-type enum (proposed, extends current map):** HAWKISH_POLICY, DOVISH_POLICY, RECESSION_CUT, RISING_YIELDS, FALLING_YIELDS, STRONG_USD, WEAK_USD, HOT_INFLATION, COOL_INFLATION, STRONG_JOBS, WEAK_JOBS, GEOPOLITICAL_RISK, GEOPOLITICAL_DEESCALATION, BANKING_STRESS, RISK_ON, RISK_OFF, GOLD_ETF_FLOW_IN/OUT, BTC_ETF_FLOW_IN/OUT, CRYPTO_REGULATION_CLAMP/CLARITY, LIQUIDITY_EASING/TIGHTENING, OIL_SUPPLY_TIGHTNESS/GLUT, SILVER_INDUSTRIAL_DEMAND, SILVER_CHINA_DEMAND, EARNINGS_BEAT/MISS, GUIDANCE_RAISED/CUT, INDEX_FLOW, SECTOR_ROTATION, RATE_REPRICING, REAL_YIELDS_RISING/FALLING, BREAKEVENS_RISING/FALLING, CENTRAL_BANK_GOLD_BUYING/SELLING, CRYPTO_HACK, CRYPTO_ADOPTION, GENERAL_MACRO.

**Novelty mapping (CONFIRMED building blocks already exist):** `new` = first sighting of `event_key`; `repeat` = same `event_key` re-served (dedup); `update` = correction/retraction supersedes original (`supersede_corrected_signals`); `rumour` = `Verification.UNVERIFIED` (rumor cues); `denied` = `is_denied_report()` / `is_pure_retraction()`. These are all already detected in code; the note just formalises them as a first-class field.

**Source reliability:** existing `source_quality` tier (TIER_1_OFFICIAL … TIER_4_OTHER) [CONFIRMED] plus LLM's own `confidence`.

**Expectation comparison:** reuse `release_surprise.py` parsing for ACTUAL prints (actual vs forecast/previous, z-score) [CONFIRMED]; for non-print news the LLM states "in-line/above/below/no-figure" qualitatively.

**Region split for equities (NEW):** Currently `Asset.EQUITY` is one bucket (`equity_card.py` filters by region keywords post-hoc). Proposal: persist `EQUITY_US`, `EQUITY_EUROPE`, `EQUITY_ASIA` as distinct asset keys so the journal and per-asset aggregate are region-native, matching the desk's US/Europe/Asia mandate. This is an [INFERRED] extension — the code has `EQUITY_SESSION_MAP` and region keywords but one DB asset value.

---

## 4. How the Note Feeds the Aggregate Score and Per-Headline Contribution View

### Aggregate score (redesigned)

Each note's final weight is computed once and stored:

```
weight = decay(age, tier_half_life, asset_multiplier)
       × relevance(category×asset, explicit mention)
       × persistence(event_type table, not cue magnitude)     [item-6 fix already in code]
       × source_quality(TIER mult)
       × session_multiplier(region×session)
       × corroboration(cluster, capped, independent sources)
       × surprise_multiplier(actual-vs-forecast z, capped)
       × verification_mult(rumour ×0.5, confirmed ×1.05)
       × news_only_mult(0.0 if pure price-derived)
       × analyst_confidence_scale  (NEW: optional, e.g. conf×0.5+0.5, tuned against journal)
```

- `contribution = sign(direction) × weight × strength_multiplier(impact band)` — same as current `_aggregate` but now driven by the note's fields rather than recomputed from raw cues.
- `score = 100 × (bull − bear) / (bull + bear)` → −100..+100 (unchanged contract).
- `confidence = blend(conviction, breadth, agreement, certainty)` then calibrated against the journal (see §6).

**Per-headline "contribution" view (dashboard):** Already partially exists — `SentimentResult.drivers` (top 3 by |contribution|), `bull_drivers`/`bear_drivers` (top 3 each side), `conflict` (strongest opposing headline), and `AssetImpactOut.signed_contribution` [CONFIRMED]. The redesign makes it explicit:

- Each card shows the top N headlines with `title`, `contribution` (signed), `direction`, `weight`, `novelty`, `source_reliability`, `time_horizon`, `view_changer`.
- Hover/expand shows the full note: `what_happened`, `why_it matters`, `expectation_comparison`.
- The contribution view is **per-headline, per-asset** — exactly what a news desk needs to see which headline is moving which asset and by how much.

**Data already captured for this (CONFIRMED):** `bull_drivers`/`bear_drivers`/`drivers`/`conflict` are JSON columns on `sentiment_snapshot`; `bull`/`bear` totals captured (TASK 2) so `r = min/max` is recoverable. The gap is the structured note text (`what_happened`/`why_it_matters`/`view_changer`) — not yet stored.

---

## 5. LLM as the Main Analyst Without Slowing Cycles or Exceeding Rate Limits

### Current constraints (CONFIRMED)
- `LLM_REQUESTS_PER_MINUTE=40` rolling window, client-side `RateLimiter` waits instead of drawing 429s.
- `LLM_BATCH_LIMIT=15` per tick in `pipeline.py`; `LLM_MAX_CONCURRENT=2`.
- Per-article timeout 60s; circuit breaker opens after 3 failures, resets each tick.
- One-shot policy: each article gets exactly one classification chance at ingest; overflow queue (`_process_llm_overflow_queue`, background worker `_llm_worker_loop`) upgrades queued high-impact rows between ticks.
- Morning brief (`overnight.py`) re-judges the shutdown gap in one pass on boot.

### Proposed design (LLM main, keyword backup)

1. **LLM first for every kept article.** Route all articles that pass prefilter through `analyze_article()` (LLM path). Keyword/heuristic becomes the *backup* that fires only on: no key, circuit-breaker open, timeout, malformed JSON, or rate-limit exhaustion. Currently the heuristic is often the *primary* (batch cap means most articles never reach the LLM) — invert that.

2. **Budget the LLM by expected information value, not arrival order.** Extend `_priority_sort_articles()` (already sorts by freshness × importance × source quality × recency) to reserve the 15/tick slots for HIGH/VERY_HIGH + TIER_1/2 sources first. MEDIUM/LOW articles get heuristic and are subject to the one-shot drop rule (already: `is_section_b_verdict` drops MEDIUM/LOW at ingest).

3. **Never block the cycle.** Keep the background LLM worker (`_llm_worker_loop`) and overflow queue. The tick saves a heuristic provisional result and queues the article; the worker replaces the verdict when the model returns. Stats recorded once when the LLM result lands [CONFIRMED]. This decouples classification latency from poll cadence (180s).

4. **Rate-limit headroom.** Surface `llm_requests_used_last_min` vs `llm_requests_per_minute` in `/api/health` [CONFIRMED already]. If usage > 80% of budget, auto-throttle new LLM admissions to heuristic until headroom returns — protects the key from provider 429 without code changes to the provider.

5. **Batch by asset/region.** Classify equities as three regional keys (US/EU/Asia) in one LLM call per headline (the prompt already asks for up to 5 assets). No extra calls per region.

6. **Cache event-level LLM verdicts.** Same `event_key` cluster = same LLM judgment; variants of one story reuse the note (dedup already collapses them). Avoids re-paying for syndicated copies.

7. **Morning brief stays the catch-up.** `overnight.run_boot_catchup()` already LLM-judges the shutdown gap [CONFIRMED]; keep it as the mechanism that fills the one model call each overnight article missed.

**Risk:** LLM latency (60s/call, up to 3 attempts) could still blow the 180s tick if many high-value articles arrive together. Mitigation: batch cap 15 + concurrency 2 + rate limiter + background worker means worst case ~15 calls queued across ticks, not all in one tick. The cycle never waits (heuristic published immediately, LLM replaces later). [INFERRED — based on architecture, not load-tested.]

---

## 6. Measuring Quality Using the Signal Journal and Labelled Headlines

### Existing instrumentation (CONFIRMED)
- `SignalJournal` (`signal_journal.py`): records a row only when an asset's signal transitions BULLISH↔BEARISH↔NEUTRAL. Fields: `changed_at_utc`, `asset`, `old_signal`, `new_signal`, `score`, `headline_count`, `top_headlines(JSON)`, `analysis_source` ("keyword"/"llm"), `market_closed`, `market_status`, `my_view` (AGREE/DISAGREE/UNSURE — trader's manual view), `note`, `review_updated_at_utc`. Tracked assets: XAUUSD, XAGUSD, BTCUSD, EQUITY_US/EUROPE/ASIA, USOIL.
- `BiasOutcome` (`db_models.py`): manual calibration label against a `BiasSnapshot` — outcome ∈ {WORKED, FAILED, Mixed}, note, created_at. `/api/calibration/labels` GET/POST [CONFIRMED]. **Data collection only — never feeds scoring** [CONFIRMED, `main.py` docstring].
- `DecisionLog` (`app/analysis/decision_log.py`): JSONL audit of every classification and published bias (kind "article"/"bias", asset, direction, score, confidence, mode, drivers, event_risk).
- `confidence_calibration.py`: piecewise-linear remap of raw confidence onto observed hit rates; identity until a map is fitted (`CONFIDENCE_CALIBRATION_ENABLED=False`, min 30 samples per bucket).
- `bias_snapshots`: durable per-asset-per-poll audit log with raw_score/baseline_score/adjusted and drivers.

### Before-and-after measurement design

**Before (baseline, keyword engine):**
1. Freeze the current heuristic pipeline output for a reference window (e.g., last 10 trading days): for each asset, each snapshot, record `{bias, score, confidence, drivers, mode="heuristic"}`.
2. Label a sample of N labelled headlines (target ≥ 30 per confidence bucket per `CONFIDENCE_CALIBRATION_MIN_SAMPLES`) and N signal-journal transitions with outcomes WORKED/FAILED/Mixed vs the trader's `my_view` and vs realised price direction (manual, news-only — no price feed needed; the trader records whether the call "worked" intraday).
3. Compute per-bucket hit rate: when confidence ∈ [0.30,0.45), how often was the bias direction right? When score ≥ +40 (STRONG conviction), what was the follow-through? This is exactly what `tools/calibration_report.py` is designed to do [INFERRED from docstring].
4. Record agreement rate between heuristic and LLM on the same headlines (where both available) — the "flip rate" when LLM replaces heuristic.

**After (LLM main analyst):**
1. Run the redesigned pipeline in parallel (shadow mode) for the same window: LLM writes the analyst note; keyword path runs as backup; aggregate uses note-derived weights.
2. For the same N labelled headlines and journal transitions, record outcomes under the new engine. Compare:
   - Hit rate per confidence bucket (before vs after) → does calibrated confidence now track reality?
   - False-alarm rate: how often did the engine flip on noise (cooling/hold gates help)?
   - Novelty precision: of notes marked `rumour`, how many were later `denied` or `update`-corrected?
   - Contribution accuracy: for the top driver headline on each card, did the asset move in the note's direction within the note's `time_horizon`?
3. Refit `CONFIDENCE_CALIBRATION` map from the after-data (piecewise breakpoints) and enable the flag once ≥30 labels/bucket exist [CONFIRMED mechanism].
4. Track `analysis_source` mix: % llm vs heuristic vs fallback over time; target >80% llm for kept articles.

**Quality gate (proposed):** Promote LLM to main analyst only when (a) after-hit-rate ≥ before-hit-rate in every confidence bucket, and (b) calibration map fits (monotonic, ≥30 samples/bucket). Otherwise keep keyword primary and iterate the prompt.

---

## 7. Phased Plan — Effort, Risk, Reuse, Remove

### Phase 0 — Instrument & baseline (2–3 weeks, LOW risk)
**Reuse:** `signal_journal.py`, `BiasOutcome`, `decision_log.py`, `confidence_calibration.py`, `bias_snapshots`, `tools/calibration_report.py` (exists per docstring).
**Add:** analyst-note table (`analyst_note`) schema; label capture UI/endpoint for WORKED/FAILED/Mixed on journal transitions; baseline hit-rate report over the last N days.
**Deliverable:** before-numbers (hit rate per confidence bucket, false-flip rate, LLM-vs-keyword agreement).
**Risk:** Low — purely additive, no scoring change.

### Phase 1 — Structured analyst note (3–4 weeks, MEDIUM risk)
**Reuse:** `transmission_map.py` event types, `asset_relevance.py` relevance matrix, `release_surprise.py` surprise parsing, `text_quality.py` guards, `event_clustering.py` novelty detection (new/repeat/update/rumour/denied), `signal_factory.py` weight construction.
**Add:** `analyst_note` table (per article×asset); LLM prompt extended to emit `event_type`, `what_happened`, `why_it_matters`, `time_horizon`, `confidence`, `novelty`, `expectation_comparison`, `view_changer`; keyword fallback populates the same note fields from existing guards; equities split into EQUITY_US/EU/ASIA.
**Remove:** nothing yet — run note pipeline in shadow alongside current `AssetImpact`.
**Risk:** Medium — new schema migration; prompt must be validated via `llm_schema.py` (already strict). Mitigation: shadow mode, no scoring impact.

### Phase 2 — Note-driven aggregate & contribution view (3–4 weeks, MEDIUM risk)
**Reuse:** `sentiment_engine.py` `_signal_weight`, `_aggregate`, `_score_from`, `_confidence_from` (formula structure stays); `equity_card.py` per-headline drivers; `display.py` conviction tiers.
**Change:** compute weight/contribution from the note's fields instead of recomputing from cues; store `weight`/`contribution` on `analyst_note`; dashboard per-headline contribution view shows note fields; `r = min(bull,bear)/max(bull,bear)` recoverable from stored bull/bear totals [already TASK 2].
**Remove:** redundant per-cue recomputation in the weight path (the item-6 fix already removes triple-counting; this completes it).
**Risk:** Medium — changing the weight formula can shift scores; validate via shadow-mode diff vs baseline before enabling.

### Phase 3 — LLM as main analyst, keyword as backup (4–6 weeks, MEDIUM-HIGH risk)
**Reuse:** `llm_client.py` rate limiter/circuit breaker/retries, `pipeline.py` `_priority_sort_articles`, overflow queue + `_llm_worker_loop`, `overnight.py` morning brief.
**Change:** invert priority — LLM classifies every kept article; heuristic only on failure/rate-limit exhaustion; reserve batch slots by information value; auto-throttle LLM admissions when >80% of per-minute budget used; cache event-level verdicts by `event_key`.
**Remove:** nothing from the keyword path (keep as hardened backup); remove the "heuristic-first for most articles" behavior (batch cap currently starves the LLM).
**Risk:** Medium-High — rate-limit exhaustion and model latency; mitigated by budget throttling, background worker, and the guaranteed keyword fallback. Never restart/live DB changes per task constraints — this is a design proposal.

### Phase 4 — Calibrate & quality-gate (ongoing, LOW risk)
**Reuse:** `BiasOutcome`, `confidence_calibration.py`, `calibration_report.py`.
**Change:** fit `CONFIDENCE_CALIBRATION` map once ≥30 labels/bucket; enable `CONFIDENCE_CALIBRATION_ENABLED`; set promotion gate (after hit-rate ≥ before in all buckets).
**Remove:** none.

### Summary table

| Phase | Effort | Risk | Reuse | Remove/Change |
|---|---|---|---|---|
| 0 Instrument & baseline | 2–3 wk | Low | journal, outcomes, decision log, calibration report | none (add label capture) |
| 1 Analyst-note schema | 3–4 wk | Medium | transmission map, relevance, surprise, text_quality, clustering, signal_factory | none (shadow mode) |
| 2 Note-driven aggregate & contribution | 3–4 wk | Medium | sentiment_engine weight formula, equity_card drivers, display | redundant cue recomputation |
| 3 LLM main / keyword backup | 4–6 wk | Med-High | llm_client, priority sort, overflow worker, morning brief | heuristic-primary batch-cap behavior |
| 4 Calibrate & gate | ongoing | Low | BiasOutcome, confidence_calibration | none |

### What to keep vs remove (recommendation)
- **Keep (reuse as-is):** ingestion fan-out & source config, today/rolling window, dedup + clustering, transmission map (`transmission_map.json` is the declarative heart — edit, don't rewrite), relevance matrix, text-quality guards (negation/denial/reversed expectations), release_surprise (no price inputs — perfect fit), signal journal + bias_outcome calibration machinery, rate limiter + circuit breaker + overflow worker, decision log, display/conviction projection.
- **Remove:** the per-tick heuristic-primary behavior that starves the LLM (batch cap should reserve slots for high-value articles, not let most headlines never see the model); the triple-counted strength/persistence/importance from one cue (already fixed in code, item 6 — confirm it's live); the forced binary equity bias (equity card already binary; keep but region-split); price-data code paths (news-only — `price_data_enabled=false` by default, `directional_multiplier` already zeros pure price-derived items — keep the guard, remove any price ingestion).
- **Add:** analyst-note table, region-split equity assets (US/EU/Asia), note→weight mapping, per-headline contribution view with note text, label-capture UI, calibration gate.

---

**Verification note:** All file paths, function names, config defaults, and field names above were read directly from the repository (marked CONFIRMED). Proposals for the analyst-note schema, note-driven weight, region-split equities, and quality-gate promotion criteria are design recommendations (marked INFERRED where they extend beyond current code). No code, config, database, or running process was modified, per the task constraints.