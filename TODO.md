# TODO (Observed Non-Blocking Issues)

Issues observed while wrapping up Phase A.2 and adding Oil (`USOIL`). Left unfixed intentionally because they do not block Oil scoring.

## 1. Phase A.1 / A.2 Regression Failures in Existing Tests
- `tests/test_tier_multipliers.py::test_crypto_outlet_etf_flow_keeps_full_weight`, `tests/test_phase1_wiring.py::test_old_tier1_outweighs_an_old_tier3_headline`, `tests/test_sentiment_engine.py::test_tier_half_lives_differ`, `tests/test_sentiment_engine.py::test_equity_card_respects_tier_decay`: fail with `IndexError` on `.drivers[0]` because Phase A.2's `is_lone_tier3` check in `app/analysis/sentiment_engine.py` returns `Bias.NEUTRAL` with `drivers=[]` for any lone `TIER_3` signal.
- `tests/test_sentiment_engine.py::test_ten_duplicates_do_not_outweigh_fresh_tier1`: fails (`0.3147 > 0.3507`) under Phase A.1 `TIER_MULTIPLIERS` / `TIER_HALF_LIVES`.
- `tests/test_bias_scenarios.py::test_scenario_3_geopolitical_escalation`: fails (`Equity: expected NEUTRAL got BEARISH`) because Phase A.2 removed the double-discount on `Asset.EQUITY` geopolitics.
- `tests/test_step3_neutral_state.py::test_equity_card_conflicting_signals_returns_neutral`: fails (`raw_score=-34.5` vs `< 12.0`).

## 2. Multi-Timeframe Snapshot & Legacy Schema Test Failures
- `tests/test_step1_raw_score_display.py::test_raw_score_diverges_from_score_on_a_tie_break`, `tests/test_step1_raw_score_display.py::test_pipeline_raw_score_matches_the_engine_verdict`, `tests/test_task1_final_weight.py` (all 4 tests), and `tests/test_task2_bull_bear.py` (both tests): fail with `MultipleResultsFound` (or `5 == 4`) because `_recompute_sentiment` writes multiple `timeframe` rows per asset for `scope="CURRENT"`.
- `tests/test_step1_raw_score_display.py::test_block_displays_raw_score` and `tests/test_step1_raw_score_display.py::test_block_falls_back_and_warns_for_a_legacy_row`: fail with `sqlite3.OperationalError: no such column: sentiment_snapshot.session` on raw SQL test table creation.

## 3. Asset-Count & Opt-In Assumptions
- `tests/test_phase2_snapshots.py::test_one_row_per_asset`: hardcodes `len(Asset.values()) == 4` (now 5 with `USOIL`).
- `tests/test_step2_strip_renders_current.py::test_build_payload_exposes_current_for_every_asset`: hardcodes `{"XAUUSD", "XAGUSD", "BTCUSD"}` in `payload["assets"]` (currently includes `EQUITY` and `USOIL`).
- `app/config.py` keeps `assets_include_extra = "0"` by default (so `/api/sentiment/USOIL` requires `ASSETS_INCLUDE_EXTRA=1` or `USOIL` in `ASSETS`), and `tools/measure_engine.py` hardcodes `ASSETS = ("XAUUSD", "XAGUSD", "BTCUSD", "EQUITY")`.

## 4. Keyword / Classifier / Calibration Gaps
- `app/analysis/heuristics.py`: `PREP_CUES` contains `"ahead of"`, which marks non-preview news like `"raise crude output ahead of schedule"` as `ReportKind.PREP` (`TIER_3`).
- `app/analysis/transmission_map.py`: bare `"blockade"` in `EVENT_SIGNALS` (`OIL_SUPPLY_TIGHTNESS` and `REGULATION_CLAMP`) still fires on medical/mining headlines (`R068`, `S04`, `O08` `event_types`); `USOIL` direction is shielded in `resolve()` via `oil_tightness_allowed()`, while the global event list still carries the defect.
- `app/analysis/release_surprise.py`: EIA/API crude inventory prints are not in `_RELEASE_NOUNS` / `HOT_DIRECTION` (relies on `OIL_SUPPLY_TIGHTNESS` / `OIL_SUPPLY_GLUT` cues instead of numeric actual-vs-forecast surprise).
- Non-Oil headline mismatches remain in `tests/golden/real_headlines_to_label.jsonl` (`XAUUSD`, `XAGUSD`, `BTCUSD`, `EQUITY` on `REAL_02`, `REAL_03`, `REAL_04`, `REAL_06`, `REAL_07`, `REAL_14`, `REAL_15`, `REAL_17`, `REAL_21`, `REAL_22`, `REAL_26`, `REAL_29`) and `90` `known_defect` rows in `tests/golden/headlines.jsonl`.
- `tests/test_step4_transmission_map.py::test_equity_keys_present`: still asserts legacy Step 4e `("OIL_SUPPLY_GLUT", [1, 0.20])` for `EQUITY`, whereas `EQUITY` now treats `OIL_SUPPLY_GLUT` as neutral `[0, 0.0]`.

- "chip" and "restrictions" keyword false matches for Silver and Bitcoin outside export-control headlines.

- LLM prompt: cap secondary geopolitical spillover weight on commodity-specific attacks and label "mixed inflows" recaps as MIXED.

- "await / assess ahead of data" headlines still need a fix with a cause-aware rule.
