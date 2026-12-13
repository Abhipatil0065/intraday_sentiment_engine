# Approved Oil (`USOIL`) Transmission Specification

Status: **Approved — Recorded only (NOT yet implemented in scoring/transmission map).**

| Event Type Group | Event Types | Approved `USOIL` Direction | Rule / Scope Condition |
|---|---|---|---|
| **Oil Supply & Balance** | `OIL_SUPPLY_TIGHTNESS` | **`+1` BULLISH** | Supply cuts, draws, sanctions, disruptions |
| | `OIL_SUPPLY_GLUT` | **`-1` BEARISH** | Output hikes, builds, demand cuts |
| **Geopolitics** | `GEOPOLITICAL_RISK` | **`+1` BULLISH (conditional)** | **Only if** the news involves an oil producer, infrastructure, or shipping route; otherwise **`0` NEUTRAL** |
| | `GEOPOLITICAL_DEESCALATION` | **`-1` BEARISH (conditional)** | Unwinds producer / infrastructure / shipping disruption risk; otherwise **`0` NEUTRAL** |
| **Demand & Macro Stress** | `CHINA_DEMAND` | **`+1` / `-1` directional** | **`+1` BULLISH** when demand strengthens; **`-1` BEARISH** when demand weakens |
| | `INDUSTRIAL_DEMAND` | **`+1` / `-1` directional** | **`+1` BULLISH** when demand strengthens; **`-1` BEARISH** when demand weakens |
| | `BANKING_STRESS` | **`-1` BEARISH** | Credit/banking stress contracts demand expectations |
| | `RECESSION_CUT` | **`-1` BEARISH** | Recession shock / cut lowers demand outlook |
| **Risk Sentiment & FX** | `RISK_ON`, `RISK_OFF` | **`0` NEUTRAL** | Do not propagate broad equity risk tone to Oil |
| | `STRONG_USD`, `WEAK_USD` | **`0` NEUTRAL** | Do not apply FX macro sign directly to Oil |
| **Central Bank, Yields, Inflation, Jobs, Liquidity** | `HAWKISH_POLICY`, `DOVISH_POLICY`, `RISING_YIELDS`, `FALLING_YIELDS`, `REAL_YIELDS_RISING`, `REAL_YIELDS_FALLING`, `HOT_INFLATION`, `COOL_INFLATION`, `STRONG_JOBS`, `WEAK_JOBS`, `RATE_REPRICING`, `TIPS_AUCTION`, `BREAKEVENS_RISING`, `BREAKEVENS_FALLING`, `LIQUIDITY_EASING`, `LIQUIDITY_TIGHTENING` | **`0` NEUTRAL** | Central bank, inflation, jobs, yields, and liquidity do not directly score Oil |
| **Other Commodity / Asset-Specific / Macro** | `COMMODITY_SUPPLY` (metals), `GOLD_*`, `SILVER_*`, `CENTRAL_BANK_GOLD_*`, `BTC_*`, `CRYPTO_*`, `REGULATION_*`, `EARNINGS_*`, `GUIDANCE_*`, `INDEX_FLOW`, `SECTOR_ROTATION`, `CORP_EARNINGS_SEASON`, `GENERAL_MACRO` | **`0` NEUTRAL** | Zero cross-asset leakage into Oil |
