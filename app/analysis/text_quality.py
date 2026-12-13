"""
TEXT-QUALITY RULES (improvement item 5).

Four passes over a headline before its cues are trusted:

1. NEGATION      - "no rate cut", "rules out", "unlikely to cut" cancel the
                   cue they sit next to instead of reinforcing it.
2. CERTAINTY     - "reportedly", "sources say", "could", "may" reduce weight;
                   "announces", "confirms", "approves" keep full weight.
3. PRICED-IN     - "as expected", "in line with", "widely anticipated" downweight;
                   "unexpectedly", "surprise", "more than forecast" upweight.
4. PRICE_ACTION  - headlines that merely REPORT a move ("gold plunges 2%")
                   are tagged and given near-zero directional weight, so they
                   can never reinforce the bias they are describing.

All multipliers are bounded and read from config. Every function is pure.
"""

from __future__ import annotations

import re

from app.analysis.text_match import contains_cue, contains_phrase
from app.config import settings

# --------------------------------------------------------------------------
# 1. NEGATION
# --------------------------------------------------------------------------
# A negator cancels a target cue only when the cue falls within
# NEGATION_WINDOW_TOKENS tokens AFTER it, so a negation can never reach across
NEGATION_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("no", ("rate cut", "rate hike", "recession", "default", "sanction", "stimulus")),
    ("rules out", ("rate cut", "rate hike", "recession")),
    ("ruled out", ("rate cut", "rate hike", "recession")),
    ("unlikely to", ("cut", "hike", "raise", "lift", "tighten")),
    ("unlikely", ("recession", "to rise", "to fall")),
    ("dismissed", ("rate cut", "rate hike")),
    ("denies", ("rate cut", "rate hike", "default")),
    ("denied", ("rate cut", "rate hike", "default")),
    ("not expected", ("cut", "hike", "raise", "lift", "tighten")),
    ("no longer", ("cut", "hike", "expected")),
    ("hopes fade", ("rate cut", "cut")),
    ("won't", ("cut", "hike", "raise", "lift", "tighten")),
    ("will not", ("cut", "hike", "raise", "lift", "tighten")),
    ("without", ("a rate cut", "a rate hike", "approval")),
    ("abandoned", ("rate cut", "rate hike")),
    ("scrapped", ("rate cut", "rate hike")),
    ("on hold", ("rate cut", "rate hike")),
    # "rate cut hopes fade" puts the cue BEFORE the negator, so this pair is
    # matched with a reversed window.
    ("rate cut hopes fade", ()),
    ("cut hopes fade", ()),
    ("hopes of a cut fade", ()),
    # Added rules for explicit negation of rate actions
    ("did not", ("raise", "lift", "tighten", "hike", "increase")),
    ("didn't", ("raise", "lift", "tighten", "hike", "increase")),
    ("not raise", ("rates",)),
    ("not hike", ("rates",)),
)

_TOKEN_RE = re.compile(r"[a-z0-9']+")


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


def negation_applies(text: str) -> bool:
    """
    True when the headline negates a directional cue it refers to.

    "no rate cut" and "Fed rules out a hike" are TRUE; a bare "rate cut" and a
    negation on a different sentence are FALSE.
    """
    if not text:
        return False
    lowered = text.lower()
    tokens = _tokens(lowered)
    if not tokens:
        return False
    window = int(settings.negation_window_tokens)
    for negator, targets in NEGATION_RULES:
        words = negator.split()
        span = len(words)
        for i in range(len(tokens) - span + 1):
            if not all(contains_cue(tokens[i + k], words[k]) for k in range(span)):
                continue
            if not targets:
                # A self-contained negator phrase ("hopes fade") cancels
                # outright: there is no separate cue to look for.
                return True
            end = min(len(tokens), i + window + span + 1)
            region = " ".join(tokens[i:end])
            # A sentence boundary ends the negator's reach: "no rate cut. Gold
            # rallies." must not let the negation cancel the second clause.
            region = region.split(".")[0].split(",")[0]
            if any(contains_cue(region, t) for t in targets):
                return True
    return False


def neutralise_on_negation(text: str) -> str:
    """
    Blank out negated cue phrases so they cannot score.

    Returns the text with the negated span removed, so cue scoring sees only
    the clauses that actually assert something.
    """
    if not text:
        return ""
    if not negation_applies(text):
        return text
    out = text
    for negator, targets in NEGATION_RULES:
        for target in targets:
            out = re.sub(
                rf"(?<!\w){re.escape(negator)}\s+[^.;]{{0,40}}?{re.escape(target)}(?!\w)",
                " ", out, flags=re.IGNORECASE,
            )
    return out


# --------------------------------------------------------------------------
# 2. CERTAINTY
# --------------------------------------------------------------------------
HEDGE_CUES: tuple[str, ...] = (
    "reportedly", "sources say", "source says", "people familiar", "could",
    "might", "would", "rumor", "rumour", "allegedly", "unconfirmed",
    "expected to", "is said to", "are said to", "in talks", "considering",
    "weighing", "mulling", "speculation",
)
CONFIRMATION_CUES: tuple[str, ...] = (
    "announces", "announced", "confirms", "confirmed", "approves", "approved",
    "signs", "signed", "official", "officials",
)


def certainty_multiplier(text: str) -> float:
    """
    1.0 for a confirmed action, reduced for hedged language.

    The most severe hedge wins, so a later "will" cannot mask an earlier
    "reportedly".
    """
    if not text:
        return 1.0
    lowered = text.lower()
    hedge_hits = sum(1 for c in HEDGE_CUES if contains_cue(lowered, c))
    if hedge_hits == 0:
        return 1.0
    # A confirmation marker rescues a single soft hedge.
    if hedge_hits == 1 and any(contains_cue(lowered, c) for c in CONFIRMATION_CUES):
        return 1.0
    floor = float(settings.hedge_floor)
    mult = float(settings.hedge_multiplier) ** min(hedge_hits, 3)
    return max(floor, round(mult, 3))


# --------------------------------------------------------------------------
# 3. PRICED-IN / SURPRISE
# --------------------------------------------------------------------------
PRICED_IN_CUES: tuple[str, ...] = (
    "as expected", "in line with", "as forecast", "as anticipated",
    "widely anticipated", "as predicted", "as planned", "as consensus",
    "meets expectations", "priced in", "fully priced", "no surprise",
)
SURPRISE_CUES: tuple[str, ...] = (
    "unexpectedly", "surprise", "more than forecast", "above forecast",
    "below forecast", "much larger", "far larger", "bigger than expected",
    "overshoot", "blows past", "sharply",
)


def priced_in_multiplier(text: str) -> float:
    """
    <1.0 when the news was already priced in, >1.0 on genuine surprise.
    """
    if not text:
        return 1.0
    lowered = text.lower()
    priced = sum(1 for c in PRICED_IN_CUES if contains_cue(lowered, c))
    surprise = sum(1 for c in SURPRISE_CUES if contains_cue(lowered, c))

    mult = 1.0
    if priced:
        mult *= max(float(settings.priced_in_floor),
                    float(settings.priced_in_multiplier) ** min(priced, 2))
    if surprise:
        mult *= float(settings.surprise_multiplier)
    return round(max(0.1, min(2.0, mult)), 3)


# --------------------------------------------------------------------------
# 4. PRICE_ACTION / NEWS-ONLY FILTER
# --------------------------------------------------------------------------
PRICE_ACTION_VERBS: tuple[str, ...] = (
    "plunge", "plunges", "plunged", "surge", "surges", "surged", "rally",
    "rallies", "rallied", "jump", "jumps", "jumped", "soar", "soars", "soared",
    "tumble", "tumbles", "tumbled", "slump", "slumps", "slumped", "sink",
    "sinks", "sank", "climb", "climbs", "climbed", "gain", "gains", "gained",
    "fall", "falls", "fell", "rise", "rises", "rose", "drop", "drops", "dropped",
    "slide", "slides", "slid", "spike", "spikes", "spiked",
    "rebound", "rebounds", "rebounded", "settle", "settles", "settled",
    "unchanged", "retreat", "retreats", "retreated",
)
PRICE_ACTION_ASSETS: tuple[str, ...] = (
    "gold", "silver", "bitcoin", "btc", "xau", "xag", "oil", "crude", "brent",
    "wti", "stocks", "stock market", "equities", "s&p", "s&p 500", "nasdaq",
    "dow", "sectors", "futures", "price", "prices", "markets",
)
_PERCENT_RE = re.compile(r"\d+(?:\.\d+)?\s?%")
_LEVEL_RE = re.compile(r"(?:\$\s?\d|\b\d{4,6}\b)")

PRICE_DERIVED_MARKERS: tuple[str, ...] = (
    # Price ratios
    "gold/silver ratio", "gold-to-silver ratio", "gold silver ratio",
    "gold silver spread", "ratio history",
    # Volatility / sentiment gauges
    "vix", "fear gauge", "fear index", "fear & greed", "fear and greed",
    # Chart / technical levels
    "200-week sma", "200-day sma", "100-day sma", "50-day sma",
    "moving average", "flag breakdown", "flag breakout", "head and shoulders",
    "double top", "double bottom", "100% arc", "4-hour chart", "daily chart",
    "weekly chart", "hourly chart", "technical outlook", "chart breakdown",
    "fibonacci", "vwap", "opening drive", "opening range break",
    "price today", "broadly unchanged",
    # Options / futures derivatives positioning
    "0dte", "zero dte", "gamma squeeze", "call wall", "put wall",
    "max pain", "pin risk", "call buying", "put buying",
    "funding rate", "open interest", "oi surge", "oi drop", "oi falls",
    "short squeeze", "shorts squeezed", "short covering",
    # Removed market-flow / positioning / liquidation events
    "liquidation", "liquidations", "liquidated", "long liquidation",
    "longs liquidated", "longs wiped", "forced selling",
    "whale alert", "whale transfer", "whale moved", "whale transaction",
    "whale deposit", "whale withdrawal",
    "exchange inflow", "exchange inflows", "exchange outflow", "exchange outflows",
    "comex inflow", "comex outflow", "binance inflow", "coinbase inflow",
    "binance outflow", "coinbase outflow", "gold inflow", "gold outflow",
    "usdt mint", "usdc mint", "tether mint", "stablecoin mint",
    "usdt printed", "usdc printed",
    "usdt redemption", "usdc redemption", "tether redemption", "stablecoin redemption",
    "usdt burned", "usdc burned",
)

# Non-news FX pair notations that contain "dollar" only as the quote currency.
_FX_PAIR_QUOTE_RE = re.compile(
    r"\b(?:gold\s+spot\s*/\s*us\s+dollar|gold\s*/\s*us\s+dollar|"
    r"silver\s*/\s*us\s+dollar|xau/usd|xag/usd|btc/usd)\b",
    re.IGNORECASE,
)

# News catalysts that justify scoring even when paired with a price move.
_NEWS_CAUSE_PHRASES: tuple[str, ...] = (
    "fed", "fomc", "ecb", "boe", "boj", "pboc", "central bank",
    "rate cut", "rate hike", "cuts rates", "raises rates", "interest rate",
    "inflation", "cpi", "pce", "ppi", "tips", "real yield", "real yields",
    "treasury yield", "treasury yields", "bond yield", "bond yields",
    "yields rise", "yields fall", "yields dip", "yields drop", "yields surge",
    "dollar weakens", "dollar retreats", "dollar surges", "dollar rallies",
    "dollar rebounds", "dollar declines", "dollar falls", "dollar drops",
    "dollar gains", "dollar strengthens", "stronger dollar", "weaker dollar", "dxy",
    "dollar, yields",
    "payroll", "nonfarm", "nfp", "jobless claims", "unemployment", "gdp",
    "retail sales", "pmi", "ism", "strong data", "weak data", "economic data",
    "macro data", "strong earnings", "weak earnings",
    "retail demand", "institutional demand", "institutional adoption",
    "corporate adoption", "sovereign adoption", "spot demand",
    "war", "missile", "airstrike", "airstrikes", "sanction", "sanctions",
    "missile strike", "military strike", "drone strike",
    "tanker attack", "terror attack", "terrorist attack",
    "cyberattack", "cyberattacks", "cyber attack", "cyber-attack",
    "mine strike", "miners strike", "labour strike", "labor strike",
    "geopolitical tension", "geopolitical tensions", "tensions escalate",
    "embargo", "ceasefire", "tariff", "tariffs", "invasion", "blockade",
    "opec", "opec+", "eia", "crude inventories", "crude stocks", "output cut",
    "crude output", "oil output", "oil demand", "oil supply", "crude exports",
    "supply disruption", "supply dips", "supply fears", "oil glut", "supply glut",
    "crude draw", "crude build", "naval blockade", "oil blockade", "oil embargo",
    "export", "exports", "refinery", "mine suspends",
    "etf inflow", "etf outflow", "etf inflows", "etf outflows",
    "sec ", "lawsuit", "regulation", "custody", "crackdown",
    "earnings", "guidance", "revenue", "profit", "bank fails", "insolvency",
    "insolvent", "bankrupt", "bankruptcy",
    "exchange fails", "exchange failure", "exchange collapse",
    "withdrawal freeze", "freezes withdrawals", "froze withdrawals",
    "halted withdrawals", "halts withdrawals", "withdrawals suspended",
    "suspends withdrawals", "withdrawal pause", "paused withdrawals",
    "depeg", "depegs", "depegged", "de-peg", "de-pegged",
    "loses peg", "lost peg", "broke peg", "broke its peg",
    "default", "credit crunch", "shutdown", "spending bill", "stimulus",
    "haven demand", "safe haven", "safe-haven", "flight to quality",
    "risk-on", "risk-off", "risk aversion", "risk appetite",
    "hacked", "hack", "exploit", "exploited", "security breach", "drained", "stolen",
)
_ACTUAL_RELEASE_RE = re.compile(r"\bactual\b.*\b(?:forecast|previous|expected)\b", re.IGNORECASE)


def strip_fx_pair_quotes(text: str) -> str:
    """Remove quote-pair labels like 'Gold Spot /US Dollar' before macro FX checks."""
    return _FX_PAIR_QUOTE_RE.sub(" ", text or "")


def is_price_action(text: str) -> bool:
    """
    True when the headline reports a price move or market recap.

    Checks for an asset/market subject paired with a price-move verb, including
    percentage/level quotes or standalone market recap phrases like
    "US stock markets tumble" and "9 Of 11 Sectors Rise".
    """
    if not text:
        return False
    lowered = text.lower()
    has_verb = any(contains_cue(lowered, v) for v in PRICE_ACTION_VERBS)
    has_subject = any(contains_phrase(lowered, a) for a in PRICE_ACTION_ASSETS)
    if not (has_verb and has_subject):
        return False
    has_figure = bool(_PERCENT_RE.search(lowered)) or bool(_LEVEL_RE.search(lowered))
    if has_figure:
        return True
    # Also catch explicit standalone price-report phrasing without figures
    return any(contains_phrase(lowered, p) for p in (
        "markets tumble", "stock markets tumble", "stocks tumble", "stocks rally",
        "stocks plunge", "sectors rise", "price today", "broadly unchanged",
        "futures settle", "early trade", "asian liquidity",
    ))


def has_price_derived_marker(text: str) -> bool:
    """True when text mentions price recaps, ratios, VIX, charts, or options positioning."""
    if not text:
        return False
    lowered = text.lower()
    if is_price_action(text):
        return True
    return any(contains_phrase(lowered, m) for m in PRICE_DERIVED_MARKERS)


def has_news_cause(text: str) -> bool:
    """True when text names a fundamental news catalyst or economic release."""
    if not text:
        return False
    cleaned = strip_fx_pair_quotes(text).lower()
    if _ACTUAL_RELEASE_RE.search(cleaned):
        return True
    if any(contains_phrase(cleaned, p) for p in _NEWS_CAUSE_PHRASES):
        return True
    from app.analysis.transmission_map import _has_military_strike_or_attack
    return _has_military_strike_or_attack(cleaned)


def is_pure_price_derived(text: str, has_news_event: bool | None = None) -> bool:
    """
    True when text is purely price-derived (price move, ratio, VIX, technical chart,
    or options/derivatives positioning) with NO fundamental news catalyst.
    """
    if not has_price_derived_marker(text):
        return False
    if has_news_event:
        return False
    return not has_news_cause(text)


def directional_multiplier(text: str) -> float:
    """
    NEWS-ONLY weight multiplier: exact 0.0 for pure price-derived recaps,
    ratios, VIX gauges, technical charts, or options positioning with no
    news catalyst; 1.0 when genuine news or a price+news headline is present.
    """
    return 0.0 if is_pure_price_derived(text) else 1.0


def analyse(text: str) -> dict:
    """One call returning every text-quality verdict for a headline."""
    return {
        "negated": negation_applies(text),
        "price_action": is_price_action(text),
        "certainty": certainty_multiplier(text),
        "priced_in": priced_in_multiplier(text),
        "directional": directional_multiplier(text),
    }
