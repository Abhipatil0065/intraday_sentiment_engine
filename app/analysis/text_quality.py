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
from functools import lru_cache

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
        if not targets:
            out = re.sub(
                rf"(?<!\w){re.escape(negator)}(?!\w)",
                " ", out, flags=re.IGNORECASE,
            )
            continue
        for target in targets:
            out = re.sub(
                rf"(?<!\w){re.escape(negator)}\s+[^.;]{{0,40}}?{re.escape(target)}(?!\w)",
                " ", out, flags=re.IGNORECASE,
            )
    return out


# --------------------------------------------------------------------------
# 1b. DENIED RUMOURS / REPORTS & REVERSED EXPECTATIONS
# --------------------------------------------------------------------------
_DENIED_REPORT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:denies|denied|deny|refutes?|refuted|dismiss(?:es|ed)?|debunks?|debunked|rubbish(?:es|ed)?)\s+"
        r"(?:any\s+|the\s+|media\s+|false\s+|unfounded\s+|earlier\s+|latest\s+)?(?:rumou?rs?|reports?|claims?|speculation|allegations?|story|stories)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:rejects?|rejected)\s+(?:any\s+|the\s+|media\s+|false\s+|unfounded\s+)?(?:rumou?rs?|reports?|speculation|allegations?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:rumou?rs?|reports?|speculation|allegations?)\s+(?:of\b[^.;]{0,60}?\s+)?(?:has\s+been\s+|have\s+been\s+|was\s+|were\s+|is\s+|are\s+)?(?:denied|refuted|dismissed|debunked|false|unfounded|baseless|untrue)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:denies|denied|deny)\s+(?:any\s+(?:ships?|tankers?|vessels?|facilities?|refiner(?:y|ies)|strikes?|attacks?|hits?|involvement|plan|plans|talks?|cut|cuts|hike|hikes|freeze|hack)|"
        r"that\s+(?:it|they|any|the)\b|plans?\s+(?:to|for)\b|preparing\s+(?:to|an?)\b|report(?:s|edly)?\s+(?:it|of|that)\b)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:false|unfounded|baseless|fabricated)\s+(?:rumou?r|report|claim)s?\b|"
        r"\bno\s+truth\s+to\b[^.;]{0,40}\b(?:rumou?rs?|reports?|claims?)\b",
        re.IGNORECASE,
    ),
)

_REVERSED_EXPECTATION_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    # Dovish rate-cut / pivot expectations fading or collapsing -> HAWKISH_POLICY
    (
        re.compile(
            r"\b(?:(?:fed|fomc|ecb|boe|boj|central\s+bank)\s+)?(?:rate\s+cuts?|cuts?\s+to\s+rates?|interest\s+rate\s+cuts?|fed\s+pivot|policy\s+easing|rate[- ]cut)\s+"
            r"(?:hopes?|bets?|odds?|expectations?|wagers?)\s+"
            r"(?:fade|fades|faded|fading|collapse|collapses|collapsed|evaporate|evaporates|evaporated|vanish(?:es|ed)?|cool|cools|cooled|dim|dims|dimmed|erode|erodes|eroded|recede|recedes|receded|dashed|crumble|crumbled)\b"
            r"|\bhopes?\s+(?:of|for)\s+(?:a\s+|an\s+|more\s+|near-term\s+|early\s+)?(?:fed\s+|ecb\s+|boe\s+|boj\s+)?(?:rate\s+cuts?|cuts?|easing|pivot)\s+"
            r"(?:fade|fades|faded|fading|collapse|collapses|collapsed|evaporate|dim|vanish|dashed|recede)\b"
            r"|\b(?:pare|pares|pared|paring|dial|dials|dialed|scaling)\s+back\s+(?:rate\s+cut|cut|easing)\s+(?:bets?|hopes?|expectations?|wagers?)\b"
            r"|\bpric(?:e|es|ed|ing)\s+out\s+(?:a\s+|fed\s+|ecb\s+|boe\s+)?rate\s+cuts?\b",
            re.IGNORECASE,
        ),
        "HAWKISH_POLICY",
    ),
    # Hawkish rate-hike expectations fading or collapsing -> DOVISH_POLICY
    (
        re.compile(
            r"\b(?:(?:fed|fomc|ecb|boe|boj|central\s+bank)\s+)?(?:rate\s+hikes?|rate\s+raises?|hiking|tightening)\s+"
            r"(?:hopes?|fears?|bets?|odds?|expectations?)\s+"
            r"(?:fade|fades|faded|fading|collapse|collapses|collapsed|ease|eases|eased|recede|recedes|receded|cool|cools|cooled|evaporate|vanish(?:es|ed)?|dashed)\b"
            r"|\b(?:hopes?|fears?)\s+(?:of|for)\s+(?:a\s+|an\s+|another\s+|more\s+)?(?:fed\s+|ecb\s+|boe\s+|boj\s+)?(?:rate\s+hikes?|tightening)\s+"
            r"(?:fade|fades|faded|collapse|collapses|collapsed|ease|eases|eased|recede|cool|dashed)\b",
            re.IGNORECASE,
        ),
        "DOVISH_POLICY",
    ),
    # De-escalation / ceasefire / peace talks collapsing or failing -> GEOPOLITICAL_RISK
    (
        re.compile(
            r"\b(?:ceasefire|cease-fire|truce|peace\s+(?:talks?|deal|agreement|process)|diplomatic\s+(?:talks?|process)|hostage\s+talks?|nuclear\s+talks?)\s+"
            r"(?:talks?\s+|deal\s+|hopes?\s+|efforts?\s+)?"
            r"(?:collapse|collapses|collapsed|collapsing|fail|fails|failed|breaks?\s+down|broke\s+down|broken\s+down|falls?\s+apart|fell\s+apart|shatter(?:s|ed)?|scuttled|implode|implodes|imploded|fade|fades|faded|stall|stalls|stalled)\b"
            r"|\b(?:collapse|breakdown|failure)\s+of\s+(?:the\s+)?(?:ceasefire|cease-fire|truce|peace\s+(?:talks?|deal)|diplomatic\s+talks?)\b",
            re.IGNORECASE,
        ),
        "GEOPOLITICAL_RISK",
    ),
    # China / fiscal stimulus expectations fading or scrapped -> WEAK_CHINA_DEMAND
    (
        re.compile(
            r"\b(?:china|chinese|beijing|fiscal|economic)?\s*stimulus\s+"
            r"(?:hopes?|bets?|expectations?|plan|package|talks?|deal)\s+"
            r"(?:fade|fades|faded|fading|collapse|collapses|collapsed|disappoint|disappoints|disappointed|stall|stalls|stalled|dashed|vanish(?:es|ed)?|evaporate|scrapped|shelved|delayed)\b"
            r"|\b(?:delays?|drops?|scraps?|abandons?|scales?\s+back|withholds?)\s+(?:china\s+|chinese\s+|beijing\s+|fiscal\s+|major\s+)?stimulus(?:\s+(?:package|plan|support))?\b",
            re.IGNORECASE,
        ),
        "WEAK_CHINA_DEMAND",
    ),
    # OPEC / supply cut deals collapsing or cut hopes fading -> OIL_SUPPLY_GLUT
    (
        re.compile(
            r"\b(?:opec\+?|oil|crude|output|production|supply)\s+(?:output\s+|production\s+|supply\s+)?cuts?\s+"
            r"(?:deal|talks?|plan|pact|agreement|hopes?|bets?)\s+"
            r"(?:collapse|collapses|collapsed|collapsing|fade|fades|faded|fail|fails|failed|falls?\s+apart|fell\s+apart|scrapped|abandoned|dashed)\b"
            r"|\b(?:hopes?|talks?)\s+(?:of|for)\s+(?:an?\s+)?(?:opec\+?\s+)?(?:output|production|supply)\s+cuts?\s+(?:fade|fades|faded|collapse|collapses|collapsed|fail)\b",
            re.IGNORECASE,
        ),
        "OIL_SUPPLY_GLUT",
    ),
    # OPEC output hike / supply glut fears fading -> OIL_SUPPLY_TIGHTNESS
    (
        re.compile(
            r"\b(?:opec\+?\s+)?(?:output|production|supply)\s+(?:hike|boost|increase)\s+"
            r"(?:plan|deal|hopes?|fears?|talks?)\s+"
            r"(?:collapse|collapses|collapsed|fade|fades|faded|scrapped|shelved)\b"
            r"|\b(?:oil|crude|supply)\s+(?:glut|oversupply|surplus)\s+(?:fears?|concerns?|expectations?)\s+(?:fade|fades|faded|ease|eases|eased|recede)\b",
            re.IGNORECASE,
        ),
        "OIL_SUPPLY_TIGHTNESS",
    ),
    # Bitcoin / crypto ETF approval hopes fading or rejected -> REGULATION_CLAMP
    (
        re.compile(
            r"\b(?:spot\s+)?(?:bitcoin|btc|crypto)\s+etf\s+(?:approval\s+)?(?:hopes?|odds?|bets?)\s+"
            r"(?:fade|fades|faded|fading|collapse|collapses|collapsed|dim|dimmed|dashed|evaporate|vanish)\b"
            r"|\b(?:sec|cftc|regulators?)\s+(?:rejects?|rejected|denies?|denied|blocks?|blocked|halted)\s+(?:spot\s+)?(?:bitcoin|btc|crypto)\s+etf(?:\s+applications?)?\b",
            re.IGNORECASE,
        ),
        "REGULATION_CLAMP",
    ),
    # Disinflation / cool-inflation hopes fading -> HOT_INFLATION
    (
        re.compile(
            r"\b(?:disinflation|cool(?:ing)?\s+inflation)\s+(?:hopes?|bets?|expectations?|trend)\s+"
            r"(?:fade|fades|faded|collapse|collapses|collapsed|stall|stalls|stalled|evaporate|dashed)\b",
            re.IGNORECASE,
        ),
        "HOT_INFLATION",
    ),
    # Recession fears fading -> RISK_ON
    (
        re.compile(
            r"\brecession\s+(?:fears?|risks?|concerns?)\s+(?:fade|fades|faded|ease|eases|eased|recede|recedes|receded|abate)\b",
            re.IGNORECASE,
        ),
        "RISK_ON",
    ),
)


_DISPUTED_EVENT_TERMS: tuple[str, ...] = (
    "attack", "attacks", "attacked", "strike", "strikes", "struck",
    "missile", "missiles", "drone", "drones", "airstrike", "airstrikes",
    "mines", "mine", "bombing", "blast", "explosion", "sabotage",
    "hit", "hits", "sink", "sunk", "sank", "damaged",
    "tanker", "tankers", "ship", "ships", "vessel", "vessels",
    "refinery", "refineries", "pipeline", "pipelines", "oilfield", "oil field",
    "oil terminal", "port", "hormuz", "red sea", "suez", "bab el-mandeb",
    "blockade", "closure", "outage", "shutdown", "disruption", "disrupted", "halted",
)

_DISPUTE_CLAIM_SIDE_RE = re.compile(
    r"\b(?:says|say|said|claims?|claimed|claim|reports?|reported|alleges?|alleged)\b",
    re.IGNORECASE,
)
_DISPUTE_DENY_SIDE_RE = re.compile(
    r"\b(?:denies|denied|deny|disputes?|disputed|refutes?|refuted|rejects?|rejected)\b",
    re.IGNORECASE,
)
_DISPUTED_ATTACK_CLAIM_DENIAL_RE = re.compile(
    r"\b(?:denies|denied|deny|disputes?|disputed|refutes?|refuted)\s+"
    r"(?:[a-z]+(?:'s|s')?\s+)?(?:claims?|reports?|allegations?)\s+"
    r"(?:of|that)\b",
    re.IGNORECASE,
)


@lru_cache(maxsize=8192)
def is_disputed_event(text: str) -> bool:
    """
    True when one party reports/claims an attack or physical supply disruption
    that another party denies or disputes (e.g. 'Iran says mines hit tankers,
    US denies any ships hit'). Self-denials ('Fed denies rate cut report') are
    NOT disputed events and remain False so they resolve NEUTRAL.
    """
    if not text:
        return False
    lowered = text.lower()
    if not any(contains_cue(lowered, term) for term in _DISPUTED_EVENT_TERMS):
        return False
    if _DISPUTED_ATTACK_CLAIM_DENIAL_RE.search(text):
        return True
    return bool(_DISPUTE_CLAIM_SIDE_RE.search(text) and _DISPUTE_DENY_SIDE_RE.search(text))


_PURE_RETRACTION_RE = re.compile(
    r"^\s*(?:retracted|retraction|withdrawn|killed)\s*[:\-]|"
    r"\b(?:retracts?|retracted|retracting|withdraws?|withdrawn|withdrawing|"
    r"rescinds?|rescinded|pulls?\s+(?:earlier\s+)?(?:report|claim|story))\b"
    r"(?=[^.;]{0,80}(?:report|claim|story|rumou?r|alert|item)\b|"
    r"(?<=\b(?:withdrawn|retracted|rescinded)\b))",
    re.IGNORECASE,
)


@lru_cache(maxsize=8192)
def is_pure_retraction(text: str) -> bool:
    """True when a headline withdraws/retracts an earlier story without asserting a new catalyst."""
    if not text:
        return False
    return bool(_PURE_RETRACTION_RE.search(text))


@lru_cache(maxsize=8192)
def is_denied_report(text: str) -> bool:
    """True when a single party denies a rumour/report about itself (stays NEUTRAL)."""
    if not text:
        return False
    if is_disputed_event(text):
        return False
    return any(pat.search(text) for pat in _DENIED_REPORT_PATTERNS)


def detect_reversed_expectations(text: str) -> tuple[str, list[str]]:
    """Replace reversed expectation clauses with blanks and return implied EventType names."""
    if not text:
        return ("", [])
    cleaned = text
    events: list[str] = []
    for pat, ev_name in _REVERSED_EXPECTATION_RULES:
        if pat.search(cleaned):
            cleaned = pat.sub(" ", cleaned)
            if ev_name not in events:
                events.append(ev_name)
    return (cleaned, events)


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


@lru_cache(maxsize=8192)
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


@lru_cache(maxsize=8192)
def has_price_derived_marker(text: str) -> bool:
    """True when text mentions price recaps, ratios, VIX, charts, or options positioning."""
    if not text:
        return False
    lowered = text.lower()
    if is_price_action(text):
        return True
    return any(contains_phrase(lowered, m) for m in PRICE_DERIVED_MARKERS)


@lru_cache(maxsize=8192)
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


@lru_cache(maxsize=8192)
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


@lru_cache(maxsize=8192)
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
        "denied_report": is_denied_report(text),
        "price_action": is_price_action(text),
        "certainty": certainty_multiplier(text),
        "priced_in": priced_in_multiplier(text),
        "directional": directional_multiplier(text),
    }
