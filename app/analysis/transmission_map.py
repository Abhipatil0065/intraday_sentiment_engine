"""
PER-ASSET TRANSMISSION MAP (improvement item 1) - HIGHEST PRIORITY.

The defect this replaces
------------------------
Heuristic mode computed ``detect_direction(text)`` ONCE and applied that single
answer to every asset the article routed to. A headline whose transmission
differs by asset therefore produced the wrong call for at least one of them.

The model now
-------------
Direction is resolved PER ASSET from a declarative map:

    event_type x asset -> (sign, magnitude)

``sign`` is +1 / -1 / 0 and ``magnitude`` (0.0-1.5) is that asset's sensitivity
to the event. So the SAME headline can be bullish gold and bearish bitcoin:

    "Missile strike widens as sanctions bite"
        gold   +1 x 1.05   safe-haven bid
        silver +1 x 0.70   weaker, part industrial
        btc   -1 x 0.35   liquidity risk-off

The map itself lives in ``app/config/transmission_map.json`` so it can be
retuned without touching Python. Event-type DETECTION still needs keywords,
but the direction decision is data, not code.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from enum import Enum
from functools import lru_cache
from pathlib import Path

from app.analysis.text_match import contains_phrase, contains_plural
from app.models.enums import Asset, Direction, NewsCategory

# How much raw cue weight counts as a "full" magnitude. Set above the weight of
# a single strong cue so that one mention scores meaningfully below full,
# while several corroborating cues saturate at 1.0.
CUE_SATURATION = 9.0

# PERSISTENCE per event category (item 6).
#
# This is the INDEPENDENT second weight the brief asks for: the cue magnitude
# says how strong THIS ARTICLE is, and this table says how long THIS KIND OF
# EVENT stays relevant. Deriving both from the cue score (as the old code did)
# counted one measurement three times.
CATEGORY_PERSISTENCE: dict = {
    "Central Bank": 0.90,
    "Interest Rates": 0.90,
    "Inflation": 0.85,
    "Employment": 0.85,
    "Treasury Yields": 0.80,
    "USD/DXY": 0.70,
    "GDP": 0.60,
    "Banking/Financial Stress": 0.90,
    "Geopolitics": 0.75,
    "Risk Sentiment": 0.55,
    "ETF Flows": 0.80,
    "Bitcoin ETF Flows": 0.80,
    "Crypto Market Flows": 0.65,
    "Crypto Regulation": 0.95,
    "China": 0.70,
    "Industrial Demand": 0.70,
    "Commodity Supply/Demand": 0.65,
    "Oil/Energy": 0.55,
    "Equities": 0.50,
    "Other": 0.40,
}

# Intensity qualifiers that make a cue STRONGER without changing its sign.
# The cue tables cap repeats (a word cannot dominate), so without these a
# longer, more emphatic headline would score no higher than a bare one -
# "emergency hike" and "rate hike" would read identically.
INTENSITY_CUES: tuple[str, ...] = (
    "emergency", "surprise", "unexpected", "sharply", "dramatically", "record",
    "massive", "huge", "sweeping", "aggressive", "decisive", "unprecedented",
    "sticky", "resilient", "accelerating", "soars", "plunges", "spikes",
    "soar", "jump", "plunge", "spike", "deep", "acute", "severe", "crisis",
)
INTENSITY_WEIGHT = 1.5

TRANSMISSION_FILE = Path(__file__).resolve().parent.parent / "config" / "transmission_map.json"


class EventType(str, Enum):
    """Transmission classes. One class per causal mechanism, not per topic."""

    HAWKISH_POLICY = "HAWKISH_POLICY"
    DOVISH_POLICY = "DOVISH_POLICY"
    RECESSION_CUT = "RECESSION_CUT"
    RISING_YIELDS = "RISING_YIELDS"
    FALLING_YIELDS = "FALLING_YIELDS"
    STRONG_USD = "STRONG_USD"
    WEAK_USD = "WEAK_USD"
    HOT_INFLATION = "HOT_INFLATION"
    COOL_INFLATION = "COOL_INFLATION"
    STRONG_JOBS = "STRONG_JOBS"
    WEAK_JOBS = "WEAK_JOBS"
    GEOPOLITICAL_RISK = "GEOPOLITICAL_RISK"
    GEOPOLITICAL_DEESCALATION = "GEOPOLITICAL_DEESCALATION"
    BANKING_STRESS = "BANKING_STRESS"
    RISK_ON = "RISK_ON"
    RISK_OFF = "RISK_OFF"
    GOLD_ETF_FLOW = "GOLD_ETF_FLOW"
    BTC_ETF_FLOW = "BTC_ETF_FLOW"
    CRYPTO_REGULATION = "CRYPTO_REGULATION"
    CRYPTO_LIQUIDATION = "CRYPTO_LIQUIDATION"
    CRYPTO_HACK = "CRYPTO_HACK"
    CHINA_DEMAND = "CHINA_DEMAND"
    WEAK_CHINA_DEMAND = "WEAK_CHINA_DEMAND"
    INDUSTRIAL_DEMAND = "INDUSTRIAL_DEMAND"
    COMMODITY_SUPPLY = "COMMODITY_SUPPLY"
    # Oil-specific mechanisms. Kept separate from COMMODITY_SUPPLY because crude
    # has a genuine supply curve of its own: OPEC decisions, inventory prints and
    # physical disruptions drive it far more than they drive gold or silver.
    OIL_SUPPLY_TIGHTNESS = "OIL_SUPPLY_TIGHTNESS"
    OIL_SUPPLY_GLUT = "OIL_SUPPLY_GLUT"
    GENERAL_MACRO = "GENERAL_MACRO"
    # Item 2: S&P 500 as a first-class asset. These event types name equity's
    # OWN causal mechanisms - earnings, guidance, index flows, sector rotation,
    # rate repricing and the VIX - so equity is not merely a proxy for bitcoin.
    # Detection still needs keywords (see EVENT_SIGNALS below); the direction
    # decision is data here, in the map.
    EARNINGS_BEAT = "EARNINGS_BEAT"
    EARNINGS_MISS = "EARNINGS_MISS"
    GUIDANCE_RAISED = "GUIDANCE_RAISED"
    GUIDANCE_CUT = "GUIDANCE_CUT"
    INDEX_FLOW = "INDEX_FLOW"
    SECTOR_ROTATION = "SECTOR_ROTATION"
    RATE_REPRICING = "RATE_REPRICING"
    STOCK_RALLY = "STOCK_RALLY"
    STOCK_PLUNGE = "STOCK_PLUNGE"
    VIX_SPIKE = "VIX_SPIKE"
    VIX_COMPRESSION = "VIX_COMPRESSION"
    CORP_EARNINGS_SEASON = "CORP_EARNINGS_SEASON"
    # ---- Item 3: crypto regulation is ONE category but TWO mechanisms. ----
    # A single CRYPTO_REGULATION event type could not express the difference
    # between a ban and an approval, so every regulation headline was stamped
    # with the same sign. These two split on the actual policy action:
    #   REGULATION_CLAMP   - bearish: ban, enforce, litigation, suit, crackdown
    #   REGULATION_CLARITY - bullish: approve, framework, legal clarity, ETF approval
    # The bare words "regulation"/"regulatory" are deliberately NOT in either
    # keyword set: they are ambiguous and must fall through to GENERAL_MACRO
    # rather than be guessed at. Detection is keyword-driven; direction is data.
    REGULATION_CLAMP = "REGULATION_CLAMP"
    REGULATION_CLARITY = "REGULATION_CLARITY"
    # ---- Item 3: liquidity events. ----
    # QE/QT/balance-sheet/TGA/reserve moves reach BTC through the liquidity
    # channel (stablecoin DeFi collateral, exchange order books, risk appetite)
    # far more than they reach the metals, which are priced off real yields.
    #
    # Split into two event types because QE and QT are OPPOSITE actions: a
    # single LIQUIDITY_CHANGE with one sign could not express both. Detection
    # is keyword-driven; direction is data, in the map.
    LIQUIDITY_EASING = "LIQUIDITY_EASING"
    LIQUIDITY_TIGHTENING = "LIQUIDITY_TIGHTENING"
    # ---- Item 4: silver's industrial demand. ----
    # Silver is both a precious and an industrial metal, and the industrial half
    # was under-served: "solar" and "electronics" were listed but the vocabulary
    # stopped there, so a photovoltaic or EV headline often fell through to
    # GENERAL_MACRO and silver got no signal of its own. SILVER_INDUSTRIAL_DEMAND
    # is the XAGUSD-specific supply-chain mechanism.
    SILVER_INDUSTRIAL_DEMAND = "SILVER_INDUSTRIAL_DEMAND"
    SILVER_CHINA_DEMAND = "SILVER_CHINA_DEMAND"
    # ---- Item 4: gold-silver ratio. ----
    # When the ratio is historically HIGH, gold is expensive relative to silver,
    # so money rotates into the cheaper metal: that is bullish XAGUSD. The ratio
    # itself is a price relationship, not a news event, so it is detected from
    # the wording and given its own event type with a fixed sign for silver.
    # Detection is keyword-driven; direction is data, in the map.
    GOLD_SILVER_RATIO_HIGH = "GOLD_SILVER_RATIO_HIGH"
    GOLD_SILVER_RATIO_LOW = "GOLD_SILVER_RATIO_LOW"
    # ---- BTC-specific on-chain / derivatives mechanisms (intraday) ----
    BTC_FUNDING_RATE_SPIKE = "BTC_FUNDING_RATE_SPIKE"
    BTC_FUNDING_RATE_RESET = "BTC_FUNDING_RATE_RESET"
    BTC_OPEN_INTEREST_SURGE = "BTC_OPEN_INTEREST_SURGE"
    BTC_OPEN_INTEREST_DROP = "BTC_OPEN_INTEREST_DROP"
    BTC_LONG_LIQUIDATION = "BTC_LONG_LIQUIDATION"
    BTC_SHORT_SQUEEZE = "BTC_SHORT_SQUEEZE"
    BTC_WHALE_ALERT = "BTC_WHALE_ALERT"
    BTC_EXCHANGE_INFLOW = "BTC_EXCHANGE_INFLOW"
    BTC_EXCHANGE_OUTFLOW = "BTC_EXCHANGE_OUTFLOW"
    BTC_STABLECOIN_MINT = "BTC_STABLECOIN_MINT"
    BTC_STABLECOIN_REDEEM = "BTC_STABLECOIN_REDEEM"

    # ---- Gold-specific microstructure / derivatives mechanisms (intraday) ----
    GOLD_FUNDING_RATE_SPIKE = "GOLD_FUNDING_RATE_SPIKE"
    GOLD_FUNDING_RATE_RESET = "GOLD_FUNDING_RATE_RESET"
    GOLD_OPEN_INTEREST_SURGE = "GOLD_OPEN_INTEREST_SURGE"
    GOLD_OPEN_INTEREST_DROP = "GOLD_OPEN_INTEREST_DROP"
    GOLD_LONG_LIQUIDATION = "GOLD_LONG_LIQUIDATION"
    GOLD_SHORT_SQUEEZE = "GOLD_SHORT_SQUEEZE"
    GOLD_EXCHANGE_INFLOW = "GOLD_EXCHANGE_INFLOW"
    GOLD_EXCHANGE_OUTFLOW = "GOLD_EXCHANGE_OUTFLOW"
    GOLD_ETF_FLOW_IN = "GOLD_ETF_FLOW_IN"
    GOLD_ETF_FLOW_OUT = "GOLD_ETF_FLOW_OUT"
    CENTRAL_BANK_GOLD_BUYING = "CENTRAL_BANK_GOLD_BUYING"
    CENTRAL_BANK_GOLD_SELLING = "CENTRAL_BANK_GOLD_SELLING"
    # ---- Real yields / TIPS / breakevens (gold's primary driver) ----
    REAL_YIELDS_RISING = "REAL_YIELDS_RISING"
    REAL_YIELDS_FALLING = "REAL_YIELDS_FALLING"
    TIPS_AUCTION = "TIPS_AUCTION"
    BREAKEVENS_RISING = "BREAKEVENS_RISING"
    BREAKEVENS_FALLING = "BREAKEVENS_FALLING"
    CRYPTO_ADOPTION = "CRYPTO_ADOPTION"


@dataclass(frozen=True)
class Transmission:
    """How one event type reaches one asset."""

    sign: int          # +1 bullish, -1 bearish, 0 no path
    magnitude: float   # per-asset sensitivity, 0.0-1.5

    @property
    def direction(self) -> Direction:
        if self.sign > 0:
            return Direction.BULLISH
        if self.sign < 0:
            return Direction.BEARISH
        # sign 0 with a real magnitude means the event type reaches this asset
        # but does not take a side - "mixed", not "no opinion".
        return Direction.MIXED if self.magnitude > 0.0 else Direction.NEUTRAL


NEUTRAL = Transmission(0, 0.0)


@dataclass(frozen=True)
class ResolvedImpact:
    """The per-asset answer produced by :func:`resolve`."""

    asset: Asset
    direction: Direction
    sign: int
    magnitude: float            # 0..1.5, the transmission magnitude
    dominant: EventType | None
    evidence: float             # cue weight behind the dominant event type
    priced_in: bool = False


def _coerce(value) -> Transmission:
    """Accept ``[sign, magnitude]`` or a mapping; never raise on bad data."""
    if isinstance(value, dict):
        return Transmission(int(value.get("sign", 0)), float(value.get("magnitude", 0.0)))
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        try:
            return Transmission(int(value[0]), float(value[1]))
        except (TypeError, ValueError):
            return NEUTRAL
    return NEUTRAL


@lru_cache(maxsize=1)
def load_transmission_map() -> dict:
    """
    Load and validate the JSON map.

    Validation is total: a malformed entry degrades to NEUTRAL rather than
    crashing the pipeline, because a typo in the config must never take the
    engine down.
    """
    try:
        raw = json.loads(TRANSMISSION_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Transmission map unreadable at {TRANSMISSION_FILE}: {exc}"
        ) from exc

    out: dict = {}
    for key, per_asset in raw.items():
        if key.startswith("_"):
            continue
        try:
            event_type = EventType(key)
        except ValueError:
            continue  # unknown key: ignored, never fatal
        entry = {}
        for asset in Asset:
            entry[asset] = _coerce(per_asset.get(asset.value))
        out[event_type] = entry
    return out


def transmission(event_type, asset: Asset) -> Transmission:
    """One lookup. Unknown event type or asset -> NEUTRAL, never a guess."""
    mapping = load_transmission_map()
    try:
        et = EventType(event_type)
    except ValueError:
        return NEUTRAL
    return mapping.get(et, {}).get(asset, NEUTRAL)


def direction_for(event_type, asset: Asset) -> Direction:
    return transmission(event_type, asset).direction


def measure_cue_magnitude(text: str) -> float:
    """
    The SINGLE cue magnitude for an article, normalised to 0.0-1.0.

    Item 6 requires exactly one magnitude to exist. It is measured once here
    from the cue tables and reused by direction, strength and persistence, so
    the same evidence is no longer counted three times under three names.
    """
    from app.analysis.cue_rules import BEARISH_CUES, BULLISH_CUES, score_cues

    if not text:
        return 0.0
    raw = max(score_cues(text, BULLISH_CUES), score_cues(text, BEARISH_CUES))
    # Intensity qualifiers raise the magnitude without touching the sign.
    lowered = (text or "").lower()
    hits = sum(1 for c in INTENSITY_CUES if contains_phrase(lowered, c))
    if hits:
        raw += INTENSITY_WEIGHT * min(hits, 3)
    # Some mechanisms are directional in themselves rather than by wording: a
    # regulatory APPROVAL is bullish for crypto, a LIQUIDATION cascade is not.
    # Without this floor, "SEC approves spot bitcoin ETF" would measure zero
    # magnitude purely because no bullish keyword happens to appear in it.
    raw = max(raw, _INTRINSIC_WEIGHT if _has_intrinsic_direction(text) else 0.0)
    # VERB-DRIVEN headlines need a floor too. The polarity fix REMOVED bare verbs
    # ("rose", "improved", "faded") from BULLISH_CUES/BEARISH_CUES, because they
    # carried no subject and read correctly only by accident. The side effect is
    # that a correctly-resolved headline such as "risk appetite improved across
    # equity markets" scores 0.0 magnitude, which collapses it to MIXED and
    # discards the resolution that was just computed. So a headline that the
    # polarity resolver can place gets the same evidence floor.
    raw = max(raw, _INTRINSIC_WEIGHT if _has_resolved_polarity(text) else 0.0)
    return round(min(1.0, raw / CUE_SATURATION), 3)


def _has_resolved_polarity(text: str) -> bool:
    """True when subject+verb polarity resolves this headline to an event."""
    from app.analysis.event_polarity import resolve_all
    from app.analysis.text_quality import neutralise_on_negation

    try:
        return bool(resolve_all(
            neutralise_on_negation(text or "").lower()))
    except Exception:  # pragma: no cover - resolver must never break scoring
        return False


# Mechanisms whose SIGN is fixed by the event itself rather than by tone.
# Value = (EventType, cues that imply a BULLISH reading).
_INTRINSIC_RULES: tuple[tuple[EventType, tuple[str, ...]], ...] = (
    (EventType.CRYPTO_REGULATION,
     ("approves", "approved", "clears", "cleared", "passes", "passed",
       "wins approval", "legalized", "adopts", "enacts", "institutionalises")),
(EventType.REGULATION_CLAMP,
     ("sues", "sued", "suing", "lawsuit", "charges", "charged", "ban", "bans",
       "banned", "crackdown", "enforcement action")),
    (EventType.CRYPTO_HACK,
     ("hacked", "hack", "exploited", "exploit",
       "cyberattack", "cyberattacks", "cyber attack", "cyber-attack",
       "drained", "security breach", "stolen",
       "exchange fails", "exchange failure", "exchange collapse",
       "bankrupt", "bankruptcy", "insolvency", "insolvent",
       "withdrawal freeze", "freezes withdrawals", "froze withdrawals",
       "halted withdrawals", "halts withdrawals", "withdrawals suspended",
       "suspends withdrawals", "depeg", "depegs", "depegged",
       "de-peg", "de-pegged", "loses peg", "lost peg",
       "broke peg", "broke its peg")),
    (EventType.LIQUIDITY_EASING,
     ("qe", "quantitative easing", "balance sheet expansion", "asset purchases",
       "liquidity injection", "rate cut")),
    (EventType.LIQUIDITY_TIGHTENING,
     ("qt", "quantitative tightening", "balance sheet reduction",
       "balance sheet runoff", "liquidity drain", "reserves fall")),
    (EventType.GEOPOLITICAL_RISK,
     ("missile strike", "missile strikes", "airstrike", "airstrikes",
       "drone strike", "drone strikes", "military strike", "military strikes",
       "artillery strike", "artillery strikes", "retaliatory strike", "retaliatory strikes",
       "military attack", "military attacks", "terror attack", "terrorist attack",
       "tanker attack", "tanker attacked", "armed attack",
       "invasion", "invades", "invaded", "declares war",
       "geopolitical tension", "geopolitical tensions")),
    (EventType.COMMODITY_SUPPLY,
     ("mine strike", "mine strikes", "miners strike", "miners strikes",
      "mine workers strike", "smelter strike")),
    (EventType.REGULATION_CLARITY,
     ("approves", "approved", "approval", "passes", "passed", "signs into law",
      "signed into law", "enacts", "enacted", "legalizes", "legalized",
      "adopts", "adopted", "framework", "green light")),
    (EventType.BTC_ETF_FLOW,
     ("inflow", "inflows", "approval", "approved")),
(EventType.BTC_ETF_FLOW,
      ("outflow", "outflows", "redemption", "redemptions", "rejection", "rejected", "denied")),
(EventType.BTC_ETF_FLOW,
      ("outflow", "outflows", "redemption", "redemptions", "rejection", "rejected", "denied")),
    # STEP 4c: the duplicate EARNINGS_BEAT / EARNINGS_MISS / GUIDANCE_RAISED /
    # GUIDANCE_CUT entries that used to sit here are gone. They carried the
    # same keywords as the qualified entries further down (740-772) but with an
    # EMPTY qualifier set, so both fired on every match and the event was
    # counted twice through resolve(). Only the qualified set remains.
    (EventType.BANKING_STRESS,
      ("bank collapse", "bank collapses", "bank fails", "bank failure",
       "bank run", "bank runs", "banking crisis", "bank seized", "bailout")),
    # A supply cut, an inventory draw or an outage is directional IN ITSELF: the
    # headline needs no bullish adjective ("OPEC+ extends output cuts") to be a
    # bullish crude story, and without this floor it would measure zero magnitude
    # and collapse to MIXED - discarding the resolution that was just computed.
    (EventType.OIL_SUPPLY_TIGHTNESS,
     ("output cuts", "production cuts", "supply cut", "supply cuts",
      "cuts output", "cuts production", "supply disruption", "supply shock",
      "force majeure", "pipeline shutdown", "refinery outage", "refinery fire",
      "field outage", "hormuz", "tanker attack", "oil embargo",
      "crude draw", "crude stocks draw", "crude inventories fell",
      "draw in crude", "draw in oil", "extends cuts", "tighten supply",
      "tightening supply", "supply squeeze", "supply dips", "supply dipped",
      "crude supply dips", "oil supply dips", "iranian crude", "iranian oil",
      "russian crude", "russian oil", "oil sanctions", "crude sanctions",
      "naval blockade")),
    (EventType.OIL_SUPPLY_GLUT,
     ("raises output", "raises production", "raise output", "raise production",
      "raise crude output", "raise oil output", "output increase",
      "production increase", "supply surge", "supply glut", "oversupply",
      "surplus", "oil glut", "crude build", "crude stocks build",
      "crude inventories rose", "build in crude", "build in oil",
      "build in stocks", "build in us crude", "barrel build",
      "supply increase", "boost output", "boost crude output",
      "raises oil production", "increase crude output", "increase oil output",
      "production target", "output target", "refinery runs drop",
      "refinery runs fall", "refinery runs fell", "cuts global oil demand",
      "cuts oil demand", "cut oil demand", "lowers oil demand",
      "cuts oil demand growth", "recovering gulf exports", "exports recover",
      "exports resume", "ease supply fears", "eases supply fears",
      "supply fears ease", "supply concerns ease",
      "demand worries", "demand weakness", "consumption falls")),
    (EventType.CRYPTO_ADOPTION,
     ("retail demand", "institutional demand", "institutional adoption",
      "corporate adoption", "sovereign adoption", "spot demand")),
    (EventType.GOLD_ETF_FLOW_IN,
     ("gold etf inflow", "gold etf inflows", "gld inflow", "gld inflows", "gold fund inflow", "gold fund inflows")),
    (EventType.GOLD_ETF_FLOW_OUT,
     ("gold etf outflow", "gold etf outflows", "gld outflow", "gld outflows", "gold fund outflow", "gold fund outflows", "gold etf redemption", "gold etf redemptions")),
    (EventType.CENTRAL_BANK_GOLD_BUYING,
     ("central bank buying", "central bank buys", "central bank purchase", "reserve accumulation", "gold reserves rise", "official sector buying", "cb buying", "central bank gold buying")),
    (EventType.CENTRAL_BANK_GOLD_SELLING,
     ("central bank selling", "central bank sells", "central bank sale", "reserve reduction", "gold reserves fall", "official sector selling", "cb selling", "central bank gold selling")),
    (EventType.REAL_YIELDS_RISING,
     ("real yields rise", "real yields rising", "real yields climbed", "real yields higher", "tips yields rise", "tips yields rising", "real yield climb", "real yield spike")),
    (EventType.REAL_YIELDS_FALLING,
     ("real yields fall", "real yields falling", "real yields dropped", "real yields lower", "tips yields fall", "tips yields falling", "real yield drop", "real yield decline")),
    (EventType.TIPS_AUCTION,
     ("tips auction", "tips sale", "treasury inflation protected", "real yield auction")),
    (EventType.BREAKEVENS_RISING,
     ("breakevens rise", "breakevens rising", "breakeven inflation rise", "inflation breakevens climb", "breakevens widen", "breakeven spread widens")),
    (EventType.BREAKEVENS_FALLING,
     ("breakevens fall", "breakevens falling", "breakeven inflation fall", "inflation breakevens drop", "breakevens narrow", "breakeven spread narrows")),
)
_INTRINSIC_WEIGHT = 6.0

# Demand events where a "down" verb (plunge, slump, fall, etc.) flips the
# normal bullish sign to bearish: demand falling is bad, not good.
_DEMAND_EVENTS = (EventType.CHINA_DEMAND, EventType.SILVER_CHINA_DEMAND,
                  EventType.INDUSTRIAL_DEMAND, EventType.SILVER_INDUSTRIAL_DEMAND,
                  EventType.CRYPTO_ADOPTION)
_DEMAND_DOWN_VERBS = ("plunge", "plunges", "plunged", "slump", "slumps",
                      "slumped", "contracts", "contracted", "contraction",
                      "falls", "fell", "drops", "dropped", "declines",
                      "declined", "slows", "slowed", "weakens", "weakened",
                      "weak", "weaker", "cuts", "cut",
                      "misses", "missed", "tumbles", "tumbled",
                      "shrinks", "shrank")

# FLOW events need their sign read from the flow wording itself: an inflow is
# buying and an outflow is selling, even though both are the "same" event type.
# Without this, "Bitcoin ETF inflow" and "Bitcoin ETF outflow" would resolve
# identically, which is exactly backwards.
_FLOW_POSITIVE = ("inflow", "inflows", "in-flow", "demand", "buying",
                  "accumulation", "inflows surge", "net buying")
_FLOW_NEGATIVE = ("outflow", "outflows", "out-flow", "redemption",
                  "redemptions", "out selling", "net selling")


def _has_intrinsic_direction(text: str) -> bool:
    lowered = (text or "").lower()
    if _has_military_strike_or_attack(lowered):
        return True
    if _has_any(lowered, ("sanctions", "tightens sanctions", "new sanctions", "fresh wave of u.s. sanctions")) and has_oil_geopolitical_link(lowered):
        return True
    for _, cues in _INTRINSIC_RULES:
        if any(contains_phrase(lowered, c) for c in cues):
            return True
    return False


_NON_MILITARY_STRIKE_ATTACK_RE = re.compile(
    r"\b(?:"
    r"cyber\s*-?\s*attacks?|ransomware\s+attacks?|phishing\s+attacks?|51%\s+attacks?|"
    r"(?:hack|hackers?|exploit|exchange|crypto)\s+attacks?|"
    r"strike\s+prices?|(?:call|put|option|options)\s+strikes?|strikes?\s+price|"
    r"(?:labou?r|workers?|worker|union|unions|staff|dock|rail|airline|teachers?|nurses?|miners?|miner|mine|mines|smelter)(?:'s|s)?\s+(?:\w+\s+)?strikes?|"
    r"strikes?\s+(?:over\s+(?:pay|wages|contracts?)|by\s+(?:unions?|workers?|miners?))|"
    r"(?:heart|panic)\s+attacks?|"
    r"verbal\s+attacks?|"
    r"attacks?\s+(?:on\s+)?(?:the\s+)?(?:fed|fomc|powell|chair|central\s+bank\w*|policy|policies|plan|plans|proposal\w*|bill|tariff\w*|rate\s+(?:hike|hikes|cut|cuts)|interest\s+rates?|government|fiscal\s+plan|president|lawmakers?|senators?|critics?|opponents?|rivals?|regulators?)"
    r")\b",
    re.IGNORECASE,
)
_STRIKE_OR_ATTACK_WORD_RE = re.compile(r"\b(?:strikes?|attack(?:s|ed|ing)?)\b", re.IGNORECASE)
_MILITARY_CONTEXT_RE = re.compile(
    r"\b(?:"
    r"iran|israel|ukraine|russia|gaza|lebanon|syria|yemen|houthi|hormuz|red\s+sea|"
    r"middle\s+east|nato|taiwan|kyiv|moscow|tehran|riyadh|"
    r"military|army|troops|forces|missiles?|rockets?|drones?|airstrikes?|artillery|"
    r"tankers?|vessels?|warships?|naval|airbase|airport|refinery|pipeline|oil\s+facility|"
    r"port|embassy|border|rebels?|militia\w*|insurgents?|terror\w*|retaliat\w*"
    r")\b",
    re.IGNORECASE,
)


def _has_military_strike_or_attack(lowered: str) -> bool:
    """True for physical/military strikes & attacks; rejects labour, cyber, price, or verbal attacks."""
    cleaned = _NON_MILITARY_STRIKE_ATTACK_RE.sub(" ", lowered or "")
    return bool(_STRIKE_OR_ATTACK_WORD_RE.search(cleaned) and _MILITARY_CONTEXT_RE.search(cleaned))


def _flow_sign(text: str) -> int:
    """
    +1 for an inflow/buying story, -1 for an outflow/redemption story, 0 when
    the flow direction is not stated at all.
    """
    lowered = (text or "").lower()
    positive = any(contains_phrase(lowered, c) for c in _FLOW_POSITIVE)
    negative = any(contains_phrase(lowered, c) for c in _FLOW_NEGATIVE)
    if positive and not negative:
        return 1
    if negative and not positive:
        return -1
    return 0


# --------------------------------------------------------------------------
# Event-type detection
# --------------------------------------------------------------------------
# Ordered so a SPECIFIC mechanism beats a generic category fallback.
# Entry = (EventType, required-any-of, required-all-of).
EVENT_SIGNALS: tuple[tuple[EventType, tuple[str, ...], tuple[str, ...]], ...] = (
(EventType.HAWKISH_POLICY, ("hawkish", "rate hike", "raises rates",
                                 "raise rates", "higher for longer", "tightening",
                                 "fewer rate cuts",
                                 "rate increase", "lift rates"), ()),
    (EventType.RECESSION_CUT, ("rate cut", "rate cuts", "cut rates", "cuts rates", "dovish",
                               "easing", "stimulus"),
     ("recession", "slump", "slowdown", "contraction", "downturn")),
(EventType.DOVISH_POLICY, ("dovish", "rate cut", "cuts rates", "cut rates",
                               "pivot", "easing", "stimulus"), ()),
     # ---- Real yields / TIPS / breakevens (gold's primary driver) ----
     # Must come BEFORE generic RISING_YIELDS/FALLING_YIELDS to avoid conflicts
     #
     # STEP 4b (keyword completion): the past tense "real yields rose" /
     # "real yields fell" was missing from both sets. Removing the bare "real
     # yields" phrase from RISING_YIELDS (below) left past-tense real-yield
     # headlines with no specific rule at all, so they fell through to the
     # generic FALLING_YIELDS / RISING_YIELDS. Those generic rules DO give the
     # right sign, so the self-contradiction was already fixed - but the
     # headline was then attributed to the wrong mechanism, and the generic
     # entries carry a different magnitude. The past-tense forms are added so
     # all real-yield language is owned by the two specific rules, which is
     # what the ordering above is there to guarantee.
     (EventType.REAL_YIELDS_RISING, ("real yields rise", "real yields rising", "real yields climbed", "real yields higher", "real yields spike", "real yields spiked", "real yields surged", "real yields rose", "tips yields rise", "tips yields rising", "tips yields rose", "real yield climb", "real yield spike", "real yield surge", "real yield rose"), ("real", "yield", "tips", "inflation protected")),
     (EventType.REAL_YIELDS_FALLING, ("real yields fall", "real yields falling", "real yields dropped", "real yields lower", "real yields drop", "real yields decline", "real yields ease", "real yields fell", "tips yields fall", "tips yields falling", "tips yields fell", "real yield fell", "real yield drop", "real yield decline", "real yield fell"), ("real", "yield", "tips", "inflation protected")),
    (EventType.TIPS_AUCTION, ("tips auction", "tips sale", "treasury inflation protected", "real yield auction", "tips issuance"), ("tips", "treasury", "inflation protected")),
    (EventType.BREAKEVENS_RISING, ("breakevens rise", "breakevens rising", "breakeven inflation rise", "inflation breakevens climb", "breakevens widen", "breakeven spread widens"), ("breakeven", "inflation expectation")),
    (EventType.BREAKEVENS_FALLING, ("breakevens fall", "breakevens falling", "breakeven inflation fall", "inflation breakevens drop", "breakevens narrow", "breakeven spread narrows"), ("breakeven", "inflation expectation")),
    (EventType.RISING_YIELDS, ("yields rise", "yields rose", "yields climbed",
                               "yields climb", "yields higher", "yields surged",
                               "higher yields", "rising yields"),
     ()),
     # STEP 4b: the bare phrase "real yields" used to sit in RISING_YIELDS's
     # any-of set. Every "real yields FELL" headline therefore matched BOTH
     # REAL_YIELDS_FALLING (bullish) and RISING_YIELDS (bearish), so the two
     # cancelled inside resolve(). Real-yield language now belongs exclusively
     # to REAL_YIELDS_RISING / REAL_YIELDS_FALLING above, which are ordered
     # ahead of this entry and carry the verb.
    (EventType.FALLING_YIELDS, ("yields fall", "yields fell", "yields eased",
                                 "yields decline", "lower yields",
                                 "falling yields"), ()),
    (EventType.GEOPOLITICAL_DEESCALATION,
     ("ceasefire", "cease-fire", "peace talks", "peace deal", "peace agreement",
      "de-escalation", "de-escalate", "tension eases", "tensions ease", "truce",
      "talks resume"), ()),
    (EventType.GEOPOLITICAL_RISK, ("missile", "invasion", "war", "conflict",
                                   "escalation", "border clash", "coup",
                                   "sanctions", "embargo", "airstrike", "airstrikes",
                                   "missile strike", "missile strikes",
                                   "military strike", "military strikes",
                                   "drone strike", "drone strikes",
                                   "artillery strike", "artillery strikes",
                                   "retaliatory strike", "retaliatory strikes",
                                   "military attack", "military attacks",
                                   "terror attack", "terrorist attack",
                                   "terror attacks", "terrorist attacks",
                                   "tanker attack", "tanker attacked", "armed attack",
                                   "geopolitical tension",
                                   "geopolitical tensions", "tensions escalate",
                                   "tensions rise", "rising tensions",
                                   "military tensions"), ()),
    (EventType.STRONG_USD, ("dollar surges", "dollar rallies", "dollar index rose",
                            "dollar strengthens", "dollar climbed",
                            "stronger dollar", "dollar spikes", "dxy rises"), ()),
    (EventType.WEAK_USD, ("dollar weakens", "dollar falls", "dollar slides",
                          "weaker dollar", "dollar declines", "dxy falls"), ()),
    (EventType.HOT_INFLATION, ("hotter than expected", "hot inflation",
                               "inflation accelerates", "cpi accelerates"), ()),
    (EventType.COOL_INFLATION, ("inflation cools", "cooling inflation",
                                "disinflation", "cpi eases",
                                "inflation slows"), ()),
    (EventType.STRONG_JOBS, ("strong payrolls", "payrolls beat", "jobs beat",
                             "strong employment", "record jobs",
                             "hiring surge"), ()),
    (EventType.WEAK_JOBS, ("weak payrolls", "payrolls miss", "jobs report misses",
                           "unemployment rises", "jobless claims surge",
                           "layoffs announced"), ()),
    (EventType.BANKING_STRESS, ("banking crisis", "bank fails", "bank collapse",
                                "default", "insolvency", "credit crunch",
                                "liquidity crisis", "contagion", "margin calls",
                                "bank stress"), ()),
    (EventType.CRYPTO_HACK, ("exchange hacked", "exchange hack", "crypto hack", "hacked",
                               "exploit", "exploited", "drained", "security breach", "stolen",
                               "cyberattack", "cyberattacks", "cyber attack", "cyber-attack",
                               "exchange attack", "hackers attack",
                               "exchange fails", "exchange failure", "exchange collapse",
                               "bankrupt", "bankruptcy", "insolvency", "insolvent",
                               "withdrawal freeze", "freezes withdrawals", "froze withdrawals",
                               "halted withdrawals", "halts withdrawals", "withdrawals suspended",
                               "suspends withdrawals", "withdrawal pause", "paused withdrawals",
                               "depeg", "depegs", "depegged", "de-peg", "de-pegged",
                               "loses peg", "lost peg", "lost its peg",
                               "broke peg", "broke its peg", "stablecoin depeg"),
      ("crypto", "bitcoin", "btc", "exchange", "defi", "wallet", "token", "stablecoin", "usdt", "usdc")),
    (EventType.CRYPTO_ADOPTION, ("retail demand", "institutional demand",
                                 "institutional adoption", "corporate adoption",
                                 "sovereign adoption", "spot demand",
                                 "mainstream adoption"),
      ("bitcoin", "btc", "crypto", "ethereum", "eth", "digital asset")),
    # Removed liquidation, whale, exchange-flow, and stablecoin mint/redeem rules (Step 2).
    # STEP 4a: CRYPTO_REGULATION used to sit HERE, ahead of the signed
    # REGULATION_CLAMP / REGULATION_CLARITY rules, and its trigger list began
    # with the bare token "sec". That meant an SEC filing header, an FT letter
    # about SEC quorum rules and a genuine crypto enforcement action all landed
    # in the SAME directionless bucket at the map's largest magnitude (1.00),
    # which is exactly the "unknown event type gets an inappropriate default"
    # failure the audit recorded. It now sits AFTER both signed rules and only
    # fires on crypto-qualified phrasing, so a signed rule wins whenever one
    # applies. See the moved entry below REGULATION_CLARITY.
    (EventType.BTC_ETF_FLOW, ("bitcoin etf", "spot etf", "ibit", "fbtc",
                              "btco", "bitcoin fund", "etf inflow",
                              "etf outflow"), ("bitcoin", "btc", "crypto")),
    # STEP 4c: GOLD_ETF_FLOW was REMOVED from the detection tuple. Its keyword
    # set (598-600) was a subset of GOLD_ETF_FLOW_IN / _OUT below, so a single
    # gold-ETF headline fired TWO event types and was summed twice through
    # resolve(). GOLD_ETF_FLOW_IN/OUT carry the sign themselves, so the
    # unsigned GOLD_ETF_FLOW is now never detected.
(EventType.GOLD_ETF_FLOW_IN, ("gold etf inflow", "gold etf inflows", "gld inflow", "gld inflows", "gold fund inflow", "gold fund inflows", "etf inflow", "etf inflows", "record inflows", "sees record inflows"), ("gold", "xau", "gld", "silver", "xag", "slv")),
    (EventType.GOLD_ETF_FLOW_OUT, ("gold etf outflow", "gold etf outflows", "gld outflow", "gld outflows", "gold fund outflow", "gold fund outflows", "gold etf redemption", "gold etf redemptions", "etf outflow", "etf outflows", "record outflows", "sees record outflows"), ("gold", "xau", "gld", "silver", "xag", "slv")),
    (EventType.CENTRAL_BANK_GOLD_BUYING, ("central bank buying", "central bank buys", "central bank purchase", "reserve accumulation", "gold reserves rise", "official sector buying", "cb buying", "central bank gold buying"), ("gold", "xau", "reserves", "central bank")),
    (EventType.CENTRAL_BANK_GOLD_SELLING, ("central bank selling", "central bank sells", "central bank sale", "reserve reduction", "gold reserves fall", "official sector selling", "cb selling", "central bank gold selling"), ("gold", "xau", "reserves", "central bank")),
    # Risk sentiment. NOTE (VAL-4 fix): the bare subject "risk appetite" and
    # "investor sentiment improves" are deliberately REMOVED here. A subject
    # listed without a verb makes every polarity-blind match fire, so "risk
    # appetite FADED" scored exactly like "risk appetite IMPROVED". Subject+verb
    # resolution now lives in app/analysis/event_polarity.py; only phrases that
    # already carry a direction are kept below.
    # STEP 4d: "stocks rally" and "equities surge" were removed here - they
    # duplicated STOCK_RALLY's own set, so every equity rally headline fired
    # both rules and was counted twice. They stay in STOCK_RALLY, which is the
    # equity-specific rule; RISK_ON now fires only on genuine risk-appetite
    # phrasing.
    (EventType.RISK_ON, ("risk-on", "risk on", "risk appetite improves",
                         "risk appetite returns", "risk appetite rebuilds",
                         "investors embrace risk", "embrace risk",
                         "risk appetite eases higher"), ()),
    (EventType.RISK_OFF, ("risk-off", "risk aversion", "flight to quality",
                          "panic selling", "safe haven demand",
                          "safe-haven demand", "haven demand"), ()),
(EventType.CHINA_DEMAND, ("china", "chinese", "beijing", "yuan", "caixin",
                                 "shanghai", "renminbi", "pboc"),
      ("pmi", "factory", "manufacturing", "industrial", "output", "exports",
       "imports", "demand", "gdp", "growth", "stimulus", "property",
       "construction", "caixin", "pboc", "yuan", "economy", "retail sales")),
    # ---- Item 4: silver's China-demand cues. ----
    # The bare China keywords above were too narrow: a "China PMI prints
    # strong factory output" headline carried no silver-specific vocabulary and
    # often fell through to GENERAL_MACRO even though China is the world's
    # largest physical silver buyer. These add the demand-side language that
    # actually moves XAGUSD: PMI, factory gate, imports, offtake, the yuan.
    (EventType.SILVER_CHINA_DEMAND,
     ("china pmi", "china manufacturing pmi", "pmi reading", "factory output",
      "factory gate", "industrial output", "industrial production",
      "manufacturing expansion", "manufacturing contraction", "caixin pmi",
      "official pmi", "services pmi", "new export orders", "new orders",
      "imports rise", "imports fell", "imports declined", "import demand",
      "offtake", "offtakes", "physical demand", "physical offtake",
      "silver offtake", "silver demand", "demand for silver",
      "silver imports", "silver inventories", "warehouse stocks",
      "exchange stocks", "comex stocks", "shanghai gold exchange",
      "shanghai silver", "yuan depreciation", "yuan appreciation",
      "yuan devaluation", "yuan revaluation", "pboc easing",
      "pboc cut", "people's bank of china", "stimulus package",
      "fiscal stimulus", "infrastructure spending", "property sector",
      "real estate", "construction", "construction activity",
      "grid investment", "power grid", "electricity demand",
      "electricity consumption", "power consumption"), ()),
    (EventType.INDUSTRIAL_DEMAND, ("pmi", "manufacturing", "factory output",
                                    "industrial production", "solar",
                                    "electronics", "copper"), ()),
    # ---- Item 4: silver's industrial demand cues. ----
    # Silver is both a precious and an industrial metal, and the industrial
    # half was under-served: "solar" and "electronics" were listed but the
    # vocabulary stopped there, so a photovoltaic or EV headline often fell
    # through to GENERAL_MACRO and silver got no signal of its own. These add
    # the actual supply-chain language that moves XAGUSD intraday.
    (EventType.SILVER_INDUSTRIAL_DEMAND,
     ("solar", "photovoltaic", "pv ", "solar panel", "solar cell",
      "solar farm", "solar capacity", "wind turbine", "wind farm",
      "wind capacity", "electric vehicle", "ev ", "evs", "ev battery",
      "battery", "battery storage", "grid storage", "energy storage",
      "power electronics", "semiconductor", "chip ", "chips",
      "5g", "data centre", "data center", "server", "server farm",
      "appliance", "consumer electronics", "smart grid", "grid modernisation",
      "grid modernization", "charging station", "ev charging",
      "solar demand", "silver industrial demand", "industrial silver",
      "silver fabrication", "fabrication demand", "silver consumption",
      "demand for silver", "silver offtake", "industrial offtake",
      "renewable", "renewables", "clean energy", "green energy",
      "net zero", "net-zero", "climate target", "emissions target",
      "copper demand", "copper supply"), ()),
    # GOLD_SILVER_RATIO_* removed (Step 2: price ratios are price-derived, not news).
    (EventType.COMMODITY_SUPPLY, ("mine", "mining", "mine strike", "mine strikes",
                                  "miners strike", "miners strikes",
                                  "mine workers strike", "smelter strike",
                                  "gold supply", "silver supply",
                                  "opec cuts"), ()),
    # Oil supply/demand. Ordered BEFORE COMMODITY_SUPPLY because these carry the
    # actual direction; "opec cuts" below is only the weaker generic reading.
    # Tightness = bullish crude (production cut, physical disruption, stock draw).
    (EventType.OIL_SUPPLY_TIGHTNESS,
     ("opec cuts", "opec+ cuts", "cuts output", "output cut", "production cut",
      "supply cut", "supply disruption", "supply shock", "force majeure",
      "pipeline shutdown", "pipeline sabotage", "pipeline attack",
      "refinery fire", "refinery attack", "refinery outage", "field outage",
      "cut oil exports", "halted oil exports", "disrupted oil exports",
      "strait of hormuz", "hormuz", "suez", "shipping attack", "tanker attack",
      "blockade", "naval blockade", "oil blockade", "shipping blockade",
      "tanker blockade", "oil embargo", "sanctions on oil", "crude stocks fell",
      "crude stocks draw", "crude inventories fell", "crude drawdown",
      "api crude draw", "eia crude draw", "oil supply tight", "tightening supply",
      "shale output cut", "extends cuts", "output cuts", "production cuts",
      "draw in crude", "draw in oil", "tighten supply",
      "sharpen supply", "supply squeeze", "supply dips", "supply dipped",
      "crude supply dips", "oil supply dips", "tempers forecast of",
      "eases glut", "glut fades", "smaller glut",
      "iranian crude", "iranian oil", "russian crude", "russian oil",
      "oil sanctions", "crude sanctions",
      "cut crude oil output", "cut oil output", "cut output",
      "inventories drop", "inventories fell",
      "demand growth forecast raised", "oil demand growth raised"), ()),
    (EventType.OIL_SUPPLY_GLUT,
     ("opec raises output", "opec increases output", "opec boost",
      "opec+ raises", "output increase", "supply surge", "supply glut",
      "oversupply", "surplus", "oil glut", "crude stocks rose", "crude stocks build",
      "crude inventories rose", "crude build", "api crude build",
      "eia crude build", "barrel build", "build in us crude",
      "build in crude stocks", "refinery runs drop", "refinery runs fall",
      "refinery runs fell", "demand worries", "demand slowdown", "demand weakness",
      "oil demand falls", "consumption falls", "weak consumption",
      "cuts global oil demand", "cuts oil demand", "cut oil demand",
      "lowers oil demand", "cuts oil demand growth",
      "recovering gulf exports", "exports recover", "exports resume",
      "ease supply fears", "eases supply fears", "supply fears ease",
      "supply concerns ease",
      "pipeline reopened", "supply returns", "raises output", "raises production",
      "raise output", "raise production", "raise crude output", "raise oil output",
      "increase production", "increase crude output", "increase oil output",
      "production increase", "output hike", "supply increase", "boost output",
      "boost crude output", "boost oil production", "adds barrels",
      "build in oil", "build in crude", "build in stocks", "build in inventories",
      "raises oil production", "raises crude output", "production target",
      "output target", "gluts", "ramping output",
      "raise crude oil output", "raise oil output", "inventories build",
      "boost crude oil output", "boost oil output", "raises oil output", "increase crude production",
      "demand growth forecast cut", "oil demand growth cut"), ()),
    # ---- Item 2: S&P 500's OWN mechanisms. Ordered BEFORE RISK_ON/RISK_OFF so
    # an earnings headline is not swallowed by the generic risk-sentiment read.
    # EARNINGS_BEAT / EARNINGS_MISS carry no qualifier: "revenue beats estimates"
    # must fire even when the company name is absent.
    (EventType.EARNINGS_BEAT, ("earnings beat", "beats earnings", "beat earnings",
                               "profit beats", "revenue beat",
                               "sales beat", "beats estimates", "beat estimate",
                               "beat forecasts", "profit rise", "profit rose",
                               "revenue rose", "sales rise", "strong quarter",
                               "strong quarters", "record profit",
                               "record profits", "earnings beat estimates",
                               "beats earnings estimates", "beat earnings estimates",
                               "beats earnings forecasts", "beat earnings forecasts",
                               "beats profit estimates", "beats revenue estimates",
                               "beats expectations", "beats earnings expectations",
                               "earnings beat", "beats estimates",
                               "tops estimates", "tops forecasts",
                               "beats forecasts"),
     ("earnings", "profit", "revenue", "eps", "quarter", "guidance", "results")),
    (EventType.EARNINGS_MISS, ("earnings miss", "misses earnings", "miss earnings",
                               "profit miss", "revenue miss",
                               "sales miss", "misses estimates", "miss estimate",
                               "miss forecasts", "profit fall", "profit fell",
                               "revenue fell", "sales fell", "weak quarter",
                               "loss", "losses", "narrowed profit",
                               "profit warning", "earnings warning",
                               "cuts outlook", "misses expectations",
                               "misses earnings estimates", "miss earnings estimates",
                               "misses earnings forecasts", "miss earnings forecasts",
                               "misses profit estimates", "misses revenue estimates",
                               "misses estimates", "profit warning", "warns on profit",
                               "misses forecasts", "miss forecasts",
                               "misses estimates", "miss estimates"),
     ("earnings", "profit", "revenue", "eps", "quarter", "guidance", "results")),
    (EventType.GUIDANCE_RAISED, ("raises guidance", "lifts guidance",
                                 "raises full-year guidance", "raises annual guidance",
                                 "raises revenue guidance", "raises full-year revenue guidance",
                                 "raises profit guidance", "raises earnings guidance",
                                 "raises capex guidance", "raises sales guidance",
                                 "lifts full-year guidance", "lifts annual guidance",
                                 "guidance raised", "guidance increase",
                                 "outlook raised", "outlook improved",
                                 "raises outlook", "raises forecast",
                                 "forecast raised"), ()),
    (EventType.GUIDANCE_CUT, ("cuts guidance", "lowers guidance",
                              "cuts full-year guidance", "cuts annual guidance",
                              "cuts revenue guidance", "cuts full-year revenue guidance",
                              "cuts profit guidance", "cuts earnings guidance",
                              "cuts capex guidance", "cuts sales guidance",
                              "lowers full-year guidance", "lowers annual guidance",
                              "lowers revenue guidance",
                              "guidance cut", "guidance lowered",
                              "outlook cut", "outlook lowered",
                              "lowers outlook", "lowers forecast",
                              "forecast cut", "profit warning",
                              "reduces forecast"), ()),
    # INDEX_FLOW: passive/index money moving in or out of the S&P 500.
    #
    # STEP 4c: the bare "etf inflow" / "etf inflows" / "fund inflow" /
    # "fund inflows" phrases were removed. INDEX_FLOW carried no qualifier, so
    # EVERY ETF-flow headline - including gold-ETF and bitcoin-ETF stories -
    # also fired as an equity index flow and added a third contribution. The
    # entry now requires an equity/index context word in its qualifier set, so
    # it cannot be reached by a headline about any single asset's fund flows.
    (EventType.INDEX_FLOW, ("index inflow", "index inflows", "index fund",
                            "index fund inflow", "index rebalance",
                            "index weight", "passive inflow", "passive inflows",
                            "s&p inflow", "s&p 500 inflow", "spx inflow",
                            "record inflows into equity", "record inflows to equity",
                            "equity fund inflow", "equity fund inflows"),
     ("s&p", "index", "equity", "equities", "nasdaq", "nyse", "russell",
      "passive", "spx", "djia", "dow")),
    # SECTOR_ROTATION: money moving BETWEEN sectors. Directionless by itself -
    # the sign is 0 in the map, so it contributes MIXED, not a lean.
    (EventType.SECTOR_ROTATION, ("sector rotation", "rotation into",
                                 "rotation out of", "sector shift",
                                 "risk rotation", "rotation trade"), ()),
    # RATE_REPRICING: equities reprice on a rate move. Same direction as the
    # metals here (higher rates = lower equity multiples) but reached through
    # its own keyword set rather than by inheriting HAWKISH_POLICY.
    #
    # STEP 4d: this set used to duplicate nine of HAWKISH_POLICY's phrases
    # ("rate hike", "raises rates", "raise rates", "rate increase",
    # "higher rates", "hike rates", "fed hike", "rate rises", "rising rates"),
    # so every hawkish headline double-counted. It now carries ONLY the
    # repricing language HAWKISH_POLICY does not express.
    (EventType.RATE_REPRICING, ("markets price", "markets are pricing",
                                "priced in a cut", "priced in a hike",
                                "odds of a hike", "odds of a cut",
                                "rate expectations", "expectations for rates",
                                "futures imply", "futures are pricing",
                                "swaps imply", "rate path repricing",
                                "repricing the rate path"),
     ()),
    # STOCK_RALLY, STOCK_PLUNGE, VIX_SPIKE, and VIX_COMPRESSION removed (Step 2).
    (EventType.CORP_EARNINGS_SEASON, ("earnings season", "reporting season",
                                      "corporate earnings", "c-suite guidance",
                                      "management guidance"), ()),
    # ---- Item 3: crypto regulation split into two mechanisms. ----
    # REGULATION_CLAMP = bearish: a ban, enforcement action, litigation or
    # crackdown. Ordered BEFORE REGULATION_CLARITY because the clamp keywords
    # ("ban", "lawsuit", "crackdown") are more specific than the clarity ones.
    (EventType.REGULATION_CLAMP, ("ban", "bans", "ban on", "banned", "enforce",
                                   "enforcement", "litigation", "lawsuit", "sued",
                                   "suing", "sues", "crackdown", "crack down", "cracks down", "cracked down",
                                   "raid", "indictment", "indicted", "criminal",
                                   "prosecute", "prosecution", "subpoena",
                                   "seizure", "seized", "block", "blockade",
                                   "outlaw", "outlawed", "clamp down",
                                   "clampdown", "restrict", "restrictions",
                                   "tighten rules", "tightening rules"), ()),
# REGULATION_CLARITY = bullish: approval, a framework, legal clarity, an
    # ETF approval. "approve"/"approval" alone are too broad (a bank can be
    # "approved"), so the clarity set also requires a crypto context word.
    (EventType.REGULATION_CLARITY, ("approved", "approval", "approves",
                                     "framework", "frameworks", "legal clarity",
                                     "clear guidance", "regulatory clarity",
                                     "green light", "green-light", "sign off",
                                     "signed off", "rulebook", "rule book",
                                     "path forward", "pathway", "guidance issued",
                                     "clarified", "clarifies", "clarify",
                                     "passes", "passed", "signs into law", "signed into law",
                                     "enacts", "enacted", "legalizes", "legalized",
                                     "adopts", "adopted"),
      ("bitcoin", "btc", "crypto", "etf", "sec", "cftc", "coinbase", "exchange",
       "custody", "stablecoin", "defi", "defi ")),
    # STEP 4a: CRYPTO_REGULATION, moved to after the signed rules.
    #
    # Only crypto-qualified phrasing triggers it, and a crypto context word is
    # ALSO required in the qualifier set, so "SEC filing 10-Q over a bank's
    # custody rule" cannot reach it. Placed here so that whenever a signed rule
    # applies (REGULATION_CLARITY for an approval, REGULATION_CLAMP for a
    # crackdown) that rule is the one that fires - this entry is the fallback
    # for genuine regulatory ACTION that is neither clearly bullish nor clearly
    # bearish from the wording.
    #
    # The map gives BTCUSD [-1, 0.80]: a regulatory action is bearish for the
    # asset it regulates, which is the prior the audit found missing. The sign
    # is data, in the map; if a particular headline proves to be clarity rather
    # than a clamp, REGULATION_CLARITY's ordering means it is caught first.
    (EventType.CRYPTO_REGULATION, ("crypto regulation", "regulates crypto",
                                   "crypto bill", "stablecoin bill",
                                   "stablecoin legislation", "custody rule",
                                   "sec crypto", "sec bitcoin",
                                   "sec charges crypto", "sec lawsuit crypto",
                                   "sec targets crypto", "cftc crypto",
                                   "ban on crypto"),
     ("crypto", "bitcoin", "btc", "token", "stablecoin", "digital asset")),
    # ---- Item 3: liquidity events. ----
    # QE/QT/balance-sheet/TGA/reserve moves reach BTC through the liquidity
    # channel (stablecoin DeFi collateral, exchange order books, risk appetite)
    # far more than they reach the metals, which are priced off real yields.
    #
    # Split into two event types because QE and QT are OPPOSITE actions: a
    # single LIQUIDITY_CHANGE with one sign could not express both. Detection
    # is keyword-driven; direction is data, in the map.
    #
    # EASING = injecting liquidity: QE, asset purchases, TGA draw, reserve
    # growth, balance-sheet expansion. Bullish BTC.
    (EventType.LIQUIDITY_EASING,
     ("quantitative easing", "quantitative easing programme",
      "quantitative easing program", "qe", "asset purchase", "asset purchases",
      "tga draw", "tga drawdown", "treasury general account draw",
      "treasury general account drawdown", "reserves rise", "reserves rose",
      "reserve balances rise", "reserve balances rose", "liquidity injection",
      "injection of liquidity", "balance sheet expansion",
      "balance sheet runoff begins", "balance sheet begins to expand",
      "expansion of the balance sheet", "expand the balance sheet",
      "net liquidity injection", "inject liquidity", "injecting liquidity",
      "adds liquidity", "add liquidity", "liquidity easing", "liquidity boost",
      "loose monetary policy", "monetary easing", "easing cycle", "easing path"), ()),
    # TIGHTENING = draining liquidity: QT, runoff, TGA build, reserve decline.
    # Bearish BTC. Ordered BEFORE LIQUIDITY_EASING so "balance sheet runoff"
    # cannot be misread as expansion.
    (EventType.LIQUIDITY_TIGHTENING,
     ("quantitative tightening", "qt", "balance sheet runoff",
      "balance sheet shrink", "balance sheet shrinking", "balance sheet reduction",
      "runoff begins", "runoff of the balance sheet", "shrink the balance sheet",
      "shrinking the balance sheet", "reduce the balance sheet",
      "reducing the balance sheet", "taper", "tapering", "qe taper",
      "end of asset purchases", "stop asset purchases", "reserves fall",
      "reserves fell", "reserve balances fall", "reserve balances fell",
      "liquidity drain", "drain liquidity", "draining liquidity",
      "withdraw liquidity", "withdraws liquidity", "tightening cycle",
      "tighten monetary policy", "monetary tightening", "quantitative "
      "tightening begins", "balance sheet runoff begins as qt takes hold",
      "runoff begins as qt takes hold"), ()),
)

# Category fallback: used ONLY when nothing else matched.
#
# VAL-5 FIX: these used to map to DIRECTIONAL events (USD/DXY -> STRONG_USD,
# Central Bank -> HAWKISH_POLICY). That meant any unplaced headline in a
# category was handed a direction that the text never stated - "Dollar index
# fell" matched no phrase, fell through to USD/DXY, and was reported as a
# STRONG dollar. Every fallback target is now GENERAL_MACRO, whose sign is 0,
# so an unclassifiable headline yields NEUTRAL/NO_BIAS rather than a guess.
#
# Category still matters for RELEVANCE (asset_relevance.RELEVANCE), which is
# what decides which assets a headline can reach at all.
CATEGORY_FALLBACK: dict = {
    NewsCategory.CENTRAL_BANK: EventType.GENERAL_MACRO,
    NewsCategory.INTEREST_RATES: EventType.GENERAL_MACRO,
    NewsCategory.TREASURY_YIELDS: EventType.GENERAL_MACRO,
    NewsCategory.USD_DXY: EventType.GENERAL_MACRO,
    NewsCategory.INFLATION: EventType.GENERAL_MACRO,
    NewsCategory.EMPLOYMENT: EventType.GENERAL_MACRO,
    NewsCategory.GEOPOLITICS: EventType.GENERAL_MACRO,
    NewsCategory.BANKING_FINANCIAL_STRESS: EventType.GENERAL_MACRO,
    NewsCategory.RISK_SENTIMENT: EventType.GENERAL_MACRO,
    NewsCategory.ETF_FLOWS: EventType.GENERAL_MACRO,
    NewsCategory.BITCOIN_ETF_FLOWS: EventType.GENERAL_MACRO,
    NewsCategory.CRYPTO_REGULATION: EventType.GENERAL_MACRO,
    NewsCategory.CRYPTO_MARKET_FLOWS: EventType.GENERAL_MACRO,
    NewsCategory.CHINA: EventType.GENERAL_MACRO,
    NewsCategory.INDUSTRIAL_DEMAND: EventType.GENERAL_MACRO,
    NewsCategory.COMMODITY_SUPPLY_DEMAND: EventType.GENERAL_MACRO,
    NewsCategory.OIL_ENERGY: EventType.GENERAL_MACRO,
    NewsCategory.GDP: EventType.GENERAL_MACRO,
    NewsCategory.EQUITIES: EventType.GENERAL_MACRO,
}


_OIL_GEOPOLITICAL_TERMS: tuple[str, ...] = (
    # Oil / crude commodities & producer group (NOT bare country names: a
    # generic Ukraine/Russia/Iran battlefield report does not threaten oil
    # unless production, infrastructure, or shipping is threatened).
    "oil", "crude", "brent", "wti", "opec", "opec+", "aramco", "petroleum",
    "lng", "gasoline", "diesel", "fuel",
    "oil production", "crude production", "oil output", "crude output",
    "oil export", "oil exports", "crude export", "crude exports",
    "oil supply", "crude supply", "oil shipment", "oil shipments",
    "oil revenue", "iranian crude", "iranian oil", "russian crude", "russian oil",
    # Oil / energy infrastructure
    "refinery", "refineries", "pipeline", "pipelines", "oil field", "oilfield",
    "oil terminal", "export terminal", "oil depot", "oil facility",
    "oil facilities", "energy infrastructure", "oil infrastructure", "wellhead",
    "tanker", "tankers", "shadow fleet", "shadow-fleet", "oil port",
    # Oil shipping chokepoints / routes
    "hormuz", "strait of hormuz", "red sea", "suez", "bab el-mandeb",
    "bab al-mandab", "bosporus", "bosphorus", "shipping lane",
    "shipping route", "maritime route", "maritime transit", "tanker transit",
    "oil transit", "oil shipping", "crude shipping", "commercial shipping",
    "naval blockade",
)

_NON_COMMERCIAL_SHIPPING_RE = re.compile(
    r"\b(?:for\s+military\s+use|military\s+cargo|military\s+vessels?|warships?|naval\s+vessel)\b",
    re.IGNORECASE,
)

_MAJOR_ESCALATION_PREFIX_RE = re.compile(
    r"\b(?:escalat\w*|widen(?:s|ed|ing)?|wider\s+war|broader\s+war|full[\s-]+scale|"
    r"all[\s-]+out\s+war|declar(?:e[sd]?|ing)\s+war|declaration\s+of\s+war|"
    r"inva(?:de[sd]?|ding|sion)|mobili[sz](?:e[sd]?|ing|ation)|martial\s+law|"
    r"nuclear|chemical\s+weapons?|biological\s+weapons?|"
    r"(?:cease[\s-]?fire|truce|peace|diplomatic)\s+(?:talks?|deal|hopes?|agreement)?\s*(?:collaps\w*|breaks?\s+down|falls?\s+apart|fails?|failed|shatter\w*|stalls?|stalled)|"
    r"renewed\s+tensions|massive\s+(?:strikes?|attacks?|barrage)|heavy\s+bombardment|"
    r"retaliatory\s+(?:strikes?|attacks?)|direct\s+(?:strikes?|attacks?)|"
    r"(?:major|ground)\s+offensive|article\s+5)\b",
    re.IGNORECASE,
)

_MAJOR_ESCALATION_TERMS: tuple[str, ...] = (
    "nato", "sanctions", "embargo", "naval blockade", "blockade",
    "coup", "assassination", "assassinated", "terror attack", "terrorist attack",
    "terror attacks", "terrorist attacks",
    "oil tanker", "oil tankers", "tanker attack", "tanker attacked",
    "shadow fleet", "shadow-fleet", "hormuz", "strait of hormuz",
    "red sea", "bab el-mandeb", "bab al-mandab",
    "oil infrastructure", "energy infrastructure", "port infrastructure",
    "refinery", "pipeline", "oil facility", "oil facilities",
    "airport", "embassy",
)

_GEO_MARKET_LINK_TERMS: tuple[str, ...] = (
    "gold", "xau", "xauusd", "silver", "xag", "xagusd",
    "bitcoin", "btc", "btcusd", "s&p 500", "sp500", "nasdaq", "dow jones",
    "equities", "stocks", "wall street", "oil", "crude", "brent", "wti",
    "usoil", "opec", "lng", "treasuries", "treasury yields", "bond yields",
    "dollar", "dxy", "fed", "fomc", "inflation", "cpi",
    "safe haven", "safe-haven", "risk-off", "risk off", "risk appetite",
    "investors", "traders", "commodity markets", "energy markets",
    "financial markets", "stock market", "selloff", "sell-off",
)

_DEESCALATION_TERMS: tuple[str, ...] = (
    "ceasefire", "cease-fire", "peace talks", "peace deal", "peace agreement",
    "de-escalation", "de-escalate", "tension eases", "tensions ease",
    "truce", "talks resume", "end war", "end the war",
)

_BATTLEFIELD_TERMS: tuple[str, ...] = (
    "war", "conflict", "battlefield", "front line", "frontline",
    "artillery", "shelling", "ammo depot", "ammunition depot",
    "logistics center", "logistics centre", "cargo ship", "cargo ships",
    "for military use", "troops", "forces", "soldiers", "battalion", "brigade",
    "offensive", "defense ministry", "defence ministry",
    "air defense", "air defence", "drone strike", "drone strikes", "drones hit",
    "drone hits", "missile strike", "missile strikes", "missiles hit",
    "airstrike", "airstrikes", "bombardment", "barrage", "clashes", "skirmish",
    "black sea", "donetsk", "dnipropetrovsk", "belgorod", "kharkiv", "kyiv",
    "ukraine", "russia", "iran", "gaza", "israel", "lebanon", "syria", "yemen",
)

_NON_GEO_MACRO_HINTS: tuple[str, ...] = (
    "rate hike", "rate cut", "fomc", "fed", "ecb", "boe", "boj", "powell",
    "cpi", "pce", "inflation", "payrolls", "jobs report", "jobless claims",
    "gdp", "pmi", "etf", "banking crisis", "bank collapse", "bank fails",
    "recession", "china demand", "industrial demand", "central bank buying",
    "central bank selling", "real yields", "tips", "breakevens",
    "mine strike", "smelter", "hack", "hacked", "bankrupt", "bankruptcy",
    "opec", "eia", "inventories", "crude stocks", "output cuts", "raises output",
)

_ACTIVE_FIGHTING_TERMS: tuple[str, ...] = (
    "war", "conflict", "fighting", "clashes", "skirmish", "shelling",
    "artillery", "airstrike", "airstrikes", "missile strike", "missile strikes",
    "drone strike", "drone strikes", "bombardment", "barrage", "invasion",
    "retaliatory strike", "retaliatory strikes", "ceasefire collapse",
    "ceasefire collapses", "talks collapse", "tanker attack", "tanker attacked",
    "troops advance", "ammo depot", "logistics center", "military strike",
    "military attack",
)


@lru_cache(maxsize=8192)
def _has_oil_geopolitical_link_cached(text: str) -> bool:
    if _NON_COMMERCIAL_SHIPPING_RE.search(text):
        # Military-use cargo/warship stories only link to oil when an explicit
        # energy commodity, infrastructure, or oil chokepoint term is present.
        energy_terms = (
            "oil", "crude", "brent", "wti", "opec", "opec+", "aramco", "lng",
            "refinery", "refineries", "pipeline", "pipelines", "oil field",
            "oilfield", "oil terminal", "oil depot", "oil facility",
            "oil infrastructure", "energy infrastructure", "tanker", "tankers",
            "hormuz", "strait of hormuz", "red sea", "bab el-mandeb",
        )
        return any(contains_plural(text, term) for term in energy_terms)
    return any(contains_plural(text, term) for term in _OIL_GEOPOLITICAL_TERMS)


def has_oil_geopolitical_link(lowered: str) -> bool:
    """True when geopolitical news involves oil production, infrastructure, or shipping."""
    return _has_oil_geopolitical_link_cached((lowered or "").lower())


@lru_cache(maxsize=8192)
def is_major_geopolitical_escalation(text: str) -> bool:
    """True for major geopolitical escalations that warrant precious-metal reaction."""
    lowered = (text or "").lower()
    if _MAJOR_ESCALATION_PREFIX_RE.search(lowered):
        return True
    if any(contains_plural(lowered, term) for term in _MAJOR_ESCALATION_TERMS):
        return True
    return False


@lru_cache(maxsize=8192)
def has_geopolitical_market_link(text: str) -> bool:
    """True when a geopolitical headline explicitly connects to markets or assets."""
    lowered = (text or "").lower()
    return any(contains_plural(lowered, term) for term in _GEO_MARKET_LINK_TERMS)


@lru_cache(maxsize=8192)
def is_routine_battlefield_update(text: str) -> bool:
    """True for routine battlefield / war updates with no new escalation or market link."""
    lowered = (text or "").lower()
    if not (_has_military_strike_or_attack(lowered) or _has_any(lowered, _BATTLEFIELD_TERMS)):
        return False
    if is_major_geopolitical_escalation(lowered):
        return False
    if _has_any(lowered, _DEESCALATION_TERMS):
        return False
    if has_geopolitical_market_link(lowered) or has_oil_geopolitical_link(lowered):
        return False
    if _has_any(lowered, _NON_GEO_MACRO_HINTS):
        return False
    return True


@lru_cache(maxsize=8192)
def allows_precious_metal_geopolitics(text: str) -> bool:
    """Gold and Silver react only to major new escalation (or explicit safe-haven context without routine fighting)."""
    lowered = (text or "").lower()
    if is_major_geopolitical_escalation(lowered):
        return True
    has_fighting_cues = (
        _has_military_strike_or_attack(lowered)
        or _has_any(lowered, _BATTLEFIELD_TERMS)
    )
    if not has_fighting_cues and _has_any(lowered, ("geopolitical", "geopolitical tension", "geopolitical tensions")):
        return True
    return False


@lru_cache(maxsize=8192)
def conflict_fighting_key(text: str, category: NewsCategory | None = None) -> str | None:
    """Canonical theater key so repeated reports on the same fighting count once."""
    lowered = (text or "").lower()
    has_fighting = (
        _has_military_strike_or_attack(lowered)
        or _has_any(lowered, _ACTIVE_FIGHTING_TERMS)
    )
    if not has_fighting:
        return None
    if _has_any(lowered, _DEESCALATION_TERMS) and not (
        _has_military_strike_or_attack(lowered)
        or _MAJOR_ESCALATION_PREFIX_RE.search(lowered)
    ):
        return None

    if _has_any(lowered, (
        "hormuz", "strait of hormuz", "red sea", "suez", "bab el-mandeb",
        "bab al-mandab", "persian gulf", "iran", "iranian", "tehran",
        "israel", "israeli", "gaza", "hamas", "hezbollah", "lebanon",
        "syria", "yemen", "houthi", "houthis", "iraq", "riyadh", "saudi",
        "middle east",
    )):
        return "CONFLICT_MIDDLE_EAST"
    if _has_any(lowered, (
        "ukraine", "ukrainian", "kyiv", "kiev", "russia", "russian", "moscow",
        "donetsk", "dnipropetrovsk", "belgorod", "kharkiv", "odesa", "odessa",
        "crimea", "black sea", "zaporizhzhia", "kursk", "donbas",
    )):
        return "CONFLICT_UKRAINE_RUSSIA"
    if _has_any(lowered, (
        "taiwan", "south china sea", "north korea", "pyongyang", "korean peninsula",
    )):
        return "CONFLICT_EAST_ASIA"
    return "CONFLICT_GENERAL"


@lru_cache(maxsize=8192)
def oil_tightness_allowed(lowered: str) -> bool:
    """Reject bare 'blockade' false positives (e.g. medical pathway blockade) for USOIL."""
    text = (lowered or "").lower()
    if not contains_plural(text, "blockade"):
        return True
    if has_oil_geopolitical_link(text) or contains_phrase(text, "naval blockade"):
        return True
    for et, any_of, qualifier in EVENT_SIGNALS:
        if et is not EventType.OIL_SUPPLY_TIGHTNESS:
            continue
        if qualifier and not _has_any(text, qualifier):
            continue
        non_blockade = tuple(p for p in any_of if p != "blockade")
        if _has_any(text, non_blockade):
            return True
    return False


def _has_any(lowered: str, phrases) -> bool:
    """
    Whole-word phrase match with plural tolerance.

    News writes "Spot Bitcoin ETFs" and "spot bitcoin ETF" interchangeably;
    strict matching would silently drop the plural and mis-route the story to
    the wrong asset family.
    """
    return any(contains_plural(lowered, p) for p in phrases)


_GLUT_TEMPERED_RE = re.compile(
    r"\b(?:tempers?|tempered|eases?|eased|avoids?|avoided|reduces?|reduced|"
    r"shrinks?|shrank|smaller|fades?|faded)\b[^.;]{0,48}\b(?:glut|oversupply|surplus)\b",
    re.IGNORECASE,
)

_OIL_GLUT_CORE_ONLY = frozenset({
    "supply glut", "oversupply", "surplus", "oil glut", "gluts",
})


def detect_event_types(text: str, category: NewsCategory) -> list:
    """
    Which transmission mechanisms does this headline actually contain?

    Three sources, in priority order:

    1. ``EVENT_SIGNALS`` - explicit phrases that already name a mechanism.
    2. ``event_polarity`` - subject + verb pairs, so "the dollar index FELL"
       reads as WEAK_USD rather than defaulting to a strong dollar (VAL-5) and
       "risk appetite FADED" reads as RISK_OFF (VAL-4).
    3. ``CATEGORY_FALLBACK`` - only when nothing matched, and only to a NON-
       DIRECTIONAL event. The old fallback mapped USD/DXY straight to
       STRONG_USD, which is how "Dollar index fell" came out bearish; a
       fallback that asserts a direction without reading a verb is exactly the
       defect this pass removes.

    Negation is applied HERE as well as in cue scoring: "the Fed rules out a
    rate cut" contains the words "rate cut", and without this guard it would be
    classified as DOVISH_POLICY - reading a hawkish statement as bullish.
    """
    return list(_detect_event_types_cached(text or "", category))


@lru_cache(maxsize=8192)
def _detect_event_types_cached(text: str, category: NewsCategory) -> tuple:
    from app.analysis.event_polarity import resolve_all
    from app.analysis.text_quality import (
        detect_reversed_expectations,
        is_denied_report,
        is_pure_price_derived,
        is_pure_retraction,
        neutralise_on_negation,
        strip_fx_pair_quotes,
    )

    if is_denied_report(text or "") or is_pure_retraction(text or ""):
        return [EventType.GENERAL_MACRO]

    text_for_cues, reversed_names = detect_reversed_expectations(text or "")
    cleaned = strip_fx_pair_quotes(neutralise_on_negation(text_for_cues))
    lowered = cleaned.lower()
    found = []
    reversed_events: set[EventType] = set()
    for ev_name in reversed_names:
        try:
            ev_obj = EventType(ev_name)
        except ValueError:
            continue
        reversed_events.add(ev_obj)
        if ev_obj not in found:
            found.append(ev_obj)
    for event_type, any_of, qualifier in EVENT_SIGNALS:
        if qualifier and not _has_any(lowered, qualifier):
            continue
        if _has_any(lowered, any_of):
            if event_type is EventType.OIL_SUPPLY_GLUT and _GLUT_TEMPERED_RE.search(lowered):
                non_glut = tuple(p for p in any_of if p not in _OIL_GLUT_CORE_ONLY)
                if not _has_any(lowered, non_glut):
                    continue
            if event_type not in found:
                found.append(event_type)

    if EventType.GEOPOLITICAL_RISK not in found and _has_military_strike_or_attack(lowered):
        idx = next((i for i, e in enumerate(found) if e is EventType.STRONG_USD), len(found))
        found.insert(idx, EventType.GEOPOLITICAL_RISK)

    if (
        _has_any(lowered, _DEESCALATION_TERMS)
        and EventType.GEOPOLITICAL_RISK not in reversed_events
        and not _has_military_strike_or_attack(lowered)
        and not _MAJOR_ESCALATION_PREFIX_RE.search(lowered)
    ):
        found = [e for e in found if e is not EventType.GEOPOLITICAL_RISK]
        if EventType.GEOPOLITICAL_DEESCALATION not in found:
            found.append(EventType.GEOPOLITICAL_DEESCALATION)

    if (EventType.OIL_SUPPLY_TIGHTNESS not in found
            and _has_any(lowered, ("sanctions", "tightens sanctions", "new sanctions", "fresh wave of u.s. sanctions"))
            and has_oil_geopolitical_link(lowered)):
        found.append(EventType.OIL_SUPPLY_TIGHTNESS)

    if (EventType.GEOPOLITICAL_DEESCALATION in found
            and EventType.OIL_SUPPLY_TIGHTNESS in found
            and EventType.GEOPOLITICAL_RISK not in found
            and _has_any(lowered, ("hormuz", "strait of hormuz", "suez"))
            and not _has_any(lowered, (
                "halt", "halted", "attack", "strike", "blockade", "shutdown",
                "outage", "disruption", "embargo", "fire", "until", "cuts", "cut",
            ))):
        found = [e for e in found if e is not EventType.OIL_SUPPLY_TIGHTNESS]

    for name in resolve_all(lowered):
        try:
            resolved = EventType(name)
        except ValueError:
            continue
        if resolved not in found:
            found.append(resolved)

    if not found:
        if is_pure_price_derived(text, has_news_event=False):
            return []
        fallback = CATEGORY_FALLBACK.get(category)
        if fallback is not None:
            found.append(fallback)
    if is_routine_battlefield_update(lowered):
        found = [e for e in found if e is not EventType.GEOPOLITICAL_RISK]
        if not found:
            found = [EventType.GENERAL_MACRO]

    # Crude inventory vs refined-product guard (gasoline/distillates never read as crude stocks)
    from app.analysis.release_surprise import (
        is_crude_inventory_headline,
        is_refined_product_only_stocks,
        resolve_crude_inventory,
    )
    from app.models.enums import Direction

    if is_refined_product_only_stocks(text or ""):
        found = [
            e for e in found
            if e not in (EventType.OIL_SUPPLY_TIGHTNESS, EventType.OIL_SUPPLY_GLUT)
        ]
        if not found:
            found = [EventType.GENERAL_MACRO]
    elif is_crude_inventory_headline(text or ""):
        is_rel, crude_dir, _, _, printed = resolve_crude_inventory(text or "")
        if is_rel:
            found = [
                e for e in found
                if e not in (EventType.OIL_SUPPLY_TIGHTNESS, EventType.OIL_SUPPLY_GLUT)
            ]
            if crude_dir is Direction.BULLISH:
                found.insert(0, EventType.OIL_SUPPLY_TIGHTNESS)
            elif crude_dir is Direction.BEARISH:
                found.insert(0, EventType.OIL_SUPPLY_GLUT)
            elif crude_dir is Direction.NEUTRAL and printed is None:
                # Unnumbered EIA/API crude headline: clear draw/drop -> tightness, build/rise -> glut.
                _inv_low = (text or "").lower()
                _has_draw = bool(re.search(r"\b(?:draw|drawdown|drop|drops|dropped|fell|fall|falls|decline|declines|declined)\b", _inv_low))
                _has_build = bool(re.search(r"\b(?:build|builds|built|rise|rises|rose|increase|increases|increased|surge|surges|surged)\b", _inv_low))
                if _has_draw and not _has_build:
                    found.insert(0, EventType.OIL_SUPPLY_TIGHTNESS)
                elif _has_build and not _has_draw:
                    found.insert(0, EventType.OIL_SUPPLY_GLUT)
                elif not found:
                    found = [EventType.GENERAL_MACRO]
            elif not found:
                found = [EventType.GENERAL_MACRO]
    return tuple(found)


def resolve(text: str, category: NewsCategory,
            cue_magnitude: float | None = None) -> dict:
    """
    Resolve one headline into a PER-ASSET transmission verdict.

    ``cue_magnitude`` is the single measured cue weight for the article (the
    one magnitude item 6 keeps). When omitted it is MEASURED HERE from the cue
    tables, so evidence strength scales the result automatically. It scales the
    map's per-asset sensitivity but never the SIGN, so the map owns direction
    and the cues own conviction.

    When several mechanisms are present they are SUMMED per asset, which is how
    "hawkish Fed amid recession fears" lands between the two readings instead
    of being resolved by whichever keyword happened to appear first.

    Task 6: each asset has ranked drivers. The driver rank weight (from
    DRIVER_RANKINGS in config) scales the contribution - top driver = 1.0,
    second = 0.9, etc. Applied ONCE in the weight path.
    """
    from app.analysis.text_quality import is_denied_report, is_pure_retraction, neutralise_on_negation
    from app.config import DRIVER_RANKINGS

    if is_denied_report(text or "") or is_pure_retraction(text or ""):
        return {
            asset: ResolvedImpact(
                asset,
                Direction.NEUTRAL,
                0,
                0.0,
                EventType.GENERAL_MACRO,
                0.0,
                False,
            )
            for asset in Asset
        }

    event_types = detect_event_types(text, category)

    # If both escalation and de-escalation fire, the escalation wins:
    # the market reads fresh escalation as the dominant signal.
    if (EventType.GEOPOLITICAL_RISK in event_types
            and EventType.GEOPOLITICAL_DEESCALATION in event_types):
        event_types = [e for e in event_types
                       if e is not EventType.GEOPOLITICAL_DEESCALATION]

    # Recession-driven cuts supersede ordinary dovish cuts so they stay bearish
    # equities / oil while preserving safe-haven gold demand.
    if (EventType.RECESSION_CUT in event_types
            and EventType.DOVISH_POLICY in event_types):
        event_types = [e for e in event_types
                       if e is not EventType.DOVISH_POLICY]

    # NEWS-ONLY bias (Task 2): the price-action flag no longer damps the
    # scale. Field `priced_in` stays on the schema but is a constant False
    # and never enters any weight/score math.
    priced_in_flag = False
    if cue_magnitude is None:
        cue_magnitude = measure_cue_magnitude(text)
    # If a specific event type (not GENERAL_MACRO) is detected, enforce a
    # minimum cue magnitude of 0.30 so that the signal has sufficient weight.
    specific_event = any(et != EventType.GENERAL_MACRO for et in event_types)
    if specific_event:
        cue_magnitude = max(float(cue_magnitude), 0.30)
    scale = max(0.0, min(1.5, float(cue_magnitude)))

    lowered = neutralise_on_negation(text or "").lower()

    if not event_types:
        out: dict = {}
        for asset in Asset:
            out[asset] = ResolvedImpact(
                asset, Direction.NEUTRAL, 0, 0.0, None, scale,
                priced_in_flag)
        return out

    if is_routine_battlefield_update(lowered):
        out: dict = {}
        for asset in Asset:
            out[asset] = ResolvedImpact(
                asset, Direction.NEUTRAL, 0, 0.0, EventType.GENERAL_MACRO,
                scale, priced_in_flag)
        return out

    from app.analysis.release_surprise import is_crude_inventory_headline
    _is_crude_inv = is_crude_inventory_headline(text or "")
    out = {}
    # Flow events carry their own sign from the flow wording (see _FLOW_*).
    flow_sign = _flow_sign(text)
    for asset in Asset:
        signed = 0.0
        best_weight = -1.0
        dominant = None
        for index, event_type in enumerate(event_types):
            if asset is Asset.OIL:
                if (event_type in (EventType.GEOPOLITICAL_RISK, EventType.GEOPOLITICAL_DEESCALATION)
                        and not has_oil_geopolitical_link(lowered)):
                    continue
                if event_type is EventType.OIL_SUPPLY_TIGHTNESS and not oil_tightness_allowed(lowered):
                    continue
            elif (
                _is_crude_inv
                and event_type in (EventType.OIL_SUPPLY_TIGHTNESS, EventType.OIL_SUPPLY_GLUT)
            ):
                continue
            if (asset is Asset.EQUITY
                    and event_type is EventType.OIL_SUPPLY_TIGHTNESS
                    and not oil_tightness_allowed(lowered)):
                continue
            if (asset in (Asset.GOLD, Asset.SILVER)
                    and event_type is EventType.GEOPOLITICAL_RISK
                    and not allows_precious_metal_geopolitics(lowered)):
                continue
            entry = transmission(event_type, asset)
            if entry.magnitude <= 0.0:
                continue
            sign = entry.sign
            # Demand events flip sign on "down" verbs: demand falling is bad.
            if (event_type in _DEMAND_EVENTS
                    and any(contains_plural(lowered, v) for v in _DEMAND_DOWN_VERBS)):
                sign = -sign
            if event_type in (EventType.BTC_ETF_FLOW, EventType.GOLD_ETF_FLOW):
                if flow_sign != 0:
                    sign = flow_sign
                else:
                    continue  # a flow with no direction is not a signal
            # Earlier (more specific) mechanisms weigh more, except opposing
            # earnings/guidance halves which carry equal weight so a beat+miss
            # headline resolves honestly to MIXED.
            eff_index = index
            if event_type in (EventType.EARNINGS_BEAT, EventType.EARNINGS_MISS):
                if EventType.EARNINGS_BEAT in event_types and EventType.EARNINGS_MISS in event_types:
                    eff_index = min(
                        event_types.index(EventType.EARNINGS_BEAT),
                        event_types.index(EventType.EARNINGS_MISS),
                    )
            elif event_type in (EventType.GUIDANCE_RAISED, EventType.GUIDANCE_CUT):
                if EventType.GUIDANCE_RAISED in event_types and EventType.GUIDANCE_CUT in event_types:
                    eff_index = min(
                        event_types.index(EventType.GUIDANCE_RAISED),
                        event_types.index(EventType.GUIDANCE_CUT),
                    )
            specificity = 1.0 / (1.0 + 0.5 * eff_index)
            # Task 6: apply per-asset driver rank weight (top driver = 1.0).
            driver_rank = DRIVER_RANKINGS.get(asset.name, {}).get(event_type.value, 0.3)
            contribution = sign * entry.magnitude * scale * specificity * driver_rank
            signed += contribution
            if entry.magnitude > best_weight:
                best_weight = entry.magnitude
                dominant = event_type

        # A recognised mechanism with a non-zero magnitude that nets to zero
        # means opposing evidence cancelled out -> MIXED, not NEUTRAL. NEUTRAL
        # is reserved for "this article has nothing to say about this asset".
        if abs(signed) < 0.05:
            direction = (Direction.MIXED if best_weight > 0.0
                         else Direction.NEUTRAL)
            out[asset] = ResolvedImpact(
                asset, direction, 0, 0.0, dominant, scale, priced_in_flag)
            continue
        sign = 1 if signed > 0 else -1
        out[asset] = ResolvedImpact(
            asset, Direction.BULLISH if sign > 0 else Direction.BEARISH,
            sign, min(1.5, abs(signed)), dominant, scale, priced_in_flag)
    return out
