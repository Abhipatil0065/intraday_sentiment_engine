"""
EVENT DEDUPLICATION (section 16).

Many publishers cover one story with several headlines. Those must collapse
into a SINGLE event so the same macro impulse is not counted three times
and triple-counted in the sentiment aggregate.

Method: token-set Jaccard similarity on normalised title tokens, restricted
to articles inside a rolling time window. No external service required.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import lru_cache

from app.config import settings
from app.logging_conf import get_logger

log = get_logger(__name__)

_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "for", "to", "of", "in", "on", "at", "by",
    "with", "from", "as", "is", "are", "was", "were", "be", "been", "it", "its",
    "this", "that", "these", "those", "will", "would", "could", "should", "has",
    "have", "had", "not", "than", "then", "so", "if", "up", "down", "out",
    "says", "say", "said", "new", "after", "over", "into", "more", "most", "other",
    "amid", "about", "may", "his", "her", "their", "our", "us", "he", "she", "they",
}

# Numbers are stripped: "CPI 3.2%" and "CPI 3.4%" are the same event.
_NUM_RE = re.compile(r"\d+(?:[.,]\d+)?%?")
_PUNCT_RE = re.compile(r"[^\w\s]")
_WORD_RE = re.compile(r"[a-z0-9]+")

_MACRO_BASE_SERIES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("cpi", re.compile(r"\bcpi\b|consumer prices?", re.IGNORECASE)),
    ("ppi", re.compile(r"\bppi\b|producer prices?", re.IGNORECASE)),
    ("pce", re.compile(r"\bpce\b", re.IGNORECASE)),
    ("gdp", re.compile(r"\bgdp\b|gross domestic product", re.IGNORECASE)),
    ("nfp", re.compile(r"\b(?:nonfarm|non-farm|nfp)\b|\bpayrolls?\b", re.IGNORECASE)),
)
_RELEASE_SERIES_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("crude_eia", re.compile(r"\beia\b.*\bcrude\b|\bcrude\b.*\beia\b", re.IGNORECASE)),
    ("crude_api", re.compile(r"\bapi\b.*\bcrude\b|\bcrude\b.*\bapi\b", re.IGNORECASE)),
    ("crude_stocks", re.compile(r"\bcrude(?:\s+oil)?\s+(?:inventor(?:y|ies)|stocks?)\b", re.IGNORECASE)),
    ("gasoline_inv", re.compile(r"\bgasoline\s+(?:inventor(?:y|ies)|stocks?)\b", re.IGNORECASE)),
    ("distillate_inv", re.compile(r"\bdistillates?\s+(?:inventor(?:y|ies)|stocks?)\b", re.IGNORECASE)),
    ("tankan", re.compile(r"\btankan\b", re.IGNORECASE)),
    ("cpi", re.compile(r"\bcpi\b|consumer prices?", re.IGNORECASE)),
    ("ppi", re.compile(r"\bppi\b|producer prices?", re.IGNORECASE)),
    ("pce", re.compile(r"\bpce\b", re.IGNORECASE)),
    ("gdp", re.compile(r"\bgdp\b|gross domestic product", re.IGNORECASE)),
    ("nfp", re.compile(r"\b(?:nonfarm|non-farm|nfp)\b|\bpayrolls?\b", re.IGNORECASE)),
    ("unemployment", re.compile(r"\bunemployment(?:\s+rate)?\b|\b(?:initial\s+|continuing\s+)?jobless\s+claims?\b", re.IGNORECASE)),
    ("retail_sales", re.compile(r"\bretail\s+sales\b", re.IGNORECASE)),
    ("industrial_production", re.compile(r"\bindustrial\s+production\b", re.IGNORECASE)),
    ("pmi", re.compile(r"\bpmi\b|purchasing\s+managers", re.IGNORECASE)),
    ("ism", re.compile(r"\bism\b", re.IGNORECASE)),
    ("housing", re.compile(r"\bhousing\s+starts\b|\bbuilding\s+permits\b|\b(?:existing|new)\s+home\s+sales\b", re.IGNORECASE)),
    ("trade_balance", re.compile(r"\btrade\s+(?:balance|deficit|surplus)\b", re.IGNORECASE)),
    ("durable_goods", re.compile(r"\bdurable\s+goods\b", re.IGNORECASE)),
    ("factory_orders", re.compile(r"\bfactory\s+orders\b", re.IGNORECASE)),
    ("capacity_utilization", re.compile(r"\bcapacity\s+utilization\b", re.IGNORECASE)),
    ("consumer_confidence", re.compile(r"\bconsumer\s+(?:confidence|sentiment)\b", re.IGNORECASE)),
    ("rate_decision", re.compile(r"\b(?:rate\s+decision|policy\s+rate)\b", re.IGNORECASE)),
)
_CADENCE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("mom", re.compile(r"\b(?:mom|m/m|monthly|month-on-month|month over month)\b", re.IGNORECASE)),
    ("yoy", re.compile(r"\b(?:yoy|y/y|annual|year-on-year|year over year)\b", re.IGNORECASE)),
    ("qoq", re.compile(r"\b(?:qoq|q/q|quarterly|quarter-on-quarter|quarter over quarter)\b", re.IGNORECASE)),
)
_COUNTRY_TAGS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("US", re.compile(r"(?<!\w)(?:u\.s\.a?|us|united states|american|bls|eia|bea|ism)(?!\w)", re.IGNORECASE)),
    ("UK", re.compile(r"(?<!\w)(?:u\.k\.|uk|united kingdom|britain|british|ons|boe)(?!\w)", re.IGNORECASE)),
    ("EU", re.compile(r"(?<!\w)(?:eurozone|euro area|euro-area|eu|ecb|eurostat)(?!\w)", re.IGNORECASE)),
    ("DE", re.compile(r"(?<!\w)(?:germany|german|bundesbank)(?!\w)", re.IGNORECASE)),
    ("FR", re.compile(r"(?<!\w)(?:france|french)(?!\w)", re.IGNORECASE)),
    ("IT", re.compile(r"(?<!\w)(?:italy|italian)(?!\w)", re.IGNORECASE)),
    ("ES", re.compile(r"(?<!\w)(?:spain|spanish)(?!\w)", re.IGNORECASE)),
    ("JP", re.compile(r"(?<!\w)(?:japan|japanese|tokyo|boj)(?!\w)", re.IGNORECASE)),
    ("CN", re.compile(r"(?<!\w)(?:china|chinese|beijing|caixin|pboc)(?!\w)", re.IGNORECASE)),
    ("CA", re.compile(r"(?<!\w)(?:canada|canadian|boc)(?!\w)", re.IGNORECASE)),
    ("AU", re.compile(r"(?<!\w)(?:australia|australian|rba)(?!\w)", re.IGNORECASE)),
    ("NZ", re.compile(r"(?<!\w)(?:new zealand|nz|rbnz)(?!\w)", re.IGNORECASE)),
    ("CH", re.compile(r"(?<!\w)(?:switzerland|swiss|snb)(?!\w)", re.IGNORECASE)),
    ("IN", re.compile(r"(?<!\w)(?:india|indian|rbi)(?!\w)", re.IGNORECASE)),
    ("KR", re.compile(r"(?<!\w)(?:south korea|korea|korean|bok)(?!\w)", re.IGNORECASE)),
)
_MONTH_MAP: dict[str, str] = {
    "jan": "jan", "january": "jan",
    "feb": "feb", "february": "feb",
    "mar": "mar", "march": "mar",
    "apr": "apr", "april": "apr",
    "jun": "jun", "june": "jun",
    "jul": "jul", "july": "jul",
    "aug": "aug", "august": "aug",
    "sep": "sep", "sept": "sep", "september": "sep",
    "oct": "oct", "october": "oct",
    "nov": "nov", "november": "nov",
    "dec": "dec", "december": "dec",
}
_MONTH_RE = re.compile(
    r"\b(" + "|".join(_MONTH_MAP) + r")\b|\b(May)(?=\s+(?:\d|20\d{2}|cpi|ppi|pce|gdp|nfp|pmi|ism|retail|data|actual|payrolls))",
    re.IGNORECASE,
)
_QUARTER_RE = re.compile(r"\b(q[1-4])\b", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b(20\d{2}(?:/\d{2})?)\b")
_RELEASE_ACTUAL_RE = re.compile(
    r"\bactual\b\s*(?:[:=]|\s+(?:to|at))?\s*([+-]?\d[\d,]*(?:\.\d+)?\s*[kKmMbB%]?)",
    re.IGNORECASE,
)
_RELEASE_GEN_NUM_RE = re.compile(r"(?<![a-zA-Z])([+-]?\d[\d,]*(?:\.\d+)?\s*[kKmMbB%]?)")


@dataclass(frozen=True)
class ReleaseSignature:
    """Structured identity of a headline carrying statistical/inventory release data."""

    series: str
    subscope: str
    cadence: str | None
    country: str
    period: str
    actual: float | None
    identity_token: str


_NON_MFG_RE = re.compile(r"\bnon[-\s]?mfg\b|\bnon[-\s]?manufacturing\b")
_SERVICES_RE = re.compile(r"\bservices\b")
_COMPOSITE_RE = re.compile(r"\bcomposite\b")
_MFG_RE = re.compile(r"\b(?:mfg|manufacturing)\b")
_SUPERCORE_RE = re.compile(r"\bsupercore\b|super-core")
_CORE_RE = re.compile(r"\bcore\b|ex[-\s]*(?:food|energy)")
_CONTINUING_RE = re.compile(r"\bcontinuing\b")
_INITIAL_RE = re.compile(r"\binitial\b")
_FORECAST_SPAN_RE = re.compile(
    r"\b(?:forecast|expected|consensus|estimate|previous|prior)\b\s*[:=]?\s*[+-]?\d[\d,]*(?:\.\d+)?\s*[kKmMbB%]?",
    re.IGNORECASE,
)


def _extract_release_subscope(lowered: str) -> str:
    if _NON_MFG_RE.search(lowered):
        return "non_mfg"
    if _SERVICES_RE.search(lowered):
        return "services"
    if _COMPOSITE_RE.search(lowered):
        return "composite"
    if _MFG_RE.search(lowered):
        return "mfg"
    if _SUPERCORE_RE.search(lowered):
        return "supercore"
    if _CORE_RE.search(lowered):
        return "core"
    if _CONTINUING_RE.search(lowered):
        return "continuing"
    if _INITIAL_RE.search(lowered):
        return "initial"
    return "headline"


def _extract_release_period(title: str) -> str:
    parts: list[str] = []
    for q in _QUARTER_RE.findall(title):
        q_norm = q.lower()
        if q_norm not in parts:
            parts.append(q_norm)
    for m in _MONTH_RE.finditer(title):
        raw = m.group(1) or m.group(2)
        if raw:
            mon = "may" if raw == "May" else _MONTH_MAP.get(raw.lower(), raw.lower())
            if mon not in parts:
                parts.append(mon)
    for y in _YEAR_RE.findall(title):
        if y not in parts:
            parts.append(y)
    return "|".join(parts)


def _extract_release_actual(title: str, period_text: str) -> float | None:
    from app.analysis import release_surprise as rs
    from app.analysis.economic_impact import to_float

    printed = rs.parse(title)
    if printed is not None:
        return float(printed.actual)
    m_act = _RELEASE_ACTUAL_RE.search(title)
    if m_act:
        val = to_float(m_act.group(1))
        if val is not None:
            return float(val)
    # Fallback for wires like "US annual CPI rises 3.2% vs 3.0% expected":
    # strip period years/quarters and forecast/previous spans before reading first figure.
    cleaned = _QUARTER_RE.sub(" ", title)
    cleaned = _YEAR_RE.sub(" ", cleaned)
    cleaned = _FORECAST_SPAN_RE.sub(" ", cleaned)
    m_num = _RELEASE_GEN_NUM_RE.search(cleaned)
    if m_num:
        val = to_float(m_num.group(1))
        if val is not None:
            return float(val)
    return None


@lru_cache(maxsize=8192)
def extract_release_signature(title: str) -> ReleaseSignature | None:
    """Return structured fingerprint for headlines naming a statistical/inventory release."""
    raw = title or ""
    lowered = raw.lower()
    series = None
    for name, pat in _RELEASE_SERIES_PATTERNS:
        if pat.search(lowered):
            series = name
            break
    if series is None:
        return None
    subscope = _extract_release_subscope(lowered)
    cadence = None
    for cad, pat in _CADENCE_PATTERNS:
        if pat.search(lowered):
            cadence = cad
            break
    country = ""
    for code, pat in _COUNTRY_TAGS:
        if pat.search(lowered):
            country = code
            break
    period = _extract_release_period(raw)
    actual = _extract_release_actual(raw, period)
    if actual is None and series in ("pmi", "ism", "cpi", "ppi", "pce", "gdp", "nfp", "rate_decision", "crude_eia", "crude_api", "crude_stocks"):
        # Only attach release figure identity when numbers/period/country/subscope differentiate
        fig_tok = ""
    elif actual is None:
        return None
    else:
        fig_tok = f"{actual:.6g}"
    id_tok = f"{series}:{subscope}:{cadence or ''}:{country}:{period}:{fig_tok}"
    return ReleaseSignature(
        series=series,
        subscope=subscope,
        cadence=cadence,
        country=country,
        period=period,
        actual=actual,
        identity_token=id_tok,
    )


def release_signatures_compatible(
    a: ReleaseSignature | None,
    b: ReleaseSignature | None,
    *,
    ignore_actual: bool = False,
) -> bool:
    """True when two release signatures can refer to the same underlying release."""
    if a is None or b is None:
        return True
    if a.series != b.series:
        return False
    if a.subscope != b.subscope:
        return False
    if a.country and b.country and a.country != b.country:
        return False
    if a.cadence and b.cadence and a.cadence != b.cadence:
        return False
    if (a.cadence is None) != (b.cadence is None) and a.series in ("cpi", "ppi", "pce", "gdp", "retail_sales"):
        return False
    if a.period and b.period and a.period != b.period:
        return False
    if not ignore_actual and a.actual is not None and b.actual is not None:
        tol = 1e-6 * max(1.0, abs(a.actual), abs(b.actual))
        if abs(a.actual - b.actual) > tol:
            return False
    return True


@lru_cache(maxsize=8192)
def extract_macro_release_subseries(title: str) -> tuple[str, str, str | None, str] | None:
    """Return ``(series, scope, cadence, country)`` for named macro prints, or ``None``.

    Prevents Headline CPI, Core CPI, Supercore CPI, MoM and YoY (and distinct
    countries) from collapsing onto a single ingest event before scoring.
    """
    text = (title or "").lower()
    base = None
    for name, pat in _MACRO_BASE_SERIES:
        if pat.search(text):
            base = name
            break
    if base is None:
        return None
    if _SUPERCORE_RE.search(text):
        scope = "supercore"
    elif _CORE_RE.search(text):
        scope = "core"
    else:
        scope = "headline"
    cadence = None
    for cad, pat in _CADENCE_PATTERNS:
        if pat.search(text):
            cadence = cad
            break
    country = ""
    for code, pat in _COUNTRY_TAGS:
        if pat.search(text):
            country = code
            break
    return (base, scope, cadence, country)


def _compatible_macro_release(a: tuple[str, str, str | None, str] | None,
                              b: tuple[str, str, str | None, str] | None) -> bool:
    if a is None or b is None:
        return True
    if a[0] != b[0]:
        return False
    if a[1] != b[1]:  # headline vs core vs supercore stay separate
        return False
    if a[2] is not None and b[2] is not None and a[2] != b[2]:  # MoM vs YoY vs QoQ stay separate
        return False
    if (a[2] is None) != (b[2] is None):
        # One headline specifies MoM/YoY cadence while the other does not
        return False
    if a[3] and b[3] and a[3] != b[3]:
        return False
    return True


def normalise_tokens(title: str) -> set[str]:
    text = _NUM_RE.sub(" ", title.lower())
    text = _PUNCT_RE.sub(" ", text)
    return {w for w in _WORD_RE.findall(text) if w not in _STOPWORDS and len(w) > 2}


def similarity(a: set[str], b: set[str]) -> float:
    """Jaccard similarity in 0.0-1.0."""
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def _containment(a: set[str], b: set[str]) -> float:
    """Overlap relative to the smaller set - catches 'Fed holds rates' vs
    'Fed holds rates steady amid inflation worries' where Jaccard is diluted."""
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


@dataclass
class DedupeResult:
    event_key: str
    canonical_title: str
    is_new_event: bool
    matched_title: str | None = None
    score: float = 0.0


class EventDeduplicator:
    """
    Stateful, in-memory index of today's events.

    ``match`` returns the existing event key when a title belongs to a known
    event, otherwise a brand-new key. Only one representative headline per
    event carries weight in the sentiment aggregate.
    """

    def __init__(self, threshold: float | None = None,
                 window_hours: int | None = None) -> None:
        self.threshold = threshold if threshold is not None else settings.dedup_similarity_threshold
        self.window = timedelta(
            hours=window_hours if window_hours is not None else settings.dedup_time_window_hours
        )
        self._events: list[tuple[set[str], str, str, datetime]] = []
        # Parallel precomputed signatures & inverted indexes to avoid O(N) scans
        self._event_meta: list[tuple[
            tuple[str, str, str | None, str] | None,
            ReleaseSignature | None,
            bool,
        ]] = []
        self._by_token: dict[str, set[int]] = {}
        self._by_release_series: dict[str, set[int]] = {}

    def clear(self) -> None:
        self._events.clear()
        self._event_meta.clear()
        self._by_token.clear()
        self._by_release_series.clear()

    def clone(self) -> EventDeduplicator:
        """Return an independent shallow copy of the current index for planning."""
        dup = EventDeduplicator.__new__(EventDeduplicator)
        dup.threshold = self.threshold
        dup.window = self.window
        dup._events = list(self._events)
        dup._event_meta = list(self._event_meta)
        dup._by_token = {k: set(v) for k, v in self._by_token.items()}
        dup._by_release_series = {k: set(v) for k, v in self._by_release_series.items()}
        return dup

    def _index_entry(
        self,
        idx: int,
        tokens: set[str],
        release_sig: ReleaseSignature | None,
    ) -> None:
        for tok in tokens:
            bucket = self._by_token.get(tok)
            if bucket is None:
                self._by_token[tok] = {idx}
            else:
                bucket.add(idx)
        if release_sig is not None and release_sig.actual is not None:
            rbucket = self._by_release_series.get(release_sig.series)
            if rbucket is None:
                self._by_release_series[release_sig.series] = {idx}
            else:
                rbucket.add(idx)

    def _prune(self, now: datetime) -> None:
        if not self._events:
            return
        cutoff = now - self.window
        if not any(e[3] < cutoff for e in self._events):
            return
        kept_events: list[tuple[set[str], str, str, datetime]] = []
        kept_meta = []
        for ev, meta in zip(self._events, self._event_meta):
            if ev[3] >= cutoff:
                kept_events.append(ev)
                kept_meta.append(meta)
        self._events = kept_events
        self._event_meta = kept_meta
        self._by_token.clear()
        self._by_release_series.clear()
        for idx, (ev, meta) in enumerate(zip(self._events, self._event_meta)):
            self._index_entry(idx, ev[0], meta[1])

    def match(self, title: str, published_at: datetime,
              now: datetime | None = None) -> DedupeResult:
        """
        Find the event this title belongs to, or mint a new key.

        ``now`` is the clock the 12h prune window is measured from. STEP 9.1:
        callers SHOULD pass it - ``_ingest_article`` passes the tick's clock.
        When it is omitted it falls back to ``published_at``, which used to
        make the window drift forward with each incoming article: a newer
        duplicate kept an old event alive indefinitely, and the index never
        fully forgot yesterday's stories. The fallback is kept so the unit
        tests and any standalone caller that has no tick to offer still work,
        but it is now documented as the degenerate case rather than the default.
        """
        from app.analysis.event_clustering import is_correction_or_retraction

        if now is None:
            log.debug(
                "EventDeduplicator.match() called without `now`; falling back "
                "to published_at for the prune clock, which drifts the window")
            now = published_at
        self._prune(now)
        tokens = normalise_tokens(title)
        rel_sig = extract_macro_release_subseries(title)
        release_sig = extract_release_signature(title)
        is_corr = is_correction_or_retraction(title)

        # Only events sharing >= 1 token OR sharing a numeric release series can
        # possibly achieve score > 0 (and release_signatures_compatible requires
        # identical series when both have release_sig).
        cand_ids: set[int] = set()
        for tok in tokens:
            bucket = self._by_token.get(tok)
            if bucket:
                cand_ids.update(bucket)
        if release_sig is not None and release_sig.actual is not None:
            rbucket = self._by_release_series.get(release_sig.series)
            if rbucket:
                cand_ids.update(rbucket)

        best_key, best_title, best_score = None, None, 0.0
        for idx in cand_ids:
            ev_tokens, key, ev_title, _ts = self._events[idx]
            ev_rel_sig, ev_release_sig, ev_is_corr = self._event_meta[idx]
            # Never merge a correction/revision onto an uncorrected original report
            if is_corr != ev_is_corr:
                continue
            if not _compatible_macro_release(rel_sig, ev_rel_sig):
                continue
            if not release_signatures_compatible(release_sig, ev_release_sig):
                continue
            jac = similarity(tokens, ev_tokens)
            cont = _containment(tokens, ev_tokens)
            # Blend: containment rescues headline padding, Jaccard avoids
            # false merges from a single shared word.
            score = 0.5 * jac + 0.5 * cont
            # Identical release figure + identical release signature reported across two wires
            if (
                release_sig is not None
                and ev_release_sig is not None
                and release_sig.actual is not None
                and ev_release_sig.actual is not None
            ):
                score = max(score, 0.90)
            if score > best_score:
                best_key, best_title, best_score = key, ev_title, score

        if best_key and best_score >= self.threshold:
            log.debug("Dedup match %.2f -> %s", best_score, best_key)
            return DedupeResult(
                event_key=best_key,
                canonical_title=best_title or title,
                is_new_event=False,
                matched_title=best_title,
                score=round(best_score, 3),
            )

        rel_part = release_sig.identity_token if release_sig is not None else ""
        key_seed = (frozenset(tokens), rel_part, is_corr)
        key = f"{published_at.timestamp():.0f}-{abs(hash(key_seed)):x}"
        new_idx = len(self._events)
        self._events.append((tokens, key, title, published_at))
        self._event_meta.append((rel_sig, release_sig, is_corr))
        self._index_entry(new_idx, tokens, release_sig)
        return DedupeResult(event_key=key, canonical_title=title, is_new_event=True)

    def seed_from_titles(self, titles: Iterable[str],
                         published_at: datetime) -> None:
        """Rebuild the index from already-stored articles after a restart."""
        for t in titles:
            self.match(t, published_at, now=published_at)