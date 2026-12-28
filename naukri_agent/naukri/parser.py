"""
Text normalisation for Naukri's human-formatted fields.

Naukri renders experience as "3-6 Yrs", salary as "12-18 Lacs PA" / "₹ 8,00,000
- 12,00,000 PA" / "Not disclosed", and freshness as "Just now" / "3 days ago" /
"30+ days ago". Filters need numbers, so all parsing lives here — pure functions,
fully unit-testable, no Playwright dependency.

Design decision: parsing is intentionally forgiving and returns `None` on
failure. A `None` never rejects a job (see filters.py) because a parse miss is
our bug, not a reason to skip a good opportunity.
"""

from __future__ import annotations

import re

_NUM = r"(\d+(?:\.\d+)?)"

# Markers proving a figure is compensation. Checked as substrings against the
# lowercased salary text; without one the number is contextless (bonus,
# shares, equity %, headcount) and must fail open, never invent lakhs.
_PAY_SIGNALS = (
    "lac", "lakh", "lpa", "salary", "ctc", "compensation",
    "per annum", "p.a", "annual", "pay", "inr", "₹", "rupee", "rupees",
    "wage", "stipend", "$", "usd", "dollar",
)

# Rough USD->INR for "$ 80k"-style listings. Conservative on purpose; the
# salary gate is a floor, so a slightly stale rate only errs toward keeping.
USD_TO_INR = 83.0


def parse_experience(text: str) -> tuple[float | None, float | None]:
    """'3-6 Yrs' -> (3, 6); '5+ years' -> (5, None); 'Fresher' -> (0, 0)."""
    if not text:
        return None, None
    cleaned = text.lower().replace("yrs", "").replace("years", "").replace("year", "")
    if "fresher" in text.lower():
        return 0.0, 0.0
    span = re.search(rf"{_NUM}\s*[-–to]+\s*{_NUM}", cleaned)
    if span:
        # Identical high bands ("24-24", "12-12") are headcount/applicant
        # artifacts, not tenure — nobody writes a genuine X-X band at 10+.
        # Fail open so a junior role isn't skipped on a stray number.
        if float(span.group(1)) == float(span.group(2)) and float(span.group(1)) >= 10:
            return None, None
        return float(span.group(1)), float(span.group(2))
    plus = re.search(rf"{_NUM}\s*\+", cleaned)
    if plus:
        return float(plus.group(1)), None
    single = re.search(_NUM, cleaned)
    if single:
        # Bare singles ("25 applicants", "3 openings") are headcount, not
        # tenure: accept only when the field names a tenure unit. Ranges
        # ("3-8") and plus-bands ("5+") are self-evidently tenure in an exp
        # field. Fail open (None) — unknown never rejects downstream.
        if not re.search(r"yrs?|years?|\bexp\b|fresher", text.lower()):
            return None, None
        value = float(single.group(1))
        return value, value
    return None, None


_EXP_CONTEXT_RE = re.compile(r"experien\w*|\bexp\b|\byrs?\b|\byears?\b", re.IGNORECASE)

_FRAMEWORK_MASK_RE = re.compile(
    r"\b(?:react(?:\.js)?|angular|vue(?:\.js)?|node(?:\.js)?|python|java|jdk|dotnet|\.net|windows|ubuntu|ios|android|es|ecmascript)\s*(?:v(?:ersion)?)?\s*\d+(?:\.\d+)?(?:\+|\s*/\s*\d+)?(?![\s.+/\-–\d]*(?:to\s*\d+\s*)?(?:years?|yrs?|yoe)\b)\b",
    re.IGNORECASE,
)

_OPTIONAL_EXP_LINE_RE = re.compile(
    r"\b(?:preferred|nice\s+to\s+have|good\s+to\s+have|plus|bonus|optional|desirable)\b",
    re.IGNORECASE,
)

_MANDATORY_EXP_LINE_RE = re.compile(
    r"\b(?:mandatory|required|must\s+have|minimum|at\s+least)\b",
    re.IGNORECASE,
)

_SHIFT_MASK_RE = re.compile(r"\b24\s*/\s*7\b")

_EXP_SPAN_RE = re.compile(
    r"(?:(?:experience|exp|tenure)\s*(?:of|required|is|:)?\s*)?(\d+(?:\.\d+)?)\s*(?:-|–|to)\s*(\d+(?:\.\d+)?)\s*(?:\+)?\s*\)?\s*(?:years?|yrs?|yoe|\bexp\b)",
    re.IGNORECASE,
)

_EXP_SPAN_RE_ALT = re.compile(
    r"(?:(?:years?|yrs?|yoe)\s*(?:of)?\s*(?:experience|exp)?\s*[:\-]?|\b(?:exp|experience)\s*(?:of|required|is)?\s*[:\-]\s*)(\d+(?:\.\d+)?)\s*(?:-|–|to)\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)

_EXP_PLUS_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*\+\s*(?:years?|yrs?|yoe)\b",
    re.IGNORECASE,
)

_EXP_ABOVE_RE = re.compile(
    r"\b(?:above|over|more\s+than)\s+(\d+(?:\.\d+)?)\+?\s*(?:years?|yrs?|yoe)\b",
    re.IGNORECASE,
)

_EXP_SINGLE_RE = re.compile(
    r"(?:(?:min(?:imum)?|at\s+least|around|approx(?:imately)?)\s*)?(\d+(?:\.\d+)?)\s*(?:years?|yrs?)\s*(?:of)?\s*(?:experience|exp)?\b",
    re.IGNORECASE,
)

def extract_jd_experience(text: str) -> tuple[float | None, float | None]:
    """Strongest experience requirement stated in a full JD (pure).

    Scans ALL requirement-context lines and returns the strongest (highest
    minimum) experience requirement found so a secondary bullet like
    'Mandatory: 5 years of experience' is never shadowed by an earlier
    '2 years experience with React' line.
    (None, None) when nothing found — caller keeps card numbers.
    Framework version numbers (Angular 18+, React 18/19, Node 20) and shift
    markers (24/7) are masked without erasing tenure expressions such as
    'Python 5+ years'. Legitimate two-digit tenures (12, 13, 15 years) are
    never split into single digits.
    """
    if not text:
        return None, None
    all_matches: list[tuple[float, float | None]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or _EXP_CONTEXT_RE.search(line) is None:
            continue
        # Evaluate each clause independently so mixed lines like
        # "Minimum 2 years experience required, 5 years preferred." or
        # "Experience: 5+ years in Python, React preferred." drop ONLY the
        # preferred/optional clause rather than the whole line or keeping it.
        for clause in re.split(r"[,;]|\.\s+", line):
            clause = clause.strip()
            if not clause or _EXP_CONTEXT_RE.search(clause) is None:
                continue
            if _OPTIONAL_EXP_LINE_RE.search(clause) and not _MANDATORY_EXP_LINE_RE.search(clause):
                continue
            cleaned = _FRAMEWORK_MASK_RE.sub(" ", clause)
            cleaned = _SHIFT_MASK_RE.sub(" ", cleaned)

            line_candidates: list[tuple[int, int, int, float, float | None]] = []

            for rgx in (_EXP_SPAN_RE, _EXP_SPAN_RE_ALT):
                for m in rgx.finditer(cleaned):
                    lo, hi = float(m.group(1)), float(m.group(2))
                    if lo <= 30 and hi <= 30 and not (lo == hi and lo >= 10):
                        line_candidates.append((0, m.start(), m.end(), lo, hi))

            for m in _EXP_ABOVE_RE.finditer(cleaned):
                val = float(m.group(1))
                if val <= 30:
                    line_candidates.append((0, m.start(), m.end(), val, None))

            for m in _EXP_PLUS_RE.finditer(cleaned):
                val = float(m.group(1))
                if val <= 30:
                    line_candidates.append((1, m.start(), m.end(), val, None))

            for m in _EXP_SINGLE_RE.finditer(cleaned):
                val = float(m.group(1))
                if val <= 30:
                    line_candidates.append((2, m.start(), m.end(), val, val))

            # Keep ALL non-overlapping requirements in the clause (highest priority
            # spans first so '2-4 Yrs' suppresses the nested '4 Yrs' single match).
            if line_candidates:
                accepted_spans: list[tuple[int, int]] = []
                for _prio, start, end, lo, hi in sorted(line_candidates, key=lambda item: (item[0], item[1])):
                    if any(start < prev_end and end > prev_start for prev_start, prev_end in accepted_spans):
                        continue
                    accepted_spans.append((start, end))
                    all_matches.append((lo, hi))

    if not all_matches:
        return None, None
    all_matches.sort(key=lambda item: (item[0], 999.0 if item[1] is None else item[1]), reverse=True)
    return all_matches[0]


def parse_salary_lpa(text: str) -> tuple[float | None, float | None]:
    """
    Normalise to LPA (lakhs per annum).
    '12-18 Lacs PA'      -> (12, 18)
    '₹ 8,00,000 - 12,00,000 PA' -> (8, 12)
    '50,000 - 1,00,000 P.A. monthly' -> (6, 12)
    'Not disclosed'      -> (None, None)
    '₹500 per hour' / '500 bonus' / '6-10' -> (None, None): hourly rates and
    marker-less figures are never annual salaries — fail open (unknown never
    rejects downstream) instead of inventing lakhs.
    """
    if not text:
        return None, None
    lowered = text.lower()
    if "not disclosed" in lowered or "unpaid" in lowered:
        return None, None

    is_monthly = (
        "month" in lowered
        or "/month" in lowered
        or re.search(r"\bper\s+month\b|\bmonthly\b|\bp\.?\s*m\.?\b", lowered) is not None
    )
    # Hourly/daily/weekly/shift rates are never annual salaries: fail open
    # (None) instead of inventing lakhs — "₹500 per hour" once read as 500 LPA
    # and sailed through the salary gate.
    if re.search(
        r"\bper\s+(hour|hr|day|week|shift|task|assignment)\b"
        r"|/(hour|hr|day|week)\b"
        r"|\b(hourly|daily|weekly)\b"
        r"|\bshift\s+basis\b",
        lowered,
    ):
        return None, None
    # A bare number with no pay marker is contextless (bonus, shares, equity %,
    # headcount) — not a salary. Fail open instead of inventing lakhs.
    # ("rs" needs a word boundary: plain substring would fire on "years".)
    if not any(sig in lowered for sig in _PAY_SIGNALS) and re.search(
        r"\brs\.?\b", lowered
    ) is None:
        return None, None
    is_usd = "$" in lowered or "usd" in lowered or "dollar" in lowered
    # Strip currency symbols and Indian digit grouping.
    numeric = re.sub(r"[₹,]", "", lowered)
    values = [float(v) for v in re.findall(_NUM, numeric)]
    if not values:
        return None, None

    def to_lpa(value: float) -> float:
        if is_usd:
            value = value * USD_TO_INR
        if is_monthly:
            value = value * 12
        if value >= 100_000:  # absolute rupees
            return round(value / 100_000, 2)
        if value >= 1_000:  # e.g. "8,00,000" already divided, or thousands
            return round(value / 100_000, 2) if value > 10_000 else round(value / 1_000, 2)
        return round(value, 2)  # already in lakhs

    if "lac" in lowered or "lakh" in lowered or "lpa" in lowered:
        converted = [round(v * 12, 2) if is_monthly else round(v, 2) for v in values]
    else:
        converted = [to_lpa(v) for v in values]

    low = min(converted)
    high = max(converted)
    return low, (high if high != low else None)


def parse_posted_days(text: str) -> int | None:
    """'Just now'/'Today' -> 0, '3 days ago' -> 3, '30+ days ago' -> 30."""
    if not text:
        return None
    lowered = text.lower().strip()
    if any(token in lowered for token in ("just now", "few minutes", "today", "hour")):
        return 0
    if "yesterday" in lowered:
        return 1
    days = re.search(rf"{_NUM}\s*\+?\s*day", lowered)
    if days:
        return int(float(days.group(1)))
    weeks = re.search(rf"{_NUM}\s*\+?\s*week", lowered)
    if weeks:
        return int(float(weeks.group(1)) * 7)
    months = re.search(rf"{_NUM}\s*\+?\s*month", lowered)
    if months:
        return int(float(months.group(1)) * 30)
    return None


def parse_rating(text: str) -> float | None:
    if not text:
        return None
    match = re.search(_NUM, text)
    if not match:
        return None
    value = float(match.group(1))
    return value if 0 < value <= 5 else None


def normalise_whitespace(text: str) -> str:
    return " ".join((text or "").split())
