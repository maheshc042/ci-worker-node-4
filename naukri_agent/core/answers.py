"""
Screening-question answer resolution.

Naukri's post-apply chatbot asks free-form recruiter questions. Answering these 
correctly is the difference between a real application and a wasted one.

Design decisions
----------------
- **User Config Wins First:** The KB is evaluated before generic fallbacks. If the user
  says "No" to a question in config.yaml, it strictly overrides the affirmative fallback.
- **Three matching stages, best-match wins:** regex > substring > token set.
- **Strict mode (default):** If nothing matches confidently we return `None` and queue for human review.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher

from ..core.models import ScreeningQuestion
from ..logging_setup import get_logger

log = get_logger(__name__)

YES_TOKENS = ("yes", "yeah", "yep", "sure", "agree", "willing", "true", "available", "ok", "okay", "comfortable", "works", "acceptable", "consent")
NO_TOKENS = ("no", "nope", "never", "false")

STOPWORDS = frozenset(
    ["a", "an", "the", "and", "or", "of", "in", "on", "at", "to", "for", "with", "your", "you", "have", "has", "do", "does", "did", "are", "is", "was", "were", "be", "been", "being", "how", "many", "much", "i", "me", "my", "we", "our", "it", "its", "that", "this", "these", "those", "please", "kindly", "can", "could", "would", "will", "shall", "any", "some", "what", "which", "whom", "whose", "if", "then", "else", "about", "from", "into", "over", "under", "per", "as", "by"]
)

_EXPERIENCE_INTENT = re.compile(
    r"(how\s+(?:many|much)\s+(?:years?|yrs?|months?))"
    r"|(?:total|over\s*all|relevant|work|professional|hands[\s-]?on)\s+experi(?:ence|nce|ece|e)?\b"
    r"|(?:total|over\s*all|relevant|work|professional|hands[\s-]?on)\s+exp\b"
    r"|(?:years?|yrs?)\s+of\s+(?:experi(?:ence|nce|ece)|exp)\b"
    r"|(?:experi(?:ence|nce|ece)|exp)\s+(?:do\s+you\s+have|in|with|on|using|of|\w+ing\b)"
    r"|(?:years?|yrs?)\s+(?:in|with|of|on)\s+\w+"
    r"|\bexp\s+(?:in|with|on|of)\b"
    # Recruiter reframings (sweep 2026-09-30): tenure asked without the
    # word "experience" — still tenure when a skill is named.
    r"|how\s+long\s+(?:have\s+you\s+)?(?:worked|been\s+working)\s+(?:with|on|in|as)"
    r"|number\s+of\s+(?:years?|yrs?)"
    r"|experienc(?:e|ed)\s+(?:in|with|on)"
    r"|indicate\s+your\s+experi(?:ence|nce|ece)",
    re.IGNORECASE,
)

_TOTAL_EXPERIENCE_INTENT = re.compile(
    r"\b(?:total|over\s*all|cumulative|aggregate)\s+(?:years?\s+(?:of\s+)?|yrs?\s+(?:of\s+)?)?(?:work\s+|professional\s+|engineering\s+)?"
    r"(?:experi(?:ence|nce|ece)|exp)\b|"
    r"\b(?:how\s+many\s+years|what\s+is\s+(?:your\s+)?(?:total\s+)?years?)\s+(?:of\s+)?(?:(?:work|professional|overall|engineering)\s+)?experi(?:ence|nce|ece)(?:\s+do\s+you(?:\s+currently)?\s+have)?(?:\s+in\s+total)?(?:\s*\([^)]*\))?\s*[?.!*]*$|"
    r"\bplease\s+indicate\s+your\s+experi(?:ence|nce|ece)(?:\s+in\s+number\s+of\s+years)?\s*[?.!*]*$",
    re.IGNORECASE,
)

_NUMBER = re.compile(r"\d+(?:\.\d+)?")

# External assessment gate (review #28/#30 RCA, resolved 2026-09-29, policy
# confirmed 2026-10-26): platforms surface "please submit the online
# assessment : <URL>" as if it were a screening question. It is an
# instruction, not a question. The user already answered it by hand in the
# review queue with a status note — so the engine replays exactly that
# approved note instead of parking the flow (or inventing a completion
# claim). Requires BOTH an http(s) link and assessment vocabulary so real
# experience questions never match.
_ASSESSMENT_URL_RE = re.compile(r"https?://", re.IGNORECASE)
_ASSESSMENT_INTENT_RE = re.compile(
    r"\bonline\s+(?:assessment|test|challenge|exam)\b"
    r"|\b(?:technical|coding|aptitude|screening|pre-employment|hiring)\s+"
    r"(?:assessment|test|challenge|exam)\b"
    r"|\b(?:submit|complete|take|finish|attempt)\s+(?:the\s+|a\s+)?"
    r"(?:online\s+)?(?:assessment|test|challenge|exam)\b"
    r"|\b(?:assessment|test)\s+(?:link|url)\b",
    re.IGNORECASE,
)
# Verbatim from question_review #28 (resolved_by='human', 2026-09-29). Do
# not reword: it is the candidate's own signed-off wording and it makes no
# claim of having taken the test.
ASSESSMENT_GATE_NOTE = (
    "I will submit the online assessment shortly - "
    "please proceed with my application"
)


def is_assessment_instruction(text: str) -> bool:
    """True when the 'question' is an external assessment/test instruction."""
    return bool(_ASSESSMENT_URL_RE.search(text) and _ASSESSMENT_INTENT_RE.search(text))


_LWD_INTENT = re.compile(
    r"\b(?:last\s+working\s+(?:day|date)|lwd|relieving\s+date|end\s+date\s+of\s+(?:notice|employment)|"
    r"notice\s+period\s+end|end\s+of\s+(?:the\s+)?notice\s+period|when\s+will\s+(?:your\s+)?notice\s+period)\b",
    re.IGNORECASE,
)

_AVAILABILITY_TIMING_INTENT = re.compile(
    r"\b(?:"
    r"(?:l1|l2|bot|interview|technical|discussion|meeting|call)\s+(?:availability|available)\s+(?:date|timing|time|slot)s?"
    r"|(?:l1|l2|technical|discussion|meeting|call|interview)\s+(?:slot|date|timing|time)s?"
    r"|(?:availability|available)\s+(?:for\s+)?(?:l1|l2|interview|discussion|call|meeting)"
    r"|(?:preferred|convenient|select|choose)\s+(?:a\s+)?(?:date|time|timing|slot)s?\s+(?:for\s+)?(?:interview|discussion)?"
    r"|date\s+and\s+time\s+(?:for\s+)?(?:interview|round)"
    r")\b",
    re.IGNORECASE,
)

_WILLINGNESS_INTENT = re.compile(
    r"\b(?:"
    r"willing|open\s+(?:to|for)|ready\s+to|comfortable|agree|able\s+to|attend|available\s+(?:for|to)|"
    r"would\s+you|can\s+you|are\s+you\s+willing|are\s+you\s+open|are\s+you\s+ready|are\s+you\s+able|"
    r"are\s+you\s+fine|are\s+you\s+ok(?:ay)?|do\s+you\s+agree|will\s+you|"
    r"does\s+this\s+work(?:\s+for\s+you)?|works?\s+for\s+you|"
    r"face[\s-]to[\s-]face|f2f|in[\s-]person|offline\s+interview|"
    r"rounds?\s+of\s+(?:technical\s+)?interviews?|technical\s+interviews?|interview\s+rounds?|"
    r"interview\s+process|selection\s+process|hiring\s+process|"
    r"relocate|relocation|"
    r"work\s+from\s+(?:the\s+)?office|wfo|onsite|on[\s-]site|"
    r"hybrid\s+(?:work|working|model|mode|setup|policy)|"
    r"join\s+immediately|immediate\s+joiner|"
    r"take\s+up\s+an?\s+interview|available\s+to\s+(?:take\s+up|attend|give)\s+(?:an?\s+)?interview|"
    r"available\s+within\s+\d+\s*days?|join\s+within\s+\d+\s*days?|notice\s+period|"
    r"night\s*shifts?|rotational\s*shifts?|day\s*shifts?|shifts?|24\/7|rotational|weekend|weekends|"
    r"bond|service\s*agreement|contract|undertaking|policy|terms?|"
    r"travel|flexible|flexibility|"
    r"location\s+of\s+this\s+job|job\s+location|work\s+location|preferred\s+location|"
    r"(?:which|what)\s+(?:job\s+|work\s+|office\s+)?location\s+(?:are\s+you\s+)?(?:applying|interested|open)"
    r")\b",
    re.IGNORECASE,
)

_NEGATIVE_QUESTIONS = re.compile(
    r"\b(?:need\s+special\s+accommodation|criminal|convicted|disciplinary|backlog|disability|handicapped|"
    r"citizen|citizenship|permanent\s+resident|asylee|refugee|"
    r"conflict\s+of\s+interest|outside\s+business\s+activities|"
    r"continue\s+(?:these|those|this|such|other)\s+roles?\s+(?:if|while)\s+employed|"
    r"family\s+or\s+close\s+friend|restricts\s+your\s+right)\b",
    re.IGNORECASE,
)

# Employment-status bucket questions (run 644). Cutshort renders the
# radiogroup label as an ancestor <li> dump whose OPTION TEXTS bleed in
# ("Employment status Not working currently On notice period Not resigned"):
# bare "notice period" in _WILLINGNESS_INTENT matched it, and the willingness
# non-negative fallback picked "On notice period" — misstating status and
# revealing a conditional LWD date question. Recognised ahead of Stage 1.6.
_EMPLOYMENT_STATUS_INTENT = re.compile(
    r"\b(?:employment\s+status|current\s+employment|work\s+status|career\s+status|currently\s+working)\b",
    re.IGNORECASE,
)
# Bucket options that truthfully describe "not employed / open to join now"
# (LWD passed per config LWD facts).
_EMPLOYMENT_AVAILABLE_RE = re.compile(
    r"\bnot\s+(?:currently\s+)?working\b|\bunemployed\b|\bnot\s+employed\b|\bopen\s+to\s+work\b|\bbetween\s+jobs\b",
    re.IGNORECASE,
)
# Buckets that misstate the candidate (on notice — notice served entirely;
# "not resigned" — resignation already done) or describe someone else's
# band entirely (career break, fresher, student, employed).
_EMPLOYMENT_UNSUITABLE_RE = re.compile(
    r"\bnotice\b|\bresign\w*\b|\bcareer\s*break\b|\bfresher\b|\bstudent\b|"
    r"(?<!not\s)\bcurrently\s+working\b|\bworking\s+professional\b|\bfull[\s-]*time\s+job\b",
    re.IGNORECASE,
)


def _normalise(text: str) -> str:
    return " ".join((text or "").lower().split())


# Contraction mismatches ("I'm" vs "I am") silently break option fitting:
# exact and containment checks fail while polarity stays blind. Expanded
# only inside option fitting (blast radius: one function).
_CONTRACTIONS = {
    "i'm": "i am", "i've": "i have", "i'll": "i will", "i'd": "i would",
    "can't": "cannot", "cant": "cannot", "won't": "will not",
    "don't": "do not", "dont": "do not", "doesn't": "does not",
    "isn't": "is not", "aren't": "are not", "wasn't": "was not",
    "weren't": "were not", "haven't": "have not", "hasn't": "has not",
    "couldn't": "could not", "shouldn't": "should not",
    "wouldn't": "would not", "it's": "it is", "that's": "that is",
}


def _expand_contractions(text: str) -> str:
    """Expand English contractions so equivalent phrasings compare equal."""
    words = (text or "").split()
    return " ".join(_CONTRACTIONS.get(w, w) for w in words)


def _tokenise(text: str) -> frozenset[str]:
    normalized_text = (text or "").lower().replace("-", " ")
    words = re.findall(r"[a-z0-9+#.]+", normalized_text)
    cleaned = set()
    for word in words:
        w = word.strip(".")
        if w and w not in STOPWORDS:
            cleaned.add(w)
            if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
                cleaned.add(w[:-1])
    return frozenset(cleaned)


def _contains_word(haystack: str, needle: str) -> bool:
    if not needle:
        return False
    return re.search(rf"(?<![a-z0-9]){re.escape(needle)}(?![a-z0-9])", haystack) is not None


_REMOTE_PLACE_MARKERS = (
    "remote", "work from home", "work-from-home", "wfh", "hybrid", "anywhere",
)

# Major Indian job hubs. Word-boundary matched (Noida/no lesson). Geography
# only — the candidate's own city comes from config, never this table.
_NON_HOME_CITIES = (
    "delhi", "new delhi", "pune", "mumbai", "bombay", "hyderabad",
    "chennai", "kolkata", "noida", "gurgaon", "gurugram", "ahmedabad",
    "kochi", "cochin", "jaipur", "indore", "nagpur", "surat", "lucknow",
    "chandigarh", "coimbatore", "bhubaneswar", "mysuru", "mysore",
    "bengaluru", "bangalore",
)


def _home_markers(home: str) -> tuple[str, ...]:
    """City tokens that make a location question read as home.

    Derived from the configured location (e.g. "Bengaluru, India" ->
    "bengaluru"), plus remote/hybrid phrasings that are true from anywhere.
    """
    markers: list[str] = []
    low = (home or "").strip().lower()
    if low:
        city = low.split(",")[0].strip()
        if city:
            markers.append(city)
            # Bengaluru/Bangalore spellings are used interchangeably.
            if city == "bengaluru":
                markers.append("bangalore")
            elif city == "bangalore":
                markers.append("bengaluru")
    markers.extend(_REMOTE_PLACE_MARKERS)
    return tuple(dict.fromkeys(m for m in markers if m))


def _job_place_is_home(text: str, home: str = "") -> bool:
    """True when a location question names home/remote — or names no place
    at all (fail-open: unknown never rejects).

    Only False on an explicitly named elsewhere (Delhi, Pune, ...), which
    is exactly when "I am currently in this location" would be a lie.
    Covers Cutshort phrasing ("location of this job will be X") plus any
    phrasing naming a known non-home hub ("Are you currently in Pune?").
    A question naming home/remote anywhere reads as home. Expects
    normalised (lowercased) text. Pure.
    """
    markers = _home_markers(home)
    m = re.search(
        r"location of this job will be ([a-z0-9][a-z0-9\s().,&\-]{0,60})", text or ""
    )
    if m and m.group(1):
        return any(h in m.group(1) for h in markers)
    low = text or ""
    if any(h in low for h in markers):
        return True
    return not any(re.search(rf"\b{re.escape(city)}\b", low) for city in _NON_HOME_CITIES)


def _format_years(value: float) -> str:
    if value == int(value):
        return str(int(value))
    return f"{value:g}"


@dataclass(slots=True)
class ResolvedAnswer:
    value: str
    matched_pattern: str
    source: str
    confidence: float = 1.0


@dataclass(slots=True)
class ExperienceAnswers:
    total_years: float | None = None
    default_years: float | None = None
    multi_skill_strategy: str = "max"
    skills: dict[str, float] | None = None
    listed_skills: tuple[str, ...] = ()
    # Hybrid skill-absence policy (run 604 fix, user-approved): a screening
    # question names a skill the resume map does NOT cover. Judge it by
    # adjacency to the claimed core stack instead of a blanket No:
    #   - `unclaimed_yes`: tokens that are adjacent to the claimed stack
    #     (tooling/frames around tech the resume does claim) -> "Yes".
    #   - `unclaimed_no`: tokens of clearly unrelated specialisations the
    #     recruiter would cross-check against the resume -> "No".
    # Anything matching neither list defaults to "No" (safe).
    unclaimed_yes: list[str] = field(default_factory=list)
    unclaimed_no: list[str] = field(default_factory=list)

    def merged_with(self, override: ExperienceAnswers | None) -> ExperienceAnswers:
        if override is None:
            return self
        skills = dict(self.skills or {})
        skills.update(override.skills or {})
        return ExperienceAnswers(
            total_years=override.total_years if override.total_years is not None else self.total_years,
            default_years=(override.default_years if override.default_years is not None else self.default_years),
            multi_skill_strategy=override.multi_skill_strategy or self.multi_skill_strategy,
            skills=skills,
            listed_skills=tuple(dict.fromkeys((*self.listed_skills, *override.listed_skills))),
            unclaimed_yes=list(self.unclaimed_yes) + list(override.unclaimed_yes),
            unclaimed_no=list(self.unclaimed_no) + list(override.unclaimed_no),
        )

    def unclaimed_verdict(self, skill_fragment: str) -> str | None:
        """Classification of an unclaimed skill: "yes", "no", or None (unknown).

        Matching is word-boundary aware on the normalised fragment, plus the
        reverse containment (claimed-style multiword lists like "web
        development" should also hit a fragment named "web development
        services").
        """
        low = _normalise(skill_fragment)
        if not low:
            return None
        for needle in self.unclaimed_yes:
            phrase = _normalise(needle)
            if phrase and (_contains_word(low, phrase) or _contains_word(phrase, low)):
                return "yes"
        for needle in self.unclaimed_no:
            phrase = _normalise(needle)
            if phrase and (_contains_word(low, phrase) or _contains_word(phrase, low)):
                return "no"
        return None


@dataclass(slots=True)
class _Entry:
    pattern: str
    answer: str
    source: str
    tokens: frozenset[str]
    regex: re.Pattern[str] | None
    index: int


class AnswerEngine:
    def __init__(
        self,
        kb: list[tuple[str, str]],
        profile_answers: dict[str, str] | None = None,
        strict: bool = True,
        experience: ExperienceAnswers | None = None,
        home_location: str = "",
        job_screening_answers: dict[str, dict[str, str]] | None = None,
        candidate_gender: str = "Male",
    ) -> None:
        self.candidate_gender = candidate_gender or "Male"
        self.profile_answers = dict(profile_answers or {})
        self.job_screening_answers = {
            job_id: {_normalise(question): answer for question, answer in answers.items()}
            for job_id, answers in (job_screening_answers or {}).items()
        }
        raw: list[tuple[str, str, str]] = [
            (_normalise(pattern), answer, "profile")
            for pattern, answer in (profile_answers or {}).items()
        ]
        raw.sort(key=lambda triple: len(triple[0]), reverse=True)
        # This legacy seed captured a location fragment rather than a complete question.
        raw += [(_normalise(pattern), answer, "kb") for pattern, answer in kb
                if _normalise(pattern) != "chennai/coimbatore"]

        # Profile precedence (config.yaml: "Profile-level answers win over
        # these"): drop kb rows shadowed by a profile row — same intent in
        # different words (profile tokens ⊆ kb tokens, plain patterns only).
        # Without this, longer global phrasings outscore corrected profile
        # entries on token count (ML 2-vs-0 stayed wrong for weeks), and no
        # profile correction can ever win. Regex entries never shadow (their
        # match semantics differ from substring/token matching).
        _profile_toks = [
            (pattern, _tokenise(pattern))
            for pattern, _answer, source in raw
            if source == "profile" and pattern and not pattern.startswith("re:")
        ]
        if any(_profile_toks):
            _kept: list[tuple[str, str, str]] = []
            for pattern, answer, source in raw:
                is_tenure = bool(_EXPERIENCE_INTENT.search(pattern))
                if (
                    source == "kb"
                    and pattern
                    and not pattern.startswith("re:")
                    and any(
                        pt
                        and pt <= _tokenise(pattern)
                        and (bool(_EXPERIENCE_INTENT.search(p_pat)) == is_tenure)
                        for p_pat, pt in _profile_toks
                    )
                ):
                    log.debug("answers.shadowed", pattern=pattern[:80])
                    continue
                _kept.append((pattern, answer, source))
            raw = _kept

        self.entries: list[_Entry] = []
        for index, (pattern, answer, source) in enumerate(raw):
            if not pattern or str(answer or "").strip().lower().startswith("retired:"):
                continue
            compiled: re.Pattern[str] | None = None
            if pattern.startswith("re:"):
                try:
                    compiled = re.compile(pattern[3:], re.IGNORECASE)
                except re.error:
                    log.warning("answers.bad_regex", pattern=pattern[:80])
                    continue
            self.entries.append(
                _Entry(
                    pattern=pattern,
                    answer=answer,
                    source=source,
                    tokens=frozenset() if compiled else _tokenise(pattern),
                    regex=compiled,
                    index=index,
                )
            )

        # Polarity-only entries (tokens ⊆ {yes/no/true/false/...}) may only
        # match via substring/regex — never via token-set. Otherwise any
        # question containing both words ("If Yes ... If No ...") resolves
        # to a fabricated "Yes".
        _polarity_vocab = set(YES_TOKENS) | set(NO_TOKENS) | {"true", "false"}
        self._polarity_only: set[int] = {
            e.index for e in self.entries if e.tokens and e.tokens <= _polarity_vocab
        }

        self.strict = strict
        self.experience = experience or ExperienceAnswers()
        # Candidate's own city comes from config (`candidate.location`), so a
        # relocation/current-location answer never asserts a hardcoded place.
        self.home_location = (home_location or "").strip()
        self.home_city = self.home_location.split(",")[0].strip()
        self.home_markers = _home_markers(self.home_location)
        self.hits: dict[tuple[str, str], int] = {}
        self.fuzzy_threshold: float = 0.80

    _LOCAL_WORK_AUTH_RE = re.compile(
        r"\b(?:india|bangalore|bengaluru|hyderabad|pune|mumbai|delhi|ncr|noida|gurgaon|gurugram|"
        r"chennai|kolkata|this\s+country|the\s+country|country\s+where\s+you\s+are\s+applying|"
        r"job\s+location|location\s+of\s+application|applied\s+location)\b",
    )

    @classmethod
    def _is_unverified_foreign_work_auth(cls, text: str) -> bool:
        """True when a work-auth/sponsorship question names a country/region not verified as India."""
        if cls._LOCAL_WORK_AUTH_RE.search(text):
            return False
        if re.search(
            r"\b(?:work|sponsorship|employment|live|authorized|authorization|eligible)\s+in\s+(?:the\s+)?[a-z][a-z\s]{1,30}?(?:\?|$|,|\.)",
            text,
        ):
            return True
        if re.search(
            r"\b(?:authorized|authorization|eligible)\s+(?:to\s+work\s+)?for\s+(?:the\s+)?(?!employment\b|work\b|visa\b|this\b|the\b|a\b|an\b|any\b|position\b|role\b|job\b)[a-z][a-z\s]{1,30}?(?:\?|$|,|\.)",
            text,
        ):
            return True
        if re.search(
            r"\b(?:require|need)\s+(?:a\s+|an\s+|any\s+)?(?!visa\b|work\b|employment\b|legal\b|employer\b|company\b|future\b|now\b|to\b)([a-z]{2,})\s+(?:visa\s+)?sponsorship\b",
            text,
        ):
            return True
        return False

    @staticmethod
    def _is_prior_form_submission_question(text: str) -> bool:
        """True when a form prompt asks whether the candidate ALREADY submitted/completed it."""
        if not re.search(
            r"\b(?:google\s*form|(?:form|url|link)\s+mentioned\s+in\s+(?:the\s+)?jd)\b",
            text,
        ):
            return False
        return bool(
            re.search(
                r"\b(?:have\s+you\s+(?:already\s+)?(?:submitted|completed|filled|sent|finished)|"
                r"has\s+(?:the\s+)?(?:google\s*)?form\s+been\s+(?:submitted|completed|filled)|"
                r"did\s+you\s+(?:already\s+)?(?:submit|complete|fill|send|finish)|"
                r"confirm\s+that\s+you\s+(?:have\s+)?(?:already\s+)?(?:submitted|completed|filled)|"
                r"already\s+(?:submitted|completed|filled|sent|finished))\b",
                text,
            )
        )

    def resolve(self, question: ScreeningQuestion, *, job_id: str = "") -> ResolvedAnswer | None:
        text = _normalise(question.text)
        if not text:
            return None

        scoped_answer = self.job_screening_answers.get(job_id, {}).get(text)
        if scoped_answer is not None:
            if question.options:
                selected = next((option for option in question.options
                                 if _normalise(option) == _normalise(scoped_answer)), None)
                return ResolvedAnswer(selected, "profile:job_answer", "profile") if selected else None
            if question.kind in {"text", "unknown"}:
                return ResolvedAnswer(scoped_answer, "profile:job_answer", "profile")
            return None

        # Stage -1: external assessment gate (review #28/#30 RCA, 2026-09-29).
        # Instruction-with-URL text is not a screening question; replying with
        # the user-approved status note keeps the flow moving without ever
        # claiming the test was taken. Runs before Stage 0 so LWD/notice
        # fallbacks can never touch it. Questions that offer options (radio,
        # multi-select) are NOT gated — they fall through and stay honest.
        if is_assessment_instruction(text) and not question.options:
            log.info("answers.assessment_gate", question=question.text[:120])
            return ResolvedAnswer(
                value=ASSESSMENT_GATE_NOTE,
                matched_pattern="assessment_instruction",
                source="assessment_gate",
                confidence=1.0,
            )

        # Stage 0: LWD intent remains absolute highest priority
        # Stage 0: pure skip-only options (e.g. Databricks/Azure with only "Skip this question")
        _skip_only = {"skip", "skip this", "skip question", "skip this question",
                      "prefer not to answer", "prefer not to say"}
        if question.kind != "text" and question.options and all(_normalise(opt) in _skip_only for opt in question.options):
            log.info("answers.skip_only_option_direct", question=question.text[:120], option=question.options[0][:60])
            return ResolvedAnswer(question.options[0], "intent:skip_only", "option-match-skip")

        lwd = self._resolve_lwd(text, question)
        if lwd is not None:
            return lwd

        # Stage 0.5: notice SERVING status ("are you serving your notice?").
        # Must precede Stage 1: the generic "notice period → 0 days" entry
        # substring-matches these questions and its numeric-zero polarity
        # converts to "No" — answering a status question with a duration.
        serving = self._resolve_notice_status(text, question)
        if serving is not None:
            return serving

        # These fields need an exact answer. Generic skill tenure, CTC, and
        # total years do not establish role tenure, take-home pay, or months.
        exact_only = bool(re.search(
            r"\b(?:in[\s-]+hand|take[\s-]+home)\s+(?:salary|pay)\b"
            r"|\badditional months of experience\b"
            r"|\bexperience in (?:a |an )?devops role\b"
            r"|\bexperience\b.*\bnode\.js and its frameworks\b",
            text,
        ))
        # Stage 0.5: Mandatory numeric tenure comparison BEFORE generic KB matching
        # so questions like "at least 5 years of experience with Python?" compare
        # against actual configured years instead of hitting a generic "python" KB entry.
        tenure_cmp = self._resolve_tenure_comparison(text, question)
        if tenure_cmp is not None:
            return tenure_cmp

        # Stage 0.6: Country-aware work-auth / sponsorship gate (allowlist approach).
        if re.search(
            r"\b(?:(?:legally\s+)?authorized\s+to\s+work|legal\s+right\s+to\s+work|"
            r"work\s+authorization|eligible\s+to\s+work\s+(?:in|for)|"
            r"(?:require|need)\s+(?:.*?\b)?sponsorship|visa\s+sponsorship)\b",
            text,
        ) and self._is_unverified_foreign_work_auth(text):
            return None

        # Stage 0.7: Never claim an external form was ALREADY submitted — even if the
        # same prompt also mentions "Only submissions via the Google Form will be reviewed".
        if self._is_prior_form_submission_question(text):
            return None

        # Stage 1: User Configuration & KB! User config beats generic fallbacks.
        entry = self._best_entry(text, exact_only=exact_only)
        if entry is not None:
            fitted = self._fit_to_options(entry.answer, question, entry.pattern, entry.source)
            if fitted is not None:
                if entry.regex is not None:
                    fitted.confidence = 1.0
                elif entry.pattern in text:
                    fitted.confidence = 0.9
                else:
                    fitted.confidence = 0.8
                self._record_hit(entry)
                return fitted
        if exact_only:
            return None

        if question.kind in {"radio", "select"} and re.fullmatch(
            r"(?:we must fill this position urgently\.\s+)?can you (?:join|start) immediately"
            r"(?: or within (?:1|one) month)?\??", text,
        ):
            notice = next((item for item in self.entries if item.pattern == "notice period"), None)
            if notice and re.fullmatch(r"0\s*(?:days?)?", _normalise(notice.answer)):
                return self._fit_to_options("Yes", question, "notice:immediate_start", notice.source)

        prior = self._resolve_prior_employer(text, question)
        if prior is not None:
            return prior

        quantitative_tenure = _EXPERIENCE_INTENT.search(text) and (
            re.search(r"\bhow\s+(?:many|much|long)\b|\bnumber\s+of\b", text)
            or re.search(
                r"\b\d+(?:\.\d+)?\s*(?:\+|to\s*\d+|-\s*\d+)?\s*(?:years?|yrs?|months?)\b",
                text,
            )
            or (_NUMBER.search(text) and not re.match(r"^(?:do|did|have|are)\b", text))
        )
        if quantitative_tenure:
            tenure = self._resolve_experience(text, ScreeningQuestion(text, "text", []))
            if tenure is None and self._resolve_tenure_comparison(text, question) is None:
                log.info("answers.unlisted_tenure_review", question=question.text[:120])
                return None

        # Stage 1.5: Dynamic Interview Availability Scheduling
        availability = self._resolve_availability(text, question)
        if availability is not None:
            return availability
        # Stage 1.51: Demographics, Equity, Prior Employers, Work Auth & Specific Screening intents
        for intent in (
            self._resolve_gender,
            self._resolve_rsu,
            self._resolve_visa,
            self._resolve_prior_employer,
            self._resolve_attention_check,
            self._resolve_authorized_to_work,
            self._resolve_pf,
            self._resolve_courses_certifications,
            self._resolve_data_quality_experience,
            self._resolve_future_goals,
            self._resolve_peer_description,
            self._resolve_pincode,
            self._resolve_consent,
            self._resolve_founding_engineer,
            self._resolve_flutter,
            self._resolve_time_series,
            self._resolve_agentic_coding,
            self._resolve_shipped_production_feature,
            self._resolve_ai_product_prds,
            self._resolve_ai_tradeoffs,
            self._resolve_launched_ai_product,
            self._resolve_joining_date,
            self._resolve_verified_resume,
            self._resolve_primary_experience_area,
            self._resolve_market_compensation,
            self._resolve_external_form_acknowledgement,
            self._resolve_work_schedule,
            self._resolve_referral_source,
            self._resolve_nationality,
            self._resolve_availability_notice,
            self._resolve_skill_set,
        ):
            hit = intent(text, question)
            if hit is not None:
                return hit
        # Stage 1.52: Fluency + self-rating intents (recruiter reframings
        # that generic willingness/fuzzy stages either miss or answer
        # wrongly — e.g. typing "Yes" into a 1-10 rating box).
        for intent in (self._resolve_fluent, self._resolve_self_rating):
            hit = intent(text, question)
            if hit is not None:
                return hit

        # Stage 1.55: Employment-status bucket pick (run 644). Recognised
        # AFTER fluent/self-rating so a real bool/int question still wins,
        # and BEFORE generic willingness (whose "notice period" marker
        # hijacks the radiogroup label via option-text bleed).
        employment = self._resolve_employment_status(text, question)
        if employment is not None:
            return employment

        # Evaluate an advertised budget before generic willingness.
        offer = re.search(
            r"\boffers?\s+(?:around\s+)?₹\s*(\d+(?:\.\d+)?)\s*l\s*[-–—]\s*"
            r"₹?\s*(\d+(?:\.\d+)?)\s*l\s*/\s*(?:yr|year)\b.*\bdoes this work\b",
            text,
        )
        if offer and question.options:
            low, high = map(float, offer.groups())
            target = self._configured_ctc("expected")
            if target is not None and 0 < low <= high:
                return self._fit_to_options(
                    "Yes" if high >= target else "No",
                    question,
                    "compensation:offer_range",
                    "compensation-map",
                )

        # Stage 1.6: Generic Affirmative & Location Fallback
        willingness = self._resolve_willingness(text, question)
        if willingness is not None:
            return willingness
        # Stage 1.65: Motivation ("why us / why this role") free text.
        # Mandatory, unskippable, and unanswerable from any table — so the
        # engine composes one from verified facts only (tenure + top mapped
        # skills + company named in the question). Never invents domains,
        # projects, or enthusiasm specifics beyond the template.
        motivation = self._resolve_motivation(text, question)
        if motivation is not None:
            return motivation
        # Stage 1.7: Known-absent skill ("Do you have X experience?" where X
        # is in no skill map -> honest "No"). Runs before the tenure math so
        # unknown skills never inherit default_years.
        comparison = self._resolve_tenure_comparison(text, question)
        if comparison is not None:
            return comparison
        absence = self._resolve_skill_absence(text, question)
        if absence is not None:
            return absence
        # Stage 1.8: "Are you experienced in X?" — Yes for mapped skills,
        # review for unknown ones (never affirm what the map can't verify).
        experienced = self._resolve_experienced_yes(text, question)
        if experienced is not None:
            return experienced
        # Stage 1.85: Tenure comparisons ("more than 5 years?"), presence
        # denials ("based in Gurgaon?" asked in Bengaluru), and seniority
        # self-descriptions ("which best describes your experience ...?").
        # None match any KB intent; without them the job dies in review
        # (run 569 #71, #73; run 571 #94).
        for intent in (self._resolve_presence_no, self._resolve_self_describe):
            hit = intent(text, question)
            if hit is not None:
                return hit
        # Stage 2: Experience Math
        experience = self._resolve_experience(text, question)
        if experience is not None:
            return experience

        # Stage 3: Programming Language Proficiency Intent
        lang_prof = self._resolve_language_proficiency(text, question)
        if lang_prof is not None:
            return lang_prof

        # Stage 3.2: Compensation Intent (expected/current CTC & salary)
        compensation = self._resolve_compensation(text, question)
        if compensation is not None:
            return compensation

        # Stage 3.3: Education-completion Intent (verified: B.E., VTU 2023)
        education = self._resolve_education(text, question)
        if education is not None:
            return education

        # Stage 3.5 removed: exam scores (percentile/JEE/CGPA) have no user-data
        # source. Earlier code invented "92"/"88"/"95" here — never fabricate
        # credentials. These questions now fall through to fuzzy/None (human review).

        # Stage 4: Skill/tool checklist (multi-select checkboxes like Web UI / API / Mobile / Load)
        checklist = self._resolve_skill_checklist(text, question)
        if checklist is not None:
            return checklist

        # Stage 4.5: Fuzzy Math
        fuzzy = self._resolve_fuzzy(text, question)
        if fuzzy is not None:
            return fuzzy

        log.info("answers.unresolved", question=question.text[:160], kind=question.kind, options=len(question.options), options_preview=str(question.options[:8])[:300])
        return None

    def _resolve_language_proficiency(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        low = text.lower()
        if any(k in low for k in ("programming language", "comparable programming language", "proficiency in python", "proficiency in typescript")):
            ans = "Proficient in Python and TypeScript, with extensive hands-on experience building production APIs and AI applications."
            log.info("answers.language_proficiency_intent", question=question.text[:100])
            return self._fit_to_options(ans, question, "intent:programming_language", "intent-map")
        return None

    def _resolve_lwd(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        if not _LWD_INTENT.search(text):
            return None
        for entry in self.entries:
            if "last working" in entry.pattern or "lwd" in entry.pattern:
                log.info(
                    "answers.lwd_intent",
                    question=question.text[:100],
                    source=entry.source,
                )
                return self._fit_to_options(
                    entry.answer,
                    question,
                    entry.pattern,
                    entry.source,
                )
        return None

    def _resolve_availability(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        if not _AVAILABILITY_TIMING_INTENT.search(text):
            return None
        log.info("answers.availability_intent", question=question.text[:100])
        # If options are given, choose the first reasonable weekday/business hour slot
        if question.options:
            for opt in question.options:
                opt_low = opt.lower()
                if any(w in opt_low for w in ("weekday", "anytime", "immediate", "morning", "afternoon", "10", "11", "2", "3", "4", "5", "6")):
                    return self._fit_to_options(opt, question, "intent:availability", "intent-map")
            # No suitable slot offered: fail closed instead of picking blindly.
            return None
        return ResolvedAnswer(
            "Available on weekdays between 10:00 AM to 6:00 PM IST",
            "intent:availability",
            "intent-map",
        )

    def _resolve_employment_status(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        """Employment-status bucket pick (run 644).

        The radiogroup label is an ancestor <li> dump whose option texts
        bleed in, so this runs on the raw phrase set with an explicit
        deny-list: buckets that misstate the candidate ("On notice period"
        when notice has fully lapsed) or describe another band ("career
        break", "fresher") are never chosen. Without options the pick
        fails closed — pretending to be an unemployed status on a free
        text box is a fabrication.
        """
        if not _EMPLOYMENT_STATUS_INTENT.search(text):
            return None
        if not question.options:
            log.info(
                "answers.employment_status_unresolved",
                question=question.text[:120],
                reason="no options",
            )
            return None
        for option in question.options:
            norm = _expand_contractions(_normalise(option))
            if _EMPLOYMENT_UNSUITABLE_RE.search(norm):
                continue
            if _EMPLOYMENT_AVAILABLE_RE.search(norm):
                log.info(
                    "answers.employment_status_intent",
                    question=question.text[:120],
                    option=option[:40],
                )
                return ResolvedAnswer(option, "intent:employment_status", "intent-map")
        log.info(
            "answers.employment_status_unresolved",
            question=question.text[:120],
            reason="no suitable option",
        )
        return None

    def _resolve_willingness(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        # Employment-status questions must never fall through to generic
        # willingness (run 644): the label/option-bleed "notice period"
        # marker fires here and the non-negative fallback picks "On notice
        # period", misstating status and revealing a conditional LWD date.
        if _EMPLOYMENT_STATUS_INTENT.search(text):
            return None
        # A descriptive prompt can contain a willingness keyword such as
        # "term" in "long-term career aspiration", even with no choices parsed.
        if re.match(r"^which\b.*\bbest describes\b", text):
            return None
        # Questions asking for a numeric timeframe in days (e.g. "(days)", "in days", "how soon can you fill")
        # are duration/notice questions, not a boolean willingness question.
        if re.search(r"\(days\)|in\s+days\b|how\s+many\s+days|how\s+soon\s+can\s+you\s+fill", text):
            return None
        if re.search(r"\brate\b.*\b(?:scale|out\s+of)\b|\bon\s+a\s+scale\s+of\b", text):
            return None
        # Perks/reimbursement questions ("Is your travel to the office, the company provided/ reimbursement basis?")
        # mention "travel" but ask about company benefits, not candidate willingness.
        if re.search(
            r"\b(?:reimburs\w*|company\s+provided|vehicle|benefits?|perks?|encashment|paid\s+leaves?|meals?)\b",
            text,
        ):
            return None
        # Skill questions ("familiar with Python and comfortable working with APIs...")
        # must reach _resolve_experienced_yes / _resolve_skill_absence instead of falling
        # into generic willingness_affirmative (which LinkedIn blocks as unverified).
        if not re.search(
            r"\b(?:relocat\w*|travel|shift|night|weekend|office|hybrid|remote|onsite|wfo|contract\w*|consent|agree|terms|notice)\b",
            text,
        ) and self._resolve_experienced_yes(text, question) is not None:
            return None
        if not _WILLINGNESS_INTENT.search(text) or _NEGATIVE_QUESTIONS.search(text):
            return None

        # Institution-identity questions ("What university did you attend?")
        # match the intent via "attend" but must never get a bare "Yes".
        if re.search(r"\buniversit\w*|\bcollege\b|\bschool\b|\binstitute\b", text) and not re.search(
            r"\b(complet\w*|earn\w*|graduat\w*|hold\w*|degree|bachelor|master)\b", text
        ):
            return None

        # Location-aware and multi-choice willingness handling.
        # Presence-claim quarantine (run 539): for a known-foreign place,
        # "I am currently in this location" asserts a falsehood no matter
        # which matcher below reaches it — substring, polarity, fallback,
        # or the final Yes-fit. Quarantine once up front so the question
        # falls through to review instead of a lie. Willingness is not
        # presence; a false here-claim is misrepresentation.
        _opts = list(question.options or [])
        if _opts and not _job_place_is_home(text, self.home_location):
            _kept = [o for o in _opts if "currently in this location" not in o.lower()]
            if len(_kept) != len(_opts):
                log.info("answers.here_claim_quarantined", question=question.text[:100],
                         dropped=len(_opts) - len(_kept))
                _opts = _kept
                if not _opts:
                    # Nothing truthful left to pick: a bare "Yes" fit below
                    # would still satisfy the run. Route to review instead.
                    log.info("answers.here_claim_quarantine_emptied",
                             question=question.text[:100])
                    return None
        if _opts:
            # 1. Check for preferred locations (home city, Remote, Hybrid)
            for opt in _opts:
                if self._polarity(_normalise(opt)) is False:
                    continue
                opt_low = opt.strip().lower()
                if any(pref in opt_low for pref in self.home_markers):
                    return ResolvedAnswer(opt, "intent:willingness_location_preferred", "intent-map")

            # 2. Check for Cutshort-style affirmative presence / relocation options.
            # Place-aware (run 480, hardened run 539): "I am currently in
            # this location" is only true for home (config location) or
            # remote — foreign instances are quarantined above, so anything
            # reaching here is answerable. Explicit relocate options still win.
            is_home = _job_place_is_home(text, self.home_location)
            opt_lows = [(opt, opt.strip().lower()) for opt in _opts]
            if not is_home:
                # Relocate-intent carve-out (run 544 / review #57/#58):
                # "I am not in this location but can relocate" is the
                # truthful Yes for a relocate-willing candidate — its
                # "not" negates presence, not willingness, so the
                # polarity/negation gates below must not screen it out.
                # Genuine relocation refusals still exclude.
                for opt, opt_low in opt_lows:
                    if ("can relocate" in opt_low or "willing to relocate" in opt_low) \
                            and not (_tokenise(opt_low) & {"unwilling", "cannot", "cant", "unable"}) \
                            and "can't" not in opt_low \
                            and "not willing" not in opt_low \
                            and "not able" not in opt_low:
                        return ResolvedAnswer(opt, "intent:willingness_can_relocate", "intent-map")
                for opt, opt_low in opt_lows:
                    if self._polarity(_normalise(opt)) is False:
                        continue
                    if any(neg in opt_low for neg in ("not", "unwilling", "cannot", "none", "neither", "no")):
                        continue
                    if "can relocate" in opt_low or "willing to relocate" in opt_low:
                        return ResolvedAnswer(opt, "intent:willingness_can_relocate", "intent-map")
            for opt, opt_low in opt_lows:
                if self._polarity(_normalise(opt)) is False:
                    continue
                if any(neg in opt_low for neg in ("not", "unwilling", "cannot", "none", "neither", "no")):
                    continue
                if "currently in this location" in opt_low or "okay with it" in opt_low:
                    return ResolvedAnswer(opt, "intent:willingness_current_location", "intent-map")
                if "can relocate" in opt_low or "willing to relocate" in opt_low:
                    return ResolvedAnswer(opt, "intent:willingness_can_relocate", "intent-map")

            # 3. Check for explicit affirmative tokens (Yes, Willing, Agree, Acceptable)
            _explicit_home = any(h in text for h in self.home_markers)
            for opt in _opts:
                if self._polarity(_normalise(opt)) is True:
                    pat = "intent:willingness_location_preferred" if _explicit_home else "intent:willingness_affirmative"
                    return ResolvedAnswer(opt, pat, "intent-map")

            # 4. Fallback for relocation city options (e.g. Mumbai, Navi Mumbai, Pune, Hyderabad):
            # Candidate is willing to relocate almost anywhere in India in this
            # job market. Select the first option that is not explicitly
            # negative. Negation is token-matched (not substring): the old
            # substring guard skipped cities like "Noida" via the "no" in it.
            _reloc_neg = {
                "not", "unwilling", "cannot", "can't", "cant", "none",
                "neither", "no", "never", "nope", "false",
            }
            _placeholder_opt = re.compile(
                r"^(?:select(?:\s+an?\s+option|\s+one)?|choose(?:\s+an?\s+option)?|please\s+select|--+|none\s+selected)$",
                re.IGNORECASE,
            )
            if re.search(r"\b(?:relocat\w*|location|city|cities|work\s+from|place|office|hybrid|remote|onsite|wfo)\b", text):
                for opt in _opts:
                    opt_clean = opt.strip()
                    if not opt_clean or _placeholder_opt.match(opt_clean):
                        continue
                    if self._polarity(_normalise(opt)) is False:
                        continue
                    if _tokenise(opt) & _reloc_neg:
                        continue
                    log.info("answers.willingness_location_fallback", selected=opt, question=question.text[:70])
                    return ResolvedAnswer(opt, "intent:willingness_location_fallback", "intent-map")

            # No relocation city is ever invented: without an explicit match the
            # question routes to human review via the strict gate below.

        log.info("answers.willingness_intent", question=question.text[:100])
        return self._fit_to_options(
            "Yes", replace(question, options=_opts) if _opts != list(question.options or []) else question,
            "intent:willingness", "intent-map")

    def _best_entry(self, text: str, *, exact_only: bool = False) -> _Entry | None:
        question_tokens = _tokenise(text)
        best: _Entry | None = None
        best_score: tuple[int, int, int, int] | None = None
        # Tenure questions ("how many years ...?") must only be answered by
        # tenure entries (numeric answer or tenure words in the pattern).
        # Otherwise a skill-list entry ("programming language" ->
        # "Python, TypeScript, ...") hijacks the years box via token overlap
        # (run 569 #66: years-with-Python answered with a language list).
        tenure_q = bool(_EXPERIENCE_INTENT.search(text))
        numeric_tenure_q = bool(
            re.search(
                r"\b(?:how\s+(?:many|much)\s+(?:years?|yrs?|months?)|number\s+of\s+(?:years?|months?))\b",
                text,
            )
            and not re.match(r"^(?:do|are|have|did)\b", text)
        )
        boolean_non_numeric_q = bool(
            re.match(r"^(?:do|did|have|are)\b", text)
            and not re.search(
                r"\b(?:how\s+(?:many|much)|number\s+of|years?|yrs?|months?|percentage|cgpa|ctc|salary|lpa|age|days?)\b",
                text,
            )
        )
        _non_tenure_pat = re.compile(
            r"experienc|years?|yrs?|knowledge|expertise|tenure", re.IGNORECASE
        )
        named_zero_skills = [
            _normalise(skill) for skill, years in (self.experience.skills or {}).items()
            if float(years) == 0 and _contains_word(text, _normalise(skill))
        ]

        _bare_polarity = {"yes", "no", "true", "false", "ok", "okay"}
        text_stripped = text.rstrip(" ?!.*")

        for entry in self.entries:
            if not entry.pattern:
                continue
            # Never let historical multi-question page-dump answers ("Q1: A | Q2: B")
            # match an unrelated single-question prompt via fuzzy token overlap.
            is_composite_blob = (
                entry.regex is None
                and (
                    "pages additional questions" in entry.pattern
                    or bool(re.search(r":\s*[^|]+\|", entry.answer or ""))
                )
            )
            if is_composite_blob and entry.pattern.rstrip(" ?") != text.rstrip(" ?"):
                continue
            if entry.regex is None and entry.pattern in _bare_polarity and text_stripped != entry.pattern:
                continue
            if exact_only and not (
                entry.regex.fullmatch(text) if entry.regex is not None
                else entry.pattern.rstrip(" ?") == text.rstrip(" ?")
            ):
                continue
            if tenure_q and not _non_tenure_pat.search(entry.pattern):
                continue
            if (
                numeric_tenure_q
                and entry.regex is None
                and entry.pattern.rstrip(" ?") != text.rstrip(" ?")
                and not _NUMBER.search(str(entry.answer or ""))
                and "less than" not in (entry.answer or "").lower()
                and "no experience" not in (entry.answer or "").lower()
                and "fresher" not in (entry.answer or "").lower()
            ):
                continue
            if (
                boolean_non_numeric_q
                and entry.regex is None
                and entry.pattern.rstrip(" ?") != text.rstrip(" ?")
                and bool(re.fullmatch(r"\d+(?:\.\d+)?", str(entry.answer or "").strip()))
            ):
                continue
            if tenure_q and any(not _contains_word(entry.pattern, skill) for skill in named_zero_skills):
                continue
            if entry.regex is not None:
                if not entry.regex.search(text):
                    continue
                stage, matched = 3, 3
            elif entry.pattern in text:
                # Short patterns ("nit", "iit", "dtu", "dob", "lwd") must be
                # word-matched: plain substring lets "nit" fire inside
                # "opportunity" and answer a compensation question with "No"
                # (run 569 #79: "<30 lakhs?" answered No via NIT).
                if len(entry.pattern) <= 4 and not _contains_word(text, entry.pattern):
                    continue
                stage, matched = 2, len(entry.tokens)
            elif (
                entry.tokens
                and entry.index not in self._polarity_only
                and not (
                    tenure_q
                    and entry.tokens <= {
                        "experience", "experiences", "years", "year",
                        "yrs", "yr", "total", "overall", "relevant",
                        "work", "working", "hands", "hand", "long",
                    }
                )
                and entry.tokens <= question_tokens
            ):
                stage, matched = 1, len(entry.tokens)
            else:
                continue

            score = (stage, matched, len(entry.pattern), -entry.index)
            if best_score is None or score > best_score:
                best, best_score = entry, score

        return best

    def _record_hit(self, entry: _Entry) -> None:
        key = (entry.pattern, entry.source)
        self.hits[key] = self.hits.get(key, 0) + 1

    def consume_hits(self) -> dict[tuple[str, str], int]:
        hits, self.hits = self.hits, {}
        return hits

    def _resolve_fuzzy(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        best_ratio = 0.0
        best_entry: _Entry | None = None

        for entry in self.entries:
            if entry.regex is not None:
                continue
            ratio = SequenceMatcher(None, text, entry.pattern, autojunk=False).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_entry = entry

        if best_entry is None or best_ratio < self.fuzzy_threshold:
            return None

        # Guard: the fuzzy winner must share at least one distinctive token
        # with the question. Otherwise a wrong-skill pattern (".net" for a
        # DevOps question at 0.88) dictates the answer.
        _generic_tokens = {
            "experience", "experiences", "year", "years", "yr", "yrs",
            "many", "much", "work", "working", "hands",
            "current", "previous", "latest", "role", "designation", "title", "position",
        }
        if not (set(best_entry.tokens) & _tokenise(text) - _generic_tokens):
            log.info(
                "answers.fuzzy_rejected_no_skill_overlap",
                question=question.text[:120],
                matched_pattern=best_entry.pattern[:80],
                ratio=round(best_ratio, 3),
            )
            return None

        _LOCATION_TOKENS = frozenset({"location", "city", "residence", "residing", "place", "address", "state", "country"})
        _ORG_TOKENS = frozenset({"organization", "organisation", "company", "employer", "firm", "workplace"})
        _SPOKEN_LANGUAGES = frozenset({
            "english", "hindi", "kannada", "tamil", "telugu", "marathi", "malayalam",
            "bengali", "gujarati", "punjabi", "odia", "urdu", "french", "german",
            "spanish", "japanese", "mandarin", "chinese",
        })
        q_toks = _tokenise(text)
        e_toks = set(best_entry.tokens)
        if (q_toks & _LOCATION_TOKENS and e_toks & _ORG_TOKENS) or (q_toks & _ORG_TOKENS and e_toks & _LOCATION_TOKENS):
            log.info(
                "answers.fuzzy_rejected_domain_mismatch",
                question=question.text[:120],
                matched_pattern=best_entry.pattern[:80],
                ratio=round(best_ratio, 3),
            )
            return None
        if (q_toks & _SPOKEN_LANGUAGES) and (e_toks & _SPOKEN_LANGUAGES) and not (q_toks & e_toks & _SPOKEN_LANGUAGES):
            log.info(
                "answers.fuzzy_rejected_language_mismatch",
                question=question.text[:120],
                matched_pattern=best_entry.pattern[:80],
                ratio=round(best_ratio, 3),
            )
            return None

        log.info("answers.fuzzy_match", question=question.text[:120], matched_pattern=best_entry.pattern[:80], ratio=round(best_ratio, 3), answer=best_entry.answer[:40])
        fitted = self._fit_to_options(best_entry.answer, question, best_entry.pattern, "fuzzy")
        if fitted is not None:
            fitted.confidence = round(best_ratio, 3)
            self._record_hit(best_entry)
        return fitted

    def _resolve_notice_status(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        """Serving-notice STATUS (yes/no), distinct from notice duration.

        Reads the explicit serving entry ("serving notice" → Yes/No), never
        the duration entry. No serving entry configured → review, never derive.
        """
        if not re.search(r"\bserving\b|\bunder\s+notice\b", text):
            return None
        # Duration/remaining-days prompts ("specify your official notice period
        # and remaining days, if serving") need days/duration, not boolean No.
        if re.search(r"\b(?:specify|remaining\s+days|official\s+notice\s+period)\b", text) and not question.options:
            return None
        # Date-box protection (run 644): a "when ..." phrased serving text
        # is a date request ("When will your notice period end?"), not a
        # yes/no station. With no options, _fit_to_options would return the
        # raw Yes/No answer verbatim and a date box would receive "No".
        # Serve-only explainer questions that are actually yes/no keep
        # "are you"/"do you"/"is your" phrasing and pass through.
        if re.search(r"\bwhen\b", text, re.I) and not re.search(
            r"\bare\s+you\b|\bdo\s+you\b|\bis\s+your\b", text, re.I
        ):
            return None
        for entry in self.entries:
            if "serving" in entry.pattern:
                fitted = self._fit_to_options(entry.answer, question, entry.pattern, entry.source)
                if fitted is not None:
                    log.info("answers.notice_status", question=question.text[:120], value=entry.answer[:20])
                    return fitted
        return None

    def _resolve_fluent(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        """"Are you fluent in X?" — Yes for mapped skills with real tenure,
        No for mapped-zero ones, review for anything unlisted."""
        m = re.search(r"\bfluen[tcy]*\s+(?:in|with)\s+(.+?)\s*\??$", text)
        if not m:
            return None
        frag = (m.group(1) or "").strip()
        if not frag or len(frag) > 40:
            return None
        for skill, years in (self.experience.skills or {}).items():
            phrase = _normalise(skill)
            if phrase and (_contains_word(frag, phrase) or _contains_word(text, phrase)):
                try:
                    want = "Yes" if float(years) > 0 else "No"
                except (TypeError, ValueError):
                    return None
                fitted = self._fit_to_options(want, question, f"fluent:{phrase}", "skill-map")
                if fitted is not None:
                    log.info("answers.fluent", question=question.text[:120], skill=phrase[:40], value=want)
                return fitted
        return None

    def _resolve_self_rating(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        """"Rate yourself 1-10 / out of 5 in X" — 8 (on 10-point) or 4 (on 5-point)
        for mapped skills with real tenure (strong-but-credible house rule), review
        for unlisted skills. Never lets willingness type "Yes" into a rating box.
        """
        if not re.search(r"\brate\b", text):
            return None
        if not re.search(r"\b(?:yourself|your)\b", text):
            return None
        if re.search(r"1\s*(?:-|to|/)\s*5\b|scale\s+of\s+1\s*(?:-|to|/|\s)\s*5\b|out\s+of\s+5\b", text):
            rating = "4"
        elif re.search(r"1\s*(?:-|to|/)\s*10\b|scale\s+of\s+1\s*(?:-|to|/|\s)\s*10\b|out\s+of\s+10\b", text):
            rating = "8"
        else:
            return None
        rating_aliases = {"dsa": ("data structures", "algorithms")}
        for skill, years in (self.experience.skills or {}).items():
            phrase = _normalise(skill)
            if not phrase:
                continue
            candidates = (phrase, *rating_aliases.get(phrase, ()))
            if any(_contains_word(text, c) for c in candidates):
                try:
                    if float(years) <= 0:
                        return None
                except (TypeError, ValueError):
                    return None
                fitted = self._fit_to_options(rating, question, f"self-rating:{phrase}", "skill-map")
                if fitted is not None:
                    log.info("answers.self_rating", question=question.text[:120], skill=phrase[:40], rating=rating)
                return fitted
        return None

    def _resolve_gender(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        if re.search(r"\bpronouns?\b", text):
            pronoun = (
                "He/Him"
                if self.candidate_gender.lower().startswith("m")
                else ("She/Her" if self.candidate_gender.lower().startswith("f") else "Prefer not to answer")
            )
            return self._fit_to_options(pronoun, question, "intent:pronoun", "intent-map")
        if not question.options and re.search(
            r"\bpreferred\s+(?:first\s+)?name\b|\bname\s+you\s+would\s+like\s+to\s+be\s+called\b",
            text,
        ):
            fn = next((e for e in self.entries if e.pattern == "first name" and e.answer), None)
            if fn is not None:
                return ResolvedAnswer(fn.answer, "intent:preferred_name", fn.source)
        if re.search(r"\bgender\b", text):
            return self._fit_to_options(self.candidate_gender, question, "intent:gender", "intent-map")
        return None

    def _resolve_rsu(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        if re.search(r"\b(?:unvested\s+options?|rsu|stock\s+options?|esops?)\b", text):
            return self._fit_to_options("0", question, "intent:unvested_options", "intent-map")
        return None

    def _resolve_visa(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        if re.search(
            r"\brequire\s+(?:.*?\b)?sponsorship\b|"
            r"\bneed\s+(?:.*?\b)?sponsorship\b|"
            r"\bsponsorship\s+for\s+(?:employment\s+)?visa\b|"
            r"\bvisa\s+sponsorship\b",
            text,
        ):
            return self._fit_to_options("No", question, "intent:sponsorship_required", "intent-map")
        if re.search(r"\bvisa\s+type\b|\bvisa\s+status\b|\btype\s+of\s+visa\b", text):
            return self._fit_to_options("Other", question, "intent:visa_type", "intent-map")
        return None

    def _resolve_prior_employer(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        """Resolves prior-employer & interview-cooldown screening questions (always No/NA)."""
        if re.search(
            r"\bcontinue\s+(?:these|those|this|such|other)\s+roles?\s+(?:if|while)\s+employed\b",
            text,
        ):
            return self._fit_to_options("No", question, "intent:conflict_continue_roles", "intent-map")
        if re.search(
            r"\b(?:i\s+)?currently\s+work\s+(?:at|for)\s+(?:microsoft|linkedin)\b|"
            r"\b(?:microsoft|linkedin)\s*-\s*(?:full\s+time\s+employee|employee|intern|contingent\s+worker|agency\s+temp|business\s+guest|vendor|contractor|joint\s+venture)\b",
            text,
        ):
            return self._fit_to_options("No", question, "intent:prior_employer", "intent-map")
        if re.search(r"\b(?:ex|former)[-\s]+(?:\w+\s+)?employee\b|\bemployee\s+id\b", text):
            wants_na = not question.options and bool(
                re.search(
                    r"\bmention\s+n/?a\b|\bprovide\s+(?:your\s+)?(?:\w+\s+)?employee\s+id\b|\bif\s+no\b",
                    text,
                )
            )
            return self._fit_to_options(
                "NA" if wants_na else "No",
                question,
                "intent:prior_employer_na" if wants_na else "intent:prior_employer",
                "intent-map",
            )
        if re.search(
            r"\bhow\s+many\s+years\b|\bcurrent\s+employer\b|\bare\s+you\s+(?:currently\s+)?employed\b|"
            r"\bwilling\s+to\s+attend\b|\bcomfortable\s+(?:with\s+)?attending\b|\bavailable\s+for\b",
            text,
        ):
            return None
        prior_interview = bool(
            re.search(
                r"\b(?:appeared\s+(?:for|in)|attended|undergone|taken)\s+(?:an?\s+|any\s+)?interview\b|"
                r"\binterviewed\s+(?:with|at|by|for)\b",
                text,
            )
            and re.search(
                r"\b(?:ever|before|previously|last\s+\d+|past\s+\d+|earlier)\b",
                text,
            )
        )
        if prior_interview:
            return self._fit_to_options("No", question, "intent:prior_interview", "intent-map")
        if re.search(
            r"\bpreviously\s+applied\s+(?:to|for|at)\b|\bapplied\s+(?:to|at|for)\s+.*?\bbefore\b",
            text,
        ):
            return self._fit_to_options("No", question, "intent:prior_application", "intent-map")
        if not re.search(
            r"\b(?:employed\s+(?:with|by|at|in)|worked\s+(?:with|by|at|for)|work\s+for)\b|"
            r"\b(?:ex|former)[-\s]+employee\b",
            text,
        ):
            return None
        if not re.search(
            r"\b(?:ever|before|previously|in\s+the\s+past|subsidiaries)\b|"
            r"\b(?:ex|former)[-\s]+employee\b",
            text,
        ):
            return None
        return self._fit_to_options("No", question, "intent:prior_employer", "intent-map")

    @staticmethod
    def _int_to_words(n: int) -> str:
        """Convert 0 <= n <= 999 into lowercase English words for letter-count attention checks."""
        ones = (
            "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
            "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
            "seventeen", "eighteen", "nineteen",
        )
        tens = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
        if n < 20:
            return ones[n]
        if n < 100:
            rem = n % 10
            return tens[n // 10] + (ones[rem] if rem else "")
        rem = n % 100
        return ones[n // 100] + "hundred" + (AnswerEngine._int_to_words(rem) if rem else "")

    def _resolve_attention_check(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        """Resolves anti-bot letter-counting checks like 'How many E's are in 17?'."""
        m = re.search(
            r"\bhow\s+many\s+['\"]?([a-z])(?:'?s)?\s+(?:are\s+)?(?:there\s+)?in\s+"
            r"(?:the\s+word\s+)?['\"]?([a-z0-9]+)['\"]?\s*\??$",
            text,
        )
        if not m:
            return None
        letter, raw_target = m.group(1), m.group(2)
        if raw_target.isdigit():
            val = int(raw_target)
            if val > 999:
                return None
            word = self._int_to_words(val)
        else:
            word = raw_target
        return self._fit_to_options(str(word.count(letter)), question, "intent:attention_check", "intent-map")

    def _resolve_authorized_to_work(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        """Resolves legal work authorization only for India (or unspecified local postings)."""
        if self._is_unverified_foreign_work_auth(text):
            return None
        if re.search(
            r"\brequire\s+(?:.*?\b)?sponsorship\b|"
            r"\bneed\s+(?:.*?\b)?sponsorship\b|"
            r"\bsponsorship\s+for\s+(?:employment\s+)?visa\b|"
            r"\bvisa\s+sponsorship\b",
            text,
        ):
            return self._fit_to_options("No", question, "intent:sponsorship_required", "intent-map")
        if re.search(
            r"\b(?:legally\s+)?authorized\s+to\s+work\b|"
            r"\blegal\s+right\s+to\s+work\b|"
            r"\bwork\s+authorization\b|"
            r"\beligible\s+to\s+work\s+in\b",
            text,
        ):
            return self._fit_to_options("Yes", question, "intent:work_authorized", "intent-map")
        return None

    def _resolve_pf(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        """Resolves Provident Fund (PF / UAN) coverage questions."""
        if re.search(r"\b(?:pf|provident\s+fund|uan)\b", text):
            return self._fit_to_options("Yes", question, "intent:provident_fund", "intent-map")
        return None

    def _resolve_courses_certifications(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        """Resolves questions about completed GenAI/AI/Agentic courses or training."""
        if re.search(r"\b(?:courses?|certifications?|trainings?)\b", text) and re.search(
            r"\b(?:genai|ai|agentic|llm|machine\s+learning|python)\b", text
        ):
            ans = "Yes, completed comprehensive courses and certifications in Generative AI, LLM Application Engineering, and Agentic Architectures."
            return self._fit_to_options(ans, question, "intent:ai_courses", "intent-map")
        return None

    def _resolve_data_quality_experience(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        """Resolves experience with raw/imperfect datasets, data cleaning, validation."""
        if re.search(r"\b(?:raw|imperfect)\s+datasets?\b|\bdata\s+cleaning\b", text) and re.search(
            r"\b(?:validation|combining|quality|assessment)\b", text
        ):
            return self._fit_to_options("Yes, extensively", question, "intent:data_cleaning", "intent-map")
        return None

    def _resolve_future_goals(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        """Resolves 2-year or career path questions."""
        if re.search(r"where\s+(?:do\s+you\s+)?(?:want|see\s+yourself)\s+to\s+be\s+in\s+\d+\s+years?", text):
            ans = (
                "In 2 years, I aim to lead full-stack and AI product engineering initiatives, "
                "designing scalable distributed architectures. This role directly fits by letting me "
                "build high-impact production systems and deepen my core backend and systems expertise."
            )
            return self._fit_to_options(ans, question, "intent:future_goals", "intent-map")
        return None

    def _resolve_peer_description(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        """Resolves coworker description questions."""
        if re.search(r"how\s+do\s+people\b.*describe\s+you|how\s+would\s+(?:your\s+)?(?:colleagues|peers|manager)\s+describe\s+you", text):
            return self._fit_to_options("Gets things done without being told twice", question, "intent:peer_description", "intent-map")
        return None

    def _resolve_pincode(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        """Resolves pincode / postal code questions (Bengaluru home: 560060)."""
        if re.search(r"\b(?:pincode|pin\s*code|postal\s*code|zip\s*code)\b", text):
            return self._fit_to_options("560060", question, "intent:pincode", "intent-map")
        return None

    def _resolve_consent(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        """Resolves terms consent / I consent checkboxes or text."""
        if re.search(r"^\s*confirmed\s*$", text):
            return self._fit_to_options("Confirmed", question, "intent:confirmed", "intent-map")
        if re.search(r"^\s*not\s+applicable\s*$", text) or re.search(r"\bnot\s+applicable\b", text):
            return self._fit_to_options("Not Applicable", question, "intent:not_applicable", "intent-map")
        if re.search(r"\b(?:i\s*consent|consent\s+to|agree\s+to\s+terms|understand\s+and\s+provide\s+consent|provide\s+consent)\b", text) or (
            re.search(r"\b(?:interview|session)\s+may\s+be\s+recorded\b", text)
            and any("consent" in o.lower() for o in (question.options or []))
        ):
            if any("understand and provide consent" in o.lower() for o in (question.options or [])):
                hit = self._fit_to_options("I understand and provide consent", question, "intent:consent", "intent-map")
                if hit is not None:
                    return hit
            return self._fit_to_options("I consent", question, "intent:consent", "intent-map") or self._fit_to_options("Yes", question, "intent:consent", "intent-map")
        if re.search(r"\b(?:allowing\s+.*to\s+contact\s+me|contact\s+me\s+about\s+future\s+(?:job\s+)?opportunities)\b", text):
            return self._fit_to_options("Yes", question, "intent:contact_consent", "intent-map")
        return None

    def _resolve_founding_engineer(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        """Resolves interest in working with founders as early/founding engineer, taking repo to live users."""
        if re.search(r"\b(?:founding\s*engineer|first\s*engineers?\s+on\s+a\s+product|empty\s*repo|stay\s+along\s+with\s+founders)\b", text):
            return self._fit_to_options("Yes", question, "intent:founding_engineer", "intent-map")
        return None

    def _resolve_flutter(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        """Resolves Flutter app store publishing questions (candidate is web/backend)."""
        if re.search(r"\b(?:flutter\s*app|published.*flutter)\b", text):
            return self._fit_to_options("No", question, "intent:flutter_app", "intent-map")
        return None

    def _resolve_time_series(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        """Resolves classical statistical time-series forecasting questions (ARIMA, SARIMA, SARIMAX)."""
        if re.search(r"\b(?:time[-\s]*series|arima|sarima|sarimax)\b", text):
            opts = list(question.options or [])
            if any("skip" in o.lower() for o in opts):
                return self._fit_to_options("Skip this question", question, "intent:time_series", "intent-map")
            return self._fit_to_options("No", question, "intent:time_series", "intent-map")
        return None

    def _resolve_agentic_coding(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        """Resolves use of agentic coding tools (Claude Code, Cursor, Codex, etc.)."""
        if re.search(r"\b(?:how\s+(?:many|much)\s+(?:years?|yrs?|months?)|number\s+of\s+(?:years?|months?))\b", text):
            return None
        if re.search(r"\b(?:agentic\s*coding\s*tool|cursor|claude\s*code|codex|agents?\s+produce.*code)\b", text):
            return self._fit_to_options("Yes", question, "intent:agentic_coding", "intent-map")
        return None

    def _resolve_shipped_production_feature(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        """Resolves shipping production features end-to-end within recent timeframe."""
        if re.search(
            r"shipped.*production\s+feature.*end-to-end"
            r"|end-to-end.*last\s+\d+\s+months?.*seeing\s+it\s+live"
            r"|independently\s+(?:developed|built|shipped)\s+and\s+delivered\s+a?\s*(?:software\s+)?(?:project|feature|system|application).*production",
            text,
        ):
            return self._fit_to_options("Yes", question, "intent:shipped_production_feature", "intent-map")
        return None

    def _resolve_ai_product_prds(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        """Resolves writing PRDs, user stories, acceptance criteria for AI-powered products."""
        if re.search(r"\b(?:prds?|user\s+stories|acceptance\s+criteria)\b", text) and re.search(r"\b(?:ai|ai-powered|genai|llm)\b", text):
            return self._fit_to_options("Yes", question, "intent:ai_product_prds", "intent-map")
        return None

    def _resolve_ai_tradeoffs(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        """Resolves trade-offs between latency, accuracy, and inference cost in production AI."""
        if re.search(r"\b(?:trade[-\s]*offs?)\b", text) and re.search(r"\b(?:latency|accuracy|inference\s*cost)\b", text):
            return self._fit_to_options("Yes", question, "intent:ai_tradeoffs", "intent-map")
        return None

    def _resolve_launched_ai_product(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        """Resolves launching Generative AI or Agentic AI products into production."""
        if re.search(r"\blaunched.*(?:generative\s+ai|agentic\s+ai).*product.*production\b", text):
            ans = (
                "Yes, I designed and deployed production Generative AI and Agentic workflows at SahioNext "
                "for the Tulkka platform, including lesson evaluation engines with Gemini and LangGraph, "
                "semantic search pipelines with pgvector/Qdrant, and Redis semantic caching."
            )
            return self._fit_to_options(ans, question, "intent:launched_ai_product", "intent-map")
        return None

    def _resolve_joining_date(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        """Resolves earliest available joining date or immediate-join availability."""
        if question.options and re.search(
            r"\b(?:can|are)\s+you\s+(?:able\s+to\s+)?join\s+(?:immediately|asap|right\s+away)\b|"
            r"\bable\s+to\s+join\s+immediately\b",
            text,
        ):
            return self._fit_to_options("Yes", question, "intent:joining_date", "intent-map")
        if re.search(r"\bearliest\s+(?:available\s+)?joining\s+date\b|\bjoining\s+date\b", text):
            from datetime import datetime
            today_str = datetime.now().strftime("%d/%m/%Y")
            if re.search(r"\bdd[/-]mm[/-]yyyy\b", text):
                return self._fit_to_options(today_str, question, "intent:joining_date", "intent-map")
            if question.options:
                return self._fit_to_options("Immediately", question, "intent:joining_date", "intent-map") or self._fit_to_options(today_str, question, "intent:joining_date", "intent-map")
            return ResolvedAnswer(today_str, "intent:joining_date", "intent-map")
        return None

    def _resolve_verified_resume(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        """Resolves third-party digitally signed and verified resume questions."""
        if re.search(r"\bdigitally\s+signed(?:\s+and\s+verified)?\s+resume\b", text):
            return self._fit_to_options("No, I don't have one", question, "intent:verified_resume", "intent-map")
        return None

    def _resolve_primary_experience_area(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        """Resolves questions asking for the area candidate has most/primary experience in."""
        if re.search(r"\b(?:what\s+area\s+have\s+you\s+most\s+experience\s+in|area\s+(?:do\s+)?you\s+have\s+most\s+experience|primary\s+area\s+of\s+experience)\b", text):
            # Check profile context or fallback to options
            is_ai_profile = any("ai" in str(k).lower() for k in self.profile_answers.keys()) if self.profile_answers else False
            pref = "AI/ML" if is_ai_profile else "Full-stack"
            return self._fit_to_options(pref, question, "intent:primary_experience_area", "intent-map")
        return None

    def _resolve_market_compensation(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        """Resolves openness to compensation based on market standards, skills, experience, and performance."""
        if re.search(r"\b(?:compensation|salary)\s+based\s+on\s+market\s+standards\b", text) or (
            re.search(r"\bopen\s+to\s+considering\s+compensation\b", text) and re.search(r"\bmarket\s+standards\b", text)
        ):
            return self._fit_to_options("Yes", question, "intent:market_compensation", "intent-map")
        return None

    def _resolve_external_form_acknowledgement(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        """Affirm radio acknowledgements asking candidates to also submit an external JD Google/application form.

        Never claim a form has ALREADY been submitted/completed without verified proof.
        """
        has_yes_no = question.options and (
            any(self._polarity(_normalise(o)) is True for o in question.options)
            and any(self._polarity(_normalise(o)) is False for o in question.options)
        )
        if not (has_yes_no or question.kind == "radio"):
            return None
        if re.search(r"\b(?:test\s*score|percentile|assessment\s*link|enter\s+the\s+url|paste)\b", text):
            return None
        if self._is_prior_form_submission_question(text):
            return None
        if re.search(
            r"\b(?:google\s*form|only\s+submissions\s+via|submit\s+both|"
            r"(?:form|url|link)\s+mentioned\s+in\s+(?:the\s+)?jd)\b",
            text,
        ):
            return self._fit_to_options("Yes", question, "intent:external_form_acknowledgement", "intent-map")
        return None

    def _resolve_work_schedule(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        """Accept 6-day / Mon-Sat workweek questions cleanly without loosening shift/pay gates."""
        if re.search(r"\b(?:overnight|night\s*shift|rotational\s*shift|\$\d+)\b", text):
            return None
        if re.search(
            r"\b(?:6|six)\s*[-\s]*days?\b.*\b(?:setup|week|working|work|mon\s*[-–to]+\s*sat)\b"
            r"|\bmon\s*[-–to]+\s*sat\b",
            text,
        ):
            return self._fit_to_options("Yes", question, "intent:work_schedule_6day", "intent-map")
        return None

    def _resolve_referral_source(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        """Resolve 'How did you hear about this position?' against portal/source options."""
        if not re.search(r"\bhow\s+did\s+you\s+hear\s+about\b|\bsource\s+of\s+application\b", text):
            return None
        for preferred in ("LinkedIn", "Job Portal", "Job Board", "Online", "Career Site", "Others"):
            fitted = self._fit_to_options(preferred, question, "intent:referral_source", "intent-map")
            if fitted is not None and (not question.options or preferred.lower() in fitted.value.lower()):
                return fitted
        return None

    def _resolve_nationality(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        """Resolve standalone Nationality / Country of Citizenship questions."""
        if not re.fullmatch(r"(?:what\s+is\s+(?:your\s+)?)?nationality[ ?!*]*", text):
            return None
        for candidate_val in ("India", "Indian"):
            fitted = self._fit_to_options(candidate_val, question, "intent:nationality", "intent-map")
            if fitted is not None and (not question.options or candidate_val.lower() in fitted.value.lower()):
                return fitted
        return None

    def _resolve_availability_notice(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        """Resolve compact 'Availability/Notice' selectors to Immediate / 0 days."""
        if not re.fullmatch(r"availability\s*/?\s*notice(?:\s*period)?[ ?!*]*", text):
            return None
        notice = next((e for e in self.entries if e.pattern == "notice period"), None)
        is_immediate = notice is None or bool(re.fullmatch(r"0\s*(?:days?)?|immediate(?:ly)?", _normalise(notice.answer)))
        if not is_immediate and notice is not None:
            return self._fit_to_options(notice.answer, question, "notice:availability", notice.source)
        for cand in ("Immediate", "Immediately", "0 days"):
            fitted = self._fit_to_options(cand, question, "intent:availability_immediate", "intent-map")
            if fitted is not None and (not question.options or cand.lower() in fitted.value.lower()):
                return fitted
        return None

    def _resolve_skill_set(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        """Resolve generic 'Skill Set' text fields from configured technical skills."""
        if question.options or not re.fullmatch(r"(?:your\s+)?(?:skill\s*set|key\s*skills?|technical\s*skills?)[ ?!*]*", text):
            return None
        preferred_patterns = (
            "skill set",
            "top technical skills",
            "please list down the technical skills you have exposure to",
            "technical skills",
            "key skills",
        )
        for pat in preferred_patterns:
            top = next((e for e in self.entries if e.pattern == pat and e.answer), None)
            if top is not None:
                return ResolvedAnswer(top.answer, "intent:skill_set", top.source)
        fallback = next(
            (e for e in self.entries if e.regex is None and "technical skills you have exposure to" in e.pattern and e.answer),
            None,
        )
        if fallback is not None:
            return ResolvedAnswer(fallback.answer, "intent:skill_set", fallback.source)
        return None

    def _resolve_skill_checklist(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        """Pick all truthful claimed-skill options on multi-select tech checklists."""
        if question.kind != "checkbox" or len(question.options or ()) < 2:
            return None
        if re.search(r"\b(?:city|cities|location|relocat|shift|consent|terms|gender|notice)\b", text):
            return None
        negative_catchalls = {"none", "none of the above", "skip", "skip this", "skip this question", "n/a", "na", "prefer not to answer", "prefer not to say"}
        selected: list[str] = []
        for opt in question.options:
            opt_norm = _normalise(opt)
            if not opt_norm or opt_norm in negative_catchalls:
                continue
            positive, _ = self._skill_tenure_in(opt)
            if positive:
                selected.append(opt)
        if selected:
            return ResolvedAnswer(" || ".join(selected), "intent:skill_checklist", "intent-map")
        return None

    def _resolve_motivation(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        # Job-change questions have their own configured answers — never
        # let the motivation template speak for why the candidate is leaving.
        if re.search(
            r"look(?:ing)?\s+for\s+(?:a\s+)?change|\bleav|\bresign|\bquit\b|"
            r"notice\s+period|reliev|why\s+did\s+you\s+leave|reason\s+for\s+(?:leaving|change)",
            text,
        ):
            return None
        if not re.search(
            r"why\s+(?:do\s+you\s+want\s+(?:to\s+(?:work|join|apply)|this|the)|"
            r"are\s+you\s+interested|should\s+we\s+hire|"
            r"do\s+you\s+want\s+to\s+(?:work|join)|are\s+you\s+a\s+good\s+fit)|"
            r"what\s+(?:made|prompted|motivated)\s+you\s+(?:to\s+)?apply|"
            r"what\s+interests\s+you|what\s+(?:excites|attracts|motivates)\s+you|"
            r"why\s+(?:this|the)\s+(?:role|position|job|opportunity|company)|"
            r"why\s+us\b|cover\s*letter",
            text,
        ):
            return None
        # Company as named in the question ("... at Vena Solutions?").
        company = ""
        m = re.search(
            r"\bat\s+([A-Z][\w&.,'\-]*(?:\s+[A-Z][\w&.,'\-]*){0,4})",
            question.text or "",
        )
        if m:
            company = m.group(1).strip().strip(".,?")
        if company and len(company) > 40:
            company = ""
        # Top verified skills by tenure — facts only, no invented domains.
        ranked = sorted(
            ((s, float(y)) for s, y in (self.experience.skills or {}).items()),
            key=lambda pair: (-pair[1], pair[0]),
        )
        top = [s for s, y in ranked if y > 0][:4]
        total = None
        try:
            if self.experience.total_years is not None:
                total = _format_years(float(self.experience.total_years))
        except (TypeError, ValueError):
            total = None
        if not top or total is None:
            return None
        at = f" at {company}" if company else ""
        skills = ", ".join(top)
        value = (
            f"I'm excited about this opportunity{at} because it aligns with "
            f"my experience: {total} years building software with {skills}. "
            f"I enjoy solving hard product problems end-to-end and would "
            f"love to bring that to your team."
        )
        fitted = self._fit_to_options(value, question, "intent:motivation", "intent-map")
        if fitted is not None:
            log.info("answers.motivation", question=question.text[:120], company=company[:40])
        return fitted

    def _resolve_experienced_yes(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        # Yes/No skill questions across recruiter framings: "experienced in",
        # "have you built/deployed X", "have you worked with X". Known skill
        # with tenure -> Yes; known-zero skill -> No; unknown -> review.
        # (Run 504: two LangGraph/RAG Yes/No questions went unanswered and the
        # submit still succeeded — the answers must come from the map.)
        # Quantity interrogatives ("how long/many", "number of years") belong
        # to the tenure-number stage below, never to a Yes/No answer.
        if re.search(r"\bhow\s+(many|much|long)\b|\bnumber\s+of\s+", text):
            return None
        if not question.options and re.match(r"^\s*(?:what|tell\s+us\s+what)\s+(?:is|are)\s+your\s+experience\b", text):
            return None
        if re.search(r"\bci\s*/\s*cd\s+pipelines?\b", text) and re.search(r"\b(?:built|maintained|deployed|created)\b", text):
            return self._fit_to_options("Yes", question, "intent:cicd_pipelines", "intent-map")
        m = re.search(
            r"\b(?:experienc(?:ed|e)\s+(?:in|with|on)|familiar\s+with|comfortable\s+(?:working\s+)?with)\s+(.+?)\s*\??$",
            text,
        )
        if not m and not re.search(
            r"\bhave\s+you\s+(?:personally\s+|ever\s+|previously\s+|independently\s+|successfully\s+)?"
            r"(?:built|maintained|deployed|developed|implemented|shipped|improved|created|designed|architected|"
            r"worked\s+(?:with|on)|used|been\s+working\s+(?:with|on))\b|"
            r"\b(?:having|do\s+you\s+have)\s+knowledge\s+(?:about|of|in)\b",
            text,
        ):
            # Also evaluate declarative binary Yes/No skill bullets (e.g. "• Strong proficiency in Python")
            opts = list(question.options or [])
            has_yes = any(self._polarity(_normalise(o)) is True for o in opts)
            has_no = any(self._polarity(_normalise(o)) is False for o in opts)
            stripped = text.lstrip("•-*·▪▸ ").strip()
            if (
                question.kind in {"radio", "select"}
                and has_yes
                and has_no
                and not re.search(r"\b(?:years?|yrs?|months?|mos?|when|where|which|what)\b", stripped)
                and (
                    text.startswith(("•", "·", "▪", "▸"))
                    or re.search(
                        r"\b(?:strong\s+(?:proficiency|knowledge|understanding|capabilities)|"
                        r"experience\s+with|rest\s+api\s+development|"
                        r"practical\s+understanding|exposure\s+to|familiarity\s+with)\b",
                        stripped,
                    )
                )
            ):
                return self._resolve_declarative_binary(stripped, question)
            return None
        frag = ((m.group(1) if m else text) or "").strip()
        if not frag or len(frag) > 200:
            return None
        saw_zero = False
        for skill, years in (self.experience.skills or {}).items():
            phrase = _normalise(skill)
            if not phrase:
                continue
            if phrase in {"api", "apis", "azure"} and re.search(
                r"\b(?:api\s+gateways?|api\s+management|apigee|kong|apim|layer\s*7)\b",
                text,
            ):
                continue
            if _contains_word(frag, phrase) or _contains_word(text, phrase):
                try:
                    skill_years = float(years)
                except (TypeError, ValueError):
                    return None
                if skill_years <= 0:
                    saw_zero = True
                    continue
                fitted = self._fit_to_options("Yes", question, f"experienced:{phrase}", "skill-map")
                if fitted is not None:
                    log.info("answers.experienced_yes", question=question.text[:120], skill=phrase[:40])
                return fitted
        if saw_zero:
            fitted = self._fit_to_options("No", question, "experienced:zero-skill", "skill-map")
            if fitted is not None:
                log.info("answers.experienced_no", question=question.text[:120])
            return fitted
        return None

    def _resolve_declarative_binary(
        self, stripped: str, question: ScreeningQuestion
    ) -> ResolvedAnswer | None:
        """Resolve binary Yes/No requirement statements against claimed/zero/unclaimed skills."""
        pos_hit: str | None = None
        zero_hit: str | None = None

        for skill, years in (self.experience.skills or {}).items():
            phrase = _normalise(skill)
            if not phrase or not _contains_word(stripped, phrase):
                continue
            try:
                skill_years = float(years)
            except (TypeError, ValueError):
                continue
            if skill_years > 0:
                pos_hit = pos_hit or phrase
            else:
                zero_hit = zero_hit or phrase

        if not zero_hit:
            for item in (getattr(self.experience, "unclaimed_no", None) or ()):
                phrase = _normalise(item)
                if phrase and _contains_word(stripped, phrase):
                    zero_hit = phrase
                    break

        if not pos_hit:
            for item in (getattr(self.experience, "unclaimed_yes", None) or ()):
                phrase = _normalise(item)
                if phrase and _contains_word(stripped, phrase):
                    pos_hit = phrase
                    break

        is_disjunction = bool(re.search(r"\b(?:and\s*/\s*or|or)\b|/", stripped))
        if zero_hit and not (is_disjunction and pos_hit):
            return self._fit_to_options("No", question, f"declarative:zero:{zero_hit}", "skill-map")
        if pos_hit:
            return self._fit_to_options("Yes", question, f"declarative:yes:{pos_hit}", "skill-map")
        return None

    def _resolve_tenure_comparison(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        """Compare the requested threshold with total or named-skill tenure."""
        if re.search(r"\bhow\s+(?:many|much)\b", text):
            return None
        if re.search(r"\b\d+(?:\.\d+)?\s*(?:to|-|–)\s*\d+(?:\.\d+)?\s*(?:years?|yrs?|months?|exp)\b", text):
            return None
        m = re.search(
            r"\b(?:(more\s+than|over|above|greater\s+than|at\s+least|minimum(?:\s+of)?|atleast)\s+"
            r"(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*(?:\+|\s+or\s+more)?)\s*(years?|yrs?|months?|exp)(?:\s+or\s+more)?\b",
            text,
        )
        if m:
            operator, amount, plus_amount, unit = m.groups()
            if not operator and not plus_amount and not re.search(r"\+|\bor\s+more\b", m.group(0)):
                m = None
            else:
                threshold = float(amount or plus_amount)
        if m is None:
            m = re.search(
                r"\b(?:do you have|have you got)\s+(\d+(?:\.\d+)?)\s*(years?|yrs?|months?)\s+of\s+(?:experience|exp)\b",
                text,
            )
            if m is None:
                return None
            amount, unit = m.groups()
            threshold = float(amount)
            operator = None
        total = self.experience.total_years
        inferred_tenure = False
        if re.search(r"\b(?:in|with|using|on|as)\s+\w", text[m.end():]):
            skill_tenure = self._resolve_experience(text, ScreeningQuestion(text, "text"))
            if skill_tenure is None:
                return None
            inferred_tenure = (
                skill_tenure.matched_pattern.startswith("experience:unlisted_default")
                or skill_tenure.matched_pattern in {"experience:default", "experience:total_fallback"}
            )
            total = float(skill_tenure.value)
        if total is None:
            return None
        if unit.startswith("month"):
            threshold /= 12
        exclusive = " ".join((operator or "").split()) in {"more than", "over", "above", "greater than"}
        meets_threshold = total > threshold if exclusive else total >= threshold
        want = "Yes" if meets_threshold else "No"
        pattern = f"tenure-compare:{threshold:g}"
        if inferred_tenure:
            pattern = f"tenure-compare:inferred:{threshold:g}"
        fitted = self._fit_to_options(want, question, pattern, "tenure-map")
        if fitted is not None:
            log.info("answers.tenure_comparison", question=question.text[:120],
                     threshold=threshold, total=total, value=want)
        return fitted

    def _resolve_self_describe(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        """"Which best describes your experience ...?" seniority gradients
        (run 571 #94). The named area must be a mapped skill with real
        tenure; then pick the strongest option that does NOT claim
        lead-level work (guide architecture, review others, mentor, manage,
        lead a team). Never understates to junior ("need guidance") when
        tenure supports independent delivery, never overstates to lead.
        Unknown/zero skills and lead-only option sets stay in review."""
        if not re.search(
            r"\bwhich\b.{0,20}\bbest\b.{0,20}\bdescrib|\bbest\b.{0,20}\bdescrib|\bselect\b.{0,30}\bstatement\b",
            text,
        ):
            return None
        opts = list(question.options or [])
        if len(opts) < 2:
            return None
        area = re.sub(r"^.*describes?\s+(?:your\s+)?", "", text).strip(" ?")
        if not area or len(area) > 80:
            return None
        known_years: float | None = None
        for skill, years in (self.experience.skills or {}).items():
            phrase = _normalise(skill)
            if phrase and _contains_word(area, phrase):
                try:
                    known_years = float(years)
                except (TypeError, ValueError):
                    return None
                break
        if known_years is None or known_years <= 0:
            return None
        lead_marks = (
            "guide architecture", "review other", "mentor", "manage",
            "lead the", "lead a", "leadership",
        )
        indep_marks = (
            "independently", "own", "plan", "build", "test", "deploy",
            "end-to-end", "end to end", "deliver",
        )
        best: str | None = None
        best_score = -1
        for opt in opts:
            low = opt.lower()
            if any(m in low for m in lead_marks):
                continue
            score = sum(1 for m in indep_marks if m in low)
            if score > best_score:
                best, best_score = opt, score
        if best is None:
            log.info("answers.self_describe_lead_only", question=question.text[:120])
            return None
        fitted = self._fit_to_options(best, question, "intent:self_describe", "intent-map")
        if fitted is not None:
            log.info("answers.self_describe", question=question.text[:120],
                     value=best[:60])
        return fitted

    def _resolve_presence_no(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        """"Are you currently based in Gurgaon?" asked from the home city.
        The home-city-scoped KB keys must never answer Yes for any city
        (anti-lie rule), but "No" is the truthful Yes/No answer for a
        known-foreign hub — routing it to review burns the application
        (run 569 #73). Free-text variants ("which city...?") still get the
        configured home city, never a bare No."""
        opts = list(question.options or [])
        opt_norms = {_normalise(o) for o in opts}
        if _normalise(text).rstrip(" ?:*") in {"location", "current location"} and {"local", "outstation"} <= opt_norms:
            return self._fit_to_options("Local", question, "intent:local_location", "intent-map")
        if not re.search(
            r"\bbased\s+(?:in|out\s+of)\b|\bcurren\w*\s+(?:based|located|residing|living)\b|"
            r"\bresiding\s+in\b|\blocated\s+in\b|\blive\s+in\b|\bstaying\s+in\b|"
            r"\bcurren\w*\s+in\b",
            text,
        ):
            return None
        if _job_place_is_home(text, self.home_location):
            return None
        opts = list(question.options or [])
        if opts:
            has_yes = any(self._polarity(_normalise(o)) is True for o in opts)
            has_no = any(self._polarity(_normalise(o)) is False for o in opts)
            if has_yes or has_no:
                fitted = self._fit_to_options("No", question, "intent:presence_foreign_no", "intent-map")
                if fitted is not None:
                    log.info("answers.presence_foreign_no", question=question.text[:120])
                return fitted
            return None
        if not self.home_city:
            return None
        fitted = self._fit_to_options(self.home_city, question, "intent:presence_foreign_city", "intent-map")
        if fitted is not None:
            log.info("answers.presence_foreign_city", question=question.text[:120])
        return fitted

    def _resolve_experience(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        config = self.experience
        if not _EXPERIENCE_INTENT.search(text):
            return None

        if re.search(r"\bproduct\s+(?:management|ownership|manager|owner)\b", text):
            return self._fit_to_options("0", question, "experience:product_management", "experience-map")

        def fit_years(years: float, pattern: str) -> ResolvedAnswer | None:
            if not question.options and re.search(r"\b(?:(?:how many|number of)\s+months?|in months)\b", text):
                years *= 12
            return self._fit_to_options(_format_years(years), question, pattern, "experience-map")

        if _TOTAL_EXPERIENCE_INTENT.search(text) and config.total_years is not None:
            return fit_years(config.total_years, "experience:total")

        matched: list[tuple[str, float]] = []
        for skill, years in (config.skills or {}).items():
            phrase = _normalise(skill)
            if phrase and _contains_word(text, phrase):
                matched.append((phrase, float(years)))

        if matched:
            generic = {"automation", "testing", "qa", "software", "engineering", "development"}
            specific = [
                pair for pair in matched
                if pair[0] not in generic
            ]
            if specific:
                if not re.search(r"\bor\b|/", text) and any(
                    skill not in generic
                    and _contains_word(text, skill)
                    and not any(_contains_word(phrase, skill) for phrase, _ in specific)
                    for skill in getattr(config, "listed_skills", ())
                ):
                    return None
                matched = specific
            else:
                subject = re.search(
                    r"\b(?:experience|exp)\s+(?:do you have\s+)?(?:in|with|of|using|on)\s+(.+?)[?.!]*$",
                    text,
                ) or re.search(r"\b(?:years?|yrs?|months?)\s+(?:of\s+)?(.+?)\s+(?:experience|exp)\b", text)
                general_terms = generic | {"and", "or", "test", "manual", "quality", "assurance", "hands", "on"}
                if subject and set(re.findall(r"\w+", subject[1])) - general_terms:
                    return None
            matched.sort(key=lambda pair: len(pair[0]), reverse=True)
            longest = matched[0][0]
            values = [years for phrase, years in matched if phrase == longest or not _contains_word(longest, phrase)]
            strategy = (config.multi_skill_strategy or "max").lower()

            if strategy == "min":
                value = min(values)
            elif strategy == "avg":
                value = round(sum(values) / len(values), 1)
            else:
                value = max(values)

            if config.total_years is not None:
                value = min(value, config.total_years)

            log.info("answers.experience_map", skills=[phrase for phrase, _ in matched][:6], strategy=strategy, value=value)
            return fit_years(value, f"experience:{longest}")

        # A matching job title cannot establish unlisted skill or role tenure.
        # Only a generic total-experience or standalone "relevant work experience"
        # question (naming no unlisted skill) can use the configured figure.
        if re.fullmatch(
            r"(?:how (?:many|much) (?:years?|yrs?|months?) (?:of )?)?"
            r"(?:relevant\s+)?"
            r"(?:work |professional |overall |total )?(?:experience|exp)"
            r"(?: do you(?: currently)? have)?[ ?!*]*",
            text,
        ):
            if "relevant" in text:
                rel = next((e for e in self.entries if e.pattern == "relevant experience" and e.answer), None)
                if rel is not None:
                    num = _NUMBER.search(rel.answer)
                    if num:
                        return fit_years(float(num.group()), "experience:relevant")
            if config.total_years is not None:
                return fit_years(config.total_years, "experience:total")
        return None

    def _configured_ctc(self, which: str) -> float | None:
        """First numeric CTC value configured for expected/current."""
        for entry in self.entries:
            if which in entry.pattern and (
                "ctc" in entry.pattern or "salary" in entry.pattern or "pay" in entry.pattern
            ):
                m = _NUMBER.search(entry.answer or "")
                if m:
                    try:
                        return float(m.group())
                    except (TypeError, ValueError):
                        continue
        return None

    def _resolve_compensation(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        """Answer salary/CTC questions from the configured expected/current CTC.

        LinkedIn renders these as radio/select ("How much is your expected
        Salary?") where no experience pattern fires; without this stage they
        abort every otherwise-eligible application.
        """
        if not re.search(
            r"\b(?:ctc|cctc|ectc|salary|salaries|\bpay\b|package|packages|lakh|lakhs|lpa|compensation|stipend)\b",
            text,
        ):
            return None
        # Budget comparisons ("expected ... less than 30 lakhs?") are
        # Yes/No-shaped: compare the threshold against the configured
        # expected CTC instead of typing "7" into a Yes/No box (run 569
        # #79 also caught a "nit"-in-"opportunity" false positive here).
        m = re.search(
            r"\b(?:less\s+than|under|below|up\s*to|upto|within|max(?:imum)?|budget)\b"
            r"\s*(?:rs\.?|₹|inr)?\s*(\d+(?:\.\d+)?)\s*(?:lakh|lakhs|lpa)?",
            text,
        )
        if m and re.search(r"\bexpect", text):
            try:
                threshold = float(m.group(1))
            except (TypeError, ValueError):
                threshold = None
            exp_val = self._configured_ctc("expected")
            if threshold is not None and exp_val is not None:
                want_bool = "Yes" if exp_val <= threshold else "No"
                fitted = self._fit_to_options(
                    want_bool, question,
                    f"compensation:expected_le_{threshold:g}", "compensation-map",
                )
                if fitted is not None:
                    log.info("answers.compensation_compare",
                             question=question.text[:100],
                             expected=exp_val, threshold=threshold, value=want_bool)
                    return fitted

        if question.options and any(self._polarity(o) is True for o in question.options) and any(self._polarity(o) is False for o in question.options):
            if re.search(r"\b(?:yes\s*/\s*no|\(yes/no\))\b", text) and re.search(r"\b(?:current\s+ctc|ctc|salary|compensation)\b", text):
                return self._fit_to_options("Yes", question, "intent:ctc_consent", "intent-map")

        norm = text.lower()
        if any(m in norm for m in ("variable", "bonus", "incentive")) and "fixed" not in norm and "+" not in norm:
            want = "variable"
        elif any(m in norm for m in ("expected", "expectation", "looking for", "desired", "asking", "demand", "ectc")):
            want = "expected"
        elif any(m in norm for m in ("current", "present", "existing", "drawn", "in hand", "fixed", "cctc")):
            want = "current"
        else:
            want = "expected"
        for entry in self.entries:
            if want in entry.pattern and (
                "ctc" in entry.pattern or "salary" in entry.pattern or "pay" in entry.pattern
            ):
                if "pages additional questions" in entry.pattern or not _NUMBER.search(str(entry.answer or "")):
                    continue
                fitted = self._fit_to_options(entry.answer, question, entry.pattern, entry.source)
                if fitted is not None:
                    log.info(
                        "answers.compensation",
                        question=question.text[:100],
                        which=want,
                        value=entry.answer[:40],
                    )
                    self._record_hit(entry)
                    return fitted
        return None

    def _resolve_education(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        """Degree-completion questions. Verified from the resume: B.E., VTU 2023.

        Fires only when the question names a degree AND completion semantics.
        "What university did you attend?" has no completion verb -> review.
        Master-level degrees (MBA/Masters/M.Tech/PhD) resolve No — the user
        holds a B.E. only, and a fabricated postgraduate credential fails
        document verification worse than never applying. Bachelor-level and
        generic degree questions resolve Yes.
        """
        if re.fullmatch(r"(?:what\s+is\s+(?:your\s+)?)?(?:highest\s+)?educational\s+qualification\s*\??", text):
            for candidate in (
                "Computer Science or related",
                "B.E/B.Tech",
                "B.Tech/B.E.",
                "B.E. in Computer Science Engineering",
                "Bachelor",
            ):
                fitted = self._fit_to_options(candidate, question, "intent:education_qualification", "intent-map")
                if fitted is not None:
                    log.info("answers.education_qualification", question=question.text[:100], value=fitted.value)
                    return fitted
        if not re.search(
            r"\b(bachelor'?s?|master'?s?|mba|b\.?\s*e\b|b\.?\s*tech|btech|m\.?\s*tech|degree|graduat\w+)\b",
            text,
        ):
            return None
        if re.search(r"\bcurrently\s+pursuing\b", text) and not re.search(
            r"\bcomplet(?:ed|ing)\s+or\s+(?:are\s+(?:you\s+)?)?currently\s+pursuing\b|\bcompleted\b",
            text,
        ):
            fitted = self._fit_to_options("No", question, "intent:education_not_pursuing", "intent-map")
            if fitted is not None:
                log.info("answers.education_not_pursuing", question=question.text[:100])
                return fitted
            return None
        is_bg_check = bool(re.search(r"\bfrom\s+a?\s*(?:b\.?\s*tech|btech|b\.?\s*e\b|engineering)\b.*\bbackground\b", text))
        if not is_bg_check and not re.search(
            r"\b(complet\w*|finish\w*|earn\w*|obtain\w*|hold\w*|passed|have\s+(?:you\s+)?(?:completed|earned|finished))\b",
            text,
        ):
            return None
        if re.search(r"\b(mba|master'?s?|m\.?\s*tech|ph\.?\s*d|doctorate)\b", text) and not re.search(
            r"\b(bachelor'?s?|b\.?\s*e\b|b\.?\s*tech|undergraduate)\b", text
        ):
            fitted = self._fit_to_options("No", question, "intent:education_not_held", "intent-map")
            if fitted is not None:
                log.info("answers.education_not_held", question=question.text[:100])
                return fitted
            return None
        fitted = self._fit_to_options("Yes", question, "intent:education_completed", "intent-map")
        if fitted is not None:
            log.info("answers.education_completed", question=question.text[:100])
            return fitted
        return None

    # Framing words that never name the skill itself. If the captured
    # fragment holds nothing else ("hands-on experience building X"), the
    # whole question is scanned for claimed skills instead.
    _SKILL_FILLER = frozenset({
        "hands", "hand", "on", "relevant", "any", "professional", "working",
        "building", "developing", "using", "similar", "related", "strong",
    })

    def _skill_tenure_in(self, fragment: str) -> tuple[bool, bool]:
        """(has_positive, has_zero) for mapped skills named in ``fragment``."""
        low = _normalise(fragment)
        if not low:
            return False, False
        positive = zero = False
        for skill, years in (self.experience.skills or {}).items():
            phrase = _normalise(skill)
            if not phrase or not _contains_word(low, phrase):
                continue
            try:
                claimed = float(years or 0)
            except (TypeError, ValueError):
                continue
            if claimed > 0:
                positive = True
            else:
                zero = True
        if not zero and not positive:
            positive = any(_contains_word(low, skill) for skill in getattr(self.experience, "listed_skills", ()))
        return positive, zero

    def _resolve_skill_absence(self, text: str, question: ScreeningQuestion) -> ResolvedAnswer | None:
        """"Do you have X experience?" answered from the skill map.

        The answer is derived, never assumed: a skill with claimed tenure ->
        Yes, an explicit 0 -> No, and a skill the map never mentions is
        judged HYBRID (user-approved policy): adjacent to the claimed core
        stack -> Yes; a clearly unrelated specialisation -> No; unmatched ->
        No. A blanket No on unclaimed-but-adjacent skills (run 604 fix era)
        wasted apply slots on roles the resume honestly supports.
        """
        if not question.options and re.search(
            r"\b(?:how\s+(?:many|much)\s+(?:years?|yrs?|months?)|number\s+of\s+(?:years?|months?))\b",
            text,
        ):
            return None
        m = re.search(
            r"\b(?:do\s+you\s+have|have\s+you(?:\s+got)?)\b[^?]{0,24}?"
            r"\b(?:experience|exp|knowledge|expertise|skills?|understanding|proficiency|familiarity)\b[^?]{0,40}?"
            r"\b(?:in|with|of|using|on)\s+(.+?)\s*\??$",
            text,
        ) or re.search(
            r"\b(?:do\s+you\s+have|have\s+you(?:\s+got)?)\b[^?]{0,24}?"
            r"\b(.+?)\s+(?:experience|exp|knowledge|expertise|skills?|understanding|proficiency|familiarity)\b",
            text,
        )
        if not m:
            return None
        skill = (m.group(1) or "").strip()
        if not skill or len(skill) > 100:
            return None

        frag = " ".join(t for t in _tokenise(skill) if t not in self._SKILL_FILLER)
        positive, zero = self._skill_tenure_in(frag)
        if not frag or (not positive and not zero):
            # The named fragment was only framing ("hands-on experience
            # building AI agents, RAG pipelines ..."). Judge the question.
            positive, zero = self._skill_tenure_in(text)

        # Conjunctive skill lists ("Python, PyTorch and Scikit-learn") must NOT
        # answer "Yes" when a named skill has configured 0 years.
        is_disjunction = bool(re.search(r"\b(?:and\s*/\s*or|or)\b|/", skill))
        if positive and not (zero and not is_disjunction):
            fitted = self._fit_to_options("Yes", question, f"skill-claimed:{skill[:40]}", "skill-map")
            if fitted is not None:
                log.info("answers.skill_claimed", question=question.text[:120], skill=skill[:40])
                return fitted
        label = "skill-zero-conjunction" if (positive and zero) else ("skill-zero" if zero else "skill-absent")
        if not zero:
            # Unclaimed skill: hybrid adjacency rule decides Yes/No. The
            # verdict runs on the captured phrase itself — not on the
            # token-join: `_tokenise` yields an unordered frozenset (plus
            # stemmed variants), which scrambles multi-word skills and
            # would miss multi-word list entries ("web technologies").
            verdict = self.experience.unclaimed_verdict(skill)
            if verdict == "yes":
                fitted = self._fit_to_options("Yes", question, f"skill-adjacent:{skill[:40]}", "skill-map")
                if fitted is not None:
                    log.info("answers.skill_unclaimed_adjacent", question=question.text[:120],
                             skill=skill[:40])
                    return fitted
                # A "yes" verdict must never degrade to a fitted "No" just
                # because the form offered no affirmative option yet.
                log.info("answers.skill_unclaimed_adjacent_unfitted", question=question.text[:120],
                         skill=skill[:40], options=len(question.options or ()))
                return None
        fitted = self._fit_to_options("No", question, f"{label}:{skill[:40]}", "skill-map")
        if fitted is not None:
            log.info("answers.skill_not_claimed", question=question.text[:120],
                     skill=skill[:40], reason=label)
        return fitted

    def _fit_to_options(self, answer: str, question: ScreeningQuestion, pattern: str, source: str) -> ResolvedAnswer | None:
        if not question.options:
            return ResolvedAnswer(answer, pattern, source)

        wanted = _expand_contractions(_normalise(answer))
        options = question.options

        def _opt_low(option: str) -> str:
            return _expand_contractions(_normalise(option))

        if question.kind == "checkbox" and " || " in answer and options:
            selected_multi: list[str] = []
            for part in answer.split(" || "):
                p_norm = _expand_contractions(_normalise(part))
                if not p_norm:
                    continue
                hit = next((o for o in options if _opt_low(o) == p_norm), None)
                if hit is None:
                    hit = next(
                        (
                            o
                            for o in options
                            if _contains_word(_opt_low(o), p_norm) or _contains_word(p_norm, _opt_low(o))
                        ),
                        None,
                    )
                if hit is not None and hit not in selected_multi:
                    selected_multi.append(hit)
            if selected_multi:
                return ResolvedAnswer(" || ".join(selected_multi), pattern, source)

        for option in options:
            if _opt_low(option) == wanted:
                return ResolvedAnswer(option, pattern, source)

        for option in options:
            low = _opt_low(option)
            if not re.fullmatch(r"\d+(?:\.\d+)?", wanted) and (
                _contains_word(low, wanted) or _contains_word(wanted, low)
            ):
                return ResolvedAnswer(option, pattern, source)

        if wanted in {"fluent", "professional", "proficient", "native or bilingual"}:
            for alias in ("professional working", "professional", "full professional", "native or bilingual", "fluent", "advanced"):
                for option in options:
                    low = _opt_low(option)
                    if low == alias or _contains_word(low, alias):
                        return ResolvedAnswer(option, pattern, "option-match-proficiency")

        # The candidate's own city comes from config; match any spelling of it
        # that an option uses (e.g. "Bengaluru" answer vs "Bangalore" option).
        home_names = {
            marker for marker in self.home_markers
            if marker not in _REMOTE_PLACE_MARKERS
        }
        if home_names and wanted in home_names:
            for option in options:
                low = _opt_low(option)
                if any(name in low for name in home_names):
                    return ResolvedAnswer(option, pattern, source)
            # If the candidate's home city is not among the options, check for "Others" / "Other" / "None of the above"
            _other_opt_re = re.compile(r"^(?:others?|any\s+other(?:\s+(?:location|city))?|none\s+of\s+the\s+above)\b", re.IGNORECASE)
            for option in options:
                if _other_opt_re.search(option.strip()):
                    return ResolvedAnswer(option, pattern, "option-match-other-location")

        polarity = self._polarity(wanted)
        if polarity is not None:
            for option in options:
                if self._polarity(_opt_low(option)) == polarity:
                    return ResolvedAnswer(option, pattern, "option-match")

        # Check for recruiter options like ["yes or no", "if having how many years"]
        if any("yes or no" in _opt_low(o) for o in options) and any("how many years" in _opt_low(o) for o in options):
            if wanted in ("0", "no", "0.0") or polarity is False:
                for option in options:
                    if "yes or no" in _opt_low(option):
                        return ResolvedAnswer(option, pattern, "option-match")

        number = _NUMBER.search(wanted)
        if number:
            value = float(number.group())
            exact_single: str | None = None
            for option in options:
                opt_low = option.lower()
                bounds = self._range_bounds(option)

                if len(bounds) >= 2 and min(bounds) <= value <= max(bounds):
                    return ResolvedAnswer(option, pattern, "option-match")
                if len(bounds) == 1:
                    target_b = bounds[0]
                    if "<" in option or "less than" in opt_low or "under" in opt_low:
                        if value < target_b:
                            return ResolvedAnswer(option, pattern, "option-match")
                    elif "+" in option and value >= target_b:
                        exact_single = exact_single or option
                    elif ">" in option or "more than" in opt_low or "greater than" in opt_low:
                        if value > target_b:
                            exact_single = exact_single or option
                    elif target_b == value:
                        exact_single = option
                elif not bounds:
                    if ("no experience" in opt_low or "none" in opt_low or "not much" in opt_low or "fresher" in opt_low) and value <= 0.5:
                        return ResolvedAnswer(option, pattern, "option-match")
                    if ("served notice" in opt_low or "immediately" in opt_low or "immediate" in opt_low or "0 days" in opt_low or "serving" in opt_low) and value == 0:
                        return ResolvedAnswer(option, pattern, "option-match")
            if exact_single:
                return ResolvedAnswer(exact_single, pattern, "option-match")

            # Notice-period choices that omit 0/Immediate (e.g. ["15", "30", "60", "90"]):
            # 0 days notice satisfies the smallest upper tier cleanly.
            if value == 0 and "notice" in pattern.lower() and question.kind in {"radio", "select", "dropdown"}:
                positive_tiers = []
                for option in options:
                    bounds = self._range_bounds(option)
                    if len(bounds) == 1 and bounds[0] > 0:
                        positive_tiers.append((bounds[0], option))
                if positive_tiers:
                    positive_tiers.sort(key=lambda pair: pair[0])
                    return ResolvedAnswer(positive_tiers[0][1], pattern, "option-match")

            has_yes = any(self._polarity(_normalise(opt)) is True for opt in options)
            has_no = any(self._polarity(_normalise(opt)) is False for opt in options)
            if has_yes and has_no:
                target_polarity = (value > 0)
                for option in options:
                    if self._polarity(_normalise(option)) == target_polarity:
                        return ResolvedAnswer(option, pattern, "option-match")

        # Skip-only option sets (run 469 #31, #34: radio with a single
        # "Skip this question"): no honest answer is selectable, so take the
        # provided Skip instead of queueing a review a human can only skip.
        # Fires ONLY when every option is an explicit skip phrasing — never
        # for "none of the above" (which asserts something about tenure).
        _skip_only = {"skip", "skip this", "skip question", "skip this question",
                      "prefer not to answer", "prefer not to say"}
        if options and all(_normalise(opt) in _skip_only for opt in options):
            if question.kind == "text":
                return ResolvedAnswer(answer, pattern, source)
            log.info("answers.skip_only_option", question=question.text[:120],
                     option=options[0][:60])
            return ResolvedAnswer(options[0], pattern, "option-match-skip")

        # When answer polarity is explicitly False ("No") and no negative option
        # ("No" / "None") exists in a checklist (e.g. industry checkboxes + "Skip this question"),
        # selecting the explicit skip option accurately reflects non-applicability.
        if polarity is False:
            for option in options:
                if _normalise(option) in _skip_only:
                    log.info("answers.negative_maps_to_skip", question=question.text[:120],
                             answer=answer[:40], option=option[:60])
                    return ResolvedAnswer(option, pattern, "option-match-skip")

        # Blocked page screening reviews often dump page navigation or modal buttons
        # ("Dismiss", "Open https://...") into options with kind "unknown".
        # For kind="unknown", return the candidate answer directly rather than failing
        # against irrelevant modal buttons.
        if question.kind == "unknown":
            return ResolvedAnswer(answer, pattern, source)

        if self.strict:
            return None
        return ResolvedAnswer(options[0], pattern, "option-match")

    @staticmethod
    def _range_bounds(option: str) -> list[float]:
        """Numeric bounds inside one option label (years; months → years)."""
        bounds: list[float] = []
        for num_str, unit in re.findall(r"(\d+(?:\.\d+)?)\s*(months?|mos?|years?|yrs?|\+)?", option.lower()):
            val = float(num_str)
            if "month" in unit or unit.strip() == "mo" or unit.strip() == "mos":
                val = val / 12.0
            bounds.append(val)
        return bounds

    def tenure_shortfall(self, question: ScreeningQuestion) -> str | None:
        """Unanswerable-underqualified tenure question (pure diagnosis).

        Returns a detail string when the candidate's EVERY known tenure value
        falls below the lowest option bound (e.g. 3y vs options 4/4+) and no
        skip/zero/catch-all option exists — i.e. no honest selection is
        possible. The caller should SKIP the job, never queue a review asking
        a human to pick a lie. Conservative: any value at/above the floor,
        or no confident value at all, returns None (review as today).
        """
        text = _normalise(question.text)
        options = question.options or []
        if not text or not options:
            return None
        if not _EXPERIENCE_INTENT.search(text):
            return None
        skip_only = {"skip", "skip this", "skip question", "skip this question",
                     "prefer not to answer", "prefer not to say"}
        if any(_normalise(opt) in skip_only for opt in options):
            return None
        bounds: list[float] = []
        for opt in options:
            bounds.extend(self._range_bounds(opt))
        if not bounds:
            return None
        floor = min(bounds)
        values: list[float] = []
        entry = self._best_entry(text)
        if entry is not None:
            m = _NUMBER.search(entry.answer or "")
            if m:
                try:
                    values.append(float(m.group()))
                except (TypeError, ValueError):
                    pass
        shadow = ScreeningQuestion(text=question.text, kind=question.kind, options=[])
        res = self._resolve_experience(text, shadow)
        if res is not None and not (
            res.matched_pattern == "experience:default"
            or res.matched_pattern.startswith("experience:unlisted_default")
        ):
            m = _NUMBER.search(res.value or "")
            if m:
                try:
                    values.append(float(m.group()))
                except (TypeError, ValueError):
                    pass
        values = [v for v in values if v is not None]
        if not values:
            return None
        if all(v < floor for v in values):
            return (
                f"requires {floor:g}y minimum ({'/'.join(options)[:80]}), "
                f"candidate at {max(values):g}y — no honest option exists"
            )
        return None

    @staticmethod
    def _polarity(text: str) -> bool | None:
        tokens = re.findall(r"[a-z']+", text.strip().lower().replace("\u2019", "'"))
        if not tokens:
            return None

        if any(
            w in (
                "no", "nope", "never", "false", "none", "cannot", "can't", "cant",
                "unwilling", "unavailable", "disagree", "not",
                "don't", "dont", "doesn't", "doesnt", "haven't", "havent", "hasn't", "hasnt",
            )
            for w in tokens
        ):
            return False
        if any(w in YES_TOKENS for w in tokens):
            return True
        if any(w in ("can", "ready", "immediately", "immediate", "acceptable") for w in tokens):
            return True
        return None
