"""
LinkedIn Post & Lead Analyzer.

Contains:
- Target search URLs for AI/Python and Full Stack/React job posts.
- Email extraction regex tailored for recruiter post text.
- Experience level matching (0-3 years / freshers).
- Role classification (AI vs Full Stack).
"""
import hashlib
import re

TRACK_1_AI_URL = (
    "https://www.linkedin.com/search/results/content/?"
    "keywords=AI%20OR%20Python%20OR%20GenAI%20OR%20LLM%20OR%20FastAPI%20hiring%20email"
    "&origin=FACETED_SEARCH&sortBy=%5B%22date_posted%22%5D"
)

TRACK_2_FULLSTACK_URL = (
    "https://www.linkedin.com/search/results/content/?"
    "keywords=React%20OR%20%22Full%20Stack%22%20OR%20Node.js%20OR%20MERN%20hiring%20email"
    "&origin=FACETED_SEARCH&sortBy=%5B%22date_posted%22%5D"
)

EXCLUDED_EMAIL_DOMAINS = {
    "example.com",
    "domain.com",
    "linkedin.com",
}

EMAIL_REGEX = re.compile(
    r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}",
    re.IGNORECASE,
)

# Recruiters obfuscate addresses to dodge scrapers ("name [at] company [dot]
# com"). The TLD allowlist is the guardrail: "meet at 5 dot ballroom" dies on
# "ballroom" while real addresses pass. Never invents mailboxes — it only
# decodes explicitly published ones.
_KNOWN_TLDS = frozenset({
    "com", "net", "org", "in", "co", "io", "us", "info", "biz", "edu",
    "tech", "ai", "dev", "app", "xyz", "me", "cc", "ca", "uk",
})
_OBFUSCATED_FULL_RE = re.compile(
    r"([a-zA-Z0-9._%+-]{2,})\s*[\[\({]?\s*at\s*[\]\)\}]?\s*"
    r"([a-zA-Z0-9.-]+?)\s*[\[\({]?\s*dot\s*[\]\)\}]?\s*"
    r"([a-zA-Z]{2,})(?![a-zA-Z])",
    re.IGNORECASE,
)


def _deobfuscate_emails(text: str) -> list[str]:
    """Recover '[at]/[dot]'-obfuscated addresses (pure).

    Only the full form (BOTH markers obfuscated) is decoded: the at-only
    form ("apply at careers.google.com") is usually a website instruction,
    and decoding it would fabricate a mailbox that was never published.
    """
    found: list[str] = []
    if not text:
        return found
    for local, domain, tld in _OBFUSCATED_FULL_RE.findall(text):
        email = f"{local.strip('.')}@{domain.strip('.')}.{tld}".lower()
        if tld.lower() in _KNOWN_TLDS and _looks_like_mailbox(email):
            found.append(email)
    return found


def _looks_like_mailbox(email: str) -> bool:
    """Reject regex-plausible non-addresses (double dots, lone fragments)."""
    if not email or ".." in email or email.startswith((".", "@")):
        return False
    local, _, domain = email.partition("@")
    if not local or not domain or "." not in domain:
        return False
    return True

EXPERIENCED_REJECT_REGEX = re.compile(
    r"\b("
    r"[4-9]\+|1[0-9]\+|"
    r"[4-9]\s*\+\s*(?:yrs|years?)|"
    r"1[0-9]\s*\+\s*(?:yrs|years?)|"
    r"(?:3\s*[-–—to]+\s*[5-9]|[4-9]\s*[-–—to]+\s*\d+)\s*(?:yrs|years?)|"
    r"experience\s*:\s*(?:[4-9]|1[0-9])\s*[-–—to+]"
    r"|\bsenior\b|\bsr\b|\bsr\.\b|\blead\b|\bprincipal\b|\bstaff\b"
    r"|(?:engineering|tech|technical|product|project|program|delivery|design)\s+manager|head\s+of"
    r")\b",
    re.IGNORECASE,
)

SPAM_OR_UNPAID_REJECT_REGEX = re.compile(
    r"("
    r"\bunpaid\b|\bno\s+stipend\b|\bwithout\s+stipend\b|"
    r"\b(?:intern|internship|interns|trainee|trainees)\b|"
    r"\bthe\s+entrepreneurship\s+network\b|\bten\b|"
    r"\bb\.?\s*com\b|\bbcom\b|"
    r"\b50\+\s*openings\b|\b100\+\s*openings\b|"
    r"dm\s+on\s+whatsapp|whatsapp\s+group|"
    # Gig/piecework ("AI Engineer | $50/task"): not employment, wasted slot.
    r"\bper\s+task\b|/\s*task\b|\bper\s+gig\b|\btask\s+based\b"
    r")",
    re.IGNORECASE,
)

# India-based candidate: onsite-abroad posts can never convert. Fires only
# on STRONG non-India signals (work authorization, clearance, $ pay,
# onsite + foreign country, US staffing markers, US cities). Remote/hybrid/
# location-silent posts pass (fail-open): most recruiter posts name no place.
ABROAD_ONSITE_REJECT_REGEX = re.compile(
    r"("
    r"\bremote(?:\s+(?:position|role|job))?\s+in\s+(?:the\s+)?(?:us|usa|united\s+states)\b|"
    r"(?-i:\bU\.?S\.?(?:A\.?)?)(?!\w)\s*(?:[-:(]\s*)?remote\b|"
    r"\bremote\s*[-:(]\s*(?-i:\bU\.?S\.?(?:A\.?)?)(?!\w)|"
    r"\b(?:united\s+states|usa)\s*[-:(]\s*remote\b|"
    r"\b(?:toronto|vancouver|montreal|ottawa|london|berlin|sydney|singapore|dubai|pakistan|lahore|karachi|islamabad|riyadh|doha)\b[^\n]{0,60}\b(?:hybrid|on[ -]?site|required\s+\d\s+days)\b|"
    r"\b(?:hybrid|on[\s-]?site)\b[^\n]{0,30}\b(?:lahore|karachi|islamabad|pakistan|riyadh|doha)\b|"
    r"\b(?:us\s+citizen|us\s+citizens|green\s+card|h1-?b|security\s+clearance|"
    r"public\s+trust\s+clearance|sc\s+clearance|us\s+person)\b|"
    r"\$\s*\d|\b\d+k\s*(?:\/|per|a|\s)\s*(?:yr|year|annum|month)|"
    r"\bon[\s-]?site\s+(?:in|at)\s+(?:the\s+)?"
    r"(?:usa?|united\s+states|uk|united\s+kingdom|london|canada|toronto|"
    r"australia|sydney|europe|germany|berlin|france|singapore|dubai|uae|pakistan|lahore|karachi|islamabad|saudi|qatar)\b|"
    # US staffing markers: never appear in legitimate India hiring posts.
    r"\b(?:c2c|w2|h-?1b?|ead|opt|stem|usc|eads?)\b|"
    # US cities/metros (full names only — no ambiguous abbreviations).
    r"\b(?:new\s+york|san\s+francisco|los\s+angeles|austin|seattle|chicago|"
    r"boston|atlanta|dallas|houston|denver|miami|arlington|columbus|lisle|"
    r"sunrise|plano|jersey\s+city|edison|charlotte|phoenix|philadelphia|"
    r"san\s+jose|san\s+diego|portland|minneapolis|detroit|tampa|orlando|"
    r"pittsburgh|cleveland|cincinnati|kansas\s+city|st\s+louis|nashville|"
    r"raleigh|durham|richmond|virginia|texas|florida|california|illinois|"
    r"washington\s+dc|new\s+jersey)\b"
    r")",
    re.IGNORECASE,
)

# Poster must look like someone who HIRES. Seeker headlines ("Python
# Developer | Open to Opportunities", "SDE @ X", creators) fail this and
# the post is skipped — emailing fellow job seekers burns cap and brand.
# Empty headline stays fail-open (extraction misses happen).
RECRUITER_SIGNALS = (
    "recruit", "talent", "hr", "human resource", "people ops",
    "hiring manager", "hiring", "staffing", "sourcer", "sourcing",
    "founder", "co-founder", "cofounder", "ceo", "cto", "director",
    "vp ", "vice president", "partner", "manager", "consultant", "owner",
)


def is_likely_hiring_poster(headline: str) -> bool:
    if not (headline or "").strip():
        return True
    low = headline.lower()
    return any(sig in low for sig in RECRUITER_SIGNALS)


def has_profile_skill_overlap(text: str, skills: set[str] | frozenset[str] | None) -> bool:
    """True when the post names at least one skill the candidate verifiably
    has (map years > 0, caller-filtered). Quality-over-volume gate: a post
    with zero skill overlap ("we're hiring developers!") is never worth a
    send, however hiring-flavored its wording. Empty skill set = fail-open
    (misconfiguration must not silence the campaign, it only degrades it).
    """
    if not skills:
        return True
    if not text:
        return False
    blob = text.lower()
    for skill in skills:
        name = (skill or "").strip().lower()
        if not name:
            continue
        if re.search(rf"(?<![a-z0-9]){re.escape(name)}(?![a-z0-9])", blob):
            return True
    return False


# Premier-college gates: candidate is non-IIT/NIT (config iit/nit: No), so
# posts restricting to premier institutes can never convert for them.
IIT_ONLY_REJECT_REGEX = re.compile(
    r"\b(?:iits?|nits?)\s*(?:only|ians|graduates|preferred|mandatory)\b|"
    r"\b(?:from|of)\s+(?:iits?|nits?)\b|"
    r"\btier[\s-]?1\s+(?:college|institute|university|b-?school)\b|"
    r"\bpremier\s+(?:institute|college|university|b-?school)\b",
    re.IGNORECASE,
)

# Stacks the candidate verifiably lacks (map years == 0): a post whose CORE
# role is one of these cannot convert, whatever else it mentions.
ZERO_TECH_REJECT_REGEX = re.compile(
    r"\b(?:golang|go\s+(?:developer|engineer)|spring(?:\s+boot|\s+framework)?|"
    r"rust|scala|kotlin|swift|flutter|ruby\s+on\s+rails)\b",
    re.IGNORECASE,
)

TECH_DISQUALIFY_REGEX = re.compile(
    r"\b("
    r"wordpress|wix|shopify|magento|drupal|"
    r"php|laravel|codeigniter|"
    r"dot\s*net|\.net|dotnet|c#|c\s*sharp|asp\.net"
    r")\b",
    re.IGNORECASE,
)

# Keyword lists for role classification. Matched with word boundaries so that
# e.g. "ai" does not match inside "email", and "react" not inside "reaction".
AI_KEYWORDS = [
    "ai", "python", "genai", "llm", "fastapi", "rag", "langchain", "langgraph", "machine learning", "pytorch", "agent", "agentic",
]
FS_KEYWORDS = [
    "react", "full stack", "fullstack", "node.js", "nodejs", "mern", "next.js", "typescript", "frontend", "backend", "express",
]


def extract_recruiter_emails(text: str) -> list[str]:
    """Extracts unique, valid recruiter email addresses from post text."""
    if not text:
        return []
    found = EMAIL_REGEX.findall(text)
    found += _deobfuscate_emails(text)
    valid_emails = set()
    for email in found:
        email_clean = email.strip().lower()
        domain = email_clean.split("@")[-1]
        if domain not in EXCLUDED_EMAIL_DOMAINS and not email_clean.endswith(".png") and not email_clean.endswith(".jpg"):
            valid_emails.add(email_clean)
    return sorted(list(valid_emails))


def _extract_required_clauses(text: str) -> str:
    """Return only mandatory/non-optional clauses from post text (shared by both gates)."""
    required_clauses: list[str] = []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        for clause in re.split(r";|\.\s+|,\s+(?=[^,;]*\b(?:preferred|nice\s+to\s+have|good\s+to\s+have|bonus|optional|\d+(?:\.\d+)?\s*\+?\s*(?:years?|yrs?|yoe|months?))\b)", line, flags=re.I):
            clause = clause.strip()
            if not clause:
                continue
            is_opt = bool(re.search(
                r"\b(?:preferred\s+qualifications|preferred|nice\s+to\s+have|good\s+to\s+have|bonus|optional)\b",
                clause,
                re.I,
            ))
            is_mand = bool(re.search(
                r"\b(?:mandatory|required|must\s+have|minimum|at\s+least)\b",
                clause,
                re.I,
            ))
            if is_opt and not is_mand:
                continue
            required_clauses.append(clause)
    return "\n".join(required_clauses)


def is_experience_match(text: str) -> bool:
    """Returns True if the post targets freshers or 0-3 years experience, rejecting senior roles."""
    if not text:
        return False
    required = _extract_required_clauses(text)
    if EXPERIENCED_REJECT_REGEX.search(required):
        return False
    from ..naukri.parser import extract_jd_experience
    minimum, _ = extract_jd_experience(required)
    if minimum is not None and minimum > 3.5:
        return False
    return True


_DEDICATED_EXCLUDED_ROLE_RE = re.compile(
    r"(?:"
    r"#\s*(?:snowflake\w*|workday\w*|databricks\w*|pyspark\w*|salesforce\w*|sap\w*|servicenow\w*|golang\w*|dotnet\w*|flutter\w*|androiddev\w*|iosdev\w*|powerbi\w*|tableau\w*)\b|"
    r"\b(?:snowflakeai|snowflakecortex|snowflakedeveloper|snowflakeengineer)\b|"
    r"\b(?:hiring(?:\s+for)?|looking\s+for|role|position|opening|job\s*title)\s*[:\-]?\s*(?:an?\s+|the\s+)?(?:junior\s+|senior\s+|sr\.?\s+)?(?:snowflake|workday|oracle\s+opera|databricks|pyspark|apache\s+airflow|salesforce|sap|servicenow|pega|power\s*bi|tableau|golang|\.net|dotnet|spring\s+boot|php|ruby\s+on\s+rails|flutter|android|ios)\b|"
    r"\b(?:snowflake|workday|oracle\s+opera|databricks|pyspark|salesforce|servicenow|pega|golang|\.net|dotnet|flutter|android|ios)\s+(?:ai\s+)?(?:developer|engineer|architect|administrator|analyst|consultant|specialist)\b"
    r")",
    re.IGNORECASE,
)


def campaign_profile_mismatch(text: str, config, post_url: str = "") -> str | None:
    """Final send gate against verified facts, separate from lead discovery."""
    from ..naukri.parser import extract_jd_experience
    if is_abroad_onsite(text):
        return 'location or work-authorization requirement conflicts with India-based profile'
    if re.search(r"\b(?:i am|i'm|im)\s+(?:actively\s+|currently\s+)?(?:looking for (?:a |an )?job|seeking (?:new )?opportunities|open to (?:work|opportunities))\b", text, re.I):
        return "first-person job-seeking post, not a hiring invitation"
    if re.search(r"\b(?:hiring(?: for)?|role|position|opening)\s*[:\-]?\s*(?:an?\s+)?(?:junior\s+|senior\s+)?java\s+(?:backend\s+)?(?:developer|engineer)\b", text, re.I):
        if float(config.experience.skills.get('java', 0)) == 0:
            return "Java hiring role conflicts with configured background"
    required = _extract_required_clauses(text)
    url_slug = re.sub(r"[-_/]+", " ", post_url or "")
    excl_hit = _DEDICATED_EXCLUDED_ROLE_RE.search(f"{required}\n{url_slug}")
    if excl_hit:
        return f"dedicated excluded specialization ({excl_hit.group(0).strip()}) conflicts with configured profile"
    minimum, _ = extract_jd_experience(required)
    total = config.experience.total_years
    if minimum is not None and total is not None and minimum > total:
        return f"requires {minimum:g} years; configured total is {total:g}"
    skills = config.experience.skills or {}
    if re.search(r"\b(?:train(?:ing)? (?:and (?:deploy|evaluate) )?(?:machine learning |deep learning )?models|model training and (?:evaluation|retraining))\b", required, re.I):
        if not any(float(skills.get(skill, 0)) > 0 for skill in ('pytorch', 'tensorflow', 'scikit-learn')):
            return 'model-training requirement is outside configured application-AI experience'
    # Match:
    # - "3 years/yrs/YOE/months of [professional/relevant/hands-on] experience in/with/using <skill[, skill and skill]>"
    # - "3+ years/yrs/YOE/months [of] <skill> [experience|exp|required]"
    # - "<skill> [experience]: 3+ years/yrs/YOE/months" (reverse order — SAME LINE ONLY via [ \t])
    # - "<skill> (3 years mandatory)" (parenthesized)
    # Skip ordinary English soft phrases, locations, immediate-joiner & application instructions.
    _unit_re = r"(years?|yrs?|yoe|months?)"
    _tenure_patterns = (
        rf"(\d+(?:\.\d+)?)(?:\s*[-–]\s*\d+(?:\.\d+)?|\s*\+)?[ \t]*{_unit_re}[ \t]+"
        rf"(?:of[ \t]+)?(?:(?:relevant|hands-on|mandatory|professional|industry|commercial)[ \t]+)*(?:(?:experience|exp)[ \t]+)?(?:in|with|using)[ \t]+([^\n.;]+)",
        rf"(\d+(?:\.\d+)?)(?:\s*[-–]\s*\d+(?:\.\d+)?|\s*\+)?[ \t]*{_unit_re}[ \t]+"
        rf"(?:of[ \t]+)?(?:(?:relevant|hands-on|mandatory|professional)[ \t]+)*([a-z][a-z0-9+#./\- ]{{1,40}}?)[ \t]+(?:experience|exp|required|mandatory)\b",
        rf"\b([a-z][a-z0-9+#./\-]{{1,25}})(?:[ \t]+(?:experience|exp))?[ \t]*[:\-][ \t]*(\d+(?:\.\d+)?)(?:\s*[-–]\s*\d+(?:\.\d+)?|\s*\+)?[ \t]*{_unit_re}\b",
        rf"\b([a-z][a-z0-9+#./\-]{{1,25}})[ \t]*\([ \t]*(\d+(?:\.\d+)?)(?:\s*[-–]\s*\d+(?:\.\d+)?|\s*\+)?[ \t]*{_unit_re}(?:[ \t]+(?:mandatory|required|min(?:imum)?|exp|experience))?[ \t]*\)",
    )
    _generic_tenure_words = {"of", "overall", "total", "relevant", "hands-on", "professional", "industry", "commercial", "work", "experience", "exp", "minimum", "required", "mandatory", "role", "position"}
    _filler_skill_words = {"software", "development", "engineering", "testing", "automation"}
    _soft_phrase_re = re.compile(
        r"^(?:a\s+|an\s+|the\s+)?(?:willingness|ability|passion|eagerness|good\s+attitude|"
        r"strong\s+communication|communication|team\s+player|self[\s-]starter|problem\s+solving|"
        r"quick\s+learner|fast\s+learner|great\s+attitude|curiosity|ownership|"
        r"immediate\s+join(?:er|ers|ing)|early\s+join(?:er|ers)|notice\s+period|"
        r"send\s+(?:cv|resume|profile)|email\s+(?:cv|resume|profile)|share\s+(?:cv|resume|profile)|"
        r"apply\s+(?:now|here|at|via)|dm\s+(?:me|for)|drop\s+(?:your|cv|resume)|contact\b|"
        r"bengaluru|bangalore|hyderabad|pune|mumbai|delhi|ncr|noida|gurgaon|gurugram|"
        r"chennai|kolkata|india|remote|hybrid|onsite|on[\s-]site|wfo|wfh)\b",
        re.I,
    )
    for idx, pat in enumerate(_tenure_patterns):
        for match in re.finditer(pat, required, re.I):
            if idx in (2, 3):
                named = match[1].strip().lower()
                raw_amount = float(match[2])
                unit = match[3].lower()
            else:
                raw_amount = float(match[1])
                unit = match[2].lower()
                named = match[3].strip().lower()
            req_years = raw_amount / 12.0 if unit.startswith("month") else raw_amount
            # Trim trailing requirement verbs ("required", "mandatory", "preferred")
            named = re.sub(r"\s+(?:required|mandatory|preferred|must|min|minimum)\b.*$", "", named, flags=re.I).strip()
            if not named or named in _generic_tenure_words:
                continue
            # Split conjunctions AND commas ("Python, UnknownTool and FastAPI")
            # while keeping explicit alternatives ("Python or Go") together.
            conj_parts = [
                p.strip()
                for p in re.split(r"\s*,\s*(?:and\s+)?|\s+(?:and|&)\s+|\s*\+\s*", named)
                if p.strip()
            ]
            for part in conj_parts:
                if _soft_phrase_re.search(part) or part in _generic_tenure_words:
                    continue
                known = [(skill, years) for skill, years in skills.items()
                         if re.search(rf"(?<!\w){re.escape(skill)}(?!\w)", part, re.I)]
                specific = [(skill, years) for skill, years in known if skill not in _filler_skill_words]
                known = specific or known
                if not known:
                    return f"unverified required skill tenure: {part[:100]}"
                available = (max if re.search(r"\bor\b", part) else min)(float(years) for _, years in known)
                if req_years > available:
                    return f"required tenure exceeds configured facts: {part[:100]}"
    for skill, years in skills.items():
        if float(years) != 0 or len(skill) < 3:
            continue
        if re.search(rf"\b(?:mandatory|required|must have|proficient in|expertise in)\s+(?:\w+\s+){{0,2}}{re.escape(skill)}\b", required, re.I):
            return f"mandatory skill has configured zero: {skill}"
    return None


def post_content(text: str, headline: str) -> str:
    """Exclude verified poster metadata from the hiring-requirement text."""
    if headline:
        index = text.find(headline)
        if 0 <= index < 600:
            return text[index + len(headline):].strip()
    return text


def advertised_role(text: str, fallback: str) -> str:
    """Use an explicit post title or sanitized LinkedIn hiring headline; keep fallback if non-role."""
    def _clean_role(raw: str) -> str:
        val = raw.strip().strip("*#:!–—- ")
        # Cut trailing application instructions / emails
        val = re.split(
            r"(?:\.|,|;|\||[-–—])\s+(?:send|email|share|apply|dm|drop|contact|interested|submit)\b|\s+[a-z0-9_.+-]+@[a-z0-9-]+\.",
            val,
            flags=re.I,
        )[0]
        # Strip leading filler phrases ("for a ", "for ", "an ", "a ")
        val = re.sub(r"^(?:for\s+)?(?:an?|the)\s+", "", val, flags=re.I).strip()
        val = re.sub(r"^for\s+", "", val, flags=re.I).strip()
        val = val.strip("*#:!.,–—- ")
        if not (3 <= len(val) <= 70):
            return ""
        if re.fullmatch(r"(?:now|immediately|urgently|asap|multiple\s+(?:positions|roles|openings)|alert|open\s+positions?|various\s+roles)", val, re.I):
            return ""
        if re.match(r"^(?:candidates?|someone|people|individuals?|folks|talent|professionals?)\b", val, re.I):
            return ""
        if re.search(r"\b(?:with\s+(?:strong|hands[\s-]on|\d+\+?\s*years?)|experience\s+(?:in|on|with))\b", val, re.I):
            return ""
        return val

    match = re.search(r"(?im)^\s*#?(?:job\s*title|position|role)\s*[:\-]\s*([^\n|]+)", text)
    if match:
        cleaned = _clean_role(match.group(1))
        if cleaned:
            return cleaned
    headline_match = re.search(
        r"(?im)^\s*(?:#hiring\s*[:\-]?\s*|(?:we(?:'re|\s+are)\s+(?:hiring|looking\s+for)|"
        r"immediate\s+hiring|urgent\s+opening|hiring\s+alert|open\s+position|"
        r"hiring\s+for|looking\s+for|hiring)\s*[:\-]?\s*)([^\n|!]+)",
        text,
    )
    if headline_match:
        cleaned = _clean_role(headline_match.group(1))
        if cleaned:
            return cleaned
    return fallback


def is_spam_or_unpaid(text: str) -> bool:
    """Returns True if the post is an unpaid internship, student program, or generic ad spam."""
    if not text:
        return False
    return bool(SPAM_OR_UNPAID_REJECT_REGEX.search(text))


def is_rate_limit_page(title: str, url: str, body_snippet: str = "") -> bool:
    """Cloudflare 1200 / rate-wall detection (pure).

    When LinkedIn throttles the session/IP, every further search burns
    automation exposure for zero reads — the campaign must stop, not retry
    into the wall. Markers cover the interstitial title, the Ray-ID page,
    and the body copy.
    """
    hay = f"{title or ''}\n{url or ''}\n{body_snippet or ''}".lower()
    # NOTE: challenge markers ("just a moment", "attention required") are
    # deliberately EXCLUDED — a challenge yields zero posts and the search
    # moves on cheaply; only the unrecoverable rate wall stops the run.
    return any(m in hay for m in (
        "temporarily rate limited", "error 1200", "error: 1200",
        "too many requests", "try again later",
    ))


FREE_MAIL_DOMAINS = frozenset({
    "gmail.com", "yahoo.com", "yahoo.in", "hotmail.com", "outlook.com",
    "live.com", "live.in", "rediffmail.com", "icloud.com", "protonmail.com",
    "proton.me", "aol.com", "yandex.com", "zoho.com",
})


def is_company_domain(email: str) -> bool:
    """True for employer-domain addresses (higher expected reply value);
    False for free-mailboxes (kept, but deprioritized under the cap)."""
    try:
        domain = email.strip().lower().split("@", 1)[1]
    except (IndexError, AttributeError):
        return False
    return bool(domain) and domain not in FREE_MAIL_DOMAINS


_COMPANY_SLUG_STRIP_RE = re.compile(
    r"\b(pvt|ltd|limited|private|inc|corp|corporation|llp|llc|technologies|"
    r"technology|solutions|services|systems|labs|digital|global|india)\b",
    re.IGNORECASE,
)


def company_domain_match(email: str, company: str) -> bool:
    """True when a role inbox plausibly belongs to the hiring company (pure).

    "careers@acmecorp.com" + "Acme Corp Pvt Ltd" match either direction so
    abbreviations ("tcs" in "tataconsultancyservices") also pass. Guards:
    both sides fold to >=3 chars (kills "HR"/"IT"-style false hits).
    Residual risk (e.g. "other" inside "motherhood") is accepted: these
    posts already passed every other gate, and a wrong-company mail is
    ignored, not harmful. Used ONLY to admit careers@/jobs@-class
    inboxes that are otherwise dropped; noreply/support-class stays dropped.
    """
    try:
        domain = (email or "").strip().lower().split("@", 1)[1]
    except (IndexError, AttributeError):
        return False
    slug = re.sub(r"[^a-z0-9]", "", _COMPANY_SLUG_STRIP_RE.sub(" ", company or "").lower())
    if len(slug) < 3:
        return False
    root = domain.split(".")[0].lstrip("www")
    if len(root) < 3:
        return False
    domain_flat = re.sub(r"[^a-z0-9]", "", domain)
    if root in slug or slug in domain_flat:
        return True
    # Initials: "Tata Consultancy Services" -> "tcs" matches jobs@tcs.com.
    words = re.findall(r"[a-z0-9]+", (company or "").lower())
    initials = "".join(w[0] for w in words if w)
    return len(initials) >= 3 and (initials == root or root == initials)


def post_hash(text: str) -> str:
    """Stable identity for overlap measurement (pure): normalized text so
    the same viral post re-surfaced under another keyword hashes equal."""
    blob = " ".join((text or "").lower().split())
    return hashlib.sha1(blob.encode("utf-8", "ignore")).hexdigest()[:16]


def overlap_report(seen: dict[str, list[str]]) -> dict[str, object]:
    """Cross-search duplication stats (pure).

    `seen` maps post hash -> keywords that surfaced it, in encounter order.
    Returns totals + per-keyword novel counts (posts seen ONLY there) so
    redundant keywords can be pruned with data instead of hunches.
    """
    novel: dict[str, int] = {}
    multi = 0
    for _hash, labels in (seen or {}).items():
        if len(labels) > 1:
            multi += 1
        else:
            novel[labels[0]] = novel.get(labels[0], 0) + 1
    total_reads = sum(len(v) for v in (seen or {}).values())
    return {
        "unique_posts": len(seen or {}),
        "total_reads": total_reads,
        "duplicate_reads": total_reads - len(seen or {}),
        "multi_keyword_posts": multi,
        "novel_per_keyword": novel,
    }


def lead_is_addressable(lead: dict) -> bool:
    """Nobody gets an anonymous blast (pure).

    Company-domain inboxes are always addressable (the employer IS the
    address). Free mailboxes only when a real name or company is known —
    otherwise the email opens with a bare "Hi," to a stranger, which reads
    as mass-blast and converts at ~zero while spending cap and reputation.
    """
    email = str(lead.get("email") or "")
    if is_company_domain(email):
        return True
    if str(lead.get("first_name") or "").strip():
        return True
    return bool(str(lead.get("company") or "").strip())


def prioritize_leads(leads: list[dict]) -> list[dict]:
    """Stable company-domain-first, freshest-first ordering (pure).

    Under a daily cap, the scarcest resource is sends. Two converters,
    in order: employer inboxes beat free mailboxes, and a 2-hour-old post
    beats a 23-hour-old one (the poster is still watching replies).
    Original discovery order preserved within each tier.
    """
    def _age(lead: dict) -> float:
        try:
            hours = lead.get("post_age_hours", None)
            return float(hours) if hours is not None else float("inf")
        except (TypeError, ValueError):
            return float("inf")

    return sorted(leads, key=lambda lead: (
        not is_company_domain(lead.get("email", "")),
        _age(lead),
    ))


def parse_post_age_hours(text: str) -> float | None:
    """LinkedIn relative timestamp ('4m', '13h', '2d', '1w', 'just now')
    to hours (pure). None when unparseable — never blocks a lead."""
    if not text:
        return None
    low = text.lower()
    if "just now" in low:
        return 0.0
    m = re.search(r"(\d+)\s*([mhdw])\s*[•·]", low)
    if not m:
        return None
    value = int(m.group(1))
    unit = m.group(2)
    if unit == "m":
        return value / 60.0
    if unit == "h":
        return float(value)
    if unit == "d":
        return float(value) * 24.0
    return float(value) * 24.0 * 7.0


def is_abroad_onsite(text: str) -> bool:
    """Returns True only on strong non-India onsite signals (auth, clearance,
    $ pay, onsite + foreign country). Remote/hybrid/silent posts pass."""
    if not text:
        return False
    return bool(ABROAD_ONSITE_REJECT_REGEX.search(text))


_ROLE_WORDS = frozenset({
    "engineer", "developer", "talent", "team", "role", "roles", "hiring",
    "job", "jobs", "position", "positions", "opportunity", "acquisition",
    "people", "human", "resources", "developers", "engineers",
})

# Clifton-strength style false friends: "great at Python" must never read
# Python as the employer. A candidate made ONLY of these is skipped.
_TECH_WORDS = frozenset({
    "python", "java", "react", "node", "nodejs", "ai", "ml", "llm", "genai",
    "fastapi", "django", "sql", "aws", "azure", "gcp", "docker", "kubernetes",
    "typescript", "javascript", "angular", "vue", "go", "golang", "rust",
    "data", "cloud", "devops", "backend", "frontend", "fullstack", "mern",
})


def _clean_company(cand: str) -> str:
    words = [w for w in cand.split()
             if w.lower() not in _ROLE_WORDS and w.lower() not in _TECH_WORDS]
    if not words:
        return ""
    return " ".join(words)[:60]


def extract_company(post_text: str, headline: str = "") -> str:
    """Employer name behind a hiring post (pure, best-effort).

    Headline first ("Recruiter at Infosys"), then explicit post phrasings
    ("we are hiring at X"). Never returns role words or generic nouns —
    empty string when unsure, so the email says "your company", never a
    wrong one.
    """
    for source in (headline or "", post_text or ""):
        for m in re.finditer(
            r"(?:\bat\b|@|·)\s*([A-Z][\w&.,'\-]*(?:\s+[A-Z][\w&.,'\-]*){0,3})", source
        ):
            cleaned = _clean_company(m.group(1).strip().strip(".,"))
            if cleaned:
                return cleaned
    m = re.search(
        r"we(?:'re|\s+are)\s+hiring\s+(?:at|for)\s+([A-Z][\w&.,'\-]*(?:\s+[A-Z][\w&.,'\-]*){0,3})",
        post_text or "",
    )
    if m:
        cleaned = _clean_company(m.group(1).strip().strip(".,"))
        if cleaned:
            return cleaned
    return ""


def extract_poster(text: str) -> tuple[str, str]:
    """Poster (name, headline) straight from the post snippet (pure).

    Snippets consistently read "Feed post\\n\\n<Name>\\n\\n • 3rd+\\n\\n<Headline>".
    DOM extraction stays primary (it sees loads the snippet truncates), but
    when it misses, this fallback still yields a human "Hi {Name}," instead
    of a bare "Hi,". Empty pair when the shape is absent — never a guess.
    """
    if not text:
        return "", ""
    lines = [ln.strip() for ln in text.splitlines()]
    for i, ln in enumerate(lines):
        if re.match(r"^[•·]\s*\d*\s*(?:st|nd|rd|th)?\s*\+?$", ln):
            name = ""
            for prev in reversed(lines[:i]):
                if prev and prev.lower() != "feed post":
                    name = prev
                    break
            if not re.match(r"^[A-Z][\w.'\-]*(\s+[A-Z][\w.'\-]*){0,3}$", name):
                return "", ""
            headline = ""
            for following in lines[i + 1:]:
                if following:
                    headline = following[:160]
                    break
            return name[:80], headline
    return "", ""


def extract_first_name(author: str) -> str:
    """Poster first name for the salutation (pure). Empty when unusable."""
    if not author:
        return ""
    first = author.strip().split()[0].strip(".,@")
    if not first or not first[0].isalpha() or len(first) > 20:
        return ""
    return first


def resolve_recipient_first_name(author: str, email: str) -> str:
    """Determine best recipient first name for salutation.

    If the email local part has a clear personal name (e.g. 'mohammed' in
    'mohammed.noumaan@vertage.com') and the author name doesn't match the email
    (e.g. author was 'Ali Noumaan' posting a colleague's address), prioritize
    the mailbox owner's name so the recipient is never addressed by the wrong name.
    """
    author_first = extract_first_name(author)
    email_clean = (email or "").strip().lower()
    if not email_clean:
        return author_first

    from ..core.gemini_writer import extract_name_from_email

    email_first = extract_name_from_email(email_clean)

    if not author_first:
        return email_first

    local_part = email_clean.split("@")[0]
    # If author's first name appears in the email, they match cleanly
    if author_first.lower() in local_part:
        return author_first

    # If email local part contains a personal name that differs from author_first,
    # the mailbox belongs to someone else (e.g. Mohammed, not Ali)
    if email_first and email_first.lower() not in ("hr", "recruiter", "careers", "jobs", "hiring", "talent", "info"):
        return email_first

    return author_first


def is_disqualified_tech(text: str) -> bool:
    """Returns True if the post is primarily focused on disqualified tech stacks (PHP, WordPress, .NET)."""
    if not text:
        return False
    return bool(TECH_DISQUALIFY_REGEX.search(text))


def _count_keyword_hits(text_lower: str, keywords: list[str]) -> int:
    """Counts keywords present in the text using word-boundary matching."""
    return sum(
        1
        for kw in keywords
        if re.search(rf"\b{re.escape(kw)}\b", text_lower)
    )


def classify_role(text: str) -> str | None:
    """Classifies the post into 'AI / Python Engineer' or 'Full Stack Engineer'.

    Prioritizes explicit advertised role titles over body keyword counts and
    ignores optional/preferred/nice-to-have lines when scoring required skills.
    """
    if not text:
        return None
    text_lower = text.lower()

    # Reject disqualified technologies
    if is_disqualified_tech(text):
        return None

    # 1. Explicit advertised title signal wins over body keyword density.
    title_text = advertised_role(text, "").lower()
    if title_text:
        if re.search(
            r"\b(?:ai\s+engineer|ai\s+developer|genai|generative\s+ai|llm|rag|"
            r"agentic\s+ai|ai\s+application|python\s+backend|python\s+developer|"
            r"python\s+engineer|forward\s+deployed)\b",
            title_text,
        ) and not re.search(r"\b(?:full[\s-]*stack|mern|mean|frontend|front[\s-]*end)\b", title_text):
            return "AI / Python Engineer"
        if re.search(
            r"\b(?:full[\s-]*stack|mern|mean|frontend|front[\s-]*end|react|next\.?js|"
            r"node\.?js|web\s+developer|qa\s+automation|sdet|sql\s+developer|database\s+developer)\b",
            title_text,
        ):
            return "Full Stack Engineer"

    # 2. Fallback: score required/non-optional lines only.
    required_lower = "\n".join(
        line for line in text_lower.splitlines()
        if line.strip() and not (
            re.search(r"\b(?:preferred|nice\s+to\s+have|good\s+to\s+have|optional|bonus)\b", line)
            and not re.search(r"\b(?:mandatory|required|must\s+have)\b", line)
        )
    ) or text_lower

    ai_score = _count_keyword_hits(required_lower, AI_KEYWORDS)
    fs_score = _count_keyword_hits(required_lower, FS_KEYWORDS)

    if ai_score >= fs_score and ai_score > 0:
        return "AI / Python Engineer"
    elif fs_score > ai_score:
        return "Full Stack Engineer"
    elif ai_score > 0:
        return "AI / Python Engineer"
    return None

