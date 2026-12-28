"""
Filter engine.

Design decisions:

- **Ordered, short-circuiting rules.** Cheap string checks run before numeric
  ones, and the first failing rule wins. The returned `FilterDecision` names the
  exact rule, which we persist — so "why did it skip that job?" is answerable
  from the database without re-running anything.
- **Unknown data never rejects.** If Naukri did not disclose salary or we failed
  to parse experience, the numeric rule is skipped rather than treated as a
  failure. Rejecting on missing data silently throws away most good listings.
- **Two-phase filtering.** `evaluate_card()` runs on listing data only (free);
  `evaluate_detail()` re-checks description rules after the JD page is loaded.
  This keeps expensive page loads proportional to real candidates.
- **Token-aware matching.** Enforces word boundaries (\b) to prevent short terms (e.g. 'c', 'java')
  from matching unrelated substrings ('react', 'javascript').
- **Expanded Remote Detection.** Includes 'remote', 'work from home', 'wfh', 'hybrid remote'.
- **Pre-normalized Rule Caching.** Caches normalized filter lists in FilterEngine init for high performance.
"""

from __future__ import annotations

import re
from typing import Any

from ..config import FilterRules
from ..core.models import FilterDecision, Job, SkipReason

REMOTE_KEYWORDS = ("remote", "work from home", "wfh", "hybrid remote")


def _normalise_str(text: str) -> str:
    """Normalize string and unify tech synonyms like Dot Net / .NET / dot.net -> dotnet, reactjs -> react, nodejs -> node."""
    low = (text or "").lower()
    low = re.sub(r"\bai\s*(?:&|and|/|-|\+)\s*ml\b", "ai/ml", low)
    low = re.sub(r"\baiml\b", "ai/ml", low)
    low = re.sub(r"\bdot[\s.-]?net\b|(?<!\w)\.net\b", "dotnet", low)
    # Bare "NET" means .NET only when tech-adjacent ("TypeScript NET",
    # run 391). A bare \bnet\b rule would nuke real companies like
    # "Net Solutions" via the blocked-company gate, so require a tech
    # token in front. Leading-lone "Net Developer" stays uncovered.
    low = re.sub(
        r"(\b(?:typescript|javascript|react|angular|node|vue|asp|mvc|core|web|backend|software|stack|fullstack)\s+)net\b",
        lambda m: m.group(1) + "dotnet",
        low,
    )
    # Dotnet-family frameworks share one hiring pool: a Blazor / Razor /
    # ASP.NET requisition rejects a 0-dotnet resume as fast as ".NET" itself
    # (run 377 applied to a Blazor senior role). One family rule here beats a
    # 1M-term title blocklist — both haystack and needles flow through this.
    low = re.sub(r"\bblazor\b|\brazor\b|\b(?:asp|mvc|vb)[\s.-]*net\b|\bmaui\b|\bxamarin\b", "dotnet", low)
    low = re.sub(r"\breact[\s.-]?js\b", "react", low)
    low = re.sub(r"\bnode[\s.-]?js\b", "node", low)
    low = re.sub(r"\bnext[\s.-]?js\b", "next", low)
    # Gig/piecework markers ("AI Engineer | $50/task") canonicalize to
    # "gig" so the disjoint gate fires: "$50/task" never matches a plain
    # substring rule (the digit glued to the slash defeats the boundary).
    low = re.sub(
        r"\$\s*\d[\d,]*(?:\.\d+)?\s*/\s*task\b|\bper\s+task\b|\bper\s+gig\b|\btask\s+based\b",
        " gig ",
        low,
    )
    return low


def _contains_any(haystack: str, needles: list[str]) -> str | None:
    """Token-aware keyword matching using boundary-safe regex (P1-3)."""
    norm_haystack = _normalise_str(haystack)
    for needle in needles:
        if not needle:
            continue
        norm_needle = _normalise_str(needle)
        left_b = r"\b" if re.match(r"^\w", norm_needle) else r"(?<!\w)"
        right_b = r"\b" if re.search(r"\w$", norm_needle) else r"(?!\w)"
        pattern = left_b + re.escape(norm_needle) + right_b
        if re.search(pattern, norm_haystack, re.IGNORECASE):
            return needle
    return None


_NAUKRI_AMBIGUOUS_QA_TITLES = {"tester", "testing engineer"}
_SOFTWARE_QA_EVIDENCE = (
    "software tester", "software testing", "software quality assurance",
    "test automation for software",
)


DEDICATED_AI_KEYWORDS = (
    "machine learning", "ml engineer", "ml developer", "data scientist",
    "deep learning", "nlp engineer", "computer vision", "ai engineer",
    "ai developer", "ai/ml", "ai ml", "artificial intelligence engineer",
    "chatbot engineer", "llm engineer", "genai engineer", "prompt engineer",
    "ai specialist", "ai lead", "ai researcher",
)

DISJOINT_SPECIALIZATIONS = (
    "big data", "etl developer", "etl engineer",
    "data warehouse", "data warehousing", "snowflake developer", "snowflake engineer",
    "databricks developer", "databricks engineer", "bi developer", "business intelligence",
    "it support", "helpdesk", "service desk", "it engineer", "systems engineer",
    "security engineer", "cyber security", "cybersecurity", "infosec", "soc analyst",
    "react native", "android developer", "ios developer", "flutter developer",
    # Hardware / embedded / core-engineering prefix class: a generic include
    # term ("software engineer", "engineer") sitting inside one of these titles
    # does not make it a software role (e.g. "Embedded Software Engineer").
    "embedded", "embedded systems", "firmware", "vlsi", "hardware",
    "mechanical", "electrical", "civil", "robot", "robotics", "robotic",
    # Non-software QA professions: lab/food testing shares only the "QA"
    # letters (run 368 applied to a "QA Executive - Microbiologist" food-lab
    # role). Surgical tokens — healthcare-IT (HL7, informatics) stays eligible.
    "microbiologist", "microbiology",
    # Water consultancy uses "quality analyst" and "modeler" as job titles.
    "water quality analyst", "water quality modeller", "water quality modeler",
    "wastewater modeller", "wastewater modeler", "hydraulic modeller", "hydraulic modeler",
    "flood modeller", "flood modeler",
    # Creative/content professions: graphics, game and creator roles hire
    # portfolios, not engineering tenure (run 391 applied to a "Software
    # Developer 2d/3d - Senior" graphics role and an "AI Artist" creator
    # posting). Surgical tokens — "game" never matches "gaming", "unity"
    # never matches "community" (word boundaries).
    "2d", "3d", "unreal", "unity", "graphics", "game developer",
    "artist", "animator", "video editor",
    # Strategy/advisory titles are not engineering roles even when they wear
    # an AI prefix (run 430 applied to an "AI Activation Strategist" individual
    # contributor posting). Surgical token — no engineering title uses it.
    "strategist",
    # PHP/Ruby stacks: the candidate has 0 commercial experience in either.
    # Framework names slip past the "php" blocklist ("Laravel Developer/Full
    # Stack Developer" applied Oct 2026), so the family is named explicitly.
    # Surgical tokens — no Python/JS title uses them.
    "laravel", "symfony", "codeigniter", "cakephp", "yii", "zend",
    "ruby", "rails", "ruby on rails",
    # Gig/piecework postings ("AI Engineer | $50/task") are not employment:
    # no career, no salary band, wasted slot. "gig" fires via the
    # _normalise_str canonicalization above ($/task, per-task forms);
    # plain-English variants are listed literally. Surgical tokens.
    "per task", "per gig", "gig",
)

# Role heads that are never tech roles even with a tech parenthetical
# ("HR Analyst (Python)", "Operations Executive [SQL]"). Only consulted when
# NOTHING outside the parens matches an include term — "Business Analyst
# (Python)" and "Data Analyst" pass untouched (breadth policy). Surgical on
# purpose: adding a head here is a conscious product call.
NON_TECH_HEADS = (
    "hr", "human resources", "operations", "sales", "marketing",
    "recruiter", "recruitment", "business development",
)

# Hybrid AI titles: full-stack/software markers that promote an AI-titled
# posting to the general 3y software-tenure gate instead of the 2y pure-AI cap.
HYBRID_AI_TITLE_MARKERS = (
    "full stack", "fullstack", "mern", "mean", "frontend", "backend",
    "react", "node", "sde", "software engineer", "software developer",
    "web developer",
)

# Same keyword set the LinkedIn card scraper uses to impute 5.0y/10.0y when no
# stated range exists. An imputed number corroborated by the title itself is
# trustworthy; one triggered by stray card text is not.
_IMPUTED_SENIORITY_MARKERS = (
    "senior", "sr.", "sr ", "lead", "principal", "staff",
    "director", "vp", "vice president", "president", "chief", "head of",
)

_ROMAN_LEVELS = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6}


def _title_suggests_senior(title: str) -> bool:
    low = f" {(title or '').lower()} "
    if any(marker in low for marker in _IMPUTED_SENIORITY_MARKERS):
        return True
    # Spelled-out levels read the same as abbreviations ("Software
    # Development Engineer 4" == "SDE-4", which sailed through to an apply
    # at Flipkart). Normalise before the level check, mirroring Gate 2's
    # SDE-equivalence. Plain "software engineer" is normalised too so the
    # vendor digits attach: "Software Engineer 3" == "SDE 3" (leaked under
    # run-631 otherwise — only the roman "Software Engineer III" rejected).
    low = re.sub(r"\bsoftware development engineer\b", "sde", low)
    low = re.sub(r"\bsoftware engineer\b", "sde", low)
    # Leveled bands read senior at 3+: SDE 4 / SDE-III imply a senior
    # requisition while SDE 1/2 stay junior (run 424 applied SDE-4 sight
    # unseen). Bare III/IV tokens behave the same ("Engineer III").
    level_match = re.search(r"\bsde[\s.\-]*([ivxl]+|\d+)\b", low)
    if level_match:
        token = level_match.group(1)
        level = _ROMAN_LEVELS.get(token, int(token) if token.isdigit() else 0)
        return level >= 3
    return bool(re.search(r"\b(iii|iv|v|vi)\b", low))


def impute_seniority(job: Job) -> bool:
    """Fill missing experience from title seniority markers, all platforms.

    LinkedIn's card scraper does this inline; every other platform leaves exp
    empty and senior titles sail through on 'unknown never rejects' (run 424:
    SDE-4, Sr Lead AI, Eng Lead applied with no stated range). Only fills when
    BOTH bounds are missing, and flags experience_imputed so the gates treat
    the numbers as title-corroborated. Returns True when it filled.
    """
    if job.min_experience is not None or job.max_experience is not None:
        return False
    low = f" {(job.title or '').lower()} "
    if any(k in low for k in ("intern", "trainee", "fresher")):
        job.min_experience, job.max_experience = 0.0, 0.0
    elif _title_suggests_senior(job.title):
        job.min_experience, job.max_experience = 5.0, 10.0
    else:
        return False
    job.experience_imputed = True
    return True


TECH_ALIASES = (
    (r"\bfast\s*api\b", "fastapi"),
    (r"\bnode\s*js\b", "nodejs"),
    (r"\breact\s*js\b", "react"),
    (r"\bnext\s*js\b", "nextjs"),
    (r"\bvue\s*js\b", "vue"),
    (r"\brest\s*api\b", "restapi"),
    (r"\bllm\s*ops\b", "llmops"),
    (r"\bgen\s*ai\b", "genai"),
    (r"\bal(?=[\s/&+-]*(?:ml|engineer|developer|specialist|ops|agent))\b", "ai"),
)


def _normalize_tech_text(text: str) -> str:
    """Normalize technology variations, hyphens, and aliases."""
    if not text:
        return ""
    norm = text.lower()
    norm = re.sub(r"\bdot[\s.-]?net\b|(?<!\w)\.net\b", "dotnet", norm)
    for pattern, replacement in TECH_ALIASES:
        norm = re.sub(pattern, replacement, norm)
    norm = norm.replace("-", " ")
    return " ".join(norm.split())


def _build_searchable_haystack(job: Job) -> str:
    """Construct one unified normalized searchable text for the Job."""
    raw_text = f"{job.title} {job.description} {' '.join(job.tags or [])} {job.company} {job.location}"
    return _normalize_tech_text(raw_text)


def _exact_word_match(word: str, text: str) -> bool:
    """Exact word boundary match after tech normalization."""
    norm_word = _normalize_tech_text(word)
    if not norm_word:
        return False
    pattern = r"\b" + re.escape(norm_word) + r"\b"
    return bool(re.search(pattern, text))


class FilterEngine:
    def __init__(self, rules: FilterRules, candidate: Any | None = None) -> None:
        self.rules = rules
        self.candidate = candidate
        # Pre-normalize rule lists for zero-overhead evaluation
        self._norm_blocked_companies = [c.lower() for c in (rules.blocked_companies or [])]
        self._norm_blocked_locations = [l.lower() for l in (rules.blocked_locations or [])]
        self._norm_allowed_locations = [l.lower() for l in (rules.allowed_locations or [])]
        # Home city for walk-in filtering, derived from the candidate profile
        # (which is populated from config.yaml) instead of a city literal.
        self._home_locations: list[str] = []
        home = str(getattr(candidate, "location", "") or "").strip().lower()
        if home:
            city = home.split(",")[0].strip()
            if city:
                self._home_locations.append(city)
                if city == "bengaluru":
                    self._home_locations.append("bangalore")
                elif city == "bangalore":
                    self._home_locations.append("bengaluru")

    def _experience_verdict(self, job: Job, title: str) -> FilterDecision | None:
        """Experience gates 7-8 as a reusable verdict (None == pass).

        Runs against whatever numbers the job currently carries: card numbers
        at collect time, JD-refreshed numbers at detail stage (Naukri
        enrich() overwrites from JD statements). Unchanged numbers reproduce
        the card-phase verdict, so re-running is idempotent — only newly
        stated bands can newly reject.
        """
        rules = self.rules
        if job.min_experience is None and job.max_experience is None and job.title:
            m_title_above = re.search(
                r"\b(?:above|over|more\s+than)\s+(\d+(?:\.\d+)?)\+?\s*(?:years?|yrs?|yoe|y\b)",
                job.title,
                re.IGNORECASE,
            )
            m_title_exp = re.search(
                r"(?<![.\d])(\d+(?:\.\d+)?)\s*(?:-|–|—|to|\+)\s*(\d+(?:\.\d+)?)?\s*\)?\s*(?:years?|yrs?|yoe|y\b)",
                job.title,
                re.IGNORECASE,
            )
            if m_title_above:
                val = float(m_title_above.group(1))
                if val <= 30:
                    job.min_experience = val
                    job.max_experience = None
            elif m_title_exp:
                lo = float(m_title_exp.group(1))
                hi = float(m_title_exp.group(2)) if m_title_exp.group(2) else (lo + 5.0 if "+" in m_title_exp.group(0) else lo)
                if lo <= 30 and hi <= 30:
                    job.min_experience = lo
                    job.max_experience = hi
        # 7. Dedicated AI/ML Recruiter Reality Gate
        # Candidate has 3y total software experience with 2y commercial AI.
        # Recruiters for DEDICATED AI/ML titles requiring > 2.0 years will
        # immediately reject for lack of tenure — the 2.0y cap stays for pure
        # AI/ML titles only.
        #
        # Adjacent engineering families (data engineering, QA/testing, DevOps,
        # cloud, platform/SRE, database/SQL, support) are SOFTWARE roles, judged
        # on the candidate's 3y software tenure. They deliberately flow through
        # the general 0-3.5y gates (8/9) instead of an AI-domain cap.
        #
        # HYBRID titles (full-stack/software markers alongside AI terms, e.g.
        # "Applied AI Engineer with Fullstack") hire a software engineer first:
        # they are judged on the 3y software tenure via the general gate below,
        # not the 2y AI tenure.
        #
        # Provenance guard: `experience_imputed` numbers are scraper guesses, not
        # recruiter statements. They gate only when the title itself corroborates
        # seniority; otherwise the job flows to ranking/suitability scoring, which
        # still down-weights it via experience decay. Unknown data never rejects.
        is_ai_role = any(term in title for term in DEDICATED_AI_KEYWORDS) or bool(re.search(r"\baiml\b", title))
        is_hybrid_ai = is_ai_role and any(
            term in title for term in HYBRID_AI_TITLE_MARKERS
        )
        exp_trusted = job.min_experience is not None and (
            not job.experience_imputed or _title_suggests_senior(job.title)
        )
        ai_cap = rules.dedicated_ai_max_years
        if is_ai_role and not is_hybrid_ai and exp_trusted and job.min_experience > ai_cap:
            return FilterDecision(
                False,
                SkipReason.FILTER_EXPERIENCE,
                f"dedicated AI/ML role requires {job.min_experience}y > candidate's {ai_cap:g}y AI experience (recruiter will reject)",
            )

        # 8. Numeric experience bounds (provenance-guarded: see gate 7)
        exp = rules.experience
        ceiling = exp.max_years if (exp and exp.max_years is not None) else 4.5
        if exp_trusted and job.min_experience is not None:
            if job.min_experience > ceiling:
                return FilterDecision(
                    False,
                    SkipReason.FILTER_EXPERIENCE,
                    f"requires {job.min_experience}y > ceiling {ceiling}y",
                )
        if exp_trusted and job.max_experience is not None:
            # Recruiter dummy values (e.g. >= 20 yrs on job boards indicate "no upper cap")
            is_dummy_unbounded = job.max_experience >= 20.0
            if not is_dummy_unbounded:
                if job.max_experience < exp.min_years:
                    return FilterDecision(
                        False,
                        SkipReason.FILTER_EXPERIENCE,
                        f"caps at {job.max_experience}y < min {exp.min_years}y",
                    )
                # Fresher-only limit REMOVED per user request (Oct 28 2026):
                # user is fine applying to fresher/fresher-adjacent bands
                # (0-0, 0-1). Run 424's 0-0 apply is no longer treated as
                # wasted. Startup bands below still respect the ceiling.
                # Allow wide startup requisition bands up to the configured
                # ceiling if min_experience <= 3.5y; bands starting above the
                # general ceiling keep a fixed 6.0y safety net.
                max_ceiling = rules.max_experience_band_ceiling if (job.min_experience is not None and job.min_experience <= 3.5) else 6.0
                if job.max_experience > max_ceiling:
                    return FilterDecision(
                        False,
                        SkipReason.FILTER_EXPERIENCE,
                        f"caps at {job.max_experience}y > ceiling {max_ceiling}y (senior requisition)",
                    )
        return None

    # ------------------------------------------------------------ phase one
    def evaluate_card(self, job: Job) -> FilterDecision:
        """Runs against listing-card data only. Cheap, no extra page load."""
        rules = self.rules
        # Naukri posts occasionally arrive with underscore-mangled titles
        # ("Full_stack_developer", run 619). Word-boundary matching treats
        # '_' as a word char, so "full stack" AND block terms ("bpo" in a
        # would-be "bpo_mandatory") both silently miss. Collapse '_' to
        # space once, up front — every gate below matches on the cleaned
        # text; downstream lead matches still use the original job.title.
        title = re.sub(r"[\s_]+", " ", job.title.lower()).rstrip(" .,:;-|").strip()
        # Correct OCR and recruiter font typos where lowercase 'l' was typed instead of uppercase 'I' (e.g. 'al/ml', 'al engineer')
        title = re.sub(r"\bal(?=[\s/&+-]*(?:ml|engineer|developer|specialist|ops|agent))\b", "ai", title)
        company = job.company.lower()
        location = (job.location or "").lower()

        # 0. Check Easy Apply requirement (Card Pre-filter)
        if rules.require_easy_apply and getattr(job, "is_external", False):
            return FilterDecision(
                False, SkipReason.EXTERNAL_APPLY, "apply-on-company-site only (require_easy_apply=True)"
            )

        # 1. Configured title blocklist (check EVERY matching term so a surgical
        # override for one term can never bypass another blocked specialization).
        if rules.title_must_exclude_any:
            for term in rules.title_must_exclude_any:
                hit = _contains_any(title, [term])
                if not hit:
                    continue
                # Surgical check: when an apparent block term is actually part of an
                # explicit target stack or modern compound role:
                # 1) 'data scientist' in a title that explicitly specifies GenAI / Agentic AI
                #    (e.g. 'Junior Data Scientist - GenAI & Agentic AI', 'Data Scientist - LLMs')
                # 2) 'golang' in a title where 'python' is explicitly specified as an alternative/core backend
                #    (e.g. 'Backend engineer(Python/Golang)', 'Python / Golang Developer')
                is_override = False
                if hit == "data scientist" and _contains_any(title, ["genai", "generative ai", "agentic", "rag", "llm"]):
                    is_override = True
                elif hit in ("golang", "golang developer", "golang engineer", "go developer", "go engineer") and _contains_any(title, ["python", "django", "fastapi"]):
                    is_override = True
                elif hit in ("solutions engineer", "solutions engineering") and _contains_any(title, ["ai", "genai", "generative ai", "llm", "agentic"]):
                    is_override = True
                elif hit in ("support engineer", "support engineering") and _contains_any(title, ["cloud", "aws", "azure", "gcp"]):
                    is_override = True
                elif hit in ("frontend", "frontend developer", "frontend engineer", "front end", "front end developer", "front end engineer", "front-end developer", "front-end engineer") and _contains_any(title, ["full stack", "fullstack", "full-stack", "backend", "ai", "genai", "generative ai", "llm", "agentic"]):
                    is_override = True
                elif hit in ("machine learning", "machine learning engineer") and _contains_any(title, ["backend", "back end", "infrastructure", "platform"]):
                    if not self.candidate or "ai" in getattr(self.candidate, "name", "").lower() or "python" in getattr(self.candidate, "name", "").lower():
                        is_override = True
                elif hit == "etl" and _contains_any(title, ["python", "sql", "database", "fastapi", "django", "backend", "data engineer"]):
                    is_override = True
                elif hit in ("infrastructure engineer", "infrastructure") and _contains_any(title, ["cloud", "azure", "aws", "gcp", "devops", "platform", "ai"]):
                    is_override = True
                elif hit == "lead" and _contains_any(title, ["software engineer", "developer", "backend", "ai", "full stack", "fullstack", "tech lead"]) and not _contains_any(title, ["lead qa", "test lead", "lead auditor", "team lead", "sales lead", "project lead"]):
                    is_override = True
                elif hit in ("security engineer", "security specialist", "security analyst") and _contains_any(title, ["ai", "agentic", "automation", "generative ai", "genai", "llm"]):
                    is_override = True
                elif hit == "systems engineer" and _contains_any(title, ["ai", "genai", "generative ai", "llm", "agentic"]):
                    is_override = True
                elif hit in ("mlops", "mlops engineer") and _contains_any(title, ["llmops", "llm ops", "llm", "genai", "generative ai", "agentic"]):
                    is_override = True
                elif hit in ("react native", "react-native") and _contains_any(title, ["python", "django", "fastapi", "backend", "back end"]) and not _contains_any(title, ["mobile"]):
                    is_override = True
                elif hit in ("manual testing", "manual test") and _contains_any(title, ["automation", "automated", "qa engineer", "sdet", "software test", "test engineer", "test analyst", "qa analyst"]):
                    is_override = True
                elif hit in (
                    "ai engineer",
                    "ai developer",
                    "genai engineer",
                    "genai developer",
                    "gen ai developer",
                    "generative ai engineer",
                    "generative ai specialist",
                    "genai specialist",
                    "llm engineer",
                    "llm developer",
                    "ai/ml",
                    "ai ml",
                    "ai solutions",
                    "ai solutions engineer",
                    "full stack ai",
                    "full-stack ai",
                ) and _contains_any(title, ["full stack", "fullstack", "full-stack", "mern", "mean"]):
                    is_override = True

                if not is_override:
                    return FilterDecision(
                        False, SkipReason.FILTER_TITLE, f"title contains blocked term '{hit}'"
                    )

        # 1.1 Dedicated AI Role Separation Gate (Full Stack profile must NOT absorb
        # pure LLM/RAG/AI application roles, while genuine Full Stack AI hybrids and
        # SQL/database roles remain permitted).
        _is_fs_profile = (
            any("full stack" in t for t in rules.title_must_include_any)
            and any(t in rules.title_must_exclude_any for t in ("genai engineer", "llm engineer"))
        )
        if _is_fs_profile and not _contains_any(title, ["full stack", "fullstack", "full-stack", "mern", "mean"]):
            _ded_ai_hit = _contains_any(
                title,
                [
                    "llm",
                    "llms",
                    "large language model",
                    "rag",
                    "genai",
                    "generative ai",
                    "agentic ai",
                    "llmops",
                    "llm ops",
                    "ai application",
                    "ai applications",
                    "ai software engineer",
                    "ai software developer",
                ],
            )
            if _ded_ai_hit:
                return FilterDecision(
                    False,
                    SkipReason.FILTER_TITLE,
                    f"title contains dedicated AI specialization '{_ded_ai_hit}'",
                )

        # 1.1 Disjoint Specialization Reality Gate
        # Candidate is a Full-Stack / Software / AI Engineer (FastAPI, Python, React, TypeScript).
        # Candidate has 0 commercial experience in pure Data Engineering (ETL pipelines, Snowflake, Spark)
        # or Technical Support / IT helpdesk. Recruiters for these specialized roles immediately reject
        # candidates without prior domain experience, exhausting daily platform quotas.
        hit_disjoint = _contains_any(title, DISJOINT_SPECIALIZATIONS)
        if hit_disjoint:
            is_disjoint_override = False
            if hit_disjoint in ("security engineer", "cyber security", "cybersecurity", "infosec", "soc analyst") and _contains_any(title, ["ai", "genai", "generative ai", "llm", "agentic", "automation"]):
                is_disjoint_override = True
            elif hit_disjoint == "systems engineer" and _contains_any(title, ["ai", "genai", "generative ai", "llm", "agentic"]):
                is_disjoint_override = True
            elif hit_disjoint in ("react native", "react-native") and _contains_any(title, ["python", "django", "fastapi", "backend", "back end"]) and not _contains_any(title, ["mobile"]):
                is_disjoint_override = True
            elif hit_disjoint in ("etl developer", "etl engineer") and _contains_any(title, ["python", "sql", "database", "fastapi", "django", "backend", "data engineer"]):
                is_disjoint_override = True

            if not is_disjoint_override:
                candidate_skills = getattr(self.candidate, "core_skills", []) or []
                if not any(hit_disjoint in s.lower() for s in candidate_skills):
                    return FilterDecision(
                        False,
                        SkipReason.FILTER_TITLE,
                        f"title contains disjoint specialization '{hit_disjoint}' (candidate lacks requisite experience; recruiter will reject)",
                    )

        # Bare Naukri testing titles need the full JD to distinguish software QA from other testing work.
        ambiguous_qa = (
            job.platform == "naukri" and title.strip() in _NAUKRI_AMBIGUOUS_QA_TITLES
            and "qa engineer" in rules.title_must_include_any
        )

        # 2. Mandatory Title Role Matching
        if rules.title_must_include_any:
            title_variants = [title]
            tech_norm = _normalize_tech_text(job.title)
            if tech_norm and tech_norm not in title_variants:
                title_variants.append(tech_norm)
            spaced_hyphen = re.sub(r"\s*-\s*", " ", title).strip()
            if spaced_hyphen and spaced_hyphen not in title_variants:
                title_variants.append(spaced_hyphen)
            no_hyphen = re.sub(r"\s*-\s*", "", title).strip()
            if no_hyphen and no_hyphen not in title_variants:
                title_variants.append(no_hyphen)
            if "software development engineer" in title or "software development engineer" in tech_norm:
                sde_equiv = re.sub(r"\bsoftware development engineer\b", "software engineer", tech_norm)
                if sde_equiv not in title_variants:
                    title_variants.append(sde_equiv)
                title_variants.extend(["sde", "software development engineer", "software engineer"])

            if re.search(r"\bdev\b", tech_norm):
                dev_equiv = re.sub(r"\bdev\b", "developer", tech_norm)
                if dev_equiv not in title_variants:
                    title_variants.append(dev_equiv)
            if re.search(r"\bengineering\b", tech_norm):
                eng_equiv = re.sub(r"\bengineering\b", "engineer", tech_norm)
                if eng_equiv not in title_variants:
                    title_variants.append(eng_equiv)
            if re.search(r"\bdev\b", tech_norm) and re.search(r"\bengineering\b", tech_norm):
                both_equiv = re.sub(r"\bengineering\b", "engineer", re.sub(r"\bdev\b", "developer", tech_norm))
                if both_equiv not in title_variants:
                    title_variants.append(both_equiv)

            if re.search(r"\bplatforms\b", tech_norm):
                plat_equiv = re.sub(r"\bplatforms\b", "platform", tech_norm)
                if plat_equiv not in title_variants:
                    title_variants.append(plat_equiv)
            if re.search(r"\bapplications\b", tech_norm):
                app_equiv = re.sub(r"\bapplications\b", "application", tech_norm)
                if app_equiv not in title_variants:
                    title_variants.append(app_equiv)
            if "(" in title or "[" in title or "+" in title:
                spaced_parens = re.sub(r"([a-zA-Z0-9])\(", r"\1 (", title)
                spaced_parens = re.sub(r"\)([a-zA-Z0-9])", r") \1", spaced_parens)
                spaced_parens = re.sub(r"\+", " + ", spaced_parens)
                spaced_parens = re.sub(r"[\s_]+", " ", spaced_parens).strip(" .,:;-|")
                if spaced_parens not in title_variants:
                    title_variants.append(spaced_parens)
                no_parens = re.sub(r"[()\[\]+]", " ", title)
                no_parens = re.sub(r"[\s_]+", " ", no_parens).strip(" .,:;-|")
                if no_parens not in title_variants:
                    title_variants.append(no_parens)

            if _contains_any(title, ["machine learning", "machine learning engineer"]) and _contains_any(title, ["backend", "back end"]):
                title_variants.extend(["ai backend", "ai backend engineer", "python backend engineer"])

            if re.search(r"\bai[- ](?:led|first|powered|driven|native|augmented)\b", tech_norm):
                title_variants.extend(["ai developer", "ai engineer", "ai applied developer", "ai applied engineer"])

            if "/" in job.title or "&" in job.title:
                compound_delims = r"\s*(?:/|&)\s*"
                parts = [p.strip().lower() for p in re.split(compound_delims, job.title) if p.strip()]
                if len(parts) >= 2:
                    suffix_match = re.search(r"\b(engineers?|developers?|specialists?|architects?|consultants?|analysts?|leads?)\b", parts[-1])
                    if suffix_match:
                        raw_suffix = suffix_match.group(0)
                        suffix = raw_suffix[:-1] if raw_suffix.endswith("s") and not raw_suffix.endswith("ss") else raw_suffix
                        for part in parts[:-1]:
                            title_variants.append(f"{part} {suffix}")
                    for part in parts:
                        title_variants.append(part)
                        if part.endswith("s") and not part.endswith("ss"):
                            title_variants.append(part[:-1])

            if "(" in job.title and ")" in job.title:
                parens = re.findall(r"\(([^()]+)\)", job.title)
                head_match = re.search(r"\b(engineers?|developers?|specialists?|architects?|consultants?|analysts?|leads?)\b", job.title.lower().split("(")[0])
                head_suffix = head_match.group(0) if head_match else "engineer"
                if head_suffix.endswith("s") and not head_suffix.endswith("ss"):
                    head_suffix = head_suffix[:-1]
                for p in parens:
                    sub_parts = [sp.strip().lower() for sp in re.split(r",|&|\band\b|/", p) if sp.strip()]
                    for sp in sub_parts:
                        title_variants.append(sp)
                        title_variants.append(f"{sp} {head_suffix}")

            matched_title_term = any(_contains_any(v, rules.title_must_include_any) for v in title_variants)
            if not matched_title_term and not ambiguous_qa:
                return FilterDecision(
                    False,
                    SkipReason.FILTER_TITLE,
                    f"title '{job.title}' lacks required role keywords from title_must_include_any",
                )
            # Role-head check: when the ONLY include match comes from
            # parenthetical garnish ("HR Analyst – Python", "Operations
            # Executive (SQL)"), the head decides. A non-tech head
            # (hr/operations/sales/...) with a tech garnish is not a tech
            # role. Breadth-safe: heads like "Business Analyst" or
            # "Data Analyst" are untouched — only listed non-tech heads
            # block, and only when nothing outside the parens matched.
            paren_contents = " ".join(
                part
                for match in re.findall(r"\(([^()]*)\)|\[([^\[\]]*)\]", job.title)
                for part in match
                if part
            )
            if paren_contents:
                head = re.sub(r"\([^()]*\)|\[[^\[\]]*\]", " ", job.title)
                if not _contains_any(head, rules.title_must_include_any):
                    non_tech_head = _contains_any(head, NON_TECH_HEADS)
                    if non_tech_head:
                        return FilterDecision(
                            False,
                            SkipReason.FILTER_TITLE,
                            f"non-tech role head '{non_tech_head}' with tech garnish only ({job.title})",
                        )

        # 2.1 For broad engineering titles, verify matching core tech stack
        if self.candidate:
            broad_generic_titles = {
                "software engineer", "software developer", "sde", "sde 1", "sde 2",
                "sde-1", "sde-2", "sde i", "sde ii", "developer", "engineer", "programmer",
                "member of technical staff", "associate software engineer",
                "software development engineer", "software development engineer 1", "software development engineer 2",
            }
            is_broad_title = any(
                _contains_any(title, [bt]) for bt in broad_generic_titles
            )
            specialized_tech_in_title = _contains_any(
                title,
                [
                    "react", "node", "python", "mern", "frontend", "backend", "full stack",
                    "fullstack", "full-stack", "ai", "ml", "fastapi", "django", "llm", "genai", "qa",
                    "automation", "sdet", "devops", "cloud", "database", "sql", "chat bot",
                    "chatbot", "agentic", "prompt", "rag", "deep learning", "machine learning",
                ],
            ) is not None
            if is_broad_title and not specialized_tech_in_title and not ambiguous_qa:
                # Do NOT reject if description/tags are not loaded (e.g. search cards)
                # or if the title is explicitly a target software role requested in title_must_include_any
                has_card_content = bool(job.tags or job.description)
                is_target_role = any(
                    _contains_any(title, [tr])
                    for tr in (
                        "software engineer", "software developer", "sde", "associate software engineer",
                        "junior software engineer", "full stack", "fullstack", "full-stack", "backend developer",
                        "frontend developer", "frontend engineer", "front end developer", "front end engineer",
                        "software development engineer", "founding engineer", "web developer", "application developer",
                        "test engineer", "software test", "quality assurance", "sdet", "qa engineer", "qa automation",
                        "automation tester", "automation test engineer", "qa analyst", "test analyst",
                        "ai developer", "ai engineer", "genai", "generative ai", "llm", "chat bot",
                        "chatbot", "prompt engineer", "prompt engineering", "agentic"
                    )
                )
                if has_card_content and not is_target_role:
                    haystack = _build_searchable_haystack(job)
                    core_skills = getattr(self.candidate, "core_skills", [])
                    sec_skills = getattr(self.candidate, "secondary_skills", [])
                    bonus_skills = getattr(self.candidate, "bonus_skills", [])
                    has_core_match = any(
                        _exact_word_match(s, haystack)
                        for s in list(core_skills) + list(sec_skills) + list(bonus_skills)
                    )
                    if not has_core_match:
                        return FilterDecision(
                            False,
                            SkipReason.FILTER_TITLE,
                            f"generic title '{job.title}' lacks matching candidate core skills in listing tags",
                        )

        # 3. Blocked companies
        if self._norm_blocked_companies:
            hit = _contains_any(company, self._norm_blocked_companies)
            if hit:
                return FilterDecision(
                    False, SkipReason.FILTER_COMPANY, f"blocked company '{hit}'"
                )

        # 4. Blocked locations
        if self._norm_blocked_locations:
            hit = _contains_any(location, self._norm_blocked_locations)
            if hit:
                return FilterDecision(
                    False, SkipReason.FILTER_LOCATION, f"blocked location '{hit}'"
                )

        # 5. Allowed locations & remote check
        if self._norm_allowed_locations:
            haystack = f"{title} {location} {' '.join(job.tags or [])}".lower()
            remote_ok = any(kw in haystack for kw in REMOTE_KEYWORDS)
            if _contains_any(location, self._norm_allowed_locations) is None and not remote_ok:
                return FilterDecision(
                    False, SkipReason.FILTER_LOCATION, f"location '{job.location}' not allowed"
                )

        # 6. Walk-in check: drives in the configured home city are allowed to
        # apply and alert. With no configured home city, fail open rather than
        # rejecting every walk-in against a guessed city.
        if (
            rules.skip_walkin
            and job.is_walkin
            and self._home_locations
            and not any(city in location for city in self._home_locations)
        ):
                home_label = self._home_locations[0].title()
                return FilterDecision(
                    False,
                    SkipReason.WALKIN,
                    f"walk-in drive outside {home_label} ({job.location})",
                )

        # 7-8. Experience gates (shared helper: re-run at detail stage on
        # JD-refreshed numbers — see evaluate_detail).
        exp_verdict = self._experience_verdict(job, title)
        if exp_verdict is not None:
            return exp_verdict

        # 9. Salary, freshness, rating
        if rules.min_salary_lpa is not None:
            effective_salary = job.max_salary_lpa if job.max_salary_lpa is not None else job.min_salary_lpa
            # Phantom-salary guard: no real annual offer sits under 1 LPA —
            # sub-1.0 figures are parser hallucinations (experience bands or
            # equity digits misread as pay, e.g. Wellfound "0-1 Yrs" -> 0.0).
            # Unknown never rejects, so they read as undisclosed instead of
            # killing the job.
            if (
                effective_salary is not None
                and effective_salary >= 1.0
                and effective_salary < rules.min_salary_lpa
            ):
                return FilterDecision(
                    False,
                    SkipReason.FILTER_SALARY,
                    f"max offer {effective_salary} LPA < min {rules.min_salary_lpa} LPA",
                )

        if rules.max_posted_days is not None and job.posted_days_ago is not None and job.posted_days_ago > rules.max_posted_days:
            return FilterDecision(
                False,
                SkipReason.FILTER_FRESHNESS,
                f"posted {job.posted_days_ago}d ago > {rules.max_posted_days}d",
            )

        if (
            rules.max_applicants is not None
            and job.applicant_count is not None
            and job.applicant_count > rules.max_applicants
        ):
            return FilterDecision(
                False,
                SkipReason.FILTER_REJECTED,
                f"{job.applicant_count}+ applicants > max {rules.max_applicants} (crowded)",
            )

        if rules.min_rating is not None and job.rating is not None and job.rating < rules.min_rating:
            return FilterDecision(
                False, SkipReason.FILTER_RATING, f"rating {job.rating} < {rules.min_rating}"
            )

        # 10. Description snippet & tags blocklist (pre-navigation)
        if rules.description_must_exclude_any and job.description:
            hit = _contains_any(job.description.lower(), rules.description_must_exclude_any)
            if hit:
                return FilterDecision(
                    False, SkipReason.FILTER_DESCRIPTION, f"snippet contains '{hit}'"
                )

        return FilterDecision(True)

    # ------------------------------------------------------------ phase two
    def evaluate_detail(self, job: Job) -> FilterDecision:
        """Re-runs description rules against the full JD text."""
        rules = self.rules
        description = " ".join(job.description.lower().split())
        if (
            job.platform == "naukri" and job.title.lower().strip() in _NAUKRI_AMBIGUOUS_QA_TITLES
            and not (
                _contains_any(description, _SOFTWARE_QA_EVIDENCE)
                or (_contains_any(description, ("software products",))
                    and _contains_any(description, ("automated testing scripts",)))
            )
        ):
            return FilterDecision(False, SkipReason.FILTER_DESCRIPTION,
                                  "Generic testing title lacks software QA evidence in the full JD")
        if not description:
            return FilterDecision(True)

        genai_years = getattr(self.candidate, "generative_ai_years", None)
        if genai_years is not None:
            for requirement in re.finditer(
                r"(?<![\w./-])(\d+(?:\.\d+)?)(?:\s*[-–—]\s*\d+(?:\.\d+)?|\+)?"
                r"\s+years?(?:\s+of)?\s+(?:hands-on\s+|professional\s+|relevant\s+)?"
                r"(?:experience\s+(?:in|with)|(?:experience\s+)?(?:in\s+|with\s+|spent\s+in\s+|spent\s+)?(?:building|developing|deploying|shipping|designing|working\s+with))\s+"
                r"(?:production\s+)?"
                r"(?:gen\s*ai|generative\s+ai|ai\s+engineering|artificial\s+intelligence|ai\s*/\s*ml|ai\s+and\s+ml|ai|llms?(?:\s+(?:engineering|applications?|apps?))?|rag|agentic\s+ai)\b",
                description,
            ):
                minimum = float(requirement[1])
                context = description[max(0, requirement.start() - 36):requirement.start()]
                trailing = description[requirement.end():min(len(description), requirement.end() + 80)]
                has_blocked_alt = bool(re.search(r"\b(?:sap|abap|salesforce|pega|cobol|mainframe|c#|\.net|java)\b", trailing))
                has_backend_alt = (not has_blocked_alt) and bool(
                    re.search(r"^\s*or\s+(?:in\s+)?(?:backend(?:\s+software|\s+web)?|python(?:\s+backend|\s+software)?|full\s*stack|fastapi|django|node(?:\.js)?|web\s+development)\b", trailing)
                )
                effective_tenure = 3.0 if has_backend_alt else genai_years
                is_optional = bool(
                    re.search(r"\b(?:preferred|nice to have|plus|optional)\s*:?\s*$", context)
                    or re.search(r"^\s*(?:is\s+)?(?:preferred|nice to have|a plus|optional)\b", trailing)
                )
                if minimum > effective_tenure and not is_optional:
                    return FilterDecision(False, SkipReason.FILTER_EXPERIENCE,
                                          f"JD requires {minimum:g}y in GenAI, candidate has {effective_tenure:g}y")

        if rules.description_must_exclude_any:
            hit = _contains_any(description, rules.description_must_exclude_any)
            if hit:
                return FilterDecision(
                    False, SkipReason.FILTER_DESCRIPTION, f"JD contains blocked term '{hit}'"
                )

        if rules.description_must_include_any and _contains_any(description, rules.description_must_include_any) is None:
            return FilterDecision(
                False,
                SkipReason.FILTER_DESCRIPTION,
                "JD lacks any required keyword",
            )

        # Numeric re-gate on JD-refreshed numbers: enrich() overwrites card
        # numbers from JD statements, so a card that passed (or carried
        # unknown numbers) can now fail honestly — e.g. card "2-4 Yrs" whose
        # JD demands "6-8 years" is a guaranteed recruiter reject, not an
        # application. Unchanged numbers reproduce the card-phase verdict
        # (idempotent); only newly stated bands can newly reject.
        exp_verdict = self._experience_verdict(job, job.title.lower())
        if exp_verdict is not None:
            return exp_verdict

        return FilterDecision(True)
