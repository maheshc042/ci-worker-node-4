"""
LinkedIn Easy Apply Platform Implementation.

Features:
- Exact 30 Target Roles Boolean Query with Entry & Associate Levels (f_E=2,3) and 24h Freshness (f_TPR=r86400).
- High-Performance In-Page Split-View Navigation (zero slow full-page reloads).
- Deep Suitability & Spam/Unpaid/Fellowship Filtering.
- State-aware resume routing (per-profile resume files; Naukri attaches the CV
  stored on the profile, so one account == one job family).
- Robust question answering via AnswerEngine (experience, notice period and CTC
  resolved from config.yaml — never hardcoded).
- Automatic Job Search Safety Reminder Handling (Continue/Acknowledge).
- Clean Multi-Step Submission & Modal Confirmation Dismissal.
"""
from __future__ import annotations

import inspect
import re
import time as _time
import urllib.parse
from collections.abc import Callable
from typing import Any

from playwright.async_api import Locator, Page

from ..browser.artifacts import ArtifactStore
from ..browser.resilience import (
    click_if_present,
    first_visible,
    human_pause,
    safe_text,
)
from ..config import AgentConfig, JobProfile, NaukriAccount
from ..core.answers import AnswerEngine, ResolvedAnswer
from ..core.filters import FilterEngine
from ..core.models import (
    ApplicationStatus,
    ApplyOutcome,
    FilterDecision,
    Job,
    ScreeningQuestion,
    SkipReason,
    extract_description_metadata,
)
from ..core.run_policy import RunPolicy
from ..linkedin.analyzer import is_abroad_onsite
from ..logging_setup import get_logger
from ..naukri.parser import extract_jd_experience
from .base import BaseJobPlatform, PlatformWalledError

log = get_logger(__name__)

# High-Relevance Target Roles strictly aligned with candidate profiles (AI/Python & Full Stack/QA)
TARGET_ROLES = [
    "AI Engineer",
    "Generative AI Engineer",
    "GenAI Engineer",
    "AI Developer",
    "ML Engineer",
    "Machine Learning Engineer",
    "LLM Engineer",
    "Python AI Developer",
    "Python Developer",
    "Backend Developer",
    "Back End Developer",
    "Software Engineer",
    "Software Developer",
    "Full Stack Developer",
    "Full Stack Engineer",
    "Frontend Developer",
    "React Developer",
    "Node.js Developer",
    "Web Developer",
    "SDET",
    "Software Development Engineer in Test",
    "QA Automation Engineer",
    "Test Automation Engineer",
    "Forward Deployed Engineer",
    "RAG Engineer",
    "Python Backend Developer",
    "Cloud Engineer",
    "Quality Analyst",
    "QA Engineer",
    "Software Test Engineer",
]

# High-Precision Boolean Queries per Track
AI_TARGET_QUERY = (
    '("AI Engineer" OR "GenAI Engineer" OR "AI Developer" OR '
    '"LLM Engineer" OR "RAG Engineer" OR "Forward Deployed Engineer" OR '
    '"Python Developer" OR "Backend Developer") AND '
    '("Python" OR "AI" OR "LLM" OR "RAG" OR "FastAPI")'
)

FULLSTACK_TARGET_QUERY = (
    '("Full Stack Developer" OR "Software Engineer" OR "Node.js Developer" OR '
    '"Backend Developer" OR "SDET" OR "Cloud Engineer" OR "Quality Analyst") AND '
    '("React" OR "Node" OR "TypeScript" OR "MERN" OR "AWS" OR "QA")'
)

FULL_TARGET_QUERY = (
    '("AI Engineer" OR "GenAI Engineer" OR "Python Developer" OR "Full Stack Developer" OR '
    '"Software Engineer" OR "Node.js Developer" OR "Backend Developer" OR "SDET" OR "Cloud Engineer") AND '
    '("Python" OR "React" OR "Node" OR "FastAPI" OR "AWS")'
)
MODAL_CONTAINER_SELECTORS = [
    "dialog:has(button[aria-label*='Dismiss' i])",
    "dialog",
    "div.jobs-easy-apply-modal",
    "div[data-view-name*='easy-apply']",
    "div[data-test-modal]",
    "div[role='dialog']:has(button[aria-label*='Dismiss' i])",
    "button[aria-label*='Dismiss' i]",
]

_MONTH_NAMES = (
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
)


def _looks_like_option_dump(text: str) -> bool:
    """True when a scraped 'label' is actually the dropdown's option list
    (Month/Year selects) rather than the question — e.g. the Altraize
    Month/Year fields whose container text is just months and years."""
    low = (text or "").lower()
    if not low:
        return False
    months = sum(1 for m in _MONTH_NAMES if m in low)
    years = len(re.findall(r"\b(?:19|20)\d{2}\b", low))
    return months >= 2 or years >= 3


def _parse_applicant_count(text: str) -> int | None:
    """Extract numeric applicant count from a LinkedIn card or detail header."""
    m_ap = re.search(r"over\s+(\d+)\s+(?:applicants?|people clicked apply)", text or "", re.IGNORECASE)
    if m_ap:
        return int(m_ap.group(1)) + 1
    m_ap = re.search(r"(\d+)\s+(?:applicants?|people clicked apply)\b", text or "", re.IGNORECASE)
    if m_ap:
        return int(m_ap.group(1))
    if re.search(r"be an early applicant", text or "", re.IGNORECASE):
        return 5
    return None


def _fit_field_length(ans: str, maxlength: int | None) -> str:
    """Cap a fill value to the input's maxlength (pure).

    A real short answer never exceeds maxlength; an overlong value is the
    wrong answer for this field (Q#40: 140-char bio into a 20-char box),
    so it truncates to maxlength instead of submitting a fragment that
    dies as "Invalid input". Truncation keeps the field filled (required
    fields must not be left blank).
    """
    if maxlength and len(str(ans)) > maxlength:
        return str(ans)[:maxlength]
    return ans


def _numeric_label_cue(label_low: str) -> bool:
    """True when a field label asks for a number (pure).

    Covers plural, singular and typo variants ("years", "year of exp",
    "overal year of exp"). Word-boundaried so "expertise"/"expected"
    never match.
    """
    if any(w in label_low for w in (
        "whole number", "between 0 and", "years", "experience", "months",
        "notice", "days", "rating", "scale", "rate", "ctc", "salary",
        "how many", "integer", "number of", "count of",
    )):
        return True
    # Q#48: "Yoe in ..." labels missed every cue above and fell through to
    # the generic bio. Word-boundaried like the rest.
    return re.search(r"\b(year|years|yr|yrs|yoe|exp|exps)\b", label_low) is not None


def _word_hit(needle: str, haystack: str) -> bool:
    """Whole-token match with punctuation-safe boundaries.

    Plain \\b fails terms that start/end in punctuation: ``\\bc#\\b`` never
    matches "c# developer" and ``\\b\\.net\\b`` never matches ".net
    developer" (no word boundary between start-of-string/space and a
    non-word char). Boundary side is chosen per-edge instead.
    """
    if not needle:
        return False
    left = r"\b" if re.match(r"^\w", needle) else r"(?<!\w)"
    right = r"\b" if re.search(r"\w$", needle) else r"(?!\w)"
    return bool(re.search(left + re.escape(needle) + right, haystack))


def _parse_lpa_range(text: str) -> tuple[float, float] | None:
    """Parse an (lo, hi) pay band in LPA from an option like '4-6 LPA',
    '3 to 5', 'Rs 4,00,000 - 7,00,000' or '50k-80k monthly'. None when the
    option is not a numeric band."""
    t = (text or "").lower().replace(",", "")
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:-|–|—|to)\s*(\d+(?:\.\d+)?)", t)
    if not m:
        return None
    lo, hi = float(m.group(1)), float(m.group(2))
    if "month" in t or "/mo" in t:
        mult = 12.0 / 100000.0
    elif "thousand" in t or re.search(r"\bk\b", t):
        mult = 1000.0 / 100000.0
    elif lo >= 1000:
        mult = 1.0 / 100000.0
    else:
        mult = 1.0
    return (round(lo * mult, 2), round(hi * mult, 2))


def _pick_ctc_option(opt_texts: list[str], expected_lpa: float | None) -> str | None:
    """Return the first pay band containing OUR number, else None.

    Containment only — nearest-above would overstate pay, nearest-below
    would anchor offers down. No band fits means an honest fail, never a
    blind first-option click (run 441: Current CTC ranges).
    """
    if expected_lpa is None:
        return None
    for opt in opt_texts:
        band = _parse_lpa_range(opt)
        if band is not None and band[0] <= expected_lpa <= band[1]:
            return opt.strip()
    return None


def _is_linkedin_host(hostname: str | None) -> bool:
    if not hostname:
        return False
    h = hostname.lower()
    return h == "linkedin.com" or h.endswith(".linkedin.com")


def _linkedin_auth_wall(url: str) -> bool:
    current = urllib.parse.urlsplit(url)
    return not _is_linkedin_host(current.hostname) or any(
        segment in {"login", "uas", "checkpoint", "authwall", "challenge", "security-check", "signup"}
        for segment in current.path.lower().split("/")
    )


_LINKEDIN_GUEST_NAV = "a.nav__button-secondary:text-is('Sign in')"


async def _is_easy_apply_still_visible(page: Page) -> bool:
    try:
        # Check if the target job's top card / apply container still displays Easy Apply
        target = page.locator(
            ".jobs-unified-top-card button:has-text('Easy Apply'), "
            "div.jobs-apply-button button:has-text('Easy Apply'), "
            "button.jobs-apply-button:has-text('Easy Apply'), "
            "div.jobs-s-apply button:has-text('Easy Apply')"
        ).first
        res = target.is_visible()
        if inspect.isawaitable(res):
            return bool(await res)
        return False
    except Exception:
        return False


async def _is_target_job_receipt(page: Page, el) -> bool:
    if el is None:
        return False
    try:
        # Verify that the matched receipt element is not in a similar-jobs, recommendations, or sidebar container
        is_sidebar = el.evaluate("""node => {
            const excluded = node.closest('.jobs-similar-jobs, .similar-jobs, aside, .jobs-search-results, .scaffold-layout__aside');
            return !!excluded;
        }""")
        if inspect.isawaitable(is_sidebar):
            if await is_sidebar:
                return False
    except Exception:
        pass
    return True


async def linkedin_signed_in(page: Page, timeout_ms: int = 3000) -> bool:
    if _linkedin_auth_wall(page.url):
        return False
    try:
        guest_el = page.locator("a.nav__button-secondary:text-is('Sign in'), a[data-tracking-control-name*='guest'], a:text-is('Sign in'), button:text-is('Sign in')").first
        res = guest_el.is_visible()
        if inspect.isawaitable(res) and await res:
            return False
    except Exception:
        pass
    markers = [
        "body:has(main):has(a[href*='/messaging/']):has(a[href*='/mynetwork'])",
        "button[aria-label*='Home' i]",
        "button[aria-label*='Messaging' i]",
        "button[aria-label*='Notifications' i]",
        "button[aria-label*='Me' i]",
        "a[aria-label*='Network' i]",
        "a[href*='/mynetwork']",
        "a.global-nav__primary-link[href*='/jobs']",
        "a[href*='/notifications']",
        "button:has-text('Start a post')",
        "main button:has-text('Start a post')",
        "button.global-nav__me-menu-trigger",
        "img.global-nav__me-photo",
        "nav.global-nav__nav",
    ]
    return await first_visible(page, markers, timeout_ms=timeout_ms) is not None


class LinkedInPlatform(BaseJobPlatform):
    def __init__(
        self,
        page: Page,
        account: NaukriAccount,
        artifacts: ArtifactStore,
        answers: AnswerEngine,
        policy: RunPolicy,
        config: AgentConfig | None = None,
        metrics: Any | None = None,
        location: str = "India",
        days: int = 3,
    ):
        super().__init__(page, account.key, policy)
        self.account = account
        self.artifacts = artifacts
        self.answers = answers
        self.config = config or AgentConfig.load()
        self._metrics = metrics
        self.location = location
        cfg_days = getattr(getattr(self.config, "linkedin", None), "days", None)
        self.days = cfg_days if cfg_days is not None else days
        self._submission_attempts: set[str] = set()
        self._screening_review: list[dict] = []
        self._signed_out_streak: int = 0

    @property
    def platform_name(self) -> str:
        return "linkedin"

    async def ensure_logged_in(self) -> bool:
        """Checks if session is active or allows manual login in headed mode."""
        log.info("linkedin.auth.check")
        try:
            await self.page.goto("https://www.linkedin.com/feed/", wait_until="domcontentloaded", timeout=25000)
            await human_pause(2000, 3000)
        except Exception as exc:
            log.warning("linkedin.auth.nav_failed", error=str(exc))

        # 1. Handle initial loading screen ("Please wait, we are signing you in to this account...")
        # Give LinkedIn up to 15 seconds to finish its client-side authentication handshake.
        for _ in range(25):
            cur_url = self.page.url.lower()
            if any(x in cur_url for x in ("checkpoint", "challenge", "security-check")):
                break
            # Remembered sessions can briefly visit /login or /uas while
            # LinkedIn silently signs in. Observe that transition without
            # entering credentials or bypassing a challenge.
            if await linkedin_signed_in(self.page, timeout_ms=1000):
                log.info("linkedin.auth.session_reused")
                return True
            try:
                import asyncio
                await asyncio.sleep(1)
            except Exception:
                break

        # Check once more if strictly authenticated
        cur_url = self.page.url.lower()
        is_login = any(x in cur_url for x in ("login", "uas", "checkpoint", "authwall"))
        if not is_login and await linkedin_signed_in(self.page, timeout_ms=3000):
            log.info("linkedin.auth.session_reused")
            return True

        is_headless = getattr(getattr(self.config, "browser", None), "headless", True)

        # Check for immediate Cloud IP challenge / checkpoint
        if "checkpoint" in cur_url or "challenge" in cur_url or "security-check" in cur_url:
            log.warning("linkedin.auth.checkpoint_detected", url=cur_url)
            if is_headless:
                log.error(
                    "linkedin.auth.checkpoint_in_headless",
                    msg="LinkedIn security checkpoint encountered in headless CI; skipping LinkedIn gracefully without stalling.",
                )
                return False

        # In headless CI mode, fail-fast without hanging for 120 seconds
        if is_headless:
            log.warning(
                "linkedin.auth.headless_session_missing",
                msg="Signed-in LinkedIn controls were not visible with the saved browser session.",
            )
            return False

        log.warning(
            "linkedin.auth.manual_login_required",
            msg="Please log in to LinkedIn in the browser window. Waiting up to 120 seconds for login confirmation...",
        )
        try:
            deadline = _time.monotonic() + 120
            while _time.monotonic() < deadline:
                if await linkedin_signed_in(self.page, timeout_ms=1500):
                    break
                await human_pause(800, 1200)
            else:
                log.error("linkedin.auth.timeout")
                return False
            log.info("linkedin.auth.manual_login_success")
            return True
        except Exception:
            log.error("linkedin.auth.timeout")
            return False

    def _get_search_url(
        self,
        profile: JobProfile,
        days: int | None = None,
        custom_query: str | None = None,
    ) -> str:
        """Constructs target Easy Apply search URL tailored to candidate profile with freshness."""
        effective_days = days if days is not None else self.days
        tpr_seconds = effective_days * 86400
        if custom_query:
            query = custom_query
        else:
            prof_name = (profile.name or "").lower()
            if any(k in prof_name for k in ["ai", "python", "machine learning", "ml"]):
                query = AI_TARGET_QUERY
            elif any(k in prof_name for k in ["full stack", "web", "frontend", "react"]):
                query = FULLSTACK_TARGET_QUERY
            else:
                query = FULL_TARGET_QUERY


        encoded_keywords = urllib.parse.quote(query)
        encoded_loc = urllib.parse.quote(self.location)

        # f_E=2,3 filters for Entry level (2) and Associate (3)
        return (
            f"https://www.linkedin.com/jobs/search/?"
            f"keywords={encoded_keywords}&location={encoded_loc}"
            f"&f_AL=true&f_TPR=r{tpr_seconds}&f_E=2%2C3&sortBy=DD"
        )

    def evaluate_job_suitability(self, job: Job) -> tuple[bool, str, int]:
        """Deep suitability analysis across all 33 target engineering & support tracks."""
        desc = (job.description or "").lower()
        title = (job.title or "").lower()
        full_text = f"{title} {desc}"

        score = 75

        # 1. Block Non-Relevant Stacks, Senior Leadership & Non-Dev Roles in Title
        # NOTE: "lead" is deliberately NOT blocked on LinkedIn either (same as
        # Cutshort): with 2.5y experience the candidate is offered full-stack
        # lead roles, and seniority is guarded by the 0-3.5y ceiling, not the
        # title blocklist.
        blocked_title_keywords = [
            "principal", "architect", "manager", "director", "head of", "intern", "internship",
            "presales", "pre-sales", "sales", "bpo", "business analyst", "content writer", "seo",
            "java", "spring boot", "spring-boot", ".net", "dotnet", "dot net", "c#", "php", "wordpress",
            "erp", "sap", "salesforce", "gis", "oac", "oracle dba", "mainframe", "teradata", "snowflake", "etl", "aem",
            "security engineer", "cybersecurity", "infosec", "soc analyst",
            "data scientist", "bi developer", "powerbi", "tableau",
            "it support", "helpdesk", "service desk",
            "embedded", "firmware", "hardware", "fpga", "rtos",
        ]
        for blocked_kw in blocked_title_keywords:
            if _word_hit(blocked_kw, title):
                # Allow hybrid roles where Python / FastAPI / Django is explicitly offered alongside Java/C#/.NET
                if blocked_kw in {"java", "spring boot", "spring-boot", "c#", ".net", "dotnet"} and any(
                    _word_hit(allowed, title) for allowed in ["python", "fastapi", "django"]
                ):
                    continue
                return False, f"Excluded role or tech stack ('{blocked_kw}')", 0

        # 1.5 Exact or Partial Target Role Match in Title
        matched_target_role = None
        for role in TARGET_ROLES:
            if role.lower() in title:
                matched_target_role = role
                break

        if matched_target_role:
            score += 20
        else:
            if any(w in title for w in ["developer", "engineer", "specialist", "sdet", "tester", "support", "sre", "qa"]):
                score += 10
            else:
                score -= 15

        # 2. Skip Unpaid / Fellowship / Survey spam postings immediately
        if any(w in title or w in desc for w in ["unpaid", "fellowship", "volunteer", "no salary", "commission only", "pollfish", "survey link"]):
            return False, "Unpaid / Fellowship / Survey spam posting skipped", 0

        # 3. Seniority / Experience Blocker Check (skips strictly 6+, 7+, 8+, 10+ years Principal/Architect/Director)
        # Require experience-related terms so company age ("in business for 10 years") does not trigger.
        senior_exp_pattern = (
            r"(?:(?:minimum|at\s+least|with|\+)\s*)?"
            r"\b(6|7|8|9|10|12|15)\+?\s*(?:-\s*\d+)?\s*(?:years|yrs)\s+"
            r"(?:of\s+)?(?:relevant\s+|work\s+|professional\s+|hands-on\s+)?(?:experience|exp)\b|"
            r"\b(?:experience|exp)\s+(?:of\s+)?(6|7|8|9|10|12|15)\+?\s*(?:-\s*\d+)?\s*(?:years|yrs)\b"
        )
        senior_match = re.search(senior_exp_pattern, desc)
        if senior_match and any(w in title for w in ["principal", "staff", "architect", "director", "head of", "engineering manager", "senior", "sr."]):
            return False, f"Requires senior experience ({senior_match.group(0)})", 20

        # 4. Location / Remote compatibility (Filter foreign on-site and US-restricted roles strictly)
        loc_str = (job.location or "").lower()
        is_foreign = any(c in loc_str for c in ["united states", "usa", "u.s.", "uk", "united kingdom", "canada", "germany", "australia", "austin", "texas", "california", "london"])
        is_india = any(c in loc_str for c in ["india", "bengaluru", "bangalore", "hyderabad", "mumbai", "pune", "delhi", "noida", "gurgaon", "chennai", "kolkata", "ahmedabad"])
        loc_remote = any(k in loc_str or k in title for k in ["remote", "work from home", "wfh", "anywhere"])

        if not is_india:
            if is_abroad_onsite(job.location or "") or is_abroad_onsite(desc):
                return False, f"Foreign on-site or US-restricted location ({job.location})", 10

            us_restriction_patterns = [
                "us only", "u.s. only", "usa only", "united states only",
                "must be located in the us", "must be located in the u.s.", "must be located in the united states",
                "must reside in the us", "must reside in the u.s.", "must reside in the united states",
                "us work authorization", "u.s. work authorization", "authorized to work in the us",
                "authorized to work in the united states", "legally authorized to work in the united states",
                "us citizen", "u.s. citizen", "security clearance", "w2 only", "c2c only",
            ]
            if any(p in desc or p in loc_str for p in us_restriction_patterns):
                return False, "US work authorization or US residency required", 0

            if is_foreign and not loc_remote:
                return False, f"Foreign on-site location ({job.location})", 10

        if is_india or loc_remote:
            score += 5

        # 5. Technical Skills Recognition Across Tracks
        track_keywords = [
            "python", "fastapi", "django", "llm", "genai", "gen ai", "generative ai", "langchain", "machine learning", "rag", "pytorch", "ai agent", "agentic", "nlp", "chatbot",
            # Bare AI/ML family tokens: the two most common tokens in the
            # candidate's target titles ("AI Engineer", "AI/ML Engineer",
            # "Gen AI Engineer") matched NOTHING above, so 100 real jobs died
            # on "No candidate-stack overlap" (Oct 2026 audit). Whole-token
            # matching keeps this surgical: "ai" never fires inside "airbnb",
            # "ml" never fires inside "html"/"email".
            "ai", "ml", "artificial intelligence", "ai/ml", "deep learning",
            "react", "node", "javascript", "typescript", "full stack", "fullstack", "full-stack", "frontend", "front-end", "backend", "back-end", "next.js", "express", "postgresql", "mongodb", "rest api",
            "mean", "mean stack", "mern", "website", "forward deployment", "deployment",
            "qa", "testing", "automation", "playwright", "selenium", "pytest", "sdet", "tester", "software tester", "software engineer in test", "test automation", "manual testing", "api testing",
            "aws", "cloud", "docker", "kubernetes", "linux", "devops", "sre", "ci/cd", "terraform",
            "technical support", "application support", "production support", "it support", "l2 support", "troubleshooting", "jira", "incident management"
        ]

        matched_skills = [k for k in track_keywords if _word_hit(k, full_text)]
        if matched_skills:
            score += min(len(matched_skills) * 2, 20)

        # Quality gate: a title with zero candidate-stack overlap must not
        # pass on role-name + geography alone (was 75+10+5=90 before for a
        # bare "Software Engineer"). Mirrors Naukri's broad-title gate in
        # core/filters.py — run 377 applied five stacking-empty generic SWEs
        # plus an automotive High-Integrity role on title alone.
        if not matched_skills:
            return False, "No candidate-stack overlap in title/JD", 0

        is_suitable = score >= 60
        match_info = f"Matched '{matched_target_role}'" if matched_target_role else "Skills aligned"
        reason = f"{match_info} (Score: {score}/100)" if is_suitable else f"Low relevance score ({score}/100)"
        return is_suitable, reason, score

    @staticmethod
    async def _modal_visible(modal) -> bool:
        """Visibility probe that never raises (stale handles return False)."""
        try:
            return bool(modal is not None and await modal.is_visible())
        except Exception:
            return False

    async def _resolve_modal(self):
        """Locate the Easy Apply dialog container. Returns a Locator or None."""
        dismiss_btn = await first_visible(
            self.page,
            ["button[aria-label*='Dismiss' i]", "button[data-test-modal-close-btn]"],
            timeout_ms=5000,
        )
        if dismiss_btn:
            # NOTE: never resolve the modal to the bare Dismiss button
            # itself — filling inputs scoped to a button silently no-ops.
            modal = self.page.locator(
                "dialog[open]:has(button[aria-label*='Dismiss' i]), "
                "dialog:has(button[aria-label*='Dismiss' i]), "
                "div[role='dialog']:has(button[aria-label*='Dismiss' i]), "
                "dialog[open], "
                "div.jobs-easy-apply-modal:visible, "
                "div[data-test-modal]:visible, "
                "div[data-view-name*='easy-apply']:visible"
            ).first
            try:
                tag = (await modal.evaluate("el => el.tagName || ''")).strip().upper()
                if tag == "BUTTON":
                    modal = None  # fall through to container search below
            except Exception:
                pass
        else:
            modal = None
        if modal is None:
            modal = await first_visible(
                self.page,
                [
                    "dialog[open]:has(button[aria-label*='Dismiss' i])",
                    "dialog:has(button[aria-label*='Dismiss' i])",
                    "dialog[open]",
                    "dialog:visible",
                    "div.jobs-easy-apply-modal",
                    "div[data-view-name*='easy-apply']",
                    "div.artdeco-modal[role='dialog']",
                    "div[role='dialog']:visible",
                ],
                timeout_ms=3500,
            )
        return modal

    _FALLBACK_ADVANCE_LABELS = (
        "continue", "next", "review",
    )
    _FALLBACK_EXCLUDE_LABELS = (
        "dismiss", "close", "back", "cancel", "exit", "later",
        "save and exit", "save & exit",
    )

    @staticmethod
    async def _modal_button_labels(modal, limit: int = 12) -> list[str]:
        """Visible button labels inside the modal for diagnostics. Never raises."""
        try:
            out: list[str] = []
            for btn in await modal.locator("button").all():
                try:
                    if not await btn.is_visible():
                        continue
                except Exception:
                    continue
                try:
                    text = ((await btn.inner_text(timeout=1000)) or "").strip()
                except Exception:
                    continue
                if text and text not in out:
                    out.append(text)
                if len(out) >= limit:
                    break
            return out
        except Exception:
            return []

    @staticmethod
    async def _empty_required_fields(modal, limit: int = 8) -> list[str]:
        """Name the controls behind LinkedIn's generic "Required field unfilled".

        Run 590 (SRS): four questions were answered, the step still refused to
        advance, and the audit detail only said "Required field unfilled" —
        leaving no way to tell which control was actually blocking. This
        reports visible, empty text/select controls with their label (and a
        ``required`` marker) so the next run's log is actionable. Never raises.
        """
        out: list[str] = []
        try:
            controls = await modal.locator(
                "input:not([type='hidden']):not([type='file']), select, textarea"
            ).all()
        except Exception:
            return out
        for ctrl in controls:
            try:
                if not await ctrl.is_visible():
                    continue
                tag = (await ctrl.evaluate("el => el.tagName.toLowerCase()")) or ""
                typ = ((await ctrl.get_attribute("type")) or "").lower()
                if tag == "input" and typ in {"checkbox", "radio", "submit", "button", "file"}:
                    continue
                if ((await ctrl.input_value()) or "").strip():
                    continue
                label = ((await ctrl.get_attribute("aria-label")) or "").strip()
                if not label:
                    label = await ctrl.evaluate(
                        "el => { const f = el.closest('.jobs-easy-apply-form-element,"
                        " .fb-dash-form-element, .artdeco-text-input--container,"
                        " [data-test-form-element]');"
                        " const l = f && f.querySelector('label, legend');"
                        " return l ? (l.innerText || '').trim() : ''; }"
                    ) or ""
                required = bool(await ctrl.evaluate(
                    "el => !!(el.required || el.getAttribute('aria-required') === 'true')"
                ))
                out.append(
                    f"{'required ' if required else ''}{tag}"
                    f"[{typ}]:{(label or 'unlabeled')[:80]}"
                )
                if len(out) >= limit:
                    break
            except Exception:
                continue
        return out

    @classmethod
    async def _fallback_action_button(cls, modal):
        """Broader advancer sweep when the standard Next/Review lookup misses.

        Run 543: Easy Apply steps died with inputs:0 and an empty modal while
        the advancer wore a non-standard label. Only exact allowlist labels
        qualify, and anything reading as abandon/navigation (Back, Dismiss,
        Save and exit...) is excluded. Modal-scoped, first visible match.
        Never raises; None when nothing safe qualifies.
        """
        try:
            for btn in await modal.locator("button").all():
                try:
                    if not await btn.is_visible():
                        continue
                except Exception:
                    continue
                try:
                    text = ((await btn.inner_text(timeout=1000)) or "").strip()
                except Exception:
                    continue
                low = text.lower()
                if not low or any(x in low for x in cls._FALLBACK_EXCLUDE_LABELS):
                    continue
                if low in cls._FALLBACK_ADVANCE_LABELS:
                    return btn
        except Exception:
            pass
        return None

    _BLOCKED_BOILERPLATE_RES = (
        re.compile(r"^[\W\d/]*$"),
        re.compile(r"^this field is required", re.IGNORECASE),
        re.compile(r"^additional questions", re.IGNORECASE),
        re.compile(r"^\d+\s*of\s*\d+", re.IGNORECASE),
        re.compile(r"^\d+\s*/\s*\d+\s*(characters|words)?$", re.IGNORECASE),
        re.compile(r"^apply to .{0,80} \d+\s*/\s*\d+\s*pages?$", re.IGNORECASE),
        re.compile(r"\b\d+\s+notifications\b", re.IGNORECASE),
        re.compile(r"^(?:back\s+)?(?:review|next|submit)(?:\s+\d+\s+notifications)?$", re.IGNORECASE),
    )
    # Trailing debris from the PREVIOUS question ("...Hyderabad? * Yes No
    # This field is required How many years..."): strip it before kind
    # inference so a text box isn't misread as radio.
    _BLOCKED_LEADING_DEBRIS_RE = re.compile(
        r"^[\*\-\•\s]*(Yes|No)\b[\s\*]*(Yes|No)?\b[\s\*]*"
        r"(This field is required)?[\s\*]*",
        re.IGNORECASE,
    )
    # Char-counter debris ("* 1/20 1 of 20 characters How many...") belongs
    # to the previous question's text box — and "1/20" would otherwise trip
    # the strong-text rule for the current question.
    _BLOCKED_COUNTER_DEBRIS_RE = re.compile(
        r"^\*?\s*(?:Invalid input\s+)?\d+\s*/\s*\d+\s*(\d+\s+of\s+\d+\s+(characters|words))?",
        re.IGNORECASE,
    )
    _BLOCKED_PAGE_HEADER_RE = re.compile(
        r"^(?:Apply\s+to\s+.{1,80}?\s+\d+\s*/\s*\d+\s*pages?\s*)?(?:Additional\s+Questions\s*)?",
        re.IGNORECASE,
    )
    _SELECT_OPTION_BLEED_RE = re.compile(
        r"^\*?\s*Select\s+an\s+option\s+(?:Yes\s+No|(?:Less\s+than\s+)?\d+\s+Days(?:\s+(?:Less\s+than\s+)?\d+\s+Days)*)\s*",
        re.IGNORECASE,
    )
    _SIBLING_CONDITIONAL_BLEED_RE = re.compile(
        r"^.*(?:(?:\*\s*)?This\s+field\s+is\s+required|please\s+(?:provide\s+)?specify\s*[:)]*\s*\*?|please\s+mention[^?*]{0,80}?:\s*\*?)\s+(?=(?:do\s+you|are\s+you|have\s+you|what\s+is|what\s+are|how\s+many|how\s+much|would\s+you|will\s+you|can\s+you)\b)",
        re.IGNORECASE,
    )

    @classmethod
    def _clean_question_text(cls, raw: str) -> str:
        text = cls._BLOCKED_COUNTER_DEBRIS_RE.sub("", raw or "")
        text = cls._BLOCKED_PAGE_HEADER_RE.sub("", text).strip()
        text = cls._SELECT_OPTION_BLEED_RE.sub("", text).strip()
        text = cls._SIBLING_CONDITIONAL_BLEED_RE.sub("", text).strip()
        text = cls._BLOCKED_LEADING_DEBRIS_RE.sub("", text).strip()
        return text

    @staticmethod
    async def _extract_blocked_questions(modal, form_text: str) -> list[dict]:
        """Split a stuck Easy Apply page into per-question review items.

        A whole-page blob ("Q1? Yes No Q2? Yes No Q3? years...") teaches the
        KB nothing: one unanswerable item blocks training for the answerable
        ones beside it (run 564: face-2-face Yes + Python/Docker years died
        next to a Hyderabad presence question). Each ?-chunk becomes its own
        item (cap 4); Yes/No pairs attach as radio options, years/number
        inputs as text. Boilerplate ("This field is required", page counters)
        is dropped. Falls back to the legacy single blob when nothing splits.
        Empty list only when truly nothing extractable (caller keeps FAILED).
        Never raises.
        """
        try:
            labels: list[str] = []
            try:
                candidates = await modal.locator("label, [aria-label]").all()
            except Exception:
                candidates = []
            for el in candidates:
                try:
                    raw = await el.get_attribute("aria-label")
                    text = (raw or "").strip()
                    if not text:
                        try:
                            text = (await el.inner_text(timeout=1000) or "").strip()
                        except Exception:
                            text = ""
                    if text and len(text) < 160 and text not in labels:
                        labels.append(text)
                except Exception:
                    continue
                if len(labels) >= 12:
                    break

            items: list[dict] = []
            # Split embedded LinkedIn "Invalid input X/Y X of Y characters" barriers before
            # question-mark splitting so two adjacent inputs never glue into one review row.
            cleaned_form = re.sub(
                r"\s*\*?\s*Invalid\s+input\s+\d+\s*/\s*\d+\s+\d+\s+of\s+\d+\s+(?:characters|words)\b",
                "\n",
                form_text or "",
                flags=re.IGNORECASE,
            )
            chunks = [
                c.strip()
                for c in re.split(
                    r"(?<=\?)\s*|(?<=\*)\s+(?=(?:What|How|Do|Are|Have|Please|Will|Would|Can|Why|When|Where|Which)\b)|\n+",
                    cleaned_form,
                )
                if c and c.strip()
            ]
            for index, chunk in enumerate(chunks):
                if len(items) >= 6:
                    break
                if len(chunk) < 20:
                    continue
                if any(rx.search(chunk) for rx in LinkedInPlatform._BLOCKED_BOILERPLATE_RES):
                    continue
                core = LinkedInPlatform._clean_question_text(chunk)
                invalid_text_input = bool(re.match(r"^\*?\s*Invalid input\b", chunk, re.I))
                if len(core) < 20 or any(
                    rx.search(core) for rx in LinkedInPlatform._BLOCKED_BOILERPLATE_RES
                ):
                    continue
                # Pair scope is the CLEANED question plus the next chunk's
                # head (this question's trailing options). The raw chunk's
                # own leading pair belongs to the PREVIOUS question —
                # matching on it misclassifies text boxes as radio.
                following = chunks[index + 1] if index + 1 < len(chunks) else ""
                scope = core + " " + following[:40]
                has_yes = re.search(r"\bYes\b", scope) is not None
                has_no = re.search(r"\bNo\b", scope) is not None
                strong_text = invalid_text_input or re.search(
                    r"how many|years of|1\s*/\s*\d+|characters|number",
                    core, re.IGNORECASE,
                )
                weak_text = re.search(
                    r"ctc|salary|compensation|pay|package|notice|location|city|email|phone|name\b|company|"
                    r"college|degree|percent|cgpa|\bdob\b|birth|passport|visa",
                    core, re.IGNORECASE,
                )
                if has_yes and has_no and not strong_text:
                    items.append({
                        "text": core[:500],
                        "kind": "radio",
                        "options": ["Yes", "No"],
                    })
                elif strong_text or weak_text:
                    items.append({"text": core[:500], "kind": "text", "options": []})
            if items:
                return items
            text = (form_text or "").strip()[:500]
            if text or labels:
                return [{
                    "text": text or "LinkedIn Easy Apply blocked step",
                    "kind": "unknown",
                    "options": labels,
                }]
            return []
        except Exception:
            return []

    def _filter_unanswered_blocked(self, items: list[dict], job_id: str) -> list[dict]:
        """Drop modal questions that the AnswerEngine already resolves so a single
        unanswered field does not spam review alerts with sibling questions."""
        if not items:
            return items
        return [
            item
            for item in items
            if self._resolve_screening(
                ScreeningQuestion(
                    text=item.get("text", ""),
                    kind=item.get("kind", "text"),
                    options=item.get("options", []) or [],
                ),
                job_id=job_id,
            ) is None
        ]

    _CURRENT_CARD = "[role='button'][componentkey^='job-card-component-ref-']"
    _SEARCH_CARDS = (
        ".jobs-search-results-list li, .scaffold-layout__list-container li, li.jobs-search-results__list-item, "
        "div.job-card-container, div[data-job-id], div.base-card, div.base-search-card, "
        "ul.jobs-search__results-list li, div[data-entity-urn*='jobPosting'], " + _CURRENT_CARD
    )

    async def _scroll_and_extract_cards(
        self,
        scrape_target: int,
        exclude_job_ids: set[str],
        seen_ids: set[str],
        jobs: list[Job],
    ) -> int:
        """Scrolls the job listings pane and extracts fresh job cards."""
        try:
            await self.page.wait_for_selector(
                self._SEARCH_CARDS,
                timeout=12000,
            )
        except Exception:
            pass

        # Scroll the listings pane (supporting both split-view and grid layouts)
        list_pane = await first_visible(
            self.page,
            [
                ".jobs-search-results-list",
                ".scaffold-layout__list",
                "div[class*='jobs-search-results-list']",
                ".jobs-search__results-list",
                "ul.jobs-search__results-list",
                "main",
            ],
            timeout_ms=3000,
        )
        if list_pane:
            try:
                await list_pane.hover()
            except Exception:
                pass

        # Scroll until the card count stabilises (lazy-load needs more
        # than a fixed 6 wheels on dense result pages).
        _last_count = -1
        _stable = 0
        for _ in range(10):
            try:
                await self.page.mouse.wheel(0, 700)
                await human_pause(500, 1000)
            except Exception as exc:
                log.debug("linkedin.fetch.scroll_wheel_failed", error=str(exc))
            try:
                _n = await self.page.locator(self._SEARCH_CARDS).count()
            except Exception as exc:
                log.debug("linkedin.fetch.card_count_failed", error=str(exc))
                break
            if _n <= _last_count:
                _stable += 1
                if _stable >= 3:
                    break
            else:
                _stable = 0
            _last_count = _n

        card_locators = self.page.locator(self._SEARCH_CARDS)
        total_cards = await card_locators.count()
        if total_cards == 0:
            return 0

        page_added = 0
        for idx in range(total_cards):
            if len(jobs) >= scrape_target:
                break
            try:
                card = card_locators.nth(idx)
                if not await card.is_visible():
                    await card.scroll_into_view_if_needed()
                    await human_pause(100, 200)
                if not await card.is_visible():
                    continue

                component = await card.get_attribute("componentkey") or ""
                current_layout = component.startswith("job-card-component-ref-")
                if current_layout:
                    paragraphs = card.locator("p")
                    title_el = paragraphs.first.locator("span[aria-hidden='true']").first
                    company_el = paragraphs.nth(1)
                    loc_el = paragraphs.nth(2)
                else:
                    title_el = card.locator("a.job-card-list__title, a.base-card__full-link, .base-search-card__title, h3, a[href*='/jobs/view/'], strong").first
                    company_el = card.locator(".job-card-container__primary-description, .artdeco-entity-lockup__subtitle, span.job-card-container__publisher, .job-card-container__company-name, h4, a.hidden-nested-link, .base-search-card__subtitle").first
                    loc_el = card.locator(".job-card-container__metadata-item, .artdeco-entity-lockup__caption, .job-search-card__location, .base-search-card__metadata").first

                title = (await safe_text(title_el)).strip()
                title = re.sub(r"\s+with verification\b", "", title, flags=re.IGNORECASE).strip()
                title = re.sub(r"\bBe an early applicant\b", "", title, flags=re.IGNORECASE).strip()
                half_len = len(title) // 2
                if half_len > 3 and title[:half_len].strip() == title[half_len:].strip():
                    title = title[:half_len].strip()
                company = (await safe_text(company_el)).strip()
                location = (await safe_text(loc_el)).strip()

                if not title or len(title) < 3 or title.lower() in ("be an early applicant", "early applicant"):
                    continue

                card_url = ""
                if await title_el.count() > 0:
                    card_url = (await title_el.get_attribute("href") or "").split("?")[0]
                if card_url and not card_url.startswith("http"):
                    card_url = f"https://www.linkedin.com{card_url}"

                raw_id = None
                entity_urn = component or await card.get_attribute("data-entity-urn") or await card.get_attribute("data-job-id") or ""
                urn_match = re.search(r"(\d{7,})", entity_urn)
                if urn_match:
                    raw_id = urn_match.group(1)
                if not raw_id and card_url:
                    url_match = re.search(r"/view/.*?(\d{7,})", card_url) or re.search(r"(\d{7,})", card_url)
                    if url_match:
                        raw_id = url_match.group(1)
                if not raw_id:
                    raw_id = Job.stable_id(card_url, title, company)
                job_id = f"linkedin-{raw_id}"

                if job_id in exclude_job_ids or job_id in seen_ids:
                    continue
                seen_ids.add(job_id)

                card_text = (await safe_text(card)).strip()
                # Easy Apply signal from the card footer. This search always
                # runs with f_AL=true (Easy Apply filter), so a rendered card
                # WITHOUT the "Easy Apply" footer contradicts LinkedIn's own
                # filter and is overwhelmingly a company-site posting: mark it
                # external so gate 0 rejects it in ~0s instead of burning
                # ~20s per job at apply time (run 360: 22 externals, 0 applies).
                # Already-applied cards stay unknown so apply-time classifies
                # them correctly as ALREADY_APPLIED, not EXTERNAL.
                card_low = card_text.lower()
                if "easy apply" in card_low:
                    easy_apply: bool | None = True
                elif re.search(r"\bapplied\b", card_low):
                    easy_apply = None
                else:
                    easy_apply = False
                # Applicant count straight off the card ("57 applicants" -> 57,
                # "Over 100 applicants" -> 101, "Be an early applicant" -> 5).
                applicants = _parse_applicant_count(card_text)
                # Posted age straight off the card ("3 days ago" -> 3). Without
                # this the 24h plan gate can never fire (unknown never rejects)
                # and stale jobs sail to apply time — the exact leak behind the
                # 3-day-old 100+ applicant jobs. None when unstated: unknown
                # still never rejects.
                posted_days: int | None = None
                card_age = f"{title} {card_text}".lower()
                if re.search(r"\bjust now\b|few minutes|seconds? ago|today\b", card_age):
                    posted_days = 0
                elif "yesterday" in card_age:
                    posted_days = 1
                else:
                    # "ago" anchor is mandatory: without it an experience range
                    # ("3-5 years") misreads as a posted age. LinkedIn always
                    # renders card dates as relative ("3 days ago").
                    m_age = re.search(
                        r"(\d+)\s*(hours?|hrs?|h|days?|d|weeks?|w|months?|mos?|years?|y)\s+ago\b",
                        card_age,
                    )
                    if m_age:
                        n = int(m_age.group(1))
                        unit = m_age.group(2).lower()
                        if unit.startswith("h"):
                            posted_days = 0
                        elif unit.startswith("w"):
                            posted_days = n * 7
                        elif unit.startswith("mo"):
                            posted_days = n * 30
                        elif unit.startswith("y"):
                            posted_days = n * 365
                        else:
                            posted_days = n
                min_exp, max_exp = None, None
                exp_imputed = False
                exp_match = re.search(r"(?<![.\d])(\d+(?:\.\d+)?)\s*(?:-|–|—|to|\+)\s*(\d+(?:\.\d+)?)?\s*\)?\s*(?:years?|yrs?|yoe|y\b)", f"{title} {card_text}", re.IGNORECASE)
                if exp_match:
                    min_exp = float(exp_match.group(1))
                    if exp_match.group(2):
                        max_exp = float(exp_match.group(2))
                    elif "+" in exp_match.group(0):
                        max_exp = min_exp + 5.0
                elif any(k in f"{title} {card_text}".lower() for k in ("principal", "staff", "architect", "director", "head of", "engineering manager")):
                    min_exp = 6.0
                    max_exp = 12.0
                    exp_imputed = True
                elif any(k in f"{title} {card_text}".lower() for k in ("senior", "sr.", "sr ", "lead")):
                    min_exp = 3.5
                    max_exp = 8.0
                    exp_imputed = True
                elif any(k in f"{title} {card_text}".lower() for k in ("intern", "trainee", "fresher")):
                    min_exp = 0.0
                    max_exp = 0.0
                # Walk-in classification: same markers as the Naukri scrape
                # (search.py) so F2F / drive ads from LinkedIn EA feed the
                # walk-in gate (filters.py) and the Telegram radar, instead of
                # applying as ordinary postings with no walk-in tagging.
                card_low = f"{title} {card_text}".lower()
                job = Job(
                    job_id=job_id,
                    title=title,
                    company=company or "Confidential",
                    url=f"https://www.linkedin.com/jobs/view/{raw_id}/" if raw_id.isdecimal() else card_url,
                    location=location,
                    min_experience=min_exp,
                    max_experience=max_exp,
                    experience_imputed=exp_imputed,
                    applicant_count=applicants,
                    easy_apply=easy_apply,
                    posted_days_ago=posted_days,
                    platform="linkedin",
                    is_walkin=(
                        "walk-in" in card_low
                        or "walkin" in card_low
                        or "f2f" in card_low
                        or "face to face" in card_low
                    ),
                )
                jobs.append(job)
                page_added += 1
            except Exception:
                continue
        return page_added

    async def fetch_jobs(self, profile: JobProfile, exclude_job_ids: set[str]) -> list[Job]:
        """Fetches fresh Easy Apply jobs from LinkedIn job search with left-pane scrolling across pages.

        One targeted track query per profile (AI *or* Full Stack — never a
        broad unified query). The orchestrator runs each enabled profile
        sequentially, so multi-persona coverage comes from sequential
        per-profile passes, not from crowding one query.
        """
        current_days = self.days
        prof_name = (profile.name or "").lower()
        if any(k in prof_name for k in ["ai", "python", "machine learning", "ml"]):
            passes = [("AI & Python Track", AI_TARGET_QUERY)]
        elif any(k in prof_name for k in ["full stack", "web", "frontend", "react"]):
            passes = [("Full Stack & QA Track", FULLSTACK_TARGET_QUERY)]
        else:
            passes = [("Default Track", FULL_TARGET_QUERY)]

        target_applies = profile.platform_limits.get(self.platform_name, 50)
        scrape_target = max(50, int(target_applies * 2.5))
        pages_per_pass = 3

        log.info(
            "linkedin.fetch.start",
            profile=profile.name,
            target_applies=target_applies,
            scrape_target=scrape_target,
            days=current_days,
            passes=[p[0] for p in passes],
            pages_per_pass=pages_per_pass,
        )

        jobs: list[Job] = []
        seen_ids: set[str] = set()

        for pass_num, (pass_name, pass_query) in enumerate(passes, start=1):
            if len(jobs) >= scrape_target:
                break

            base_search_url = self._get_search_url(profile, days=current_days, custom_query=pass_query)
            pass_start_count = len(jobs)
            log.info(
                "linkedin.fetch.pass_start",
                pass_num=pass_num,
                total_passes=len(passes),
                pass_name=pass_name,
                collected_so_far=pass_start_count,
            )

            for page_idx in range(pages_per_pass):
                if len(jobs) >= scrape_target:
                    break

                start_offset = page_idx * 25
                target_page_num = page_idx + 1
                log.info(
                    "linkedin.fetch.page_start",
                    pass_name=pass_name,
                    page=target_page_num,
                    start_offset=start_offset,
                    collected_so_far=len(jobs),
                )

                if page_idx == 0:
                    try:
                        await self.page.goto(base_search_url, wait_until="commit", timeout=25000)
                        try:
                            await self.page.wait_for_load_state("domcontentloaded", timeout=10000)
                        except Exception:
                            pass
                        await human_pause(2000, 3500)
                    except Exception:
                        try:
                            await self.page.goto(base_search_url, timeout=25000)
                            await human_pause(2000, 3500)
                        except Exception as exc:
                            log.warning("linkedin.fetch.goto_error", pass_name=pass_name, page=1, error=str(exc))
                            break

                    signed_in = await linkedin_signed_in(self.page, timeout_ms=10000)
                    if not signed_in and not _linkedin_auth_wall(self.page.url):
                        # Slow SPA hydration on /jobs/search/ can delay nav markers past the initial check.
                        await human_pause(2000, 3000)
                        signed_in = await linkedin_signed_in(self.page, timeout_ms=6000)
                    if not signed_in:
                        log.warning("linkedin.fetch.signed_out_or_challenged", pass_name=pass_name, url=self.page.url)
                        raise PlatformWalledError("linkedin authentication was lost before job search")

                    page_added = await self._scroll_and_extract_cards(scrape_target, exclude_job_ids, seen_ids, jobs)
                    log.info("linkedin.fetch.page_done", pass_name=pass_name, page=1, added=page_added, total=len(jobs))
                else:
                    page_clicked = False
                    try:
                        pag_el = await first_visible(
                            self.page,
                            [
                                "ul.artdeco-pagination__pages",
                                ".jobs-search-pagination",
                                "div[class*='pagination']",
                            ],
                            timeout_ms=3000,
                        )
                        if pag_el:
                            await pag_el.scroll_into_view_if_needed()
                            await human_pause(500, 1000)

                        target_page_btn = await first_visible(
                            self.page,
                            [
                                f"button[aria-label='Page {target_page_num}']",
                                f"button[aria-label*='Page {target_page_num}']",
                                f"li[data-test-pagination-page-btn='{target_page_num}'] button",
                                f"ul.artdeco-pagination__pages button:has-text('{target_page_num}')",
                            ],
                            timeout_ms=3000,
                        )
                        if target_page_btn:
                            await target_page_btn.scroll_into_view_if_needed()
                            await human_pause(300, 600)
                            await target_page_btn.click(force=True)
                            log.info("linkedin.fetch.clicked_pagination_button", pass_name=pass_name, page=target_page_num)
                            await human_pause(2500, 4000)
                            page_clicked = True
                    except Exception as exc:
                        log.debug("linkedin.fetch.in_page_pagination_failed", pass_name=pass_name, page=target_page_num, error=str(exc))

                    if not page_clicked:
                        search_url = f"{base_search_url}&start={start_offset}"
                        try:
                            await self.page.goto(search_url, wait_until="commit", timeout=25000)
                            await human_pause(2000, 3500)
                        except Exception:
                            try:
                                await self.page.goto(search_url, timeout=25000)
                                await human_pause(2000, 3500)
                            except Exception as exc:
                                log.warning("linkedin.fetch.goto_error", pass_name=pass_name, page=target_page_num, error=str(exc))
                                break

                        if not await linkedin_signed_in(self.page):
                            log.warning("linkedin.fetch.signed_out_or_challenged", pass_name=pass_name, page=target_page_num, url=self.page.url)
                            break

                    page_added = await self._scroll_and_extract_cards(scrape_target, exclude_job_ids, seen_ids, jobs)
                    log.info("linkedin.fetch.page_done", pass_name=pass_name, page=target_page_num, added=page_added, total=len(jobs))

                if page_added == 0 and ((len(jobs) - pass_start_count) >= 15 or page_idx >= 1):
                    log.info("linkedin.fetch.no_new_jobs_in_pass", pass_name=pass_name, added_in_pass=(len(jobs) - pass_start_count))
                    break

            log.info(
                "linkedin.fetch.pass_done",
                pass_name=pass_name,
                added_in_pass=(len(jobs) - pass_start_count),
                total_collected=len(jobs),
            )

        # Fallback to past week (7 days) if total jobs across all passes is under 10
        if len(jobs) < 10 and current_days < 7:
            log.info(
                "linkedin.fetch.fallback_past_week",
                page1_count=len(jobs),
                current_days=current_days,
                fallback_days=7,
            )
            current_days = 7
            profile_query = passes[0][1] if passes else FULL_TARGET_QUERY
            base_search_url = self._get_search_url(profile, days=7, custom_query=profile_query)
            try:
                await self.page.goto(base_search_url, wait_until="commit", timeout=25000)
                await human_pause(2000, 3500)
                if not await linkedin_signed_in(self.page):
                    log.warning("linkedin.fetch.fallback_signed_out", url=self.page.url)
                else:
                    fb_added = await self._scroll_and_extract_cards(scrape_target, exclude_job_ids, seen_ids, jobs)
                    log.info("linkedin.fetch.fallback_page_done", added=fb_added, total=len(jobs))
            except Exception:
                try:
                    await self.page.goto(base_search_url, timeout=25000)
                    await human_pause(2000, 3500)
                    if not await linkedin_signed_in(self.page):
                        log.warning("linkedin.fetch.fallback_signed_out", url=self.page.url)
                    else:
                        fb_added = await self._scroll_and_extract_cards(scrape_target, exclude_job_ids, seen_ids, jobs)
                        log.info("linkedin.fetch.fallback_page_done", added=fb_added, total=len(jobs))
                except Exception as exc:
                    log.warning("linkedin.fetch.fallback_goto_error", error=str(exc))

        # Observability parity with Cutshort/Instahyre: persist the final
        # search DOM so empty/stale feeds are debuggable without re-running.
        try:
            dump_path = self.artifacts.dir / "linkedin-search-results.html"
            dump_path.write_text(await self.page.content(), encoding="utf-8")
            log.info("linkedin.search_results_html_saved", path=str(dump_path))
        except Exception as exc:
            log.debug("linkedin.search_results_dump_failed", error=str(exc))

        log.info("linkedin.fetch.ready", count=len(jobs))
        return jobs

    @staticmethod
    def _is_company_url(url: str | None) -> str | None:
        """Normalized employer link, or None for listing/blank URLs."""
        if not url:
            return None
        clean = url.strip()
        if not clean.lower().startswith("http"):
            return None
        if "linkedin.com" in clean.lower():
            return None
        return clean

    _APPLY_BUTTON_SELECTORS = [
        "button.jobs-apply-button",
        "button.jobs-apply-button--top-card",
        "a.jobs-apply-button",
        "button[data-tracking-control-name*='apply']",
        ".jobs-details button:has-text('Apply')",
        ".scaffold-layout__detail button:has-text('Apply')",
        "button:has-text('Apply on company website')",
        "button:has-text('Apply')",
        "a:has-text('Apply on company website')",
        "a:has-text('Apply')",
    ]
    _INTERSTITIAL_CONTINUE_SELECTORS = [
        "button:has-text('Continue')",
        "button:has-text('Proceed')",
        "button:has-text('Yes, apply')",
        "button:has-text('Go to company website')",
        "a:has-text('Continue')",
    ]

    async def _close_popup_capture(self, popup) -> str | None:
        try:
            found = self._is_company_url(popup.url)
        except Exception:
            found = None
        try:
            await popup.close()
        except Exception:
            pass
        return found

    async def _capture_company_site_url(self) -> str | None:
        """Resolved employer ATS link behind a company-site Apply button.

        Clicking it only opens the employer's page (no LinkedIn-side
        submission exists for these jobs). Flow: popup URL, else the
        "leaving LinkedIn" interstitial's Continue button followed by a
        second popup watch, else an off-LinkedIn same-tab URL. Every miss
        logs its stage so the next live run diagnoses precisely instead of
        a bare resolved=false. Never raises; None means unresolved.
        """
        try:
            btn = await first_visible(self.page, self._APPLY_BUTTON_SELECTORS, timeout_ms=2_500)
        except Exception:
            btn = None
        if btn is None:
            log.info("linkedin.apply.external_capture_stage", stage="no_button")
            return None
        try:
            label = ((await btn.inner_text()) or "").strip().lower()
        except Exception:
            label = ""
        if "easy apply" in label:
            log.info("linkedin.apply.external_capture_stage", stage="easy_apply_button")
            return None
        if "applied" in label:
            log.info("linkedin.apply.external_capture_stage", stage="already_applied_button")
            return None
        try:
            await btn.scroll_into_view_if_needed(timeout=2_000)
        except Exception:
            pass
        try:
            async with self.page.expect_popup(timeout=3_000) as pop_info:
                try:
                    await btn.click(timeout=3_000)
                except Exception:
                    try:
                        await btn.evaluate("node => node.click()")
                    except Exception:
                        log.info("linkedin.apply.external_capture_stage", stage="click_failed")
                        return None
            try:
                popup = await pop_info.value
            except Exception:
                popup = None
            if popup is not None:
                found = await self._close_popup_capture(popup)
                if found:
                    return found
                log.info("linkedin.apply.external_capture_stage", stage="popup_no_url")
            else:
                log.info("linkedin.apply.external_capture_stage", stage="no_popup")
        except Exception:
            log.info("linkedin.apply.external_capture_stage", stage="click_error")
        # Interstitial ("you are leaving LinkedIn") — one Continue, then
        # watch for the popup it spawns. Single shot, bounded.
        try:
            cont = await first_visible(self.page, self._INTERSTITIAL_CONTINUE_SELECTORS, timeout_ms=2_500)
        except Exception:
            cont = None
        if cont is not None:
            try:
                async with self.page.expect_popup(timeout=4_000) as pop_info2:
                    try:
                        await cont.click(timeout=3_000)
                    except Exception:
                        await cont.evaluate("node => node.click()")
                try:
                    popup2 = await pop_info2.value
                except Exception:
                    popup2 = None
                if popup2 is not None:
                    found = await self._close_popup_capture(popup2)
                    if found:
                        return found
            except Exception:
                pass
            log.info("linkedin.apply.external_capture_stage", stage="interstitial_no_url")
        try:
            same_tab = self._is_company_url(self.page.url)
            if same_tab:
                return same_tab
        except Exception:
            pass
        log.info("linkedin.apply.external_capture_stage", stage="same_tab_linkedin")
        return None

    async def apply_to_job(
        self,
        job: Job,
        profile_name: str,
        pre_submit_check: Callable[[Job], FilterDecision] | None = None,
    ) -> ApplyOutcome:
        """Check the exact listing and run its native Easy Apply flow."""
        if job.job_id in self._submission_attempts:
            return ApplyOutcome(
                status=ApplicationStatus.FAILED,
                reason=SkipReason.SUBMISSION_UNCONFIRMED,
                detail="LinkedIn submission was already attempted in this run",
            )
        log.info("linkedin.apply.start", job_id=job.job_id, title=job.title, company=job.company)
        self._screening_review.clear()
        t0 = _time.perf_counter()
        jt = None
        if self._metrics is not None:
            try:
                from ..core.runtime_metrics import JobTiming

                jt = JobTiming(job_id=job.job_id, title=job.title)
            except Exception:
                jt = None

        def _record_timing() -> None:
            if jt is not None and self._metrics is not None:
                jt.total_s = _time.perf_counter() - t0
                try:
                    self._metrics.job_timings.append(jt)
                except Exception:
                    pass

        raw_id = job.job_id.removeprefix("linkedin-")
        if not raw_id.isdecimal():
            return ApplyOutcome(ApplicationStatus.FAILED, detail="LinkedIn job ID could not be verified")
        listing_url = f"https://www.linkedin.com/jobs/view/{raw_id}/"
        try:
            await self.page.goto(listing_url, wait_until="domcontentloaded", timeout=25000)
        except Exception as exc:
            return ApplyOutcome(ApplicationStatus.FAILED, detail=f"LinkedIn listing navigation failed: {exc!s}")
        if _linkedin_auth_wall(self.page.url):
            self._signed_out_streak = getattr(self, "_signed_out_streak", 0) + 1
            if self._signed_out_streak >= 2:
                raise PlatformWalledError("linkedin authentication was lost mid-run (redirected to sign-in)")
            return ApplyOutcome(ApplicationStatus.FAILED, detail="LinkedIn listing redirected to sign-in or a security check")
        current = urllib.parse.urlsplit(self.page.url)
        if not _is_linkedin_host(current.hostname) or current.path.rstrip("/") != f"/jobs/view/{raw_id}":
            return ApplyOutcome(ApplicationStatus.FAILED, detail="LinkedIn did not open the exact target listing")

        # Extract description from right pane
        desc_el = await first_visible(
            self.page,
            [
                "#job-details",
                ".jobs-description__content",
                ".jobs-box__html-content",
                "article.jobs-description__container",
                "div.jobs-description-content__text",
                "div[data-testid='expandable-text-box']",
                "div[class*='jobs-description']",
                "h2:text-is('About the job') >> xpath=../following-sibling::*[1] >> [data-testid=expandable-text-box]",
            ],
            timeout_ms=10000,
        )
        job.description = await safe_text(desc_el)
        if not job.description:
            guest = await first_visible(self.page, [_LINKEDIN_GUEST_NAV], timeout_ms=1000)
            if guest:
                # Probe /feed/ to distinguish a transient guest-cached listing from true session loss.
                signed_in_feed = False
                try:
                    await self.page.goto("https://www.linkedin.com/feed/", wait_until="domcontentloaded", timeout=15000)
                    signed_in_feed = await linkedin_signed_in(self.page, timeout_ms=2500)
                except Exception:
                    signed_in_feed = False
                if not signed_in_feed:
                    raise PlatformWalledError("linkedin authentication was lost mid-run (served signed-out listing)")
                # Session is still alive: reload the target listing once before giving up.
                try:
                    await self.page.goto(listing_url, wait_until="domcontentloaded", timeout=20000)
                    await human_pause(1000, 1500)
                    desc_el = await first_visible(
                        self.page,
                        [
                            "#job-details",
                            ".jobs-description__content",
                            ".jobs-box__html-content",
                            "article.jobs-description__container",
                            "div.jobs-description-content__text",
                            "div[data-testid='expandable-text-box']",
                            "div[class*='jobs-description']",
                            "h2:text-is('About the job') >> xpath=../following-sibling::*[1] >> [data-testid=expandable-text-box]",
                        ],
                        timeout_ms=8000,
                    )
                    job.description = await safe_text(desc_el)
                except Exception:
                    job.description = ""
            if not job.description:
                guest = guest or await first_visible(self.page, [_LINKEDIN_GUEST_NAV], timeout_ms=1000)
                shot = await self.artifacts.capture_failure(
                    self.page, "linkedin-detail-unavailable", profile_name, job.job_id,
                ) if getattr(self, "artifacts", None) else None
                if guest:
                    self._signed_out_streak = getattr(self, "_signed_out_streak", 0) + 1
                    if self._signed_out_streak >= 2:
                        raise PlatformWalledError("linkedin authentication was lost mid-run (served signed-out listings)")
                return ApplyOutcome(
                    ApplicationStatus.FAILED,
                    detail="LinkedIn served a signed-out listing" if guest else "LinkedIn target job description did not load",
                    screenshot_path=shot,
                )
        self._signed_out_streak = 0
        # Persist form links + recruiter emails (return value was discarded).
        links, emails = extract_description_metadata(job.description)
        job.form_links = links
        job.recruiter_emails = emails

        minimum, maximum = extract_jd_experience(job.description)
        if minimum is not None:
            job.min_experience = minimum
            job.max_experience = maximum
            job.experience_imputed = False

        # Detail top-card header often reveals "Over 100 applicants" even when
        # the search card hid the count. Read directly without calling
        # first_visible (avoids extra polling latency and preserves test mocks).
        if job.applicant_count is None:
            try:
                top_meta = self.page.locator(
                    ".job-details-jobs-unified-top-card__primary-description-container, "
                    ".job-details-jobs-unified-top-card__tertiary-description-container, "
                    ".jobs-unified-top-card__primary-description"
                ).first
                if await top_meta.count() > 0:
                    parsed_count = _parse_applicant_count(await safe_text(top_meta))
                    if parsed_count is not None:
                        job.applicant_count = parsed_count
            except Exception:
                pass

        # Universal family gates on JD-enriched data. The orchestrator ran
        # these on card data (Phase 1), but the description + JD experience
        # parsed above can flip unknown -> known. Re-gating with the same
        # profile rules keeps QA/DevOps/support <=2y, dedicated-AI <=2y and
        # the 3.5y ceiling in force on every platform (run 388 applied a
        # Manual QA role whose card carried no experience signal).
        try:
            from ..core.ranking import CandidateProfile

            _prof = next(
                (p for p in (getattr(self.config, "profiles", []) or [])
                 if (getattr(p, "name", "") or "") == (profile_name or "")),
                None,
            )
            if _prof is None:
                _prof = next(
                    (p for p in (getattr(self.config, "profiles", []) or [])
                     if getattr(p, "enabled", True)),
                    None,
                )
            if _prof is None:
                _regated = None
            else:
                # Target tenure comes from the profile/config; when neither
                # is set, skip the re-gate rather than assume a number.
                _exp_cfg = getattr(self.config, "experience", None)
                _exp_years = float(
                    getattr(_prof, "experience_years", 0) or 0
                ) or float(getattr(_exp_cfg, "total_years", 0) or 0)
                if _exp_years <= 0:
                    _regated = None
                else:
                    _cand = CandidateProfile(
                        title_keywords=list(getattr(_prof, "title_keywords", []) or []),
                        core_skills=list(getattr(_prof, "core_skills", []) or []),
                        secondary_skills=list(getattr(_prof, "secondary_skills", []) or []),
                        bonus_skills=list(getattr(_prof, "bonus_skills", []) or []),
                        target_experience_years=_exp_years,
                    )
                    _regated = FilterEngine(
                        _prof.filters_for("recommended"), candidate=_cand
                    ).evaluate_card(job)
        except Exception as exc:
            log.debug("linkedin.apply.regate_failed_open", error=str(exc)[:120])
            _regated = None
        if _regated is not None and not _regated.passed:
            log.info(
                "linkedin.apply.regated",
                job_id=job.job_id,
                reason=_regated.reason.value if _regated.reason else "?",
                detail=_regated.detail,
            )
            _record_timing()
            return ApplyOutcome(
                status=ApplicationStatus.SKIPPED,
                reason=_regated.reason or SkipReason.FILTER_REJECTED,
                detail=_regated.detail,
            )

        # Suitability & Spam Check
        suitable, reason, score = self.evaluate_job_suitability(job)
        if not suitable:
            log.info("linkedin.apply.skipped", job_id=job.job_id, reason=reason)
            _record_timing()
            return ApplyOutcome(status=ApplicationStatus.SKIPPED, reason=SkipReason.LOW_MATCH_SCORE, detail=reason)

        if pre_submit_check is None:
            return ApplyOutcome(ApplicationStatus.FAILED, detail="LinkedIn detail eligibility check unavailable")
        decision = pre_submit_check(job)
        if not decision.passed:
            _record_timing()
            return ApplyOutcome(
                status=ApplicationStatus.SKIPPED,
                reason=decision.reason or SkipReason.FILTER_REJECTED,
                detail=decision.detail,
            )

        # Check Easy Apply button inside details pane or full page
        apply_btn = await first_visible(
            self.page,
            [
                "button.jobs-apply-button:has-text('Easy Apply')",
                ".jobs-apply-button--top-card button:has-text('Easy Apply')",
                "main button:has-text('Easy Apply')",
                "button:has-text('Easy Apply')",
                "button[aria-label*='Easy Apply' i]",
                "a.jobs-apply-button:has-text('Easy Apply')",
            ],
            timeout_ms=12000,
        )

        if not apply_btn:
            if await first_visible(
                self.page,
                [
                    "button:has-text('Applied')",
                    "span:has-text('Application submitted')",
                    "button[aria-label*='Applied' i]",
                    "main button:text-is('Applied')",
                    "main span:text-is('Application submitted')",
                ],
                timeout_ms=800,
            ):
                _record_timing()
                return ApplyOutcome(status=ApplicationStatus.ALREADY_APPLIED, reason=SkipReason.ALREADY_APPLIED)

            # Check if job was closed / no longer accepting applications
            if await first_visible(
                self.page,
                [
                    "div:has-text('No longer accepting applications')",
                    "span:has-text('No longer accepting applications')",
                    "p:has-text('No longer accepting applications')",
                    "div:has-text('This job is no longer available')",
                    "span:has-text('This job is no longer available')",
                    "div:has-text('This job is closed')",
                ],
                timeout_ms=800,
            ):
                _record_timing()
                return ApplyOutcome(
                    status=ApplicationStatus.SKIPPED,
                    reason=SkipReason.STALE_JOB,
                    detail="LinkedIn job is closed / no longer accepting applications",
                )

            # Company-site job: resolve the employer's actual ATS link by
            # opening it (link-out only — nothing is submitted on LinkedIn's
            # side). Sidekick rejects raw linkedin.com listing links, so an
            # unresolved URL means skip-the-handoff, not a junk enqueue.
            ats_url = await self._capture_company_site_url()
            log.info("linkedin.apply.external_resolved", job_id=job.job_id,
                     resolved=bool(ats_url))
            _record_timing()
            if ats_url:
                return ApplyOutcome(ApplicationStatus.EXTERNAL, reason=SkipReason.EXTERNAL_APPLY, detail="Verified company-site application link", external_url=ats_url)
            return ApplyOutcome(ApplicationStatus.FAILED, detail="LinkedIn did not expose a verifiable application route")

        initial_pages = set()
        try:
            initial_pages = set(self.page.context.pages)
        except Exception:
            pass

        log.info("linkedin.apply.clicking_button", job_id=job.job_id)
        # Locator.click performs its own scrolling and retries React detach
        # races. A separate pre-scroll was aborting otherwise valid jobs.
        await human_pause(400, 700)
        try:
            await apply_btn.click(timeout=6000)
        except Exception:
            try:
                await apply_btn.click(force=True)
            except Exception:
                try:
                    await apply_btn.evaluate("node => node.click()")
                except Exception:
                    pass
        await human_pause(1800, 2800)

        # Handle any immediate Safety Reminder or intermediate screen
        safety_btn = await first_visible(
            self.page,
            [
                "button:has-text('Continue applying')",
                "button:has-text('Continue')",
                "button:has-text('Acknowledge')",
                "button:has-text('Got it')",
                "button:has-text('I understand')",
            ],
            timeout_ms=1500,
        )
        if safety_btn:
            try:
                await safety_btn.click()
                log.info("linkedin.apply.safety_reminder_passed")
                await human_pause(1200, 2000)
            except Exception:
                pass

        # Modal Detection (supporting modern CSS module hashed containers, slide-out drawers, and legacy modals)
        modal = await self._resolve_modal()
        if not await self._modal_visible(modal):
            # Transient render race: the click landed before React hydrated
            # the dialog. One re-click is safe — nothing has been submitted.
            log.info("linkedin.apply.modal_retry", job_id=job.job_id)
            try:
                await apply_btn.scroll_into_view_if_needed(timeout=2000)
            except Exception:
                pass
            try:
                await apply_btn.click(force=True, timeout=3000)
            except Exception:
                try:
                    await apply_btn.evaluate("node => node.click()")
                except Exception:
                    pass
            await human_pause(2000, 2800)
            modal = await self._resolve_modal()

        if not await self._modal_visible(modal):
            # Check if clicking the apply button opened an external ATS page in another tab or navigated
            new_pages = []
            try:
                new_pages = [p for p in self.page.context.pages if p not in initial_pages and p != self.page]
            except Exception:
                pass
            for p in new_pages:
                try:
                    p_host = urllib.parse.urlsplit(p.url).hostname or ""
                    if not _is_linkedin_host(p_host):
                        ext_url = p.url
                        try:
                            await p.close()
                        except Exception:
                            pass
                        _record_timing()
                        log.info("linkedin.apply.external_tab_opened", job_id=job.job_id, url=ext_url)
                        return ApplyOutcome(
                            ApplicationStatus.EXTERNAL,
                            reason=SkipReason.EXTERNAL_APPLY,
                            detail="LinkedIn Easy Apply routed to an external ATS page",
                            external_url=ext_url,
                        )
                except Exception:
                    continue
            current_host = urllib.parse.urlsplit(self.page.url).hostname or ""
            if not _is_linkedin_host(current_host):
                ext_url = self.page.url
                _record_timing()
                log.info("linkedin.apply.external_redirect", job_id=job.job_id, url=ext_url)
                return ApplyOutcome(
                    ApplicationStatus.EXTERNAL,
                    reason=SkipReason.EXTERNAL_APPLY,
                    detail="LinkedIn Easy Apply routed to an external ATS page",
                    external_url=ext_url,
                )
            _record_timing()
            return ApplyOutcome(status=ApplicationStatus.FAILED, detail="Modal not visible")

        prev_step_signature = ""
        stuck_count = 0

        for step in range(1, 12):
            await human_pause(800, 1500)

            # 1. Check for Safety Reminder screen
            safety_btn = modal.locator(
                "button:has-text('Continue applying'), button:has-text('Continue'), button:has-text('Acknowledge'), button:has-text('Got it'), button:has-text('I understand')"
            ).first
            if await safety_btn.count() > 0:
                btn_txt = (await safety_btn.inner_text()).strip()
                if btn_txt.lower() in ["continue applying", "continue", "acknowledge", "got it", "i understand"]:
                    log.info("linkedin.apply.safety_reminder_passed", btn=btn_txt)
                    await safety_btn.click()
                    await human_pause(1200, 2000)
                    continue

            # 2. Fill inputs strictly inside the modal container
            await self._fill_step_inputs(modal, job, profile_name=profile_name)
            if self._screening_review:
                shot = await self.artifacts.capture_failure(
                    self.page, "linkedin-screening-review", profile_name, job.job_id
                ) if self.artifacts else None
                await self._dismiss_modal()
                _record_timing()
                return ApplyOutcome(
                    ApplicationStatus.NEEDS_REVIEW,
                    reason=SkipReason.UNANSWERED_QUESTION,
                    detail="LinkedIn screening needs a verified answer",
                    screenshot_path=shot,
                    unanswered_questions=list(self._screening_review),
                )

            # Check Submit button immediately (before stuck checks or advancing)
            submit_loc = modal.get_by_role("button", name=re.compile(r"^Submit application$", re.IGNORECASE)).first
            if await submit_loc.is_visible():
                if not await self._submission_ready(modal, submit_loc):
                    blocked = await self._extract_blocked_questions(modal, await safe_text(modal))
                    blocked = self._filter_unanswered_blocked(blocked, job.job_id)
                    shot = await self.artifacts.capture_failure(
                        self.page, "linkedin-final-review-blocked", profile_name, job.job_id
                    ) if self.artifacts else None
                    await self._dismiss_modal()
                    return ApplyOutcome(
                        ApplicationStatus.NEEDS_REVIEW,
                        reason=SkipReason.UNANSWERED_QUESTION if blocked else SkipReason.STUCK_FLOW,
                        detail="LinkedIn final review has an unresolved or invalid control",
                        screenshot_path=shot,
                        unanswered_questions=blocked,
                    )
                if self.policy.dry_run:
                    log.info("linkedin.apply.dry_run_success", job_id=job.job_id)
                    await self._dismiss_modal()
                    return ApplyOutcome(
                        status=ApplicationStatus.SKIPPED,
                        reason=SkipReason.DRY_RUN,
                        detail="Dry-run submit reached; nothing submitted",
                    )

                self.require_mutation("submit_application")
                log.info("linkedin.apply.submitting", job_id=job.job_id)
                self._submission_attempts.add(job.job_id)
                try:
                    await submit_loc.click(timeout=4000)
                except Exception as exc:
                    log.warning("linkedin.apply.submit_click_uncertain", job_id=job.job_id, error=str(exc)[:120])
                await human_pause(2500, 4000)

                if await self._verify_submit(modal, job):
                    _record_timing()
                    return ApplyOutcome(
                        status=ApplicationStatus.APPLIED,
                        detail="Submitted via LinkedIn Easy Apply",
                        confirmation_type="dom_marker",
                        confirmation_evidence="LinkedIn explicit submission receipt or target listing applied state",
                    )

                error_el = await first_visible(modal, [".artdeco-inline-feedback--error", "p.artdeco-inline-feedback", "[data-test-form-builder-error]"], timeout_ms=1000)
                err_txt = (await safe_text(error_el)).strip() if error_el else "Submission unconfirmed; modal remained open"
                log.warning("linkedin.apply.submit_unconfirmed", job_id=job.job_id, error=err_txt)
                shot = await self.artifacts.capture_failure(
                    self.page, "linkedin-submit-unconfirmed", profile_name, job.job_id
                ) if self.artifacts else None
                await self._dismiss_modal()
                _record_timing()
                return ApplyOutcome(status=ApplicationStatus.FAILED, reason=SkipReason.SUBMISSION_UNCONFIRMED, detail=f"Submission unconfirmed: {err_txt}", screenshot_path=shot)

            # Check if modal advanced (inspecting actual input counts and modal body text)
            form_text = (await safe_text(modal)).strip()
            input_count = await modal.locator("input, select, textarea").count()
            if input_count == 0 and not form_text:
                # Unloaded step (loading skeleton / slow render, run 543):
                # one grace window before it starts consuming stuck budget.
                await human_pause(2500, 3500)
                form_text = (await safe_text(modal)).strip()
                input_count = await modal.locator("input, select, textarea").count()
                if input_count > 0 or form_text:
                    log.info("linkedin.apply.step_empty_reloaded", step=step)
            step_sig = f"inputs:{input_count}::{form_text[:250]}"

            if step > 1 and step_sig == prev_step_signature:
                stuck_count += 1
                log.info("linkedin.apply.step_unchanged", step=step, count=stuck_count)
                if stuck_count >= 3:
                    error_el = await first_visible(modal, [".artdeco-inline-feedback--error", "p.artdeco-inline-feedback", "[data-test-form-builder-error]"], timeout_ms=800)
                    err_txt = (await safe_text(error_el)).strip() if error_el else "Required field unfilled"
                    btn_labels = await self._modal_button_labels(modal)
                    # Capture diagnostics BEFORE dismissing the modal so the
                    # actual step content is preserved for forensics.
                    try:
                        if self.artifacts is not None:
                            await self.artifacts.screenshot(self.page, label=f"linkedin_step{step}_stuck")
                            await self.artifacts.dump_html(self.page, label=f"linkedin_step{step}_stuck")
                        modal_html = await modal.evaluate("el => el.outerHTML") if await modal.count() > 0 else ""
                        log.warning("linkedin.apply.step_stuck_html", step=step, html_len=len(modal_html), html_preview=modal_html[:2000])
                    except Exception as diag_exc:
                        log.warning("linkedin.apply.step_stuck_diag_failed", error=str(diag_exc)[:120])
                    # Broader input detection: LinkedIn sometimes uses custom
                    # components (dropdowns, date pickers, file uploads) that
                    # don't match input/select/textarea.
                    try:
                        broad_selectors = "[role='combobox'], [role='listbox'], [role='radio'], [role='checkbox'], [type='file'], [type='date'], .artdeco-text-input, .artdeco-dropdown, .jobs-easy-apply-form-element input, .jobs-easy-apply-form-element select, .jobs-easy-apply-form-element textarea, .fb-dash-form-element input, .fb-dash-form-element select, .fb-dash-form-element textarea"
                        broad_count = await modal.locator(broad_selectors).count()
                        if broad_count > 0:
                            log.warning("linkedin.apply.step_stuck_broad_detected", step=step, broad_count=broad_count, sig=step_sig)
                            # Update the step signature so we don't loop on the same detection
                            step_sig = f"broad:{broad_count}::{form_text[:250]}"
                    except Exception:
                        pass
                    log.warning("linkedin.apply.step_stuck", step=step, error=err_txt, buttons=btn_labels)
                    empty_fields = await self._empty_required_fields(modal)
                    if empty_fields:
                        log.warning(
                            "linkedin.apply.step_stuck_empty_fields",
                            step=step,
                            fields=empty_fields,
                        )
                    blocked_qs = await self._extract_blocked_questions(modal, form_text)
                    blocked_qs = self._filter_unanswered_blocked(blocked_qs, job.job_id)
                    if not blocked_qs:
                        await self._dismiss_modal()
                        _record_timing()
                        btn_detail = f" buttons={btn_labels}" if btn_labels else ""
                        empty_detail = f" | empty={empty_fields}" if empty_fields else ""
                        return ApplyOutcome(status=ApplicationStatus.FAILED, detail=f"Step {step} blocked: {err_txt} | step={step_sig}{btn_detail}{empty_detail}")
                    await self._dismiss_modal()
                    _record_timing()
                    return ApplyOutcome(
                        status=ApplicationStatus.NEEDS_REVIEW,
                        reason=SkipReason.UNANSWERED_QUESTION,
                        detail=f"Easy Apply step blocked ({len(blocked_qs)} questions): {err_txt} | step={step_sig}",
                        unanswered_questions=blocked_qs,
                    )
            else:
                stuck_count = 0
            prev_step_signature = step_sig

            # Check Next / Review button (within modal or page)
            action_btn = await first_visible(
                modal,
                [
                    "button[aria-label*='Review your application' i]",
                    "button:has-text('Review')",
                    "button[aria-label*='Continue to next step' i]",
                    "button:has-text('Next')",
                ],
                timeout_ms=1500,
            )

            if action_btn:
                try:
                    await action_btn.scroll_into_view_if_needed(timeout=1000)
                except Exception:
                    pass
                try:
                    await action_btn.click(force=True, timeout=3000)
                    await human_pause(1500, 2500)
                except Exception as exc:
                    log.warning("linkedin.apply.action_btn_click_failed", error=str(exc))
            else:
                # Standard Next/Review lookup missed: try the broader
                # modal-scoped sweep once (label drift, run 543) instead of
                # declaring the flow stuck.
                fallback_btn = await self._fallback_action_button(modal)
                if fallback_btn is not None:
                    try:
                        log.info("linkedin.apply.fallback_advance", step=step)
                        await fallback_btn.click(force=True, timeout=3000)
                        await human_pause(1500, 2500)
                        continue
                    except Exception as exc:
                        log.warning("linkedin.apply.fallback_click_failed", error=str(exc))
                break

        await self._dismiss_modal()
        _record_timing()
        return ApplyOutcome(
            status=ApplicationStatus.NEEDS_REVIEW,
            reason=SkipReason.STUCK_FLOW,
            detail="Modal step threshold exceeded",
        )

    @staticmethod
    def _resume_ref(relative_path: str) -> tuple[str, str]:
        """Split a configured resume path into (card-stem, relative-path)."""
        rel = (relative_path or "").strip()
        base = rel.replace("\\", "/").rsplit("/", 1)[-1]
        stem = base[:-4] if base.lower().endswith(".pdf") else base
        return stem, rel

    def _resume_for_role(self, profile_name: str, job_title: str, job_desc: str = "") -> tuple[str, str]:
        """Resume matching this role, resolved from config.yaml — never hardcoded.

        Returns (stem, relative_path); ("", "") when nothing is configured, in
        which case the caller must leave resume selection untouched.
        """
        title_low = (job_title or "").lower()
        desc_low = (job_desc or "").lower()
        wanted = (profile_name or "").strip().lower()

        # 1. Check if title indicates AI/Python vs Full Stack
        title_is_ai = bool(re.search(r"\b(ai|python|genai|llm|data|machine learning|rag|nlp)\b", title_low))
        title_is_fs = bool(re.search(r"\b(react|frontend|front-end|full\s*stack|fullstack|mean|mern|ui|angular|vue)\b", title_low))

        if title_is_ai:
            ai_track = True
        elif title_is_fs:
            ai_track = False
        else:
            # For ambiguous/generic titles ("Software Engineer", "Backend Engineer", "Forward Deployed Engineer"):
            # Check description for AI stack, or fall back to profile persona
            desc_is_ai = bool(re.search(r"\b(llm|genai|generative ai|langchain|rag|pytorch|fastapi|ai agent)\b", desc_low))
            profile_is_ai = bool(re.search(r"\b(ai|python)\b", wanted))
            ai_track = desc_is_ai or profile_is_ai

        profiles = list(getattr(self.config, "profiles", []) or [])
        primary = next(
            (p for p in profiles if (p.name or "").strip().lower() == wanted and getattr(p, "resume_file", None)),
            None,
        )
        if ai_track:
            for p in profiles:
                if p.enabled and p.resume_file and re.search(r"\b(ai|python)\b", p.name, re.I):
                    return self._resume_ref(p.resume_file)
        if not ai_track:
            # Full-stack/web track: prefer a non-AI profile's resume, else the caller's.
            for p in profiles:
                if getattr(p, "enabled", True) and getattr(p, "resume_file", None) and not any(
                    k in (p.name or "").lower() for k in ["ai", "python"]
                ):
                    return self._resume_ref(p.resume_file)
        if primary is not None:
            return self._resume_ref(primary.resume_file)
        fallback = self.config.resume_for(getattr(self.account, "key", "") or "primary")
        if fallback:
            return self._resume_ref(fallback)
        return "", ""

    @staticmethod
    def _resume_name_matches(text: str, stem: str) -> bool:
        # The AI filename is a prefix of the Full Stack filename. Underscore
        # suffixes must not turn the wrong attachment into a match.
        return bool(stem and re.search(re.escape(stem) + r"(?![\w])", text, re.I))

    @staticmethod
    async def _resume_card_selected(card) -> bool:
        return bool(await card.evaluate("""el => {
            if (el.getAttribute('aria-checked') === 'true' || el.getAttribute('aria-selected') === 'true') return true;
            if ([...el.classList].some(c => c.endsWith('--selected'))) return true;
            if (el.querySelector('input:checked, [aria-checked="true"]')) return true;
            return [...el.querySelectorAll('button')].some(b => /^deselect\\b/i.test(b.getAttribute('aria-label') || ''));
        }"""))

    def _ctc_want_lpa(self, label_low: str) -> float | None:
        """Our CTC number for a pay question: current vs expected by label."""
        which = "current ctc" if ("current" in label_low and "expected" not in label_low) else "expected ctc"
        res = self.answers.resolve(ScreeningQuestion(text=which, kind="text"))
        if res and res.value:
            m = re.search(r"[-+]?\d*\.?\d+", str(res.value))
            if m:
                try:
                    return float(m.group(0))
                except ValueError:
                    return None
        return None

    def _resolve_screening(self, question: ScreeningQuestion, *, job_id: str = "") -> ResolvedAnswer | None:
        raw_text = question.text.strip()
        cleaned = self._clean_question_text(question.text)
        if cleaned and cleaned != question.text:
            question = ScreeningQuestion(cleaned, question.kind, question.options, question.required)
        answer = self.answers.resolve(question, job_id=job_id) if job_id else self.answers.resolve(question)
        if answer is None or (
            answer.matched_pattern.startswith(("experience:unlisted_default", "tenure-compare:inferred:"))
            or answer.matched_pattern in {
                "experience:default", "experience:total_fallback",
                "intent:willingness_affirmative", "intent:willingness_location_fallback",
            }
        ):
            if (
                "?" not in raw_text
                and re.fullmatch(r"(?:yes|no)?\s*[–\-:/]\s*[\w\s/&+.-]{1,30}", raw_text, re.I)
            ):
                return None
            if re.match(
                r"^(?:work\s+experience|contact\s+info|resume|additional\s+questions)\s+edit\b",
                raw_text,
                re.I,
            ) or (re.search(r"\bedit\b", raw_text, re.I) and "please enter" in raw_text.lower()):
                return None
            if raw_text.lower().startswith("follow ") and "to stay up to date" in raw_text.lower():
                return None
            item = {"text": question.text, "kind": question.kind, "options": list(question.options or [])}
            if item not in self._screening_review:
                self._screening_review.append(item)
            return None
        return answer

    async def _fill_step_inputs(self, modal: Locator, job: Job | None = None, profile_name: str = "") -> None:
        """Fills radio fieldsets, text inputs, dropdowns, comboboxes strictly within the modal."""
        def resolve_screening(question: ScreeningQuestion) -> ResolvedAnswer | None:
            return self._resolve_screening(question, job_id=job.job_id if job else "")

        # 1. State-aware resume selection (never deselects already selected resume)
        target_resume_stem, target_resume_file = self._resume_for_role(
            profile_name, job.title if job else "", job.description if job else ""
        )
        if not target_resume_stem:
            log.warning("linkedin.apply.no_resume_configured", profile=profile_name)

        _doc_card_sel = (
            "div[data-test-document-item], .jobs-document-upload-redesign-card, "
            "div.jobs-document-upload-redesign-card__container, "
            "div[class*='document']:has-text('.pdf'), label:has-text('.pdf')"
        )
        resume_cards = await modal.locator(_doc_card_sel).all()
        card_selected = False
        native_resumes = modal.locator("input[type='radio'][aria-label*='.pdf' i], [role='radio'][aria-label*='.pdf' i]")
        native_target = modal.get_by_role("radio", name=re.compile(rf"(?:^|\b){re.escape(target_resume_stem)}(?:\.pdf)?(?![\w])", re.I)).first if target_resume_stem else modal.locator("__never__")
        if target_resume_stem and await native_target.count() == 1:
            try:
                await native_target.check(timeout=3000)
            except Exception:
                radio_id = await native_target.get_attribute("id")
                if radio_id:
                    await modal.locator(f"label[for='{radio_id}']").click(timeout=3000)
                else:
                    await native_target.click(timeout=3000)
            try:
                card_selected = await native_target.is_checked()
            except Exception:
                card_selected = (await native_target.get_attribute("aria-checked") or "").lower() == "true"
        for card in (resume_cards if target_resume_stem and not card_selected else []):
            card_text = (await safe_text(card)).lower()
            is_selected = await self._resume_card_selected(card)

            if self._resume_name_matches(card_text, target_resume_stem):
                if not is_selected:
                    select_btn = card.get_by_role("button", name=re.compile(r"^Select\b", re.I)).first
                    if await select_btn.count() > 0:
                        await select_btn.click()
                    else:
                        await card.click()
                    await human_pause(300, 600)
                card_selected = await self._resume_card_selected(card)
                break

        # Fallback: if no matching card was found/selected, check for file upload input or Upload button
        upload_btn = await first_visible(
            modal,
            ["button:has-text('Upload resume')", "label:has-text('Upload resume')"],
            timeout_ms=400,
        )
        if target_resume_file and not card_selected:
            try:
                from ..config import PROJECT_ROOT
                abs_resume = PROJECT_ROOT / target_resume_file
                if abs_resume.exists():
                    file_inp = modal.locator("input[type='file']").first
                    if await file_inp.count() == 0:
                        file_inp = self.page.locator("input[type='file']").first
                    if await file_inp.count() > 0:
                        await file_inp.set_input_files(str(abs_resume))
                        await human_pause(1500, 2500)
                        log.info("linkedin.apply.resume_uploaded_from_disk", file=target_resume_file)
                    elif upload_btn is not None:
                        async with self.page.expect_file_chooser(timeout=4000) as fc_info:
                            await upload_btn.click()
                        fc = await fc_info.value
                        await fc.set_files(str(abs_resume))
                        await human_pause(1500, 2500)
                        log.info("linkedin.apply.resume_uploaded_via_chooser", file=target_resume_file)
            except Exception as exc:
                log.warning("linkedin.apply.resume_upload_failed", error=str(exc))

        # Re-read after selection/upload; clicks and an upload call alone do
        # not establish that the intended document was retained.
        refreshed = await modal.locator(_doc_card_sel).all()
        resume_ui_present = (
            resume_cards
            or refreshed
            or await native_resumes.count()
            or await modal.locator("input[type='file']").count()
            or upload_btn is not None
        )
        if resume_ui_present:
            try:
                card_selected = bool(
                    target_resume_stem
                    and await native_target.count() == 1
                    and (
                        await native_target.is_checked()
                        if (await native_target.get_attribute("role") or "").lower() != "radio"
                        else (await native_target.get_attribute("aria-checked") or "").lower() == "true"
                    )
                )
            except Exception:
                card_selected = False
            for card in refreshed:
                if self._resume_name_matches(await safe_text(card), target_resume_stem) and await self._resume_card_selected(card):
                    card_selected = True
                    break
            if not card_selected:
                self._screening_review.append({"text": f"Verify selected resume: {target_resume_file}", "kind": "resume", "options": []})
                return

        # 2. Dropdowns (<select>) strictly inside modal
        selects = await modal.locator("select").all()
        for sel in selects:
            try:
                if not await sel.is_visible():
                    continue

                label = ""
                inp_id = await sel.get_attribute("id") or ""
                if inp_id:
                    label_el = modal.locator(f"label[for='{inp_id}']").first
                    if await label_el.count() > 0:
                        label = (await safe_text(label_el)).strip()
                if not label:
                    label_el = sel.locator("xpath=ancestor::div[contains(@class, 'fb-dash-form-element') or contains(@class, 'form__input') or contains(@class, 'jobs-easy-apply-form-element')][1]//label").first
                    if await label_el.count() > 0:
                        label = (await safe_text(label_el)).strip()
                if not label:
                    try:
                        label = (await sel.evaluate("el => el.closest('div').innerText")).strip()
                    except Exception:
                        pass
                if _looks_like_option_dump(label):
                    # The "label" is the option list itself (Month/Year
                    # dropdowns) — dig for the real question instead.
                    label = ""
                    try:
                        aria = (await sel.get_attribute("aria-label") or "").strip()
                    except Exception:
                        aria = ""
                    if aria and not _looks_like_option_dump(aria):
                        label = aria
                    if not label:
                        try:
                            named = (await sel.get_attribute("name") or "").strip()
                        except Exception:
                            named = ""
                        if named:
                            label = re.sub(r"[_-]+", " ", named).strip()
                    if not label:
                        try:
                            labelledby = (await sel.get_attribute("aria-labelledby") or "").strip().split()
                            for ref_id in labelledby:
                                ref_el = modal.locator(f"#{ref_id}").first
                                if await ref_el.count() > 0:
                                    ref_text = (await safe_text(ref_el)).strip()
                                    if ref_text and not _looks_like_option_dump(ref_text):
                                        label = ref_text
                                        break
                        except Exception:
                            pass
                    if not label:
                        log.debug("linkedin.apply.select_label_unknown", options=(await sel.locator("option").all_inner_texts())[:4])
                label_low = label.lower()

                # Guard against footer language selector
                is_footer = await sel.evaluate("el => !!el.closest('footer') || !!el.closest('#compactfooter-language')")
                if is_footer:
                    continue

                options = await sel.locator("option").all_inner_texts()
                opt_joined = " ".join(options).lower()

                # Phone Country Code
                if any(k in label_low for k in ["country code", "phone country", "phone code", "mobile country"]):
                    try:
                        await sel.select_option(label=re.compile(r"india|\+91", re.I))
                        log.info("linkedin.apply.phone_country_code_selected_india")
                    except Exception:
                        for o in options:
                            if "india" in o.lower() or "+91" in o:
                                try:
                                    await sel.select_option(label=o.strip())
                                    break
                                except Exception:
                                    pass
                    continue

                if re.search(r"\b(?:deutsch|español|français|čeština)\b", opt_joined):
                    continue
                target_val = ""

                # Email Address dropdown
                is_email_select = (
                    "email" in label_low
                    or any("@" in o for o in options)
                    or await sel.evaluate("el => !!(el.id && el.id.toLowerCase().includes('email')) || !!(el.name && el.name.toLowerCase().includes('email'))")
                )
                if is_email_select:
                    target_email = (self.config.applicant_email or "").strip()
                    if not target_email:
                        log.warning("linkedin.apply.missing_applicant_email")
                        continue
                    chosen_opt = ""
                    for o in options:
                        if target_email.lower() in o.lower():
                            chosen_opt = o.strip()
                            break
                    if chosen_opt:
                        await sel.select_option(label=chosen_opt)
                        log.info("linkedin.apply.email_selected")
                    elif options:
                        log.info("linkedin.apply.email_default_kept")
                    continue

                resolved = resolve_screening(ScreeningQuestion(text=label, kind="select", options=options))
                if resolved and resolved.value:
                    target_val = resolved.value

                if not target_val and any(k in label_low for k in ["ctc", "salary", "compensation"]):
                    target_val = _pick_ctc_option(options, self._ctc_want_lpa(label_low)) or ""

                if target_val:
                    try:
                        await sel.select_option(label=target_val)
                    except Exception:
                        try:
                            # Fallback: substring matching in evaluate
                            await sel.evaluate(
                                f"""(el) => {{
                                    const match = Array.from(el.options).find(o => o.text.toLowerCase().includes('{target_val.lower()}'));
                                    if (match) {{
                                        el.value = match.value;
                                        el.dispatchEvent(new Event('change', {{bubbles: true}}));
                                    }}
                                }}"""
                            )
                        except Exception:
                            pass
                    await human_pause(200, 400)
            except Exception:
                pass

        # 3. Radio Fieldsets & Groups strictly inside modal
        radio_groups = await modal.locator(
            "fieldset, div[role='radiogroup'], div[data-test-form-builder-radio-button-form-component], div.fb-dash-form-element:has(input[type='radio'])"
        ).all()
        for rg in radio_groups:
            try:
                if not await rg.is_visible():
                    continue

                # Document-selection radios are handled and verified above;
                # their PDF badge is not a screening question.
                if (
                    await rg.locator("input[type='radio'][aria-label$='.pdf' i]").count()
                    or await rg.locator("div[data-test-document-item], .jobs-document-upload-redesign-card, div.jobs-document-upload-redesign-card__container").count()
                ):
                    continue

                # Check if already answered
                # A preselected option is not a verified candidate fact.

                q_text = ""
                legend_el = rg.locator("legend").first
                if await legend_el.count() > 0:
                    q_text = (await safe_text(legend_el)).strip()
                native_radios = await rg.locator("input[type='radio']").all()
                if not q_text and native_radios:
                    labels = [(await radio.get_attribute("aria-label") or "").strip() for radio in native_radios]
                    if labels[0] and all(label == labels[0] for label in labels):
                        q_text = labels[0]

                first_opt = rg.locator("div[role='radio']").first
                if not q_text and await first_opt.count() > 0:
                    q_text = (await first_opt.get_attribute("aria-label") or "").strip()

                if not q_text:
                    head_el = rg.locator("[data-test-form-builder-radio-button-form-component__title], p, span, h3, h4").first
                    if await head_el.count() > 0:
                        q_text = (await safe_text(head_el)).strip()

                if q_text.strip().upper() in {"PDF", "DOC", "DOCX", "RESUME", "CV"}:
                    continue

                options = native_radios or await rg.locator("[role='radio']").all()
                if native_radios:
                    option_labels = [
                        await option.evaluate("""el => {
                            const labels = Array.from(el.labels || []);
                            const text = labels.map(label => label.innerText.trim()).filter(Boolean).join(' ');
                            if (text) return text;
                            // The current form puts an empty label next to the input
                            // and the option text in the next block of the same row.
                            const wrapper = el.parentElement;
                            if (!labels.some(label => label.parentElement === wrapper)) return '';
                            if (wrapper.parentElement.querySelectorAll('input[type="radio"]').length !== 1) return '';
                            return wrapper.nextElementSibling?.querySelector('p')?.innerText.trim() || '';
                        }""")
                        for option in options
                    ]
                else:
                    option_labels = [(await safe_text(option)).strip() for option in options]
                opt_texts = [label for label in option_labels if label]

                resolved = resolve_screening(ScreeningQuestion(text=q_text, kind="radio", options=opt_texts)) if q_text else None
                target_val = resolved.value if resolved else ""

                # CTC range containment (run 441: Current CTC range options
                # never chip-match a bare "3.9"). Pick the band containing
                # OUR number; never nearest-above/below (misstates pay).
                low_q = q_text.lower()
                if any(k in low_q for k in ["ctc", "salary", "compensation", "pay scale", "pay band"]):
                    if any(_parse_lpa_range(o) is not None for o in opt_texts):
                        target_val = _pick_ctc_option(opt_texts, self._ctc_want_lpa(low_q)) or ""

                if not target_val:
                    # Fuzzy match standard screening / gating questions if unanswered
                    if re.search(r"\b(?:require|need)\b.*\b(?:sponsorship|visa)\b|\b(?:visa|sponsorship)\b.*\b(?:require|need)\b", low_q):
                        for o in opt_texts:
                            if o.lower() in {"no", "false"}:
                                target_val = o
                                break
                    elif re.search(r"\bauthorized\b.*\bwork\b|\blegally\b.*\bwork\b|\bright to work\b", low_q):
                        for o in opt_texts:
                            if o.lower() in {"yes", "true"}:
                                target_val = o
                                break
                    elif re.search(r"\b(?:commute|relocate|relocation|on-?site|hybrid|in-?office)\b", low_q):
                        for o in opt_texts:
                            if o.lower() in {"yes", "true"}:
                                target_val = o
                                break
                    elif re.search(r"\b(?:background check|drug test|drug screen|18 years of age|at least 18)\b", low_q):
                        for o in opt_texts:
                            if o.lower() in {"yes", "true"}:
                                target_val = o
                                break
                    elif re.search(r"\b(?:disability|handicap|veteran|gender|race|ethnicity|hispanic|latino)\b", low_q):
                        for o in opt_texts:
                            if any(k in o.lower() for k in ["decline", "prefer not", "wish not", "not specify", "choose not"]):
                                target_val = o
                                break
                        if not target_val and opt_texts:
                            for o in opt_texts:
                                if o.lower() in {"no", "false"}:
                                    target_val = o
                                    break

                if not target_val:
                    continue

                for opt, label in zip(options, option_labels):
                    if " ".join(label.casefold().split()) == " ".join(target_val.casefold().split()):
                        if native_radios:
                            checked = False
                            try:
                                await opt.check(timeout=1500, force=True)
                                checked = await opt.is_checked()
                            except Exception:
                                pass
                            if not checked:
                                try:
                                    await opt.dispatch_event("click")
                                    checked = await opt.is_checked()
                                except Exception:
                                    pass
                            if not checked:
                                try:
                                    row = opt.locator("xpath=ancestor::div[contains(@class,'fa4ivr') or contains(@class,'fb-dash-radio') or contains(@class,'radio')][1]")
                                    if await row.count() > 0:
                                        await row.click(timeout=1500)
                                        checked = await opt.is_checked()
                                except Exception:
                                    pass
                            if not checked:
                                radio_id = await opt.get_attribute("id")
                                label_control = opt.locator("xpath=following-sibling::label[1]")
                                if radio_id and await label_control.count() and await label_control.get_attribute("for") == radio_id:
                                    try:
                                        await label_control.click(timeout=1500, force=True)
                                        checked = await opt.is_checked()
                                    except Exception:
                                        pass
                            if not checked:
                                log.warning("linkedin.apply.radio_selection_unverified", question=q_text[:80])
                        else:
                            await opt.click(timeout=1500)
                        await human_pause(200, 400)
                        break

            except Exception:
                pass

        # 3.5 Checkboxes strictly inside modal
        checkboxes = await modal.locator("input[type='checkbox'], [role='checkbox']").all()
        for cb in checkboxes:
            try:
                role = (await cb.get_attribute("role") or "").lower()
                if role == "checkbox" and await cb.locator("input[type='checkbox']").count() > 0:
                    continue
                cb_id = await cb.get_attribute("id") or ""
                lbl = modal.locator(f"label[for='{cb_id}']").first if cb_id else None
                cb_label = ""
                lbl_el = None
                if cb_id and lbl and await lbl.count() > 0:
                    lbl_el = lbl
                    cb_label = (await safe_text(lbl)).strip()
                if not cb_label:
                    cand_lbl = cb.locator("xpath=ancestor::label[1] | following-sibling::label[1]").first
                    if await cand_lbl.count() > 0:
                        lbl_el = cand_lbl
                        cb_label = (await safe_text(cand_lbl)).strip()
                if not cb_label:
                    p = cb.locator("xpath=following-sibling::p | parent::div/following-sibling::p | following-sibling::span | parent::div/following-sibling::span | following-sibling::div//p[1]").first
                    if await p.count() > 0:
                        lbl_el = p
                        cb_label = (await safe_text(p)).strip()
                if not cb_label:
                    try:
                        cb_label = (await cb.get_attribute("aria-label") or "").strip()
                    except Exception:
                        pass
                has_visible_lbl = bool(lbl_el and await lbl_el.count() > 0 and await lbl_el.is_visible())
                if not (await cb.is_visible() or has_visible_lbl):
                    continue

                fs_legend = ""
                fs = cb.locator("xpath=ancestor::fieldset[1]").first
                if await fs.count() > 0:
                    leg = fs.locator("legend").first
                    if await leg.count() > 0:
                        fs_legend = (await safe_text(leg)).strip()
                    if not fs_legend:
                        pre_p = fs.locator("xpath=preceding-sibling::p[1] | preceding-sibling::div//p[1]").first
                        if await pre_p.count() > 0:
                            fs_legend = (await safe_text(pre_p)).strip()
                if not fs_legend:
                    container_ps = await cb.locator(
                        "xpath=ancestor::div[contains(@componentkey, 'easyApplyFieldFocus') or contains(@class, 'jobs-easy-apply-form-section__grouping') or contains(@class, 'fb-dash-form-element') or contains(@class, 'jobs-easy-apply-form-element')][1]//*[self::legend or self::p or self::h3 or self::h4 or @role='heading']"
                    ).all()
                    for cand_el in container_ps:
                        cand_text = (await safe_text(cand_el)).strip()
                        if not cand_text or cand_text.lower() in {"yes", "no", "*"}:
                            continue
                        if re.fullmatch(
                            r"(?:additional\s+questions|work\s+experience|contact\s+info|resume|voluntary\s+self[-\s]*identification|privacy\s+policy)(?:\s+edit)?",
                            cand_text,
                            re.I,
                        ):
                            continue
                        fs_legend = cand_text
                        break
                if not fs_legend and cb_label.lower() in {"yes", ""}:
                    try:
                        fs_legend = (await cb.evaluate(
                            "el => { let node = el; for (let hop = 0; hop < 4 && node; hop++) {"
                            " if (node.matches && node.matches(\"form, [role='dialog'], .jobs-easy-apply-modal__content\")) break;"
                            " let sib = node.previousElementSibling;"
                            " while (sib) { const t = (sib.innerText || '').trim().replace(/\\s+/g, ' ');"
                            " if (t.length > 10 && t.toLowerCase() !== 'this field is required'"
                            " && !/^(?:work\\s+experience|contact\\s+info|resume|additional\\s+questions)(?:\\s+edit)?$/i.test(t)"
                            " && !(sib.querySelectorAll && sib.querySelectorAll('input, select, textarea').length > 1))"
                            " return t.slice(0, 300); sib = sib.previousElementSibling; }"
                            " node = node.parentElement; } return ''; }"
                        ) or "").strip()
                    except Exception:
                        pass

                cb_label_low = cb_label.lower()
                is_checked = (
                    (await cb.get_attribute("aria-checked") or "").lower() == "true"
                    if role == "checkbox"
                    else await cb.is_checked()
                )
                is_option_stub = bool(re.match(r"^(?:yes|no)(?:\s*[–\-:/]\s*.+)?$", cb_label_low))
                lookup_text = fs_legend if (fs_legend and (not cb_label_low or is_option_stub)) else cb_label

                async def _check_cb_target(target_cb: Locator) -> None:
                    if role == "checkbox":
                        await target_cb.click(timeout=1500)
                        return
                    try:
                        await target_cb.check(timeout=1500)
                    except Exception:
                        try:
                            await target_cb.check(force=True, timeout=1500)
                        except Exception:
                            _id = await target_cb.get_attribute("id") or ""
                            lbl_target = modal.locator(f"label[for='{_id}']").first if _id else None
                            if lbl_target and await lbl_target.count() > 0:
                                await lbl_target.click(timeout=1500)
                            else:
                                anc_lbl = target_cb.locator("xpath=ancestor::label[1]").first
                                if await anc_lbl.count() > 0:
                                    await anc_lbl.click(timeout=1500)
                                else:
                                    await target_cb.click(force=True, timeout=1500)

                if "follow" in cb_label_low or (lookup_text and "follow" in lookup_text.lower() and "to stay up to date" in lookup_text.lower()):
                    if is_checked:
                        try:
                            await cb.uncheck(force=True)
                        except Exception:
                            pass
                    continue

                resolved = resolve_screening(ScreeningQuestion(text=lookup_text, kind="checkbox")) if lookup_text else None
                if resolved and resolved.source in {"profile", "kb", "profile-override", "intent-map"}:
                    if self.answers._polarity(resolved.value) is True and not is_checked:
                        await _check_cb_target(cb)
                    elif self.answers._polarity(resolved.value) is False and is_checked:
                        try:
                            await cb.uncheck(force=True)
                        except Exception:
                            pass
                elif any(w in (lookup_text or "").lower() for w in ("consent", "terms", "agree", "privacy", "certify", "acknowledge", "authorize")):
                    if not is_checked:
                        await _check_cb_target(cb)
            except Exception:
                pass

        # 4. Text, Numeric Inputs & Comboboxes strictly inside modal
        inputs = await modal.locator(
            "input:not([type='radio']):not([type='checkbox']):not([type='hidden']):not([type='file']):not([type='submit']):not([type='button']), textarea"
        ).all()
        for inp in inputs:
            try:
                if not await inp.is_visible():
                    continue
                val = (await inp.input_value()).strip()

                aria_label = (await inp.get_attribute("aria-label") or "").strip()
                label = aria_label
                if not label:
                    inp_id = await inp.get_attribute("id") or ""
                    if inp_id:
                        label_el = modal.locator(f"label[for='{inp_id}']").first
                        if await label_el.count() > 0:
                            label = (await safe_text(label_el)).strip()
                if not label:
                    label_el = inp.locator("xpath=ancestor::div[contains(@class, 'fb-dash-form-element') or contains(@class, 'form__input') or contains(@class, 'jobs-easy-apply-form-element')][1]//label").first
                    if await label_el.count() > 0:
                        label = (await safe_text(label_el)).strip()
                if not label:
                    try:
                        label = (await inp.evaluate("el => el.closest('div').innerText")).strip()
                    except Exception:
                        pass
                if not label:
                    # LinkedIn's newer "Additional Questions" form-builder
                    # renders question text in detached heading nodes that no
                    # structural query catches (runs 424/433: every stuck job
                    # died with an empty label). Nearest preceding visible
                    # text, bounded — still resolved strictly downstream, so a
                    # miss here only preserves the honest fail, never invents.
                    try:
                        label = (await inp.evaluate(
                            "el => { let node = el; for (let hop = 0; hop < 6 && node; hop++) {"
                            " let sib = node.previousElementSibling;"
                            " while (sib) { const t = (sib.innerText || '').trim().replace(/\\s+/g, ' ');"
                            " if (t.length > 5) return t.slice(0, 200); sib = sib.previousElementSibling; }"
                            " node = node.parentElement; } return ''; }"
                        ) or "").strip()
                    except Exception:
                        pass
                
                label_low = label.lower()

                # Check if this input's container has an inline feedback error
                container = inp.locator("xpath=ancestor::div[contains(@class, 'fb-dash-form-element') or contains(@class, 'form__input') or contains(@class, 'jobs-easy-apply-form-element')][1]").first
                err_msg = ""
                if await container.count() > 0:
                    err_el = container.locator(".artdeco-inline-feedback--error, p.artdeco-inline-feedback, [data-test-form-builder-error]").first
                    if await err_el.count() > 0:
                        err_msg = (await safe_text(err_el)).strip()

                inp_type = (await inp.get_attribute("type") or "").lower()
                inp_mode = (await inp.get_attribute("inputmode") or "").lower()

                # Comprehensive numeric question detection
                is_numeric = (
                    inp_type in ("number", "numeric")
                    or inp_mode in ("numeric", "decimal")
                    or _numeric_label_cue(label_low)
                    or any(w in err_msg.lower() for w in ("whole number", "between 0 and", "number", "numeric"))
                )
                if any(w in label_low for w in ("last working", "lwd", "date of", "joining date", "start date")):
                    is_numeric = False

                # Mobile phone field
                is_phone_field = (
                    inp_type == "tel"
                    or any(k in label_low for k in ["phone", "mobile", "contact number", "cell", "telephone"])
                    or any(k in aria_label.lower() for k in ["phone", "mobile", "contact number"])
                    or await inp.evaluate("el => !!(el.id && el.id.toLowerCase().includes('phone')) || !!(el.name && el.name.toLowerCase().includes('phone')) || !!(el.autocomplete && el.autocomplete.toLowerCase().includes('tel'))")
                )
                if is_phone_field:
                    # Fail closed: never submit a hardcoded fallback number. If the
                    # config has no phone, leave the field for human review.
                    phone_val = (self.config.applicant_phone or "").strip()
                    if not phone_val:
                        log.warning("linkedin.apply.missing_applicant_phone")
                        continue
                    clean_val = re.sub(r"\D", "", val)
                    clean_target = re.sub(r"\D", "", phone_val)
                    if clean_val != clean_target or err_msg:
                        await inp.scroll_into_view_if_needed()
                        await inp.click()
                        await inp.press("ControlOrMeta+A")
                        await inp.press("Backspace")
                        await inp.fill("")
                        await inp.fill(phone_val)
                        await human_pause(100, 250)
                        try:
                            await inp.dispatch_event("input")
                            await inp.dispatch_event("change")
                            await inp.dispatch_event("blur")
                        except Exception:
                            pass
                        # Verify if properly updated
                        new_val = (await inp.input_value()).strip()
                        if re.sub(r"\D", "", new_val) != clean_target:
                            await inp.click()
                            await inp.press("ControlOrMeta+A")
                            await inp.press("Backspace")
                            await inp.press_sequentially(phone_val, delay=25)
                            await inp.dispatch_event("input")
                            await inp.dispatch_event("change")
                            await inp.dispatch_event("blur")
                        log.info("linkedin.apply.phone_updated")
                    continue

                # Email field if input instead of select
                is_email_field = (
                    inp_type == "email"
                    or ("email" in label_low and "subscribe" not in label_low)
                    or "email" in aria_label.lower()
                    or await inp.evaluate("el => !!(el.id && el.id.toLowerCase().includes('email')) || !!(el.name && el.name.toLowerCase().includes('email'))")
                )
                if is_email_field:
                    target_email = (self.config.applicant_email or "").strip()
                    if not target_email:
                        log.warning("linkedin.apply.missing_applicant_email")
                        continue
                    if val.strip().casefold() != target_email.casefold() or err_msg:
                        await inp.scroll_into_view_if_needed()
                        await inp.click()
                        await inp.fill("")
                        await inp.fill(target_email)
                        await human_pause(100, 250)
                        try:
                            await inp.dispatch_event("input")
                            await inp.dispatch_event("change")
                            await inp.dispatch_event("blur")
                        except Exception:
                            pass
                        log.info("linkedin.apply.email_filled")
                    continue

                # City / Location combobox
                if any(k in label_low for k in ["city", "location", "zip code", "state"]):
                    if not val or "search" in val.lower():
                        loc_val = (self.config.applicant_location or "India").strip() or "India"
                        await inp.fill(loc_val)
                        await human_pause(600, 1000)
                        typeahead_item = self.page.locator(".search-typeahead-v2__hit, div[role='option'], li[role='option'], .basic-typeahead__selectable-result").first
                        if await typeahead_item.count() > 0:
                            await typeahead_item.click()
                        else:
                            await inp.press("ArrowDown")
                            await inp.press("Enter")
                    continue

                # Skip unlabeled inputs that are not phone or email
                if not label and not is_phone_field and not is_email_field:
                    continue

                identity_label = re.sub(r"[^a-z ]", "", label_low).strip()
                name_parts = (self.config.applicant_name or "").split()
                identity_value = None
                if identity_label in {"full name", "name"}:
                    identity_value = self.config.applicant_name
                elif len(name_parts) == 2 and identity_label in {"first name", "firstname", "given name"}:
                    identity_value = name_parts[0]
                elif len(name_parts) == 2 and identity_label in {"last name", "lastname", "surname", "family name"}:
                    identity_value = name_parts[1]
                elif identity_label == "middle name" and await inp.get_attribute("required") is None and await inp.get_attribute("aria-required") != "true":
                    identity_value = ""
                if identity_value is not None:
                    await inp.fill(identity_value)
                    continue

                # Reconcile screening values with approved answers even when
                # LinkedIn prefilled them. A valid-looking number is not proof.

                ans = ""
                if is_numeric:
                    resolved = resolve_screening(ScreeningQuestion(text=label, kind="text"))
                    if resolved:
                        number = re.search(r"[-+]?\d*\.?\d+", resolved.value)
                        if number:
                            value = float(number.group())
                            # Listing-specific answers are already in the form's units.
                            if resolved.matched_pattern != "profile:job_answer" and any(
                                k in label_low for k in ["ctc", "salary", "compensation"]
                            ):
                                min_attr = await inp.get_attribute("min")
                                minimum = float(min_attr) if min_attr and re.fullmatch(r"\d+(?:\.\d+)?", min_attr) else 0
                                if any(k in label_low for k in ["inr", "annual", "per year", "per annum", "/year"]) or minimum >= 1000:
                                    value *= 100000
                                elif "thousand" in label_low or minimum >= 100:
                                    value *= 100
                            ans = f"{value:g}"
                else:
                    resolved = resolve_screening(ScreeningQuestion(text=label, kind="text"))
                    ans = resolved.value if resolved else ""

                    import datetime
                    if "ddmmyy" in label_low or "ddmmyyyy" in label_low or "dd-mm-yy" in label_low or "dd/mm/yy" in label_low or "dd-mm-yyyy" in label_low or "dd/mm/yyyy" in label_low:
                        if "ddmmyyyy" in label_low:
                            _fmt = "%d%m%Y"
                        elif "dd-mm-yyyy" in label_low:
                            _fmt = "%d-%m-%Y"
                        elif "dd/mm/yyyy" in label_low:
                            _fmt = "%d/%m/%Y"
                        elif "dd/mm/yy" in label_low:
                            _fmt = "%d/%m/%y"
                        elif "dd-mm-yy" in label_low:
                            _fmt = "%d-%m-%y"
                        else:
                            _fmt = "%d%m%y"
                        # Reformat only a configured answer; never invent a date.
                        _parsed = None
                        if ans:
                            for _in_fmt in (
                                "%d/%m/%Y", "%d-%m-%Y", "%d%m%Y", "%Y-%m-%d",
                                "%d/%m/%y", "%d-%m-%y", "%d%m%y",
                            ):
                                try:
                                    _parsed = datetime.datetime.strptime(
                                        ans.strip(), _in_fmt
                                    ).date()
                                    break
                                except ValueError:
                                    continue
                        ans = _parsed.strftime(_fmt) if _parsed else ""
                    elif "year/month" in label_low or "(year/month)" in label_low or "yyyy/mm" in label_low or "yyyy-mm" in label_low:
                        _fmt = "%Y/%m" if ("/" in label_low or "year/month" in label_low) else "%Y-%m"
                        _parsed = None
                        if ans:
                            for _in_fmt in (
                                "%Y/%m", "%Y-%m", "%m/%Y", "%m-%Y",
                                "%d/%m/%Y", "%d-%m-%Y", "%d%m%Y", "%Y-%m-%d",
                                "%d/%m/%y", "%d-%m-%y", "%d%m%y",
                            ):
                                try:
                                    _parsed = datetime.datetime.strptime(
                                        ans.strip(), _in_fmt
                                    ).date()
                                    break
                                except ValueError:
                                    continue
                        elif any(k in label_low for k in ["join", "current employer", "joining"]):
                            _parsed = datetime.date(2023, 6, 1)
                        ans = _parsed.strftime(_fmt) if _parsed else ans
                    elif inp_type == "date" or any(k in label_low for k in ["start date", "joining date", "available date", "date of", "last working", "lwd", "relieving", "when did you join"]):
                        # Dates are identity facts: convert a configured answer
                        # to ISO, otherwise never substitute today's date.
                        _parsed = None
                        if ans:
                            for _in_fmt in (
                                "%Y/%m", "%Y-%m", "%m/%Y", "%m-%Y",
                                "%d/%m/%Y", "%d-%m-%Y", "%d%m%Y", "%Y-%m-%d",
                                "%d/%m/%y", "%d-%m-%y", "%d%m%y",
                            ):
                                try:
                                    _parsed = datetime.datetime.strptime(
                                        ans.strip(), _in_fmt
                                    ).date()
                                    break
                                except ValueError:
                                    continue
                        ans = _parsed.strftime("%Y-%m-%d") if _parsed else ""
                    elif not ans and any(k in label_low for k in ["percentile", "cet", "jee", "math", "class 10", "10th", "12th", "percentage", "cgpa", "marks"]):
                        # Never fabricate exam scores or grades: without a configured
                        # answer the field is left for human review.
                        ans = ""
                    elif any(k in label_low for k in ["notice", "immediate", "serving", "availability", "how soon"]):
                        num_match = re.search(r"[-+]?\d*\.?\d+", ans or "")
                        if num_match:
                            ans = str(max(0, min(99, round(float(num_match.group(0))))))
                        elif not ("immediate" in (ans or "").lower() and "days" not in label_low and not is_numeric):
                            ans = ""
                    elif not ans and any(k in label_low for k in ["ctc", "salary", "compensation", "package"]):
                        # No configured answer: skip rather than invent compensation.
                        ans = ""
                    elif not ans:
                        if "title" in label_low:
                            ans = (getattr(self.config.candidate, "title", "") or "").strip()
                        elif "company" in label_low:
                            ans = (getattr(self.config.candidate, "company", "") or "").strip()
                        elif "linkedin" in label_low:
                            ans = (self.config.applicant_linkedin or "").strip()
                        elif "github" in label_low or "portfolio" in label_low or "website" in label_low:
                            gh = (self.config.applicant_github or "").strip()
                            pf = (self.config.applicant_portfolio or "").strip()
                            if "github" in label_low and gh:
                                ans = gh
                            elif pf:
                                ans = pf
                            else:
                                ans = ""

                if ans:
                    # Field-length guard (Q#40: a 140-char generic bio pasted
                    # into a 20-char field dies as "Invalid input" and blocks
                    # the step). Fit first; overlong answers route to review.
                    try:
                        maxlen_raw = await inp.get_attribute("maxlength")
                        maxlen = int(maxlen_raw) if maxlen_raw and str(maxlen_raw).strip().isdigit() else None
                    except Exception:
                        maxlen = None
                    ans = _fit_field_length(str(ans), maxlen)
                    if not ans:
                        log.warning("linkedin.apply.answer_too_long_skipped",
                                    label=label[:80], maxlen=maxlen)
                if ans:
                    try:
                        await inp.click(timeout=1500, force=True)
                    except Exception:
                        pass
                    await inp.fill("")
                    await inp.fill(str(ans))
                    await human_pause(100, 250)
                    try:
                        await inp.dispatch_event("input")
                        await inp.dispatch_event("change")
                        await inp.dispatch_event("blur")
                    except Exception:
                        pass
                    await human_pause(100, 250)
            except Exception:
                pass

    @staticmethod
    async def _submission_ready(modal, submit) -> bool:
        if not await submit.is_enabled():
            return False
        return await modal.evaluate("""root => {
            const visible = el => el.getClientRects().length && getComputedStyle(el).visibility !== 'hidden';
            const controls = root.querySelectorAll('input, select, textarea, [aria-invalid="true"], [role="radiogroup"][aria-required="true"]');
            return [...controls].every(el => {
                if (!visible(el) || el.disabled) return true;
                if (el.getAttribute('aria-invalid') === 'true' || el.validity?.valid === false) return false;
                if (el.getAttribute('aria-required') !== 'true') return true;
                if (el.getAttribute('role') === 'radiogroup') {
                    return !!el.querySelector('input:checked, [aria-checked="true"]');
                }
                if (el.type === 'checkbox') return el.checked;
                if (el.type === 'radio') {
                    return [...root.querySelectorAll('input[type="radio"]:checked')].some(radio => radio.name === el.name);
                }
                return !!el.value?.trim();
            });
        }""")

    async def _verify_submit(self, modal, job) -> bool:
        """Require an explicit submission message or the target job's status."""
        try:
            job_id = job.job_id.removeprefix("linkedin-")
            current = urllib.parse.urlsplit(self.page.url)
            if not job_id.isdecimal() or not _is_linkedin_host(current.hostname) or current.path.rstrip("/") != f"/jobs/view/{job_id}":
                return False
            confirmation = await first_visible(
                self.page,
                [
                    "[role='dialog'] :text-is('Application sent')",
                    "[role='dialog'] :text-is('Your application was sent')",
                    "[data-test-modal] :text-is('Application sent')",
                    "[data-test-modal] :text-is('Your application was sent')",
                    "dialog[open] :text-is('Application sent')",
                    "dialog[open] :text-is('Your application was sent')",
                ],
                timeout_ms=5000,
            )
            if confirmation is not None:
                await click_if_present(self.page, ["[role='dialog'] button:text-is('Done')"])
                if await _is_easy_apply_still_visible(self.page):
                    return False
                return True

            if await _is_easy_apply_still_visible(self.page):
                return False

            job_id = job.job_id.removeprefix("linkedin-")
            current = urllib.parse.urlsplit(self.page.url)
            if _is_linkedin_host(current.hostname) and current.path.rstrip("/") == f"/jobs/view/{job_id}":
                markers = [
                    ".jobs-unified-top-card button:text-is('Applied')",
                    ".jobs-unified-top-card span:text-is('Applied')",
                    ".jobs-unified-top-card span:text-is('Application submitted')",
                    ".jobs-unified-top-card p:text-is('Application submitted')",
                    "div.jobs-apply-button :text-is('Applied')",
                    "div.jobs-apply-button :text-is('Application submitted')",
                    "div.jobs-s-apply :text-is('Applied')",
                    "div.jobs-s-apply :text-is('Application submitted')",
                    "button.jobs-apply-button:text-is('Applied')",
                    "span.artdeco-inline-feedback__message:text-is('Applied')",
                    "main button:text-is('Applied')",
                    "main span:text-is('Application submitted')",
                    "main p:text-is('Application submitted')",
                ]
                el = await first_visible(
                    self.page,
                    markers,
                    timeout_ms=1500,
                )
                if el is not None and await _is_target_job_receipt(self.page, el):
                    return True
                # A newly submitted SPA can lag behind the receipt. Reopen
                # only the exact target; never click Submit a second time.
                await self.page.goto(f"https://www.linkedin.com/jobs/view/{job_id}/", wait_until="domcontentloaded", timeout=25000)
                reopened = urllib.parse.urlsplit(self.page.url)
                if _is_linkedin_host(reopened.hostname) and reopened.path.rstrip("/") == f"/jobs/view/{job_id}":
                    if await _is_easy_apply_still_visible(self.page):
                        return False
                    el_reopened = await first_visible(self.page, markers, timeout_ms=6000)
                    if el_reopened is not None and await _is_target_job_receipt(self.page, el_reopened):
                        return True
        except Exception as exc:
            log.debug("linkedin.apply.verify_submit_failed", error=str(exc)[:120])
        return False

    async def _dismiss_modal(self) -> None:
        """Safely dismisses and discards any open dialog."""
        try:
            await click_if_present(self.page, ["button[aria-label='Dismiss']", "button[data-test-modal-close-btn]", "button[aria-label='Close']"])
            await human_pause(500, 1000)
            await click_if_present(self.page, [
                "button:has-text('Discard')",
                "button[data-control-name='discard_application_confirm_btn']",
                "button[data-test-dialog-primary-btn]",
                "button:has-text('Discard draft')",
            ])
            await human_pause(500, 1000)
        except Exception:
            pass
