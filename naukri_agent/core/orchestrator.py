"""
Run orchestrator.

Owns the whole lifecycle of one run:

    open DB -> start run row -> launch browser -> login
      for each profile (priority order):
          swap resume -> for each search: scrape -> filter -> apply -> persist
      -> finish run row -> notify -> tear down

Design decisions:

- **One browser, one page, sequential applies.** Naukri aggressively throttles
  parallel sessions from one account, and concurrent applies make the "already
  applied" check racy. Throughput is not the goal; not getting banned is.
- **Safety valves compose.** A run stops early on: daily cap reached, per-profile
  cap reached, N consecutive failures (default 5 → likely a markup change or a
  block), or the global wall-clock timeout. Each one is recorded distinctly so
  the summary explains itself.
- **Every outcome is persisted, including skips.** That is what makes the next
  run cheap: `known_job_ids()` means a job is evaluated once per dedupe window.
- **Failures never escape a job.** `_process_job` catches everything, screenshots
  it, records FAILED and moves on. Only fatal errors (bad credentials, captcha)
  abort the run.
- **Session recovery mid-run.** If a page shows logged-out markers we
  re-authenticate once and retry that job instead of losing the remaining work.
"""

from __future__ import annotations

import asyncio
import os
import random
import re
import time
from datetime import UTC, datetime
from typing import Any

from ..browser.artifacts import ArtifactStore
from ..browser.manager import BrowserManager
from ..browser.resilience import FatalAgentError, first_visible
from ..config import (
    PROJECT_ROOT,
    AgentConfig,
    ConfigError,
    JobProfile,
    NaukriAccount,
    Settings,
    validate_account_platform,
)
from ..core.answers import AnswerEngine
from ..core.application_planner import ApplicationPlanner
from ..core.filters import FilterEngine, impute_seniority
from ..core.mailer import ColdEmailer
from ..core.models import (
    NON_HIRING_EMAIL_PREFIXES,
    ApplicationStatus,
    ApplyOutcome,
    Job,
    RunStats,
    RunStatus,
    SkipReason,
)
from ..core.reporting import ReportExporter
from ..core.run_policy import RunPolicy
from ..core.runtime_metrics import RuntimeMetrics
from ..db.locks import advisory_lock_key
from ..db.repository import Repository
from ..logging_setup import bind_context, clear_context, get_logger, unbind_context
from ..naukri import selectors as S
from ..naukri.apply import ApplyEngine
from ..naukri.naukri_api import NaukriApiClient, extract_naukri_token
from ..naukri.profile import ProfileRefresher
from ..notify.notifier import build_notifier, format_run_summary
from ..platforms.base import BaseJobPlatform, PlatformWalledError
from ..platforms.cutshort import CutshortPlatform
from ..platforms.hiringcafe import HiringCafePlatform
from ..platforms.instahyre import InstahyrePlatform
from ..platforms.linkedin import LinkedInPlatform
from ..platforms.naukri_platform import NaukriPlatform
from ..platforms.wellfound import WellfoundPlatform

log = get_logger(__name__)


class StopRun(Exception):
    """Internal signal: a safety valve tripped, unwind cleanly."""


class _CapReached(Exception):
    """Internal signal: this profile hit its per-run cap; move to the next one."""


# Sidekick (contract v1) only accepts RESOLVED employer ATS links. Raw
# job-board listing URLs (naukri.com/job-listings-*, linkedin.com/jobs/*,
# …) are rejected downstream, so they are filtered here instead of being
# enqueued as junk. Platforms whose job.url already IS the ATS link
# (HiringCafe) or that set outcome.external_url (Wellfound/Naukri/LinkedIn)
# flow through untouched.
_LISTING_DOMAINS = (
    "naukri.com",
    "naukrigulf.com",
    "linkedin.com",
    "instahyre.com",
    "cutshort.io",
    "wellfound.com",
)


def resolve_dispatch_url(external_url: str | None, job_url: str) -> str | None:
    """Employer ATS link for the Sidekick handoff, or None when unresolved.

    Pure (unit-tested): prefers the platform-resolved external_url, falls
    back to job.url, and rejects anything that is still a job-board listing.
    """
    for candidate in ((external_url or "").strip(), (job_url or "").strip()):
        if not candidate.lower().startswith("http"):
            continue
        if any(dom in candidate.lower() for dom in _LISTING_DOMAINS):
            continue
        return candidate
    return None


_COMPANY_SUFFIX_RE = re.compile(
    r"\b(pvt|ltd|limited|private|inc|corp|corporation|llp|llc|technologies|technology|solutions|services|consulting|group|labs)\b|[.,]",
    re.IGNORECASE,
)


def _normalize_company(name: str) -> str:
    """Collapse 'Soul Ai', 'Soul AI Pvt Ltd' etc. to one accounting key."""
    key = _COMPANY_SUFFIX_RE.sub(" ", name or "").lower()
    return re.sub(r"\s+", " ", key).strip()


def _normalize_title(title: str) -> str:
    """Collapse repost title variants ('React Developer', 'React Developer ') to one key."""
    key = (title or "").lower().replace("-", " ").replace("/", " ")
    return re.sub(r"\s+", " ", key).strip()


# Substrings marking a LOCAL connectivity outage, not site resistance.
# Such failures must be counted but never feed the consecutive-failure
# anti-ban streak (which would abort healthy platforms mid-outage).
_INFRA_FAILURE_MARKERS = (
    "getaddrinfo failed",
    "connecterror",
    "connection attempts failed",
    "network is unreachable",
    "temporary failure in name resolution",
    "no internet",
    "name resolution failed",
    "connection refused",
    "connection reset by peer",
)


def _is_infra_failure(detail: str | None) -> bool:
    """True when a failure detail describes local network/DNS loss (pure)."""
    low = (detail or "").lower()
    return any(marker in low for marker in _INFRA_FAILURE_MARKERS)


# Cooldown (hours) before a paused platform is attempted again in headless
# runs. Transient causes (expired sessions, passing walls) self-heal;
# persistent ones re-pause with a fresh timestamp, so this retries at most
# twice daily — never a hammer loop.
PAUSE_RETRY_COOLDOWN_HOURS = 12.0


def _should_retry_paused(pause_age_hours: float | None) -> bool:
    """True when a headless run should attempt a paused platform (pure).

    Headed runs always attempt (recovery path) and never consult this.
    Unknown age fails closed to skipping.
    """
    if pause_age_hours is None:
        return False
    try:
        return float(pause_age_hours) >= PAUSE_RETRY_COOLDOWN_HOURS
    except (TypeError, ValueError):
        return False


def _should_abort_on_naukri_failure(platform_name: str, platform_specs: list[str] | tuple[str, ...]) -> bool:
    """Abort the whole run on Naukri pause/auth failure only when no other platforms are scheduled."""
    return platform_name == "naukri" and len(platform_specs) <= 1


# Default login early-abort SLA (seconds). LinkedIn needs its own ceiling:
# its headed flow deliberately gives a human 120s to log in manually
# (platforms.linkedin manual-login wait), which a flat 90s SLA can never
# satisfy (run 655: stale session aborted at 90s mid-manual-wait -> platform
# skipped as unauthenticated). 150s covers that 120s wait plus nav overhead;
# headless LinkedIn fail-fasts inside ensure_logged_in() so the larger ceiling
# is inert there.
_DEFAULT_LOGIN_SLA_S = 90.0
_PLATFORM_LOGIN_SLA_S = {"linkedin": 150.0}


def login_sla_for(platform_name: str) -> float:
    """Early-abort SLA (seconds) for a platform's login attempt (pure)."""
    return _PLATFORM_LOGIN_SLA_S.get(platform_name, _DEFAULT_LOGIN_SLA_S)


async def _internet_available(timeout_s: float = 3.0) -> bool:
    """Best-effort connectivity probe (DNS + TCP, no HTTP). Used to skip
    network-bound post-phases cleanly during an outage instead of burning
    minutes on doomed navigations."""
    import socket

    loop = asyncio.get_running_loop()
    try:
        await asyncio.wait_for(
            loop.run_in_executor(
                None, lambda: socket.create_connection(("8.8.8.8", 53), timeout=timeout_s).close()
            ),
            timeout=timeout_s + 2.0,
        )
        return True
    except Exception:
        return False




class Orchestrator:
    def __init__(
        self,
        config: AgentConfig,
        settings: Settings,
        *,
        mode: str = "manual",
        only_profiles: list[str] | None = None,
        only_platform: str | None = None,
        dry_run: bool = False,
        account: str | None = None,
    ) -> None:
        self.config = config
        self.settings = settings
        self.mode = mode
        self.only_profiles = only_profiles
        self.only_platform = only_platform.lower().strip() if only_platform else None
        self.policy = RunPolicy(
            dry_run=dry_run or settings.dry_run,
            side_effects_enabled=settings.side_effects_enabled,
        )
        self.dry_run = self.policy.dry_run
        # One Orchestrator instance == one Naukri account == one browser session.
        # Accounts are never mixed inside a run: the resume lives on the account,
        # and the daily cap is a per-account budget.
        self.account_key = (account or settings.default_account or "primary").strip().lower()
        validate_account_platform(self.account_key, self.only_platform)
        self.account: NaukriAccount | None = None

        self.stats = RunStats()
        self.metrics = RuntimeMetrics()
        self.run_id: int | None = None
        self.repo: Repository | None = None
        self.applier: ApplyEngine | None = None
        self.api_client: NaukriApiClient | None = None
        self.consecutive_failures = 0
        self.platform_consecutive_failures = 0
        # Session-level: consecutive "Apply dialog never opened" failures on
        # the current platform. Dead clicks mean the browser session is
        # wedged (run 605); 2 of these beat the generic 5-failure streak.
        self.platform_dialog_open_streak = 0
        self.platform_started_at = 0.0
        self.platform_time_budget_s = 0.0
        self.current_platform_name = ""
        self.applied_today = 0
        self._profile_applied: dict[str, int] = {}
        self._company_applied: dict[str, int] = {}
        self._seen_company_title: set[tuple[str, str]] = set()
        # Persistence outage breaker: applying without recording outcomes
        # loses dedupe state and poisons metrics, so a blind run must stop.
        self._persistence_failures = 0
        self._run_lock_conn = None
        self._run_lock_key: int | None = None
        self._background_tasks: set[asyncio.Task[Any]] = set()
        # Rows this run newly enqueued for Sidekick pickup (mode="pickup":
        # counted into stats.forwarded after the background tasks settle).
        self._sidekick_queued = 0
        self.started_at = time.monotonic()
        self.notifier = build_notifier(
            telegram_enabled=config.notifications.telegram_enabled,
            bot_token=settings.telegram_bot_token,
            chat_id=settings.telegram_chat_id,
        )
        self.headed: bool = not config.browser.headless

    # --------------------------------------------------------------- helpers
    @property
    def elapsed_s(self) -> float:
        return time.monotonic() - self.started_at

    def _check_global_limits(self) -> None:
        if self.elapsed_s > self.config.run.run_timeout_minutes * 60:
            raise StopRun(f"run timeout of {self.config.run.run_timeout_minutes} minutes reached")
        if self.consecutive_failures >= self.config.run.max_consecutive_failures:
            raise StopRun(
                f"{self.consecutive_failures} consecutive failures — stopping this platform"
            )

    def _check_platform_limits(self, platform_name: str) -> None:
        if self.elapsed_s > (self.config.run.run_timeout_minutes * 60 - 120):
            raise StopRun(f"run timeout of {self.config.run.run_timeout_minutes} minutes reached")
        if self.platform_time_budget_s > 0 and self.platform_started_at > 0:
            plat_elapsed = time.monotonic() - self.platform_started_at
            if plat_elapsed >= self.platform_time_budget_s:
                raise StopRun(
                    f"platform time budget of {round(self.platform_time_budget_s / 60, 1)}m reached for {platform_name}"
                )
        if self.platform_dialog_open_streak >= self.config.run.max_dialog_open_failures:
            raise StopRun(
                f"{self.platform_dialog_open_streak} 'Apply dialog never opened' failures on "
                f"{platform_name} — browser session wedged, stopping platform harder than a re-click will fix"
            )
        if self.platform_consecutive_failures >= self.config.run.max_consecutive_failures:
            raise StopRun(
                f"{self.platform_consecutive_failures} consecutive failures on {platform_name} — stopping platform"
            )

    async def _raise_if_platform_stopped(
        self, outcome: ApplyOutcome, platform: BaseJobPlatform, job: Job
    ) -> None:
        """Stop the current platform immediately on site-wide walls or quota exhaustion."""
        if outcome.reason == SkipReason.CLOUDFLARE_CHALLENGE:
            assert self.repo is not None
            await self.repo.pause_platform(
                self.account_key,
                platform.platform_name,
                (outcome.detail or "Cloudflare challenge wall")[:500],
            )
            log.warning(
                "platform.cloudflare_paused",
                platform=platform.platform_name,
                job_id=job.job_id,
            )
            self.stats.errors.append(
                f"{platform.platform_name} paused: Cloudflare challenge wall"
            )
            raise StopRun(f"cloudflare wall on {platform.platform_name} — platform paused")
        if outcome.reason == SkipReason.DAILY_CAP and "quota" in (outcome.detail or "").lower():
            log.warning(
                "platform.daily_quota_expired",
                platform=platform.platform_name,
                job_id=job.job_id,
            )
            self.stats.errors.append(f"{platform.platform_name}: {outcome.detail}")
            raise StopRun(f"daily quota expired on {platform.platform_name} — stopping platform")

    def _remember_job_outcome(self, company_key: str, title_key: str, outcome: ApplyOutcome) -> None:
        if company_key and (
            outcome.status in {ApplicationStatus.APPLIED, ApplicationStatus.ALREADY_APPLIED, ApplicationStatus.EXTERNAL}
            or outcome.reason in {SkipReason.EXTERNAL_APPLY, SkipReason.SUBMISSION_UNCONFIRMED}
        ):
            self._seen_company_title.add((company_key, title_key))

    def _company_rejection(self, company_key: str, title_key: str) -> SkipReason | None:
        """Company-level pre-apply gates: per-company daily cap and same-run
        repost collapse.

        Empty company keys (badge-only cards whose real name could not be
        recovered) are exempt: applying the cap there would funnel every
        unnamed job into one fake "" cohort (run 607/608 false-skipped
        distinct employers that way), and repost collapse there would merge
        distinct employers that merely share a title.
        """
        if not company_key:
            return None
        if self._company_applied.get(company_key, 0) >= self.config.run.max_applications_per_company_per_day:
            return SkipReason.DAILY_CAP
        if (company_key, title_key) in self._seen_company_title:
            return SkipReason.SEEN_RECENTLY
        return None

    async def _pace(self) -> None:
        """Randomised gap between applications; the single most important
        anti-detection measure in the whole agent."""
        delay = random.uniform(
            self.config.run.min_delay_between_applies_s,
            self.config.run.max_delay_between_applies_s,
        )
        log.debug("orchestrator.pacing", seconds=round(delay, 1))
        await asyncio.sleep(delay)

    async def _build_answer_engine(self, profile: JobProfile) -> AnswerEngine:
        assert self.repo is not None
        # YAML seeds are synced into Postgres so human-resolved answers and
        # config answers live in one ordered knowledge base.
        await self.repo.seed_answer_kb(self.config.answers, profile=None)
        await self.repo.seed_answer_kb(profile.answers, profile=profile.name)
        kb = await self.repo.load_answer_kb(profile.name)
        profile_answers = dict(profile.answers)
        if profile.core_skills and not any(
            pattern.strip().casefold() == "top technical skills"
            for pattern in [*profile_answers, *(pattern for pattern, _ in kb)]
        ):
            profile_answers["top technical skills"] = ", ".join(profile.core_skills[:10])
        return AnswerEngine(
            kb=kb,
            profile_answers=profile_answers,
            strict=self.config.run.strict_answers,
            # Skill -> years map: answers the open-ended "how many years of X?"
            # family that no finite question table can cover.
            experience=self.config.experience_for(profile),
            # Current-location answers come from `candidate.location`, never
            # from a city literal baked into the answer engine.
            home_location=self.config.candidate.location,
            job_screening_answers=profile.job_screening_answers,
        )

    def _home_city_markers(self) -> tuple[str, ...]:
        """Lower-case tokens that identify the configured home city."""
        candidate = getattr(self.config, "candidate", None)
        location = (getattr(candidate, "location", "") or "").strip().lower()
        city = location.split(",")[0].strip()
        if not city:
            return ()
        if city in {"bengaluru", "bangalore"}:
            return ("bengaluru", "bangalore")
        return (city,)

    # ------------------------------------------------------------------- main
    async def run(self) -> RunStats:
        # Resolves + validates the credentials for THIS account only, so a run
        # targeting `secondary` fails loudly instead of silently using account 1.
        self.account = self.settings.validate_for_run(self.account_key)
        # Fail closed on identity: with no literals in AgentConfig defaults, a
        # config without name/email/phone must stop here, never apply blank.
        missing_identity = [
            field
            for field in ("applicant_name", "applicant_email", "applicant_phone")
            if not (getattr(self.config, field, "") or "").strip()
        ]
        if missing_identity:
            raise ConfigError(
                f"Applicant identity incomplete ({', '.join(missing_identity)}) — "
                "fill them in config/config.yaml"
            )
        self.repo = await Repository.create()
        # Cross-process mutual exclusion: a scheduler tick overlapping a manual
        # run on the same account double-applies from one IP. The lock is held
        # for the whole run and released in the finally block below.
        self._run_lock_key = advisory_lock_key("naukri-run", self.account_key)
        lock_conn = None
        try:
            lock_conn = await self.repo.pool.acquire()
            run_locked = bool(
                await lock_conn.fetchval("SELECT pg_try_advisory_lock($1)", self._run_lock_key)
            )
        except Exception as exc:
            log.warning("run.lock_unavailable_running_unlocked", error=str(exc)[:150])
            run_locked = True
            if lock_conn is not None:
                try:
                    await self.repo.pool.release(lock_conn)
                except Exception:
                    pass
                lock_conn = None
        if not run_locked:
            log.warning("run.already_running_skipping", account=self.account_key)
            self.stats.errors.append(
                f"account {self.account_key} already has a live run — skipping duplicate"
            )
            if lock_conn is not None:
                try:
                    await self.repo.pool.release(lock_conn)
                except Exception:
                    pass
            return self.stats
        self._run_lock_conn = lock_conn
        try:
            await self.repo.prune_stale_data()
            await self.repo.prune_audit_data(keep_days=30)
        except Exception as exc:
            log.debug("db.prune_ignored", error=str(exc))
        # Stale-run reaper: holding the account advisory lock proves no other
        # live process owns this account, so any older `running` row is a
        # corpse (kill -9, power cut, dead network). Close it so dashboards
        # stop showing phantom live runs. Never touches other accounts.
        try:
            reaped_rows = await self.repo.pool.fetch(
                "UPDATE naukri.runs SET status = 'failed', finished_at = now(), "
                "error = 'previous process died without finishing (reaped on next run)' "
                "WHERE account = $1 AND status = 'running' RETURNING id",
                self.account_key,
            )
            if reaped_rows:
                log.warning("run.reaped_stale_rows", account=self.account_key, count=len(reaped_rows))
        except Exception as exc:
            log.debug("run.reaper_ignored", error=str(exc))
        profiles = self.config.active_profiles(self.only_profiles, account=self.account_key)
        profile_names = [p.name for p in profiles]
        if not profile_names:
            raise ConfigError(
                f"No enabled profiles matched the selection for account '{self.account_key}'"
            )

        self.run_id = await self.repo.start_run(self.mode, profile_names, account=self.account_key)
        bind_context(run_id=self.run_id, account=self.account_key)
        self.applied_today = await self.repo.applied_today(
            account=self.account_key, tz=self.config.schedule.timezone
        )
        self._profile_applied = {}
        self._company_applied = {}
        self._seen_company_title = set()
        log.info(
            "run.start",
            mode=self.mode,
            account=self.account_key,
            email=self.account.masked_email,
            profiles=profile_names,
            dry_run=self.dry_run,
            applied_today=self.applied_today,
        )

        status = RunStatus.SUCCESS
        fatal_error: str | None = None
        artifacts = ArtifactStore(self.settings.artifacts_dir, self.run_id)

        try:
            t_b_0 = time.perf_counter()
            async with BrowserManager(
                self.config.browser,
                self.repo,
                session_key=self.account.session_key,
            ) as browser:
                self.metrics.browser_startup_s = time.perf_counter() - t_b_0
                # 1. Determine which platforms run in this session
                platform_specs: list[str] = []
                if self.only_platform:
                    platform_specs.append(self.only_platform)
                else:
                    if self.config.platforms.naukri:
                        platform_specs.append("naukri")

                    if self.account_key == "primary":
                        if self.config.platforms.linkedin:
                            platform_specs.append("linkedin")
                        if self.config.platforms.cutshort:
                            platform_specs.append("cutshort")
                        if self.config.platforms.wellfound:
                            platform_specs.append("wellfound")
                        if self.config.platforms.instahyre:
                            platform_specs.append("instahyre")
                        # HiringCafe is login-free and account-agnostic, and its
                        # search terms already cover both personas via the
                        # unified profile — one primary pass feeds both funnels.
                        # A second pass on other accounts would only re-scrape
                        # the same feed (outbox enqueue is idempotent, but the
                        # Cloudflare exposure and minutes are not free).
                        if self.config.platforms.hiringcafe:
                            platform_specs.append("hiringcafe")

                answers: AnswerEngine | None = None
                total_timeout_s = self.config.run.run_timeout_minutes * 60
                executed_platforms: list[BaseJobPlatform] = []
                instantiated_platforms: list[BaseJobPlatform] = []

                for p_idx, p_name in enumerate(platform_specs):
                    unbind_context("profile", "job_id")
                    remaining_run_time_s = total_timeout_s - self.elapsed_s
                    if remaining_run_time_s < 120:
                        log.warning(
                            "run.time_budget_exhausted",
                            remaining_s=round(remaining_run_time_s, 1),
                            skipping=platform_specs[p_idx:],
                        )
                        self.stats.errors.append(f"run timeout reached before {p_name}")
                        status = RunStatus.PARTIAL
                        break

                    # Primary goal is to complete applications: do not artificially strangle platforms with restrictive time slices.
                    # Each platform runs until its application cap or until global run time approaches its end.
                    self.platform_time_budget_s = 0.0

                    self.platform_started_at = time.monotonic()
                    self.platform_consecutive_failures = 0
                    self.platform_dialog_open_streak = 0
                    # The global streak is an anti-ban tripwire for one contiguous
                    # burst (markup change, IP block). It must not leak across
                    # platforms: run 391's Cutshort fill-wall drove it to 5+ and
                    # the very first Wellfound job check aborted a platform that
                    # never ran a single job. Per-platform trips still use the
                    # counter above.
                    self.consecutive_failures = 0
                    self.current_platform_name = p_name

                    log.info(
                        "platform.started",
                        platform=p_name,
                        remaining_run_minutes=round(remaining_run_time_s / 60, 1),
                        total_elapsed_minutes=round(self.elapsed_s / 60, 1),
                    )

                    pause_reason = await self.repo.platform_pause_reason(
                        self.account_key,
                        p_name,
                    )
                    if pause_reason:
                        if self.dry_run and self.only_platform == p_name:
                            log.info("platform.paused_dry_run_probe", platform=p_name, reason=pause_reason)
                        elif self.headed:
                            log.warning("platform.paused_attempting_headed_recovery", platform=p_name, reason=pause_reason)
                        elif self.mode == "manual" and self.only_platform == p_name and "authentication was not confirmed" in pause_reason.lower():
                            # An explicitly requested single-platform run can
                            # re-check a repaired login. Normal authentication
                            # must succeed before the existing resume path.
                            log.warning("platform.paused_rechecking_auth", platform=p_name)
                        elif _should_retry_paused(
                            await self.repo.platform_pause_age_hours(self.account_key, p_name)
                        ):
                            # Self-healing: a pause is a transient verdict
                            # (expired session, passing wall), not a life
                            # sentence. Retry at most twice daily; success
                            # resumes via the normal path below, failure
                            # re-pauses with a fresh timestamp. Without this,
                            # run 508's LinkedIn auth blip skipped the platform
                            # forever in headless runs.
                            log.warning(
                                "platform.paused_retrying_after_cooldown",
                                platform=p_name,
                                reason=pause_reason,
                            )
                        else:
                            if _should_abort_on_naukri_failure(p_name, platform_specs):
                                raise FatalAgentError(
                                    f"{p_name} is paused: {pause_reason}"
                                )
                            log.warning(
                                "platform.paused_skipping",
                                platform=p_name,
                                reason=pause_reason,
                            )
                            self.stats.errors.append(f"{p_name} skipped (paused: {pause_reason})")
                            status = RunStatus.PARTIAL
                            continue

                    # Create dedicated, clean browser page for this platform to prevent session/modal bleed
                    if p_name == "hiringcafe" and self.config.browser.hiringcafe_clean_context:
                        page = await browser.new_hiringcafe_page()
                    else:
                        page = await browser.new_page()
                    try:
                        if p_name == "naukri":
                            if answers is None:
                                answers = await self._build_answer_engine(profiles[0])
                            platform = NaukriPlatform(
                                page,
                                browser,
                                self.account,
                                self.config,
                                artifacts,
                                answers,
                                self.policy,
                                self.metrics,
                            )
                        elif p_name == "instahyre":
                            platform = InstahyrePlatform(page, self.account, artifacts, self.policy, config=self.config, metrics=self.metrics)
                        elif p_name == "cutshort":
                            if answers is None:
                                answers = await self._build_answer_engine(profiles[0])
                            platform = CutshortPlatform(page, self.account, artifacts, answers, self.policy, getattr(self, "config", None))
                        elif p_name == "wellfound":
                            if answers is None:
                                answers = await self._build_answer_engine(profiles[0])
                            platform = WellfoundPlatform(page, self.account, artifacts, self.policy, config=self.config, metrics=self.metrics, answers=answers)
                        elif p_name == "linkedin":
                            await browser.restore_linkedin_session()
                            if answers is None:
                                answers = await self._build_answer_engine(profiles[0])
                            platform = LinkedInPlatform(
                                page, self.account, artifacts, answers, self.policy, config=self.config, metrics=self.metrics
                            )
                        elif p_name == "hiringcafe":
                            platform = HiringCafePlatform(
                                page, self.account, artifacts, self.policy, config=self.config, metrics=self.metrics
                            )
                        else:
                            continue

                        instantiated_platforms.append(platform)

                        log.info("platform.start", platform=platform.platform_name)
                        t_login_0 = time.perf_counter()
                        # Login early-abort (runs 457-465: challenge loops held
                        # login 3-8 min vs the normal ~10s). A login that cannot
                        # confirm within its SLA will not confirm at all — stop
                        # it and take the standard login-failed path instead of
                        # burning the run's budget. Cancellation is safe: the
                        # platform is skipped exactly as on a failed login.
                        # ...see login_sla_for() for the LinkedIn exception.
                        login_sla = login_sla_for(platform.platform_name)
                        try:
                            authenticated = await asyncio.wait_for(
                                platform.ensure_logged_in(), timeout=login_sla
                            )
                        except TimeoutError:
                            log.warning(
                                "platform.login_aborted_sla",
                                platform=platform.platform_name,
                                sla_s=login_sla,
                            )
                            authenticated = False
                        self.metrics.login_s += time.perf_counter() - t_login_0
                        if not authenticated:
                            if not self.dry_run and getattr(platform, "pause_on_login_failure", True):
                                await self.repo.pause_platform(
                                    self.account_key,
                                    platform.platform_name,
                                    f"{platform.platform_name} authentication was not confirmed",
                                )
                            if _should_abort_on_naukri_failure(platform.platform_name, platform_specs):
                                raise FatalAgentError(
                                    f"{platform.platform_name} authentication was not confirmed"
                                )
                            log.warning(
                                "platform.login_failed_skipping",
                                platform=platform.platform_name,
                            )
                            self.stats.errors.append(
                                f"{platform.platform_name} authentication was not confirmed — skipping platform"
                            )
                            status = RunStatus.PARTIAL
                            continue

                        # Persist session cookies and unpause platform upon confirmed authentication
                        if platform.platform_name == "linkedin":
                            await browser.persist_linkedin_session()
                        await browser.persist_session()
                        executed_platforms.append(platform)
                        if pause_reason and not self.dry_run:
                            await self.repo.resume_platform(self.account_key, platform.platform_name)
                            log.info("platform.resumed_successfully", platform=platform.platform_name)

                        # Run Naukri profile refresh ONLY if it's the Naukri platform
                        if platform.platform_name == "naukri":
                            # Resume ↔ account gate first: a swapped CV poisons
                            # every later application, so check before anything
                            # else touches the profile.
                            await self._verify_active_resume(page)
                            ms_cfg = self.config.match_score_prefilter
                            if ms_cfg.enabled:
                                token = await extract_naukri_token(page)
                                if token:
                                    self.api_client = NaukriApiClient(
                                        token,
                                        timeout_s=ms_cfg.request_timeout_s,
                                        max_concurrent=ms_cfg.max_concurrent,
                                    )
                                    await self.api_client.__aenter__()
                                    log.info("match_score.api_client_ready")
                                else:
                                    log.info("match_score.no_token_skipping_api")

                            t_ref_0 = time.perf_counter()
                            await self._refresh_profile(page)
                            self.metrics.resume_switch_s = time.perf_counter() - t_ref_0

                        platform_profiles = profiles
                        if platform.platform_name == "instahyre":
                            if not self.only_profiles:
                                platform_profiles = [self.config.get_unified_instahyre_profile()]
                            else:
                                platform_profiles = self.config.active_profiles(self.only_profiles, account=None)[:1]
                        elif platform.platform_name == "cutshort":
                            if not self.only_profiles:
                                platform_profiles = [self.config.get_unified_cutshort_profile()]
                            else:
                                platform_profiles = self.config.active_profiles(self.only_profiles, account=None)[:1]
                        # NOTE: LinkedIn runs per-profile SEQUENTIALLY by design
                        # (no unified pass): each profile issues its own
                        # targeted track query, which out-collects one broad
                        # query (run 495: 11 jobs). Falls into the generic
                        # branch below like Naukri multi-profile runs.
                        elif platform.platform_name == "wellfound":
                            if not self.only_profiles:
                                platform_profiles = [self.config.get_unified_wellfound_profile()]
                            else:
                                platform_profiles = self.config.active_profiles(self.only_profiles, account=None)[:1]
                        elif platform.platform_name == "hiringcafe":
                            # Single unified pass (see get_unified_hiringcafe_profile):
                            # per-profile passes would re-scrape the same feed.
                            if not self.only_profiles:
                                platform_profiles = [self.config.get_unified_hiringcafe_profile()]
                            else:
                                platform_profiles = self.config.active_profiles(self.only_profiles, account=None)[:1]
                        elif platform.platform_name != "naukri":
                            platform_profiles = self.config.active_profiles(self.only_profiles, account=None)



                        for profile in platform_profiles:
                            try:
                                if platform.platform_name == "linkedin":
                                    platform.answers = await self._build_answer_engine(profile)
                                await self._run_profile(platform, profile, page, artifacts)
                            except StopRun as stop:
                                log.warning("platform.stopped_early", platform=platform.platform_name, profile=profile.name, reason=str(stop))
                                self.stats.errors.append(f"{platform.platform_name} ({profile.name}): {stop}")
                                stop_msg = str(stop).lower()
                                if "timeout" in stop_msg or "budget" in stop_msg or "consecutive" in stop_msg or "cloudflare" in stop_msg or "quota" in stop_msg:
                                    if "cloudflare" in stop_msg:
                                        await self.repo.pause_platform(
                                            self.account_key, platform.platform_name, str(stop)[:500]
                                        )
                                        log.warning("platform.walled_paused", platform=platform.platform_name)
                                    break
                                continue
                            except FatalAgentError:
                                raise
                            except PlatformWalledError as wall:
                                await self.repo.pause_platform(
                                    self.account_key, platform.platform_name, str(wall)[:500]
                                )
                                log.warning("platform.walled_paused", platform=platform.platform_name)
                                self.stats.errors.append(f"{platform.platform_name} paused: {wall}")
                                break
                            except Exception as exc:
                                log.exception("platform.profile_failed", platform=platform.platform_name, profile=profile.name)
                                self.stats.errors.append(f"{platform.platform_name} failed for {profile.name}: {exc}")
                                status = RunStatus.PARTIAL
                                break
                    finally:
                        try:
                            if not page.is_closed():
                                await page.close()
                        except Exception:
                            pass

                # =========================================================
                # PHASE 2: Questionnaire Sweep (after ALL applications sent)
                # Recruiters / employer bots reply minutes after a pitch
                # lands, so racing each apply never works. Instead we apply
                # to every available job first, then sweep once — covering
                # this run's questionnaires AND any older threads still
                # waiting for an answer.
                # =========================================================
                unbind_context("profile", "job_id")
                message_platforms = [p for p in executed_platforms if p.platform_name == "cutshort"]
                # The sweep and the cold-email campaign ran 14 minutes past the
                # run timeout in run 291. Gate both on remaining budget.
                sweep_budget_s = self.config.run.run_timeout_minutes * 60 - self.elapsed_s
                sweep_online = False
                if message_platforms and self.policy.may_mutate and sweep_budget_s > 15:
                    sweep_online = await _internet_available()
                    if not sweep_online:
                        log.warning("run.questionnaire_sweep.skipped_offline")
                        self.stats.errors.append(
                            "questionnaire sweep skipped: no internet connectivity"
                        )
                elif message_platforms and self.policy.may_mutate:
                    self.stats.errors.append("questionnaire sweep skipped: run time budget exhausted")
                if sweep_online:
                    sweep_deadline = time.monotonic() + sweep_budget_s
                    log.info(
                        "run.questionnaire_sweep.start",
                        platforms=[p.platform_name for p in message_platforms],
                        remaining_s=round(sweep_budget_s, 1),
                    )
                    await asyncio.sleep(15)  # settle time so auto-replies can fire
                    for m_platform in message_platforms:
                        try:
                            sweep_page = await browser.new_page()
                            m_platform.page = sweep_page
                            sweep_unanswered: list = []
                            try:
                                sweep_unanswered = await m_platform.handle_messages(deadline=sweep_deadline) or []
                            finally:
                                if not sweep_page.is_closed():
                                    await sweep_page.close()
                            sweep_stats = getattr(m_platform, "questionnaire_stats", None)
                            if sweep_stats:
                                self.stats.questionnaire_stats = dict(sweep_stats)
                                if sweep_stats["unconfirmed"] or sweep_stats["incomplete"]:
                                    reason = sweep_stats.get("incomplete_reason") or ""
                                    suffix = f" ({reason})" if reason else ""
                                    self.stats.errors.append(f"Cutshort questionnaire sweep had unconfirmed threads or incomplete coverage{suffix}")
                            # Persist every unresolved question. Repository upserts deduplicate repeats.
                            if sweep_unanswered and self.repo is not None:
                                sweep_profile = self.config.get_unified_cutshort_profile().name
                                queued = 0
                                for question in sweep_unanswered:
                                    try:
                                        await self.repo.queue_question_for_review(
                                            profile=sweep_profile,
                                            question=question["text"],
                                            kind=question["kind"],
                                            options=question["options"],
                                        )
                                        queued += 1
                                    except Exception as exc:
                                        log.warning("run.questionnaire_sweep.queue_failed", error=str(exc)[:120])
                                self.stats.questionnaire_stats["queued"] = queued
                                if queued < len(sweep_unanswered):
                                    self.stats.errors.append("Some Cutshort questionnaire questions could not be queued")
                        except Exception as exc:
                            log.warning(
                                "run.questionnaire_sweep.platform_failed",
                                platform=m_platform.platform_name,
                                error=str(exc)[:200],
                            )
                            self.stats.errors.append(
                                f"questionnaire sweep failed ({m_platform.platform_name}): {str(exc)[:120]}"
                            )

            # =========================================================
            # PHASE 2.5: Sidekick Flush (drain external-job outbox)
            # Push mode only. In pickup mode the agent just enqueues and
            # Sidekick drains the outbox on its own schedule — no POSTs,
            # no retries, no choreography (see SIDEKICK_PICKUP.md).
            # =========================================================
            if self.policy.may_mutate and getattr(self.config, "sidekick_integration", None) \
                    and self.config.sidekick_integration.enabled \
                    and self.config.sidekick_integration.push_enabled:
                flush_budget_s = self.config.run.run_timeout_minutes * 60 - self.elapsed_s
                if flush_budget_s >= 60:
                    flush_result = await self._flush_sidekick()
                    log.info("run.sidekick_flush_done", **flush_result)
                else:
                    log.info("run.sidekick_flush_skipped", reason="insufficient run budget")

            # =========================================================
            # PHASE 3: LinkedIn Cold-Email Campaign (optional)
            # Owns its browser profile and enforces its own per-day
            # email cap. Keep this campaign on primary so a secondary
            # Naukri run cannot launch unrelated LinkedIn activity.
            # =========================================================
            if self.account_key == "primary" and not self.only_platform and self.config.platforms.linkedin and self.settings.matched_outreach_enabled:
                campaign_budget_s = self.config.run.run_timeout_minutes * 60 - self.elapsed_s
                if campaign_budget_s < 300:
                    log.info(
                        "run.linkedin_campaign_skipped",
                        reason="insufficient run budget",
                        remaining_s=round(campaign_budget_s, 1),
                    )
                    if self.repo is not None:
                        await self.repo.log_event(
                            self.run_id, "run.linkedin_campaign_skipped",
                            level="info", profile=None,
                            payload={"reason": "insufficient run budget"},
                            account=self.account_key,
                        )
                else:
                    try:
                        from ..linkedin.campaign import run_campaign

                        campaign_dry_run = not self.policy.may_mutate
                        result = await run_campaign(dry_run=campaign_dry_run, return_result=True)
                        sent = result.sent_count
                        log.info(
                            "run.linkedin_campaign_done",
                            status=result.status,
                            emails_sent=sent,
                            dry_run=campaign_dry_run,
                        )
                        if not result.ok:
                            self.stats.errors.append(
                                f"linkedin campaign {result.status}: {result.error_detail[:120]}"
                            )
                        if self.repo is not None:
                            await self.repo.log_event(
                                self.run_id, "run.linkedin_campaign_done",
                                level="info" if result.ok else "warning",
                                profile=None,
                                payload={
                                    "status": result.status,
                                    "emails_sent": sent,
                                    "dry_run": campaign_dry_run,
                                },
                                account=self.account_key,
                            )
                    except Exception as exc:
                        log.warning("run.linkedin_campaign_failed", error=str(exc)[:200])
                        self.stats.errors.append(f"linkedin campaign failed: {str(exc)[:120]}")
                        if self.repo is not None:
                            await self.repo.log_event(
                                self.run_id, "run.linkedin_campaign_failed",
                                level="warning", profile=None,
                                payload={"error": str(exc)[:200]},
                                account=self.account_key,
                            )


        except FatalAgentError as exc:
            fatal_error = str(exc)
            status = RunStatus.FAILED
            if self.repo is not None and "platform" in locals():
                await self.repo.pause_platform(
                    self.account_key,
                    platform.platform_name,
                    fatal_error,
                )
            log.error("run.fatal", error=fatal_error)
        except Exception as exc:  # unexpected: still record and notify
            fatal_error = f"{type(exc).__name__}: {exc}"
            status = RunStatus.FAILED
            log.exception("run.crashed")
        finally:
            if getattr(self, "_run_lock_conn", None) is not None:
                try:
                    await self._run_lock_conn.fetchval(
                        "SELECT pg_advisory_unlock($1)", self._run_lock_key
                    )
                except Exception:
                    pass
                try:
                    if self.repo is not None:
                        await self.repo.pool.release(self._run_lock_conn)
                except Exception:
                    pass
                self._run_lock_conn = None
            if self._background_tasks:
                await asyncio.gather(*self._background_tasks, return_exceptions=True)
            # Pickup-mode accounting: every row enqueued this run is already
            # handed to the outbox, so it counts as forwarded — Sidekick
            # drains it on its own schedule, no POST phase involved.
            if self._sidekick_queued:
                self.stats.forwarded += self._sidekick_queued
                log.info("run.sidekick_pickup_queued", count=self._sidekick_queued)
            # Detach popup listeners before the page dies.
            platforms_to_clean = locals().get('instantiated_platforms') or locals().get('executed_platforms') or locals().get('active_platforms') or []
            for platform in platforms_to_clean:
                if hasattr(platform, "applier") and platform.applier is not None:
                    try:
                        platform.applier.close()
                    except Exception:
                        pass
            if self.applier is not None:
                self.applier.close()
                self.applier = None
            if self.api_client is not None:
                await self.api_client.__aexit__(None, None, None)
                self.api_client = None
            if self.stats.failed and status == RunStatus.SUCCESS:
                status = RunStatus.PARTIAL
            # Shutdown writes must never crash the run: if the network/DB died
            # mid-run (run 359: outage hit during finish_run itself), record the
            # failure loudly but still notify, print the summary, and exit
            # cleanly. Per-job outcomes were already persisted when recorded.
            if self.repo is not None and self.run_id is not None:
                try:
                    await self.repo.finish_run(self.run_id, status, self.stats, fatal_error)
                except Exception as exc:
                    log.error("run.finish_run_failed", error=str(exc)[:200])
                    self.stats.errors.append(f"run summary not persisted: {str(exc)[:120]}")
            try:
                await self._notify(status, fatal_error)
            except Exception as exc:
                log.error("run.notify_failed", error=str(exc)[:200])

            # Print & Log structured Runtime Summary report
            summary_report = self.metrics.generate_report()
            print(summary_report)
            log.info("runtime.summary_report", report=summary_report)

            clear_context()

        log.info("run.finished", status=status.value, **self.stats.as_dict()["per_profile"])
        return self.stats

    # ------------------------------------------------------- profile refresh
    async def _refresh_profile(self, page) -> None:
        """
        Move the profile's "last updated" timestamp to today.

        Naukri's recruiter-side search ranks by profile freshness, so this is the
        cheapest high-value action in the run — and unlike applying it has no
        daily quota. It is never fatal: losing the ranking boost for one day is
        not a reason to skip 25 applications.

        The `min_hours_between` gate is evaluated in SQL against
        `profile_updates`, so several runs a day (or a container restart) still
        produce exactly one profile edit; repeated edits inside a day is exactly
        the pattern Naukri's abuse heuristics look for.
        """
        assert self.repo is not None
        settings = self.config.profile_refresh
        if not settings.enabled:
            return

        if not await self.repo.profile_refresh_due(self.account_key, settings.min_hours_between):
            last = await self.repo.last_profile_refresh(self.account_key)
            log.info(
                "profile.refresh_not_due",
                account=self.account_key,
                hours_ago=round(float((last or {}).get("hours_ago") or 0), 1),
                min_hours_between=settings.min_hours_between,
            )
            return

        if not self.policy.may_mutate:
            log.info("profile.refresh_blocked_by_policy", account=self.account_key)
            return

        refresher = ProfileRefresher(
            page,
            self.account_key,
            self.policy,
            strategies=settings.strategies,
            headline_variants=settings.headline_variants,
            resume_dir=self.settings.resume_dir,
            resume_file=self.config.resume_for(self.account_key),
            verify=settings.verify,
        )
        try:
            result = await refresher.refresh()
        except (FatalAgentError, StopRun, PlatformWalledError):
            raise
        except Exception as exc:
            log.warning("profile.refresh_crashed", error=str(exc)[:250])
            await self.repo.record_profile_refresh(
                self.account_key,
                self.run_id,
                ok=False,
                detail=f"{type(exc).__name__}: {str(exc)[:200]}",
            )
            return

        await self.repo.record_profile_refresh(
            self.account_key,
            self.run_id,
            ok=result.ok,
            strategy=result.strategy,
            detail=result.detail,
            headline_before=result.before,
            headline_after=result.after,
            last_updated_text=result.last_updated,
        )
        await self.repo.log_event(
            self.run_id,
            "profile.refresh",
            level="info" if result.ok else "warning",
            account=self.account_key,
            payload=result.as_dict(),
        )
        if not result.ok:
            # Surfaced in the run summary: a silently stale profile is the
            # failure mode the user would never notice on their own.
            self.stats.errors.append(f"profile refresh failed: {result.detail[:120]}")

    @staticmethod
    def _match_resume_account(current: str, expected_stems: dict[str, str]) -> str | None:
        """Which account's resume file is active, by longest-stem match (pure).

        Stems nest ('...2026' inside '...2026_1_'), so the longest match wins:
        the secondary file active matches both, but resolves to secondary.
        Returns the account, or None when nothing matches.
        """
        low = (current or "").lower()
        if not low:
            return None
        best: str | None = None
        best_len = -1
        for account, stem in (expected_stems or {}).items():
            s = (stem or "").lower()
            if s and (s in low or low in s) and len(s) > best_len:
                best, best_len = account, len(s)
        return best

    async def _verify_active_resume(self, page) -> None:
        """Fail closed only when the WRONG account's CV sits on the Naukri profile.

        Naukri attaches whatever resume is on the profile to every
        application — a confident wrong-account mismatch aborts loudly with
        FatalAgentError. Unreadable, empty, or unrecognized reads warn loudly
        in the run summary and continue so flaky DOM reads or new filenames
        never block a day of applications.
        """
        from pathlib import Path

        from ..naukri.resume import ResumeManager

        expected: dict[str, str] = {}
        for p in self.config.profiles:
            if p.enabled and p.resume_file and p.account:
                expected.setdefault(p.account.strip().lower(), Path(p.resume_file).stem)
        wanted = expected.get((self.account_key or "").strip().lower(), "")
        if not wanted:
            return
        def _warn_resume(event: str, msg: str, **fields) -> None:
            log.warning(event, **fields)
            stats = getattr(self, "stats", None)
            if stats is not None and hasattr(stats, "errors"):
                stats.errors.append(msg)

        try:
            current = await ResumeManager(page, Path(".")).current_resume_name()
        except Exception as exc:
            _warn_resume(
                "resume.gate_check_failed",
                f"resume check warning ({self.account_key}): could not read active CV ({str(exc)[:120]})",
                error=str(exc)[:150],
            )
            return
        current = (current or "").strip()
        if not current:
            _warn_resume(
                "resume.gate_unreadable",
                f"resume check warning ({self.account_key}): active CV name unreadable/empty",
                account=self.account_key,
            )
            return
        matched = self._match_resume_account(current, expected)
        if matched is None:
            _warn_resume(
                "resume.gate_unrecognized",
                f"resume check warning ({self.account_key}): unrecognized active CV '{current[:60]}'",
                account=self.account_key,
                current=current[:80],
            )
            return
        if matched != (self.account_key or "").strip().lower():
            raise FatalAgentError(
                f"wrong resume active on Naukri: '{current[:60]}' belongs to "
                f"account '{matched}', running as '{self.account_key}' — "
                "aborting before any application goes out with the wrong CV"
            )
        log.info("resume.gate_ok", account=self.account_key, current=current[:80])

    # --------------------------------------------------------------- profile
    async def _run_profile(
        self,
        platform: BaseJobPlatform,
        profile: JobProfile,
        page,
        artifacts: ArtifactStore,
    ) -> None:
        assert self.repo is not None
        unbind_context("job_id")
        bind_context(profile=profile.name)
        log.info(
            "profile.start",
            profile=profile.name,
            account=profile.account,
            run_account=self.account_key,
            recommended=profile.use_recommended,
            platform=platform.platform_name,
        )

        # Built up-front, not at Step 3, so the dead-feed early returns below
        # can still export any application made by the review-retry pass.
        exporter = ReportExporter(
            PROJECT_ROOT / "analysis", run_id=self.run_id,
            profile_scope=profile.name if platform.platform_name == "linkedin" else "",
        )

        known = await self.repo.known_job_ids(
            profile.name,
            self.config.run.dedupe_window_days,
            account=self.account_key,
            platform=platform.platform_name,
            failed_cooldown_hours=self.config.run.failed_retry_cooldown_hours,
        )
        applied_this_profile = self._profile_applied.get(profile.name, 0)

        platform_limit = profile.platform_limits.get(platform.platform_name, profile.max_applications_per_run)

        def remaining() -> int:
            # Per-profile cap AND the global daily cap bind together: the run
            # stops on whichever budget runs out first. `applied_today` counts
            # this account's prior submits today plus this run's.
            left_profile = platform_limit - applied_this_profile
            left_daily = self.config.run.daily_application_cap - self.applied_today
            return min(left_profile, left_daily)

        # Step 1: Collect Jobs from Platform
        collected_jobs: list[Job] = []
        if profile.use_recommended and self.config.recommended.enabled:
            collected_jobs = await platform.fetch_jobs(
                profile,
                exclude_job_ids=known,
            )
            if collected_jobs:
                for j in collected_jobs:
                    if not getattr(j, "platform", None) or j.platform == "naukri":
                        j.platform = platform.platform_name
                self.stats.bump(profile.name, "scraped", len(collected_jobs), platform=platform.platform_name)

        if not collected_jobs:
            log.info("search.jobs_empty", profile=profile.name, platform=platform.platform_name)
            await self._retry_and_export(profile, platform, page, artifacts, exporter)
            return

        # Record every scraped job for the audit log (DB, one batched insert).
        # Rows are upserted later with the final outcome, so each job appears once.
        await self.repo.record_audits(
            run_id=self.run_id,
            platform=platform.platform_name,
            rows=[
                {
                    "job_id": j.job_id,
                    "title": j.title or "",
                    "company": j.company or "",
                    "location": j.location or "",
                    "experience_text": j.experience_text or "",
                    "salary_text": j.salary_text or "",
                }
                for j in collected_jobs
            ],
            profile=profile.name,
        )

        # =========================================================
        # STEP 1.1: Cross-platform Job Deduplication (Fuzzy Match)
        # =========================================================
        pre_dedupe_count = len(collected_jobs)
        _pre_ids = {j.job_id for j in collected_jobs}
        collected_jobs = await self.repo.filter_cross_platform_duplicates(
            collected_jobs,
            window_days=self.config.run.dedupe_window_days,
            account=self.account_key,
            profile=profile.name,
        )
        if len(collected_jobs) < pre_dedupe_count:
            deduped = pre_dedupe_count - len(collected_jobs)
            self.stats.bump(profile.name, "filtered_out", deduped, platform=platform.platform_name)
            log.info("search.cross_platform_dedupe", deduplicated=deduped, profile=profile.name)
            _kept_ids = {j.job_id for j in collected_jobs}
            await self.repo.record_audits(
                run_id=self.run_id,
                platform=platform.platform_name,
                rows=[
                    {
                        "job_id": jid,
                        "outcome": "skipped",
                        "filter_reason": "duplicate",
                        "detail": "cross-platform duplicate",
                    }
                    for jid in _pre_ids - _kept_ids
                ],
                profile=profile.name,
            )

        if not collected_jobs:
            log.info("search.jobs_empty_after_dedupe", profile=profile.name, platform=platform.platform_name)
            await self._retry_and_export(profile, platform, page, artifacts, exporter)
            return

        # =========================================================
        # STEP 1.2: 3-strike backoff for unrenderable pages.
        # Failed outcomes never enter the 90-day dedupe, so a permanently
        # unresolvable card (e.g. walk-in pages failing classification every
        # run) would burn an apply slot daily. Skip jobs already failing
        # classification 3+ times — visible via filtered_out, no row spam.
        # =========================================================
        strike_ids = await self.repo.classification_strike_jobs(
            platform.platform_name, self.account_key
        )
        if strike_ids:
            kept_jobs: list[Job] = []
            strike_dropped: list[Job] = []
            for _job in collected_jobs:
                if _job.job_id in strike_ids:
                    self.stats.bump(profile.name, "filtered_out", platform=platform.platform_name)
                    log.info("search.strike_backoff", job_id=_job.job_id, title=_job.title[:60])
                    strike_dropped.append(_job)
                else:
                    kept_jobs.append(_job)
            collected_jobs = kept_jobs
            if strike_dropped:
                await self.repo.record_audits(
                    run_id=self.run_id,
                    platform=platform.platform_name,
                    rows=[
                        {
                            "job_id": _j.job_id,
                            "title": _j.title or "",
                            "company": _j.company or "",
                            "location": _j.location or "",
                            "outcome": "skipped",
                            "filter_reason": "classification_strikes",
                            "detail": "3+ prior classification failures",
                        }
                        for _j in strike_dropped
                    ],
                    profile=profile.name,
                )

        if not collected_jobs:
            log.info("search.jobs_empty_after_strikes", profile=profile.name, platform=platform.platform_name)
            await self._retry_and_export(profile, platform, page, artifacts, exporter)
            return

        # Universal seniority imputation: only LinkedIn imputes at scrape, so
        # senior titles elsewhere arrive with empty exp and sail through on
        # 'unknown never rejects'. Imputed numbers are title-corroborated, so
        # the experience gates can judge them (run 424: SDE-4, Sr Lead AI).
        for _j in collected_jobs:
            try:
                if impute_seniority(_j):
                    log.debug("search.seniority_imputed", job_id=_j.job_id, title=_j.title[:60])
            except Exception:
                pass


        # =========================================================
        # STEP 1.5: Inject API Match Scores (Fast Pre-filter)
        # Naukri-internal API: only meaningful for Naukri job IDs. Other
        # platforms' IDs score nothing (fail-open keeps everything) while
        # burning ~7 minutes per batch — so skip them entirely.
        # =========================================================
        if self.api_client and collected_jobs and platform.platform_name == "naukri":
            ms_cfg = self.config.match_score_prefilter
            log.info("match_score.fetching_batch", count=len(collected_jobs))
            job_ids = [j.job_id.replace("reco-", "") for j in collected_jobs]
            scores = await self.api_client.batch_match_scores(job_ids)

            api_filtered_jobs = []
            api_dropped: list[tuple[Job, str, str]] = []
            for job in collected_jobs:
                raw_id = job.job_id.replace("reco-", "")
                score_result = scores.get(raw_id)

                if score_result is None:
                    if ms_cfg.fail_open:
                        api_filtered_jobs.append(job)
                    else:
                        self.stats.bump(profile.name, "filtered_out")
                        log.warning("match_score.missing_fail_closed", job_id=job.job_id)
                        api_dropped.append((job, "match_score_missing", "no Naukri match score"))
                elif score_result.keyskills_score >= ms_cfg.min_keyskills_score:
                    api_filtered_jobs.append(job)
                else:
                    self.stats.bump(profile.name, "filtered_out")
                    log.info(
                        "match_score.dropped",
                        job_id=job.job_id,
                        score=score_result.keyskills_score,
                        minimum=ms_cfg.min_keyskills_score,
                    )
                    api_dropped.append(
                        (
                            job,
                            "match_score_low",
                            f"keyskills score {score_result.keyskills_score} "
                            f"below {ms_cfg.min_keyskills_score}",
                        )
                    )

            if api_dropped:
                await self.repo.record_audits(
                    run_id=self.run_id,
                    platform=platform.platform_name,
                    rows=[
                        {
                            "job_id": _j.job_id,
                            "title": _j.title or "",
                            "company": _j.company or "",
                            "location": _j.location or "",
                            "outcome": "skipped",
                            "filter_reason": _reason,
                            "detail": _detail,
                        }
                        for _j, _reason, _detail in api_dropped
                    ],
                    profile=profile.name,
                )

            log.info("match_score.batch_complete", before=len(collected_jobs), after=len(api_filtered_jobs))
            collected_jobs = api_filtered_jobs

            if not collected_jobs:
                log.info("search.jobs_empty_after_match_score", profile=profile.name, platform=platform.platform_name)
                await self._retry_and_export(profile, platform, page, artifacts, exporter)
                return
        # =========================================================

        # Step 2: Generate ApplicationPlan via ApplicationPlanner
        t_plan_0 = time.perf_counter()
        candidate = profile.to_candidate_profile(self.config)
        # LinkedIn cards omit JD text and skill tags, so skip the pre-JD score
        # cutoff there and let detail-page JD/YOE/suitability gates decide.
        min_score = 0.0 if platform.platform_name == "linkedin" else profile.min_rank_score
        planner = ApplicationPlanner(
            candidate=candidate,
            rules=profile.filters_for("recommended"),
            daily_limit=platform_limit,
            minimum_score=min_score,
        )
        plan = planner.create_plan(collected_jobs)
        t_plan_1 = time.perf_counter()

        # Record planner rejections so they are visible in the DB audit trail.
        # These never reach _process_job(), which is why the run summary used to
        # under-report filtering; now every reject has a queryable row.
        if plan.rejected_jobs:
            await self.repo.record_audits(
                run_id=self.run_id,
                platform=platform.platform_name,
                rows=[
                    {
                        "job_id": r.job.job_id,
                        "title": r.job.title or "",
                        "company": r.job.company or "",
                        "location": r.job.location or "",
                        "experience_text": r.job.experience_text or "",
                        "salary_text": r.job.salary_text or "",
                        "outcome": "skipped",
                        "filter_reason": r.reason.value if r.reason else "other",
                        "detail": r.detail or "",
                    }
                    for r in plan.rejected_jobs
                ],
                profile=profile.name,
            )
        if plan.overflow_jobs:
            await self.repo.record_audits(
                run_id=self.run_id,
                platform=platform.platform_name,
                rows=[
                    {
                        "job_id": rj.job.job_id,
                        "title": rj.job.title or "",
                        "company": rj.job.company or "",
                        "location": rj.job.location or "",
                        "outcome": "skipped",
                        "filter_reason": "daily_limit",
                        "detail": f"eligible but beyond daily cap (score {rj.score:.1f})",
                        "rank_score": rj.score,
                    }
                    for rj in plan.overflow_jobs
                ],
                profile=profile.name,
            )
        self.metrics.planner_s += (t_plan_1 - t_plan_0)
        self.metrics.ranking_s += getattr(planner, "last_ranking_time_s", 0.0)

        # Step 3: Export Plan CSV Reports & Enriched Summary
        profile_start_time = time.monotonic()
        t_exp_0 = time.perf_counter()
        exporter.export_plan_reports(plan, collected_jobs, profile_name=profile.name, platform=platform.platform_name)
        self.metrics.reporting_s += time.perf_counter() - t_exp_0

        # Step 4: Print Concise Summary & Full Application Plan Report
        s = plan.stats
        # Product observability: plan-level rejects never reach _process_job,
        # so without this counter the run summary under-reports filtering ~5x
        # (run 377 showed 7 vs ~357 actual). Informational only; no gating.
        self.stats.bump(profile.name, "plan_rejected", s.rejected_count, platform=platform.platform_name)
        report_text = plan.generate_report()
        log.info(
            "plan.summary",
            collected=s.collected_count,
            rejected=s.rejected_count,
            eligible=s.eligible_count,
            selected=s.selected_count,
            dry_run=self.dry_run,
            reasons=dict(s.rejection_reasons),
        )
        print(report_text)

        # Step 5: Dry Run Gate — Stop before ApplyEngine
        if self.dry_run:
            log.info("dry_run.complete", selected_count=len(plan.selected_jobs))
            # Dry run never enters the apply engine, so the population that
            # would have been considered is exactly the plan's eligible set.
            # Rejects are already in `plan_rejected`; bumping `filtered_out`
            # here as well counted them twice and broke the run identity:
            #   scraped == filtered_out + plan_rejected + considered
            self.stats.bump(profile.name, "considered", s.eligible_count, platform=platform.platform_name)
            duration = time.monotonic() - profile_start_time
            exporter.export_summary_json(
                plan,
                applied_count=0,
                failed_count=0,
                profile_name=profile.name,
                dry_run=True,
                duration_seconds=duration,
                platform=platform.platform_name,
            )
            return

        # Step 6: Pass Eligible Jobs to ApplyEngine (Live Run)
        applied_outcomes: list[tuple[Job, ApplyOutcome]] = []
        failed_outcomes: list[tuple[Job, ApplyOutcome]] = []
        filters = FilterEngine(profile.filters_for("recommended"), candidate=candidate)

        t_apply_loop_0 = time.perf_counter()
        # Iterate through ranked eligible jobs until the target application cap is satisfied
        candidate_queue = plan.eligible_jobs
        # Count accounted queue entries from the stats counters rather than
        # from loop iterations: a job that raises out of `_process_job` may
        # already have been counted (or not), and only the counters know.
        accounted_before = self._accounted_jobs(platform.platform_name)
        stopped = None
        try:
            for rjob in candidate_queue:
                self._check_global_limits()
                self._check_platform_limits(platform.platform_name)
                if remaining() <= 0:
                    log.info("profile.cap_reached", profile=profile.name, cap=platform_limit)
                    self.stats.errors.append(
                        f"{platform.platform_name} ({profile.name}): application cap reached "
                        f"({applied_this_profile}/{platform_limit} profile, {self.applied_today}/{self.config.run.daily_application_cap} daily) — remaining queue skipped"
                    )
                    break

                job = rjob.job
                known.add(job.job_id)

                # Per-company daily cap + same-run repost collapse. Reposts
                # carry different job IDs, so job-level dedupe cannot see
                # them; company-level accounting can. Unnamed jobs
                # (empty company_key) are exempt — see _company_rejection.
                company_key = _normalize_company(job.company)
                title_key = _normalize_title(job.title)
                company_rejection = self._company_rejection(company_key, title_key)
                if company_rejection is SkipReason.DAILY_CAP:
                    outcome = ApplyOutcome(
                        status=ApplicationStatus.SKIPPED,
                        reason=SkipReason.DAILY_CAP,
                        detail=f"company daily cap reached ({company_key}, max {self.config.run.max_applications_per_company_per_day}/day)",
                    )
                    self.stats.bump(profile.name, "considered", platform=platform.platform_name)
                    await self._record(job, profile, outcome, platform.platform_name, rank_score=rjob.score)
                    log.info("job.company_cap_reached", job_id=job.job_id, company=job.company[:40])
                    failed_outcomes.append((job, outcome))
                    continue
                if company_rejection is SkipReason.SEEN_RECENTLY:
                    outcome = ApplyOutcome(
                        status=ApplicationStatus.SKIPPED,
                        reason=SkipReason.SEEN_RECENTLY,
                        detail=f"same company+title already queued this run ({job.company[:40]} / {job.title[:40]})",
                    )
                    self.stats.bump(profile.name, "considered", platform=platform.platform_name)
                    await self._record(job, profile, outcome, platform.platform_name, rank_score=rjob.score)
                    log.info("job.repost_collapsed", job_id=job.job_id, company=job.company[:40])
                    failed_outcomes.append((job, outcome))
                    continue
                try:
                    outcome = await self._process_job(
                        job, profile, filters, platform, page, artifacts,
                        rank_score=rjob.score,
                    )
                except (FatalAgentError, StopRun, PlatformWalledError):
                    raise
                except Exception as exc:
                    log.exception("job.unhandled_processing_error", job_id=job.job_id, error=str(exc))
                    outcome = ApplyOutcome(
                        status=ApplicationStatus.FAILED,
                        detail=f"Unhandled job error: {exc}",
                    )

                self._remember_job_outcome(company_key, title_key, outcome)

                # Site-wide walls or daily quota exhaustion: remaining jobs on this
                # platform cannot succeed, so stop cleanly instead of burning failures.
                await self._raise_if_platform_stopped(outcome, platform, job)

                if outcome.status == ApplicationStatus.APPLIED:
                    applied_this_profile += 1
                    self.applied_today += 1
                    self._profile_applied[profile.name] = applied_this_profile
                    self._company_applied[_normalize_company(job.company)] = self._company_applied.get(_normalize_company(job.company), 0) + 1
                    applied_outcomes.append((job, outcome))
                    if job.is_walkin:
                        loc = (job.location or "").lower()
                        home_markers = self._home_city_markers()
                        if home_markers and any(m in loc for m in home_markers):
                            self.stats.walkin_alerts.append(
                                {
                                    "title": f"Applied: {job.title}",
                                    "company": job.company,
                                    "location": job.location,
                                    "url": job.url,
                                    "profile": profile.name,
                                }
                            )
                            log.info("job.home_walkin_applied_alert", title=job.title[:70], company=job.company)
                    await self._pace()
                else:
                    failed_outcomes.append((job, outcome))
                    if job.is_walkin:
                        loc = (job.location or "").lower()
                        home_markers = self._home_city_markers()
                        if home_markers and any(m in loc for m in home_markers):
                            self.stats.walkin_alerts.append(
                                {
                                    "title": f"Notice ({outcome.status.value}): {job.title}",
                                    "company": job.company,
                                    "location": job.location,
                                    "url": job.url,
                                    "profile": profile.name,
                                }
                            )
                            log.info("job.home_walkin_notice_alert", title=job.title[:70], company=job.company)
        except _CapReached:
            pass
        except StopRun as exc:
            stopped = exc
        finally:
            self.metrics.total_apply_phase_s += time.perf_counter() - t_apply_loop_0
            accounted = self._accounted_jobs(platform.platform_name) - accounted_before
            self._count_unprocessed_queue(
                profile.name, platform.platform_name, len(candidate_queue), accounted
            )

        # Step 6.5: needs_review retry. known_job_ids already lets answered
        # reviews back through, but only if the feed re-surfaces the job —
        # this pass re-processes them deterministically instead of hoping.
        # Bounded (5 freshest, caps + pacing identical to the main loop) so
        # it can never eat the run; skipped entirely without side effects.
        if stopped is None:
            try:
                applied_this_profile += await self._retry_needs_review(
                    profile, platform, filters, page, artifacts,
                    applied_outcomes, failed_outcomes,
                )
            except StopRun as exc:
                stopped = exc

        # Step 7: Export Outcome Reports & Enriched Summary JSON
        duration = time.monotonic() - profile_start_time
        t_exp_out_0 = time.perf_counter()
        exporter.export_outcome_reports(applied_outcomes, failed_outcomes, profile_name=profile.name, platform=platform.platform_name)
        exporter.export_summary_json(
            plan,
            applied_count=len(applied_outcomes),
            failed_count=sum(outcome.status == ApplicationStatus.FAILED for _, outcome in failed_outcomes),
            profile_name=profile.name,
            dry_run=not self.policy.may_mutate,
            duration_seconds=duration,
            platform=platform.platform_name,
        )
        self.metrics.reporting_s += time.perf_counter() - t_exp_out_0
        if stopped is not None:
            raise stopped
        log.info("profile.done", profile=profile.name, applied=applied_this_profile)

    # ------------------------------------------------------------------ retry
    async def _retry_needs_review(
        self,
        profile: JobProfile,
        platform: BaseJobPlatform,
        filters: FilterEngine | None,
        page,
        artifacts: ArtifactStore,
        applied_outcomes: list[tuple[Job, ApplyOutcome]],
        failed_outcomes: list[tuple[Job, ApplyOutcome]],
    ) -> int:
        """Re-process jobs stranded on needs_review whose blockers are answered.

        Deliberately independent of the feed: on a quiet day every scraped card
        is a cross-platform duplicate, and the dedupe early-return used to skip
        this pass entirely (run 595: 8 jobs scraped, all duplicates, 0
        retries). Reviews already answered by a human must not wait for a new
        posting to appear.

        Bounded (5 freshest, the same caps/pacing as the main loop) so it can
        never eat the run. Returns the number applied; the caller folds that
        into its local counter because its ``remaining()`` closes over it.
        """
        if not self.policy.may_mutate:
            return 0
        assert self.repo is not None

        platform_limit = profile.platform_limits.get(
            platform.platform_name, profile.max_applications_per_run
        )

        def remaining() -> int:
            applied = self._profile_applied.get(profile.name, 0)
            return min(
                platform_limit - applied,
                self.config.run.daily_application_cap - self.applied_today,
            )

        if remaining() <= 0:
            return 0

        try:
            retry_jobs = await self.repo.needs_review_retries(
                profile.name,
                platform.platform_name,
                self.account_key,
                window_days=self.config.run.dedupe_window_days,
                limit=5,
            )
        except Exception as exc:
            log.warning("profile.retry_fetch_failed", error=str(exc)[:150])
            return 0
        if not retry_jobs:
            return 0

        if filters is None:
            filters = FilterEngine(
                profile.filters_for("recommended"),
                candidate=profile.to_candidate_profile(self.config),
            )

        log.info("profile.review_retry_start", count=len(retry_jobs), profile=profile.name)
        applied = 0
        for job in retry_jobs:
            try:
                self._check_global_limits()
                self._check_platform_limits(platform.platform_name)
            except _CapReached:
                break
            if remaining() <= 0:
                break
            # Same empty-company exemption as the main loop — see
            # _company_rejection.
            company_key = _normalize_company(job.company)
            title_key = _normalize_title(job.title)
            if self._company_rejection(company_key, title_key) is not None:
                continue
            try:
                outcome = await self._process_job(
                    job, profile, filters, platform, page, artifacts,
                    count_metrics=False,
                )
            except (FatalAgentError, StopRun, PlatformWalledError):
                raise
            except Exception as exc:
                log.exception("job.retry_unhandled_error", job_id=job.job_id, error=str(exc))
                continue
            self._remember_job_outcome(company_key, title_key, outcome)
            await self._raise_if_platform_stopped(outcome, platform, job)
            if outcome.status == ApplicationStatus.APPLIED:
                applied += 1
                self.applied_today += 1
                self._profile_applied[profile.name] = self._profile_applied.get(profile.name, 0) + 1
                self._company_applied[company_key] = self._company_applied.get(company_key, 0) + 1
                applied_outcomes.append((job, outcome))
                await self._pace()
            else:
                failed_outcomes.append((job, outcome))
        return applied

    async def _retry_and_export(
        self,
        profile: JobProfile,
        platform: BaseJobPlatform,
        page,
        artifacts: ArtifactStore,
        exporter: ReportExporter,
    ) -> None:
        """Retry stranded reviews on a dead-feed path, then export the results.

        The early returns before Step 3 never reach Step 7, so without this a
        retried submission would land in Postgres and in ``stats.applied`` but
        be missing from the run's ``applied_jobs.csv``.
        """
        applied: list[tuple[Job, ApplyOutcome]] = []
        failed: list[tuple[Job, ApplyOutcome]] = []
        await self._retry_needs_review(
            profile, platform, None, page, artifacts, applied, failed
        )
        if applied or failed:
            exporter.export_outcome_reports(
                applied,
                failed,
                profile_name=profile.name,
                platform=platform.platform_name,
            )

    # ------------------------------------------------------------------- job
    async def _process_job(
        self,
        job: Job,
        profile: JobProfile,
        filters: FilterEngine,
        platform: BaseJobPlatform,
        page,
        artifacts: ArtifactStore,
        rank_score: float | None = None,
        *,
        count_metrics: bool = True,
    ) -> ApplyOutcome:
        assert self.repo is not None
        bind_context(job_id=job.job_id)
        platform_name = getattr(platform, "platform_name", str(platform)).capitalize()

        # Phase 1: free, card-level filtering.
        decision = filters.evaluate_card(job)
        if not decision.passed:
            outcome = ApplyOutcome(
                status=ApplicationStatus.SKIPPED,
                reason=decision.reason,
                detail=decision.detail,
            )
            if count_metrics:
                self.stats.bump(profile.name, "filtered_out", platform=platform_name)
            if decision.reason == SkipReason.BANGALORE_WALKIN_ALERT:
                self.stats.walkin_alerts.append(
                    {
                        "title": job.title,
                        "company": job.company,
                        "location": job.location,
                        "url": job.url,
                        "profile": profile.name,
                    }
                )
                log.info("job.home_walkin_alert", title=job.title[:70], company=job.company)
            else:
                log.info(
                    "job.filtered",
                    title=job.title[:70],
                    reason=decision.reason.value if decision.reason else "?",
                    detail=decision.detail,
                )
            # Card-level rejects bypass `_record` (they must not touch the
            # considered bucket), so the audit row has to be written here.
            # Without it a job that entered the apply loop could leave an
            # `applications` row and no `run_audits` row at all (run 593:
            # reco-050826036146, filter_title).
            await self.repo.record_audit(
                run_id=self.run_id,
                job_id=job.job_id,
                platform=str(platform.platform_name).lower(),
                title=job.title or "",
                company=job.company or "",
                outcome="skipped",
                filter_reason=decision.reason.value if decision.reason else "filtered_out",
                detail=(decision.detail or "")[:200],
                rank_score=rank_score,
            )
            await self.repo.record_outcome(
                job,
                profile.name,
                self.run_id,
                outcome,
                account=self.account_key,
                platform=platform.platform_name,
                rank_score=rank_score,
            )
            return outcome

        # Counted only once the job actually enters the apply engine. Counting
        # it before the card filter double-counted every card-level rejection
        # (bumped in both `considered` and `filtered_out`).
        if count_metrics:
            self.stats.bump(profile.name, "considered", platform=platform_name)

        try:
            # Phase 2 runs INSIDE apply_to_job(): the platform loads the job page,
            # enriches description, then calls pre_submit_check before clicking Apply.
            # A per-job cap bounds hung navigations (one job once ate 6 minutes).
            # Wellfound queues delivery behind a five-minute Undo window.
            # Keep room for that observed state to settle without resubmitting.
            job_cap_s = 420.0 if platform_name.lower() == "wellfound" else 300.0
            try:
                outcome = await asyncio.wait_for(
                    platform.apply_to_job(
                        job, profile.name, pre_submit_check=filters.evaluate_detail
                    ),
                    timeout=job_cap_s,
                )
            except TimeoutError:
                shot = await artifacts.capture_failure(page, "job-time-cap", profile.name, job.job_id)
                log.warning("job.time_cap_exceeded", job_id=job.job_id, cap_s=job_cap_s)
                outcome = ApplyOutcome(
                    status=ApplicationStatus.FAILED,
                    reason=SkipReason.SUBMISSION_UNCONFIRMED if platform_name.lower() == "wellfound" else None,
                    detail=f"job time cap exceeded ({job_cap_s:g}s)",
                    screenshot_path=shot,
                )

            # Session may have silently expired mid-flow.
            logged_out_markers = getattr(platform, "logged_out_markers", None)
            if logged_out_markers is None and platform.platform_name == "naukri":
                logged_out_markers = S.LOGGED_OUT_MARKERS

            if (
                outcome.status == ApplicationStatus.FAILED
                and outcome.reason != SkipReason.SUBMISSION_UNCONFIRMED
                and logged_out_markers
                and await first_visible(page, logged_out_markers, timeout_ms=2_000)
            ):
                log.warning("job.session_lost_retrying", job_id=job.job_id)
                if not await platform.ensure_logged_in():
                    raise FatalAgentError(
                        f"{platform.platform_name} session recovery was not confirmed"
                    )
                outcome = await platform.apply_to_job(
                    job, profile.name, pre_submit_check=filters.evaluate_detail
                )


        except (FatalAgentError, StopRun, PlatformWalledError):
            raise
        except Exception as exc:
            shot = await artifacts.capture_failure(page, "job-crash", profile.name, job.job_id)
            log.exception("job.unexpected_error", job_id=job.job_id)
            outcome = ApplyOutcome(
                status=ApplicationStatus.FAILED,
                detail=f"{type(exc).__name__}: {str(exc)[:200]}",
                screenshot_path=shot,
            )

        # NOTE: per-job timings are recorded once inside ApplyEngine.apply();
        # a second totals-only row here doubled every applied job in the report.
        await self._record(
            job,
            profile,
            outcome,
            platform.platform_name,
            rank_score=rank_score,
            count_metrics=count_metrics,
        )
        return outcome

    def _accounted_jobs(self, platform_name: str) -> int:
        """Queue entries already booked as `considered` or `filtered_out`."""
        bucket = self.stats.per_platform.get(platform_name.lower(), {})
        return bucket.get("considered", 0) + bucket.get("filtered_out", 0)

    def _count_unprocessed_queue(
        self,
        profile_name: str,
        platform_name: str,
        queued: int,
        accounted: int,
    ) -> int:
        """Account for queue entries a cap/time budget/abort cut off.

        Those jobs never reach `_process_job`, so they are neither considered
        nor filtered. Counting them as plan-level rejections keeps the run
        identity exact::

            scraped == filtered_out + plan_rejected + considered
        """
        unprocessed = max(0, queued - accounted)
        if unprocessed:
            log.info(
                "profile.queue_truncated",
                profile=profile_name,
                unprocessed=unprocessed,
                platform=platform_name,
            )
            self.stats.bump(
                profile_name,
                "plan_rejected",
                unprocessed,
                platform=platform_name,
            )
        return unprocessed

    async def _record(
        self,
        job: Job,
        profile: JobProfile,
        outcome: ApplyOutcome,
        platform: str,
        rank_score: float | None = None,
        *,
        count_metrics: bool = True,
    ) -> None:
        assert self.repo is not None

        platform_name = getattr(platform, "platform_name", str(platform)).capitalize()
        audit_platform = platform_name.lower()

        if outcome.status == ApplicationStatus.APPLIED:
            self.stats.bump(profile.name, "applied", platform=platform_name)
            # Record applied outcome for audit (DB)
            await self.repo.record_audit(
                run_id=self.run_id,
                job_id=job.job_id,
                platform=audit_platform,
                title=job.title or "",
                company=job.company or "",
                outcome="applied",
                detail=(outcome.detail or "")[:200],
                rank_score=rank_score,
            )
            self.stats.applied_jobs.append(
                {
                    "platform": platform_name,
                    "title": job.title,
                    "company": job.company,
                    "url": job.url,
                    "profile": profile.name,
                    "account": self.account_key,
                    "at": datetime.now(UTC).isoformat(timespec="seconds"),
                    "form_links": getattr(job, "form_links", []),
                    "recruiter_emails": getattr(job, "recruiter_emails", []),
                }
            )
            self.consecutive_failures = 0
            self.platform_consecutive_failures = 0
            self.platform_dialog_open_streak = 0
        elif outcome.status == ApplicationStatus.FAILED:
            self.stats.bump(profile.name, "failed", platform=platform_name)
            if _is_infra_failure(outcome.detail):
                # Local network/DNS outage, not the site pushing back (run
                # 486: getaddrinfo outage marked 5 jobs failed and fed the
                # anti-ban streak). Counted, never streaked.
                log.warning("job.infra_failure_skipped_streak", job_id=job.job_id,
                            detail=(outcome.detail or "")[:120])
            else:
                self.consecutive_failures += 1
                self.platform_consecutive_failures += 1
                if (outcome.detail or "").startswith("Apply dialog never opened"):
                    # Session-level dead-click streak: each one makes the
                    # whole platform session more suspect.
                    self.platform_dialog_open_streak += 1
                else:
                    self.platform_dialog_open_streak = 0
            self.stats.errors.append(f"[{platform_name}] {job.title[:40]}: {outcome.detail[:120]}")
            # Record failed outcome for audit (DB)
            await self.repo.record_audit(
                run_id=self.run_id,
                job_id=job.job_id,
                platform=audit_platform,
                title=job.title or "",
                company=job.company or "",
                outcome="failed",
                filter_reason=outcome.reason.value if outcome.reason else "",
                detail=(outcome.detail or "")[:200],
                rank_score=rank_score,
            )
        elif outcome.status == ApplicationStatus.EXTERNAL or outcome.reason == SkipReason.EXTERNAL_APPLY:
            self.stats.bump(profile.name, "external", platform=platform_name)
            self.consecutive_failures = 0
            self.platform_consecutive_failures = 0
            self.platform_dialog_open_streak = 0
            # Record external outcome for audit (DB)
            await self.repo.record_audit(
                run_id=self.run_id,
                job_id=job.job_id,
                platform=audit_platform,
                title=job.title or "",
                company=job.company or "",
                outcome="external",
                filter_reason="external_apply",
                detail=(outcome.detail or "")[:200],
                rank_score=rank_score,
            )
            self.stats.external_jobs.append(
                {
                    "platform": platform_name,
                    "title": job.title,
                    "company": job.company,
                    "url": job.url,
                    "profile": profile.name,
                    "form_links": getattr(job, "form_links", []),
                    "recruiter_emails": getattr(job, "recruiter_emails", []),
                }
            )
            # Universal Sidekick handoff: ANY platform's external link is
            # enqueued for Sidekick (contract v1) — but ONLY as a resolved
            # employer ATS URL. Raw listing links are rejected downstream,
            # so they are skipped here with a visible log, never enqueued.
            # Fire-and-forget; the outbox + flush phase own delivery.
            # Skipped entirely in dry-run.
            if self.policy.may_mutate and getattr(self.config, "sidekick_integration", None) \
                    and self.config.sidekick_integration.enabled:
                task = asyncio.create_task(
                    self._enqueue_sidekick(job, profile, platform_name,
                                           external_url=outcome.external_url)
                )
                self._background_tasks.add(task)
                task.add_done_callback(self._background_tasks.discard)
        elif outcome.status == ApplicationStatus.ALREADY_APPLIED:
            self.stats.bump(profile.name, "already_applied", platform=platform_name)
            self.consecutive_failures = 0
            self.platform_consecutive_failures = 0
            self.platform_dialog_open_streak = 0
            await self.repo.record_audit(
                run_id=self.run_id,
                job_id=job.job_id,
                platform=audit_platform,
                title=job.title or "",
                company=job.company or "",
                outcome="skipped",
                filter_reason=(outcome.reason.value if outcome.reason else "already_applied"),
                detail=(outcome.detail or "")[:200],
                rank_score=rank_score,
            )
        elif outcome.status == ApplicationStatus.NEEDS_REVIEW:
            self.stats.bump(profile.name, "needs_review", platform=platform_name)
            self.consecutive_failures = 0
            self.platform_consecutive_failures = 0
            self.platform_dialog_open_streak = 0
            _questions = "; ".join(
                (q.get("text", "") if isinstance(q, dict) else getattr(q, "text", str(q)))
                for q in (outcome.unanswered_questions or [])
            )
            await self.repo.record_audit(
                run_id=self.run_id,
                job_id=job.job_id,
                platform=audit_platform,
                title=job.title or "",
                company=job.company or "",
                outcome="needs_review",
                filter_reason="unanswered_question",
                detail=_questions[:400] or (outcome.detail or "")[:200],
                rank_score=rank_score,
            )
            if not outcome.unanswered_questions:
                # A review with no captured questions teaches the KB nothing
                # (run 424: Guenstiger.de left zero question rows). Loud so the
                # producing platform gets its unanswered list fixed.
                log.warning(
                    "answer_learn.empty_review",
                    job_id=job.job_id,
                    title=job.title[:70],
                    detail=(outcome.detail or "")[:150],
                )
        else:
            # Post-fetch skips (stale cards, company cap, repost collapse,
            # detail-stage filter fails): bucketed by platform so no outcome
            # is ever invisible in per-platform stats (run 362 gap).
            #
            # The job was already booked as `considered` before it entered the
            # apply engine, so MOVE the bucket instead of adding a second one.
            # Adding both made the run identity overshoot by one per
            # detail-stage reject (run 592: naukri 164 accounted vs 162
            # scraped, exactly the 2 `filter_experience` skips). Retry passes
            # (`count_metrics=False`) never booked either bucket, so they must
            # not bump one here.
            if count_metrics:
                self.stats.bump(profile.name, "considered", -1, platform=platform_name)
                self.stats.bump(profile.name, "filtered_out", platform=platform_name)
            await self.repo.record_audit(
                run_id=self.run_id,
                job_id=job.job_id,
                platform=audit_platform,
                title=job.title or "",
                company=job.company or "",
                outcome="skipped",
                filter_reason=outcome.reason.value if outcome.reason else "filtered_out",
                detail=(outcome.detail or "")[:200],
                rank_score=rank_score,
            )

        try:
            await self.repo.record_outcome(
                job,
                profile.name,
                self.run_id,
                outcome,
                account=self.account_key,
                platform=getattr(platform, "platform_name", str(platform)),
                rank_score=rank_score,
            )
            self._persistence_failures = 0
        except Exception as exc:
            log.warning("repo.record_outcome_failed", error=str(exc), job_id=job.job_id)
            self._persistence_failures += 1
            if self._persistence_failures >= 5:
                raise StopRun(
                    f"persistence unavailable ({self._persistence_failures} consecutive "
                    "record failures) — stopping blind run to protect dedupe state"
                ) from exc

        for question in outcome.unanswered_questions or []:
            if isinstance(question, dict):
                q_text = question.get("text", "")
                q_kind = question.get("kind", "unknown")
                q_opts = question.get("options", [])
            else:
                q_text = getattr(question, "text", str(question))
                raw_kind = getattr(question, "kind", "unknown")
                q_kind = raw_kind.value if hasattr(raw_kind, "value") else str(raw_kind)
                q_opts = getattr(question, "options", [])
            await self.repo.queue_question_for_review(
                profile=profile.name,
                question=q_text,
                kind=str(q_kind),
                options=q_opts,
                job_id=job.job_id,
                screenshot_path=outcome.screenshot_path,
            )

        task = asyncio.create_task(self._dispatch_recruiter_emails(job, profile, outcome))
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

        try:
            await self.repo.log_event(
                self.run_id,
                f"apply.{outcome.status.value}",
                level="error" if outcome.status == ApplicationStatus.FAILED else "info",
                job_id=job.job_id,
                profile=profile.name,
                payload={
                    "account": self.account_key,
                    "title": job.title,
                    "company": job.company,
                    "reason": outcome.reason.value if outcome.reason else None,
                    "detail": (outcome.detail or "")[:500],
                    "questions_answered": outcome.questions_answered,
                },
            )
        except Exception as exc:
            log.warning("repo.log_event_failed", error=str(exc), job_id=job.job_id)

    async def _enqueue_sidekick(self, job: Job, profile: JobProfile, platform_name: str,
                                  external_url: str | None = None) -> None:
        """Enqueues one external job into the Sidekick outbox (contract v1).

        Resolved-URL-only: the target is outcome.external_url first, job.url
        second, and raw job-board listing links are skipped (Sidekick rejects
        them). Enqueue-only: delivery is owned by the flush phase /
        dispatcher, so a down Sidekick never fails the run. Idempotent.
        """
        try:
            target_url = resolve_dispatch_url(external_url, getattr(job, "url", "") or "")
            # No form_links fallback: a Google/Typeform link is a screening
            # form, not a company ATS job — Sidekick would 422-dead-letter it.
            if not target_url:
                log.info("sidekick.skipped_unresolved", job_id=job.job_id,
                         platform=platform_name)
                return
            created = await self.repo.enqueue_external_job(
                job_id=job.job_id,
                url=target_url,
                company=job.company or "",
                title=job.title or "",
                platform=(platform_name or "").lower(),
                profile=profile.name,
                account=self.account_key,
                metadata={
                    "posted_days_ago": job.posted_days_ago,
                    "location": job.location or "",
                    "source_keyword": job.source_keyword or "",
                },
            )
            if created:
                self._sidekick_queued += 1
                log.info("sidekick.enqueued", job_id=job.job_id, platform=platform_name)
        except Exception as exc:
            log.warning("sidekick.enqueue_failed", job_id=job.job_id, error=str(exc)[:200])

    def _sidekick_dispatcher(self) -> Any | None:
        from .external_dispatcher import ExternalJobDispatcher

        cfg = getattr(self.config, "sidekick_integration", None)
        if cfg is None or not cfg.enabled:
            return None
        return ExternalJobDispatcher(
            repo=self.repo,
            api_url=cfg.api_url,
            request_timeout_s=cfg.request_timeout_s,
        )

    async def _flush_sidekick(self) -> dict[str, int]:
        """Delivers due outbox rows to Sidekick. Returns {dispatched, failed}."""
        dispatcher = self._sidekick_dispatcher()
        if dispatcher is None or self.repo is None:
            return {"dispatched": 0, "failed": 0}
        try:
            result = await dispatcher.flush_pending(limit=50)
        except Exception as exc:
            log.warning("sidekick.flush_failed", error=str(exc)[:200])
            return {"dispatched": 0, "failed": 0}
        if result["dispatched"]:
            self.stats.forwarded += result["dispatched"]
        if result["failed"]:
            # Dead or still-retrying rows must surface in Telegram, or a down
            # Sidekick fails silently run after run.
            self.stats.errors.append(
                f"sidekick: {result['failed']} outbox rows undispatched — see external_dispatch_queue"
            )
        return result

    async def _dispatch_recruiter_emails(self, job: Job, profile: JobProfile, outcome: ApplyOutcome) -> None:
        """Dispatches Gemini-tailored cold emails to HR emails extracted from job descriptions."""
        # Outreach is intentionally disabled during Naukri stabilization. When
        # enabled later, it is limited to positively confirmed applications and
        # still inherits the immutable global side-effect policy.
        if (
            not self.settings.matched_outreach_enabled
            or not self.policy.may_mutate
            or outcome.status != ApplicationStatus.APPLIED
        ):
            return

        recruiter_emails = getattr(job, "recruiter_emails", [])
        if not recruiter_emails:
            return

        gmail_user = os.getenv("GMAIL_USER", "").strip()
        gmail_pass = os.getenv("GMAIL_APP_PASSWORD", os.getenv("GMAIL_APP_PASS", "")).strip()
        gemini_key = os.getenv("GEMINI_API_KEY", "").strip()

        if not gmail_user or not gmail_pass:
            return

        mailer = ColdEmailer(sender_email=gmail_user, app_password=gmail_pass, gemini_api_key=gemini_key)

        # Dynamically route the correct PDF based on profile and role
        resume_path = None
        if profile and getattr(profile, "resume_file", None):
            cand = PROJECT_ROOT / profile.resume_file
            if cand.exists():
                resume_path = cand

        if not resume_path:
            configured = self.config.resume_for(self.account_key)
            if configured:
                cand = PROJECT_ROOT / configured
                if cand.exists():
                    resume_path = cand
        if not resume_path:
            resume_dir = PROJECT_ROOT / "resumes"
            candidates = sorted(resume_dir.glob("*.pdf"))
            if candidates:
                log.warning("cold_email.resume_unconfigured", using=candidates[0].name)
                resume_path = candidates[0]

        if not resume_path or not resume_path.exists():
            log.error("cold_email.resume_missing", path=str(resume_path or ""))
            return

        role_name = job.title or profile.name

        for target_email in recruiter_emails:
            clean_email = target_email.strip().lower()
            # Send-time guard (defense in depth — extractors differ per
            # platform): compliance/accommodation/no-reply boxes are never
            # recruiters. 2026-10-12: a pitch went to Aon's
            # reasonable-accommodation inbox.
            if clean_email.startswith(NON_HIRING_EMAIL_PREFIXES):
                log.info("cold_email.non_hiring_inbox_skipped", to=clean_email,
                         job_id=job.job_id)
                continue
            if await self.repo.has_emailed(clean_email):
                continue

            self.policy.require_mutation("matched_outreach.send_email")
            success = await mailer.send_application_async(
                target_email=clean_email,
                role_name=role_name,
                resume_path=resume_path,
                job_description=job.description or "",
                company_name=job.company or "",
            )
            if success:
                await self.repo.record_contacted_recruiter(clean_email, role_name, job.description or "", job.url or "")
                log.info("naukri.cold_email_sent", to=clean_email, job_id=job.job_id, role=role_name)

    # ---------------------------------------------------------------- notify
    async def _notify(self, status: RunStatus, error: str | None) -> None:
        notifications = self.config.notifications
        is_error = status == RunStatus.FAILED or (self.stats.failed > 0 and status == RunStatus.PARTIAL)
        if is_error and not notifications.notify_on_failure:
            return
        if not is_error and not notifications.notify_on_success:
            return

        body = format_run_summary(
            self.stats,
            duration_s=self.elapsed_s,
            run_id=self.run_id,
            error=error,
            dry_run=self.dry_run,
        )
        mode_str = " [DRY-RUN]" if self.dry_run else ""
        title = (
            f"Naukri agent [{self.account_key}]{mode_str} {status.value} — "
            f"{self.stats.applied} applied"
        )
        t_notif_0 = time.perf_counter()
        await self.notifier.send(title, body, is_error=is_error, level=status.value)
        self.metrics.telegram_s += time.perf_counter() - t_notif_0
