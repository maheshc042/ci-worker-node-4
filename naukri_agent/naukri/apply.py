"""
Easy Apply engine.
Production-Optimized: High-throughput, fail-fast execution.
"""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Callable
from typing import Any

from playwright.async_api import Page
from playwright.async_api import TimeoutError as PWTimeoutError

from ..browser.artifacts import ArtifactStore
from ..browser.resilience import (
    dismiss_overlays,
    first_visible,
    human_pause,
    retry_async,
    safe_text,
)
from ..core.answers import AnswerEngine
from ..core.models import (
    NON_HIRING_EMAIL_PREFIXES,
    ApplicationStatus,
    ApplyOutcome,
    FilterDecision,
    Job,
    SkipReason,
)
from ..core.run_policy import RunPolicy, SideEffectBlocked
from ..core.runtime_metrics import JobTiming, RuntimeMetrics
from ..logging_setup import get_logger
from . import selectors as S
from .chatbot import ChatbotHandler
from .parser import extract_jd_experience

log = get_logger(__name__)


class ApplyEngine:
    # Status-banner phrases Naukri renders for dead postings. Kept short and
    # banner-only (top ~900 chars of body text) so JD description copy that
    # happens to discuss filled/expired roles can never misclassify a live
    # page. "already applied" is deliberately absent — its own detector at
    # S.JD_ALREADY_APPLIED has first claim on that phrasing.
    _EXPIRED_MARKERS = (
        "this job has expired",
        "job has expired",
        "job expired",
        "no longer accepting applications",
        "is no longer available",
        "posting is closed",
        "position is closed",
        "applications closed",
    )

    # A real Naukri JD page always keeps one of these shapes in its path. A
    # `job-listings-{id}` URL whose posting is expired/deleted gets redirected
    # by Naukri to a search-listing page instead (`...-jobs-in-<city>`), with
    # only nav-bar buttons rendered (run 655: reco-281026923657 classified
    # against `ai-engineer-jobs-in-hyderabad-secunderabad?expJD=true`).
    _JD_URL_RE = re.compile(r"/(?:job-listings-\d+|job-details)", re.IGNORECASE)
    # Search-result listing shape: "<keyword>-jobs-in-<location>".
    _SEARCH_LISTING_RE = re.compile(r"/[^/]+-jobs-in-[^/?#]+", re.IGNORECASE)

    def __init__(
        self,
        page: Page,
        answers: AnswerEngine,
        artifacts: ArtifactStore,
        *,
        policy: RunPolicy,
        max_questions: int = 15,
        nav_timeout_ms: int = 20_000,
        attempts: int = 1,
        metrics: RuntimeMetrics | None = None,
    ) -> None:
        self.page = page
        self.answers = answers
        self.artifacts = artifacts
        self.policy = policy
        self.max_questions = max_questions
        self.nav_timeout_ms = nav_timeout_ms
        self.attempts = attempts
        self.metrics = metrics
        self._popup_opened = False
        self._last_popup_url: str | None = None
        self._popup_tasks: set[asyncio.Task] = set()
        self.page.on("popup", self._on_popup)

    def set_answers(self, answers: AnswerEngine) -> None:
        self.answers = answers

    def close(self) -> None:
        try:
            self.page.remove_listener("popup", self._on_popup)
        except Exception:
            pass

    def _on_popup(self, popup: Page) -> None:
        self._popup_opened = True
        task = asyncio.create_task(self._close_popup(popup))
        self._popup_tasks.add(task)
        task.add_done_callback(self._popup_tasks.discard)

    async def _close_popup(self, popup: Page) -> None:
        try:
            # Stash first: the URL is the employer's actual ATS destination,
            # which the Sidekick handoff requires (raw naukri.com listing
            # links are rejected downstream).
            if popup.url and popup.url.lower().startswith("http"):
                self._last_popup_url = popup.url
        except Exception:
            pass
        try:
            await popup.close()
        except Exception:
            pass

    @staticmethod
    def _is_company_url(url: Any) -> str | None:
        """Normalized employer link, or None for listing/blank URLs."""
        if not isinstance(url, str):
            return None
        clean = url.strip()
        if not (clean.lower().startswith("http://") or clean.lower().startswith("https://")):
            return None
        if "naukri.com" in clean.lower():
            return None
        return clean

    async def _company_site_url(self) -> str | None:
        """Resolved employer ATS link behind 'Apply on company site'.

        Anchor variant carries the href directly; the button variant only
        link-outs, so clicking it submits nothing — capture where it leads
        (popup, else same-tab URL) and return it. Never raises.
        """
        for sel in ("a#company-site-button", "a:text-is('Apply on company site')"):
            try:
                anchor = self.page.locator(sel).first
                if await anchor.count() > 0:
                    found = self._is_company_url(await anchor.get_attribute("href"))
                    if found:
                        return found
            except Exception:
                continue
        try:
            btn = await first_visible(
                self.page, ["button#company-site-button", *S.JD_COMPANY_SITE_BUTTON],
                timeout_ms=2_000,
            )
        except Exception:
            btn = None
        if btn is None:
            return None
        try:
            async with self.page.expect_popup(timeout=3_000) as pop_info:
                await btn.click(timeout=3_000)
            try:
                popup = await pop_info.value
            except Exception:
                popup = None
            if popup is not None:
                found = self._is_company_url(popup.url)
                try:
                    await popup.close()
                except Exception:
                    pass
                if found:
                    return found
        except Exception:
            pass
        try:
            return self._is_company_url(self.page.url)
        except Exception:
            return None

    async def _open_job(self, job: Job) -> None:
        await self.page.goto(job.url, wait_until="domcontentloaded", timeout=self.nav_timeout_ms)
        await dismiss_overlays(self.page)
        await human_pause(200, 500)

    async def _state(self) -> str:
        # Check if the page has already redirected to an external employer ATS or aggregator
        if self._is_company_url(self.page.url):
            return "external"

        # Redirected-expiry fast path: a listing URL means no apply machinery
        # will ever render, and answering "unknown" burns three SLA probes on
        # nav-bar buttons before failing. Classify immediately as stale.
        # Re-checked in the fallback below in case the redirect lands after
        # goto resolves domcontentloaded.
        if self._search_listing_redirect():
            return "stale"

        if await first_visible(self.page, S.JD_ALREADY_APPLIED, timeout_ms=3_000):
            return "already_applied"

        easy_by_id = await first_visible(self.page, ["button#apply-button"], timeout_ms=4_000)
        if easy_by_id is not None:
            return "easy_apply"

        external_by_id = await first_visible(self.page, ["button#company-site-button"], timeout_ms=1_000)
        if external_by_id is not None:
            return "external"

        if await first_visible(self.page, S.JD_COMPANY_SITE_BUTTON, timeout_ms=1_000):
            return "external"
        if await first_visible(self.page, S.JD_APPLY_BUTTON, timeout_ms=2_000):
            return "easy_apply"

        # Walk-in pages carry no apply machinery at all (run 498: classified
        # as FAILED instead of skipped). Detect explicitly so they record as
        # clean skips under the skip_walkin policy, never failures.
        if await self._is_walkin_page():
            return "walkin"

        # Dead postings render no apply machinery and prose-declare their own
        # expiry (runs 612-619: the same handful of expired listings failed
        # classification every run and rode the 3-strike backoff forever).
        # Detect expiry before calling the page unresolvable.
        if await self._is_expired_posting():
            return "stale"

        # Anti-bot / challenge gate (reCAPTCHA, Turnstile, "let us know you're human").
        # Fast exit before calling the page unresolvable.
        if await self._is_challenge_wall():
            return "challenge"

        # Fallback re-check (see comment at the top of _state): the page may
        # have landed on a search-listing URL only after the probes above
        # drove it there or Playwright finished following the redirect.
        if self._search_listing_redirect():
            return "stale"

        return "unknown"

    def _search_listing_redirect(self) -> bool:
        """True when the page URL is a Naukri search-listing URL, not a JD.

        Strict shape match: candidate must contain a `<kw>-jobs-in-<loc>`
        listing path AND none of the JD shapes. Every other URL shape keeps
        its current classification (unknown -> fail under SLA) so a brittle
        match can never silently rewrite a live posting's verdict.
        """
        try:
            url = self.page.url
        except Exception:
            return False
        if not isinstance(url, str) or not url:
            return False
        if self._JD_URL_RE.search(url):
            return False
        return self._SEARCH_LISTING_RE.search(url) is not None

    async def _is_expired_posting(self) -> bool:
        """True when the page itself says the posting is dead.

        Conservative: only short status-banner phrases in the top slice of
        the rendered page (apply area / header band). Full JD bodies are
        NOT scanned, because recruiters sometimes paste expiry prose inside
        a description while the apply button still works.
        """
        try:
            text = ((await self.page.inner_text("body", timeout=1_500)) or "").lower()
        except Exception:
            return False
        if not text:
            return False
        banner = " ".join(text[:900].split())
        return any(marker in banner for marker in self._EXPIRED_MARKERS)

    async def _is_challenge_wall(self) -> bool:
        """True when Naukri presents an anti-bot challenge (reCAPTCHA, Turnstile, or human verification gate)."""
        try:
            challenge_selectors = [
                "iframe[src*='recaptcha']",
                "iframe[title*='reCAPTCHA' i]",
                "iframe[title*='recaptcha' i]",
                "div.g-recaptcha",
                "div#captcha",
                "iframe[src*='challenges.cloudflare.com']",
                "text=/let us know you(?:’|')re human/i",
                "text=/verify you are human/i",
                "text=/unusual activity/i",
                "text=/are you a robot/i",
            ]
            hit = await first_visible(self.page, challenge_selectors, timeout_ms=2_000)
            return hit is not None
        except Exception:
            return False

    async def _visible_action_labels(self, limit: int = 6) -> list[str]:
        """Visible button/link labels on the page (diagnostics only).

        Run 589 failed one job with a bare "Apply button not resolvable within
        SLA". The artefact HTML is kept, but alert triage should not require
        fetching it: recording what the page actually rendered (plus the URL)
        makes a classification miss explainable at a glance. Never raises.
        """
        out: list[str] = []
        try:
            loc = self.page.locator("button:visible, a:visible")
            count = min(await loc.count(), 80)
        except Exception:
            return out
        seen: set[str] = set()
        for i in range(count):
            try:
                text = ((await loc.nth(i).inner_text(timeout=300)) or "").strip()
            except Exception:
                continue
            if not text or len(text) > 60:
                continue
            key = text.lower()
            if key in seen:
                continue
            seen.add(key)
            out.append(text)
            if len(out) >= limit:
                break
        return out

    async def _is_walkin_page(self) -> bool:
        """True when the loaded job page is a walk-in posting.

        Conservative: requires a walk-in marker PLUS venue/interview-day
        evidence, so ordinary postings mentioning "walk in" in prose never
        match. Never raises.
        """
        try:
            title = ((await self.page.title()) or "").lower()
            if "walk-in" in title or "walkin" in title:
                return True
            body_text = ""
            try:
                body_text = ((await self.page.locator("body").first.inner_text()) or "").lower()
            except Exception:
                body_text = ""
            if ("walk-in interview" in body_text or "walk in interview" in body_text
                    or "walk-in drive" in body_text):
                if any(k in body_text for k in ("venue", "reporting time", "reporting date",
                                                "interview date", "interview venue", "f2f",
                                                "face to face", "bring along", "carry your resume")):
                    return True
        except Exception:
            pass
        return False

    async def enrich(self, job: Job) -> bool:
        description_node = await first_visible(self.page, [", ".join(S.JD_DESCRIPTION)], timeout_ms=12_000)
        description = (await description_node.inner_text(timeout=1500)).strip() if description_node is not None else ""
        if description:
            job.description = description[:12_000]
            # JD statements outrank card numbers: a card saying "2-4 Yrs"
            # whose JD demands "6-8 years" is a guaranteed recruiter reject.
            # Overwrite only on a stated band (elsewhere keep card numbers);
            # a JD statement is recruiter-written, so it reads as trusted,
            # not imputed. The detail-stage filter re-gates on these.
            jd_min, jd_max = extract_jd_experience(description)
            if jd_min is not None or jd_max is not None:
                job.min_experience, job.max_experience = jd_min, jd_max
                job.experience_imputed = False
                log.info("job.jd_experience", job_id=job.job_id,
                         min_exp=jd_min, max_exp=jd_max,
                         title=job.title[:60])
            form_links = re.findall(
                r"(https?://(?:forms\.gle|docs\.google\.com/forms|forms\.office\.com|typeform\.com)[^\s\"'>]+)",
                description,
            )
            if form_links:
                job.form_links = list(dict.fromkeys(form_links))
                log.info("job.form_links_found", job_id=job.job_id, count=len(job.form_links))

            # Extract Recruiter Emails (shared non-hiring exclusion list:
            # compliance/accommodation/no-reply boxes are never recruiters).
            raw_emails = re.findall(r"([a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+)", description)
            if raw_emails:
                valid_emails = [
                    e.lower().strip(".")
                    for e in raw_emails
                    if not e.lower().startswith(NON_HIRING_EMAIL_PREFIXES)
                    and not e.lower().endswith(("naukri.com", "naukrigulf.com", "example.com", "yopmail.com"))
                ]
                if valid_emails:
                    job.recruiter_emails = list(dict.fromkeys(valid_emails))
                    log.info("job.recruiter_emails_found", job_id=job.job_id, count=len(job.recruiter_emails))
        return bool(description.strip())

    async def apply(self, job: Job, profile: str, pre_submit_check: Callable[[Job], FilterDecision] | None = None) -> ApplyOutcome:
        t_job_start = time.perf_counter()
        jt = JobTiming(job_id=job.job_id, title=job.title)
        self._popup_opened = False
        self._last_popup_url = None
        attempt_used = 0

        async def navigate_and_classify() -> str:
            nonlocal attempt_used
            attempt_used += 1

            t_goto_0 = time.perf_counter()
            await self._open_job(job)
            jt.goto_s += time.perf_counter() - t_goto_0

            t_ready_0 = time.perf_counter()
            state = await self._state()
            if state in {"easy_apply", "external"}:
                description_loaded = await self.enrich(job)
                if pre_submit_check is not None and not description_loaded:
                    raise PWTimeoutError("Naukri job description did not load before the pre-submit check")
            jt.readiness_s += time.perf_counter() - t_ready_0

            if state == "challenge":
                log.warning("naukri.apply.challenge_detected", job_id=job.job_id, url=(self.page.url or "")[:120])
                return "challenge"

            if state == "unknown":
                # Job-title walk-in marker (run 526: "Walk-in || Python
                # Software Developer" failed classification — the TAB title
                # lacked the marker even though the posting title carries
                # it). A walk-in marker in the job title itself is
                # unambiguous (no prose-confusion risk), so trust it here.
                job_title_low = (job.title or "").lower()
                if "walk-in" in job_title_low or "walkin" in job_title_low:
                    log.info("naukri.apply.walkin_by_title", job_id=job.job_id,
                             title=job.title[:70])
                    return "walkin"
                labels = await self._visible_action_labels()
                try:
                    url = (self.page.url or "")[:120]
                except Exception:
                    url = ""
                log.warning("naukri.apply.classification_unknown", job_id=job.job_id,
                            title=job.title[:70], url=url, buttons=labels)
                detail = "Apply button not resolvable within SLA"
                if labels:
                    detail += f" | buttons={labels}"
                if url:
                    detail += f" | url={url}"
                raise PWTimeoutError(detail)
            return state

        try:
            state = await retry_async(
                navigate_and_classify,
                attempts=self.attempts,
                label=f"open-job:{job.job_id}",
                on_retry=lambda attempt, exc: self.artifacts.capture_failure(self.page, f"open-retry{attempt}", profile, job.job_id),
            )
        except Exception as exc:
            shot = await self.artifacts.capture_failure(self.page, "open-failed", profile, job.job_id)
            jt.total_s = time.perf_counter() - t_job_start
            if self.metrics:
                self.metrics.job_timings.append(jt)
            return ApplyOutcome(status=ApplicationStatus.FAILED, detail=f"Page classification failed: {str(exc)[:300]}", screenshot_path=shot, attempts=attempt_used)

        if state == "already_applied":
            jt.total_s = time.perf_counter() - t_job_start
            if self.metrics:
                self.metrics.job_timings.append(jt)
            return ApplyOutcome(status=ApplicationStatus.ALREADY_APPLIED, reason=SkipReason.ALREADY_APPLIED, detail="Naukri reports this application already exists", attempts=attempt_used)

        if state == "walkin":
            jt.total_s = time.perf_counter() - t_job_start
            if self.metrics:
                self.metrics.job_timings.append(jt)
            log.info("naukri.apply.walkin_skipped", job_id=job.job_id, title=job.title[:60])
            return ApplyOutcome(status=ApplicationStatus.SKIPPED, reason=SkipReason.WALKIN, detail="Walk-in posting: no online apply path under skip_walkin policy", attempts=attempt_used)

        if state == "stale":
            jt.total_s = time.perf_counter() - t_job_start
            if self.metrics:
                self.metrics.job_timings.append(jt)
            log.info("naukri.apply.stale_skipped", job_id=job.job_id, title=job.title[:60])
            return ApplyOutcome(
                status=ApplicationStatus.SKIPPED,
                reason=SkipReason.STALE_JOB,
                detail="Expired posting detected at classification (no apply machinery on page)",
                attempts=attempt_used,
            )

        if state == "challenge":
            shot = await self.artifacts.capture_failure(self.page, "challenge-wall", profile, job.job_id)
            jt.total_s = time.perf_counter() - t_job_start
            if self.metrics:
                self.metrics.job_timings.append(jt)
            log.warning("naukri.apply.challenge_paused", job_id=job.job_id, title=job.title[:60])
            return ApplyOutcome(
                status=ApplicationStatus.FAILED,
                reason=SkipReason.CLOUDFLARE_CHALLENGE,
                detail="Naukri anti-bot verification gate (reCAPTCHA / human check) active on job page",
                screenshot_path=shot,
                attempts=attempt_used,
            )

        if pre_submit_check is not None:
            decision = pre_submit_check(job)
            if not decision.passed:
                jt.total_s = time.perf_counter() - t_job_start
                if self.metrics:
                    self.metrics.job_timings.append(jt)
                return ApplyOutcome(status=ApplicationStatus.SKIPPED, reason=decision.reason or SkipReason.FILTER_DESCRIPTION, detail=decision.detail, attempts=attempt_used)

        if state == "external":
            jt.total_s = time.perf_counter() - t_job_start
            if self.metrics:
                self.metrics.job_timings.append(jt)
            ats_url = await self._company_site_url()
            log.info("naukri.apply.external_resolved", job_id=job.job_id,
                     resolved=bool(ats_url))
            return ApplyOutcome(status=ApplicationStatus.EXTERNAL, reason=SkipReason.EXTERNAL_APPLY, detail="apply-on-company-site only", attempts=attempt_used, external_url=ats_url)

        if not self.policy.may_mutate:
            jt.total_s = time.perf_counter() - t_job_start
            if self.metrics:
                self.metrics.job_timings.append(jt)
            return ApplyOutcome(
                status=ApplicationStatus.SKIPPED,
                reason=SkipReason.DRY_RUN,
                detail="submission blocked by run policy",
                attempts=attempt_used,
            )

        outcome = await self._submit(job, profile, attempt_used, jt)
        jt.total_s = time.perf_counter() - t_job_start
        if self.metrics:
            self.metrics.job_timings.append(jt)
        return outcome

    async def _submit_button_state(self) -> tuple:
        """Snapshot (url, present, enabled, text) of the job Apply button.

        Never raises. Tuple compare after the click tells whether the click
        did anything at all.
        """
        try:
            url = self.page.url or ""
        except Exception:
            url = ""
        try:
            btn = self.page.locator("button#apply-button").first
            if await btn.count() == 0:
                return (url, False, None, None)
            try:
                text = ((await btn.inner_text(timeout=1_500)) or "").strip().lower() or None
            except Exception:
                text = None
            try:
                enabled = await btn.is_enabled()
            except Exception:
                enabled = None
            return (url, True, enabled, text)
        except Exception:
            return (url, False, None, None)

    async def _submit_effect_seen(self, pre: tuple) -> bool:
        """True when the page observably reacted to the Apply click (pure
        observation). A submitted flow always disturbs something — popup,
        navigation, drawer, toast, or the button itself. Never raises."""
        pre_url, pre_present, pre_enabled, pre_text = pre
        try:
            if self._popup_opened:
                return True
            if (self.page.url or "") != (pre_url or ""):
                return True
            if await self._fast_check(S.CHATBOT_DRAWER):
                return True
            if await self._fast_check(S.APPLY_SUCCESS):
                return True
            if await self._fast_check(S.APPLY_ERROR_TOAST):
                return True
            if await self._fast_check(S.JD_ALREADY_APPLIED):
                return True
            post = await self._submit_button_state()
            _, post_present, post_enabled, post_text = post
            if pre_present and not post_present:
                return True
            if pre_enabled is True and post_enabled is False:
                return True
            if pre_text is not None and post_text != pre_text:
                return True
        except Exception:
            pass
        return False

    async def _fast_check(self, selectors: list[str]) -> bool:
        """Fast, non-blocking check to see if any selector is visible right now in 0ms."""
        for selector in selectors:
            try:
                loc = self.page.locator(selector).first
                if await loc.is_visible():
                    return True
            except Exception:
                continue
        return False

    async def _presubmit_button_gone(self) -> bool:
        """True when the pre-submit Apply button is no longer visible.

        Generic APPLY_SUCCESS tails also match a PRE-SUBMIT disabled
        "Applied" button, which the span-based JD_ALREADY_APPLIED misses.
        A genuine submit removes or transforms the button, so its continued
        presence means an unordered success hit is untrustworthy — the
        caller falls through to the ordered verify flow (title/URL/reload),
        which still catches real success. Never loses an apply, only a
        detour. Unknown state (exception) reads as present: fail closed.
        """
        try:
            return await first_visible(self.page, S.JD_APPLY_BUTTON, timeout_ms=800) is None
        except Exception:
            return False

    async def _is_quota_expired(self) -> bool:
        """True when Naukri rejects submission due to daily apply quota exhaustion."""
        if await self._fast_check(S.APPLY_QUOTA_EXPIRED):
            return True
        try:
            from urllib.parse import unquote

            cur_url = unquote(str(getattr(self.page, "url", "") or ""))
            low = cur_url.lower()
            if "/myapply/saveapply" in low and "multiapplyresp=" in low and ":403009" in low:
                return True
        except Exception:
            pass
        return False

    async def _wait_for_post_apply_event(self) -> str:
        extended_success = S.APPLY_SUCCESS
        for _ in range(100):  # ~15s resilient SLA poll for enterprise network latency
            if self._popup_opened:
                return "popup"
            if await self._is_quota_expired():
                return "quota_expired"
            try:
                title = await self.page.title()
                if "Apply Confirmation" in title or "/apply/confirmation" in self.page.url:
                    return "success"
            except Exception:
                pass
            if await self._fast_check(S.CHATBOT_DRAWER):
                return "chatbot"
            if await self._fast_check(S.APPLY_ERROR_TOAST):
                return "toast"
            if await self._fast_check(S.JD_ALREADY_APPLIED):
                return "already_applied"
            if await self._fast_check(extended_success):
                return "success"
            await asyncio.sleep(0.15)
        return "timeout"

    async def _submit(self, job: Job, profile: str, attempts: int, jt: JobTiming) -> ApplyOutcome:
        t_btn_0 = time.perf_counter()
        apply_btn = await first_visible(self.page, ["button#apply-button", *S.JD_APPLY_BUTTON], timeout_ms=4_000)
        if apply_btn is None:
            # Transient render race (React re-hydration, late overlay): one cheap
            # re-resolve before giving up. Pre-click, so zero double-apply risk.
            await dismiss_overlays(self.page)
            await human_pause(500, 1_000)
            apply_btn = await first_visible(self.page, ["button#apply-button", *S.JD_APPLY_BUTTON], timeout_ms=4_000)
        jt.btn_detect_s += time.perf_counter() - t_btn_0

        if apply_btn is None:
            shot = await self.artifacts.capture_failure(self.page, "apply-btn-gone", profile, job.job_id)
            return ApplyOutcome(status=ApplicationStatus.SKIPPED, reason=SkipReason.STALE_JOB, detail="Apply button vanished (filled/expired between collect and apply)", screenshot_path=shot, attempts=attempts)

        t_click_0 = time.perf_counter()
        pre_click_state = await self._submit_button_state()
        _, _, was_enabled, pre_click_text = pre_click_state
        started_unapplied = was_enabled is True and (pre_click_text or "").strip() == "apply"
        # Pre-click micro-retry: a transient overlay or React re-render can break
        # exactly one click attempt. Retrying here is safe — nothing has been
        # submitted yet. Post-click outcomes below are deliberately never retried.
        click_exc: Exception | None = None
        for click_attempt in (1, 2):
            try:
                # Defense in depth: enforce immediately before the irreversible click,
                # even if a future caller bypasses apply() or policy wiring regresses.
                self.policy.require_mutation("naukri.application.submit")
            
                await asyncio.sleep(1.5)  # Wait for React hydration / event listeners to attach

                # Click the first visible apply button only. Naukri renders TWO
                # button#apply-button nodes (one in #job_header, one in the sticky
                # header) — dispatching clicks to both double-fires the React
                # handler and can tear down the drawer mid-open (run-605
                # no-confirmation dumps all contain exactly 2 button nodes).
                clicked = False
                for btn in await self.page.locator("button#apply-button").all():
                    if await btn.is_visible():
                        try:
                            await btn.scroll_into_view_if_needed(timeout=2_000)
                            try:
                                await btn.click(timeout=3_000, delay=50, force=True)
                            except Exception:
                                # Fallback to pure JS click
                                await btn.evaluate("node => node.click()")
                            clicked = True
                            break  # one dispatch only — never click the sticky twin
                        except Exception:
                            pass

                if not clicked:
                    try:
                        await apply_btn.scroll_into_view_if_needed(timeout=2_000)
                    except Exception:
                        pass
                    try:
                        await apply_btn.click(timeout=3_000, delay=50, force=True)
                    except Exception:
                        await apply_btn.evaluate("node => node.click()")

                click_exc = None
                break
            except SideEffectBlocked as exc:
                jt.click_s += time.perf_counter() - t_click_0
                return ApplyOutcome(
                    status=ApplicationStatus.SKIPPED,
                    reason=SkipReason.DRY_RUN,
                    detail=f"submission blocked by run policy: {str(exc)[:100]}",
                    attempts=attempts,
                )
            except Exception as exc:
                click_exc = exc
                if click_attempt == 1:
                    # One transient failure: clear overlays, re-resolve the button
                    # (the old locator may be detached after a re-render), retry once.
                    await dismiss_overlays(self.page)
                    await human_pause(500, 1_000)
                    fresh_btn = await first_visible(self.page, ["button#apply-button", *S.JD_APPLY_BUTTON], timeout_ms=4_000)
                    if fresh_btn is not None:
                        apply_btn = fresh_btn
                    continue
        if click_exc is not None:
            shot = await self.artifacts.capture_failure(self.page, "apply-click", profile, job.job_id)
            jt.click_s += time.perf_counter() - t_click_0
            return ApplyOutcome(status=ApplicationStatus.FAILED, detail=f"Click failed after 2 attempts: {str(click_exc)[:100]}", screenshot_path=shot, attempts=attempts)

        # Post-click effect check (run 512: 8 clicks with zero page reaction —
        # React swallowed them on detached nodes, then every downstream check
        # confirmed nothing). Re-click ONCE only when the button is provably
        # untouched (same text, still enabled, same URL, no popup/drawer).
        # Double-submit risk is nil: a fired submit always disturbs something.
        await asyncio.sleep(2.5)
        click_had_effect = await self._submit_effect_seen(pre_click_state)
        if not click_had_effect:
            log.info("naukri.apply.no_click_effect_reclicking", job_id=job.job_id)
            try:
                fresh = await first_visible(self.page, ["button#apply-button", *S.JD_APPLY_BUTTON], timeout_ms=4_000)
                if fresh is not None:
                    try:
                        await fresh.click(force=True, timeout=3_000)
                    except Exception:
                        try:
                            await fresh.evaluate("node => node.click()")
                        except Exception:
                            pass
                    await asyncio.sleep(2.5)
                    click_had_effect = await self._submit_effect_seen(pre_click_state)
            except Exception:
                pass
        jt.click_s += time.perf_counter() - t_click_0

        t_qdet_0 = time.perf_counter()
        event_type = await self._wait_for_post_apply_event()
        jt.q_detect_s += time.perf_counter() - t_qdet_0

        if event_type == "quota_expired" or await self._is_quota_expired():
            log.warning("naukri.apply.daily_quota_expired", job_id=job.job_id, url=(self.page.url or "")[:140])
            return ApplyOutcome(
                status=ApplicationStatus.SKIPPED,
                reason=SkipReason.DAILY_CAP,
                detail="Naukri daily apply quota expired — stopping platform for today",
                attempts=attempts,
            )

        if event_type == "popup" or self._popup_opened:
            return ApplyOutcome(status=ApplicationStatus.EXTERNAL, reason=SkipReason.EXTERNAL_APPLY, detail="Third-party tab opened", attempts=attempts, external_url=self._is_company_url(self._last_popup_url))

        if not started_unapplied and (event_type == "already_applied" or await self._fast_check(S.JD_ALREADY_APPLIED)):
            return ApplyOutcome(
                status=ApplicationStatus.ALREADY_APPLIED,
                reason=SkipReason.ALREADY_APPLIED,
                detail="Already applied marker observed on page",
                attempts=attempts,
            )

        # Instant check for genuine URL redirect or ACP modal post-submit.
        cur_title = ""
        try:
            t = self.page.title()
            cur_title = (await t if hasattr(t, "__await__") else str(t)) or ""
        except Exception:
            pass
        cur_url = self.page.url or ""
        has_post_apply_success = (
            event_type in {"success", "already_applied"}
            or "/apply/confirmation" in cur_url
            or "apply confirmation" in cur_title.lower()
            or await self._fast_check(S.APPLY_SUCCESS)
        )

        if has_post_apply_success and await self._presubmit_button_gone():
            verdict = await self._verify_post_submit(job)
            if verdict == "applied" or (verdict == "already_applied" and started_unapplied):
                return ApplyOutcome(
                    status=ApplicationStatus.APPLIED,
                    detail="Naukri submission confirmation observed on verify pass",
                    attempts=attempts,
                    confirmation_type="verify_pass",
                    confirmation_evidence="Success marker observed after job page reload",
                )
            if verdict == "already_applied":
                return ApplyOutcome(
                    status=ApplicationStatus.ALREADY_APPLIED,
                    reason=SkipReason.ALREADY_APPLIED,
                    detail="Already applied marker observed on verify pass",
                    attempts=attempts,
                )

        chatbot = ChatbotHandler(
            self.page,
            self.answers,
            self.policy,
            max_questions=self.max_questions,
            job_id=job.job_id,
            job_location=job.location,
        )
        if event_type == "chatbot" or await self._fast_check(S.CHATBOT_DRAWER):
            t_qans_0 = time.perf_counter()
            result = await chatbot.run()
            jt.q_answer_s += time.perf_counter() - t_qans_0

            outcome = await self._handle_chatbot_result(
                job,
                profile,
                attempts,
                result,
                started_unapplied=started_unapplied,
            )
            if outcome is not None:
                return outcome

            try:
                shot = await self.artifacts.capture_failure(
                    self.page,
                    "chatbot-no-confirmation",
                    profile,
                    job.job_id,
                )
            except (TypeError, AttributeError):
                shot = None
            return ApplyOutcome(
                status=ApplicationStatus.FAILED,
                reason=SkipReason.SUBMISSION_UNCONFIRMED,
                detail="Screening answers sent but no submission confirmation observed",
                screenshot_path=shot,
                questions_answered=result.answered,
                attempts=attempts,
            )

        toast = await safe_text(await first_visible(self.page, S.APPLY_ERROR_TOAST, timeout_ms=1_000))
        if toast:
            shot = await self.artifacts.capture_failure(self.page, "apply-error-toast", profile, job.job_id)
            return ApplyOutcome(status=ApplicationStatus.FAILED, detail=f"Toast error: {toast[:100]}", screenshot_path=shot, attempts=attempts)

        if await first_visible(self.page, S.JD_ALREADY_APPLIED, timeout_ms=1_000) is not None:
            if not started_unapplied:
                return ApplyOutcome(
                    status=ApplicationStatus.ALREADY_APPLIED,
                    reason=SkipReason.ALREADY_APPLIED,
                    detail="Already applied marker observed after submission check",
                    attempts=attempts,
                )
            verdict = await self._verify_post_submit(job)
            if verdict == "applied" or (verdict == "already_applied" and started_unapplied):
                return ApplyOutcome(
                    status=ApplicationStatus.APPLIED,
                    detail="Naukri submission confirmation observed on verify pass",
                    attempts=attempts,
                    confirmation_type="verify_pass",
                    confirmation_evidence="Success marker observed after job page reload",
                )
            if verdict == "already_applied":
                return ApplyOutcome(
                    status=ApplicationStatus.ALREADY_APPLIED,
                    reason=SkipReason.ALREADY_APPLIED,
                    detail="Already applied marker observed on verify pass",
                    attempts=attempts,
                )

        # Dialog-never-opened short-circuit (run 605: 8 jobs x ~80s SLA each
        # before the 5-streak breaker stopped the platform). If BOTH clicks
        # provably had zero page effect (button text/enabled/URL untouched,
        # no popup, no drawer) and no drawer exists now, the submit never
        # fired — the verify-pass reload cannot find anything. Fail fast
        # with a distinctive session-level detail; the orchestrator's
        # dialog-open streak breaker trips on 2 of these instead of 5
        # generic failures. This is a session defect, not a bad job.
        if not click_had_effect and not await self._fast_check(S.CHATBOT_DRAWER):
            shot = await self.artifacts.capture_failure(
                self.page, "dialog-never-opened", profile, job.job_id
            )
            return ApplyOutcome(
                status=ApplicationStatus.FAILED,
                detail="Apply dialog never opened (click had no page effect)",
                screenshot_path=shot,
                attempts=attempts,
            )

        # Late-drawer recovery: the screening chatbot can hydrate AFTER the
        # 15s post-click event poll on slow renders. Answering it now still
        # completes the apply — declaring the submit lost without this check
        # is what manufactured part of the "No success confirmation" backlog.
        # Read-only probe first: no drawer, no extra work.
        if await self._fast_check(S.CHATBOT_DRAWER):
            log.info("naukri.apply.late_drawer_recovery", job_id=job.job_id, title=job.title[:60])
            t_late_0 = time.perf_counter()
            late_chatbot = ChatbotHandler(
                self.page,
                self.answers,
                self.policy,
                max_questions=self.max_questions,
                job_id=job.job_id,
                job_location=job.location,
            )
            late_result = await late_chatbot.run()
            jt.q_answer_s += time.perf_counter() - t_late_0
            late_outcome = await self._handle_chatbot_result(
                job,
                profile,
                attempts,
                late_result,
                started_unapplied=started_unapplied,
            )
            if late_outcome is not None:
                return late_outcome

        if await self._is_quota_expired():
            log.warning("naukri.apply.daily_quota_expired", job_id=job.job_id, url=(self.page.url or "")[:140])
            return ApplyOutcome(
                status=ApplicationStatus.SKIPPED,
                reason=SkipReason.DAILY_CAP,
                detail="Naukri daily apply quota expired — stopping platform for today",
                attempts=attempts,
            )

        # Compulsory verify pass for 1-click apply:
        # One fresh reload + server-rendered marker re-check separates a genuinely
        # lost submit from a genuine application. A reload is a plain GET.
        verdict = await self._verify_post_submit(job)
        if verdict == "applied" or (verdict == "already_applied" and started_unapplied):
            return ApplyOutcome(
                status=ApplicationStatus.APPLIED,
                detail="Naukri submission confirmation observed on verify pass",
                attempts=attempts,
                confirmation_type="verify_pass",
                confirmation_evidence="Success marker observed after job page reload",
            )
        if verdict == "already_applied":
            return ApplyOutcome(
                status=ApplicationStatus.ALREADY_APPLIED,
                reason=SkipReason.ALREADY_APPLIED,
                detail="Already applied marker observed on verify pass",
                attempts=attempts,
            )

        shot = await self.artifacts.capture_failure(self.page, "apply-unconfirmed-reload", profile, job.job_id)
        return ApplyOutcome(
            status=ApplicationStatus.FAILED,
            reason=SkipReason.SUBMISSION_UNCONFIRMED,
            detail="Naukri application state could not be confirmed after reopening the job",
            screenshot_path=shot,
            attempts=attempts,
        )

    async def _handle_chatbot_result(
        self,
        job: Job,
        profile: str,
        attempts: int,
        result,
        *,
        started_unapplied: bool = False,
    ) -> ApplyOutcome | None:
        """Map a finished screening run to an outcome.

        Returns None when answers went in but nothing confirms submission —
        the caller decides the fallback (main branch fails closed with its
        specific message; late-drawer recovery keeps hunting). Never raises.
        """
        if result.unfit:
            unfit_reason = getattr(result, "unfit_reason", None) or SkipReason.FILTER_EXPERIENCE
            log.info("naukri.apply.unfit_skip", job_id=job.job_id,
                     reason=unfit_reason.value, detail=result.unfit[:150])
            detail = result.unfit[:200] if unfit_reason != SkipReason.FILTER_EXPERIENCE else f"Tenure shortfall: {result.unfit[:200]}"
            return ApplyOutcome(status=ApplicationStatus.SKIPPED, reason=unfit_reason, detail=detail, questions_answered=result.answered, attempts=attempts)

        if result.unanswered:
            shot = await self.artifacts.screenshot(self.page, "unanswered", profile, job.job_id)
            detail = "Unanswered screening question"
            if result.error:
                detail += f" (submit also failed: {result.error[:150]})"
            return ApplyOutcome(status=ApplicationStatus.NEEDS_REVIEW, reason=SkipReason.UNANSWERED_QUESTION, detail=detail, screenshot_path=shot, questions_answered=result.answered, unanswered_questions=list(result.unanswered), attempts=attempts)

        if result.error:
            if result.answered > 0:
                log.info("apply.chatbot_error_verifying_reload", job_id=job.job_id, answered=result.answered)
                verdict = await self._verify_post_submit(job)
                if verdict == "applied" or (verdict == "already_applied" and started_unapplied):
                    return ApplyOutcome(
                        status=ApplicationStatus.APPLIED,
                        detail="Naukri submission confirmation observed on verify pass",
                        questions_answered=result.answered,
                        attempts=attempts,
                        confirmation_type="verify_pass",
                        confirmation_evidence="Success marker observed after job page reload",
                    )
                if verdict == "already_applied":
                    return ApplyOutcome(
                        status=ApplicationStatus.ALREADY_APPLIED,
                        reason=SkipReason.ALREADY_APPLIED,
                        detail="Already applied marker observed on verify pass",
                        questions_answered=result.answered,
                        attempts=attempts,
                    )
            shot = await self.artifacts.capture_failure(self.page, "chatbot-error", profile, job.job_id)
            return ApplyOutcome(status=ApplicationStatus.FAILED, detail=f"Chatbot error: {result.error}", screenshot_path=shot, questions_answered=result.answered, attempts=attempts)

        if await self._is_quota_expired():
            log.warning("naukri.apply.daily_quota_expired", job_id=job.job_id, url=(self.page.url or "")[:140])
            return ApplyOutcome(
                status=ApplicationStatus.SKIPPED,
                reason=SkipReason.DAILY_CAP,
                detail="Naukri daily apply quota expired — stopping platform for today",
                questions_answered=result.answered,
                attempts=attempts,
            )

        toast = await safe_text(await first_visible(self.page, S.APPLY_ERROR_TOAST, timeout_ms=1_000))
        if toast:
            shot = await self.artifacts.capture_failure(self.page, "apply-rejected", profile, job.job_id)
            return ApplyOutcome(status=ApplicationStatus.FAILED, detail=f"Naukri rejection: {toast[:100]}", screenshot_path=shot, questions_answered=result.answered, attempts=attempts)

        if not started_unapplied and await self._fast_check(S.JD_ALREADY_APPLIED):
            return ApplyOutcome(
                status=ApplicationStatus.ALREADY_APPLIED,
                reason=SkipReason.ALREADY_APPLIED,
                detail="Already applied marker observed after screening",
                questions_answered=result.answered,
                attempts=attempts,
            )

        if result.answered == 0:
            try:
                shot = await self.artifacts.capture_failure(self.page, "chatbot-zero-answered", profile, job.job_id)
            except (TypeError, AttributeError):
                shot = None
            return ApplyOutcome(
                status=ApplicationStatus.FAILED,
                detail="Chatbot exited with 0 questions answered and no confirmation page observed",
                screenshot_path=shot,
                questions_answered=0,
                attempts=attempts,
            )

        # Compulsory verification pass for all answered screening chatbot flows:
        # A completed screening flow MUST be verified against Naukri's server-rendered state.
        if result.answered > 0:
            log.info("apply.chatbot_verifying_reload", job_id=job.job_id, answered=result.answered, completed=result.completed)
            if result.completed:
                # Let the final screening request settle before replacing the document.
                await human_pause(2500, 3500)
            verdict = await self._verify_post_submit(job)
            if verdict == "unknown" and result.completed:
                # Observe the job again without submitting a second application.
                await human_pause(2500, 3500)
                verdict = await self._verify_post_submit(job)
            if verdict == "applied" or (verdict == "already_applied" and started_unapplied):
                return ApplyOutcome(
                    status=ApplicationStatus.APPLIED,
                    detail="Naukri submission confirmation observed on verify pass",
                    questions_answered=result.answered,
                    attempts=attempts,
                    confirmation_type="verify_pass",
                    confirmation_evidence="Success marker observed after job page reload",
                )
            if verdict == "already_applied":
                return ApplyOutcome(
                    status=ApplicationStatus.ALREADY_APPLIED,
                    reason=SkipReason.ALREADY_APPLIED,
                    detail="Already applied marker observed on verify pass",
                    questions_answered=result.answered,
                    attempts=attempts,
                )

        return None

    async def _verify_post_submit(self, job: Job) -> str:
        """Reload the job page and re-check confirmation markers.

        Returns 'applied' | 'already_applied' | 'unknown'. Pure observation —
        markers must be present; absence is never treated as success.
        """
        try:
            await self.page.goto(job.url, wait_until="domcontentloaded", timeout=self.nav_timeout_ms)
        except Exception as exc:
            log.debug("apply.verify_goto_failed", job_id=job.job_id, error=str(exc)[:120])
            return "unknown"
        await human_pause(1000, 2000)

        # Verify job identity on reload: prevent cross-listing redirect receipts
        try:
            from urllib.parse import urlparse
            curr_url = (getattr(self.page, "url", "") or "").strip()
            if not curr_url:
                log.warning("apply.verify_empty_url", job_id=job.job_id)
                return "unknown"
            parsed = urlparse(curr_url)
            host = parsed.netloc.lower()
            if not (host == "naukri.com" or host.endswith(".naukri.com")):
                log.warning("apply.verify_host_mismatch", job_id=job.job_id, expected="naukri.com", actual=host)
                return "unknown"
            path = parsed.path.rstrip("/")
            match_curr = re.search(r"-(\d+)$", path)
            if not match_curr:
                log.warning("apply.verify_no_canonical_id_in_path", job_id=job.job_id, path=path)
                return "unknown"
            curr_canonical_id = match_curr.group(1)

            match_job_url = re.search(r"-(\d+)$", urlparse(job.url).path.rstrip("/"))
            target_match = re.search(r"(\d+)", job.job_id)
            url_id = match_job_url.group(1) if match_job_url else ""
            job_id_num = target_match.group(1) if target_match else ""
            if url_id and job_id_num and url_id != job_id_num:
                log.warning(
                    "apply.verify_job_id_url_conflict",
                    job_id=job.job_id,
                    url_id=url_id,
                    actual=curr_canonical_id,
                )
                return "unknown"
            expected_id = job_id_num or url_id
            if expected_id and curr_canonical_id != expected_id:
                log.warning(
                    "apply.verify_job_id_mismatch",
                    job_id=job.job_id,
                    expected=expected_id,
                    actual=curr_canonical_id,
                )
                return "unknown"
        except Exception:
            pass

        # 1. Inspect the primary apply button FIRST.
        # If the active "Apply" button is still present and not "Applied", the job is NOT applied.
        try:
            apply_btn = await first_visible(self.page, ["button#apply-button", *S.JD_APPLY_BUTTON], timeout_ms=3_000)
            if apply_btn is not None and hasattr(apply_btn, "is_visible") and await apply_btn.is_visible():
                btn_text = ((await apply_btn.inner_text()) or "").strip().lower()
                is_disabled = await apply_btn.is_disabled() if hasattr(apply_btn, "is_disabled") else False
                if btn_text == "applied":
                    return "applied" if not is_disabled else "already_applied"
                if "apply" in btn_text:
                    log.info("apply.verify_active_apply_button_found", job_id=job.job_id, btn_text=btn_text)
                    return "unknown"
        except Exception:
            pass

        # 3. Check explicit target-specific persisted applied markers ONLY.
        # Generic banners (e.g. APPLY_SUCCESS 'Application sent' / 'Applied to')
        # are intermediate signals and must NOT serve as final reload proof.
        try:
            if await first_visible(self.page, S.JD_ALREADY_APPLIED, timeout_ms=2_000) is not None:
                return "already_applied"
        except Exception:
            pass

        return "unknown"
