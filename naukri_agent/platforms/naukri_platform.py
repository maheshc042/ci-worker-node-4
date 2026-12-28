"""
Wrapper to make the existing Naukri engine fit the Multi-Platform interface.
"""
from __future__ import annotations

from collections.abc import Callable

from playwright.async_api import Page

from ..browser.artifacts import ArtifactStore
from ..browser.manager import BrowserManager
from ..config import AgentConfig, JobProfile, NaukriAccount
from ..core.answers import AnswerEngine
from ..core.models import ApplyOutcome, FilterDecision, Job
from ..core.run_policy import RunPolicy
from ..core.runtime_metrics import RuntimeMetrics
from ..logging_setup import get_logger
from ..naukri.apply import ApplyEngine
from ..naukri.auth import NaukriAuth
from ..naukri.search import JobSearcher
from .base import BaseJobPlatform

log = get_logger(__name__)


class NaukriPlatform(BaseJobPlatform):
    def __init__(
        self,
        page: Page,
        browser: BrowserManager,
        account: NaukriAccount,
        config: AgentConfig,
        artifacts: ArtifactStore,
        answers: AnswerEngine,
        policy: RunPolicy,
        metrics: RuntimeMetrics | None = None,
    ):
        super().__init__(page, account.key, policy)
        self.browser = browser
        self.account = account
        self.config = config
        self.artifacts = artifacts
        self.answers = answers
        self.metrics = metrics

        self.auth = NaukriAuth(browser, account.email, account.password, artifacts)
        self.searcher = JobSearcher(
            page,
            config.browser.min_action_delay_ms,
            config.browser.max_action_delay_ms,
            artifacts=artifacts,
            metrics=metrics,
        )
        self.applier = ApplyEngine(
            page,
            answers,
            artifacts,
            policy=policy,
            nav_timeout_ms=config.browser.navigation_timeout_ms,
            attempts=config.run.max_retries_per_job,
            max_questions=15,
            metrics=metrics,
        )

    @property
    def platform_name(self) -> str:
        return "naukri"

    async def ensure_logged_in(self) -> bool:
        await self.auth.ensure_logged_in(self.page)
        return True

    async def fetch_jobs(self, profile: JobProfile, exclude_job_ids: set[str]) -> list[Job]:
        jobs: list[Job] = []
        errors: list[Exception] = []
        attempted = 0
        succeeded = 0
        if profile.use_recommended and self.config.recommended.enabled:
            attempted += 1
            try:
                jobs = await self.searcher.search_recommended(self.config.recommended, exclude_job_ids=exclude_job_ids)
                succeeded += 1
            except Exception as exc:
                errors.append(exc)
                log.warning("naukri.fetch.recommended_failed", error=str(exc)[:150])
        if profile.naukri_experience_search_terms:
            attempted += 1
            try:
                known = exclude_job_ids | {job.job_id for job in jobs}
                jobs.extend(await self.searcher.search_with_experience(
                    profile.naukri_experience_search_terms, int(profile.experience_years), known,
                ))
                succeeded += 1
            except Exception as exc:
                errors.append(exc)
                log.warning("naukri.fetch.search_failed", error=str(exc)[:150])
        if attempted > 0 and succeeded == 0 and errors:
            raise errors[0]
        return jobs

    async def apply_to_job(
        self,
        job: Job,
        profile_name: str,
        pre_submit_check: Callable[[Job], FilterDecision] | None = None,
    ) -> ApplyOutcome:
        return await self.applier.apply(job, profile_name, pre_submit_check=pre_submit_check)
