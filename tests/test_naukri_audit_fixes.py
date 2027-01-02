"""Regression tests for Naukri audit fixes (2026-12-28)."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from naukri_agent.config import AgentConfig, FilterRules, JobProfile
from naukri_agent.core.filters import FilterEngine
from naukri_agent.core.models import ApplicationStatus, Job, SkipReason
from naukri_agent.core.run_policy import RunPolicy
from naukri_agent.naukri import selectors as S
from naukri_agent.naukri.apply import ApplyEngine
from naukri_agent.platforms.naukri_platform import NaukriPlatform


class TestNaukriJdExperienceConflict(unittest.IsolatedAsyncioTestCase):
    async def test_enrich_keeps_explicit_high_jd_experience_over_card(self):
        """A 2-4y card whose JD explicitly requires 12 years must NOT ignore the JD."""
        engine = ApplyEngine.__new__(ApplyEngine)
        engine.page = MagicMock()

        job = Job(
            job_id="reco-123456",
            title="Python Developer",
            company="TestCo",
            url="https://www.naukri.com/job-listings-python-developer-123456",
            min_experience=2.0,
            max_experience=4.0,
        )
        description = MagicMock(
            inner_text=AsyncMock(return_value="Required Experience: 12 years in Python backend engineering.")
        )
        with patch("naukri_agent.naukri.apply.first_visible", new=AsyncMock(return_value=description)):
            await engine.enrich(job)

        self.assertEqual(job.min_experience, 12.0)
        self.assertFalse(job.experience_imputed)


class TestNaukriConfirmationExactText(unittest.IsolatedAsyncioTestCase):
    async def test_verify_post_submit_rejects_not_applied_substring(self):
        engine = ApplyEngine.__new__(ApplyEngine)
        engine.nav_timeout_ms = 5_000
        engine.page = MagicMock()
        engine.page.url = "https://www.naukri.com/job-listings-python-dev-123456"
        engine.page.goto = AsyncMock()

        btn = MagicMock()
        btn.is_visible = AsyncMock(return_value=True)
        btn.inner_text = AsyncMock(return_value="Not Applied")
        btn.is_disabled = AsyncMock(return_value=False)

        async def fake_first_visible(page, selectors, timeout_ms=0):
            if "button#apply-button" in selectors:
                return btn
            return None

        job = Job(
            job_id="reco-123456",
            title="Python Dev",
            company="TestCo",
            url="https://www.naukri.com/job-listings-python-dev-123456",
        )
        with (
            patch("naukri_agent.naukri.apply.first_visible", new=fake_first_visible),
            patch("naukri_agent.naukri.apply.human_pause", new=AsyncMock()),
        ):
            verdict = await engine._verify_post_submit(job)

        self.assertEqual(verdict, "unknown")

    async def test_verify_post_submit_accepts_exact_applied(self):
        engine = ApplyEngine.__new__(ApplyEngine)
        engine.nav_timeout_ms = 5_000
        engine.page = MagicMock()
        engine.page.url = "https://www.naukri.com/job-listings-python-dev-123456"
        engine.page.goto = AsyncMock()

        btn = MagicMock()
        btn.is_visible = AsyncMock(return_value=True)
        btn.inner_text = AsyncMock(return_value="Applied")
        btn.is_disabled = AsyncMock(return_value=False)

        async def fake_first_visible(page, selectors, timeout_ms=0):
            if "button#apply-button" in selectors:
                return btn
            return None

        job = Job(
            job_id="reco-123456",
            title="Python Dev",
            company="TestCo",
            url="https://www.naukri.com/job-listings-python-dev-123456",
        )
        with (
            patch("naukri_agent.naukri.apply.first_visible", new=fake_first_visible),
            patch("naukri_agent.naukri.apply.human_pause", new=AsyncMock()),
        ):
            verdict = await engine._verify_post_submit(job)

        self.assertEqual(verdict, "applied")

    def test_jd_already_applied_excludes_broad_selectors(self):
        for broad in (".already-applied-text", "span.already-applied", "span:text-is('Applied')"):
            self.assertNotIn(broad, S.JD_ALREADY_APPLIED)


class TestNaukriPostClickAlreadyApplied(unittest.IsolatedAsyncioTestCase):
    async def test_post_click_already_applied_verifies_when_started_unapplied(self):
        engine = ApplyEngine.__new__(ApplyEngine)
        engine.policy = RunPolicy(dry_run=False)
        engine.max_questions = 15
        engine.artifacts = MagicMock(capture_failure=AsyncMock(return_value=None))
        engine.answers = MagicMock()
        engine._popup_opened = False
        engine._last_popup_url = None

        btn = MagicMock()
        btn.is_visible = AsyncMock(return_value=True)
        btn.scroll_into_view_if_needed = AsyncMock()
        btn.click = AsyncMock()
        btn.evaluate = AsyncMock()

        locator = MagicMock()
        locator.all = AsyncMock(return_value=[btn])
        engine.page = MagicMock()
        engine.page.url = "https://www.naukri.com/job-listings-python-dev-123456"
        engine.page.title = AsyncMock(return_value="Python Dev")
        engine.page.locator = MagicMock(return_value=locator)

        engine._submit_button_state = AsyncMock(
            return_value=("https://www.naukri.com/job-listings-python-dev-123456", True, True, "apply")
        )
        engine._submit_effect_seen = AsyncMock(return_value=True)
        engine._wait_for_post_apply_event = AsyncMock(return_value="timeout")
        engine._presubmit_button_gone = AsyncMock(return_value=False)
        engine._fast_check = AsyncMock(return_value=False)
        engine._is_quota_expired = AsyncMock(return_value=False)
        engine._verify_post_submit = AsyncMock(return_value="applied")

        async def fake_first_visible(page, selectors, timeout_ms=0):
            if selectors is S.JD_ALREADY_APPLIED:
                return MagicMock()
            if "button#apply-button" in selectors:
                return btn
            return None

        job = Job(
            job_id="reco-123456",
            title="Python Dev",
            company="TestCo",
            url="https://www.naukri.com/job-listings-python-dev-123456",
        )
        jt = SimpleNamespace(btn_detect_s=0.0, click_s=0.0, q_detect_s=0.0, q_answer_s=0.0)
        with (
            patch("naukri_agent.naukri.apply.first_visible", new=fake_first_visible),
            patch("naukri_agent.naukri.apply.safe_text", new=AsyncMock(return_value="")),
            patch("naukri_agent.naukri.apply.asyncio.sleep", new=AsyncMock()),
        ):
            outcome = await engine._submit(job, "AI / Python Engineer", 1, jt)

        engine._verify_post_submit.assert_awaited_once_with(job)
        self.assertEqual(outcome.status, ApplicationStatus.APPLIED)


class TestNaukriDiscoveryFailurePropagation(unittest.IsolatedAsyncioTestCase):
    def _make_platform(self):
        plat = NaukriPlatform.__new__(NaukriPlatform)
        plat.config = SimpleNamespace(recommended=SimpleNamespace(enabled=True))
        plat.searcher = MagicMock()
        return plat

    async def test_fetch_jobs_raises_when_all_routes_fail(self):
        plat = self._make_platform()
        plat.searcher.search_recommended = AsyncMock(side_effect=RuntimeError("reco boom"))
        plat.searcher.search_with_experience = AsyncMock(side_effect=RuntimeError("search boom"))
        profile = JobProfile(
            name="Test",
            use_recommended=True,
            naukri_experience_search_terms=["python developer"],
            experience_years=2,
        )
        with self.assertRaises(RuntimeError):
            await plat.fetch_jobs(profile, set())

    async def test_fetch_jobs_returns_partial_when_one_route_succeeds(self):
        plat = self._make_platform()
        found = Job(job_id="reco-1", title="Python Dev", company="C", url="https://www.naukri.com/job-listings-1")
        plat.searcher.search_recommended = AsyncMock(side_effect=RuntimeError("reco boom"))
        plat.searcher.search_with_experience = AsyncMock(return_value=[found])
        profile = JobProfile(
            name="Test",
            use_recommended=True,
            naukri_experience_search_terms=["python developer"],
            experience_years=2,
        )
        jobs = await plat.fetch_jobs(profile, set())
        self.assertEqual([j.job_id for j in jobs], ["reco-1"])


class TestHybridFullStackRolesAndExclusions(unittest.TestCase):
    def test_fullstack_profile_allows_hybrid_ai_and_blocks_pure_ai_and_new_exclusions(self):
        cfg = AgentConfig.load()
        fs_profile = next(p for p in cfg.profiles if "full stack" in p.name.lower())
        engine = FilterEngine(fs_profile.filters)

        for title in ("Full Stack AI Engineer", "Full Stack GenAI Developer", "Full-Stack AI Developer"):
            job = Job(
                job_id="t1",
                title=title,
                company="TestCo",
                url="https://www.naukri.com/job-listings-t1",
                min_experience=1.0,
                max_experience=3.0,
                posted_days_ago=0,
            )
            decision = engine.evaluate_card(job)
            self.assertTrue(decision.passed, msg=f"{title} should pass, got: {decision.detail}")

        for title in (
            "AI Engineer",
            "GenAI Developer",
            "Oracle PL/SQL Developer",
            "SFMC Developer",
            "Full Stack AI Engineer - SFMC",
            "Full Stack GenAI Developer - Salesforce",
        ):
            job = Job(
                job_id="t2",
                title=title,
                company="TestCo",
                url="https://www.naukri.com/job-listings-t2",
                min_experience=1.0,
                max_experience=3.0,
                posted_days_ago=0,
            )
            decision = engine.evaluate_card(job)
            self.assertFalse(decision.passed, msg=f"{title} should be rejected")
            self.assertEqual(decision.reason, SkipReason.FILTER_TITLE)

    def test_search_with_experience_raises_when_all_terms_timeout(self):
        import asyncio
        from playwright.async_api import TimeoutError as PlaywrightTimeoutError
        from naukri_agent.naukri.search import JobSearcher

        page = MagicMock()
        page.goto = AsyncMock(side_effect=PlaywrightTimeoutError("timeout"))
        searcher = JobSearcher(page)

        with self.assertRaises(PlaywrightTimeoutError):
            asyncio.run(searcher.search_with_experience(["python developer", "genai engineer"], 2, set()))


class TestOtherPlatformAuditFixes(unittest.IsolatedAsyncioTestCase):
    async def test_wellfound_fetch_jobs_raises_when_goto_fails(self):
        from naukri_agent.platforms.wellfound import WellfoundPlatform

        plat = WellfoundPlatform.__new__(WellfoundPlatform)
        plat.page = MagicMock()
        plat.page.url = "about:blank"
        plat.page.goto = AsyncMock(side_effect=RuntimeError("net::ERR_TIMED_OUT"))

        profile = JobProfile(name="AI / Python Engineer")
        with (
            patch("naukri_agent.platforms.wellfound.human_pause", new=AsyncMock()),
            self.assertRaises(RuntimeError),
        ):
            await plat.fetch_jobs(profile, set())

    async def test_instahyre_fetch_jobs_raises_when_error_and_no_jobs(self):
        from naukri_agent.platforms.instahyre import InstahyrePlatform

        plat = InstahyrePlatform.__new__(InstahyrePlatform)
        plat.config = SimpleNamespace(instahyre=SimpleNamespace(max_pages=2))
        plat.page = MagicMock()
        plat.page.goto = AsyncMock(side_effect=RuntimeError("instahyre boom"))

        profile = JobProfile(name="AI / Python Engineer", platform_limits={"instahyre": 10})
        with self.assertRaises(RuntimeError):
            await plat.fetch_jobs(profile, set())

    async def test_linkedin_external_capture_does_not_skip_not_applied(self):
        from naukri_agent.platforms.linkedin import LinkedInPlatform

        plat = LinkedInPlatform.__new__(LinkedInPlatform)
        plat.page = MagicMock()
        plat.page.url = "https://www.linkedin.com/jobs/view/123/"

        btn = MagicMock()
        btn.inner_text = AsyncMock(return_value="Not Applied")
        btn.scroll_into_view_if_needed = AsyncMock()
        btn.click = AsyncMock()
        btn.evaluate = AsyncMock()

        popup = MagicMock()
        popup.url = "https://jobs.example.com/apply/123"
        popup.close = AsyncMock()
        pop_info = MagicMock()

        async def _get_popup():
            return popup

        pop_info.value = _get_popup()
        pop_ctx = AsyncMock()
        pop_ctx.__aenter__ = AsyncMock(return_value=pop_info)
        pop_ctx.__aexit__ = AsyncMock(return_value=False)
        plat.page.expect_popup = MagicMock(return_value=pop_ctx)

        with patch("naukri_agent.platforms.linkedin.first_visible", new=AsyncMock(return_value=btn)):
            url = await plat._capture_company_site_url()

        self.assertEqual(url, "https://jobs.example.com/apply/123")


class TestDec31ArtifactFixes(unittest.TestCase):
    def test_conjunctive_zero_skill_answers_no_while_disjunction_answers_yes(self):
        from naukri_agent.core.answers import AnswerEngine
        from naukri_agent.core.models import ScreeningQuestion

        cfg = AgentConfig.load()
        ai = next(p for p in cfg.profiles if p.account == "primary")
        eng = AnswerEngine(
            [],
            profile_answers={**cfg.answers, **ai.answers},
            experience=cfg.experience_for(ai),
        )
        q_and = ScreeningQuestion(
            "Do you have practical experience in Python, PyTorch and Scikit-learn?",
            "radio",
            ["Yes", "No"],
        )
        res_and = eng.resolve(q_and)
        self.assertIsNotNone(res_and)
        self.assertEqual(res_and.value, "No")

        q_or = ScreeningQuestion(
            "Do you have practical experience in Python or PyTorch?",
            "radio",
            ["Yes", "No"],
        )
        res_or = eng.resolve(q_or)
        self.assertIsNotNone(res_or)
        self.assertEqual(res_or.value, "Yes")

    def test_dec31_skill_entries_and_title_exclusions(self):
        from naukri_agent.core.answers import AnswerEngine
        from naukri_agent.core.models import ScreeningQuestion

        cfg = AgentConfig.load()
        fs = next(p for p in cfg.profiles if p.account == "secondary")
        eng_fs = AnswerEngine(
            [],
            profile_answers={**cfg.answers, **fs.answers},
            experience=cfg.experience_for(fs),
        )
        self.assertEqual(
            eng_fs.resolve(ScreeningQuestion("How many years of experience do you have in Wordpress?", "text")).value,
            "0",
        )
        self.assertEqual(
            eng_fs.resolve(ScreeningQuestion("How many years of experience do you have in next?", "text")).value,
            "3",
        )
        fe_fs = FilterEngine(fs.filters)
        for title in (
            "Developer II - Software Engineering - Outsystems",
            "Geospatial Application Developer",
        ):
            d = fe_fs.evaluate_card(
                Job("x", title, "C", "https://www.naukri.com/job-listings-1", min_experience=1.0, max_experience=3.0, posted_days_ago=0)
            )
            self.assertFalse(d.passed, msg=f"{title} should be rejected")

    def test_jan2_oci_returns_zero_and_blocks_title(self):
        from naukri_agent.core.answers import AnswerEngine
        from naukri_agent.core.models import ScreeningQuestion

        cfg = AgentConfig.load()
        fs = next(p for p in cfg.profiles if p.account == "secondary")
        eng_fs = AnswerEngine(
            [],
            profile_answers={**cfg.answers, **fs.answers},
            experience=cfg.experience_for(fs),
        )
        res = eng_fs.resolve(
            ScreeningQuestion(
                "How many years of experience do you have in Oracle Cloud Infrastructure?",
                "radio",
                ["No experience", "Less than 3 years"],
            )
        )
        self.assertIsNotNone(res)
        self.assertEqual(res.value, "No experience")

        fe_fs = FilterEngine(fs.filters)
        d = fe_fs.evaluate_card(
            Job("x", "OCI DevOps Engineer", "Antares Tech", "https://www.naukri.com/job-listings-1", min_experience=1.0, max_experience=3.0, posted_days_ago=0)
        )
        self.assertFalse(d.passed)


if __name__ == "__main__":
    unittest.main()
