"""Regression tests for Phase 1 critical Naukri audit bugs (BUG 01–07)."""

from __future__ import annotations

import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from naukri_agent.config import AgentConfig
from naukri_agent.core.answers import AnswerEngine
from naukri_agent.core.filters import FilterEngine
from naukri_agent.core.models import Job, ScreeningQuestion, SkipReason
from naukri_agent.naukri import selectors as S
from naukri_agent.naukri.apply import ApplyEngine
from naukri_agent.naukri.parser import extract_jd_experience


class TestPhase1CriticalBugs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = AgentConfig.load()
        cls.ai_profile = next(p for p in cls.cfg.profiles if p.account == "primary")
        cls.fs_profile = next(p for p in cls.cfg.profiles if p.account == "secondary")
        cls.ai_answers = AnswerEngine(
            [],
            profile_answers={**cls.cfg.answers, **cls.ai_profile.answers},
            experience=cls.cfg.experience_for(cls.ai_profile),
        )
        cls.fs_answers = AnswerEngine(
            [],
            profile_answers={**cls.cfg.answers, **cls.fs_profile.answers},
            experience=cls.cfg.experience_for(cls.fs_profile),
        )

    def test_bug01_mandatory_python_tenure_beats_generic_kb(self):
        for answers in (self.ai_answers, self.fs_answers):
            for q_text in (
                "Do you have at least 5 years of experience with Python?",
                "Do you have at least 5 years of experience in Python?",
                "Do you have 5 or more years of experience in Python?",
                "Do you have 5 years or more of experience in Python?",
            ):
                q = ScreeningQuestion(text=q_text, kind="radio", options=["Yes", "No"])
                res = answers.resolve(q)
                if res is not None:
                    self.assertEqual(res.value.lower(), "no", msg=f"{q_text} answered {res.value}")
                else:
                    self.assertIsNotNone(answers.tenure_shortfall(q), msg=f"{q_text} should report shortfall")

    def test_bug02_foreign_work_auth_and_sponsorship_go_to_review(self):
        for q_text in (
            "Are you authorized to work in Canada?",
            "Do you require visa sponsorship in Australia?",
            "Are you legally authorized to work in the United States?",
            "Authorized to work in Spain?",
            "Require visa sponsorship in Italy?",
            "Do you have work authorization for Canada?",
            "Do you require US visa sponsorship?",
        ):
            q = ScreeningQuestion(text=q_text, kind="radio", options=["Yes", "No"])
            self.assertIsNone(self.ai_answers.resolve(q), msg=f"Should NOT assume answer for: {q_text}")

        # Local India questions continue to work
        india_q = ScreeningQuestion(
            text="Are you legally authorized to work in India?",
            kind="radio",
            options=["Yes", "No"],
        )
        res = self.ai_answers.resolve(india_q)
        self.assertIsNotNone(res)
        self.assertEqual(res.value.lower(), "yes")

    def test_bug03_external_form_completion_not_claimed_without_proof(self):
        for q_text in (
            "Have you already submitted the Google Form?",
            "Have you completed the form mentioned in the JD?",
            "Did you submit the Google Form?",
            "Has the Google Form been submitted?",
            "Can you confirm that you submitted the Google Form?",
            "Have you submitted the Google Form? Only submissions via the Google Form will be reviewed.",
        ):
            q = ScreeningQuestion(text=q_text, kind="radio", options=["Yes", "No"])
            self.assertIsNone(self.ai_answers.resolve(q), msg=f"Should NOT claim completed: {q_text}")

        ack_q = ScreeningQuestion(
            text="Please note: Only submissions via the Google Form in JD will be reviewed. Kindly submit both.",
            kind="radio",
            options=["Yes", "No"],
        )
        res = self.ai_answers.resolve(ack_q)
        self.assertIsNotNone(res)
        self.assertEqual(res.value.lower(), "yes")

    def test_bug04_parser_does_not_split_two_digit_years_or_mask_python_tenure(self):
        self.assertEqual(extract_jd_experience("Minimum 12 years experience"), (12.0, 12.0))
        self.assertEqual(extract_jd_experience("13 years of experience required"), (13.0, 13.0))
        self.assertEqual(extract_jd_experience("Experience: Python 5+ years")[0], 5.0)
        self.assertEqual(extract_jd_experience("Experience in React 4+ years")[0], 4.0)
        self.assertEqual(extract_jd_experience("Python 2-5 years experience"), (2.0, 5.0))
        self.assertEqual(extract_jd_experience("Python 3.5 years experience"), (3.5, 3.5))
        self.assertEqual(extract_jd_experience("Experience: 12-15 years"), (12.0, 15.0))
        # Framework version masking still works
        self.assertEqual(extract_jd_experience("Angular 18+ and TypeScript experience required"), (None, None))

    def test_bug05_parser_returns_strongest_requirement_across_all_lines(self):
        jd1 = "2 years experience with React.\nMinimum 5 years overall experience required."
        self.assertEqual(extract_jd_experience(jd1)[0], 5.0)

        jd2 = "Experience: 2-4 years\nMandatory: 5 years of experience in Python."
        self.assertEqual(extract_jd_experience(jd2)[0], 5.0)

        # Same-line mandatory requirement beats earlier range
        jd3 = "Experience: 2-4 years. Mandatory: 5 years of experience in Python."
        self.assertEqual(extract_jd_experience(jd3)[0], 5.0)

        # Preferred-only line must NOT override mandatory experience
        jd4 = "Experience: 2-4 years\nPreferred: 5 years of experience in cloud platforms."
        self.assertEqual(extract_jd_experience(jd4), (2.0, 4.0))

        # Mixed clauses on the same line
        jd5 = "Minimum 2 years experience required, 5 years preferred."
        self.assertEqual(extract_jd_experience(jd5)[0], 2.0)

        jd6 = "Experience: 5+ years in Python, React preferred."
        self.assertEqual(extract_jd_experience(jd6)[0], 5.0)

    def test_bug06_dedicated_ai_roles_rejected_from_fullstack_profile(self):
        engine = FilterEngine(self.fs_profile.filters)
        for title in (
            "LLM Application Developer",
            "LLM Application Engineer",
            "RAG Application Developer",
            "AI Application Developer",
            "LLM Software Engineer",
            "AI Software Engineer",
            "RAG Software Engineer",
            "LLM Applications Developer",
            "Large Language Model Application Developer",
        ):
            job = Job(
                job_id="ai-leak",
                title=title,
                company="TestCo",
                url="https://www.naukri.com/job-listings-ai-leak",
                min_experience=1.0,
                max_experience=3.0,
                posted_days_ago=0,
            )
            decision = engine.evaluate_card(job)
            self.assertFalse(decision.passed, msg=f"{title} leaked into Full Stack!")
            self.assertEqual(decision.reason, SkipReason.FILTER_TITLE)

        for title in ("Full Stack AI Engineer", "SQL Developer", "Database Developer"):
            job = Job(
                job_id="fs-ok",
                title=title,
                company="TestCo",
                url="https://www.naukri.com/job-listings-fs-ok",
                min_experience=1.0,
                max_experience=3.0,
                posted_days_ago=0,
            )
            decision = engine.evaluate_card(job)
            self.assertTrue(decision.passed, msg=f"{title} should pass FS, got: {decision.detail}")


class TestBug07ReloadBannerNotAccepted(unittest.IsolatedAsyncioTestCase):
    async def test_verify_post_submit_rejects_generic_banner_only(self):
        engine = ApplyEngine.__new__(ApplyEngine)
        engine.nav_timeout_ms = 5_000
        engine.page = MagicMock()
        engine.page.url = "https://www.naukri.com/job-listings-python-dev-123456"
        engine.page.goto = AsyncMock()

        async def fake_first_visible(page, selectors, timeout_ms=0):
            if selectors is S.APPLY_SUCCESS:
                return MagicMock()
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

    async def test_verify_post_submit_rejects_job_id_url_conflict(self):
        engine = ApplyEngine.__new__(ApplyEngine)
        engine.nav_timeout_ms = 5_000
        engine.page = MagicMock()
        engine.page.url = "https://www.naukri.com/job-listings-python-dev-456"
        engine.page.goto = AsyncMock()

        job = Job(
            job_id="reco-123",
            title="Python Dev",
            company="TestCo",
            url="https://www.naukri.com/job-listings-python-dev-456",
        )
        with (
            patch("naukri_agent.naukri.apply.first_visible", new=AsyncMock(return_value=MagicMock())),
            patch("naukri_agent.naukri.apply.human_pause", new=AsyncMock()),
        ):
            verdict = await engine._verify_post_submit(job)

        self.assertEqual(verdict, "unknown")

    def test_jd_already_applied_has_no_unscoped_div_or_p_text(self):
        self.assertNotIn("div:text-is('You have already applied')", S.JD_ALREADY_APPLIED)
        self.assertNotIn("p:text-is('You have already applied')", S.JD_ALREADY_APPLIED)

    async def test_verify_post_submit_rejects_empty_url(self):
        engine = ApplyEngine.__new__(ApplyEngine)
        engine.nav_timeout_ms = 5_000
        engine.page = MagicMock()
        engine.page.url = ""
        engine.page.goto = AsyncMock()

        job = Job(
            job_id="reco-123",
            title="Python Dev",
            company="TestCo",
            url="https://www.naukri.com/job-listings-python-dev-123",
        )
        with (
            patch("naukri_agent.naukri.apply.first_visible", new=AsyncMock(return_value=MagicMock())),
            patch("naukri_agent.naukri.apply.human_pause", new=AsyncMock()),
        ):
            verdict = await engine._verify_post_submit(job)

        self.assertEqual(verdict, "unknown")


if __name__ == "__main__":
    unittest.main()
