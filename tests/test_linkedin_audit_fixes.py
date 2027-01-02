"""Behavioral regression tests for LinkedIn Email Campaign audit fixes (Phase 1.1 & 1.2)."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from typer.testing import CliRunner

from naukri_agent.cli import EXIT_RUN_FAILED, app
from naukri_agent.config import AgentConfig
from naukri_agent.linkedin.analyzer import (
    advertised_role,
    campaign_profile_mismatch,
    classify_role,
    is_experience_match,
)
from naukri_agent.linkedin.campaign import CampaignResult, run_campaign
from naukri_agent.linkedin.scraper import LayoutChangedError


class TestLinkedInCampaignAnalyzerPhase12(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = AgentConfig.load()
        cls.ai_profile = next(p for p in cls.cfg.profiles if p.account == "primary")
        cls.ai_exp = cls.cfg.experience_for(cls.ai_profile)
        cls.ai_cfg = SimpleNamespace(experience=cls.ai_exp)

    def test_bug03_and_04_mandatory_experience_wordings_and_conjunctions(self):
        for post in (
            "Hiring Python Developer\n3 years of experience in Python\nSend CV to hr@co.com",
            "Hiring Python Developer\n3 years of Python experience\nSend CV to hr@co.com",
            "Hiring AI Engineer\n3+ years of GenAI experience mandatory\nSend CV to hr@co.com",
            "Mandatory: 3 yrs of Python experience\nSend CV to hr@co.com",
            "3 YOE in Python mandatory\nSend CV to hr@co.com",
            "Mandatory: 36 months of Python experience\nSend CV to hr@co.com",
            "Must have 3+ years in Python\nSend CV to hr@co.com",
            "2 years of experience in Python and UnknownTool\nSend CV to hr@co.com",
            "Python experience: 3+ years mandatory\nSend CV to hr@co.com",
            "3+ years Python required\nSend CV to hr@co.com",
            "Python: 36 months required\nSend CV to hr@co.com",
            "3 years of professional experience in Python\nSend CV to hr@co.com",
            "2 years in Python, UnknownTool and FastAPI required\nSend CV to hr@co.com",
            "Python (3 years mandatory)\nSend CV to hr@co.com",
            "Hiring Developer\n3 years of experience in UnknownTool\nSend CV to hr@co.com",
            "Hiring Developer\n3 years of UnknownTool experience\nSend CV to hr@co.com",
        ):
            with self.subTest(post=post.splitlines()[0]):
                reason = campaign_profile_mismatch(post, self.ai_cfg)
                self.assertIsNotNone(reason, msg=f"Should reject: {post}")

        for ok_post in (
            "Hiring Python Developer\n2 years of Python experience\nSend CV to hr@co.com",
            "Hiring Python Developer\n2 years in Python and a willingness to learn\nSend CV to hr@co.com",
            # Phase 2.1 BUG 01: cross-line headline + Experience: 2-3 years MUST pass!
            "Hiring Python Developer\nExperience: 2-3 years\nSend CV to hiring@company.test",
            "Hiring AI Engineer\nExperience: 2-3 years\nSend CV to hiring@company.test",
            "Hiring Full Stack Developer\nExperience: 2-3 years\nSend CV to hiring@company.test",
            "Role: Frontend Engineer\nExperience: 2-3 years\nSend CV to hiring@company.test",
            "Role: AI Engineer | Bengaluru\nExperience: 2-3 years\nSend CV to hiring@company.test",
            "Hiring Python Developer!\nExperience: 2-3 years\nSend CV to hiring@company.test",
            # Phase 2.1 BUG 02: locations, immediate joiners, and application instructions after commas
            "2 years of experience in Python, Bengaluru, immediate joiners only\nSend CV to hiring@company.test",
            "2 years of experience in Python, send CV to hiring@company.test",
        ):
            with self.subTest(ok_post=ok_post.splitlines()[0]):
                self.assertIsNone(campaign_profile_mismatch(ok_post, self.ai_cfg), msg=f"False reject: {ok_post}")

    def test_bug05_preferred_clause_passes_both_discovery_and_final_gates(self):
        post_mixed = (
            "Hiring Python Developer\n"
            "Minimum 2 years of Python experience, 5+ years of GenAI experience preferred.\n"
            "Send CV to hr@co.com"
        )
        self.assertTrue(
            is_experience_match(post_mixed),
            msg="Preferred 5+y GenAI clause must NOT fail discovery gate is_experience_match",
        )
        self.assertIsNone(
            campaign_profile_mismatch(post_mixed, self.ai_cfg),
            msg="Preferred 5+y GenAI clause must NOT fail final gate campaign_profile_mismatch",
        )

        post_after = (
            "Hiring Python Developer\n"
            "Good to have: Redis\n"
            "Mandatory: 7 years of Python experience\n"
            "Send CV to hr@co.com"
        )
        self.assertIsNotNone(campaign_profile_mismatch(post_after, self.ai_cfg))

    def test_bug06_advertised_role_sanitizes_fillers_and_instructions(self):
        self.assertEqual(advertised_role("Hiring AI Engineer", "Fallback"), "AI Engineer")
        self.assertEqual(advertised_role("Hiring Frontend Developer", "Fallback"), "Frontend Developer")
        self.assertEqual(
            advertised_role("We are hiring for a Python Backend Engineer", "Fallback"),
            "Python Backend Engineer",
        )
        self.assertEqual(advertised_role("Hiring now!", "Fallback"), "Fallback")
        self.assertEqual(advertised_role("Hiring for multiple positions", "Fallback"), "Fallback")
        self.assertEqual(
            advertised_role("Hiring: Python Developer. Send CV to recruiter@corp.test", "Fallback"),
            "Python Developer",
        )
        self.assertEqual(
            advertised_role("Hiring Python Developer, email resume to hr@company.test", "Fallback"),
            "Python Developer",
        )
        self.assertEqual(
            advertised_role(
                "We are looking for candidates with strong hands-on AI application development experience on GCP",
                "AI / Python Engineer",
            ),
            "AI / Python Engineer",
        )

    def test_role_classification_ordinary_headlines(self):
        cases = [
            ("Role: AI Engineer\nWeb: React, Node.js, TypeScript, HTML, CSS\nEmail: hr@co.com", "AI / Python Engineer"),
            ("Hiring AI Engineer\nWeb: React, Node.js, TypeScript, HTML, CSS\nEmail: hr@co.com", "AI / Python Engineer"),
            ("Role: Full Stack Developer\nGood to have: AI, LLM, LangChain\nEmail: hr@co.com", "Full Stack Engineer"),
            ("Hiring Full Stack Developer\nGood to have: AI, LLM, LangChain\nEmail: hr@co.com", "Full Stack Engineer"),
            ("Role: Frontend Developer\nPython, FastAPI, AI exposure\nEmail: hr@co.com", "Full Stack Engineer"),
            ("Hiring Frontend Developer\nPython, FastAPI, AI exposure\nEmail: hr@co.com", "Full Stack Engineer"),
            ("Role: Python Backend Engineer\nReact, TypeScript, Docker, AWS\nEmail: hr@co.com", "AI / Python Engineer"),
        ]
        for post, expected in cases:
            with self.subTest(post=post.splitlines()[0]):
                self.assertEqual(classify_role(post), expected)


class TestLinkedInCampaignResultEndToEnd(unittest.IsolatedAsyncioTestCase):
    def _settings(self, *, matched_outreach_enabled: bool = True):
        return SimpleNamespace(
            side_effects_enabled=True,
            matched_outreach_enabled=matched_outreach_enabled,
            linkedin_li_at="fake_cookie",
            telegram_bot_token="",
            telegram_chat_id="",
            headless=True,
            gemini_api_key="",
            resume_dir="resumes",
            account=lambda k: SimpleNamespace(session_key=f"naukri:session:{k}"),
        )

    async def test_bug01_outreach_disabled_returns_campaign_result(self):
        with patch("naukri_agent.linkedin.campaign.get_settings", return_value=self._settings(matched_outreach_enabled=False)):
            res = await run_campaign(dry_run=False, return_result=True)
        self.assertIsInstance(res, CampaignResult)
        self.assertEqual(res.status, "OUTREACH_DISABLED")
        self.assertTrue(res.ok)

    async def test_bug01_missing_gmail_creds_returns_campaign_result(self):
        with (
            patch("naukri_agent.linkedin.campaign.get_settings", return_value=self._settings()),
            patch.dict("os.environ", {"GMAIL_USER": "", "GMAIL_APP_PASSWORD": "", "GMAIL_APP_PASS": ""}, clear=False),
        ):
            res = await run_campaign(dry_run=False, return_result=True)
        self.assertIsInstance(res, CampaignResult)
        self.assertEqual(res.status, "AUTH_REQUIRED")
        self.assertFalse(res.ok)

    async def test_bug01_quota_exhausted_returns_campaign_result(self):
        fake_repo = MagicMock()
        fake_repo.load_session = AsyncMock(return_value=None)
        fake_repo.count_contacted_today = AsyncMock(return_value=20)
        with (
            patch("naukri_agent.linkedin.campaign.get_settings", return_value=self._settings()),
            patch.dict("os.environ", {"GMAIL_USER": "me@gmail.com", "GMAIL_APP_PASSWORD": "secret"}, clear=False),
            patch("naukri_agent.linkedin.campaign.ColdEmailer.verify_credentials", return_value=True),
            patch("naukri_agent.linkedin.campaign.Repository.create", new=AsyncMock(return_value=fake_repo)),
            patch("naukri_agent.linkedin.campaign.LinkedInHunter"),
        ):
            res = await run_campaign(daily_email_limit=20, dry_run=False, return_result=True)
        self.assertIsInstance(res, CampaignResult)
        self.assertEqual(res.status, "QUOTA_EXHAUSTED")
        self.assertTrue(res.ok)

    async def test_bug03_layout_changed_propagates_to_campaign_result(self):
        fake_repo = MagicMock()
        fake_repo.load_session = AsyncMock(return_value=None)
        fake_repo.count_contacted_today = AsyncMock(return_value=0)
        fake_hunter = MagicMock()
        fake_hunter.hunt_for_jobs = AsyncMock(side_effect=LayoutChangedError("containers vanished"))
        with (
            patch("naukri_agent.linkedin.campaign.get_settings", return_value=self._settings()),
            patch.dict("os.environ", {"GMAIL_USER": "me@gmail.com", "GMAIL_APP_PASSWORD": "secret"}, clear=False),
            patch("naukri_agent.linkedin.campaign.ColdEmailer.verify_credentials", return_value=True),
            patch("naukri_agent.linkedin.campaign.Repository.create", new=AsyncMock(return_value=fake_repo)),
            patch("naukri_agent.linkedin.campaign.LinkedInHunter", return_value=fake_hunter),
        ):
            res = await run_campaign(daily_email_limit=5, dry_run=False, return_result=True)
        self.assertIsInstance(res, CampaignResult)
        self.assertEqual(res.status, "LAYOUT_CHANGED")
        self.assertFalse(res.ok)

    def test_cli_exits_nonzero_on_auth_rate_limit_layout_or_failed(self):
        runner = CliRunner()
        fake_settings = SimpleNamespace(matched_outreach_enabled=True, side_effects_enabled=True)
        for status in ("AUTH_REQUIRED", "RATE_LIMITED", "LAYOUT_CHANGED", "FAILED"):
            with (
                patch("naukri_agent.cli._settings_only", return_value=fake_settings),
                patch("naukri_agent.cli.run_migrations", new=AsyncMock()),
                patch("naukri_agent.cli.close_pool", new=AsyncMock()),
                patch(
                    "naukri_agent.linkedin.campaign.run_campaign",
                    new=AsyncMock(return_value=CampaignResult(status=status, sent_count=0, error_detail="boom")),
                ),
            ):
                res = runner.invoke(app, ["campaign-linkedin", "--dry-run"])
            self.assertEqual(res.exit_code, EXIT_RUN_FAILED, msg=f"{status} must exit nonzero, got {res.output}")
            self.assertIn(status, res.output)


class TestLinkedInSmtpOutboxRepository(unittest.IsolatedAsyncioTestCase):
    def test_migration_0022_defines_outbox_table_and_statuses(self):
        from naukri_agent.db.migrations import MIGRATIONS

        versions = [v for v, _ in MIGRATIONS]
        self.assertIn("0022_linkedin_smtp_outbox", versions)
        sql = dict(MIGRATIONS)["0022_linkedin_smtp_outbox"]
        for token in (
            "linkedin_email_outbox",
            "PENDING",
            "SENDING",
            "SMTP_ACCEPTED",
            "DELIVERY_UNKNOWN",
            "REJECTED",
            "Asia/Kolkata",
        ):
            self.assertIn(token, sql)

    async def test_finalize_outbox_rejects_invalid_status(self):
        from naukri_agent.db.repository import Repository

        repo = Repository.__new__(Repository)
        repo.pool = MagicMock()
        with self.assertRaises(ValueError):
            await repo.finalize_outbox_email(1, "PENDING")

    async def test_mark_stale_outbox_unknown_parses_updated_count(self):
        from naukri_agent.db.repository import Repository

        repo = Repository.__new__(Repository)
        repo.pool = MagicMock()
        repo.pool.execute = AsyncMock(return_value="UPDATE 3")
        updated = await repo.mark_stale_outbox_unknown(15)
        self.assertEqual(updated, 3)


if __name__ == "__main__":
    unittest.main()
