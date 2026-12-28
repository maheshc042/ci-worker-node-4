"""
Unit tests for core components, filter engine, LinkedIn platform, and answers.
"""
import itertools
import re
import tempfile
import unittest
from pathlib import Path
from typing import ClassVar
from unittest.mock import AsyncMock, MagicMock, patch

from naukri_agent.config import AgentConfig
from naukri_agent.core.filters import FilterEngine
from naukri_agent.core.models import Job
from naukri_agent.naukri.chatbot import ChatbotHandler
from naukri_agent.naukri.parser import parse_salary_lpa
from naukri_agent.platforms.linkedin import (
    LinkedInPlatform,
)


class TestNaukriSalaryParser(unittest.TestCase):
    def test_documented_formats(self):
        self.assertEqual(parse_salary_lpa("12-18 Lacs PA"), (12.0, 18.0))
        self.assertEqual(parse_salary_lpa("Rs 8,00,000 - 12,00,000 PA"), (8.0, 12.0))
        self.assertEqual(parse_salary_lpa("50,000 - 1,00,000 P.A. monthly"), (6.0, 12.0))
        self.assertEqual(parse_salary_lpa("Not disclosed"), (None, None))
        self.assertEqual(parse_salary_lpa("7 LPA"), (7.0, None))

    def test_hourly_rates_fail_open(self):
        """Hourly rates are never annual salaries: None flows through the
        salary gate instead of a phantom 500 LPA pass."""
        self.assertEqual(parse_salary_lpa("Rs 500 per hour"), (None, None))
        self.assertEqual(parse_salary_lpa("1000/hour"), (None, None))

    def test_markerless_figures_fail_open(self):
        """Bonus/shares/equity fragments and bare ranges must not invent lakhs:
        sub-5 figures once wrong-rejected good jobs, large ones phantom-passed."""
        self.assertEqual(parse_salary_lpa("500 bonus"), (None, None))
        self.assertEqual(parse_salary_lpa("0.5% equity"), (None, None))
        self.assertEqual(parse_salary_lpa("6-10"), (None, None))
        self.assertEqual(parse_salary_lpa("2-5 years experience"), (None, None))
        self.assertEqual(parse_salary_lpa("10,000 joining bonus"), (None, None))


class TestPresubmitButtonGone(unittest.IsolatedAsyncioTestCase):
    def _engine(self):
        from unittest.mock import MagicMock

        from naukri_agent.core.run_policy import RunPolicy
        from naukri_agent.naukri.apply import ApplyEngine

        page = MagicMock()
        page.on = MagicMock()
        return ApplyEngine(
            page,
            MagicMock(),
            MagicMock(),
            policy=RunPolicy(dry_run=True, side_effects_enabled=False),
        )

    async def test_gone_when_no_button(self):
        from unittest.mock import AsyncMock, patch

        from naukri_agent.naukri import apply as apply_mod

        engine = self._engine()
        with patch.object(apply_mod, "first_visible", new=AsyncMock(return_value=None)):
            self.assertTrue(await engine._presubmit_button_gone())

    async def test_present_when_button_lingers(self):
        from unittest.mock import AsyncMock, MagicMock, patch

        from naukri_agent.naukri import apply as apply_mod

        engine = self._engine()
        with patch.object(
            apply_mod, "first_visible", new=AsyncMock(return_value=MagicMock())
        ):
            self.assertFalse(await engine._presubmit_button_gone())

    async def test_exception_fails_closed(self):
        from unittest.mock import AsyncMock, patch

        from naukri_agent.naukri import apply as apply_mod

        engine = self._engine()
        with patch.object(
            apply_mod,
            "first_visible",
            new=AsyncMock(side_effect=RuntimeError("detached")),
        ):
            self.assertFalse(await engine._presubmit_button_gone())


class TestJdExperienceExtractor(unittest.TestCase):
    def test_bands(self):
        from naukri_agent.naukri.parser import extract_jd_experience as e

        self.assertEqual(
            e("We need 6-8 years of experience in Python.\nGood team."), (6.0, 8.0))
        self.assertEqual(e("Experience: 2-4 Yrs\nLocation: Bangalore"), (2.0, 4.0))
        self.assertEqual(e("5+ years of experience required"), (5.0, None))

    def test_traps(self):
        from naukri_agent.naukri.parser import extract_jd_experience as e

        # Establishment year is not tenure; headcount is not tenure.
        self.assertEqual(
            e("Year of establishment: 2019\nWe need 2 years experience"), (2.0, 2.0))
        self.assertEqual(e("We have 8-10 openings across teams"), (None, None))
        self.assertEqual(e("Great culture, free lunch"), (None, None))
        self.assertEqual(e(""), (None, None))

    def test_identical_high_bands_fail_open(self):
        from naukri_agent.naukri.parser import extract_jd_experience as e
        from naukri_agent.naukri.parser import parse_experience as p

        # "24-24" is headcount, never tenure; genuine bands intact.
        self.assertEqual(p("24-24"), (None, None))
        self.assertEqual(p("12-12"), (None, None))
        self.assertEqual(p("3-8 Yrs"), (3.0, 8.0))
        self.assertEqual(p("12 years"), (12.0, 12.0))
        self.assertEqual(
            e("We have 24-24 openings for experienced staff"), (None, None))


class TestSpelledOutSeniority(unittest.TestCase):
    def test_spelled_out_levels_read_senior(self):
        from naukri_agent.core.filters import _title_suggests_senior

        self.assertTrue(_title_suggests_senior("Software Development Engineer 4"))
        self.assertFalse(_title_suggests_senior("Software Development Engineer II - Fullstack"))
        self.assertFalse(_title_suggests_senior("Software Development Engineer in Test"))

    def test_unified_profiles_exclude_core_ml(self):
        cfg = AgentConfig.load()
        for meth in ("get_unified_instahyre_profile",
                     "get_unified_cutshort_profile",
                     "get_unified_hiringcafe_profile",
                     "get_unified_wellfound_profile"):
            profile = getattr(cfg, meth)()
            engine = FilterEngine(profile.filters_for("recommended"))

            def decision(title, engine=engine):
                return engine.evaluate_card(Job(
                    job_id="t", title=title, company="C",
                    location="Bengaluru", url="http://test.com", platform="x"))

            for blocked in ("ML Engineer", "Data Scientist",
                            "Software Engineer- Scala Developer",
                            "Software Engineer (Sugar CRM)"):
                self.assertFalse(decision(blocked).passed, f"{meth}: {blocked}")
            for wanted in ("AI Engineer", "Full Stack Developer",
                           "Data Engineer", "QA Automation Engineer",
                           "DevOps Engineer"):
                self.assertTrue(decision(wanted).passed, f"{meth}: {wanted}")

    def test_unified_profiles_allow_ai_ml_application_titles(self):
        # Runs 633/641: bare "ml" (and the "ml engineer"/"ml developer"
        # phrases) token-matched "AI/ML" application titles the combined
        # include lists deliberately want ('ai ml'/'ai/ml'), and exclude-first
        # ordering made those include entries dead. The exclude set must keep
        # "machine learning" only; pure-ML titles ("ML Engineer") reject at
        # the include gate instead.
        cfg = AgentConfig.load()
        for meth in ("get_unified_instahyre_profile",
                     "get_unified_cutshort_profile",
                     "get_unified_hiringcafe_profile",
                     "get_unified_wellfound_profile"):
            profile = getattr(cfg, meth)()
            rules = profile.filters_for("recommended")
            self.assertNotIn("ml", rules.title_must_exclude_any, meth)
            self.assertNotIn("ml engineer", rules.title_must_exclude_any, meth)
            self.assertNotIn("ml developer", rules.title_must_exclude_any, meth)
            self.assertIn("machine learning", rules.title_must_exclude_any, meth)
            engine = FilterEngine(rules)

            def decision(title, engine=engine):
                return engine.evaluate_card(Job(
                    job_id="t", title=title, company="C",
                    location="Bengaluru", url="http://test.com", platform="x"))

            for ai_ml in ("AI/ML Engineer",
                          "AI ML Engineer",
                          "AI / ML / Python Developer",
                          "Senior AI/ML Engineer (LLM, Python)",
                          "Mid-Level Backend, Data & ML Developer",
                          "Associate Lead - AI/ML Engineer"):
                self.assertTrue(decision(ai_ml).passed, f"{meth}: {ai_ml}")
            pure_ml = ("ML Engineer", "ML Developer",
                       "Machine Learning Engineer",
                       "Advanced Machine Learning Engineer")
            if meth == "get_unified_hiringcafe_profile":
                # The hiringcafe include set deliberately contains the bare
                # term "developer" (broad aggregator scope), so a pure
                # "ML Developer" title passes its include gate. Accepted
                # trade-off: no 'ml'-family reject recorded in runs >= 630.
                pure_ml = tuple(t for t in pure_ml if t != "ML Developer")
            for pure in pure_ml:
                self.assertFalse(decision(pure).passed, f"{meth}: {pure}")


class TestRoleHeadCheck(unittest.TestCase):
    def _decision(self, title):
        cfg = AgentConfig.load()
        ai_profile = next(p for p in cfg.profiles if "AI" in p.name)
        engine = FilterEngine(ai_profile.filters_for("recommended"))
        return engine.evaluate_card(Job(
            job_id="t", title=title, company="C", location="Bengaluru",
            url="http://test.com", platform="naukri"))

    def test_non_tech_head_with_garnish_blocked(self):
        for title in ["HR Analyst (Python)", "Operations Executive (SQL)",
                      "Marketing Specialist (Python)"]:
            self.assertFalse(self._decision(title).passed, title)

    def test_breadth_heads_untouched(self):
        # Software/AI/analyst-engineering heads pass with or without garnish;
        # non-technical heads still fail. Data-engineering and analytics titles
        # are in scope now that the profile covers the Python/SQL data plumbing
        # this resume can defend (it still excludes BI/warehouse tooling).
        for title in ["Business Analyst (Python)",
                      "AI Engineer", "AI Engineer (Python, Remote)",
                      "Data Analyst", "Analytics Engineer"]:
            decision = self._decision(title)
            self.assertTrue(decision.passed, f"{title}: {decision.reason}")
        self.assertFalse(self._decision("Business Intelligence Analyst").passed)


class TestDetailStageRegate(unittest.TestCase):
    def _engine(self):
        cfg = AgentConfig.load()
        ai_profile = next(p for p in cfg.profiles if "AI" in p.name)
        return FilterEngine(
            ai_profile.filters_for("recommended"),
            candidate=ai_profile.to_candidate_profile(cfg))

    def _job(self, title, description, min_exp, max_exp):
        return Job(
            job_id="t", title=title, company="C", location="Bengaluru",
            url="http://test.com", platform="naukri", description=description,
            min_experience=min_exp, max_experience=max_exp,
            experience_imputed=False)

    def test_jd_senior_band_regates(self):
        # Card said junior, JD demands senior: detail stage must reject so
        # the slot is not spent on a guaranteed recruiter reject.
        job = self._job("Python Developer", "We need 6-8 years of experience.",
                        2.0, 4.0)
        job.min_experience, job.max_experience = 6.0, 8.0
        decision = FilterEngine._experience_verdict(
            self._engine(), job, job.title.lower())
        self.assertIsNotNone(decision)
        self.assertFalse(decision.passed)

    def test_unchanged_numbers_idempotent(self):
        # Same numbers as card phase: verdict must reproduce the card pass.
        engine = self._engine()
        job = self._job("Python Developer", "We need 2-4 years of experience.",
                        2.0, 4.0)
        self.assertTrue(engine.evaluate_card(job).passed)
        self.assertTrue(engine.evaluate_detail(job).passed)


class TestChatbotBlindExit(unittest.IsolatedAsyncioTestCase):
    async def test_drawer_open_no_question_sets_error(self):
        """Blind exit with the drawer still open must carry a diagnostic
        error, not a silent break that surfaces as generic 'no submission
        confirmation' downstream."""
        from unittest.mock import AsyncMock, MagicMock, patch

        from naukri_agent.core.run_policy import RunPolicy
        from naukri_agent.naukri import chatbot as cb_mod

        page = MagicMock()
        handler = cb_mod.ChatbotHandler(
            page, MagicMock(), RunPolicy(dry_run=True, side_effects_enabled=False))
        handler._current_question = AsyncMock(return_value=None)
        handler.is_open = AsyncMock(return_value=True)
        with (
            patch.object(cb_mod, "first_visible", new=AsyncMock(return_value=None)),
            patch.object(cb_mod, "dismiss_overlays", new=AsyncMock()),
        ):
            result = await handler.run()
        self.assertFalse(result.completed)
        self.assertIsNotNone(result.error)
        self.assertIn("unknown widget", result.error)
        self.assertEqual(result.unanswered, [])


class TestFilterEngine(unittest.TestCase):
    def setUp(self):
        self.cfg = AgentConfig.load()
        self.fs_profile = next(p for p in self.cfg.profiles if "Full Stack" in p.name)
        self.ai_profile = next(p for p in self.cfg.profiles if "AI" in p.name)

    def test_title_hyphen_normalization(self):
        """Verify that titles with spaces around hyphens match target rules."""
        engine = FilterEngine(self.fs_profile.filters_for("recommended"))
        job = Job(
            job_id="test-1",
            title="Full - Stack Engineer",
            company="Test Corp",
            location="Bengaluru",
            url="http://test.com",
            platform="instahyre",
        )
        decision = engine.evaluate_card(job)
        self.assertTrue(decision.passed, f"Failed with reason: {decision.reason}")

    def test_title_underscore_normalization(self):
        """Run 619: Naukri posted 'Full_stack_developer' — word-boundary
        matching treats '_' as a word char, so 'full stack' never matched and
        the job was filtered by both profiles. Collapsing '_' to space must
        let include terms AND block terms see the real tokens."""
        engine = FilterEngine(self.fs_profile.filters_for("recommended"))

        def decide(title: str):
            return engine.evaluate_card(
                Job(
                    job_id=f"test-us-{title}",
                    title=title,
                    company="Test Corp",
                    location="Bengaluru",
                    url="http://test.com",
                    platform="naukri",
                )
            )

        decision = decide("Full_stack_developer")
        self.assertTrue(
            decision.passed,
            f"underscore-mangled full stack title failed: {decision.reason}",
        )
        for title in ("Java_Developer", "Intern_developer", "BPO_Associate"):
            decision = decide(title)
            self.assertFalse(
                decision.passed,
                f"underscore-mangled blocked term '{title}' leaked through",
            )

    def test_software_development_engineer_equivalence(self):
        """Verify SDE 1 and SDE 2 titles pass filter gates."""
        engine = FilterEngine(self.fs_profile.filters_for("recommended"))
        for title in [
            "Software Development Engineer 1",
            "Software Development Engineer 2",
            "Software Development Engineer in Test",
            "QA Automation Engineer",
            "Implementation Engineer",
        ]:

            job = Job(
                job_id=f"test-{title}",
                title=title,
                company="Amazon",
                location="Bengaluru",
                url="http://test.com",
                platform="instahyre",
            )
            decision = engine.evaluate_card(job)
            self.assertTrue(decision.passed, f"{title} failed with reason: {decision.reason}")

    def test_compound_and_hybrid_title_refinements(self):
        """Verify surgical handling for compound/hybrid titles:
        1. 'Junior Data Scientist - GenAI & Agentic AI' passes AI profile.
        2. Pure 'Data Scientist' is rejected by AI profile.
        3. 'Backend engineer(Python/Golang)' passes AI profile.
        4. Pure 'Golang System Developer' is rejected by AI profile.
        5. 'AI Product Engineer' passes AI profile.
        6. 'Engineer II, Software Test' passes FS profile.
        7. 'Software Engineer, Test Engineering' passes FS profile.
        8. 'Production Support Engineer' is rejected.
        9. 'Fullstack Mobile Engineer (React Native + NodeJS)' is rejected.
        """
        from naukri_agent.core.models import SkipReason
        ai_engine = FilterEngine(self.ai_profile.filters_for("recommended"))
        fs_engine = FilterEngine(self.fs_profile.filters_for("recommended"))

        def make_job(title):
            return Job(job_id=f"test-{title}", title=title, company="Test", location="Bengaluru", url="http://test.com", platform="naukri")

        # 1. GenAI data scientist override
        d = ai_engine.evaluate_card(make_job("Junior Data Scientist - GenAI & Agentic AI"))
        self.assertTrue(d.passed, f"GenAI data scientist failed: {d.reason} {d.detail}")

        # 2. Pure data scientist rejected
        d = ai_engine.evaluate_card(make_job("Data Scientist"))
        self.assertFalse(d.passed)
        self.assertEqual(d.reason, SkipReason.FILTER_TITLE)

        # 3. Python/Golang compound backend passes
        d = ai_engine.evaluate_card(make_job("Backend engineer(Python/Golang)"))
        self.assertTrue(d.passed, f"Python/Golang failed: {d.reason} {d.detail}")

        # 4. Pure Golang rejected
        d = ai_engine.evaluate_card(make_job("Golang System Developer"))
        self.assertFalse(d.passed)
        self.assertEqual(d.reason, SkipReason.FILTER_TITLE)

        # 5. AI Product Engineer passes
        d = ai_engine.evaluate_card(make_job("AI Product Engineer"))
        self.assertTrue(d.passed, f"AI Product Engineer failed: {d.reason} {d.detail}")

        # 6 & 7. Inverted test engineering passes
        d = fs_engine.evaluate_card(make_job("Engineer II, Software Test"))
        self.assertTrue(d.passed, f"Software Test failed: {d.reason} {d.detail}")
        d = fs_engine.evaluate_card(make_job("Software Engineer, Test Engineering"))
        self.assertTrue(d.passed, f"Test Engineering failed: {d.reason} {d.detail}")

        # 8. Production Support Engineer rejected
        d = fs_engine.evaluate_card(make_job("Production Support Engineer"))
        self.assertFalse(d.passed)
        self.assertEqual(d.reason, SkipReason.FILTER_TITLE)

        # 9. Fullstack Mobile Engineer rejected
        d = fs_engine.evaluate_card(make_job("Fullstack Mobile Engineer (React Native + NodeJS)"))
        self.assertFalse(d.passed)
        self.assertEqual(d.reason, SkipReason.FILTER_TITLE)

        # 10. Qualcomm abbreviated SW TEST passes
        d = fs_engine.evaluate_card(make_job("Engineer I - SW TEST"))
        self.assertTrue(d.passed, f"SW TEST failed: {d.reason} {d.detail}")

        # 11. EY Gen AI Cloud Developer passes on AI profile and is rejected on FS profile
        d_ai = ai_engine.evaluate_card(make_job("Gen AI Developer - AWS Cloud"))
        self.assertTrue(d_ai.passed, f"EY Gen AI Developer failed on AI: {d_ai.reason}")
        d_fs = fs_engine.evaluate_card(make_job("Gen AI Developer - AWS Cloud"))
        self.assertFalse(d_fs.passed, "EY Gen AI Developer must be rejected by FS to protect resume alignment")
        self.assertEqual(d_fs.reason, SkipReason.FILTER_TITLE)

        # 12. Techvalens Python + React Developer (AI/ML) passes on AI and rejected on FS
        d_ai = ai_engine.evaluate_card(make_job("Python + React Developer (AI/ML)"))
        self.assertTrue(d_ai.passed, f"Techvalens failed on AI: {d_ai.reason}")
        d_fs = fs_engine.evaluate_card(make_job("Python + React Developer (AI/ML)"))
        self.assertFalse(d_fs.passed, "Techvalens must be rejected by FS to prevent sending wrong resume")
        self.assertEqual(d_fs.reason, SkipReason.FILTER_TITLE)

        # 13. Leading Client Python Full-Stack AI Engineer is a hybrid role — passes on both AI and FS
        d_ai = ai_engine.evaluate_card(make_job("Python Full-Stack AI Engineer"))
        self.assertTrue(d_ai.passed, f"Python Full-Stack AI failed on AI: {d_ai.reason}")
        d_fs = fs_engine.evaluate_card(make_job("Python Full-Stack AI Engineer"))
        self.assertTrue(d_fs.passed, f"Python Full-Stack AI hybrid should pass on FS: {d_fs.reason} {d_fs.detail}")

        # 14. Softmaji AI Solutions Engineer passes on AI profile and rejected on FS
        d_ai = ai_engine.evaluate_card(make_job("AI Solutions Engineer"))
        self.assertTrue(d_ai.passed, f"AI Solutions Engineer failed on AI: {d_ai.reason}")
        d_fs = fs_engine.evaluate_card(make_job("AI Solutions Engineer"))
        self.assertFalse(d_fs.passed, "AI Solutions Engineer must be rejected by FS")
        self.assertEqual(d_fs.reason, SkipReason.FILTER_TITLE)

        # 15. Intel Software Application Development Engineer passes
        d = fs_engine.evaluate_card(make_job("Software Application Development Engineer"))
        self.assertTrue(d.passed, f"Software Application Development Engineer failed: {d.reason} {d.detail}")

        # 16. Cloud Support Engineer passes
        d = fs_engine.evaluate_card(make_job("Cloud Support Engineer | AWS"))
        self.assertTrue(d.passed, f"Cloud Support Engineer failed: {d.reason} {d.detail}")

        # 17. AWS Cloud Support Associate passes
        d = fs_engine.evaluate_card(make_job("AWS Cloud Support Associate"))
        self.assertTrue(d.passed, f"AWS Cloud Support Associate failed: {d.reason} {d.detail}")

        # 18. Technical Support / Desktop Support rejected
        d = fs_engine.evaluate_card(make_job("Technical Support Engineer"))
        self.assertFalse(d.passed)
        self.assertEqual(d.reason, SkipReason.FILTER_TITLE)

        # 19. Equifax Software Engineer II passes on FS profile and is rejected by AI profile
        d_fs = fs_engine.evaluate_card(make_job("Software Engineer II"))
        self.assertTrue(d_fs.passed, f"Software Engineer II failed on FS: {d_fs.reason}")
        d_ai = ai_engine.evaluate_card(make_job("Software Engineer II"))
        self.assertFalse(d_ai.passed, "Generic Software Engineer II must be rejected by AI profile to ensure FS resume is sent")
        self.assertEqual(d_ai.reason, SkipReason.FILTER_TITLE)

        # 20. Member of Technical Staff / MTS 1 passes
        d = fs_engine.evaluate_card(make_job("Member of Technical Staff - MTS 1"))
        self.assertTrue(d.passed, f"MTS failed: {d.reason} {d.detail}")

    def test_seniority_title_blocklist_removed_low_band_passes(self):
        """Run-605 gap fix: 'senior'/'sr.'/'sr'/'staff' left the title
        blocklists (FS + AI profiles and all unified platform sets). A
        senior/staff titled job that states an explicitly low band must now
        be judged by include + experience gates, not the title string.

        Run 605 killed "Staff Software Engineer (AI Evals)" despite its
        2-4y band; the same removal unblocks "Senior Python Developer" with
        a junior band. Seniority is enforced downstream by same run."""
        cases = [
            (self.fs_profile, "Staff Software Engineer (AI Evals)", 2.0, 4.0),
            (self.ai_profile, "Senior Python Developer", 1.0, 3.0),
            (self.ai_profile, "Sr. QA Automation Engineer", 1.5, 3.0),
        ]
        for profile, title, lo, hi in cases:
            engine = FilterEngine(profile.filters_for("recommended"))
            job = Job(
                job_id=f"test-lowband-seniority-{title}",
                title=title,
                company="Test Corp",
                location="Bengaluru",
                url="http://test.com",
                platform="naukri",
                min_experience=lo,
                max_experience=hi,
            )
            decision = engine.evaluate_card(job)
            self.assertTrue(
                decision.passed,
                f"{profile.name}: {title!r} must pass with band {lo}-{hi}; "
                f"blocked by {decision.reason}",
            )

    def test_unbanded_seniority_title_still_rejected_after_imputation(self):
        """Guard rail for the blocklist removal: with no stated band, senior/
        staff titles must still be rejected. The orchestrator calls
        impute_seniority() before FilterEngine.evaluate_card(); verify that
        composed flow mirrors the real pipeline (run-424 SDE-4 regression)."""
        from naukri_agent.core.filters import impute_seniority
        from naukri_agent.core.models import SkipReason

        engine = FilterEngine(self.fs_profile.filters_for("recommended"))
        for title in (
            "Senior Software Engineer",
            "Staff Software Engineer (AI Evals)",
        ):
            job = Job(
                job_id=f"test-unbanded-seniority-{title}",
                title=title,
                company="Test Corp",
                location="Bengaluru",
                url="http://test.com",
                platform="naukri",
            )
            self.assertTrue(impute_seniority(job), f"no band imputed for {title!r}")
            decision = engine.evaluate_card(job)
            self.assertFalse(
                decision.passed,
                f"un-banded {title!r} slipped through the 3.5y ceiling",
            )
            self.assertEqual(decision.reason, SkipReason.FILTER_EXPERIENCE)

    def test_fullstack_blocks_unrelated_backend_stacks(self):
        """Run 591 applied to Sugar CRM and Scala roles.

        Both titles cleared the generic "software engineer" include rule but
        the work is a different hiring pool: SugarCRM is PHP/Salesforce-family
        and Scala is a JVM track. Blocked stacks are already excluded by name
        (php, java, salesforce), so these belong in the same list. Boundary-safe
        matching must keep "JavaScript"/"Scalable" unaffected."""
        engine = FilterEngine(self.fs_profile.filters_for("recommended"))

        def passes(title: str) -> bool:
            job = Job(
                job_id=f"test-fs-{title}",
                title=title,
                company="Test Corp",
                location="Bengaluru",
                url="http://test.com",
                platform="naukri",
            )
            return engine.evaluate_card(job).passed

        for title in ("Software Engineer (Sugar CRM)", "Software Engineer- Scala Developer"):
            self.assertFalse(passes(title), f"{title} should be blocked")
        for title in (
            "Full Stack Developer Web & Backend Applications",
            "JavaScript Developer",
            "Scalable Backend Engineer",
        ):
            self.assertTrue(passes(title), f"{title} should still pass")
        # Support-desk titles use the same words but are a different hiring
        # pool; the include list no longer contains support phrases, and the
        # exclude list guards "customer success" explicitly.
        self.assertFalse(passes("Developer Support Engineer"), "support desk titles are junk")

    def test_ai_profile_breadth_policy(self):
        """Product policy: the AI profile targets AI-application, backend, and
        every adjacent software family this resume can defend.

        The resume is a Python/FastAPI + Postgres/Redis + Docker/AWS/GitHub
        Actions engineer with RAG/LLM application work. That supports backend,
        data-engineering/SQL, QA-automation, DevOps/cloud/platform/SRE and
        integration/FDE titles, so those are experience-gated inclusions. Core
        ML (model training, CV, NLP research, MLOps), tool-only BI/warehouse,
        RPA, support, UX, mobile and foreign stacks stay excluded."""
        engine = FilterEngine(self.ai_profile.filters_for("recommended"))

        def passes(title: str) -> bool:
            job = Job(
                job_id=f"test-ai-{title}",
                title=title,
                company="Test Corp",
                location="Bengaluru",
                url="http://test.com",
                platform="naukri",
            )
            return engine.evaluate_card(job).passed

        for title in [
            "AI Engineer",
            "AI Engineer (Python, Remote)",
            "GenAI Engineer",
            "LLM Engineer",
            "AI Backend Developer",
            "Python Backend Developer",
            "Python Developer",
            "Forward Deployed Engineer",
            # Adjacent families the resume genuinely supports. QA is limited
            # to automation: manual-QA titles are not backed by the resume
            # (pytest/Playwright/Selenium only).
            "QA Automation Engineer",
            "SDET",
            "Automation Test Engineer",
            "Test Automation Engineer",
            "Data Engineer",
            "Data Analyst",
            "Analytics Engineer",
            "Data Analytics Executive",
            "DevOps Engineer",
            "Cloud Engineer",
            "Platform Engineer",
            "Site Reliability Engineer",
            # Generic "integration engineer" moved to the FS profile only
            # (2026-10 title-division cleanup); bare platform/cloud remains
            # AI-side, but "Platform & Integration Engineer" without any
            # platform/cloud/python phrase is now an FS claim.
            "Database Developer",
            "SQL Developer",
        ]:
            self.assertTrue(passes(title), f"{title!r} must pass the AI profile")

        for title in [
            "Machine Learning Engineer",
            "Senior Machine Learning Engineer",
            "ML Engineer",
            "ML Developer",
            "NLP Engineer",
            "Computer Vision Engineer",
            "Prompt Engineer",
            "Technical Support Engineer",
            "Product Support Executive",
            "Customer Success Engineer",
            "UX Designer - AI Native",
            "Research Associate",
            "RPA Developer",
            "MLOps Engineer",
            "Data Scientist",
            "AI Researcher",
            "Research Scientist",
            "Business Intelligence Analyst",
            "Associate",
            "Android Developer",
            # Title-division cleanup (2026-10): generic SW-eng families live
            # on the FS profile only; the AI list passes them only when an
            # AI/Python/QA/data phrase also appears. (MERN/mean/full stack/
            # software engineer/sde etc. were previously duplicated.)
            "Backend Developer - Java",
            "MERN Stack Developer",
            "Mean Stack Developer",
            "Full Stack Developer",
            "Web Developer",
            "Software Engineer",
            "SDE 1",
            "Founding Engineer",
            "Associate Software Engineer",
        ]:
            self.assertFalse(passes(title), f"{title!r} must be excluded from the AI profile")

    def test_disjoint_specialization_blocks(self):
        """Verify that strictly non-relevant roles remain blocked."""
        engine = FilterEngine(self.fs_profile.filters_for("recommended"))
        for blocked_title in [
            "Data Scientist",
            "Fullstack Developer - .NET",
            "SDET II (ETL Testing)",
            "SDET - 1 (Java)",
            "Security Engineer I",
        ]:
            job = Job(
                job_id=f"test-blocked-{blocked_title}",
                title=blocked_title,
                company="Block Corp",
                location="Bengaluru",
                url="http://test.com",
                platform="instahyre",
            )
            decision = engine.evaluate_card(job)
            self.assertFalse(decision.passed, f"{blocked_title} should have been blocked!")

    def test_dotnet_family_blocks(self):
        """Dotnet-family frameworks (Blazor/Razor/ASP.NET) must hit the same
        block as '.NET' — run 377 applied to a Blazor senior role."""
        engine = FilterEngine(self.fs_profile.filters_for("recommended"))
        for blocked_title in [
            "Senior Software Engineer - Blazor",
            "Backend Developer (ASP.NET Core)",
            "Software Engineer - Razor Components",
            "Full Stack MVC.NET Developer",
            "VB.NET Developer",
        ]:
            job = Job(
                job_id=f"test-dotnet-{blocked_title}",
                title=blocked_title,
                company="Block Corp",
                location="Bengaluru",
                url="http://test.com",
                platform="naukri",
            )
            decision = engine.evaluate_card(job)
            self.assertFalse(decision.passed, f"{blocked_title} should have been blocked!")

    def test_adjacent_family_uses_general_experience_gate(self):
        """QA/DevOps/data roles are experience-gated, not family-capped.

        The candidate has ~3y total software tenure, so a 2-4y adjacent role is
        a defensible shortlist (recruiter view: Python/SQL/Docker/AWS/CI all
        transfer). A 6-9y requisition still reads senior and must be rejected by
        the general gates on every profile — all platforms share FilterEngine,
        so the behaviour holds by construction.
        """
        for prof in (self.fs_profile, self.ai_profile):
            engine = FilterEngine(prof.filters_for("recommended"))

            def decision(title, lo, hi, engine=engine):
                return engine.evaluate_card(Job(
                    job_id="test-family-gate",
                    title=title,
                    company="Test Corp",
                    location="Bengaluru",
                    url="http://test.com",
                    platform="linkedin",
                    min_experience=lo,
                    max_experience=hi,
                ))

            for title in ("QA Automation Engineer", "DevOps Engineer",
                          "Site Reliability Engineer"):
                ok = decision(title, 2.0, 4.0)
                self.assertTrue(
                    ok.passed,
                    f"{prof.name}: {title} at 2-4y must pass, got {ok.reason}",
                )
                senior = decision(title, 6.0, 9.0)
                self.assertFalse(
                    senior.passed,
                    f"{prof.name}: {title} at 6-9y must be rejected",
                )

            # 2026-10-23 profile division: data-family titles map to the AI /
            # Python profile only. The Full-Stack profile rejects them by
            # title; the AI profile experience-gates them like any adjacent
            # family (2-4y shortlists, 6-9y senior rejects).
            if "AI" in prof.name:
                ok = decision("Data Engineer", 2.0, 4.0)
                self.assertTrue(
                    ok.passed,
                    f"{prof.name}: Data Engineer at 2-4y must pass, got {ok.reason}",
                )
                self.assertFalse(
                    decision("Data Engineer", 6.0, 9.0).passed,
                    f"{prof.name}: Data Engineer at 6-9y must be rejected",
                )
            else:
                ok = decision("Data Engineer", 2.0, 4.0)
                self.assertFalse(
                    ok.passed,
                    f"{prof.name}: Data Engineer is AI-profile-only and must be "
                    f"title-rejected, got {ok.reason}",
                )

    def test_strategist_titles_blocked(self):
        """Strategy/advisory titles are not engineering even with an AI
        prefix (run 430 applied to an AI Activation Strategist)."""
        for prof in (self.fs_profile, self.ai_profile):
            engine = FilterEngine(prof.filters_for("recommended"))
            job = Job(
                job_id="test-strategist",
                title="AI Activation Strategist",
                company="Test Corp",
                location="Bengaluru",
                url="http://test.com",
                platform="naukri",
            )
            decision = engine.evaluate_card(job)
            self.assertFalse(
                decision.passed,
                f"{prof.name}: Strategist title must be rejected, got {decision.reason}",
            )

    def test_ai_ml_compound_titles_pass_ai_profile(self):
        """Bare 'ml' in the AI/Python exclude list blocked 'Ai ML Engineer'
        (run 613) before the include gate could accept it. AI-ML compounds
        must pass the AI profile; pure-ML titles stay out via the include
        list, and Full Stack keeps rejecting every dedicated-AI title."""
        from naukri_agent.core.models import Job, SkipReason

        engine = FilterEngine(self.ai_profile.filters_for("recommended"))
        for title in ("Ai ML Engineer", "AI/ML Engineer", "Full Stack AI/ML Engineer"):
            job = Job(
                job_id=f"test-aiml-{title}",
                title=title,
                company="Test Corp",
                location="Bengaluru",
                url="http://test.com",
                platform="naukri",
            )
            decision = engine.evaluate_card(job)
            self.assertNotEqual(
                decision.reason,
                SkipReason.FILTER_TITLE,
                f"AI profile: '{title}' must not be title-rejected",
            )
            self.assertTrue(
                decision.passed,
                f"AI profile: '{title}' must be accepted, got {decision.reason}",
            )

        for title in ("ML Engineer", "ML Developer", "Machine Learning Engineer"):
            job = Job(
                job_id=f"test-pureml-{title}",
                title=title,
                company="Test Corp",
                location="Bengaluru",
                url="http://test.com",
                platform="naukri",
            )
            decision = engine.evaluate_card(job)
            self.assertFalse(
                decision.passed,
                f"AI profile: pure '{title}' must be rejected",
            )
            self.assertEqual(
                decision.reason,
                SkipReason.FILTER_TITLE,
                f"AI profile: pure '{title}' must fail the title gate, got {decision.reason}",
            )

        fs_engine = FilterEngine(self.fs_profile.filters_for("recommended"))
        job = Job(
            job_id="test-aiml-fs",
            title="AI/ML Engineer",
            company="Test Corp",
            location="Bengaluru",
            url="http://test.com",
            platform="naukri",
        )
        decision = fs_engine.evaluate_card(job)
        self.assertFalse(
            decision.passed,
            "Full Stack must keep rejecting dedicated-AI titles (division rule)",
        )
        self.assertEqual(decision.reason, SkipReason.FILTER_TITLE)


    def test_creative_roles_blocked(self):
        """Graphics/game/creator roles hire portfolios, not engineering tenure
        (run 391 applied to a 2d/3d senior role and an AI Artist posting)."""
        for prof in (self.fs_profile, self.ai_profile):
            engine = FilterEngine(prof.filters_for("recommended"))
            for blocked_title in [
                "Software Developer 2d/3d - Senior",
                "AI Artist",
                "Unity Developer",
            ]:
                job = Job(
                    job_id=f"test-creative-{blocked_title}",
                    title=blocked_title,
                    company="Block Corp",
                    location="Bengaluru",
                    url="http://test.com",
                    platform="naukri",
                )
                decision = engine.evaluate_card(job)
                self.assertFalse(
                    decision.passed,
                    f"{prof.name}: {blocked_title} should have been blocked!",
                )




class TestDescriptionMetadata(unittest.TestCase):
    def test_cf_cookie_strip_keeps_logins(self):
        """Poisoned Cloudflare cookies must be stripped on restore while
        site logins persist (runs 457/458 looped on a tainted session)."""
        from naukri_agent.browser.manager import _strip_cf_cookies

        state = {"cookies": [
            {"name": "cf_clearance"}, {"name": "__cf_bm"},
            {"name": "li_at"}, {"name": "JSESSIONID"},
        ]}
        out = _strip_cf_cookies(state)
        self.assertEqual(
            [c["name"] for c in out["cookies"]], ["li_at", "JSESSIONID"]
        )
        self.assertIsNone(_strip_cf_cookies(None))

    def test_generic_intake_inboxes_ignored(self):
        """hrintern/careers/jobs inboxes never convert; named recruiters pass."""
        from naukri_agent.core.models import extract_description_metadata

        _links, emails = extract_description_metadata(
            "Apply now. Contact hrintern@corp.com or careers@corp.com or "
            "jobs@corp.com. Recruiter: pooja.roy@esolglobal.com"
        )
        self.assertEqual(emails, ["pooja.roy@esolglobal.com"])


class TestRunSummary(unittest.TestCase):
    def test_platform_only_breakdown_with_forensics(self):
        """Summary shows per-platform (never per-profile) lines carrying
        scraped + plan-rejected counts, so a 0/0/0 platform is self-explanatory."""
        from naukri_agent.core.models import RunStats
        from naukri_agent.notify.notifier import format_run_summary

        stats = RunStats()
        stats.bump("AI / Python Engineer", "scraped", 10, platform="naukri")
        stats.bump("AI / Python Engineer", "plan_rejected", 6, platform="naukri")
        stats.bump("AI / Python Engineer", "applied", 3, platform="naukri")
        body = format_run_summary(stats, duration_s=60, run_id=1)
        self.assertNotIn("PER-PROFILE", body)
        self.assertIn("PER-PLATFORM", body)
        self.assertIn("10 scraped", body)
        self.assertIn("6 plan-rejected", body)


class TestLinkedInPlatform(unittest.TestCase):
    def setUp(self):
        self.cfg = AgentConfig.load()
        self.platform = LinkedInPlatform(
            MagicMock(), MagicMock(), MagicMock(), MagicMock(), MagicMock(), config=self.cfg
        )

    def test_default_and_config_days(self):
        """LinkedIn platform should default to 1 day (24h freshness) from config."""
        self.assertEqual(self.platform.days, 1)

    def test_search_url_freshness_parameter(self):
        """Verify search URLs contain f_TPR=r86400 (1 day default) and f_TPR=r604800 (7 days)."""
        ai_prof = next(p for p in self.cfg.profiles if "AI" in p.name)
        fs_prof = next(p for p in self.cfg.profiles if "Full Stack" in p.name)

        url_1d = self.platform._get_search_url(ai_prof)
        self.assertIn("f_TPR=r86400", url_1d)
        self.assertIn("f_AL=true", url_1d)
        self.assertIn("f_E=2%2C3", url_1d)

        url_7d = self.platform._get_search_url(fs_prof, days=7)
        self.assertIn("f_TPR=r604800", url_7d)

    def test_suitability_requires_stack_overlap(self):
        """A bare 'Software Engineer' title with zero candidate-stack overlap
        must be rejected even though the role name matches (run 377 filler)."""
        from naukri_agent.core.models import Job

        bare = Job(
            job_id="test-bare-swe",
            title="Software Engineer",
            company="Generic Corp",
            url="https://www.linkedin.com/jobs/view/1/",
            location="India (Remote)",
            description="We are looking for a great engineer to join our team.",
            platform="linkedin",
        )
        suitable, _, _ = self.platform.evaluate_job_suitability(bare)
        self.assertFalse(suitable, "stack-empty generic title should be rejected")

        stacked = Job(
            job_id="test-stacked-swe",
            title="Software Engineer",
            company="Stack Corp",
            url="https://www.linkedin.com/jobs/view/2/",
            location="India (Remote)",
            description="Build backend services with Python, FastAPI and PostgreSQL. REST APIs on AWS.",
            platform="linkedin",
        )
        suitable, _, score = self.platform.evaluate_job_suitability(stacked)
        self.assertTrue(suitable, "stack-matching title should pass")
        self.assertGreaterEqual(score, 60)


    def test_suitability_punctuation_and_substring(self):
        """Punctuation terms (c#, .net) must block; short acronyms (rag,
        mean) must not substring-match ordinary words (audit fixes)."""
        from naukri_agent.core.models import Job as _Job
        from naukri_agent.platforms.linkedin import _word_hit

        self.assertTrue(_word_hit("c#", "c# developer"))
        self.assertTrue(_word_hit(".net", ".net developer"))
        self.assertTrue(_word_hit(".net", "a .net engineer"))
        self.assertFalse(_word_hit("rag", "cloud storage solutions"))
        self.assertFalse(_word_hit("mean", "by all means"))
        self.assertFalse(_word_hit("java", "javascript developer"))

        blocked = [
            ("C# Developer", "Block Corp"),
            (".NET Developer", "Block Corp"),
            ("Backend Developer (C#, .NET)", "Block Corp"),
        ]
        for title, company in blocked:
            job = _Job(
                job_id=f"t-{title[:8]}", title=title, company=company,
                location="Bengaluru", url="http://t", platform="linkedin",
            )
            suitable, _, _ = self.platform.evaluate_job_suitability(job)
            self.assertFalse(suitable, f"{title} should be blocked")

        # Substring-only overlap must not rescue a generic title. ("cloud
        # storage" would still match the genuine "cloud" DevOps skill, so
        # use a JD with zero candidate-stack words at all.)
        vague = _Job(
            job_id="t-vague", title="Software Engineer", company="Box Corp",
            location="India (Remote)",
            description="We offer secure document management solutions for teams.",
            url="http://t", platform="linkedin",
        )
        suitable, _, _ = self.platform.evaluate_job_suitability(vague)
        self.assertFalse(suitable, "stack-empty JD must not pass")

    def test_track_queries_have_and_clause(self):
        """Every LinkedIn query variant carries a tech AND clause so no
        profile run scrapes unfiltered generic vacancies."""
        from naukri_agent.platforms.linkedin import (
            AI_TARGET_QUERY,
            FULL_TARGET_QUERY,
            FULLSTACK_TARGET_QUERY,
        )

        for q in (FULL_TARGET_QUERY, AI_TARGET_QUERY, FULLSTACK_TARGET_QUERY):
            self.assertIn(") AND (", q)
class TestNaukriChatbotFuzzyMatching(unittest.TestCase):
    def test_match_option_text_affirmative(self):
        """Affirmative choices should match 'yes', 'agree', 'willing'."""
        self.assertTrue(ChatbotHandler._match_option_text("Yes, I am willing to relocate", "yes"))
        self.assertTrue(ChatbotHandler._match_option_text("Comfortable with Bengaluru", "yes"))
        self.assertFalse(ChatbotHandler._match_option_text("No, not interested", "yes"))

    def test_match_option_text_city(self):
        """City options should match Bengaluru / Bangalore fuzzy."""
        self.assertTrue(ChatbotHandler._match_option_text("Bengaluru / Bangalore", "Bengaluru"))
        self.assertTrue(ChatbotHandler._match_option_text("Bangalore / Bengaluru", "Bengaluru"))
        self.assertFalse(ChatbotHandler._match_option_text("Delhi / NCR", "Bengaluru"))


class TestInstahyreUnifiedConfiguration(unittest.TestCase):
    def setUp(self):
        self.cfg = AgentConfig.load()
        self.unified_profile = self.cfg.get_unified_instahyre_profile()
        self.engine = FilterEngine(self.unified_profile.filters)

    def test_instahyre_search_skills_and_exp(self):
        """Instahyre configuration must contain the exact 15 prioritized skills and 2 years experience."""
        expected_skills = [
            "Python", "FastAPI", "Generative AI", "LLMs", "RAG",
            "LangChain", "LangGraph", "React.js", "Node.js", "TypeScript",
            "Next.js", "PostgreSQL", "AWS", "Docker", "SDET",
        ]
        self.assertEqual(self.cfg.instahyre.skills, expected_skills)
        self.assertEqual(self.cfg.instahyre.experience_years, 2)

    def test_unified_profile_accepts_both_ai_and_fullstack(self):
        """Unified Instahyre profile must accept both AI and Full Stack roles without cross-profile rejection."""
        roles = [
            ("KuKu FM", "AI Engineer"),
            ("Swiggy", "React.js Developer"),
            ("Impact Analytics", "Node.js Developer"),
            ("Tranzact", "Full Stack Developer - Python / Django / React.js"),
            ("Amazon", "Software Development Engineer 2"),
            ("Quince", "SDET II"),
            ("Gravity", "Lead React/Next.js Developer"),
        ]
        for company, title in roles:
            job = Job(
                job_id=f"test-{company}-{title}",
                title=title,
                company=company,
                location="Bengaluru",
                url="https://www.instahyre.com/candidate/opportunities/",
                platform="instahyre",
            )
            decision = self.engine.evaluate_card(job)
            self.assertTrue(decision.passed, f"Job {company} - {title} failed: {decision.reason}")

    def test_unified_profile_rejects_forbidden_roles(self):
        """Unified Instahyre profile must reject Java, .NET, Manager, Architect (lead is allowed)."""
        forbidden_roles = [
            ("Oracle", "Java Developer"),
            ("Microsoft", ".NET Backend Engineer"),
            ("Infosys", "Senior Architect"),
            ("Accenture", "Engineering Manager"),
            ("TCS", "BPO Process Associate"),
        ]
        for company, title in forbidden_roles:
            job = Job(
                job_id=f"test-{company}-{title}",
                title=title,
                company=company,
                location="Bengaluru",
                url="https://www.instahyre.com/candidate/opportunities/",
                platform="instahyre",
            )
            decision = self.engine.evaluate_card(job)
            self.assertFalse(decision.passed, f"Job {company} - {title} should have been rejected!")

    def test_unified_profile_allows_devops_cloud_and_blocks_support(self):
        """Unified Instahyre profile allows DevOps/Cloud dev titles only.

        Support-desk roles (Technical Support / Support Engineer / Desktop
        Support) previously cleared the include list because it contained the
        support phrases; customer/product-support jobs are a different hiring
        pool and are now blocked (run-audit junk rows proven it)."""
        allows = [
            ("Deutsche Bank", "DevOps Engineer"),
            ("Razorpay", "Cloud Engineer"),
        ]
        blocks = [
            ("Manifest", "Technical Support Engineer"),
            ("Zendesk", "Support Engineer"),
            ("Wipro", "Desktop Support Engineer"),
            ("Freshworks", "Customer Success Associate"),
        ]
        for company, title in allows:
            job = Job(
                job_id=f"test-{company}-{title}",
                title=title,
                company=company,
                location="Bengaluru",
                url="https://www.instahyre.com/candidate/opportunities/",
                platform="instahyre",
            )
            decision = self.engine.evaluate_card(job)
            self.assertTrue(decision.passed, f"Job {company} - {title} failed: {decision.reason}")

        for company, title in blocks:
            job = Job(
                job_id=f"test-{company}-{title}",
                title=title,
                company=company,
                location="Bengaluru",
                url="https://www.instahyre.com/candidate/opportunities/",
                platform="instahyre",
            )
            decision = self.engine.evaluate_card(job)
            self.assertFalse(decision.passed, f"Job {company} - {title} should be blocked: {decision.reason}")

    def test_unified_profile_rejects_mobile_and_phd(self):
        """Unified Instahyre profile rejects mobile, foreign stacks, and PhD.

        Site-reliability/DevOps/cloud titles are in scope (Docker/AWS/CI on the
        resume); `infrastructure engineer` and research roles stay out.
        """
        forbidden_roles = [
            ("Bhanzu", "App Developer - React Native"),
            ("PhonePe", "Android Developer"),
            ("CRED", "iOS Engineer"),
            ("Groww", "Flutter Developer"),
            ("Acme", "Infrastructure Engineer"),
            ("Microsoft Research", "PhD Research Scientist"),
        ]
        for company, title in forbidden_roles:
            job = Job(
                job_id=f"test-{company}-{title}",
                title=title,
                company=company,
                location="Bengaluru",
                url="https://www.instahyre.com/candidate/opportunities/",
                platform="instahyre",
            )
            decision = self.engine.evaluate_card(job)
            self.assertFalse(decision.passed, f"Job {company} - {title} should have been rejected!")

    def test_unified_profile_accepts_adjacent_families(self):
        for title in ("Site Reliability Engineer", "DevOps Engineer",
                      "Data Engineer", "QA Automation Engineer"):
            job = Job(
                job_id=f"test-adjacent-{title}",
                title=title,
                company="Acme",
                location="Bengaluru",
                url="https://www.instahyre.com/candidate/opportunities/",
                platform="instahyre",
            )
            decision = self.engine.evaluate_card(job)
            self.assertTrue(decision.passed, f"{title} should pass: {decision.reason}")


class TestHiringCafeUnifiedConfiguration(unittest.TestCase):
    def setUp(self):
        self.cfg = AgentConfig.load()
        self.unified_profile = self.cfg.get_unified_hiringcafe_profile()

    def test_single_unified_profile(self):
        """One profile per run: per-profile passes would re-scrape the same
        login-free feed N times for zero additional coverage."""
        p = self.unified_profile
        self.assertEqual(p.name, "HiringCafe Unified (AI & Full Stack)")
        self.assertEqual(p.account, "primary")
        self.assertTrue(p.use_recommended)
        self.assertGreater(p.platform_limits.get("hiringcafe", 0), 0)
        self.assertEqual(p.filters.require_easy_apply, False)
        self.assertEqual(p.filters.max_posted_days, 3)

    def test_search_terms_persona_balanced(self):
        """Interleaved title keywords keep the platform's [:8] search-term
        slice balanced across AI and Full-Stack personas."""
        terms = self.unified_profile.title_keywords[:8]
        ai_markers = ("ai", "python", "llm", "genai", "ml")
        fs_markers = ("full stack", "fullstack", "react", "node", "mern", "sdet", "qa")
        blob = " | ".join(terms).lower()
        self.assertTrue(any(m in blob for m in ai_markers), terms)
        self.assertTrue(any(m in blob for m in fs_markers), terms)
        # The platform consumes the same keywords with an 8-term slice.
        from naukri_agent.platforms.hiringcafe import HiringCafePlatform

        used = HiringCafePlatform._search_terms(self.unified_profile)
        self.assertLessEqual(len(used), 8)
        self.assertGreater(len(used), 0)


class TestCutshortUnifiedConfiguration(unittest.TestCase):
    def setUp(self):
        self.cfg = AgentConfig.load()
        self.unified_profile = self.cfg.get_unified_cutshort_profile()
        self.engine = FilterEngine(self.unified_profile.filters)

    def test_cutshort_skills_constants(self):
        """Verify Cutshort divided skills lists contain verified autocomplete targets."""
        from naukri_agent.platforms.cutshort import (
            CUTSHORT_AI_SKILLS,
            CUTSHORT_FULLSTACK_SKILLS,
            CUTSHORT_UNIFIED_SKILLS,
        )
        # AI Skills (MLOps excluded so UI filter does not fetch blocked MLOps jobs)
        ai_exact = [s[1] if isinstance(s, tuple) else s for s in CUTSHORT_AI_SKILLS]
        self.assertNotIn("MLOps", ai_exact)
        for expected in [
            "Python", "Generative AI", "Agentic AI", "Large Language Models (LLM)",
            "Retrieval Augmented Generation (RAG)", "Artificial Intelligence (AI)",
            "Large Language Models (LLM) tuning", "AWS Bedrock", "FastAPI",
            "LangGraph", "Prompt engineering", "NodeJS (Node.js)", "TypeScript", "Javascript"
        ]:
            self.assertIn(expected, ai_exact)

        # Full Stack Skills
        fs_exact = [s[1] if isinstance(s, tuple) else s for s in CUTSHORT_FULLSTACK_SKILLS]
        for expected in [
            "React.js", "NextJs (Next.js)", "Javascript", "NodeJS (Node.js)",
            "TypeScript", "Python", "FastAPI"
        ]:
            self.assertIn(expected, fs_exact)

        # Unified Skills
        unified_exact = [s[1] if isinstance(s, tuple) else s for s in CUTSHORT_UNIFIED_SKILLS]
        self.assertNotIn("MLOps", unified_exact)
        for expected in [
            "Python", "React.js", "NextJs (Next.js)", "Generative AI", "Javascript",
            "NodeJS (Node.js)", "Agentic AI", "Large Language Models (LLM)", "TypeScript",
            "FastAPI", "Retrieval Augmented Generation (RAG)", "Artificial Intelligence (AI)",
            "Large Language Models (LLM) tuning", "AWS Bedrock", "LangGraph",
            "Prompt engineering"
        ]:
            self.assertIn(expected, unified_exact)


    def test_cutshort_unified_accepts_roles(self):
        """Verify unified profile accepts both AI and Full Stack roles gathered on Cutshort."""
        roles = [
            ("Techno Wise", "Python Full Stack Developer"),
            ("Shuling technology", "Senior Node.js Backend Engineer"),
            ("ChicMic Studios", "React Js Developer"),
            ("BigThinkCode Technologies", "Junior Node.js Developer"),
            ("TopGrep Tech Private Limi", "FS MERN Developer"),
            ("CLOUDSUFI", "CloudSufi is Hiring! SSE-AI Full Stack"),
            ("IntelliSavvy", "Fullstack Developer"),
            ("Gravity Engineering Services Pvt Ltd", "Lead React/Next.js Developer"),
        ]
        for company, title in roles:
            job = Job(
                job_id=f"test-cutshort-{company}-{title}",
                title=title,
                company=company,
                location="Bengaluru",
                url="https://cutshort.io/profile/all-jobs",
                platform="cutshort",
            )
            decision = self.engine.evaluate_card(job)
            self.assertTrue(decision.passed, f"Job {company} - {title} failed: {decision.reason}")

    def test_cutshort_unified_rejects_presales_and_forbidden(self):
        """Verify Cutshort unified profile rejects presales, pre-sales, bpo, java, .net."""
        forbidden = [
            ("SaaSify", "Pre-Sales Consultant"),
            ("InfraSys", "Presales Solution Specialist"),
            ("Wipro", "Java Developer"),
            ("TechM", ".NET Core Backend Developer"),
            ("Accenture", "Sales Manager"),
        ]
        for company, title in forbidden:
            job = Job(
                job_id=f"test-cutshort-{company}-{title}",
                title=title,
                company=company,
                location="Bengaluru",
                url="https://cutshort.io/profile/all-jobs",
                platform="cutshort",
            )
            decision = self.engine.evaluate_card(job)
            self.assertFalse(decision.passed, f"Job {company} - {title} should have been rejected!")

    def test_dynamic_resume_selection_logic(self):
        """Verify resume selection maps AI jobs to AI CV and Full Stack to Full Stack CV."""
        from naukri_agent.config import PROJECT_ROOT

        ai_titles = [
            "AI Engineer",
            "Generative AI Specialist",
            "LLM Application Developer",
            "Agentic AI Engineer",
            "Python Backend / FastAPI Engineer",
        ]
        for title in ai_titles:
            text = f"{title}".lower()
            is_ai = any(k in text for k in ["ai", "llm", "genai", "gpt", "machine learning", "ml", "rag", "agent", "prompt", "nlp", "chatbot", "fastapi"])
            self.assertTrue(is_ai, f"{title} should be recognized as AI job")
            rel_path = "resumes/Mahesh_Chitakoti_AI_Engineer.pdf" if is_ai else "resumes/Mahesh_Chitakoti_FullStack_Engineer.pdf"
            self.assertEqual(rel_path, "resumes/Mahesh_Chitakoti_AI_Engineer.pdf")
            self.assertTrue((PROJECT_ROOT / rel_path).exists())

        fs_titles = [
            "React Js Developer",
            "Fullstack Developer",
            "Node.js Backend Engineer",
            "Frontend Web Developer",
            "MERN Stack Developer",
        ]
        for title in fs_titles:
            text = f"{title}".lower()
            is_ai = any(k in text for k in ["ai", "llm", "genai", "gpt", "machine learning", "ml", "rag", "agent", "prompt", "nlp", "chatbot", "fastapi"])
            self.assertFalse(is_ai, f"{title} should be recognized as Full Stack job")
            rel_path = "resumes/Mahesh_Chitakoti_AI_Engineer.pdf" if is_ai else "resumes/Mahesh_Chitakoti_FullStack_Engineer.pdf"
            self.assertEqual(rel_path, "resumes/Mahesh_Chitakoti_FullStack_Engineer.pdf")
            self.assertTrue((PROJECT_ROOT / rel_path).exists())

    def test_linkedin_per_profile_queries(self):
        """No unified pass: each profile selects its own targeted track query
        (sequential per-profile runs are the default)."""
        from unittest.mock import MagicMock

        from naukri_agent.platforms.linkedin import LinkedInPlatform

        self.assertFalse(hasattr(self.cfg, "get_unified_linkedin_profile"))
        ai_prof = next(p for p in self.cfg.profiles if "AI" in p.name)
        fs_prof = next(p for p in self.cfg.profiles if "Full Stack" in p.name)

        platform = LinkedInPlatform(MagicMock(), MagicMock(), MagicMock(), MagicMock(), MagicMock(), config=self.cfg)
        ai_url = platform._get_search_url(ai_prof)
        fs_url = platform._get_search_url(fs_prof)
        # AI track query must not contain Full Stack terms and vice versa.
        self.assertNotIn("Full%20Stack", ai_url)
        self.assertNotIn("AI%20Engineer", fs_url)
        self.assertIn("f_TPR=r86400", ai_url)
        self.assertIn("f_TPR=r86400", fs_url)

    def test_wellfound_unified_profile(self):
        """Verify Wellfound unified profile enforces 7-day freshness and combined filters."""
        from naukri_agent.platforms.wellfound import MAX_POSTED_DAYS, _parse_posted_days

        p = self.cfg.get_unified_wellfound_profile()
        self.assertEqual(p.name, "Wellfound Unified (AI & Full Stack)")
        self.assertEqual(p.account, "primary")
        expected_limit = max(
            (pp.platform_limits.get("wellfound", 50) for pp in self.cfg.profiles if pp.enabled),
            default=50,
        )
        self.assertEqual(p.platform_limits.get("wellfound"), expected_limit)
        self.assertEqual(p.filters.max_posted_days, 7)
        self.assertEqual(MAX_POSTED_DAYS, 7)

        # Freshness parsing checks
        self.assertEqual(_parse_posted_days("Posted 2d ago"), 2)
        self.assertEqual(_parse_posted_days("Active 1w ago"), 7)
        self.assertEqual(_parse_posted_days("just now"), 0)
        self.assertEqual(_parse_posted_days("Posted 2 weeks ago"), 14)
        self.assertGreater(_parse_posted_days("Posted 2 weeks ago"), MAX_POSTED_DAYS)


class TestGeminiBreaker(unittest.TestCase):
    def _http_503(self, *args, **kwargs):
        import urllib.error

        raise urllib.error.HTTPError(
            "https://generativelanguage.googleapis.com/", 503,
            "Service Unavailable", {}, None,
        )

    def test_three_503_trips_breaker(self):
        """Three straight 503s must trip the breaker: the 4th call returns
        None without touching the network (run 398 burned ~20s per job)."""
        from unittest.mock import patch

        from naukri_agent.core.gemini_writer import GeminiWriter

        writer = GeminiWriter(api_key="test-key", model="test-model")
        with patch("urllib.request.urlopen", side_effect=self._http_503) as mock_open:
            for _ in range(3):
                self.assertIsNone(writer.generate_email_body("Dev", "desc", "Co"))
            self.assertTrue(writer._model_broken)
            self.assertIsNone(writer.generate_email_body("Dev", "desc", "Co"))
            self.assertEqual(mock_open.call_count, 3)

    def test_success_resets_503_count(self):
        """A success between failures must reset the consecutive count."""
        import json
        from unittest.mock import patch

        from naukri_agent.core.gemini_writer import GeminiWriter

        body = json.dumps(
            {"candidates": [{"content": {"parts": [{"text": "Hello world pitch text here"}]}}]}
        ).encode()
        writer = GeminiWriter(api_key="test-key", model="test-model")
        with patch("urllib.request.urlopen", side_effect=self._http_503):
            writer.generate_email_body("Dev", "desc", "Co")
            writer.generate_email_body("Dev", "desc", "Co")
        self.assertEqual(writer._server_errors, 2)
        self.assertFalse(writer._model_broken)

        resp = MagicMock()
        resp.status = 200
        resp.read.return_value = body
        resp.__enter__.return_value = resp
        with patch("urllib.request.urlopen", return_value=resp):
            out = writer.generate_email_body("Dev", "desc", "Co")
        self.assertTrue(out)
        self.assertEqual(writer._server_errors, 0)


class TestMailerTrackRouting(unittest.TestCase):
    def test_ai_track_word_boundaries(self):
        """AI-track routing must use word boundaries: Retail/Training are
        full-stack roles, not AI roles. Gemini forced off so the template
        routing itself is pinned."""
        from unittest.mock import patch

        from naukri_agent.core.mailer import ColdEmailer

        mailer = ColdEmailer(sender_email="a@b.com", app_password="x")
        with patch(
            "naukri_agent.core.gemini_writer.GeminiWriter.generate_email_body",
            return_value=None,
        ):
            self.assertIn("Python, FastAPI", mailer._generate_body("AI Engineer", "", "Co"))
            self.assertIn("Python, FastAPI", mailer._generate_body("ML Engineer", "", "Co"))
            self.assertIn("React, Node.js", mailer._generate_body("Retail Associate", "", "Co"))
            self.assertIn("React, Node.js", mailer._generate_body("Training Manager", "", "Co"))
            self.assertIn("React, Node.js", mailer._generate_body("Full Stack Developer", "", "Co"))

    def test_backend_track_routing(self):
        """Generic software/backend titles get a Python-backend pitch, not a
        React-frontend one: SDE/Backend/Software roles carry no AI token."""
        from unittest.mock import patch

        from naukri_agent.core.mailer import ColdEmailer

        mailer = ColdEmailer(sender_email="a@b.com", app_password="x")
        with patch(
            "naukri_agent.core.gemini_writer.GeminiWriter.generate_email_body",
            return_value=None,
        ):
            for title in ("SDE", "SDE-II", "Software Engineer", "Backend Engineer"):
                body = mailer._generate_body(title, "", "Co")
                self.assertIn("Python, FastAPI, Django", body, title)
                self.assertIn("Backend Development", body, title)
                self.assertNotIn("React frontends", body, title)

    def test_handle_names_cleaned(self):
        """Alphanumeric poster handles still produce a human salutation."""
        from unittest.mock import patch

        from naukri_agent.core.gemini_writer import clean_first_name
        from naukri_agent.core.mailer import ColdEmailer

        self.assertEqual(clean_first_name("shubhampundir220"), "Shubhampundir")
        self.assertEqual(clean_first_name("Chandana Rao"), "Chandana")
        self.assertEqual(clean_first_name("anushka@innthink.com"), "Anushka")
        self.assertEqual(clean_first_name("anushka.sharma@innthink.com"), "Anushka")
        self.assertEqual(clean_first_name("hr@innthink.com"), "")
        self.assertEqual(clean_first_name("careers@innthink.com"), "")
        self.assertEqual(clean_first_name(""), "")
        self.assertEqual(clean_first_name("12345"), "")
        mailer = ColdEmailer(sender_email="a@b.com", app_password="x")
        with patch(
            "naukri_agent.core.gemini_writer.GeminiWriter.generate_email_body",
            return_value=None,
        ):
            body = mailer._generate_body(
                "AI Engineer", "", "", angle="referral", recipient_name="shubhampundir220")
            self.assertTrue(body.startswith("Hi Shubhampundir,"))

    def test_name_salutation_and_company(self):
        """Recipient name + company thread into the fallback template."""
        from unittest.mock import patch

        from naukri_agent.core.mailer import ColdEmailer

        mailer = ColdEmailer(sender_email="a@b.com", app_password="x")
        with patch(
            "naukri_agent.core.gemini_writer.GeminiWriter.generate_email_body",
            return_value=None,
        ):
            body = mailer._generate_body(
                "AI Engineer", "", "Acme", angle="referral", recipient_name="Chandana")
            self.assertTrue(body.startswith("Hi Chandana,"))
            anon = mailer._generate_body("AI Engineer", "", "", angle="referral")
            self.assertTrue(anon.startswith("Hi,"))
            self.assertNotIn("Hi there", anon)

    def test_subject_shapes(self):
        from naukri_agent.core.mailer import ColdEmailer

        build = ColdEmailer.build_subject
        self.assertEqual(
            build(role="AI Engineer", name="Mahesh Chitakoti", immediate=True),
            "AI Engineer application, Mahesh Chitakoti (immediate joiner)")
        self.assertEqual(
            build(role="AI Engineer", name="", immediate=False),
            "AI Engineer application")
        self.assertEqual(
            build(role="Software Engineer", name="Mahesh Chitakoti", immediate=True,
                  stack_summary="React / Node.js / TS", years="2.5 Yrs Exp"),
            "Application: Software Engineer – Mahesh Chitakoti (2.5 Yrs Exp | React / Node.js / TS | Immediate Joiner)")
        self.assertIn("Immediate Joiner", build(role="X", name="Z", immediate=True, referral=True))
        self.assertNotIn("Acme", build(role="AI Engineer", name="Mahesh Chitakoti"))

    def test_prompt_has_verified_inventory(self):
        import json
        from unittest.mock import patch

        from naukri_agent.core.gemini_writer import GeminiWriter

        captured = {}

        class FakeResp:
            status = 200

            def read(self):
                return json.dumps(
                    {"candidates": [{"content": {"parts": [{"text": "x"}]}}]}
                ).encode()

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def fake_urlopen(req, timeout=None):
            captured["payload"] = json.loads(req.data.decode())
            return FakeResp()

        writer = GeminiWriter(api_key="test-key", model="test-model")
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            writer.generate_email_body("AI Engineer", "Build RAG pipelines", "Acme")
        prompt = captured["payload"]["contents"][0]["parts"][0]["text"]
        self.assertIn("Verified Skill Inventory", prompt)
        self.assertIn("never present a requirement", prompt.lower())

    def test_stub_body_falls_back(self):
        """A truncated model reply (<200 chars) must never send."""
        from unittest.mock import patch

        from naukri_agent.core.mailer import ColdEmailer

        mailer = ColdEmailer(sender_email="a@b.com", app_password="x")
        with patch(
            "naukri_agent.core.gemini_writer.GeminiWriter.generate_email_body",
            return_value="Hello, see attached",
        ):
            body = mailer._generate_body("AI Engineer", "", "Co")
            self.assertIn("Candidate Snapshot", body)

    def test_finalize_email_body_enforces_signoff_and_contact(self):
        """Even if Gemini truncates sign-off or breaks mobile line, finalize_email_body fixes it."""
        from naukri_agent.core.gemini_writer import applicant_snapshot, finalize_email_body

        raw_truncated = (
            "Hi Deepa,\n\n"
            "I am applying for the Full Stack Engineer role you posted, bringing 2.5 years of experience "
            "building production backend systems. My background spans algorithms, and secure business process workflows.\n\n"
            "Candidate Snapshot:\n"
            "• Mobile:\n"
            "+91 9481777227\n\n"
            "My resume is attached for review."
        )
        who = applicant_snapshot()
        out = finalize_email_body(raw_truncated, who)
        self.assertIn("Best regards,\n" + who.name, out)
        self.assertIn("GitHub: " + who.github, out)
        self.assertIn("LinkedIn: " + who.linkedin, out)
        self.assertIn("Contact: +91 9481777227", out)
        self.assertNotIn("algorithms, and secure business process workflows", out)


    def test_inbox_reply_detection(self):
        """Fake IMAP server: replies from contacted senders surface, own
        mail and strangers do not."""
        import email as email_pkg
        from unittest.mock import MagicMock, patch

        from naukri_agent.core.mailer import ColdEmailer

        def _raw(frm, subject, body):
            m = email_pkg.message.EmailMessage()
            m["From"] = frm
            m["Subject"] = subject
            m["Date"] = "Thu, 02 Oct 2026 10:00:00 +0000"
            m.set_content(body)
            return ("OK", [(b"1", m.as_bytes())])

        imap = MagicMock()
        imap.select.return_value = ("OK", [])
        imap.search.return_value = ("OK", [b"1"])
        imap.fetch.side_effect = [
            _raw("recruiter@acme.com", "Re: role", "Interested, let's talk"),
            _raw("maheshrwd042@gmail.com", "Re: role", "my own copy"),
            _raw("stranger@x.com", "Hi", "spam"),
        ]
        mailer = ColdEmailer(sender_email="maheshrwd042@gmail.com", app_password="x")
        with patch("imaplib.IMAP4_SSL", return_value=imap):
            replies, err = mailer.check_inbox_replies(
                ["recruiter@acme.com", "maheshrwd042@gmail.com", "quiet@acme.com"], 14)
        self.assertIsNone(err)
        self.assertEqual([r["from"] for r in replies], ["recruiter@acme.com"])

    def test_no_duplicate_contact_footer(self):
        """Mobile/location live in the snapshot bullets only — the signoff
        carries name + links, never a repeated contact line."""
        from unittest.mock import patch

        from naukri_agent.core.mailer import ColdEmailer

        mailer = ColdEmailer(sender_email="a@b.com", app_password="x")
        with patch(
            "naukri_agent.core.gemini_writer.GeminiWriter.generate_email_body",
            return_value=None,
        ):
            body = mailer._generate_body("AI Engineer", "", "Co")
            self.assertEqual(body.count("+91 9481777227"), 1)
            self.assertIn("Best regards,\nMahesh Chitakoti\n", body)

    def test_referral_angle_fallback(self):
        """Referral framing in the deterministic template (Gemini off):
        referral ask present, facts identical, no call pressure."""
        from unittest.mock import patch

        from naukri_agent.core.mailer import ColdEmailer

        mailer = ColdEmailer(sender_email="a@b.com", app_password="x")
        with patch(
            "naukri_agent.core.gemini_writer.GeminiWriter.generate_email_body",
            return_value=None,
        ):
            body = mailer._generate_body("AI Engineer", "", "Co", angle="referral")
            self.assertIn("referring me", body)
            self.assertIn("Python, FastAPI", body)
            self.assertNotIn("10-minute chat", body)
            plain = mailer._generate_body("AI Engineer", "", "Co")
            self.assertIn("10-minute chat", plain)
            self.assertNotIn("referring me", plain)


class TestGeminiPrompt(unittest.TestCase):
    def _prompt_text(self, role_name: str = "AI Engineer", **kwargs):
        import json
        from unittest.mock import patch

        from naukri_agent.core.gemini_writer import GeminiWriter

        captured = {}

        class FakeResp:
            status = 200

            def read(self):
                return json.dumps(
                {"candidates": [{"content": {"parts": [{"text": "x"}]}}]}
            ).encode()

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def fake_urlopen(req, timeout=None):
            captured["payload"] = json.loads(req.data.decode())
            return FakeResp()

        writer = GeminiWriter(api_key="test-key", model="test-model")
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            writer.generate_email_body(role_name, "Build RAG pipelines", "Acme", **kwargs)
        parts = captured["payload"]["contents"][0]["parts"]
        return parts[0]["text"]

    def test_referral_prompt_shape(self):
        prompt = self._prompt_text(angle="referral", recipient_name="Chandana")
        self.assertIn("to ask for a referral", prompt)
        self.assertIn('Salutation: "Hi Chandana,"', prompt)
        self.assertIn("under 150 words", prompt)

    def test_application_prompt_shape(self):
        prompt = self._prompt_text()
        self.assertIn("direct job application", prompt)
        self.assertIn('Salutation: "Hi Acme Team,"', prompt)
        self.assertIn("under 150 words", prompt)
        self.assertNotIn("referral", prompt.split("RULES")[0])

    def test_strip_company_from_title(self):
        from naukri_agent.core.gemini_writer import strip_company_from_title

        self.assertEqual(
            strip_company_from_title("Fullstack AI/GenAI Engineer – DharmikVibes", "DharmikVibes"),
            "Fullstack AI/GenAI Engineer",
        )
        self.assertEqual(
            strip_company_from_title("Fullstack AI/GenAI Engineer – DharmikVibes", "Dharmik Vibes"),
            "Fullstack AI/GenAI Engineer",
        )
        self.assertEqual(
            strip_company_from_title("AI Engineer at Acme Corp", "Acme Corp"),
            "AI Engineer",
        )
        self.assertEqual(
            strip_company_from_title("Backend Developer | TechCorp", "TechCorp"),
            "Backend Developer",
        )
        self.assertEqual(
            strip_company_from_title("Python Developer - Remote", ""),
            "Python Developer - Remote",
        )

    def test_wellfound_pitch_prompt_shape(self):
        import json
        from unittest.mock import patch

        from naukri_agent.core.gemini_writer import GeminiWriter

        captured = {}

        class FakeResp:
            status = 200

            def read(self):
                return json.dumps(
                    {"candidates": [{"content": {"parts": [{"text": "High impact pitch"}]}}]}
                ).encode()

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def fake_urlopen(req, timeout=None):
            captured["payload"] = json.loads(req.data.decode())
            return FakeResp()

        writer = GeminiWriter(api_key="test-key", model="test-model")
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            writer.generate_wellfound_pitch(
                role_name="Fullstack AI/GenAI Engineer – DharmikVibes",
                job_description="Build spiritual tech platform using Python, APIs, and AWS",
                company_name="DharmikVibes",
            )
        prompt = captured["payload"]["contents"][0]["parts"][0]["text"]
        self.assertIn("Wellfound", prompt)
        self.assertIn('Salutation: "Hi DharmikVibes Team,"', prompt)
        self.assertIn('"Fullstack AI/GenAI Engineer"', prompt)
        self.assertNotIn("DharmikVibes role", prompt)
        self.assertNotIn("3.9 LPA", prompt)
        self.assertNotIn("7 LPA", prompt)
        self.assertNotIn("9481777227", prompt)
        self.assertNotIn("Mobile / WhatsApp", prompt)
        self.assertNotIn("Quick Candidate Snapshot (clean bullet points", prompt)
        self.assertIn("Production AI Pipelines", prompt)
        self.assertIn("10-minute chat", prompt)

    def test_cutshort_pitch_prompt_shape(self):
        import json
        from unittest.mock import patch

        from naukri_agent.core.gemini_writer import GeminiWriter

        captured = {}

        class FakeResp:
            status = 200

            def read(self):
                return json.dumps(
                    {"candidates": [{"content": {"parts": [{"text": "High impact Cutshort pitch"}]}}]}
                ).encode()

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def fake_urlopen(req, timeout=None):
            captured["payload"] = json.loads(req.data.decode())
            return FakeResp()

        writer = GeminiWriter(api_key="test-key", model="test-model")
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            res = writer.generate_cutshort_pitch(
                role_name="AI Engineer",
                job_description="Build FastAPI + LangChain RAG workflows",
                company_name="RockED",
                recipient_name="Anushka",
                key_tech_stack="Python, FastAPI, LangChain",
            )
        self.assertEqual(res, "High impact Cutshort pitch")
        prompt = captured["payload"]["contents"][0]["parts"][0]["text"]
        self.assertIn("Cutshort", prompt)
        self.assertIn('Salutation: "Hi Anushka,"', prompt)
        self.assertIn("Python, FastAPI, LangChain", prompt)
        self.assertIn("STRICTLY FORBIDDEN", prompt)
        self.assertNotIn("3.9 LPA", prompt)

    def test_ml_role_prompt_shape(self):
        prompt = self._prompt_text(role_name="Machine Learning Engineer", recipient_name="Mohammed")
        self.assertIn("AI Application Engineering", prompt)
        self.assertIn("Python, LangChain, Vector Search, FastAPI, AWS, Docker", prompt)
        self.assertNotIn("PyTorch", prompt)
        self.assertIn("DO NOT mention React or frontend UI development", prompt)
        self.assertIn('Salutation: "Hi Mohammed,"', prompt)

    def test_recipient_resolution_prioritizes_mailbox_owner(self):
        from naukri_agent.linkedin.analyzer import resolve_recipient_first_name

        self.assertEqual(
            resolve_recipient_first_name("Ali Noumaan", "mohammed.noumaan@vertage.com"),
            "Mohammed",
        )
        self.assertEqual(
            resolve_recipient_first_name("Anushka Sharma", "anushka@innthink.com"),
            "Anushka",
        )
        self.assertEqual(
            resolve_recipient_first_name("Deepa HR", "hr@company.com"),
            "Deepa",
        )

    def test_finalize_email_body_fixes_broken_contact_and_hallucinated_email(self):
        from naukri_agent.core.gemini_writer import applicant_snapshot, finalize_email_body

        who = applicant_snapshot()
        raw = """Hi Mohammed,

I am writing regarding the Machine Learning Engineer role. Over the past 2.5 years, I have specialized in building production software end-to-end—developing responsive user interfaces in React and scalable backend services using Python, APIs, and cloud infrastructure.

Candidate Snapshot:
- Total Experience: 2.5 years (AI & Backend Development)
- Primary Stack: Python, APIs, AWS, Azure, Backend Development
- Current Location: Bengaluru, India
- Notice Period: Immediate (0 days)
- Current CTC: ₹3.9 LPA
- Expected CTC: ₹7 LPA (Negotiable)
- Contact:
+91 9481777227 | maheshchitakoti@gmail.com

My resume is attached for your review.

Best regards,
Mahesh Chitakoti
"""
        finalized = finalize_email_body(raw, who=who, role_name="Machine Learning Engineer")
        self.assertIn("AI Application Engineering", finalized)
        self.assertNotIn("PyTorch", finalized)
        self.assertNotIn("Machine Learning & AI Engineering", finalized)
        self.assertNotIn("responsive user interfaces in React", finalized)
        self.assertIn("building and deploying production AI systems", finalized)
        self.assertNotIn("maheshchitakoti@gmail.com", finalized)
        self.assertIn("maheshrwd042@gmail.com", finalized)
        self.assertNotIn("Contact: \n", finalized)
        self.assertIn("- Contact: +91 9481777227 | maheshrwd042@gmail.com", finalized)
        self.assertIn("GitHub: https://github.com/maheshchichkoti", finalized)
        self.assertIn("LinkedIn: https://www.linkedin.com/in/maheshchitakoti", finalized)
        self.assertNotIn("\u2014", finalized)

    def test_finalize_email_body_strips_unsupported_ml_claims(self):
        """Generated copy must never claim model-training tooling the resume lacks."""
        from naukri_agent.core.gemini_writer import applicant_snapshot, finalize_email_body

        who = applicant_snapshot()
        raw = """Hi Priya,

I am writing regarding the AI Engineer role.

Candidate Snapshot:
• Total Experience: 2.5 years (AI Application Engineering)
• Primary Stack: PyTorch, TensorFlow, MLOps, Python, FastAPI
• Notice Period: Immediate (0 days)

Best regards,
Mahesh Chitakoti
"""
        finalized = finalize_email_body(raw, who=who, role_name="AI Engineer")
        self.assertNotIn("PyTorch", finalized)
        self.assertNotIn("TensorFlow", finalized)
        self.assertNotIn("MLOps", finalized)
        self.assertIn("Python", finalized)
        self.assertIn("FastAPI", finalized)

        # An ML-titled role whose stack is only unsupported tooling falls back
        # to the known-safe application-AI stack rather than an empty bullet.
        raw_only_unsupported = raw.replace(
            "PyTorch, TensorFlow, MLOps, Python, FastAPI",
            "PyTorch, TensorFlow, MLOps",
        )
        fallback = finalize_email_body(raw_only_unsupported, who=who, role_name="ML Engineer")
        self.assertNotIn("PyTorch", fallback)
        self.assertIn("LangChain", fallback)
        self.assertIn("FastAPI", fallback)

    def test_ml_subject_and_body_in_mailer(self):
        from naukri_agent.core.mailer import ColdEmailer

        sub = ColdEmailer.build_subject(
            role="Machine Learning Engineer",
            name="Mahesh Chitakoti",
            immediate=True,
            stack_summary="Python / ML / GenAI / AWS",
            years="2.5 Yrs Exp",
        )
        self.assertEqual(
            sub,
            "Application: Machine Learning Engineer – Mahesh Chitakoti (2.5 Yrs Exp | Python / ML / GenAI / AWS | Immediate Joiner)",
        )


class TestVerifyPostSubmit(unittest.IsolatedAsyncioTestCase):
    """Runs 488/490: post-click confirmation missed on a stale drawer DOM.
    A fresh reload + marker re-check must recover applied/already states —
    and never invent success from an empty page."""

    def _engine(self, page):
        from unittest.mock import MagicMock

        from naukri_agent.core.run_policy import RunPolicy
        from naukri_agent.naukri.apply import ApplyEngine

        artifacts = MagicMock()
        policy = RunPolicy(dry_run=False, side_effects_enabled=True)
        engine = ApplyEngine(page, MagicMock(), artifacts, policy=policy)
        return engine

    def _job(self):
        from naukri_agent.core.models import Job

        return Job(job_id="reco-1", title="SDE", company="Acme",
                   url="https://www.naukri.com/job-listings-1")

    async def test_recovers_applied_marker(self):
        from unittest.mock import AsyncMock, patch

        from naukri_agent.naukri import apply as apply_mod

        page = MagicMock()
        page.goto = AsyncMock()
        page.title = AsyncMock(return_value="Software Engineer")
        page.url = "https://www.naukri.com/job-listings-1"
        engine = self._engine(page)
        with patch.object(apply_mod, "first_visible", new=AsyncMock(return_value=object())):
            self.assertEqual(await engine._verify_post_submit(self._job()), "already_applied")

    async def test_empty_page_stays_unknown(self):
        from unittest.mock import AsyncMock, patch

        from naukri_agent.naukri import apply as apply_mod

        page = MagicMock()
        page.goto = AsyncMock()
        page.title = AsyncMock(return_value="Software Engineer")
        page.url = "https://www.naukri.com/job-listings-1"
        engine = self._engine(page)
        with patch.object(apply_mod, "first_visible", new=AsyncMock(return_value=None)):
            self.assertEqual(await engine._verify_post_submit(self._job()), "unknown")


class TestLateDrawerRecovery(unittest.IsolatedAsyncioTestCase):
    """A chatbot drawer hydrating AFTER the 15s post-click poll must still be
    answered instead of recording 'No success confirmation within SLA'."""

    def _engine(self, page):
        from unittest.mock import MagicMock

        from naukri_agent.core.run_policy import RunPolicy
        from naukri_agent.naukri.apply import ApplyEngine

        return ApplyEngine(page, MagicMock(), MagicMock(),
                           policy=RunPolicy(dry_run=False, side_effects_enabled=True))

    def _page(self, btn):
        from unittest.mock import AsyncMock, MagicMock

        meta = MagicMock()
        meta.count = AsyncMock(return_value=0)
        page = MagicMock()
        page.url = "https://www.naukri.com/job-listings-1"
        page.title = AsyncMock(return_value="Software Engineer")
        page.locator = MagicMock(side_effect=lambda sel: (
            btn if sel == "button#apply-button" else meta
        ))
        return page

    def _btn(self):
        from unittest.mock import AsyncMock

        btn = AsyncMock()
        btn.is_visible = AsyncMock(return_value=True)
        btn.scroll_into_view_if_needed = AsyncMock()
        btn.click = AsyncMock()
        btn.evaluate = AsyncMock()
        # The engine chains `.first` off the locator result, so all button
        # interactions must live on the `.first` child. Configuring on `btn`
        # alone is bypassed and leaves un-configured auto-children behind,
        # which produce un-awaited coroutines (RuntimeWarning) and silent
        # string-op failures.
        btn.first = AsyncMock()
        btn.first.is_visible = AsyncMock(return_value=True)
        btn.first.scroll_into_view_if_needed = AsyncMock()
        btn.first.click = AsyncMock()
        btn.first.evaluate = AsyncMock()
        btn.first.inner_text = AsyncMock(return_value="Apply")
        btn.first.is_enabled = AsyncMock(return_value=True)
        return btn

    def _completed_result(self):
        from unittest.mock import MagicMock

        res = MagicMock()
        res.unfit = None
        res.unanswered = []
        res.error = None
        res.completed = True
        res.answered = 2
        return res

    def _job(self):
        from naukri_agent.core.models import Job

        return Job(job_id="reco-9", title="SDE", company="Acme",
                   url="https://www.naukri.com/job-listings-1")

    async def _submit_with_drawer(self, drawer_on_first_check, verify_verdict="applied"):
        from unittest.mock import AsyncMock, patch

        from naukri_agent.naukri import apply as apply_mod

        btn = self._btn()
        page = self._page(btn)
        page.locator.return_value.all = AsyncMock(return_value=[])
        engine = self._engine(page)
        drawer_calls = []

        async def fast_check(sels):
            if sels == apply_mod.S.CHATBOT_DRAWER:
                drawer_calls.append(1)
                # First poll sees no drawer; the late check sees it.
                return drawer_on_first_check if len(drawer_calls) == 1 else True
            return False

        completed = self._completed_result()
        fake_bot = AsyncMock()
        fake_bot.run = AsyncMock(return_value=completed)

        async def no_markers(scope, sels, timeout_ms=6000):
            sels = list(sels)
            if sels and sels[0] == "button#apply-button":
                return btn
            return None

        with patch.object(apply_mod, "first_visible", new=AsyncMock(side_effect=no_markers)), \
             patch.object(apply_mod, "dismiss_overlays", new=AsyncMock()), \
             patch.object(apply_mod, "human_pause", new=AsyncMock()), \
             patch.object(engine, "_fast_check", new=AsyncMock(side_effect=fast_check)), \
             patch.object(engine, "_wait_for_post_apply_event", new=AsyncMock(return_value="timeout")), \
             patch.object(engine, "_verify_post_submit", new=AsyncMock(return_value=verify_verdict)), \
             patch.object(apply_mod, "ChatbotHandler", return_value=fake_bot):
            return await engine._submit(self._job(), "P", 1, MagicMock())

    async def test_late_drawer_converts_to_applied(self):
        from naukri_agent.core.models import ApplicationStatus

        outcome = await self._submit_with_drawer(drawer_on_first_check=False)
        self.assertEqual(outcome.status, ApplicationStatus.APPLIED)

    async def test_no_drawer_still_fails_closed(self):
        from unittest.mock import AsyncMock, MagicMock, patch

        from naukri_agent.core.models import ApplicationStatus
        from naukri_agent.naukri import apply as apply_mod

        btn = self._btn()
        page = self._page(btn)
        engine = self._engine(page)
        engine.artifacts = MagicMock()
        engine.artifacts.screenshot = AsyncMock(return_value="/tmp/x.png")
        engine.artifacts.capture_failure = AsyncMock(return_value="/tmp/y.png")

        async def no_markers(scope, sels, timeout_ms=6000):
            sels = list(sels)
            if sels and sels[0] == "button#apply-button":
                return btn
            return None

        with patch.object(apply_mod, "first_visible", new=AsyncMock(side_effect=no_markers)), \
             patch.object(engine, "_fast_check", new=AsyncMock(return_value=False)), \
             patch.object(apply_mod, "dismiss_overlays", new=AsyncMock()), \
             patch.object(apply_mod, "human_pause", new=AsyncMock()), \
             patch.object(engine, "_fast_check", new=AsyncMock(return_value=False)), \
             patch.object(engine, "_wait_for_post_apply_event", new=AsyncMock(return_value="timeout")), \
             patch.object(engine, "_verify_post_submit", new=AsyncMock(return_value="unknown")):
            outcome = await engine._submit(self._job(), "P", 1, MagicMock())
        self.assertEqual(outcome.status, ApplicationStatus.FAILED)
        self.assertIn("Apply dialog never opened", outcome.detail)

    async def test_handler_maps_unanswered_and_unfit(self):
        from unittest.mock import AsyncMock, MagicMock

        from naukri_agent.core.models import ApplicationStatus

        page = MagicMock()
        page.url = "https://www.naukri.com/job-listings-1"
        artifacts = MagicMock()
        artifacts.screenshot = AsyncMock(return_value="/tmp/x.png")
        artifacts.capture_failure = AsyncMock(return_value="/tmp/y.png")
        engine = self._engine(page)
        engine.artifacts = artifacts

        unfit = MagicMock(unfit="requires 4y", unanswered=[], error=None,
                          completed=False, answered=0)
        out = await engine._handle_chatbot_result(self._job(), "P", 1, unfit)
        self.assertEqual(out.status, ApplicationStatus.SKIPPED)

        unanswered = MagicMock(unfit=None, unanswered=[MagicMock()],
                               error=None, completed=False, answered=1)
        out = await engine._handle_chatbot_result(self._job(), "P", 1, unanswered)
        self.assertEqual(out.status, ApplicationStatus.NEEDS_REVIEW)


class TestAssessmentSkip(unittest.IsolatedAsyncioTestCase):
    """Proctored-test questions must skip the job, never queue review.

    Run 500: an autoproctor link sat in review forever — the agent can never
    take the test, so answering is impossible and reviewing is pointless.
    """

    def test_assessment_markers_skip(self):
        from naukri_agent.naukri.chatbot import assessment_skip_detail

        for q in [
            "Please submit the online assessment : https://www.autoproctor.co/tests/bfIxNc90WC/instructions/",
            "You must complete the HackerRank coding test to proceed",
            "Take the test at the link below within 48 hours",
            "This role requires an aptitude test score",
        ]:
            self.assertIsNotNone(assessment_skip_detail(q), q)

    def test_ordinary_questions_untouched(self):
        from naukri_agent.naukri.chatbot import assessment_skip_detail

        for q in [
            "How many years of experience do you have in Python?",
            "Are you willing to relocate to Bengaluru?",
            "Rate your fit for this role on a scale of 1-10",
            "What is your current CTC?",
            "",
        ]:
            self.assertIsNone(assessment_skip_detail(q), q)

    def test_reason_bucket_exists(self):
        from naukri_agent.core.models import SkipReason

        self.assertEqual(SkipReason.ASSESSMENT_REQUIRED.value, "assessment_required")

    async def test_handler_maps_assessment_reason(self):
        from unittest.mock import AsyncMock, MagicMock

        from naukri_agent.core.models import ApplicationStatus, Job, SkipReason
        from naukri_agent.core.run_policy import RunPolicy
        from naukri_agent.naukri.apply import ApplyEngine

        page = MagicMock()
        page.url = "https://www.naukri.com/job-listings-1"
        artifacts = MagicMock()
        artifacts.screenshot = AsyncMock(return_value="/tmp/x.png")
        artifacts.capture_failure = AsyncMock(return_value="/tmp/y.png")
        engine = ApplyEngine(page, MagicMock(), artifacts,
                             policy=RunPolicy(dry_run=False, side_effects_enabled=True))
        res = MagicMock(unfit="requires proctored online assessment",
                        unanswered=[], error=None, completed=False, answered=0)
        res.unfit_reason = SkipReason.ASSESSMENT_REQUIRED
        job = Job(job_id="reco-9", title="SDE", company="Acme",
                  url="https://www.naukri.com/job-listings-1")
        out = await engine._handle_chatbot_result(job, "P", 1, res)
        self.assertEqual(out.status, ApplicationStatus.SKIPPED)
        self.assertEqual(out.reason, SkipReason.ASSESSMENT_REQUIRED)


class TestDescriptionSnippetPersistence(unittest.IsolatedAsyncioTestCase):
    """Migration 0019: card/JD snippets persist (truncated) for offline audits."""

    def test_to_row_truncates_snippet(self):
        from naukri_agent.core.models import Job

        job = Job(job_id="j1", title="SDE", company="C", url="u", description="x" * 5000)
        row = job.to_row()
        self.assertEqual(len(row["description_snippet"]), 2000)
        self.assertEqual(Job(job_id="j2", title="T", company="C", url="u").to_row()["description_snippet"], "")

    def test_migration_declared(self):
        from naukri_agent.db.migrations import MIGRATIONS

        versions = [v for v, _ in MIGRATIONS]
        self.assertIn("0019_job_description_snippet", versions)
        sql = dict(MIGRATIONS)["0019_job_description_snippet"]
        self.assertIn("description_snippet", sql)
        self.assertIn("IF NOT EXISTS", sql)

    async def test_upsert_writes_snippet(self):
        from unittest.mock import AsyncMock

        from naukri_agent.core.models import Job
        from naukri_agent.db.repository import Repository

        seen = {}

        async def capture(query, *args):
            seen["n_args"] = len(args)
            seen["snippet"] = args[17]
            return "INSERT 0 1"

        pool = AsyncMock()
        pool.execute = capture
        repo = Repository(pool)
        job = Job(job_id="j1", title="SDE", company="C", url="u", description="hello world")
        self.assertTrue(await repo.upsert_job(job, platform="naukri"))
        self.assertEqual(seen["n_args"], 18)
        self.assertEqual(seen["snippet"], "hello world")


class TestReviewRetryQuery(unittest.IsolatedAsyncioTestCase):
    """needs_review_retries: deterministic re-drive for answered reviews."""

    def _repo(self, fetch_result):
        from unittest.mock import AsyncMock

        from naukri_agent.db.repository import Repository

        pool = AsyncMock()
        pool.fetch = AsyncMock(return_value=fetch_result)
        return Repository(pool)

    def _row(self):
        return {
            "job_id": "reco-1", "title": "SDE", "company": "Acme",
            "url": "https://www.naukri.com/job-listings-1", "location": "Bengaluru",
            "experience_text": "2-4 Yrs", "salary_text": "5-9 Lacs PA",
            "posted_text": "2 days ago", "rating": 4.0, "tags": ["python", "react"],
            "min_experience": 2.0, "max_experience": 4.0, "min_salary_lpa": 5.0,
            "posted_days_ago": 2, "is_walkin": False, "source_keyword": "sde",
            "platform": "naukri",
        }

    async def test_maps_row_to_job(self):
        repo = self._repo([self._row()])
        jobs = await repo.needs_review_retries("AI / Python Engineer", "naukri", "primary")
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0].job_id, "reco-1")
        self.assertEqual(jobs[0].tags, ["python", "react"])
        self.assertEqual(jobs[0].platform, "naukri")

    async def test_string_tags_split(self):
        row = self._row()
        row["tags"] = "python, react"
        repo = self._repo([row])
        jobs = await repo.needs_review_retries("AI / Python Engineer", "naukri", "primary")
        self.assertEqual(jobs[0].tags, ["python", "react"])

    async def test_db_failure_returns_empty_never_raises(self):
        from unittest.mock import AsyncMock

        from naukri_agent.db.repository import Repository

        pool = AsyncMock()
        pool.fetch = AsyncMock(side_effect=OSError("down"))
        repo = Repository(pool)
        # _fetch_with_retry retries on OSError with sleep; patch sleep fast
        from unittest import mock

        with mock.patch("asyncio.sleep", new=AsyncMock()):
            jobs = await repo.needs_review_retries("P", "naukri", "primary")
        self.assertEqual(jobs, [])

    async def test_caps_on_accumulated_attempts_not_row_count(self):
        """Run 590: six LinkedIn jobs retried 8-9 times because the guard
        counted `needs_review` rows, and `applications` is one row per job —
        so the count was always 1. The cap must read `attempts`."""
        from unittest.mock import AsyncMock

        from naukri_agent.db.repository import Repository

        pool = AsyncMock()
        pool.fetch = AsyncMock(return_value=[])
        repo = Repository(pool)
        await repo.needs_review_retries("P", "linkedin", "primary", max_attempts=3)

        sql = pool.fetch.await_args.args[0]
        args = pool.fetch.await_args.args
        self.assertIn("a.attempts < $5", sql)
        self.assertNotIn("COUNT(*) FROM applications", sql)
        self.assertEqual(args[-1], 3)

    async def test_feed_dedupe_honours_attempt_budget(self):
        """The needs_review carve-out must expire too.

        Capping only the retry pass leaves the hole open: a stuck job that
        re-appears in the feed is excluded from `known_job_ids` because all
        of its questions are resolved, so it would be re-applied forever.
        """
        from unittest.mock import AsyncMock

        from naukri_agent.db.repository import Repository

        pool = AsyncMock()
        pool.fetch = AsyncMock(return_value=[])
        repo = Repository(pool)
        await repo.known_job_ids("P", 30, "primary", "linkedin", max_attempts=3)

        sql = pool.fetch.await_args.args[0]
        self.assertIn("a.attempts < $4", sql)
        args = pool.fetch.await_args.args
        self.assertEqual(args[-2], 3)
        # New trailing param from the failed-cooldown work: default 0 hours
        # (bound as a string — `$5 || ' hours'` concatenates text-only).
        self.assertEqual(args[-1], "0")


class TestResumeGate(unittest.IsolatedAsyncioTestCase):
    """The Naukri profile must carry the running account's CV.

    A swapped resume poisons every application in the run: confident
    mismatch aborts loudly, flaky reads never block.
    """

    def _orc(self, account):
        from types import SimpleNamespace

        from naukri_agent.core.orchestrator import Orchestrator

        o = Orchestrator.__new__(Orchestrator)
        o.account_key = account
        o.config = SimpleNamespace(profiles=[
            SimpleNamespace(enabled=True, resume_file="resumes/Mahesh_Chitakoti_AI_Engineer.pdf",
                            account="primary"),
            SimpleNamespace(enabled=True, resume_file="resumes/Mahesh_Chitakoti_FullStack_Engineer.pdf",
                            account="secondary"),
        ])
        return o

    def test_longest_stem_disambiguates_nested_names(self):
        from naukri_agent.core.orchestrator import Orchestrator

        expected = {"primary": "CV_Mahesh_Chitakoti_2026",
                    "secondary": "CV_Mahesh_Chitakoti_2026_1_"}
        # Secondary file active: primary stem is a substring too, but the
        # longer (secondary) stem must win.
        self.assertEqual(
            Orchestrator._match_resume_account("CV_Mahesh_Chitakoti_2026_1_.pdf", expected),
            "secondary",
        )
        self.assertEqual(
            Orchestrator._match_resume_account("CV_Mahesh_Chitakoti_2026.pdf", expected),
            "primary",
        )
        self.assertIsNone(Orchestrator._match_resume_account("Random CV.pdf", expected))
        self.assertIsNone(Orchestrator._match_resume_account("", expected))

    async def test_wrong_resume_aborts(self):
        from unittest.mock import AsyncMock, MagicMock, patch

        from naukri_agent.core.orchestrator import FatalAgentError

        mgr = MagicMock()
        mgr.current_resume_name = AsyncMock(
            return_value="Mahesh_Chitakoti_FullStack_Engineer.pdf")
        with (
            patch("naukri_agent.naukri.resume.ResumeManager", return_value=mgr),
            self.assertRaises(FatalAgentError),
        ):
            await self._orc("primary")._verify_active_resume(MagicMock())

    async def test_right_resume_passes(self):
        from unittest.mock import AsyncMock, MagicMock, patch

        mgr = MagicMock()
        mgr.current_resume_name = AsyncMock(
            return_value="Mahesh_Chitakoti_AI_Engineer.pdf")
        with patch("naukri_agent.naukri.resume.ResumeManager", return_value=mgr):
            await self._orc("primary")._verify_active_resume(MagicMock())

    async def test_unreadable_or_unknown_warns_and_continues(self):
        from types import SimpleNamespace
        from unittest.mock import AsyncMock, MagicMock, patch

        for current in ("", "Some Other CV.pdf"):
            orc = self._orc("primary")
            orc.stats = SimpleNamespace(errors=[])
            mgr = MagicMock()
            mgr.current_resume_name = AsyncMock(return_value=current)
            with patch("naukri_agent.naukri.resume.ResumeManager", return_value=mgr):
                await orc._verify_active_resume(MagicMock())
            self.assertTrue(
                any("resume check warning" in e for e in orc.stats.errors),
                f"Expected warning in stats.errors for {current!r}, got {orc.stats.errors}",
            )

        orc_err = self._orc("primary")
        orc_err.stats = SimpleNamespace(errors=[])
        mgr_err = MagicMock()
        mgr_err.current_resume_name = AsyncMock(side_effect=RuntimeError("dom detached"))
        with patch("naukri_agent.naukri.resume.ResumeManager", return_value=mgr_err):
            await orc_err._verify_active_resume(MagicMock())
        self.assertTrue(
            any("resume check warning" in e for e in orc_err.stats.errors),
            f"Expected warning in stats.errors on exception, got {orc_err.stats.errors}",
        )


class TestLinkedInSuitabilityTokens(unittest.TestCase):
    """Oct 2026 audit: 100 real AI/ML jobs died on 'No candidate-stack
    overlap' because the two most common title tokens (ai/ml) were missing
    from track_keywords. 52 recovered; bare generics must stay out."""

    def _check(self, title, location="Bengaluru, India"):
        from naukri_agent.core.models import Job
        from naukri_agent.platforms.linkedin import LinkedInPlatform

        plat = LinkedInPlatform.__new__(LinkedInPlatform)
        job = Job(job_id="x", title=title, company="C", url="u",
                  location=location, description="", platform="linkedin")
        return LinkedInPlatform.evaluate_job_suitability(plat, job)

    def test_ai_family_recovers(self):
        for title in [
            "AI/ML Engineer",
            "Gen AI Engineer",
            "AI Voice Agent Developer",
            "Applied AI Engineer",
            "AI Engineer",
            "Forward Deployed AI Engineer",
            "Software Engineer in Test",
            "Junior Full-Stack Developer",
        ]:
            suitable, reason, _score = self._check(title)
            self.assertTrue(suitable, f"{title!r} should pass: {reason}")

    def test_guards_hold(self):
        for title, why in [
            ("Software Engineer", "bare generic, run-377 lesson"),
            ("Software Developer", "bare generic"),
            ("Java Developer", "blocked stack"),
            ("Data Scientist", "blocked family"),
            ("UI/UX Designer", "non-dev"),
        ]:
            suitable, reason, _ = self._check(title)
            self.assertFalse(suitable, f"{title!r} must stay out ({why}): {reason}")

    def test_legit_blocks_unchanged(self):
        self.assertFalse(self._check("Full Stack Engineer AEM + React", location="India")[0])
        self.assertFalse(self._check(
            "Forward Deployed AI/ML Engineer IV", location="United States")[0])
        # Word boundaries: ai/ml must not fire inside other words
        suitable, _, _ = self._check("Airbnb Experience Designer")
        self.assertFalse(suitable)


class TestLinkedInBlockedStep(unittest.IsolatedAsyncioTestCase):
    async def test_extracts_labels_and_text(self):
        from unittest.mock import AsyncMock, MagicMock

        from naukri_agent.platforms.linkedin import LinkedInPlatform

        el = MagicMock()
        el.get_attribute = AsyncMock(return_value="How many years of experience?")
        locs = MagicMock()
        locs.all = AsyncMock(return_value=[el])
        modal = MagicMock()
        modal.locator = MagicMock(return_value=locs)
        qs = await LinkedInPlatform._extract_blocked_questions(
            modal, "Step 6 Additional Questions How many years...")
        self.assertEqual(len(qs), 1)
        self.assertIn("How many years", qs[0]["text"])
        self.assertEqual(qs[0]["kind"], "text")

    async def test_empty_step_returns_empty(self):
        from unittest.mock import AsyncMock, MagicMock

        from naukri_agent.platforms.linkedin import LinkedInPlatform

        locs = MagicMock()
        locs.all = AsyncMock(return_value=[])
        modal = MagicMock()
        modal.locator = MagicMock(return_value=locs)
        self.assertEqual(await LinkedInPlatform._extract_blocked_questions(modal, ""), [])

    async def test_multipage_blob_splits(self):
        """Review #62 verbatim shape: one blob with face-2-face Yes/No, a
        Hyderabad presence Yes/No, and years text inputs must split into
        separate items — answerable ones train, presence stays review."""
        from unittest.mock import AsyncMock, MagicMock

        from naukri_agent.platforms.linkedin import LinkedInPlatform

        locs = MagicMock()
        locs.all = AsyncMock(return_value=[])
        modal = MagicMock()
        modal.locator = MagicMock(return_value=locs)
        blob = (
            "Apply to SRS Consulting Inc 3/4 pages Additional Questions "
            "Are you comfortable for face 2 face interview?* Yes No "
            "This field is required "
            "Are you currently in Hyderabad?* Yes No "
            "This field is required "
            "How many years of work experience do you have with Python?* "
            "How many years of work experience do you have with Docker?*"
        )
        qs = await LinkedInPlatform._extract_blocked_questions(modal, blob)
        kinds = [q["kind"] for q in qs]
        self.assertIn("radio", kinds)
        self.assertIn("text", kinds)
        self.assertTrue(all(len(q["text"]) >= 20 for q in qs))
        self.assertLessEqual(len(qs), 6)

    async def test_counter_debris_not_strong_text(self):
        """'* 1/20 1 of 20 characters' belongs to the previous box — a Yes/No
        question after one must still read as radio, not text."""
        from unittest.mock import AsyncMock, MagicMock

        from naukri_agent.platforms.linkedin import LinkedInPlatform

        locs = MagicMock()
        locs.all = AsyncMock(return_value=[])
        modal = MagicMock()
        modal.locator = MagicMock(return_value=locs)
        blob = ("* 1/20 1 of 20 characters Can you write complex SQL queries?* "
                "Yes No This field is required")
        qs = await LinkedInPlatform._extract_blocked_questions(modal, blob)
        self.assertEqual(len(qs), 1)
        self.assertEqual(qs[0]["kind"], "radio")

    def _btn(self, text, visible=True):
        from unittest.mock import AsyncMock, MagicMock

        btn = MagicMock()
        btn.is_visible = AsyncMock(return_value=visible)
        btn.inner_text = AsyncMock(return_value=text)
        return btn

    def _modal_with_buttons(self, texts):
        from unittest.mock import AsyncMock, MagicMock

        btns = [self._btn(t) for t in texts]
        locs = MagicMock()
        locs.all = AsyncMock(return_value=btns)
        modal = MagicMock()
        modal.locator = MagicMock(return_value=locs)
        return modal

    async def test_fallback_advance_accepts_continue(self):
        from naukri_agent.platforms.linkedin import LinkedInPlatform

        modal = self._modal_with_buttons(["Continue"])
        btn = await LinkedInPlatform._fallback_action_button(modal)
        self.assertIsNotNone(btn)

    async def test_fallback_advance_rejects_back_and_dismiss(self):
        from naukri_agent.platforms.linkedin import LinkedInPlatform

        modal = self._modal_with_buttons(["Back", "Dismiss", "Save and exit"])
        self.assertIsNone(await LinkedInPlatform._fallback_action_button(modal))

    async def test_fallback_advance_rejects_save_and_exit_over_save(self):
        from naukri_agent.platforms.linkedin import LinkedInPlatform

        # "Save and exit" contains "save" but is an abandon path.
        modal = self._modal_with_buttons(["Save and exit"])
        self.assertIsNone(await LinkedInPlatform._fallback_action_button(modal))

    async def test_fallback_advance_rejects_submission_controls(self):
        from naukri_agent.platforms.linkedin import LinkedInPlatform

        modal = self._modal_with_buttons(["Submit", "Submit application", "Send", "Apply"])
        self.assertIsNone(await LinkedInPlatform._fallback_action_button(modal))

    async def test_modal_button_labels_collects_visible(self):
        from naukri_agent.platforms.linkedin import LinkedInPlatform

        modal = self._modal_with_buttons(["Next", "Back"])
        labels = await LinkedInPlatform._modal_button_labels(modal)
        self.assertEqual(labels, ["Next", "Back"])

    async def test_modal_button_labels_never_raises(self):
        from unittest.mock import MagicMock

        from naukri_agent.platforms.linkedin import LinkedInPlatform

        bad = MagicMock()
        bad.locator = MagicMock(side_effect=RuntimeError("detached"))
        self.assertEqual(await LinkedInPlatform._modal_button_labels(bad), [])
        self.assertIsNone(await LinkedInPlatform._fallback_action_button(bad))

    async def test_modal_visible_never_raises(self):
        from unittest.mock import AsyncMock, MagicMock

        from naukri_agent.platforms.linkedin import LinkedInPlatform

        self.assertFalse(await LinkedInPlatform._modal_visible(None))
        bad = MagicMock()
        bad.is_visible = AsyncMock(side_effect=RuntimeError("detached"))
        self.assertFalse(await LinkedInPlatform._modal_visible(bad))
        good = MagicMock()
        good.is_visible = AsyncMock(return_value=True)
        self.assertTrue(await LinkedInPlatform._modal_visible(good))


class TestCheckboxSubmit(unittest.IsolatedAsyncioTestCase):
    """City multi-selects failed silently across runs 268-507: label clicks
    swallowed, Save controls named Done/OK/Confirm. Verify checked-state
    recovery and the drawer-scoped text fallback."""

    def _handler(self):
        from unittest.mock import MagicMock

        from naukri_agent.core.run_policy import RunPolicy
        from naukri_agent.naukri.chatbot import ChatbotHandler

        return ChatbotHandler(MagicMock(), MagicMock(), RunPolicy(
            dry_run=False, side_effects_enabled=True))

    def _box(self, checked_sequence):
        from unittest.mock import AsyncMock, MagicMock

        box = MagicMock()
        box.count = AsyncMock(return_value=1)
        box.is_checked = AsyncMock(side_effect=list(checked_sequence))
        box.evaluate = AsyncMock()
        return box

    def _label_with(self, box_or_none):
        from unittest.mock import AsyncMock, MagicMock

        label = MagicMock()

        def _locator(sel):
            inner = MagicMock()
            if sel == "input[type='checkbox']" and box_or_none is not None:
                inner.count = AsyncMock(return_value=1)
                inner.first = box_or_none
                return inner
            inner.count = AsyncMock(return_value=0)
            return inner

        label.locator = MagicMock(side_effect=_locator)
        return label

    async def test_already_checked_no_reclick(self):
        handler = self._handler()
        box = self._box([True])
        label = self._label_with(box)
        self.assertTrue(await handler._ensure_checkbox_checked(label))
        box.evaluate.assert_not_called()

    async def test_js_recovery_checks_the_box(self):
        handler = self._handler()
        box = self._box([False, True])
        label = self._label_with(box)
        self.assertTrue(await handler._ensure_checkbox_checked(label))
        box.evaluate.assert_called_once()

    async def test_no_input_preserves_old_behavior(self):
        handler = self._handler()
        label = self._label_with(None)
        self.assertTrue(await handler._ensure_checkbox_checked(label))

    async def test_submit_fallback_done_button(self):
        from unittest.mock import AsyncMock, MagicMock, patch

        from naukri_agent.naukri import chatbot as cb_mod

        btn = MagicMock()
        btn.is_visible = AsyncMock(return_value=True)
        btn.count = AsyncMock(return_value=1)
        btn.inner_text = AsyncMock(return_value="Done")
        btn.click = AsyncMock()
        scope = MagicMock()
        scope.locator = MagicMock(return_value=MagicMock(
            all=AsyncMock(return_value=[btn])))
        drawer = scope
        page = MagicMock()

        def _locator(sel):
            m = MagicMock()
            m.count = AsyncMock(return_value=0)
            m.first = m
            return m

        page.locator = MagicMock(side_effect=_locator)
        handler = self._handler()
        handler.page = page
        with patch.object(cb_mod, "first_visible", new=AsyncMock(return_value=drawer)):
            self.assertTrue(await handler._submit())
        btn.click.assert_called_once()

    async def test_submit_no_drawer_no_save_is_false(self):
        from unittest.mock import AsyncMock, MagicMock, patch

        from naukri_agent.naukri import chatbot as cb_mod

        page = MagicMock()

        def _locator(sel):
            m = MagicMock()
            m.count = AsyncMock(return_value=0)
            m.first = m
            return m

        page.locator = MagicMock(side_effect=_locator)
        handler = self._handler()
        handler.page = page
        with patch.object(cb_mod, "first_visible", new=AsyncMock(return_value=None)):
            self.assertFalse(await handler._submit())

    async def test_handler_routes_error_plus_unanswered_to_review(self):
        from unittest.mock import AsyncMock, MagicMock

        from naukri_agent.core.models import ApplicationStatus, Job, SkipReason
        from naukri_agent.core.run_policy import RunPolicy
        from naukri_agent.naukri.apply import ApplyEngine

        page = MagicMock()
        page.url = "https://www.naukri.com/job-listings-1"
        artifacts = MagicMock()
        artifacts.screenshot = AsyncMock(return_value="/tmp/x.png")
        artifacts.capture_failure = AsyncMock(return_value="/tmp/y.png")
        engine = ApplyEngine(page, MagicMock(), artifacts,
                             policy=RunPolicy(dry_run=False, side_effects_enabled=True))
        res = MagicMock(unanswered=[MagicMock()], error="could not submit answer for: X",
                        unfit=None, completed=False, answered=1)
        job = Job(job_id="reco-9", title="SDE", company="Acme",
                  url="https://www.naukri.com/job-listings-1")
        out = await engine._handle_chatbot_result(job, "P", 1, res)
        self.assertEqual(out.status, ApplicationStatus.NEEDS_REVIEW)
        self.assertEqual(out.reason, SkipReason.UNANSWERED_QUESTION)
        self.assertIn("submit also failed", out.detail)
        self.assertEqual(len(out.unanswered_questions), 1)


class TestFreeTextHunter(unittest.IsolatedAsyncioTestCase):
    """Last-resort option hunter: clicks only word-matching short nodes and
    submits only on verified selection (run-268→509 silent streak)."""

    def _handler(self, page):
        from unittest.mock import MagicMock

        from naukri_agent.core.run_policy import RunPolicy
        from naukri_agent.naukri.chatbot import ChatbotHandler

        return ChatbotHandler(page, MagicMock(), RunPolicy(
            dry_run=False, side_effects_enabled=True))

    def _node(self, text, visible=True):
        from unittest.mock import AsyncMock, MagicMock

        el = MagicMock()
        el.is_visible = AsyncMock(return_value=visible)
        el.count = AsyncMock(return_value=1)
        el.inner_text = AsyncMock(return_value=text)
        el.click = AsyncMock()
        el.evaluate = AsyncMock()
        el.focus = AsyncMock()
        el.press = AsyncMock()
        return el

    def _scope(self, nodes, evidence_on=True):
        from unittest.mock import AsyncMock, MagicMock

        scope = MagicMock()
        scope.locator = MagicMock(side_effect=lambda sel: MagicMock(
            all=AsyncMock(return_value=list(nodes)),
            first=MagicMock(
                count=AsyncMock(return_value=1 if evidence_on else 0),
                is_visible=AsyncMock(return_value=True),
            ),
        ))
        return scope

    def _page(self, scope):
        from unittest.mock import MagicMock

        page = MagicMock()
        page.locator = MagicMock(return_value=scope)
        return page

    async def test_verified_click_submits(self):
        from unittest.mock import AsyncMock, MagicMock, patch

        from naukri_agent.naukri import chatbot as cb_mod

        node = self._node("Bengaluru")
        scope = self._scope([node])
        handler = self._handler(self._page(scope))
        with (
            patch.object(cb_mod, "first_visible", new=AsyncMock(return_value=scope)),
            patch.object(cb_mod, "human_pause", new=AsyncMock()),
            patch.object(handler, "_submit", new=AsyncMock(return_value=True)),
        ):
            ok = await handler._answer_free_text_option(
                "Bengaluru", MagicMock(text="Which city?", options=[]))
        self.assertTrue(ok)
        node.click.assert_called_once()

    async def test_no_match_returns_false(self):
        from unittest.mock import AsyncMock, MagicMock, patch

        from naukri_agent.naukri import chatbot as cb_mod

        scope = self._scope([self._node("Pune"), self._node("Chennai")])
        handler = self._handler(self._page(scope))
        with (
            patch.object(cb_mod, "first_visible", new=AsyncMock(return_value=scope)),
            patch.object(cb_mod, "human_pause", new=AsyncMock()),
        ):
            ok = await handler._answer_free_text_option(
                "Bengaluru", MagicMock(text="Which city?", options=[]))
        self.assertFalse(ok)

    async def test_click_without_evidence_keeps_hunting(self):
        from unittest.mock import AsyncMock, MagicMock, patch

        from naukri_agent.naukri import chatbot as cb_mod

        node = self._node("Bengaluru")
        scope = self._scope([node], evidence_on=False)
        handler = self._handler(self._page(scope))
        with (
            patch.object(cb_mod, "first_visible", new=AsyncMock(return_value=scope)),
            patch.object(cb_mod, "human_pause", new=AsyncMock()),
        ):
            ok = await handler._answer_free_text_option(
                "Bengaluru", MagicMock(text="Which city?", options=[]))
        # Click happened (no crash) but no verified selection -> False,
        # never a blind submit.
        self.assertFalse(ok)
        node.click.assert_called_once()

    async def test_giant_container_unclickable(self):
        from unittest.mock import AsyncMock, MagicMock, patch

        from naukri_agent.naukri import chatbot as cb_mod

        big = self._node("Bengaluru " + ("lorem ipsum dolor sit amet " * 10))
        scope = self._scope([big])
        handler = self._handler(self._page(scope))
        with (
            patch.object(cb_mod, "first_visible", new=AsyncMock(return_value=scope)),
            patch.object(cb_mod, "human_pause", new=AsyncMock()),
        ):
            ok = await handler._answer_free_text_option(
                "Bengaluru", MagicMock(text="Which city?", options=[]))
        self.assertFalse(ok)
        big.click.assert_not_called()

    def test_word_boundaries(self):
        from naukri_agent.naukri.chatbot import ChatbotHandler

        self.assertTrue(ChatbotHandler._word_in("bengaluru", "bengaluru, karnataka"))
        self.assertFalse(ChatbotHandler._word_in("ai", "airbnb host"))
        self.assertFalse(ChatbotHandler._word_in("go", "django developer"))
        self.assertFalse(ChatbotHandler._word_in("", "anything"))


class TestPauseRetry(unittest.TestCase):
    """A paused platform must self-heal on cooldown, never skip forever."""

    def test_cooldown_gates_retry(self):
        from naukri_agent.core.orchestrator import _should_retry_paused

        self.assertFalse(_should_retry_paused(None))
        self.assertFalse(_should_retry_paused(0.0))
        self.assertFalse(_should_retry_paused(11.9))
        self.assertTrue(_should_retry_paused(12.0))
        self.assertTrue(_should_retry_paused(72.5))
        self.assertFalse(_should_retry_paused("nonsense"))

    def test_naukri_failure_only_aborts_single_platform_runs(self):
        from naukri_agent.core.orchestrator import _should_abort_on_naukri_failure

        self.assertTrue(_should_abort_on_naukri_failure("naukri", ["naukri"]))
        self.assertFalse(
            _should_abort_on_naukri_failure(
                "naukri", ["naukri", "linkedin", "cutshort", "wellfound", "instahyre"]
            )
        )
        self.assertFalse(_should_abort_on_naukri_failure("linkedin", ["naukri", "linkedin"]))


class TestPauseAgeQuery(unittest.IsolatedAsyncioTestCase):
    async def test_maps_row_and_failures(self):
        from unittest.mock import AsyncMock

        from naukri_agent.db.repository import Repository

        pool = AsyncMock()
        pool.fetchrow = AsyncMock(return_value={"age_h": 13.5})
        repo = Repository(pool)
        self.assertAlmostEqual(
            await repo.platform_pause_age_hours("primary", "linkedin"), 13.5)

        pool2 = AsyncMock()
        pool2.fetchrow = AsyncMock(return_value=None)
        self.assertIsNone(await Repository(pool2).platform_pause_age_hours("p", "l"))

        pool3 = AsyncMock()
        pool3.fetchrow = AsyncMock(side_effect=OSError("down"))
        from unittest import mock

        with mock.patch("asyncio.sleep", new=AsyncMock()):
            self.assertIsNone(
                await Repository(pool3).platform_pause_age_hours("p", "l"))


class TestVerifiedClick(unittest.IsolatedAsyncioTestCase):
    """Run 512: 8 Apply clicks with zero page reaction (React swallowed them
    on detached nodes). Re-click once only on provably dead clicks."""

    def _engine(self, page):
        from unittest.mock import MagicMock

        from naukri_agent.core.run_policy import RunPolicy
        from naukri_agent.naukri.apply import ApplyEngine

        artifacts = MagicMock()
        artifacts.screenshot = MagicMock()
        artifacts.capture_failure = MagicMock()
        # capture_failure is awaited in dead paths; make it awaitable
        from unittest.mock import AsyncMock

        artifacts.capture_failure = AsyncMock(return_value="/tmp/y.png")
        return ApplyEngine(page, MagicMock(), artifacts,
                           policy=RunPolicy(dry_run=False, side_effects_enabled=True))

    async def test_effect_cases(self):
        from unittest.mock import MagicMock

        page = MagicMock()
        page.url = "https://www.naukri.com/job-listings-1"
        engine = self._engine(page)
        engine._popup_opened = True
        self.assertTrue(await engine._submit_effect_seen(("u", True, True, "apply")))
        engine._popup_opened = False

        async def fast_false(sels):
            return False

        engine._fast_check = fast_false
        # url changed
        page.url = "https://www.naukri.com/other"
        self.assertTrue(await engine._submit_effect_seen(
            ("https://www.naukri.com/job-listings-1", True, True, "apply")))
        page.url = "https://www.naukri.com/job-listings-1"

    async def test_button_state_change_is_effect(self):
        from unittest.mock import AsyncMock, MagicMock

        async def fast_false(sels):
            return False

        for pre, post_text, post_enabled, post_present in [
            (("u", True, True, "apply"), "applied", True, True),
            (("u", True, True, "apply"), "apply", False, True),
        ]:
            page = MagicMock()
            page.url = "u"
            state = MagicMock()
            state.count = AsyncMock(return_value=1 if post_present else 0)
            state.inner_text = AsyncMock(return_value=post_text)
            state.is_enabled = AsyncMock(return_value=post_enabled)
            first = MagicMock()
            first.count = state.count
            first.inner_text = state.inner_text
            first.is_enabled = state.is_enabled
            page.locator = MagicMock(return_value=MagicMock(first=first))
            engine = self._engine(page)
            engine._fast_check = fast_false
            self.assertTrue(await engine._submit_effect_seen(pre))

    async def test_dead_click_recovers_with_reclick(self):
        from unittest.mock import AsyncMock, MagicMock, patch

        from naukri_agent.core.models import ApplicationStatus
        from naukri_agent.naukri import apply as apply_mod

        clickbtn = AsyncMock()
        clickbtn.is_visible = AsyncMock(return_value=True)
        clickbtn.scroll_into_view_if_needed = AsyncMock()
        clickbtn.click = AsyncMock()
        clickbtn.evaluate = AsyncMock()
        state = MagicMock()
        state.count = AsyncMock(return_value=1)
        state.inner_text = AsyncMock(return_value="Apply")
        state.is_enabled = AsyncMock(return_value=True)
        listing = MagicMock()
        listing.first = state
        listing.all = AsyncMock(return_value=[clickbtn])
        page = MagicMock()
        page.url = "https://www.naukri.com/job-listings-1"
        page.title = AsyncMock(return_value="Software Engineer")
        page.locator = MagicMock(side_effect=lambda sel: listing if sel == "button#apply-button" else MagicMock(
            first=MagicMock(count=AsyncMock(return_value=0)),
            all=AsyncMock(return_value=[]),
            count=AsyncMock(return_value=0),
        ))
        engine = self._engine(page)
        freshbtn = AsyncMock()
        freshbtn.click = AsyncMock()
        freshbtn.evaluate = AsyncMock()

        async def no_markers(scope, sels, timeout_ms=6000):
            if sels and sels[0] == "button#apply-button":
                return freshbtn
            return None

        async def fast_false(sels):
            return False

        job = MagicMock(job_id="reco-9", title="SDE", company="Acme",
                        url="https://www.naukri.com/job-listings-1")
        with patch.object(apply_mod, "first_visible", new=AsyncMock(side_effect=no_markers)), \
             patch.object(apply_mod, "dismiss_overlays", new=AsyncMock()), \
             patch.object(apply_mod, "human_pause", new=AsyncMock()), \
             patch("asyncio.sleep", new=AsyncMock()), \
             patch.object(engine, "_fast_check", new=AsyncMock(side_effect=fast_false)), \
             patch.object(engine, "_wait_for_post_apply_event", new=AsyncMock(return_value="timeout")), \
             patch.object(engine, "_verify_post_submit", new=AsyncMock(return_value="unknown")):
            outcome = await engine._submit(job, "P", 1, MagicMock())
        # First cascade clicked once + exactly one guarded re-click, then
        # fail-closed (no drawer/markers anywhere in this harness).
        self.assertEqual(clickbtn.click.await_count, 1)
        self.assertEqual(freshbtn.click.await_count, 1)
        self.assertEqual(outcome.status, ApplicationStatus.FAILED)
        self.assertIn("Apply dialog never opened", outcome.detail)


class TestContractionFit(unittest.TestCase):
    """"I'm" vs "I am" silently broke option fitting (Q#42 Gurugram screener
    went unresolved despite an exact-phrase KB key)."""

    def test_expansion_unit(self):
        from naukri_agent.core.answers import _expand_contractions

        self.assertEqual(_expand_contractions("i'm outside ncr"), "i am outside ncr")
        self.assertEqual(_expand_contractions("do not relocate"), "do not relocate")
        self.assertEqual(_expand_contractions("can't relocate"), "cannot relocate")

    def test_q42_resolves_to_relocate_option(self):
        from naukri_agent.core.models import ScreeningQuestion

        cfg = AgentConfig.load()
        from naukri_agent.core.answers import AnswerEngine

        eng = AnswerEngine(kb=[(k, v) for k, v in cfg.answers.items()],
                           profile_answers={}, strict=True)
        q = ScreeningQuestion(
            text="This role is fully in-office at Sector 65, Gurugram. Which describes you?",
            kind="radio",
            options=["I live in Gurugram",
                     "I live elsewhere in Delhi NCR and can commute daily",
                     "I am outside NCR and will relocate before joining",
                     "I canoot relocate / I am looking for remote or hybrid"],
        )
        r = eng.resolve(q)
        self.assertIsNotNone(r)
        self.assertIn("relocate before joining", r.value)
        self.assertNotIn("Gurugram', 'I live", r.value)

    def test_q41_resolves_to_url(self):
        from naukri_agent.core.models import ScreeningQuestion

        cfg = AgentConfig.load()
        from naukri_agent.core.answers import AnswerEngine

        eng = AnswerEngine(kb=[(k, v) for k, v in cfg.answers.items()],
                           profile_answers={}, strict=True)
        q = ScreeningQuestion(
            text="Please submit your portfolio link (if you have a portfolio) or share a link to your best work",
            kind="text", options=[],
        )
        r = eng.resolve(q)
        self.assertIsNotNone(r)
        self.assertIn("github.com/maheshchichkoti", r.value)


class TestRun587592LinkedInLongForm(unittest.TestCase):
    """Runs 587/590-592: long-form LinkedIn screening forms. Every answer
    below is backed by the AI/Python profile's own skills; the two questions
    with no honest answer must stay queued for a human (never fabricated)."""

    # (review id, question text, kind, options, expected answer)
    CASES: ClassVar = [
        (261, ("Do you have an educational background in any of these domains: "
              "Electronics, Mechanical, or Mechatronics Engineering?"),
         "radio", ["Yes", "No", "Skip this question"], "No"),
        (262, ("Apply to EaseMyTrip.com 3/4 pages Additional Questions How many "
              "years of hands-on professional experience do you have in AI/ML "
              "development, including Generative AI and Large Language Models "
              "(LLMs)?"),
         "text", [], "2"),
        (263, ("Have you independently developed and deployed production-ready "
              "Generative AI applications using OpenAI, Claude, Gemini, Llama or "
              "other LLMs?"),
         "radio", ["Yes", "No"], "Yes"),
        (264, ("Do you have hands-on experience building AI agents, RAG pipelines, "
              "vector databases and LLM orchestration using LangChain, LangGraph "
              "or similar frameworks?"),
         "radio", ["Yes", "No"], "Yes"),
        (265, ("Have you developed AI-powered conversational assistants or "
              "autonomous agents that integrate with external APIs to execute "
              "real-world tasks?"),
         "radio", ["Yes", "No"], "Yes"),
        (266, ("Do you have hands-on experience with Python, FastAPI, cloud "
              "deployment (AWS/GCP/Azure) and optimizing LLM applications for "
              "latency, accuracy and cost?"),
         "radio", ["Yes", "No"], "Yes"),
        (267, "What is your expected annual CTC in \u20b9 lakh (LPA)?",
         "text", [], "7"),
        (288, ("Apply to Greyhorse Clearinghouse LLC 3/4 pages Additional "
              "Questions Can you Design, Build, and Deploy an AI Agent(s) within "
              "Two Weeks?"),
         "radio", ["Yes", "No"], "Yes"),
        (289, ("Do you understand that this is a Contractor Engagement, with "
              "Compensation paid against Completed and Approved Milestones under "
              "the Contract?"),
         "radio", ["Yes", "No"], "Yes"),
        (290, ("Do you understand that Contract Renewal will depend on your "
              "Delivery and Performance?"),
         "radio", ["Yes", "No"], "Yes"),
    ]

    def _eng(self, profile_name="AI / Python Engineer"):
        from naukri_agent.core.answers import AnswerEngine

        cfg = AgentConfig.load()
        prof = next(p for p in cfg.profiles if p.name == profile_name)
        return AnswerEngine(
            kb=[(k, v) for k, v in cfg.answers.items()],
            profile_answers=dict(prof.answers),
            strict=True,
            experience=cfg.experience_for(prof),
        )

    def test_long_form_answers_resolve_from_config(self):
        from naukri_agent.core.models import ScreeningQuestion

        eng = self._eng()
        for rid, text, kind, options, expected in self.CASES:
            with self.subTest(review=rid):
                r = eng.resolve(
                    ScreeningQuestion(text=text, kind=kind, options=list(options))
                )
                self.assertIsNotNone(r, f"#{rid} unresolved")
                self.assertEqual(r.value, expected, f"#{rid}")

    def test_assessment_instruction_replies_approved_note(self):
        # Reviews #28/#30 RCA (2026-09-29, policy confirmed 2026-10-26):
        # autoproctor/assessment prompts are instructions, not questions. The
        # user resolved #28 by hand with a status note, so the engine replays
        # that exact wording instead of parking the flow in human review.
        from naukri_agent.core.answers import ASSESSMENT_GATE_NOTE
        from naukri_agent.core.models import ScreeningQuestion

        r = self._eng("Full Stack / Web Developer").resolve(ScreeningQuestion(
            text="Please submit the online assessment : "
                 "https://www.autoproctor.co/tests/bfIxNc90WC/instructions/",
            kind="text", options=[]))
        self.assertEqual(r.value, ASSESSMENT_GATE_NOTE)
        self.assertEqual(r.source, "assessment_gate")

    def test_assessment_gate_negative_controls(self):
        # Sentinels that must NOT trip the gate: testing-vocabulary questions
        # carry no URL (they resolve via the KB or stay unresolved — either is
        # fine, as long as the decision does not come from the gate); and
        # option-backed questions never gate even when they carry a URL.
        from naukri_agent.core.models import ScreeningQuestion

        r = self._eng().resolve(ScreeningQuestion(
            text="What is your experience with automated testing?",
            kind="text", options=[]))
        if r is not None:
            self.assertNotEqual(r.source, "assessment_gate")

        r = self._eng().resolve(ScreeningQuestion(
            text="How do you approach debugging production test failures?",
            kind="text", options=[]))
        self.assertIsNone(r)

        r = self._eng().resolve(ScreeningQuestion(
            text="Complete the technical test https://example.com/x",
            kind="radio", options=["Yes", "No"]))
        if r is not None:
            self.assertNotEqual(r.source, "assessment_gate")

    def test_unanswerable_questions_stay_unresolved(self):
        # #38 offers only "4 Yrs"/"4+ Yrs" for Node.js while the profile
        # claims 2.5+ years — stays in review, never affirms.
        from naukri_agent.core.models import ScreeningQuestion

        r = self._eng("Full Stack / Web Developer").resolve(ScreeningQuestion(
            text="Relevant Experience in Node.js",
            kind="radio", options=["4 Yrs", "4+ Yrs"]))
        self.assertIsNone(r)


class TestRun569Unanswered(unittest.TestCase):
    """Run 569 (#65-79): 15 screening questions queued for review in one
    run. Root causes, one per failure class."""

    def _eng(self, profile_name="AI / Python Engineer"):
        from naukri_agent.core.answers import AnswerEngine

        cfg = AgentConfig.load()
        prof = next(p for p in cfg.profiles if p.name == profile_name)
        return AnswerEngine(
            kb=[(k, v) for k, v in cfg.answers.items()],
            profile_answers=dict(prof.answers),
            strict=True,
            experience=cfg.experience_for(prof),
        )

    def test_role_question_resolves_profile_title(self):
        from naukri_agent.core.models import ScreeningQuestion

        r = self._eng("AI / Python Engineer").resolve(ScreeningQuestion(
            text="What role / roles you are applying for?",
            kind="text", options=[]))
        self.assertIsNotNone(r)
        self.assertIn("AI", r.value)
        r = self._eng("Full Stack / Web Developer").resolve(ScreeningQuestion(
            text="What role / roles you are applying for?",
            kind="text", options=[]))
        self.assertIsNotNone(r)
        self.assertIn("Full Stack", r.value)

    def test_tenure_beats_language_list(self):
        # "How many years ... Python?" must answer years, never the
        # "programming language" skill list.
        from naukri_agent.core.models import ScreeningQuestion

        r = self._eng("Full Stack / Web Developer").resolve(ScreeningQuestion(
            text="Apply to techolution 3/4 pages Additional Questions "
                 "How many years of work experience do you have with "
                 "Python (Programming Language)?",
            kind="text", options=[]))
        self.assertIsNotNone(r)
        self.assertEqual(r.value.strip(), "2")

    def test_more_than_5_years_is_no(self):
        from naukri_agent.core.models import ScreeningQuestion

        r = self._eng("Full Stack / Web Developer").resolve(ScreeningQuestion(
            text="Do you have more than 5 years of exp?",
            kind="text", options=[]))
        self.assertIsNotNone(r)
        self.assertEqual(r.value, "No")

    def test_foreign_presence_is_no(self):
        from naukri_agent.core.models import ScreeningQuestion

        r = self._eng().resolve(ScreeningQuestion(
            text="Are you currently based in Gurgaon?",
            kind="radio", options=["Yes", "No"]))
        self.assertIsNotNone(r)
        self.assertEqual(r.value, "No")

    def test_compensation_below_30l_is_yes(self):
        # Expected 7 LPA <= 30. Guards the "nit"-in-"opportunity"
        # substring false positive that answered No.
        from naukri_agent.core.models import ScreeningQuestion

        r = self._eng().resolve(ScreeningQuestion(
            text="Is your expected annual compensation for this opportunity "
                 "less than 30 lakhs?",
            kind="radio", options=["Yes", "No"]))
        self.assertIsNotNone(r)
        self.assertEqual(r.value, "Yes")

    def test_opportunity_never_matches_nit(self):
        from naukri_agent.core.models import ScreeningQuestion

        r = self._eng().resolve(ScreeningQuestion(
            text="Is this opportunity open to freshers?",
            kind="radio", options=["Yes", "No"]))
        # Must not resolve via the "nit" (NIT college) KB entry.
        if r is not None:
            self.assertNotEqual(r.matched_pattern, "nit")

    def test_self_describe_picks_independent_not_lead(self):
        # Run 571 #94: seniority gradient. OPT2 (independent IC) is the
        # truthful pick at 3y; OPT3 (guide architecture + review others)
        # claims lead-level work and must never win.
        from naukri_agent.core.models import ScreeningQuestion

        opts = [
            "I need detailed implementation instructions and regular technical guidance.",
            "I own individual tasks but need help planning changes across the stack.",
            "I independently plan, build, test, and deploy features across the stack.",
            "I independently deliver features and also guide architecture and review other engineers work.",
        ]
        eng = self._eng("Full Stack / Web Developer")
        r = eng.resolve(ScreeningQuestion(
            text="Which best describes your experience independently delivering full stack features?",
            kind="radio", options=opts))
        self.assertIsNotNone(r)
        self.assertEqual(r.value, opts[2])

    def test_self_describe_unknown_skill_stays_review(self):
        from naukri_agent.core.models import ScreeningQuestion

        opts = ["Beginner.", "I independently deliver and guide architecture."]
        r = self._eng("Full Stack / Web Developer").resolve(ScreeningQuestion(
            text="Which best describes your experience with COBOL mainframes?",
            kind="radio", options=opts))
        self.assertIsNone(r)

    def test_self_describe_lead_only_stays_review(self):
        # Every option claims lead work: answering any of them is a lie.
        from naukri_agent.core.models import ScreeningQuestion

        r = self._eng("Full Stack / Web Developer").resolve(ScreeningQuestion(
            text="Which best describes your experience leading enterprise architecture?",
            kind="radio", options=[
                "I set org-wide architecture and mentor principal engineers.",
                "I guide architecture and review other engineers work."]))
        self.assertIsNone(r)

    def test_run572_kb_patterns(self):
        """Run 572 #95-118: all new KB patterns resolve correctly."""
        from naukri_agent.core.models import ScreeningQuestion

        eng = self._eng("AI / Python Engineer")
        cases = [
            ("Which best describes your experience independently delivering full stack features?",
             "radio",
             ["I need detailed implementation instructions and regular technical guidance.",
              "I own individual tasks but need help planning changes across the stack.",
              "I independently plan, build, test, and deploy features across the stack.",
              "I independently deliver features and also guide architecture and review other engineers work."],
             "I independently plan, build, test, and deploy features across the stack."),
            ("How many years of work experience do you have with FastAPI?", "text", [], "2"),
            ("How many years of experience do you have shipping LLM or RAG features to production?", "text", [], "2"),
            ("Have you built retrieval using embeddings and vector search (pgvector, Pinecone, Weaviate, Qdrant, etc.) in a production system?",
             "radio", ["Yes", "No"], "Yes"),
            ("Have you designed an offline evaluation set or LLM-as-judge scoring to measure chat or retrieval quality?",
             "radio", ["Yes", "No"], "Yes"),
            ("Have you implemented tool/function calling and streaming responses (SSE or WebSockets) with an LLM API?",
             "radio", ["Yes", "No"], "Yes"),
            ("Are you comfortable with a salary range of 5-8 LPA?", "radio", ["Yes", "No"], "Yes"),
            ("Do you have at least 5.5 years of professional, hands-on Python software development experience, with Python as a language you have personally used to build and maintain software?",
             "text", [], "No"),
            ("Have you personally designed, coded, tested and deployed production-grade Python applications, backend services or APIs—not just notebooks, scripts for analysis, or proof-of-concept AI models?",
             "radio", ["Yes", "No"], "Yes"),
            ("Have you personally investigated a production incident, identified its root cause and implemented a permanent technical fix?",
             "radio", ["Yes", "No"], "Yes"),
            ("Have you used Git-based version control, code reviews and automated unit/integration testing as part of a professional software delivery process?",
             "radio", ["Yes", "No"], "Yes"),
            ("Have you personally worked with CI/CD pipelines to test, package, deploy or release software into production?",
             "radio", ["Yes", "No"], "Yes"),
            ("Have you used Infrastructure as Code (for example, Terraform, AWS CloudFormation or AWS CDK) to provision or manage infrastructure in a real project?",
             "radio", ["Yes", "No"], "No"),
        ]
        for text, kind, opts, expected in cases:
            r = eng.resolve(ScreeningQuestion(text=text, kind=kind, options=opts))
            self.assertIsNotNone(r, f"unanswered: {text[:80]}")
            self.assertEqual(r.value, expected, f"wrong answer for: {text[:80]}")

    def test_linkedin_field_length_truncates(self):
        """LinkedIn overlong answers must truncate, not return empty."""
        from naukri_agent.platforms.linkedin import _fit_field_length

        self.assertEqual(_fit_field_length("short", 10), "short")
        self.assertEqual(_fit_field_length("this is too long", 10), "this is to")
        self.assertEqual(_fit_field_length("exact10chr", 10), "exact10chr")
        self.assertEqual(_fit_field_length("no limit", None), "no limit")


class TestUnclaimedSkillPolicy(unittest.TestCase):
    """Run-604 era: blanket No for every unclaimed skill wasted apply
    slots on roles the resume honestly supports. Hybrid policy
    (user-approved): an adjacent instrument of the claimed stack answers
    Yes, a clearly unrelated specialisation answers No, and anything the
    lists do not name defaults to No. An explicit 0 in the map keeps
    precedence over both lists — a truthful zero stays a truthful zero."""

    def _ea(self, **kw):
        from naukri_agent.core.answers import ExperienceAnswers

        base = {
            "skills": {"python": 2.5, "react": 2.0},
            "unclaimed_yes": ["playwright", "web development", "web technologies"],
            "unclaimed_no": ["java", "spring"],
        }
        base.update(kw)
        return ExperienceAnswers(**base)

    # --- pure verdict table -------------------------------------------------

    def test_verdict_adjacent_is_yes(self):
        self.assertEqual(self._ea().unclaimed_verdict("Playwright automation"), "yes")

    def test_verdict_unrelated_is_no(self):
        self.assertEqual(self._ea().unclaimed_verdict("Core Java servlets"), "no")

    def test_verdict_unmatched_is_none(self):
        self.assertIsNone(self._ea().unclaimed_verdict("Knitting"))

    def test_verdict_reverse_containment(self):
        # List phrase may be broader than the question's terminology.
        self.assertEqual(self._ea().unclaimed_verdict("web development services"), "yes")

    def test_verdict_empty_fragment_is_none(self):
        self.assertIsNone(self._ea().unclaimed_verdict("   "))

    # --- end-to-end answer derivation ---------------------------------------

    def _eng(self, **kw):
        from naukri_agent.core.answers import AnswerEngine

        return AnswerEngine(kb=[], profile_answers={}, strict=True,
                            experience=self._ea(**kw))

    def test_engine_adjacent_named_yes(self):
        from naukri_agent.core.models import ScreeningQuestion

        r = self._eng().resolve(ScreeningQuestion(
            text="Do you have experience with Playwright automation?",
            kind="radio", options=["Yes", "No"]))
        self.assertIsNotNone(r)
        self.assertEqual(r.value, "Yes")
        self.assertIn("skill-adjacent", r.matched_pattern)

    def test_engine_unrelated_named_no(self):
        from naukri_agent.core.models import ScreeningQuestion

        r = self._eng().resolve(ScreeningQuestion(
            text="Do you have experience with Core Java servlets?",
            kind="radio", options=["Yes", "No"]))
        self.assertIsNotNone(r)
        self.assertEqual(r.value, "No")
        self.assertIn("skill-absent", r.matched_pattern)

    def test_engine_unmatched_defaults_no(self):
        # Neither list names it: the safe default (No) must hold.
        from naukri_agent.core.models import ScreeningQuestion

        r = self._eng().resolve(ScreeningQuestion(
            text="Do you have experience with knitting?",
            kind="radio", options=["Yes", "No"]))
        self.assertIsNotNone(r)
        self.assertEqual(r.value, "No")
        self.assertIn("skill-absent", r.matched_pattern)

    def test_engine_yes_verdict_without_yes_option_falls_through(self):
        # A "yes" verdict must never degrade to a fitted "No" just because
        # the form did not offer an affirmative option yet — leave it
        # unresolved (later heuristics/question-family logic get a chance).
        from naukri_agent.core.models import ScreeningQuestion

        r = self._eng().resolve(ScreeningQuestion(
            text="Do you have experience with web technologies?",
            kind="radio", options=["No", "Maybe"]))
        self.assertIsNone(r)

    def test_engine_explicit_zero_beats_adjacency_list(self):
        # "java: 0" stays a truthful zero even if someone also put java on
        # the adjacency yes-list.
        from naukri_agent.core.models import ScreeningQuestion

        r = self._eng(skills={"python": 2.5, "react": 2.0, "java": 0.0},
                      unclaimed_yes=["playwright", "java"],
                      unclaimed_no=[]).resolve(ScreeningQuestion(
            text="Do you have experience with Java?",
            kind="radio", options=["Yes", "No"]))
        self.assertIsNotNone(r)
        self.assertEqual(r.value, "No")
        self.assertIn("skill-zero", r.matched_pattern)


class TestLinkedInFieldGuards(unittest.TestCase):
    """Q#40: typo'd/singular numeric labels fell through to the 140-char
    generic bio and died on maxlength validation."""

    def test_numeric_cue_variants(self):
        from naukri_agent.platforms.linkedin import _numeric_label_cue

        for label in ["How many years of exp in RAG?",
                      "What is your overal year of exp?",
                      "Yoe in building Production AI Agent applications?",
                      "YOE in MLops",
                      "Total yr of experience", "Notice period (days)",
                      "Current CTC (LPA)",
                      # Run 590 (FDE): a 136-char bio landed in a 20-char
                      # "Number of ..." box because "number of" was not a
                      # numeric cue and fell through to the generic bio.
                      "Number of successful Customer Deployments",
                      "Number of months of FDE experience"]:
            self.assertTrue(_numeric_label_cue(label.lower()), label)
        for label in ["Area of expertise", "Expected joining bonus",
                      "Describe yourself", "Primary skill"]:
            self.assertFalse(_numeric_label_cue(label.lower()), label)

    def test_field_length_fit(self):
        from naukri_agent.platforms.linkedin import _fit_field_length

        self.assertEqual(_fit_field_length("2", 20), "2")
        self.assertEqual(_fit_field_length("Bengaluru", None), "Bengaluru")
        self.assertEqual(_fit_field_length("x" * 140, 20), "x" * 20)
        self.assertEqual(_fit_field_length("x" * 20, 20), "x" * 20)


class TestNotifierHeaderLevel(unittest.IsolatedAsyncioTestCase):
    """Run 589 was paged as "🚨 FAILED ... partial — 3 applied".

    `is_error` still decides whether we notify; the header must describe the
    actual run outcome so a partial run does not read as a catastrophe.
    """

    def test_level_prefixes(self):
        from naukri_agent.notify.notifier import header_prefix

        self.assertEqual(header_prefix("failed", is_error=True), "🚨 FAILED")
        self.assertEqual(header_prefix("partial", is_error=True), "⚠️ PARTIAL")
        self.assertEqual(header_prefix("success", is_error=False), "🚀 SUCCESS")

    def test_missing_level_falls_back_to_is_error(self):
        from naukri_agent.notify.notifier import header_prefix

        self.assertEqual(header_prefix(None, is_error=True), "🚨 FAILED")
        self.assertEqual(header_prefix(None, is_error=False), "🚀 SUCCESS")
        self.assertEqual(header_prefix("running"), "🚀 SUCCESS")

    async def test_telegram_uses_partial_prefix_on_job_failures(self):
        from unittest.mock import MagicMock, patch

        from naukri_agent.notify.notifier import TelegramNotifier

        sent = {}

        async def fake_post(self, url, json):
            sent.update(json)
            return MagicMock(status_code=200, text="ok")

        with patch("httpx.AsyncClient.post", new=fake_post):
            await TelegramNotifier("token", "chat").send(
                "Naukri agent", "body", is_error=True, level="partial"
            )
        self.assertIn("⚠️ PARTIAL: Naukri agent", sent["text"])
        self.assertNotIn("🚨", sent["text"])


class TestLinkedInVerifySubmit(unittest.IsolatedAsyncioTestCase):
    """Post-submit sweep: any confirmation signal counts; silence doesn't."""

    def _plat(self):
        from unittest.mock import MagicMock

        from naukri_agent.platforms.linkedin import LinkedInPlatform

        plat = LinkedInPlatform.__new__(LinkedInPlatform)
        plat.page = MagicMock()
        return plat

    async def _verify(self, first_visible_map):
        from unittest.mock import AsyncMock, patch

        from naukri_agent.platforms import linkedin as li_mod

        plat = self._plat()

        async def fake_first_visible(scope, sels, timeout_ms=6000):
            key = tuple(sels)
            return first_visible_map.get(key)

        job = MagicMock(job_id="linkedin-1")
        plat.page.url = "https://www.linkedin.com/jobs/view/1/"
        with patch.object(li_mod, "first_visible", new=AsyncMock(side_effect=fake_first_visible)), \
             patch.object(li_mod, "click_if_present", new=AsyncMock(return_value=False)), \
             patch.object(li_mod, "human_pause", new=AsyncMock()):
            return await plat._verify_submit(MagicMock(), job)

    def _sentinel(self, name):
        from unittest.mock import MagicMock

        m = MagicMock()
        m.__str__ = lambda s: name
        return m

    async def test_confirmation_counts(self):
        from unittest.mock import MagicMock

        marker = MagicMock()
        m = await self._verify({
            ("[role='dialog'] :text-is('Application sent')",
             "[role='dialog'] :text-is('Your application was sent')",
             "[data-test-modal] :text-is('Application sent')",
             "[data-test-modal] :text-is('Your application was sent')",
             "dialog[open] :text-is('Application sent')",
             "dialog[open] :text-is('Your application was sent')"): marker,
        })
        self.assertTrue(m)

    async def test_closed_modal_without_confirmation_fails(self):
        self.assertFalse(await self._verify({}))

    async def test_disabled_submit_does_not_pass_validation(self):
        modal = MagicMock()
        modal.evaluate = AsyncMock()
        submit = MagicMock()
        submit.is_enabled = AsyncMock(return_value=False)

        self.assertFalse(await self._plat()._submission_ready(modal, submit))
        modal.evaluate.assert_not_awaited()

    def test_guessed_skill_tenure_goes_to_review(self):
        from naukri_agent.core.answers import ResolvedAnswer
        from naukri_agent.core.models import ScreeningQuestion

        platform = self._plat()
        platform._screening_review = []
        platform.answers = MagicMock()
        question = ScreeningQuestion("How many years of experience with Elixir?", "text")
        platform.answers.resolve.return_value = ResolvedAnswer(
            "1", "experience:unlisted_default:elixir", "experience-map"
        )
        self.assertIsNone(platform._resolve_screening(question))
        self.assertEqual(platform._screening_review, [{"text": question.text, "kind": "text", "options": []}])

        platform.answers.resolve.return_value = ResolvedAnswer("2", "experience:elixir", "experience-map")
        self.assertEqual(platform._resolve_screening(question).value, "2")

    async def test_open_modal_no_markers_fails(self):
        from unittest.mock import AsyncMock, MagicMock, patch

        from naukri_agent.platforms import linkedin as li_mod

        modal = MagicMock()
        plat = self._plat()
        job = MagicMock(job_id="li-1")

        async def fake_first_visible(scope, sels, timeout_ms=6000):
            joined = " ".join(sels)
            if "Application sent" in joined and "dialog" in joined:
                return None
            if "Application submitted" in joined or "'Applied'" in joined:
                return None
            return modal  # modal container still present

        with patch.object(li_mod, "first_visible", new=AsyncMock(side_effect=fake_first_visible)), \
             patch.object(li_mod, "click_if_present", new=AsyncMock(return_value=False)), \
             patch.object(li_mod, "human_pause", new=AsyncMock()):
            self.assertFalse(await plat._verify_submit(modal, job))


class TestWalkinByTitle(unittest.IsolatedAsyncioTestCase):
    """Run 526: 'Walk-in || Python Software Developer' failed classification
    because the tab title lacked the marker. The posting title carries it
    unambiguously — trust it before failing."""

    def _engine(self, page):
        from unittest.mock import AsyncMock, MagicMock

        from naukri_agent.core.run_policy import RunPolicy
        from naukri_agent.naukri.apply import ApplyEngine

        artifacts = MagicMock()
        artifacts.screenshot = AsyncMock(return_value="/tmp/x.png")
        artifacts.capture_failure = AsyncMock(return_value="/tmp/y.png")
        return ApplyEngine(page, MagicMock(), artifacts,
                           policy=RunPolicy(dry_run=False, side_effects_enabled=True))

    async def _classify(self, title):
        from unittest.mock import AsyncMock, MagicMock, patch

        from naukri_agent.core.models import Job
        from naukri_agent.naukri import apply as apply_mod

        page = MagicMock()
        page.goto = AsyncMock()
        page.url = "https://www.naukri.com/job-listings-1"
        engine = self._engine(page)
        job = Job(job_id="reco-w", title=title, company="C",
                  url="https://www.naukri.com/job-listings-1")
        with patch.object(apply_mod, "first_visible", new=AsyncMock(return_value=None)), \
             patch.object(apply_mod, "dismiss_overlays", new=AsyncMock()), \
             patch.object(apply_mod, "human_pause", new=AsyncMock()), \
             patch.object(engine, "_state", new=AsyncMock(return_value="unknown")):
            return await engine.apply(job, "P")

    async def test_walkin_title_skips_clean(self):
        from naukri_agent.core.models import ApplicationStatus, SkipReason

        out = await self._classify("Walk-in || Python Software Developer")
        self.assertEqual(out.status, ApplicationStatus.SKIPPED)
        self.assertEqual(out.reason, SkipReason.WALKIN)

    async def test_plain_title_still_fails_closed(self):
        from naukri_agent.core.models import ApplicationStatus

        out = await self._classify("Software Engineer")
        self.assertEqual(out.status, ApplicationStatus.FAILED)
        self.assertIn("not resolvable", out.detail)
        # Run 589's failure was opaque. The detail must now carry the page
        # identity even when no button labels are readable, so alert triage
        # can tell a dead page from an unrecognised apply UI.
        self.assertIn("job-listings-1", out.detail)


class TestCityAndBasedQuestions(unittest.TestCase):
    """Q#39/45/46/47: city boxes get cities, based-in questions get Yes —
    never a bare Yes typed into a city field."""

    def _eng(self):
        from naukri_agent.core.answers import AnswerEngine

        cfg = AgentConfig.load()
        return AnswerEngine(kb=[(k, v) for k, v in cfg.answers.items()],
                            profile_answers={}, strict=True)

    def test_city_select_resolves_bengaluru(self):
        from naukri_agent.core.models import ScreeningQuestion

        eng = self._eng()
        for opts in ([], ["Bengaluru", "Pune", "Mumbai"]):
            r = eng.resolve(ScreeningQuestion(
                text="Please select the city you are currently residing or willing to relocate to",
                kind="text", options=list(opts)))
            self.assertIsNotNone(r, opts)
            self.assertEqual(r.value, "Bengaluru", opts)
        # Home city absent: willingness fallback picks first non-negative
        # option (documented behavior — user is relocate-willing broadly).
        r = eng.resolve(ScreeningQuestion(
            text="Please select the city you are currently residing or willing to relocate to",
            kind="text", options=["Pune", "Mumbai"]))
        self.assertIsNotNone(r)
        self.assertEqual(r.value, "Pune")

    def test_based_in_bengaluru_yes_mumbai_never(self):
        from naukri_agent.core.models import ScreeningQuestion

        eng = self._eng()
        r = eng.resolve(ScreeningQuestion(
            text="Are you based in Bengaluru?", kind="radio",
            options=["Yes", "No", "Skip this question"]))
        self.assertIsNotNone(r)
        self.assertEqual(r.value, "Yes")
        # Mumbai must NOT resolve Yes (would be a lie). Since run 569 #73 it
        # resolves No — the truthful Yes/No answer for a known-foreign hub —
        # instead of burning the application in review.
        r2 = eng.resolve(ScreeningQuestion(
            text="Are you based in Mumbai?", kind="radio",
            options=["Yes", "No"]))
        self.assertIsNotNone(r2)
        self.assertEqual(r2.value, "No")


class TestCutshortTextareaAttribution(unittest.IsolatedAsyncioTestCase):
    """Run 539: a compensation label from a NEIGHBORING question leaked into
    a demo-testing box, pasting CTC boilerplate as its answer."""

    def _bot(self):
        from unittest.mock import MagicMock

        from naukri_agent.core.answers import AnswerEngine
        from naukri_agent.platforms.cutshort import CutshortChatbot

        answers = AnswerEngine(
            kb=[],
            profile_answers={"current ctc": "4", "expected ctc": "7",
                             "notice period": "0 days"},
            strict=True,
        )
        return CutshortChatbot(MagicMock(), answers, max_questions=1)

    def _form_page(self):
        from unittest.mock import AsyncMock, MagicMock

        ta = MagicMock()
        ta.is_visible = AsyncMock(return_value=True)
        ta.input_value = AsyncMock(return_value="")
        ta.fill = AsyncMock()
        ta.dispatch_event = AsyncMock()
        ta.scroll_into_view_if_needed = AsyncMock()

        label_first = MagicMock()
        label_first.count = AsyncMock(return_value=1)
        li_inner = MagicMock()
        li_inner.count = AsyncMock(return_value=1)
        li_inner.count = AsyncMock(return_value=1)

        def _ta_locator(sel):
            if sel == "xpath=ancestor::li[1]":
                return MagicMock(first=li_inner)
            if "label" in sel:
                return MagicMock(first=label_first)
            empty = MagicMock()
            empty.count = AsyncMock(return_value=0)
            empty.all = AsyncMock(return_value=[])
            empty.first = MagicMock()
            return empty

        ta.locator = MagicMock(side_effect=_ta_locator)

        form = MagicMock()
        form.count = AsyncMock(return_value=1)
        form.is_visible = AsyncMock(return_value=True)
        form.first = form
        form.locator = MagicMock(side_effect=lambda sel: MagicMock(
            all=AsyncMock(return_value=[ta]),
            count=AsyncMock(return_value=1),
            first=ta,
        ) if "textarea" in sel else MagicMock(
            all=AsyncMock(return_value=[]),
            count=AsyncMock(return_value=0),
            first=MagicMock(),
        ))

        page = MagicMock()
        page.locator = MagicMock(side_effect=lambda sel: form if sel.startswith("form:has") else MagicMock(
            all=AsyncMock(return_value=[]),
            count=AsyncMock(return_value=0),
            first=MagicMock(),
        ))
        return page, ta, label_first, li_inner

    async def _run_with_texts(self, label_text, li_text):
        from unittest.mock import AsyncMock, patch

        from naukri_agent.platforms import cutshort as cs_mod

        page, ta, label_first, li_inner = self._form_page()

        async def fake_safe_text(loc):
            if loc is label_first:
                return label_text
            if loc is li_inner:
                return li_text
            return ""

        bot = self._bot()
        bot.page = page
        with patch.object(cs_mod, "safe_text", new=AsyncMock(side_effect=fake_safe_text)), \
             patch.object(cs_mod, "human_pause", new=AsyncMock()), \
             patch.object(cs_mod, "first_visible", new=AsyncMock(return_value=None)):
            await bot.run()
        return bot, ta

    async def test_neighbor_label_discarded_and_queued(self):
        bot, ta = await self._run_with_texts(
            "What compensation do you expect, with currency and pay period?",
            "What can break in your demo? How did you test loading states?",
        )
        ta.fill.assert_not_called()
        self.assertEqual(len(bot.unanswered), 1)
        self.assertIn("demo", bot.unanswered[0]["text"].lower())
        self.assertEqual(bot.unanswered[0]["kind"], "text")

    async def test_own_label_still_fills(self):
        bot, ta = await self._run_with_texts(
            "What compensation do you expect, with currency and pay period?",
            "What compensation do you expect, with currency and pay period? CTC range here.",
        )
        ta.fill.assert_called_once()
        filled = ta.fill.await_args.args[0]
        self.assertIn("Current CTC: 4", filled)
        self.assertEqual(bot.unanswered, [])

    def test_primary_topic_window(self):
        from naukri_agent.platforms.cutshort import _primary_topic

        self.assertTrue(_primary_topic("What compensation do you expect?", ["compensation"]))
        self.assertTrue(_primary_topic("Phone number for contact", ["phone"]))
        # Buried past the window: attribution noise, not a pay question.
        self.assertFalse(_primary_topic("x" * 200 + " compensation", ["compensation"]))
        self.assertFalse(_primary_topic("Describe your demo", ["ctc", "salary"]))


class TestCutshortDateFileRadiogroupFills(unittest.IsolatedAsyncioTestCase):
    """Run 642: the in-modal Cutshort questionnaire hard-stalled the apply.

    Three gaps, all verified from the run's DOM: the notice-period end date
    rendered as a date/dated-text input the chatbot filled with "0 days"
    (invalid for dd-mm-yyyy) or never filled at all; "Employment status"
    rendered as div[role='radiogroup'] with no <fieldset>, invisible to the
    fieldset scanner; and the resume input[type=file] was never touched, so
    the submit button stayed disabled.
    """

    @staticmethod
    def _empty_locator():
        loc = MagicMock()
        loc.all = AsyncMock(return_value=[])
        loc.count = AsyncMock(return_value=0)
        loc.first = MagicMock()
        return loc

    def _bot(self, profile_answers=None, resume_path=None):
        from naukri_agent.core.answers import AnswerEngine
        from naukri_agent.platforms.cutshort import CutshortChatbot

        if profile_answers is None:
            profile_answers = {
                "last working day": "30/04/2026",
                "end date of notice": "30/04/2026",
                "notice period": "0 days",
            }
        return CutshortChatbot(
            MagicMock(),
            AnswerEngine(kb=[], profile_answers=profile_answers, strict=True),
            max_questions=1,
            resume_path=resume_path,
        )

    async def _run(self, page, bot=None, safe_texts=None):
        from unittest.mock import patch

        from naukri_agent.platforms import cutshort as cs_mod

        bot = bot or self._bot()
        bot.page = page

        async def fake_safe_text(loc):
            sentinel = getattr(loc, "_safe_text", None)
            if sentinel is not None:
                return sentinel
            for target, text in (safe_texts or {}).items():
                if loc is target:
                    return text
            return ""

        with patch.object(cs_mod, "safe_text", new=AsyncMock(side_effect=fake_safe_text)), \
             patch.object(cs_mod, "human_pause", new=AsyncMock()), \
             patch.object(cs_mod, "first_visible", new=AsyncMock(return_value=None)):
            result = await bot.run()
        return bot, result

    def _form_page(self, selector_map):
        """Page where only the mapped form-scoped selectors return content."""
        form = MagicMock()
        form.count = AsyncMock(return_value=1)
        form.is_visible = AsyncMock(return_value=True)
        form.first = form
        form.locator = MagicMock(side_effect=lambda sel: selector_map.get(sel, self._empty_locator()))
        page = MagicMock()
        page.locator = MagicMock(side_effect=lambda sel: form if sel.startswith("form:has") else self._empty_locator())
        return page

    # ---- pure helpers ----
    def test_format_date_iso_for_native_fill(self):
        from naukri_agent.platforms.cutshort import _format_date_for_input

        self.assertEqual(_format_date_for_input("30/04/2026", iso=True, placeholder=""), "2026-04-30")
        # A non-value text must fail closed, never reach the input.
        self.assertIsNone(_format_date_for_input("0 days", iso=True, placeholder=""))
        self.assertIsNone(_format_date_for_input("", iso=True, placeholder=""))
        self.assertIsNone(_format_date_for_input("31/02/2026", iso=True, placeholder=""))

    def test_format_date_follows_placeholder(self):
        from naukri_agent.platforms.cutshort import _format_date_for_input

        self.assertEqual(_format_date_for_input("30/04/2026", iso=False, placeholder="dd-mm-yyyy"), "30-04-2026")
        self.assertEqual(_format_date_for_input("30/04/2026", iso=False, placeholder="dd/mm/yyyy"), "30/04/2026")
        # mm-first placeholders come first in US-rendered forms.
        self.assertEqual(_format_date_for_input("30/04/2026", iso=False, placeholder="mm-dd-yyyy"), "04-30-2026")
        self.assertEqual(_format_date_for_input("30/04/2026", iso=False, placeholder=""), "30-04-2026")
        # Two-digit years fold into the current millennium.
        self.assertEqual(_format_date_for_input("05/06/26", iso=True, placeholder=""), "2026-06-05")

    def test_is_date_input_hint(self):
        from naukri_agent.platforms.cutshort import _is_date_input_hint

        self.assertTrue(_is_date_input_hint("date", ""))
        self.assertTrue(_is_date_input_hint("DATE", ""))
        self.assertTrue(_is_date_input_hint("text", "dd-mm-yyyy"))
        self.assertTrue(_is_date_input_hint("text", "enter date as mm-dd-yyyy"))
        # Ordinary placeholders are not dates.
        self.assertFalse(_is_date_input_hint("text", "About you..."))
        self.assertFalse(_is_date_input_hint("", ""))
        self.assertFalse(_is_date_input_hint(None, None))

    def test_employment_status_pick(self):
        from naukri_agent.platforms.cutshort import _employment_status_pick

        self.assertEqual(_employment_status_pick(["Employed", "Not employed"]), "Not employed")
        self.assertEqual(_employment_status_pick(["Employed", "Unemployed"]), "Unemployed")
        self.assertEqual(_employment_status_pick(["Currently not working"]), "Currently not working")
        # Named negatives are never absolved as "unemployed".
        self.assertIsNone(_employment_status_pick(["Career break"]))
        self.assertIsNone(_employment_status_pick(["Fresher", "Student", "Notice period"]))
        self.assertIsNone(_employment_status_pick([]))
        self.assertIsNone(_employment_status_pick(None))

    # ---- mocked page: date fill (phase 1A0) ----
    def _date_page(self, d_type="date", d_ph=""):
        dinp = MagicMock()
        dinp.is_visible = AsyncMock(return_value=True)
        dinp.input_value = AsyncMock(return_value="")
        dinp.get_attribute = AsyncMock(side_effect=lambda name: {"type": d_type, "placeholder": d_ph}.get(name))
        dinp.scroll_into_view_if_needed = AsyncMock()
        dinp.fill = AsyncMock()
        dinp.dispatch_event = AsyncMock()

        label_loc = MagicMock()
        label_loc.count = AsyncMock(return_value=1)

        def _dinp_locator(sel):
            loc = MagicMock()
            loc.first = label_loc
            loc.count = AsyncMock(return_value=1)
            return loc if (sel.startswith("xpath=preceding::label") or sel.startswith("xpath=ancestor::li")) else self._empty_locator()

        dinp.locator = MagicMock(side_effect=_dinp_locator)

        page = self._form_page({"input[type='date'], input[placeholder]": self._filled_locator([dinp])})
        return page, dinp, label_loc

    @staticmethod
    def _filled_locator(items):
        loc = MagicMock()
        loc.all = AsyncMock(return_value=list(items))
        loc.count = AsyncMock(return_value=len(items))
        loc.first = items[0] if items else MagicMock()
        return loc

    @staticmethod
    def _radiogroup_locator(items):
        loc = MagicMock()
        loc.all = AsyncMock(return_value=list(items))
        loc.count = AsyncMock(return_value=len(items))
        loc.first = items[0] if items else MagicMock()
        return loc

    async def test_native_date_input_fills_iso(self):
        page, dinp, label_loc = self._date_page(d_type="date")
        bot, (ok, answered, err) = await self._run(
            page, safe_texts={label_loc: "What is your last working day?"},
        )
        dinp.fill.assert_called_once()
        self.assertEqual(dinp.fill.await_args.args[0], "2026-04-30")
        self.assertGreaterEqual(answered, 1)
        self.assertEqual(bot.unanswered, [])

    async def test_dated_text_input_fills_placeholder_format(self):
        page, dinp, label_loc = self._date_page(d_type="text", d_ph="dd-mm-yyyy")
        bot, _ = await self._run(page, safe_texts={label_loc: "What is your last working day?"})
        dinp.fill.assert_called_once()
        self.assertEqual(dinp.fill.await_args.args[0], "30-04-2026")
        self.assertEqual(bot.unanswered, [])

    async def test_date_without_config_queued_not_fabricated(self):
        # No LWD keys anywhere in the answers: must queue, never invent.
        page, dinp, label_loc = self._date_page(d_type="date")
        bot = self._bot(profile_answers={"notice period": "0 days"})
        bot.page = page
        bot, (ok, answered, err) = await self._run(page, bot=bot, safe_texts={label_loc: "What is your last working day?"})
        self.assertEqual((ok, answered, err), (False, 0, "Questionnaire has unresolved answers"))
        self.assertEqual(len(bot.unanswered), 1)
        self.assertEqual(bot.unanswered[0]["kind"], "date")

    async def test_dated_text_input_skipped_by_text_phase(self):
        # A dd-mm-yyyy text input claimed by 1A0 must never be typed over
        # by phase 1A ("0 days" regression).
        ta = MagicMock()
        ta.is_visible = AsyncMock(return_value=True)
        ta.input_value = AsyncMock(return_value="")
        ta.get_attribute = AsyncMock(side_effect=lambda name: {"type": "text", "placeholder": "dd-mm-yyyy"}.get(name))
        ta.fill = AsyncMock()
        ta.dispatch_event = AsyncMock()
        ta.scroll_into_view_if_needed = AsyncMock()
        ta.locator = MagicMock(side_effect=lambda sel: self._empty_locator())

        page = self._form_page({
            "textarea:not([name='message']), input[type='text']:not([name='message'])": self._filled_locator([ta]),
        })
        bot, (ok, answered, err) = await self._run(page)
        ta.fill.assert_not_called()
        self.assertEqual(bot.unanswered, [])

    # ---- mocked page: file upload (phase 1B4) ----
    def _file_page(self, label="Upload your resume", already_filled=False, count=1):
        files = []
        for _ in range(count):
            f = MagicMock()
            f.is_visible = AsyncMock(return_value=True)
            f.evaluate = AsyncMock(return_value=already_filled)
            f.get_attribute = AsyncMock(return_value=None)
            f.set_input_files = AsyncMock()
            f.scroll_into_view_if_needed = AsyncMock()
            li_anc = MagicMock()
            li_anc.count = AsyncMock(return_value=1)
            f.locator = MagicMock(side_effect=lambda sel: (
                MagicMock(first=li_anc, count=AsyncMock(return_value=1))
                if sel.startswith("xpath=ancestor::li")
                else self._empty_locator()
            ))
            files.append(f)
        page = self._form_page({"input[type='file']": self._filled_locator(files)})
        return page, files

    async def test_file_input_with_resume_uploads(self):
        import tempfile
        from pathlib import Path

        page, files = self._file_page()
        with tempfile.TemporaryDirectory() as td:
            resume = Path(td) / "resume_ai.pdf"
            resume.write_bytes(b"%PDF-1.4 test")
            bot, (ok, answered, err) = await self._run(page, bot=self._bot(resume_path=resume))
            files[0].set_input_files.assert_called_once_with(str(resume))
            self.assertGreaterEqual(answered, 1)
            self.assertEqual(bot.unanswered, [])

    async def test_file_input_without_resume_queues(self):
        page, files = self._file_page()
        bot = self._bot()  # resume_path=None → fail closed
        _li_text_loc = files[0].locator.side_effect("xpath=ancestor::li[1]").first
        bot, (ok, answered, err) = await self._run(
            page, bot=bot, safe_texts={_li_text_loc: "Upload your resume"},
        )
        files[0].set_input_files.assert_not_called()
        self.assertEqual((ok, answered, err), (False, 0, "Questionnaire has unresolved answers"))
        self.assertEqual(len(bot.unanswered), 1)
        self.assertEqual(bot.unanswered[0]["kind"], "file")

    async def test_already_filled_file_input_skipped(self):
        page, files = self._file_page(already_filled=True)
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as td:
            resume = Path(td) / "resume_ai.pdf"
            resume.write_bytes(b"%PDF-1.4 test")
            bot, _ = await self._run(page, bot=self._bot(resume_path=resume))
            files[0].set_input_files.assert_not_called()
            self.assertEqual(bot.unanswered, [])

    # ---- mocked page: radiogroup employment status (phase 1B2) ----
    def _radiogroup_page(self, labels=("Employed", "Not employed"), aria="Employment status", constant_fp=False):
        opts = []
        for text in labels:
            o = MagicMock()
            o.is_visible = AsyncMock(return_value=True)
            o.click = AsyncMock()
            # constant_fp simulates run-652: every fingerprint probe sees the
            # same DOM, so no click strategy can ever "verify" a selection.
            # Otherwise each probe returns a FRESH fingerprint (options are
            # stateful mocks whose DOM mutates on click), so selection
            # verifies on the first strategy.
            if constant_fp:
                o.evaluate = AsyncMock(return_value="same")
            else:
                o.evaluate = AsyncMock(side_effect=(f"fp{i}" for i in itertools.count(1)))
            o.scroll_into_view_if_needed = AsyncMock()
            # Sentinel the option's label for the patched safe_text.
            o._safe_text = text
            opts.append(o)

        rg = MagicMock()
        rg.is_visible = AsyncMock(return_value=True)
        rg.get_attribute = AsyncMock(return_value=aria)

        def _rg_locator(sel):
            if sel == "div[role='radio']":
                return self._radiogroup_locator(opts)
            return self._empty_locator()  # [aria-checked='true'], input:checked, li

        rg.locator = MagicMock(side_effect=_rg_locator)

        def _page_locator(sel):
            if sel.startswith("div[role='radiogroup']"):
                return self._radiogroup_locator([rg])
            if sel.startswith("form:has"):
                form = MagicMock()
                form.count = AsyncMock(return_value=0)
                form.first = form
                return form
            return self._empty_locator()

        page = MagicMock()
        page.locator = MagicMock(side_effect=_page_locator)
        return page, rg, opts

    async def test_employment_radiogroup_picks_unemployed_exact(self):
        page, rg, opts = self._radiogroup_page(("Employed", "Not employed"))
        bot, (ok, answered, _) = await self._run(page)
        # Exact match must win over the "employed"-in-"not employed"
        # substring trap: the WRONG chip was clicked in a naive fuzzy pass.
        opts[1].click.assert_called_once()
        opts[0].click.assert_not_called()
        # The correct click registers as an answered interaction.
        self.assertGreaterEqual(answered, 1)

    async def test_employment_radiogroup_id_marker_variant(self):
        page, rg, opts = self._radiogroup_page(("Employed", "Unemployed"))
        bot, _ = await self._run(page)
        opts[1].click.assert_called_once()
        opts[0].click.assert_not_called()

    async def test_employment_radiogroup_no_fits_queue(self):
        page, rg, opts = self._radiogroup_page(("Fresher", "Career break"))
        bot, _ = await self._run(page)
        opts[0].click.assert_not_called()
        opts[1].click.assert_not_called()
        self.assertEqual(len(bot.unanswered), 1)
        self.assertEqual(bot.unanswered[0]["kind"], "radio")

    async def test_already_checked_radiogroup_skipped(self):
        page, rg, opts = self._radiogroup_page(("Employed", "Not employed"))
        checked_loc = MagicMock()
        checked_loc.count = AsyncMock(return_value=1)
        rg.locator = MagicMock(side_effect=lambda sel: checked_loc if sel == "[aria-checked='true']" else MagicMock(
            all=AsyncMock(return_value=list(opts)),
            count=AsyncMock(return_value=len(opts)),
            first=opts[0],
        ) if sel == "div[role='radio']" else self._empty_locator())
        bot, _ = await self._run(page)
        opts[0].click.assert_not_called()
        opts[1].click.assert_not_called()
        self.assertEqual(bot.unanswered, [])

    # ---- run 644 regression: employment-status intent vs willingness ----

    def _emp_engine(self):
        from naukri_agent.core.answers import AnswerEngine

        return AnswerEngine(
            kb=[],
            profile_answers={
                "last working day": "30/04/2026",
                "end date of notice": "30/04/2026",
                "notice period": "0 days",
            },
            strict=True,
        )

    def test_employment_status_intent_not_working_currently_wins(self):
        """Run 644: the radiogroup label is an ancestor <li> whose option
        texts bleed in ("... On notice period Not resigned"). The bare
        "notice period" marker in _WILLINGNESS_INTENT used to hijack this
        question and the non-negative fallback picked "On notice period".
        Stage 1.55 must pick the truthful "Not working currently" bucket."""
        from naukri_agent.core.answers import _LWD_INTENT
        from naukri_agent.core.models import ScreeningQuestion

        label = "Employment status Not working currently On notice period Not resigned"
        # The LWD intent must NOT fire on the status label (else Stage 0
        # would stuff "30/04/2026" into a radio question path).
        self.assertIsNone(_LWD_INTENT.search(label.lower()))
        q = ScreeningQuestion(
            text=label,
            kind="radio",
            options=["Not working currently", "On notice period", "Not resigned"],
        )
        r = self._emp_engine().resolve(q)
        self.assertIsNotNone(r)
        self.assertEqual(r.value, "Not working currently")
        self.assertEqual(r.matched_pattern, "intent:employment_status")

    def test_lwd_intent_matches_when_will_notice_period_end(self):
        from naukri_agent.core.models import ScreeningQuestion

        q = ScreeningQuestion(text="When will your notice period end?", kind="text")
        r = self._emp_engine().resolve(q)
        self.assertIsNotNone(r)
        self.assertEqual(r.value, "30/04/2026")

    def test_date_answer_resolves_when_notice_label(self):
        # The conditional date reveal resolves through the widened probe
        # list (label itself -> "when will your notice period end" -> ...).
        bot = self._bot()
        self.assertEqual(
            bot._resolve_date_answer("When will your notice period end?"),
            "30/04/2026",
        )
        # A genuinely unrelated label fails closed.
        self.assertEqual(bot._resolve_date_answer("Preferred conference city?"), "")

    def test_serving_when_phrase_not_fitted_to_yes_no(self):
        """Run 644: a "when"-phrased serving question is a DATE request.

        Shoving "No" onto it (via _fit_to_options' raw-return path on
        option-less questions) was the leak vector; when-phrasings without
        "are you"/"do you"/"is your" are refused while plain status
        phrasings still resolve."""
        from naukri_agent.core.answers import AnswerEngine
        from naukri_agent.core.models import ScreeningQuestion

        eng = AnswerEngine(kb=[], profile_answers={"serving notice": "No"}, strict=True)

        when_q = ScreeningQuestion(
            text="When will your serving notice end?",
            kind="radio",
            options=["Yes", "No"],
        )
        self.assertIsNone(eng._resolve_notice_status(when_q.text, when_q))

        are_q = ScreeningQuestion(
            text="Are you serving your notice currently?",
            kind="radio",
            options=["Yes", "No"],
        )
        r = eng._resolve_notice_status(are_q.text, are_q)
        self.assertIsNotNone(r)
        self.assertEqual(r.value, "No")

    async def test_employment_radiogroup_644_label_picks_not_working(self):
        page, rg, opts = self._radiogroup_page(
            ("Not working currently", "On notice period", "Not resigned")
        )
        bot, (ok, answered, _) = await self._run(page)
        # Exact two-pass: the truthful chip is clicked, notice/resigned chips never.
        opts[0].click.assert_called_once()
        opts[1].click.assert_not_called()
        opts[2].click.assert_not_called()
        self.assertGreaterEqual(answered, 1)

    # ---- run 644 submit hardening: genuine submits only ----

    def _submit_page(self, required_items=()):
        """Page reaching the submit block with a clickable submit button;
        the mapped required-inputs locator (post-submit validity scan) is
        configurable."""
        btn = MagicMock()
        btn.scroll_into_view_if_needed = AsyncMock()
        btn.click = AsyncMock()
        btn.evaluate = AsyncMock()

        form = MagicMock()
        form.count = AsyncMock(return_value=1)
        form.is_visible = AsyncMock(return_value=True)
        form.first = form
        form.locator = MagicMock(side_effect=lambda sel: self._empty_locator())

        req_loc = self._filled_locator(list(required_items))

        def _page_loc(sel):
            if sel.startswith("form:has"):
                return form
            if sel.startswith("form input[required]"):
                return req_loc
            return self._empty_locator()

        page = MagicMock()
        page.locator = MagicMock(side_effect=_page_loc)
        page.evaluate = AsyncMock(return_value=None)
        return page, btn

    async def _run_submit(self, page, btn, bot=None, receipt=False, confirm_btn=None):
        from unittest.mock import patch

        from naukri_agent.platforms import cutshort as cs_mod

        bot = bot or self._bot()
        bot.page = page

        async def fake_first_visible(_page, selectors, timeout_ms=2000):
            if any("Questionnaire submitted!" in str(s) for s in selectors):
                final_btn = confirm_btn if confirm_btn is not None else btn
                return object() if receipt and final_btn.click.await_count else None
            if any("Responses cannot be changed" in s for s in selectors):
                return object() if confirm_btn is not None and btn.click.await_count else None
            if selectors == ["button:text-is('Yes')"]:
                self.assertIs(_page, page.locator("form:has(fieldset)").first)
                return confirm_btn
            # Only the submit-button candidate lists (they contain a
            # Submit selector); success-text waits return None, matching
            # a page that never confirms.
            if any("submit" in str(s).lower() or "'Submit'" in str(s) for s in selectors):
                if all(str(s).startswith("form:") for s in selectors):
                    # Form-gone landing probe: questionnaire has navigated
                    # away, nothing matches.
                    return None
                return btn
            return None

        with patch.object(cs_mod, "safe_text", new=AsyncMock(return_value="")), \
             patch.object(cs_mod, "human_pause", new=AsyncMock()), \
             patch.object(cs_mod, "first_visible", new=AsyncMock(side_effect=fake_first_visible)):
            return await bot.run()

    async def test_submit_accepts_exact_form_confirmation_before_receipt(self):
        page, btn = self._submit_page()
        confirm_btn = MagicMock()
        confirm_btn.click = AsyncMock()

        ok, _, error = await self._run_submit(page, btn, receipt=True, confirm_btn=confirm_btn)

        self.assertTrue(ok, error)
        btn.click.assert_awaited_once()
        confirm_btn.click.assert_awaited_once()

    async def test_invalid_questionnaire_does_not_click_submit(self):
        page, btn = self._submit_page()
        btn.evaluate.return_value = False
        ok, _, error = await self._run_submit(page, btn)
        self.assertFalse(ok)
        self.assertIn("invalid", error)
        btn.click.assert_not_awaited()

    async def test_disappearing_submit_button_does_not_confirm(self):
        page, btn = self._submit_page()
        btn.count = AsyncMock(return_value=0)
        btn.is_visible = AsyncMock(return_value=False)
        ok, _, error = await self._run_submit(page, btn)
        self.assertFalse(ok)
        self.assertIn("submit unconfirmed", error)
        btn.click.assert_awaited_once()

    async def test_selected_questionnaire_option_is_not_clicked_again(self):
        bot = self._bot()
        option = MagicMock()
        option.evaluate = AsyncMock(return_value="selected:<div>Verified option</div>")
        option.click = AsyncMock()

        self.assertTrue(await bot._click_option_verified(option))
        option.click.assert_not_awaited()

    async def test_submit_blocked_when_required_inputs_still_empty(self):
        empty_inp = MagicMock()
        empty_inp.is_visible = AsyncMock(return_value=True)
        empty_inp.input_value = AsyncMock(return_value="")
        page, btn = self._submit_page(required_items=[empty_inp])

        ok, answered, err = await self._run_submit(page, btn)
        self.assertFalse(ok)
        self.assertIn("required input(s) still empty before submit", err)
        btn.click.assert_not_awaited()

    async def test_disappearing_form_without_receipt_is_unconfirmed(self):
        page, btn = self._submit_page(required_items=[])

        ok, answered, err = await self._run_submit(page, btn)
        self.assertFalse(ok)
        self.assertEqual(answered, 0)
        self.assertIn("submit unconfirmed", err)
        btn.click.assert_awaited_once()
        page.evaluate.assert_not_awaited()

    async def test_new_questionnaire_receipt_confirms_one_click(self):
        page, btn = self._submit_page(required_items=[])
        ok, answered, err = await self._run_submit(page, btn, receipt=True)
        self.assertTrue(ok)
        self.assertEqual(answered, 0)
        self.assertEqual(err, "")
        btn.click.assert_awaited_once()

    def test_chip_matching_does_not_invert_or_substring_match_answers(self):
        bot = self._bot()
        self.assertFalse(bot._match_chip("Not employed", "Employed"))
        self.assertFalse(bot._match_chip("10 years", "1"))
        self.assertFalse(bot._match_chip("Noida", "No"))
        self.assertTrue(bot._match_chip("Yes, this works", "Yes"))
        self.assertTrue(bot._match_chip("I am not in this location but can relocate", "I am not in this location but can relocate"))
        self.assertTrue(bot._match_chip("Served notice, available immediately", "Served notice, available immediately"))

    async def test_submit_fail_closed_when_questionnaire_still_visible(self):
        # Run-644 ground truth: click "succeeded", answered=3, but the
        # questionnaire form remained on screen and no confirmation
        # marker appeared — the POST never landed. Must fail closed.
        empty_inputs = []
        page, btn = self._submit_page(required_items=empty_inputs)
        bot = self._bot()
        bot.page = page

        from unittest.mock import patch

        from naukri_agent.platforms import cutshort as cs_mod

        async def fake_first_visible(_page, selectors, timeout_ms=2000):
            sel_list = [str(s) for s in selectors]
            # Success-text markers: never appears.
            if any("Questionnaire submitted!" in s for s in sel_list):
                return None
            # Form-gone probe: form is STILL visible (false-positive case).
            if all(s.startswith("form:") for s in sel_list):
                return MagicMock()
            # Submit button lookups: present and clickable.
            if any("submit" in s.lower() or "'Submit'" in s for s in sel_list):
                return btn
            return None

        with patch.object(cs_mod, "safe_text", new=AsyncMock(return_value="")), \
             patch.object(cs_mod, "human_pause", new=AsyncMock()), \
             patch.object(cs_mod, "first_visible", new=AsyncMock(side_effect=fake_first_visible)):
            ok, _answered, err = await bot.run()

        self.assertFalse(ok)
        self.assertIn("submit unconfirmed", err)

    # ---- run-652: verified chip clicks (fail closed) ----
    def _fieldset_chip_page(self, labels=("0-15 days", "15+ days"), constant_fp=False, eval_side_effect=None):
        """Fieldset questionnaire page like the Avive Voila bubble (run-652):
        plain div[tabindex='0'] chips with no role/aria attributes."""
        opts = []
        for text in labels:
            o = MagicMock()
            o.is_visible = AsyncMock(return_value=True)
            o.click = AsyncMock()
            if eval_side_effect is not None:
                o.evaluate = AsyncMock(side_effect=eval_side_effect)
            elif constant_fp:
                # run-652 simulation: every fingerprint probe sees the same
                # DOM, so no click strategy can ever verify a selection.
                o.evaluate = AsyncMock(return_value="same")
            else:
                # Fresh fingerprint per probe → selection verifies on
                # strategy 1 (a stateful mock whose DOM flips on click).
                o.evaluate = AsyncMock(side_effect=(f"fp{i}" for i in itertools.count(1)))
            o.scroll_into_view_if_needed = AsyncMock()
            o._safe_text = text
            opts.append(o)

        fs = MagicMock()
        fs.is_visible = AsyncMock(return_value=True)
        legend_item = MagicMock()
        legend_item.count = AsyncMock(return_value=1)
        legend_item._safe_text = "Notice period?"

        def _fs_locator(sel):
            if sel == "legend":
                loc = MagicMock()
                loc.first = legend_item
                loc.count = AsyncMock(return_value=1)
                return loc
            if sel == "div[tabindex='0']":
                return self._filled_locator(opts)
            return self._empty_locator()

        fs.locator = MagicMock(side_effect=_fs_locator)

        form = MagicMock()
        form.count = AsyncMock(return_value=1)
        form.is_visible = AsyncMock(return_value=True)
        form.first = form
        form.locator = MagicMock(side_effect=lambda sel: self._empty_locator())

        def _page_loc(sel):
            if sel.startswith("form:has"):
                return form
            if sel == "fieldset":
                return self._filled_locator([fs])
            return self._empty_locator()

        page = MagicMock()
        page.locator = MagicMock(side_effect=_page_loc)
        page.keyboard.press = AsyncMock()
        return page, opts

    async def test_chip_click_unverifiable_fails_closed(self):
        from types import SimpleNamespace

        page, opts = self._fieldset_chip_page(constant_fp=True)
        bot = self._bot()
        # Notice period resolves to "0-15 days" for this questionnaire.
        bot.answers = SimpleNamespace(resolve=lambda q: SimpleNamespace(value="0-15 days"))

        _, (ok, answered, _) = await self._run(page, bot=bot)

        # The matching chip was clicked, but the DOM never flipped: the
        # selection must NOT count as answered (run-652 phantom answers).
        self.assertEqual(answered, 0)
        opts[0].click.assert_called_once()
        opts[1].click.assert_not_called()
        self.assertEqual(len(bot.unanswered), 1)
        self.assertEqual(bot.unanswered[0]["text"], "Notice period?")
        self.assertEqual(bot.unanswered[0]["kind"], "radio")
        self.assertEqual(bot.unanswered[0]["options"], ["0-15 days", "15+ days"])

    async def test_chip_click_js_strategy_recovery(self):
        from types import SimpleNamespace

        page, opts = self._fieldset_chip_page(
            eval_side_effect=["A", "constant_before_js", "after_js_dispatch", "flipped_after_js"]
        )
        bot = self._bot()
        bot.answers = SimpleNamespace(resolve=lambda q: SimpleNamespace(value="0-15 days"))

        _, (ok, answered, _) = await self._run(page, bot=bot)

        # Pointer click left the DOM unchanged; the synthetic mouse-event
        # dispatch flipped it — must be verified and counted.
        self.assertEqual(answered, 1)
        self.assertEqual(len(bot.unanswered), 0)

    async def test_chip_click_pointer_verified(self):
        from types import SimpleNamespace

        page, opts = self._fieldset_chip_page()
        bot = self._bot()
        bot.answers = SimpleNamespace(resolve=lambda q: SimpleNamespace(value="0-15 days"))

        _, (ok, answered, _) = await self._run(page, bot=bot)

        # Fresh fingerprint mocks differ on every probe → the pointer click
        # verifies immediately (strategy 1), answered exactly once.
        self.assertEqual(answered, 1)
        opts[0].click.assert_called_once()
        self.assertEqual(len(bot.unanswered), 0)

    async def test_radiogroup_unverified_click_fails_closed(self):
        page, rg, opts = self._radiogroup_page(("Employed", "Not employed"), constant_fp=True)
        bot = self._bot()
        _, (ok, answered, _) = await self._run(page, bot=bot)

        # run-652: exact-match chip clicked once but never verified —
        # fail closed: no answered increment, queue the group for review.
        self.assertEqual(answered, 0)
        opts[1].click.assert_called_once()
        opts[0].click.assert_not_called()
        self.assertEqual(len(bot.unanswered), 1)
        self.assertEqual(bot.unanswered[0]["kind"], "radio")


class TestCutshortFalseWallAndFilterBadge(unittest.IsolatedAsyncioTestCase):
    """Runs 640/641 regressions.

    1) Cutshort embeds ambient Turnstile artifacts on EVERY authenticated
       page — a challenges.cloudflare.com/turnstile/v0/api.js script loader
       plus a hidden ``cf-turnstile-response`` input with zero iframes,
       verified identical on healthy dashboards. The old marker-sniffing
       ``_cloudflare_wall(blocked=True)`` therefore labeled every failed
       apply as a CF wall, pausing the platform and truncating the queue on
       a perfectly healthy page (run 641: 17s after a successful chatbot
       submit).
    2) The skills filter logged the *intended* chip count (18) while the
       filter badge ground truth showed 14 registered — 4 chips silently
       failed. The badge is now the honest counter.
    """

    AMBIENT_HTML = (
        "<html><head><title>Cutshort: Making Top Professionals More Successful.</title></head>"
        "<body><script src='https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit'></script>"
        "<input type='hidden' name='cf-turnstile-response' id='cf-chl-widget-hsgqi_response' value=''>"
        "</body></html>"
    )

    def _platform(self, html=None, url="https://cutshort.io/profile/all-jobs"):
        from unittest.mock import AsyncMock, MagicMock

        from naukri_agent.platforms.cutshort import CutshortPlatform

        page = MagicMock()
        page.content = AsyncMock(return_value=html if html is not None else self.AMBIENT_HTML)
        page.url = url
        plat = object.__new__(CutshortPlatform)
        plat.page = page
        return plat

    # ---- _cloudflare_wall: ambient artifacts are NOT a wall ----
    async def test_ambient_artifacts_not_a_wall(self):
        from unittest.mock import AsyncMock, patch

        from naukri_agent.platforms import cutshort as cs_mod

        plat = self._platform()
        with patch.object(cs_mod, "first_visible", new=AsyncMock(return_value=None)):
            # blocked=True is now advisory only; ambient markers never imply a wall
            self.assertFalse(await plat._cloudflare_wall(blocked=True))
            self.assertFalse(await plat._cloudflare_wall())

    async def test_clean_page_not_a_wall(self):
        from unittest.mock import AsyncMock, patch

        from naukri_agent.platforms import cutshort as cs_mod

        plat = self._platform("<html><head><title>Jobs</title></head><body>feed</body></html>")
        with patch.object(cs_mod, "first_visible", new=AsyncMock(return_value=None)):
            self.assertFalse(await plat._cloudflare_wall(blocked=True))

    async def test_visible_turnstile_iframe_is_wall(self):
        from unittest.mock import AsyncMock, patch

        from naukri_agent.platforms import cutshort as cs_mod

        plat = self._platform()
        with patch.object(cs_mod, "first_visible", new=AsyncMock(return_value=object())):
            self.assertTrue(await plat._cloudflare_wall())
            self.assertTrue(await plat._cloudflare_wall(blocked=True))

    async def test_interstitial_copy_is_wall(self):
        from unittest.mock import AsyncMock, patch

        from naukri_agent.platforms import cutshort as cs_mod

        html = self.AMBIENT_HTML.replace("</head>", "</head><body>Verifying you are human</body>")
        plat = self._platform(html)
        with patch.object(cs_mod, "first_visible", new=AsyncMock(return_value=None)):
            self.assertTrue(await plat._cloudflare_wall())

    async def test_interstitial_title_is_wall(self):
        from unittest.mock import AsyncMock, patch

        from naukri_agent.platforms import cutshort as cs_mod

        html = self.AMBIENT_HTML.replace(
            "Cutshort: Making Top Professionals More Successful.", "Just a moment..."
        )
        plat = self._platform(html)
        with patch.object(cs_mod, "first_visible", new=AsyncMock(return_value=None)):
            self.assertTrue(await plat._cloudflare_wall())

    async def test_challenge_platform_url_is_wall(self):
        from unittest.mock import AsyncMock, patch

        from naukri_agent.platforms import cutshort as cs_mod

        plat = self._platform(
            url="https://cutshort.io/cdn-cgi/challenge-platform/h/g/orchestrate/managed/test"
        )
        with patch.object(cs_mod, "first_visible", new=AsyncMock(return_value=None)):
            self.assertTrue(await plat._cloudflare_wall())

    # ---- _skills_filter_badge: honest chip counter ----
    def _badge_platform(self, present, span_text="14"):
        from unittest.mock import AsyncMock, MagicMock

        from naukri_agent.platforms.cutshort import CutshortPlatform

        count_loc = MagicMock()
        count_loc.count = AsyncMock(return_value=1 if present else 0)
        if present:
            count_loc.first = MagicMock()
        page = MagicMock()
        page.locator = MagicMock(return_value=count_loc)
        plat = object.__new__(CutshortPlatform)
        plat.page = page
        return plat

    async def test_badge_counts_registered_chips(self):
        from unittest.mock import AsyncMock, patch

        from naukri_agent.platforms import cutshort as cs_mod

        plat = self._badge_platform(present=True)
        with patch.object(cs_mod, "safe_text", new=AsyncMock(return_value="14")):
            self.assertEqual(await plat._skills_filter_badge(), 14)

    async def test_badge_absent_is_zero(self):
        plat = self._badge_platform(present=False)
        self.assertEqual(await plat._skills_filter_badge(), 0)

    async def test_badge_non_numeric_is_zero(self):
        from unittest.mock import AsyncMock, patch

        from naukri_agent.platforms import cutshort as cs_mod

        plat = self._badge_platform(present=True)
        with patch.object(cs_mod, "safe_text", new=AsyncMock(return_value="n/a")):
            self.assertEqual(await plat._skills_filter_badge(), 0)


class TestCutshortPitchApplication(unittest.IsolatedAsyncioTestCase):
    async def test_pitch_sends_once_and_confirms_without_reopening_listing(self):
        from types import SimpleNamespace
        from unittest.mock import call, patch

        from naukri_agent.core.answers import AnswerEngine
        from naukri_agent.core.models import ApplicationStatus
        from naukri_agent.core.run_policy import RunPolicy
        from naukri_agent.platforms import cutshort as cs_mod
        from naukri_agent.platforms.cutshort import CutshortPlatform

        job = Job(
            job_id="cutshort-test123",
            title="AI Engineer",
            company="Acme",
            url="https://cutshort.io/job/test123",
            description="Work with LLMs, RAG and AI agents in production.",
        )

        def _button():
            m = MagicMock()
            m.scroll_into_view_if_needed = AsyncMock()
            m.click = AsyncMock()
            m.evaluate = AsyncMock()
            return m

        target_btn = _button()
        send_btn = _button()
        modal = MagicMock()
        modal.get_by_text.return_value.locator.return_value.first.is_visible = AsyncMock(return_value=True)
        modal.is_visible = AsyncMock(return_value=False)
        textarea = MagicMock()
        textarea.scroll_into_view_if_needed = AsyncMock()
        textarea.click = AsyncMock()
        textarea.fill = AsyncMock()
        textarea.dispatch_event = AsyncMock()
        textarea.is_visible = AsyncMock(return_value=False)
        textarea.locator = MagicMock(
            side_effect=lambda *a, **k: TestCutshortDateFileRadiogroupFills._empty_locator()
        )

        returned = {
            (2, "button:text-is('Apply to this job')"): target_btn,
            (10, "#modal__content"): modal,
            (5, "textarea[name='message']"): textarea,
            (1, "button:text-is('Send')"): send_btn,
        }

        async def fake_first_visible(_scope, selectors, timeout_ms=2000):
            return returned.get((len(selectors), selectors[0]))

        page = MagicMock()
        page.url = "https://cutshort.io/job/test123"
        page.content = AsyncMock(return_value="<html/>")
        page.goto = AsyncMock()
        page.keyboard.press = AsyncMock()
        page.evaluate = AsyncMock(return_value=None)

        thread_url = "https://cutshort.io/profile/conversations/candidate?thread=thread1"

        plat = object.__new__(CutshortPlatform)
        plat.page = page
        plat.account_key = "primary"
        plat.policy = RunPolicy(dry_run=False, side_effects_enabled=True)
        plat.answers = AnswerEngine(
            kb=[],
            profile_answers={
                "last working day": "30/04/2026",
                "end date of notice": "30/04/2026",
                "notice period": "0 days",
            },
            strict=True,
        )
        plat.artifacts = SimpleNamespace(dir=MagicMock())
        plat.config = None  # pitch flow short-circuits legacy config usage
        plat._cloudflare_wall = AsyncMock(return_value=False)

        plat._capture_job_conversation = AsyncMock(side_effect=[None, None, thread_url])
        plat._verify_job_conversation = AsyncMock(return_value=True)

        fake_cfg = SimpleNamespace(
            load=lambda: SimpleNamespace(
                applicant_name="Mahesh Chitakoti",
                applicant_github="https://github.com/x",
                applicant_linkedin="https://linkedin.com/in/x",
            )
        )
        fake_who = SimpleNamespace(
            name="Mahesh Chitakoti",
            experience_label="4 years",
            notice_label="immediate",
        )

        with patch.object(cs_mod, "first_visible", new=fake_first_visible), \
             patch.object(cs_mod, "safe_text", new=AsyncMock(return_value="")), \
             patch.object(cs_mod, "human_pause", new=AsyncMock()), \
             patch.object(cs_mod, "CutshortChatbot") as chatbot, \
             patch.object(cs_mod, "_track_resume_for", return_value=(Path("AI_Engineer.pdf"), "AI / Python Engineer")), \
             patch.object(cs_mod, "AgentConfig", new=fake_cfg), \
             patch("naukri_agent.core.gemini_writer.applicant_snapshot",
                   new=MagicMock(return_value=fake_who)):
            outcome = await plat.apply_to_job(job, profile_name="Engineer")

        chatbot.assert_not_called()
        textarea.fill.assert_awaited_once()
        send_btn.click.assert_awaited_once()
        send_btn.evaluate.assert_not_awaited()
        plat._verify_job_conversation.assert_awaited_once_with(thread_url, job.url)
        self.assertEqual(outcome.status, ApplicationStatus.APPLIED)
        self.assertEqual(outcome.questions_answered, 0)
        self.assertFalse(outcome.unanswered_questions)
        self.assertEqual(outcome.confirmation_type, "dom_marker")
        self.assertEqual(page.goto.await_args_list, [
            call(job.url, wait_until="domcontentloaded"),
            call("https://cutshort.io/profile/all-jobs", wait_until="domcontentloaded"),
        ])

    async def test_verify_data_wizard_advances_to_pitch_modal(self):
        """Cutshort's two-step 'Please verify your data before applying' modal
        selects 'Not working currently', checks declaration, clicks 'Save and continue'
        / 'Apply without completing profile', and returns the real pitch modal."""
        from unittest.mock import patch
        from naukri_agent.platforms import cutshort as cs_mod
        from naukri_agent.platforms.cutshort import CutshortPlatform

        plat = object.__new__(CutshortPlatform)
        plat.page = MagicMock()

        emp = MagicMock(click=AsyncMock())
        decl = MagicMock(click=AsyncMock())
        save_btn = MagicMock(scroll_into_view_if_needed=AsyncMock(), click=AsyncMock())
        skip_btn = MagicMock(click=AsyncMock())
        pitch_modal = MagicMock()

        side_effects = [
            emp, decl, None, save_btn, pitch_modal,   # Step 1: Save and continue
            None, None, skip_btn, pitch_modal,        # Step 2: Apply without completing profile
        ]
        safe_texts = [
            "Please verify your data before applying Looking for Full time Apply without completing profile Save and continue",
            "You are applying for AI Engineer at Acme",
        ]

        with (
            patch.object(cs_mod, "first_visible", new=AsyncMock(side_effect=side_effects)),
            patch.object(cs_mod, "safe_text", new=AsyncMock(side_effect=safe_texts)),
            patch.object(cs_mod, "human_pause", new=AsyncMock()),
        ):
            out_modal, out_text = await plat._advance_verify_data_modal(
                MagicMock(),
                "Please verify your data before applying Not working currently I hereby declare Save and continue",
            )

        self.assertIs(out_modal, pitch_modal)
        self.assertIn("You are applying for AI Engineer at Acme", out_text)
        emp.click.assert_awaited_once()
        decl.click.assert_awaited_once()
        save_btn.click.assert_awaited_once()
        skip_btn.click.assert_awaited_once()


class TestWalkinDetection(unittest.IsolatedAsyncioTestCase):
    """Run 498: a walk-in page recorded FAILED (no apply machinery found).
    Walk-ins must classify as clean SKIPPED under skip_walkin policy."""

    def _engine(self, title, body):
        from unittest.mock import AsyncMock, MagicMock

        from naukri_agent.core.run_policy import RunPolicy
        from naukri_agent.naukri.apply import ApplyEngine

        node = MagicMock()
        node.inner_text = AsyncMock(return_value=body)
        loc = MagicMock()
        loc.first = node
        page = MagicMock()
        page.title = AsyncMock(return_value=title)
        page.locator = MagicMock(return_value=loc)
        return ApplyEngine(page, MagicMock(), MagicMock(),
                           policy=RunPolicy(dry_run=True, side_effects_enabled=False))

    async def test_walkin_title_detected(self):
        engine = self._engine("Walk-in || Urgent Hiring | Azure Data Engineer", "")
        self.assertTrue(await engine._is_walkin_page())

    async def test_walkin_body_with_venue_detected(self):
        engine = self._engine(
            "Azure Data Engineer",
            "Walk in interview on Saturday. Venue: Whitefield office. Bring along resume.",
        )
        self.assertTrue(await engine._is_walkin_page())

    async def test_prose_mention_not_walkin(self):
        engine = self._engine(
            "Software Engineer",
            "You should be willing to walk in with new ideas every day. Remote role.",
        )
        self.assertFalse(await engine._is_walkin_page())

    async def test_plain_page_not_walkin(self):
        engine = self._engine("Software Engineer", "Apply now for this great role.")
        self.assertFalse(await engine._is_walkin_page())


class TestExpiredPostingDetection(unittest.IsolatedAsyncioTestCase):
    """Runs 612-619: the same ~6 expired Naukri listings rendered NO apply
    machinery and failed "Apply button not resolvable within SLA" every run,
    riding the 3-strike backoff forever. Expired pages must classify as
    `stale` so they skip cleanly (ALREADY_APPLIED status -> 90-day dedupe)
    instead of burning attempts per run."""

    def _engine(self, body):
        from unittest.mock import AsyncMock, MagicMock

        from naukri_agent.core.run_policy import RunPolicy
        from naukri_agent.naukri.apply import ApplyEngine

        page = MagicMock()
        page.inner_text = AsyncMock(return_value=body)
        page.title = AsyncMock(return_value="Backend Engineer")
        return ApplyEngine(page, MagicMock(), MagicMock(),
                           policy=RunPolicy(dry_run=True, side_effects_enabled=False))

    async def test_expired_banner_detected(self):
        engine = self._engine(
            "Acme Corp  Bengaluru\nThis job has expired on 21 Sep 2026.\nJob description follows..."
        )
        self.assertTrue(await engine._is_expired_posting())

    async def test_no_longer_accepting_detected(self):
        engine = self._engine(
            "Acme Corp\nWe are no longer accepting applications for this position."
        )
        self.assertTrue(await engine._is_expired_posting())

    async def test_live_page_not_expired(self):
        engine = self._engine(
            "Backend Engineer\nApply now. Great role with modern stack and remote option."
        )
        self.assertFalse(await engine._is_expired_posting())

    async def test_expiry_prose_in_jd_body_ignored(self):
        """Banner-only scan: expiry talk past the top slice (i.e. inside the
        JD body where a recruiter pasted boilerplate) must NOT kill a live
        page with a working apply button."""
        filler = "Responsibilities include building APIs and shipping features. " * 200
        engine = self._engine(
            "Backend Engineer\n" + filler + "this job has expired"
        )
        self.assertFalse(await engine._is_expired_posting())

    async def test_state_reports_stale(self):
        from unittest.mock import AsyncMock, patch

        import naukri_agent.naukri.apply as apply_mod

        engine = self._engine("This job has expired on 21 Sep 2026.")
        with patch.object(apply_mod, "first_visible", new=AsyncMock(return_value=None)), \
             patch.object(apply_mod.ApplyEngine, "_is_walkin_page",
                          new=AsyncMock(return_value=False)):
            self.assertEqual(await engine._state(), "stale")


class TestSearchListingRedirect(unittest.IsolatedAsyncioTestCase):
    """Run 655: a Naukri `job-listings-{id}` job whose posting is expired or
    deleted redirects to a city search-listing page
    (`...-jobs-in-hyderabad-secunderabad?expJD=true`) with only nav-bar
    buttons rendered (`Jobs\\n2`, `Companies`, ...), so classification fell
    through to "unknown" and the job FAILED after burning its SLA probes.
    Such redirects must classify `stale` (clean ALREADY_APPLIED skip that
    enters the 90-day dedupe) while every other URL shape keeps its current
    behaviour."""

    def _engine(self, url, body="Backend Engineer. Apply now, modern stack."):
        from unittest.mock import AsyncMock, MagicMock

        from naukri_agent.core.run_policy import RunPolicy
        from naukri_agent.naukri.apply import ApplyEngine

        page = MagicMock()
        page.inner_text = AsyncMock(return_value=body)
        page.title = AsyncMock(return_value="Backend Engineer")
        page.url = url
        return ApplyEngine(page, MagicMock(), MagicMock(),
                           policy=RunPolicy(dry_run=True, side_effects_enabled=False))

    async def test_listing_redirect_classifies_stale(self):
        from unittest.mock import AsyncMock, patch

        import naukri_agent.naukri.apply as apply_mod

        engine = self._engine(
            "https://www.naukri.com/ai-engineer-jobs-in-hyderabad-secunderabad?expJD=true",
        )
        with patch.object(apply_mod, "first_visible", new=AsyncMock(return_value=None)), \
             patch.object(apply_mod.ApplyEngine, "_is_walkin_page",
                          new=AsyncMock(return_value=False)):
            self.assertEqual(await engine._state(), "stale")

    async def test_real_jd_urls_never_match_listing_shape(self):
        for url in (
            "https://www.naukri.com/job-listings-281026923657",
            "https://www.naukri.com/job-details-12345",
            "https://www.naukri.com/job-listings-281026923657?expJD=true",
        ):
            with self.subTest(url=url):
                self.assertFalse(self._engine(url)._search_listing_redirect())

    async def test_unknown_url_shape_unchanged(self):
        """Only proven listing shapes may claim `stale`: an unclassifiable URL
        falls through to "unknown" (fail under SLA) exactly as before."""
        from unittest.mock import AsyncMock, patch

        import naukri_agent.naukri.apply as apply_mod

        engine = self._engine("https://www.naukri.com/some-unmapped-page")
        self.assertFalse(engine._search_listing_redirect())
        with patch.object(apply_mod, "first_visible", new=AsyncMock(return_value=None)), \
             patch.object(apply_mod.ApplyEngine, "_is_walkin_page",
                          new=AsyncMock(return_value=False)):
            self.assertEqual(await engine._state(), "unknown")

    async def test_empty_or_non_string_url_safe(self):
        engine = self._engine("")
        self.assertFalse(engine._search_listing_redirect())


class TestLoginSlaSelection(unittest.TestCase):
    """Run 655: LinkedIn's headed manual-login path waits up to 120s for a
    human, but the orchestrator's flat 90s login SLA aborted it first —
    "authentication was not confirmed — skipping platform". LinkedIn gets a
    per-platform 150s ceiling; all other platforms keep the 90s default
    (fail-closed bounded budget preserved)."""

    def test_linkedin_gets_150s(self):
        from naukri_agent.core.orchestrator import login_sla_for

        self.assertEqual(login_sla_for("linkedin"), 150.0)

    def test_other_platforms_keep_90s(self):
        from naukri_agent.core.orchestrator import login_sla_for

        for name in ("naukri", "cutshort", "instahyre", "wellfound", "hiringcafe"):
            with self.subTest(platform=name):
                self.assertEqual(login_sla_for(name), 90.0)

    def test_unknown_platform_falls_back_to_default(self):
        from naukri_agent.core.orchestrator import _DEFAULT_LOGIN_SLA_S, login_sla_for

        self.assertEqual(login_sla_for("nonexistent-platform"),
                         _DEFAULT_LOGIN_SLA_S)


class TestExperienceGates(unittest.TestCase):
    def _engine(self, profile_name="AI / Python Engineer", years=2.5):
        from naukri_agent.core.ranking import CandidateProfile

        cfg = AgentConfig.load()
        prof = next(p for p in cfg.profiles if profile_name in p.name)
        cand = CandidateProfile(
            title_keywords=[], core_skills=[], secondary_skills=[],
            target_experience_years=years,
        )
        return FilterEngine(prof.filters_for("recommended"), candidate=cand)

    def _job(self, title, company="C", min_exp=None, max_exp=None):
        return Job(
            job_id=f"t-{title[:10]}", title=title, company=company,
            location="Bengaluru", url="http://t", platform="naukri",
            min_experience=min_exp, max_experience=max_exp,
        )

    def test_fresher_only_band_now_eligible(self):
        """0-0 fresher requisitions are no longer hard-rejected (Oct 28 2026
        user decision): the candidate is fine applying to fresher/fresher-adjacent
        bands, so the experience gate must not cut 0-0 bands for >=2y tenure.
        The gate itself was removed; only the senior band ceiling remains."""
        engine = self._engine()
        d = engine.evaluate_card(self._job("AI Engineer", min_exp=0.0, max_exp=0.0))
        self.assertTrue(d.passed, f"wrongly rejected: {d.detail}")
        self.assertIsNone(d.reason)

    def test_narrow_bands_stay_eligible(self):
        """0-0/0-1/0-2 bands stay eligible — fresher bands are open."""
        engine = self._engine()
        self.assertTrue(engine.evaluate_card(self._job("AI Engineer", min_exp=0.0, max_exp=0.0)).passed)
        self.assertTrue(engine.evaluate_card(self._job("AI Engineer", min_exp=0.0, max_exp=1.0)).passed)
        self.assertTrue(engine.evaluate_card(self._job("AI Engineer", min_exp=0.0, max_exp=2.0)).passed)

    def test_senior_band_ceiling_still_enforced(self):
        """Removing the fresher-only cut must not open the senior ceiling:
        bands above the configured startup ceiling are still hard-rejected."""
        engine = self._engine()
        d = engine.evaluate_card(self._job("AI Engineer", min_exp=0.0, max_exp=12.0))
        self.assertFalse(d.passed)
        self.assertEqual(d.reason.value, "filter_experience")

    def test_bare_net_blocked_tech_adjacent(self):
        """'TypeScript NET' is .NET (run 391 Neu Edge miss)."""
        engine = self._engine("Full Stack / Web Developer", years=3.0)
        d = engine.evaluate_card(self._job("Full Stack Engineer React Angular TypeScript NET"))
        self.assertFalse(d.passed)

    def test_net_company_not_blocked(self):
        """A company literally named 'Net Solutions' must not trip the
        dotnet company gate — the NET rule is tech-adjacent only."""
        engine = self._engine("Full Stack / Web Developer", years=3.0)
        d = engine.evaluate_card(self._job("Software Engineer", company="Net Solutions"))
        self.assertTrue(d.passed, f"wrongly blocked: {d.detail}")

    def test_impute_seniority(self):
        """Missing exp fills from title markers for every platform (run 424:
        SDE-4/Sr Lead applied with no stated range)."""
        from naukri_agent.core.filters import impute_seniority

        j = self._job("SDE 4 - Backend")
        self.assertTrue(impute_seniority(j))
        self.assertEqual((j.min_experience, j.max_experience), (5.0, 10.0))
        self.assertTrue(j.experience_imputed)


class TestProfileShadowing(unittest.TestCase):
    """Config promises profile answers win over global ones. Without
    shadowing, longer global phrasings outscored corrected profile entries
    (AI profile answered '2 years machine learning' with 0 ML background)."""

    def _engine(self, profile_name):
        from naukri_agent.core.answers import AnswerEngine

        cfg = AgentConfig.load()
        prof = next(p for p in cfg.profiles if profile_name in p.name)
        return AnswerEngine(
            kb=[(k, v) for k, v in cfg.answers.items()],
            profile_answers=dict(prof.answers), strict=True)

    def test_ml_answers_honest_on_ai_profile(self):
        from naukri_agent.core.models import ScreeningQuestion

        eng = self._engine("AI / Python Engineer")
        res = eng.resolve(ScreeningQuestion(
            text="Do you have experience in machine learning?",
            kind="radio", options=["Yes", "No"]))
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "No")

    def test_ml_numeric_without_honest_option_reviews(self):
        """A '0' that fits no numeric option must route to review — never
        fall back to the shadowed global '2'."""
        from naukri_agent.core.models import ScreeningQuestion

        eng = self._engine("AI / Python Engineer")
        res = eng.resolve(ScreeningQuestion(
            text="How many years of experience do you have in machine learning?",
            kind="radio", options=["2", "3"]))
        self.assertIsNone(res)

    def test_relevant_experience_uses_profile_value(self):
        from naukri_agent.core.models import ScreeningQuestion

        eng = self._engine("AI / Python Engineer")
        res = eng.resolve(ScreeningQuestion(
            text="What is your relevant experience?",
            kind="radio", options=["2", "3"]))
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "2")

    def test_unrelated_globals_survive(self):
        from naukri_agent.core.models import ScreeningQuestion

        eng = self._engine("AI / Python Engineer")
        res = eng.resolve(ScreeningQuestion(
            text="What is your notice period?", kind="text"))
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "0 days")


class TestRunSummaryFormat(unittest.TestCase):
    def test_no_job_lists_all_errors_shown(self):
        from naukri_agent.core.models import RunStats
        from naukri_agent.notify.notifier import format_run_summary

        stats = RunStats()
        stats.applied = 3
        stats.errors = ["boom x", "boom x", "other y"]
        stats.applied_jobs = [{"platform": "Naukri", "title": "T", "company": "C"}]
        stats.external_jobs = [{"platform": "Naukri", "title": "E", "company": "C"}]
        body = format_run_summary(stats, duration_s=65, run_id=1)
        self.assertNotIn("APPLIED POSITIONS", body)
        self.assertNotIn("ACTION REQUIRED", body)
        self.assertIn("boom x (×2)", body)
        self.assertIn("other y", body)


class TestCompletenessDiscount(unittest.TestCase):
    """Unknown fields sink below stated fits (ordering only, never a
    reject): stated-good > stated-close > unknown > stated-bad."""

    def _ranker(self):
        from naukri_agent.core.ranking import CandidateProfile, RankingEngine

        cand = CandidateProfile(
            title_keywords=[], core_skills=["python"],
            secondary_skills=[], target_experience_years=3.0,
            min_acceptable_salary_lpa=5.0,
        )
        return RankingEngine(cand)

    def _job(self, **kw):
        base = {
            "job_id": "t", "title": "Python Developer", "company": "C",
            "location": "Bengaluru", "url": "http://t", "platform": "naukri",
        }
        base.update(kw)
        return Job(**base)

    def test_experience_is_filter_only_full_credit(self):
        """User-approved decision (2026-10): experience band may act as a
        FILTER, never a rank penalty — "2y applies to many roles like
        Claude AI etc; less exp alone doesn't mean it should rank less".
        A close stated band, a non-covering stated band, and an
        undisclosed band all earn identical full credit."""
        eng = self._ranker()
        stated, _ = eng._score_experience(self._job(min_experience=2.0, max_experience=4.0))
        below, _ = eng._score_experience(self._job(min_experience=0.5, max_experience=1.5))
        unknown, reason = eng._score_experience(self._job())
        self.assertEqual(unknown, stated)
        self.assertEqual(below, stated)
        self.assertIn("undisclosed", reason)

    def test_unknown_date_below_dated(self):
        eng = self._ranker()
        fresh, _ = eng._score_freshness(self._job(posted_days_ago=0))
        unknown, _ = eng._score_freshness(self._job())
        self.assertLess(unknown, fresh)

    def test_unknown_salary_and_rating_below_stated(self):
        eng = self._ranker()
        sal_open, _ = eng._score_salary(self._job())
        sal_met, _ = eng._score_salary(self._job(min_salary_lpa=7.0))
        self.assertLess(sal_open, sal_met)
        rate_open, _ = eng._score_rating(self._job())
        rate_good, _ = eng._score_rating(self._job(rating=4.2))
        self.assertLess(rate_open, rate_good)

    def test_linkedin_crowd_cutoff_and_strict_demotion(self):
        from naukri_agent.platforms.linkedin import _parse_applicant_count

        self.assertEqual(_parse_applicant_count("Over 100 people clicked apply"), 101)
        self.assertEqual(_parse_applicant_count("Over 100 applicants"), 101)
        self.assertEqual(_parse_applicant_count("42 applicants"), 42)
        self.assertEqual(_parse_applicant_count("Be an early applicant"), 5)
        self.assertIsNone(_parse_applicant_count("Bengaluru · Easy Apply"))

        eng = self._ranker()
        early, _ = eng._score_freshness(self._job(posted_days_ago=0, applicant_count=15))
        mid, _ = eng._score_freshness(self._job(posted_days_ago=0, applicant_count=75))
        crowded, _ = eng._score_freshness(self._job(posted_days_ago=0, applicant_count=101))
        self.assertEqual(early, 12.0)
        self.assertEqual(mid, 6.0)
        self.assertEqual(crowded, 0.0)

        cfg = AgentConfig.load()
        for prof in cfg.profiles:
            self.assertIsNone(prof.filters.max_applicants)
            fe = FilterEngine(prof.filters_for("recommended"))
            role = "AI Engineer" if "AI" in prof.name else "Full Stack Developer"
            crowded_job = Job(
                job_id="li-crowd", title=role, company="BigCo",
                url="https://www.linkedin.com/jobs/view/1/", platform="linkedin",
                applicant_count=101, easy_apply=True,
            )
            # Active config demotes via ranking instead of hard-rejecting
            self.assertTrue(fe.evaluate_card(crowded_job).passed)

            strict_rules = prof.filters_for("recommended").model_copy(update={"max_applicants": 100})
            strict_fe = FilterEngine(strict_rules)
            d = strict_fe.evaluate_card(crowded_job)
            self.assertFalse(d.passed, f"{prof.name} should skip >100 applicant posting when max_applicants=100")
            self.assertIn("crowded", d.detail)
            early_job = Job(
                job_id="li-early", title=role, company="StartupCo",
                url="https://www.linkedin.com/jobs/view/2/", platform="linkedin",
                applicant_count=50, easy_apply=True,
            )
            self.assertTrue(strict_fe.evaluate_card(early_job).passed)

class TestImputationEdges(unittest.TestCase):
    """Tail of the imputation suite: stated numbers skip filling, levels
    behave, and imputed seniors then fail the ceiling gate."""

    def _engine(self, profile_name="AI / Python Engineer", years=2.5):
        from naukri_agent.core.ranking import CandidateProfile

        cfg = AgentConfig.load()
        prof = next(p for p in cfg.profiles if profile_name in p.name)
        cand = CandidateProfile(
            title_keywords=[], core_skills=[], secondary_skills=[],
            target_experience_years=years,
        )
        return FilterEngine(prof.filters_for("recommended"), candidate=cand)

    def _job(self, title, company="C", min_exp=None, max_exp=None):
        return Job(
            job_id=f"t-{title[:10]}", title=title, company=company,
            location="Bengaluru", url="http://t", platform="naukri",
            min_experience=min_exp, max_experience=max_exp,
        )

    def test_stated_numbers_skip_imputation(self):
        from naukri_agent.core.filters import impute_seniority

        stated = self._job("SDE 4 - Backend", min_exp=2.0, max_exp=7.0)
        self.assertFalse(impute_seniority(stated))

        junior_band = self._job("SDE 2 - Backend")
        self.assertFalse(impute_seniority(junior_band))

        roman = self._job("SDE - III @ Arintra")
        self.assertTrue(impute_seniority(roman))

        plain = self._job("Software Engineer")
        self.assertFalse(impute_seniority(plain))
        self.assertIsNone(plain.min_experience)

    def test_imputed_senior_rejected_by_ceiling(self):
        """Imputed 5-10y seniority must then fail the 3.5y ceiling gate."""
        from naukri_agent.core.filters import impute_seniority

        engine = self._engine()
        j = self._job("Sr. Lead AI Engineer")
        self.assertTrue(impute_seniority(j))
        d = engine.evaluate_card(j)
        self.assertFalse(d.passed)


class TestCtcRangePick(unittest.TestCase):
    def test_parse_bands(self):
        from naukri_agent.platforms.linkedin import _parse_lpa_range

        self.assertEqual(_parse_lpa_range("4-6 LPA"), (4.0, 6.0))
        self.assertEqual(_parse_lpa_range("3 to 5"), (3.0, 5.0))
        self.assertEqual(_parse_lpa_range("Rs 4,00,000 - 7,00,000"), (4.0, 7.0))
        self.assertEqual(_parse_lpa_range("Yes"), None)
        self.assertEqual(_parse_lpa_range("Competitive"), None)

    def test_containment_only(self):
        """Only the band containing OUR number is picked (run 441: Current
        CTC ranges). Nearest-above/below would misstate pay."""
        from naukri_agent.platforms.linkedin import _pick_ctc_option

        opts = ["0-3 LPA", "3-6 LPA", "6-10 LPA"]
        self.assertEqual(_pick_ctc_option(opts, 3.9), "3-6 LPA")
        self.assertEqual(_pick_ctc_option(opts, 7.5), "6-10 LPA")
        self.assertIsNone(_pick_ctc_option(opts, 25.0))
        self.assertIsNone(_pick_ctc_option(["Yes", "No"], 4.0))
        self.assertIsNone(_pick_ctc_option(opts, None))


class TestSpacedTitleVariants(unittest.TestCase):
    """Spaced 'Front End'/'Back End' must pass like 'Frontend'/'Backend'.

    Oct 2026 corpus audit (4,502 Naukri rows): 14 good titles died on the
    missing spaced variants; hyphenated forms already passed via tech-norm.
    """

    def setUp(self):
        self.cfg = AgentConfig.load()
        self.fs_profile = next(p for p in self.cfg.profiles if "Full Stack" in p.name)
        self.ai_profile = next(p for p in self.cfg.profiles if "AI" in p.name)

    def _job(self, title):
        return Job(
            job_id=f"test-spaced-{title}",
            title=title,
            company="Test Corp",
            location="Bengaluru",
            url="http://test.com",
            platform="naukri",
        )

    def test_spaced_variants_pass_both_profiles(self):
        # Pure frontend roles (Front End Developer, Frontend Engineer) are allowed
        # on Profile 0 (Full Stack / Web Developer) and remain blocked on Profile 1 (AI).
        fs_engine = FilterEngine(self.fs_profile.filters_for("recommended"))
        ai_engine = FilterEngine(self.ai_profile.filters_for("recommended"))
        self.assertTrue(fs_engine.evaluate_card(self._job("Front End Developer")).passed)
        self.assertTrue(fs_engine.evaluate_card(self._job("Web developers")).passed)
        self.assertFalse(ai_engine.evaluate_card(self._job("Front End Developer")).passed)
        # Compound roles with frontend still pass FS:
        self.assertTrue(fs_engine.evaluate_card(self._job("Full Stack Developer (Frontend/Backend)")).passed)

        # 2026-10 title-division cleanup: Back End / Application
        # Developer are FS-only claims now. The AI profile no longer holds
        # the generic families (back end, full stack, application
        # developer...) — bogus double-coverage was 374/1111 scraped titles.
        fs_only = ["Back End Developer", "Application Developer"]
        for title in fs_only:
            self.assertTrue(
                fs_engine.evaluate_card(self._job(title)).passed,
                f"FS: {title!r} should pass",
            )
            self.assertFalse(
                ai_engine.evaluate_card(self._job(title)).passed,
                f"AI: {title!r} must be an FS-only claim",
            )

        # Database/infra titles are in scope on both profiles now: the resume
        # carries Postgres/Redis/SQL and Docker/AWS, so database engineering is
        # defensible. `infrastructure engineer` stays excluded as pure infra.
        self.assertTrue(fs_engine.evaluate_card(self._job("Database Engineer")).passed)
        self.assertTrue(ai_engine.evaluate_card(self._job("Database Engineer")).passed)
        self.assertFalse(ai_engine.evaluate_card(self._job("Infrastructure Engineer")).passed)


class TestPhantomSalaryGuard(unittest.TestCase):
    """Sub-1.0 LPA figures are parser hallucinations, not offers.

    Oct 2026 audit: 28 Wellfound rows (incl. 'ML / RAG / Inference Engineer')
    died on 0.00-0.30 LPA mined from experience bands ('0-1 Yrs') or equity
    ('0.01%') with empty salary text. Unknown never rejects; the 5 LPA floor
    still holds for real numbers.
    """

    def setUp(self):
        self.cfg = AgentConfig.load()
        self.fs_profile = next(p for p in self.cfg.profiles if "Full Stack" in p.name)

    def _job(self, salary):
        return Job(
            job_id="test-phantom-sal",
            title="Full Stack Developer",
            company="Test Corp",
            location="Bengaluru",
            url="http://test.com",
            platform="wellfound",
            min_salary_lpa=salary,
            max_salary_lpa=None,
        )

    def test_phantom_salaries_pass(self):
        engine = FilterEngine(self.fs_profile.filters_for("recommended"))
        for phantom in (0.0, 0.01, 0.2, 0.3, 0.99):
            decision = engine.evaluate_card(self._job(phantom))
            self.assertTrue(
                decision.passed,
                f"{phantom} LPA should read as undisclosed, got {decision.detail}",
            )

    def test_real_low_salary_still_rejected(self):
        engine = FilterEngine(self.fs_profile.filters_for("recommended"))
        decision = engine.evaluate_card(self._job(4.0))
        self.assertFalse(decision.passed)
        self.assertIn("LPA", decision.detail)


class TestWellfoundPaySignal(unittest.TestCase):
    def test_no_signal_no_numbers(self):
        from naukri_agent.platforms.wellfound import _has_pay_signal

        self.assertFalse(_has_pay_signal("Full Stack Developer (React / Node.js) - 0-1 Yrs"))
        self.assertFalse(_has_pay_signal("AI Backend Engineer 0.01% equity Remote"))
        self.assertFalse(_has_pay_signal(""))
        self.assertTrue(_has_pay_signal("₹12-18 Lacs PA Bangalore"))
        self.assertTrue(_has_pay_signal("Salary: 10-15 LPA"))
        self.assertTrue(_has_pay_signal("CTC 8L"))


class TestQuarantineGeneralization(unittest.TestCase):
    def _eng(self):
        from naukri_agent.core.answers import AnswerEngine

        cfg = AgentConfig.load()
        return AnswerEngine(kb=[(k, v) for k, v in cfg.answers.items()],
                            profile_answers={}, strict=True,
                            home_location=cfg.candidate.location)

    def test_non_cutshort_phrasing_quarantined(self):
        """'Are you currently in Pune?' quarantines the here-claim and the
        apply proceeds via the truthful relocate option — interview kept."""
        from naukri_agent.core.answers import _job_place_is_home

        home = AgentConfig.load().candidate.location
        self.assertFalse(_job_place_is_home("are you currently in pune?", home))
        self.assertTrue(_job_place_is_home("are you currently in bengaluru?", home))
        self.assertTrue(_job_place_is_home("are you willing to relocate?", home))

    def test_pune_question_resolves_relocate(self):
        from naukri_agent.core.models import ScreeningQuestion

        eng = self._eng()
        res = eng.resolve(ScreeningQuestion(
            text="Are you currently in Pune? Are you okay with this?",
            kind="radio",
            options=["I am currently in this location and okay with it",
                     "I am not in this location but can relocate", "No"]))
        self.assertIsNotNone(res)
        assert res is not None
        self.assertIn("relocate", res.value.lower())


class TestDegreeGuard(unittest.TestCase):
    def _eng(self):
        from naukri_agent.core.answers import AnswerEngine

        cfg = AgentConfig.load()
        return AnswerEngine(kb=[(k, v) for k, v in cfg.answers.items()],
                            profile_answers={}, strict=True)

    def test_master_level_resolves_no(self):
        from naukri_agent.core.models import ScreeningQuestion

        eng = self._eng()
        for text in ["Have you completed your MBA?",
                     "Have you completed your Masters degree?"]:
            res = eng.resolve(ScreeningQuestion(
                text=text, kind="radio", options=["Yes", "No"]))
            self.assertIsNotNone(res)
            assert res is not None
            self.assertEqual(res.value, "No")

    def test_bachelor_and_generic_resolve_yes(self):
        from naukri_agent.core.models import ScreeningQuestion

        eng = self._eng()
        for text in ["Have you completed your B.Tech?",
                     "Have you completed your degree?"]:
            res = eng.resolve(ScreeningQuestion(
                text=text, kind="radio", options=["Yes", "No"]))
            self.assertIsNotNone(res)
            assert res is not None
            self.assertEqual(res.value, "Yes")


class TestWordBoundaryMatching(unittest.TestCase):
    def test_no_never_matches_noida(self):
        from naukri_agent.naukri.chatbot import ChatbotHandler

        m = ChatbotHandler._match_option_text
        self.assertFalse(m("Noida", "No"))
        self.assertFalse(m("Notice period 0 days", "not applicable"))
        self.assertTrue(m("Yes, willing to relocate", "Yes"))
        self.assertTrue(m("Bengaluru", "bengaluru"))
        self.assertTrue(m("3 years experience", "3 years"))


class TestGigAndStackDisjoint(unittest.TestCase):
    def _decision(self, title):
        cfg = AgentConfig.load()
        ai_profile = next(p for p in cfg.profiles if "AI" in p.name)
        engine = FilterEngine(ai_profile.filters_for("recommended"))
        return engine.evaluate_card(Job(
            job_id="t", title=title, company="C", location="Bengaluru",
            url="http://test.com", platform="naukri"))

    def test_gig_postings_blocked(self):
        for title in ["AI Engineer | $50/task", "Python Developer per task",
                      "React Developer per gig"]:
            self.assertFalse(self._decision(title).passed, title)

    def test_php_ruby_stacks_blocked(self):
        for title in ["Laravel Developer/Full Stack Developer",
                      "Ruby on Rails Developer",
                      "Senior Symfony Developer"]:
            self.assertFalse(self._decision(title).passed, title)

    def test_legit_titles_untouched(self):
        # "Full Stack Developer" is an FS-only claim since the 2026-10
        # title-division cleanup (no bare full-stack on the AI profile).
        for title in ["AI Engineer", "Python Developer"]:
            decision = self._decision(title)
            self.assertTrue(decision.passed, f"{title}: {decision.reason}")

        decision = self._decision("Full Stack Developer")
        self.assertFalse(
            decision.passed,
            "Full Stack Developer is an FS-only claim after the title division",
        )

        decision = self._decision("Giganet Developer")
        self.assertFalse(decision.passed)


class TestBlockedQuestionStatic(unittest.IsolatedAsyncioTestCase):
    async def test_instance_call_contract(self):
        """Production calls self._extract_blocked_questions (bound self); the
        TypeError in runs 554/556 came from a lost staticmethod. This pins
        the call contract, not just the logic."""
        from unittest.mock import AsyncMock, MagicMock

        from naukri_agent.platforms.linkedin import LinkedInPlatform

        el = MagicMock()
        el.get_attribute = AsyncMock(return_value="How many years of experience?")
        locs = MagicMock()
        locs.all = AsyncMock(return_value=[el])
        modal = MagicMock()
        modal.locator = MagicMock(return_value=locs)
        plat = LinkedInPlatform.__new__(LinkedInPlatform)
        qs = await plat._extract_blocked_questions(modal, "Step 5 blocked")
        self.assertEqual(len(qs), 1)
        self.assertEqual(qs[0]["kind"], "unknown")


class TestNonHiringEmailExclusion(unittest.TestCase):
    def test_compliance_inboxes_dropped(self):
        """2026-10-12: an application went to Aon's reasonable-accommodation
        inbox. Compliance/accessibility/no-reply boxes are never recruiters."""
        from naukri_agent.core.models import extract_description_metadata

        _, emails = extract_description_metadata(
            "Apply at reasonableaccommodations@aon.com or nandinib@intellicorecg.com "
            "or legal@company.com or noreply@company.com or hr@startup.io"
        )
        self.assertNotIn("reasonableaccommodations@aon.com", emails)
        self.assertNotIn("legal@company.com", emails)
        self.assertNotIn("noreply@company.com", emails)
        self.assertIn("nandinib@intellicorecg.com", emails)
        self.assertIn("hr@startup.io", emails)

    def test_extractors_share_one_list(self):
        """The two extractors must not drift apart again."""
        from naukri_agent.core import models as models_mod
        from naukri_agent.naukri import apply as apply_mod

        self.assertIs(apply_mod.NON_HIRING_EMAIL_PREFIXES, models_mod.NON_HIRING_EMAIL_PREFIXES)
        self.assertIn("reasonableaccommodation@", models_mod.NON_HIRING_EMAIL_PREFIXES)


class TestParseExperienceSingles(unittest.TestCase):
    def test_bare_singles_fail_open(self):
        """Headcount figures are not tenure: unknown flows to ranking."""
        from naukri_agent.naukri.parser import parse_experience

        self.assertEqual(parse_experience("25 applicants"), (None, None))
        self.assertEqual(parse_experience("3 openings"), (None, None))

    def test_marked_singles_still_parse(self):
        from naukri_agent.naukri.parser import parse_experience

        self.assertEqual(parse_experience("3 Years"), (3.0, 3.0))
        self.assertEqual(parse_experience("Exp: 5"), (5.0, 5.0))
        self.assertEqual(parse_experience("Fresher"), (0.0, 0.0))
        self.assertEqual(parse_experience("2-4 Yrs"), (2.0, 4.0))
        self.assertEqual(parse_experience("5+ years"), (5.0, None))


class TestHiringCafeCleanContext(unittest.TestCase):
    def test_experiment_flag_defaults_off(self):
        """The clean-room context must never activate unasked: shared-path
        behavior is byte-identical unless explicitly enabled."""
        from naukri_agent.config import BrowserConfig

        self.assertFalse(BrowserConfig().hiringcafe_clean_context)


class TestHiringCafeCleanPageContract(unittest.IsolatedAsyncioTestCase):
    async def test_requires_started_browser(self):
        from naukri_agent.browser.manager import BrowserManager
        from naukri_agent.config import BrowserConfig

        manager = BrowserManager(BrowserConfig(hiringcafe_clean_context=True))
        with self.assertRaises(RuntimeError):
            await manager.new_hiringcafe_page()


class TestLinkedInSessionPersistence(unittest.IsolatedAsyncioTestCase):
    async def test_verified_linkedin_cookies_use_separate_storage(self):
        from naukri_agent.browser.manager import BrowserManager, linkedin_session_key
        from naukri_agent.config import BrowserConfig

        cookie = {"name": "li_at", "value": "synthetic", "domain": ".linkedin.com"}
        saved = {"cookies": [cookie], "origins": []}
        repo = MagicMock(load_session=AsyncMock(return_value=saved), save_session=AsyncMock())
        browser = BrowserManager(BrowserConfig(), repo, session_key="test:primary")
        browser._context = MagicMock(add_cookies=AsyncMock(), cookies=AsyncMock(return_value=[cookie]))

        await browser.restore_linkedin_session()
        self.assertTrue(await browser.persist_linkedin_session())
        key = linkedin_session_key("test:primary")
        repo.load_session.assert_awaited_once_with(key)
        browser.context.add_cookies.assert_awaited_once_with([cookie])
        browser.context.cookies.assert_awaited_once_with("https://www.linkedin.com/")
        repo.save_session.assert_awaited_once_with(key, saved)

        browser.context.cookies.return_value = [{"name": "guest", "value": "synthetic"}]
        self.assertFalse(await browser.persist_linkedin_session())
        repo.save_session.assert_awaited_once_with(key, saved)


class TestRunAccounting(unittest.IsolatedAsyncioTestCase):
    """Guards the run identity printed in every summary::

        scraped == filtered_out + plan_rejected + considered

    `considered` used to be bumped before the card filter, so every
    card-level rejection was also counted as considered. That phantom surplus
    matched the exact discrepancy in runs 589 (+2 walk-ins) and 591 (+1).
    """

    @staticmethod
    def _orchestrator():
        from unittest.mock import AsyncMock

        from naukri_agent.core.models import RunStats
        from naukri_agent.core.orchestrator import Orchestrator

        orch = object.__new__(Orchestrator)
        orch.stats = RunStats()
        orch.run_id = 1
        orch.account_key = "primary"
        orch.repo = MagicMock()
        orch.repo.record_outcome = AsyncMock()
        orch.repo.record_audit = AsyncMock()
        return orch

    @staticmethod
    def _profile():
        from types import SimpleNamespace

        return SimpleNamespace(name="Full Stack / Web Developer")

    @staticmethod
    def _platform():
        from types import SimpleNamespace

        return SimpleNamespace(platform_name="naukri")

    @staticmethod
    def _rejecting_filters():
        from types import SimpleNamespace

        from naukri_agent.core.models import SkipReason

        return SimpleNamespace(
            evaluate_card=lambda job: SimpleNamespace(
                passed=False, reason=SkipReason.FILTER_TITLE, detail="title"
            )
        )

    async def test_card_rejection_is_filtered_not_considered(self):
        from naukri_agent.core.models import Job

        orch = self._orchestrator()
        orch.stats.bump("Full Stack / Web Developer", "scraped", 1)
        job = Job(job_id="j1", title="Data Scientist", company="Acme", url="u")

        outcome = await orch._process_job(
            job,
            self._profile(),
            self._rejecting_filters(),
            self._platform(),
            page=None,
            artifacts=MagicMock(),
        )

        self.assertEqual(outcome.status.value, "skipped")
        self.assertEqual(orch.stats.filtered_out, 1)
        self.assertEqual(orch.stats.considered, 0)
        self.assertEqual(
            orch.stats.scraped,
            orch.stats.filtered_out + orch.stats.plan_rejected + orch.stats.considered,
        )

    async def test_card_rejection_writes_audit_row(self):
        """Every job that reaches the apply loop must leave a `run_audits`
        row, even when it is rejected before `_record`.

        Run 593 had application row `reco-050826036146` (status=skipped,
        filter_title) with no matching audit row, because the card-level
        reject path called `record_outcome` and returned."""
        from naukri_agent.core.models import Job

        orch = self._orchestrator()
        job = Job(job_id="j5", title="Data Scientist", company="Acme", url="u")

        await orch._process_job(
            job,
            self._profile(),
            self._rejecting_filters(),
            self._platform(),
            page=None,
            artifacts=MagicMock(),
        )

        orch.repo.record_audit.assert_awaited_once()
        kwargs = orch.repo.record_audit.await_args.kwargs
        self.assertEqual(kwargs["run_id"], 1)
        self.assertEqual(kwargs["job_id"], "j5")
        self.assertEqual(kwargs["platform"], "naukri")
        self.assertEqual(kwargs["outcome"], "skipped")
        self.assertEqual(kwargs["filter_reason"], "filter_title")

    async def test_retry_pass_does_not_double_count(self):
        from naukri_agent.core.models import Job

        orch = self._orchestrator()
        job = Job(job_id="j2", title="Data Scientist", company="Acme", url="u")

        await orch._process_job(
            job,
            self._profile(),
            self._rejecting_filters(),
            self._platform(),
            page=None,
            artifacts=MagicMock(),
            count_metrics=False,
        )

        self.assertEqual(orch.stats.filtered_out, 0)
        self.assertEqual(orch.stats.considered, 0)

    async def test_detail_stage_skip_moves_bucket_not_double_counts(self):
        """A job the planner queued (bumped `considered`) that is then rejected
        by `pre_submit_check` must move to `filtered_out`, never sit in both
        buckets. Run 592 booked 164 naukri jobs against 162 scraped — exactly
        the 2 `filter_experience` detail-stage skips."""
        from types import SimpleNamespace
        from unittest.mock import AsyncMock

        from naukri_agent.core.models import ApplicationStatus, ApplyOutcome, Job, SkipReason

        orch = self._orchestrator()
        orch.repo.record_audit = AsyncMock()
        orch.settings = SimpleNamespace(matched_outreach_enabled=False)
        orch._background_tasks = set()
        profile = "Full Stack / Web Developer"

        orch.stats.bump(profile, "scraped", 1)
        orch.stats.bump(profile, "considered", 1, platform="naukri")

        await orch._record(
            Job(job_id="j3", title="Quality Engineer / SDET", company="Side", url="u"),
            self._profile(),
            ApplyOutcome(
                status=ApplicationStatus.SKIPPED,
                reason=SkipReason.FILTER_EXPERIENCE,
                detail="requires 6 years, candidate has 3",
            ),
            "naukri",
        )

        self.assertEqual(orch.stats.filtered_out, 1)
        self.assertEqual(orch.stats.considered, 0)
        self.assertEqual(
            orch.stats.scraped,
            orch.stats.filtered_out + orch.stats.plan_rejected + orch.stats.considered,
        )

    async def test_retry_detail_skip_touches_no_bucket(self):
        """Retry passes never booked `considered`, so a detail-stage skip there
        must not create a phantom `filtered_out` either."""
        from types import SimpleNamespace
        from unittest.mock import AsyncMock

        from naukri_agent.core.models import ApplicationStatus, ApplyOutcome, Job, SkipReason

        orch = self._orchestrator()
        orch.repo.record_audit = AsyncMock()
        orch.settings = SimpleNamespace(matched_outreach_enabled=False)
        orch._background_tasks = set()

        await orch._record(
            Job(job_id="j4", title="SDET", company="Acme", url="u"),
            self._profile(),
            ApplyOutcome(
                status=ApplicationStatus.SKIPPED,
                reason=SkipReason.FILTER_EXPERIENCE,
                detail="band",
            ),
            "naukri",
            count_metrics=False,
        )

        self.assertEqual(orch.stats.filtered_out, 0)
        self.assertEqual(orch.stats.considered, 0)

    def test_unprocessed_queue_closes_the_identity(self):
        orch = self._orchestrator()
        profile = "Full Stack / Web Developer"
        orch.stats.bump(profile, "scraped", 10)
        orch.stats.bump(profile, "plan_rejected", 2)   # planner hard rejects
        orch.stats.bump(profile, "filtered_out", 3)    # card-level rejects
        orch.stats.bump(profile, "considered", 3)      # entered the engine

        # Cap hit after 6 of the 8 eligible jobs: 3 card rejects + 3 engine
        # entries were accounted for, 2 never got the chance.
        self.assertEqual(
            orch._count_unprocessed_queue(profile, "naukri", queued=8, accounted=6), 2
        )
        self.assertEqual(orch.stats.plan_rejected, 4)
        self.assertEqual(
            orch.stats.scraped,
            orch.stats.filtered_out + orch.stats.plan_rejected + orch.stats.considered,
        )

    def test_accounted_jobs_tracks_counters_not_iterations(self):
        """An aborted job may or may not have been counted before raising;
        the loop must read the counters so the remainder cannot be
        mis-attributed."""
        orch = self._orchestrator()
        profile = "Full Stack / Web Developer"
        self.assertEqual(orch._accounted_jobs("naukri"), 0)
        orch.stats.bump(profile, "considered", platform="naukri")
        orch.stats.bump(profile, "filtered_out", 2, platform="naukri")
        self.assertEqual(orch._accounted_jobs("NAUKRI"), 3)
        self.assertEqual(orch._accounted_jobs("linkedin"), 0)

    async def test_dead_feed_retry_exports_outcomes(self):
        """A retry that submits on a dead-feed path must reach the run CSV.

        The empty-feed early returns sit before Step 3, so they never build
        the exporter or call Step 7. Without `_retry_and_export` the
        application would exist in Postgres and in `stats.applied` but be
        missing from `applied_jobs.csv`."""
        from naukri_agent.core.models import ApplicationStatus, ApplyOutcome, Job

        orch = self._orchestrator()
        job = Job(job_id="j9", title="Python Developer", company="Acme", url="u")
        outcome = ApplyOutcome(status=ApplicationStatus.APPLIED)
        exporter = MagicMock()

        async def _retry(profile, platform, filters, page, artifacts, applied, failed):
            applied.append((job, outcome))
            return 1

        orch._retry_needs_review = _retry

        await orch._retry_and_export(
            self._profile(), self._platform(), page=None,
            artifacts=MagicMock(), exporter=exporter,
        )

        exporter.export_outcome_reports.assert_called_once_with(
            [(job, outcome)], [],
            profile_name="Full Stack / Web Developer",
            platform="naukri",
        )

    async def test_dead_feed_retry_without_outcomes_writes_no_csv(self):
        """An empty retry pass must not overwrite the profile's CSV with
        empty content."""
        orch = self._orchestrator()
        exporter = MagicMock()

        async def _retry(profile, platform, filters, page, artifacts, applied, failed):
            return 0

        orch._retry_needs_review = _retry

        await orch._retry_and_export(
            self._profile(), self._platform(), page=None,
            artifacts=MagicMock(), exporter=exporter,
        )

        exporter.export_outcome_reports.assert_not_called()


class TestAuditPlatformNormalisation(unittest.IsolatedAsyncioTestCase):
    """`platform` is part of the audit upsert key, so mixed case must never
    create a second row for the same job."""

    async def test_record_audit_lowercases_platform(self):
        from unittest.mock import AsyncMock

        from naukri_agent.db.repository import Repository

        pool = AsyncMock()
        await Repository(pool).record_audit(run_id=1, job_id="j1", platform="Naukri")

        # args = (sql, run_id, job_id, platform, ...)
        self.assertEqual(pool.execute.await_args.args[3], "naukri")

    async def test_record_audits_lowercases_platform_for_every_row(self):
        from unittest.mock import AsyncMock

        from naukri_agent.db.repository import Repository

        pool = AsyncMock()
        await Repository(pool).record_audits(
            run_id=1,
            platform="NAUKRI",
            rows=[{"job_id": "j1"}, {"job_id": "j2"}],
        )

        sent = pool.executemany.await_args.args[1]
        self.assertEqual([row[2] for row in sent], ["naukri", "naukri"])


class TestRun605Fixes(unittest.IsolatedAsyncioTestCase):
    """Run 605 diagnostics -> fixes:

    A. Cross-account exact-ID dedupe: harvested Job objects carried a garbage
       company ("Company rating 3.9" from the reco rating badge), which broke
       the fuzzy company ratio for 4 jobs already applied by the OTHER Naukri
       account.
    B. Reco card parser must never emit a rating badge as the company name.
    C. Dead-click deadringer: "Apply dialog never opened" failures must trip a
       tighter session breaker than the generic 5-failure streak.
    D. Failed jobs from the SAME day must not be re-offered immediately.
    """

    async def test_cross_dedupe_exact_job_id_beats_garbage_company(self):
        from unittest.mock import AsyncMock

        from naukri_agent.core.models import Job
        from naukri_agent.db.repository import Repository

        pool = AsyncMock()
        pool.fetch = AsyncMock(return_value=[{
            "job_id": "reco-191026018627",
            "company": "Softobiz",
            "title": "Senior QA Automation Engineer",
            "platform": "naukri",
            "profile": "ai_python",
            "status": "applied",
        }])
        repo = Repository(pool)

        job = Job(
            job_id="reco-191026018627",
            title="Senior QA Automation Engineer",
            company="Company rating 3.9",  # garbage from the reco badge
            url="https://www.naukri.com/job-listings-191026018627",
        )
        out = await repo.filter_cross_platform_duplicates([job], 90, account="primary", profile="fs")
        self.assertEqual(out, [], "exact same reco id must block even with a garbage company")

        sql = pool.fetch.await_args.args[0]
        self.assertIn("a.job_id,", sql, "must select a.job_id for exact-ID matching")

    async def test_cross_dedupe_garbage_company_never_fuzzy_blocks_unrelated(self):
        from unittest.mock import AsyncMock

        from naukri_agent.core.models import Job
        from naukri_agent.db.repository import Repository

        pool = AsyncMock()
        pool.fetch = AsyncMock(return_value=[{
            "job_id": "reco-222",
            "company": "company rating 3.9",
            "title": "Senior QA Automation Engineer",
            "platform": "naukri",
            "profile": "ai_python",
            "status": "applied",
        }])
        repo = Repository(pool)

        job = Job(
            job_id="reco-111",
            title="Senior QA Automation Engineer",
            company="Company rating 4.2",
            url="https://www.naukri.com/job-listings-0000111",
        )
        out = await repo.filter_cross_platform_duplicates([job], 90, account="primary", profile="fs")
        self.assertEqual(out, [job], "different reco id + unreadable companies must never fuzzy-block")

    async def test_cross_dedupe_still_fuzzy_blocks_clean_pair(self):
        from unittest.mock import AsyncMock

        from naukri_agent.core.models import Job
        from naukri_agent.db.repository import Repository

        pool = AsyncMock()
        pool.fetch = AsyncMock(return_value=[{
            "job_id": "reco-222",
            "company": "Softobiz Technologies",
            "title": "Senior QA Automation Engineer",
            "platform": "naukri",
            "profile": "ai_python",
            "status": "applied",
        }])
        repo = Repository(pool)

        job = Job(
            job_id="reco-111",
            title="Senior QA automation engineer",
            company="Softobiz Technologies",
            url="https://www.naukri.com/job-listings-0000111",
        )
        out = await repo.filter_cross_platform_duplicates([job], 90, account="primary", profile="fs")
        self.assertEqual(out, [], "clean fuzzy pair must still be blocked")

    async def test_known_job_ids_failed_cooldown_clause(self):
        from unittest.mock import AsyncMock

        from naukri_agent.db.repository import Repository

        pool = AsyncMock()
        pool.fetch = AsyncMock(return_value=[])
        repo = Repository(pool)

        await repo.known_job_ids("fs", 30, "primary", "naukri",
                                 max_attempts=3, failed_cooldown_hours=12)

        sql = pool.fetch.await_args.args[0]
        self.assertIn("OR a.reason = 'submission_unconfirmed'", sql)
        self.assertIn("OR a.created_at > now() - ($5 || ' hours')::interval", sql)
        self.assertNotIn("WHERE a.status <> 'failed'", sql.split("AND (")[0])
        args = pool.fetch.await_args.args
        self.assertEqual(args[-1], "12", "cooldown hours must be bound as $5 as text (interval concat)")

        # Default (no explicit cooldown) preserves old behaviour: 0 hours.
        pool.fetch = AsyncMock(return_value=[])
        await repo.known_job_ids("fs", 30, "primary", "naukri")
        self.assertEqual(pool.fetch.await_args.args[-1], "0")

    def test_dialog_open_streak_trips_platform_breaker(self):
        import time
        from types import SimpleNamespace

        from naukri_agent.core.orchestrator import Orchestrator, StopRun

        def orch(streak):
            o = Orchestrator.__new__(Orchestrator)
            o.started_at = time.monotonic()
            o.platform_time_budget_s = 0
            o.platform_started_at = 0
            o.platform_dialog_open_streak = streak
            o.platform_consecutive_failures = streak  # below generic breaker
            o.config = SimpleNamespace(run=SimpleNamespace(
                run_timeout_minutes=90,
                max_dialog_open_failures=2,
                max_consecutive_failures=5,
            ))
            return o

        with self.assertRaises(StopRun) as cm:
            orch(2)._check_platform_limits("naukri")
        self.assertIn("dialog never opened", str(cm.exception))

        # One dead click alone must not stop the platform.
        orch(1)._check_platform_limits("naukri")

    def test_run_config_dialog_and_cooldown_defaults(self):
        from naukri_agent.config import RunConfig

        rc = RunConfig()
        self.assertEqual(rc.max_dialog_open_failures, 2)
        self.assertEqual(rc.failed_retry_cooldown_hours, 12)

    def test_clean_company_text_rejects_rating_badge(self):
        from naukri_agent.naukri.search import clean_company_text

        self.assertEqual(clean_company_text("Company rating 3.9"), "")
        self.assertEqual(clean_company_text("company rating 4.1"), "")
        self.assertEqual(clean_company_text(" Softobiz "), "Softobiz")
        self.assertEqual(clean_company_text(None), "")
        self.assertEqual(clean_company_text("Rating granted 3.9"), "Rating granted 3.9")

    def test_clean_company_text_rejects_review_count_badges(self):
        """Runs 611/612: after the rating badge is dropped, the card walk can
        land on the review-count link ("53626 Reviews") and pass it off as
        the company name — 235 garbage rows in run 612 even used them as
        cap/dedupe cohort keys. Real employers never start with a bare
        count, so a whole-string "N reviews" slot is a badge too.
        Names that merely *contain* those words or digits elsewhere survive."""
        from naukri_agent.naukri.search import clean_company_text

        self.assertEqual(clean_company_text("53626 Reviews"), "")
        self.assertEqual(clean_company_text("81359 reviews"), "")
        self.assertEqual(clean_company_text(" 43 Reviews "), "")
        self.assertEqual(clean_company_text("1.2k Reviews"), "")
        self.assertEqual(clean_company_text("12 Interviews"), "")
        self.assertEqual(clean_company_text("205 Salaries"), "")
        self.assertEqual(clean_company_text("479,51 Reviews"), "")
        # Legit names must survive.
        self.assertEqual(clean_company_text("24/7 Customer Review Services"), "24/7 Customer Review Services")
        self.assertEqual(clean_company_text("Review Analytics"), "Review Analytics")

    def test_clean_company_text_strips_posted_by_prefix(self):
        """Run 605 reco dump: 8 of 70 subTitle buttons render whole-string
        "Posted by <agency>" slots (confidential/aggregator postings). The
        poster prefix is not a company name; the agency itself is kept as
        a clean, dedupable name."""
        from naukri_agent.naukri.search import clean_company_text

        self.assertEqual(clean_company_text("Posted by Tenacious Hr Solution"), "Tenacious Hr Solution")
        self.assertEqual(clean_company_text("Posted by: Talentzo Delhi"), "Talentzo Delhi")
        # "Postedy Technologies" must NOT be treated as an "Posted by" slot.
        self.assertEqual(clean_company_text("Postedy Technologies"), "Postedy Technologies")

    def test_reco_company_selectors_put_button_sub_title_first(self):
        """Run 605 reco dump: 70 button.subTitle hits vs 3 span.subTitle /
        0 a.subTitle. The button variant must walk first so real employer
        names stop the walk before the older fallback selectors."""
        from naukri_agent.naukri.search import _RECO_COMPANY_SELECTORS

        self.assertEqual(_RECO_COMPANY_SELECTORS[0], "button.subTitle")
        # Older fallbacks must survive for legacy DOM shapes.
        self.assertIn("span.subTitle", _RECO_COMPANY_SELECTORS)
        self.assertIn("span.companyWrapper span", _RECO_COMPANY_SELECTORS)

    def test_parse_rating_accepts_star_rating_badge_text(self):
        """Run 605 reco dump: company ratings live in
        <span class="starRating"> with inner text "Company rating <N.N>".
        parse_rating must pull the numeric float out of that badge text."""
        from naukri_agent.naukri.parser import parse_rating

        self.assertEqual(parse_rating("Company rating 3.5"), 3.5)
        self.assertEqual(parse_rating("Company rating 4.9"), 4.9)
        self.assertEqual(parse_rating("2.6"), 2.6)
        self.assertIsNone(parse_rating("Company rating 6.0"))  # out of range
        self.assertIsNone(parse_rating(""))


class TestRun607CompanyCohortFixes(unittest.IsolatedAsyncioTestCase):
    """Runs 607/608 diagnostics -> fixes:

    A. Empty-company cohort collapse: when a card's only visible company
       element was a rating badge, `clean_company_text` returned "" and the
       orchestrator funneled every unnamed job into one shared ""
       company-cap cohort ("company daily cap reached (, max 2/day)") —
       19 of 35 cap skips in 607/608 were this false skip.
       Fix A1: company_text_from_card() walks every company selector and
       keeps the first real name.
       Fix A2: _company_rejection() exempts empty company keys from both
       the per-company cap and the repost collapse.
    B. Legacy jobs rows upserted as "Company rating 3.9" never self-healed
       (ON CONFLICT ... DO NOTHING in spirit): the upsert now overwrites
       company only when the existing value is empty/garbage and the new
       value is clean.
    """

    # ------------------------------------------------------------ Fix A1

    async def test_company_text_from_card_walks_selectors_until_real_name(self):
        """First selector yields a rating badge -> helper must keep looking
        and return the name found later. Conversely, a real name on the
        first selector must stop the walk (later selectors unconsulted)."""
        from unittest.mock import patch

        from naukri_agent.naukri.search import company_text_from_card

        badge_first = {"span.subTitle": "Company rating 3.9", "span.companyWrapper span": "Moative"}
        with patch(
            "naukri_agent.naukri.search.first_visible",
            new=lambda card, selectors, timeout_ms=0: _mk_locator(page=None, selectors=selectors, table=badge_first),
        ):
            self.assertEqual(await company_text_from_card(card=None), "Moative")

        clean_first = {"span.subTitle": " Moative "}
        with patch(
            "naukri_agent.naukri.search.first_visible",
            new=lambda card, selectors, timeout_ms=0: _mk_locator(page=None, selectors=selectors, table=clean_first),
        ):
            self.assertEqual(await company_text_from_card(card=None), "Moative")

        all_bad = {"span.subTitle": "Company rating 3.9"}
        with patch(
            "naukri_agent.naukri.search.first_visible",
            new=lambda card, selectors, timeout_ms=0: _mk_locator(page=None, selectors=selectors, table=all_bad),
        ):
            self.assertEqual(await company_text_from_card(card=None), "")

    async def test_company_text_from_card_prefers_button_sub_title(self):
        """Run 605 reco dump: the company element is
        <button class="subTitle ellipsis" title="Infosys">Infosys</button> —
        the walk must return the real name from the button variant without
        falling through to the rating badge, and a "Posted by <agency>"
        slot must yield the agency name with its prefix stripped."""
        from unittest.mock import patch

        from naukri_agent.naukri.search import company_text_from_card

        btn_first = {"button.subTitle": "Infosys"}
        with patch(
            "naukri_agent.naukri.search.first_visible",
            new=lambda card, selectors, timeout_ms=0: _mk_locator(page=None, selectors=selectors, table=btn_first),
        ):
            self.assertEqual(await company_text_from_card(card=None), "Infosys")

        posted_by = {"button.subTitle": "Posted by Tenacious Hr Solution"}
        with patch(
            "naukri_agent.naukri.search.first_visible",
            new=lambda card, selectors, timeout_ms=0: _mk_locator(page=None, selectors=selectors, table=posted_by),
        ):
            self.assertEqual(await company_text_from_card(card=None), "Tenacious Hr Solution")

    # ------------------------------------------------------------ Fix A2

    @staticmethod
    def _orchestrator(max_per_company: int = 2):
        from types import SimpleNamespace

        from naukri_agent.core.orchestrator import Orchestrator

        orch = object.__new__(Orchestrator)
        orch.config = SimpleNamespace(run=SimpleNamespace(max_applications_per_company_per_day=max_per_company))
        orch._company_applied = {}
        orch._seen_company_title = set()
        return orch

    def test_empty_company_key_is_exempt_from_cap_and_repost_collapse(self):
        """The fake "" cohort must not exist: 20 unnamed jobs sharing one
        title must none of them be rejected by company-level gates."""
        orch = self._orchestrator()
        # Line 1517 increments _company_applied even for "" keys — the ""
        # entry must still game no gates.
        orch._company_applied[""] = 5
        self.assertIsNone(orch._company_rejection("", "fullstack developer"))
        # And it must not collapse against another unnamed job later.
        self.assertIsNone(orch._company_rejection("", "fullstack developer"))
        self.assertEqual(orch._seen_company_title, set())

    def test_named_company_key_is_capped_after_limit(self):
        from naukri_agent.core.models import SkipReason

        orch = self._orchestrator(max_per_company=2)
        orch._company_applied["moative"] = 2
        self.assertIs(orch._company_rejection("moative", "fullstack developer"), SkipReason.DAILY_CAP)

    def test_named_company_key_collapses_repost(self):
        from naukri_agent.core.models import SkipReason

        orch = self._orchestrator()
        orch._seen_company_title.add(("moative", "fullstack developer"))
        self.assertIs(orch._company_rejection("moative", "fullstack developer"), SkipReason.SEEN_RECENTLY)
        self.assertIsNone(orch._company_rejection("moative", "backend developer"))

    def test_caps_are_independent_per_named_company(self):
        """The real deformation: 19 false-skips across DIFFERENT companies
        under one "" key. Two named companies must not affect each other,
        and a third unnamed one must sail through."""
        from naukri_agent.core.models import SkipReason

        orch = self._orchestrator(max_per_company=2)
        orch._company_applied["hawk martech"] = 2
        orch._company_applied["techolution"] = 0
        self.assertIs(orch._company_rejection("hawk martech", "qa engineer"), SkipReason.DAILY_CAP)
        self.assertIsNone(orch._company_rejection("techolution", "qa engineer"))
        self.assertIsNone(orch._company_rejection("", "qa engineer"))

    # ------------------------------------------------------------ Fix B

    async def test_upsert_self_heals_garbage_company(self):
        """The ON CONFLICT clause must overwrite company only when the
        existing value is empty or a rating badge, and never when the new
        value would be worse."""
        from unittest.mock import AsyncMock

        from naukri_agent.core.models import Job
        from naukri_agent.db.repository import Repository

        seen = {}

        async def capture(query, *args):
            seen["query"] = query
            return "INSERT 0 1"

        pool = AsyncMock()
        pool.execute = capture
        repo = Repository(pool)
        await repo.upsert_job(Job(job_id="j1", title="SDE", company="Acme", url="u"), platform="naukri")

        query = seen["query"]
        self.assertIn("company = CASE", query)
        self.assertIn("EXCLUDED.company ILIKE 'company rating%'", query)
        self.assertIn("WHEN jobs.company = '' OR jobs.company ILIKE 'company rating%'", query)
        # A clean name must never downgrade: clean/other -> keeps old.
        self.assertIn("ELSE jobs.company", query)


def _mk_locator(page, selectors, table):
    """Build a fake locator whose async context resolves the FIRST selector
    found in `table`; mirrors first_visible() semantics for the patched
    company branch test above."""

    class _AwaitableLocator:
        def __init__(self, text: str | None):
            self._text = text

        def __await__(self):
            async def _resolve():
                return None if self._text is None else FakeLocatorLike(self._text)

            return _resolve().__await__()

    class FakeLocatorLike:
        def __init__(self, text: str):
            self._text = text

        async def count(self):
            return 1

        async def inner_text(self, timeout=None):
            return self._text

    if not selectors:
        return _AwaitableLocator(None)
    found = selectors[0] if selectors[0] in table else None
    return _AwaitableLocator(None) if found is None else _AwaitableLocator(table[found])


class TestRun609AuditDecisionPrecedence(unittest.IsolatedAsyncioTestCase):
    """Run 609 forensics -> fix:

    run_audits upserts one row per (run, platform, job_id), and a later pass
    re-seeing the same job (second profile, review-retry pass, cross-platform
    dedupe) used to overwrite a real decision (applied / needs_review / failed)
    with a skip row — techolution 'AI Python Developer / Python AI Engineer'
    was needs_review in applications but showed 'duplicate cross-platform' in
    the audit. The upsert must preserve decision outcomes over skip writes
    while letting a later decision (failed -> applied) supersede.
    """

    # The decision-outcome set shared by every guard clause in the UPSERT.
    DECISIONS = "'applied', 'already_applied', 'external', 'needs_review', 'failed'"

    async def _captured_query(self) -> str:
        from unittest.mock import AsyncMock

        from naukri_agent.db.repository import Repository

        pool = AsyncMock()
        await Repository(pool).record_audits(
            run_id=609,
            platform="linkedin",
            rows=[{"job_id": "linkedin-1", "outcome": "skipped", "filter_reason": "duplicate"}],
        )
        return pool.executemany.await_args.args[0]

    async def test_skip_write_never_downgrades_decision_outcome(self):
        query = await self._captured_query()
        # outcome guard: existing decision + incoming skip must keep existing
        self.assertIn(
            f"run_audits.outcome IN ({self.DECISIONS})\n                             AND EXCLUDED.outcome NOT IN ({self.DECISIONS})",
            query,
        )
        # reason + detail must stay consistent with the preserved outcome
        self.assertIn("THEN run_audits.filter_reason", query)
        self.assertIn("THEN run_audits.detail", query)

    async def test_scraped_write_still_cannot_clobber_any_decision(self):
        query = await self._captured_query()
        # legacy scrape-shield: a scrape write keeps the existing reason
        self.assertIn("WHEN EXCLUDED.outcome = 'scraped'\n                         THEN run_audits.filter_reason", query)

    async def test_decision_writes_still_supersede_each_other_and_skips(self):
        query = await self._captured_query()
        # every decision-preserving CASE ends with "ELSE EXCLUDED..." so the
        # final-wins semantics survive for applied/needs_review/failed swaps
        # and for skip->skip detail refinement.
        self.assertIn("ELSE EXCLUDED.outcome END", query)
        self.assertIn("ELSE EXCLUDED.filter_reason END", query)


class TestPersonScopedAnswers(unittest.IsolatedAsyncioTestCase):
    """Person-scoped answer policy (2026-10-26, user-approved): screening
    questions are candidate facts — both profiles answer for the same
    human. A resolution recorded under one profile must (a) auto-answer the
    same question re-encountered under the other profile instead of parking
    a duplicate for review, and (b) be promoted to the answer KB as a global
    (profile=NULL) row so both profiles' answer engines can serve it
    directly. Same-profile rows win ties so a deliberate per-profile
    override is never silently shadowed."""

    _CROSS_ROW: ClassVar = {
        "id": 7,
        "question": "Are you willing to relocate to Gurgaon?",
        "answer": "Yes, within 2 months",
        "profile": "AI / Python Engineer",
    }

    def _repo(self, resolved_rows=None, fetchrows=None):
        from unittest.mock import AsyncMock

        from naukri_agent.db.repository import Repository

        pool = AsyncMock()
        pool.fetch = AsyncMock(
            return_value=resolved_rows if resolved_rows is not None else []
        )
        pool.execute = AsyncMock()
        pool.executemany = AsyncMock()
        if fetchrows is None:
            pool.fetchrow = AsyncMock(return_value=None)
        else:
            pool.fetchrow = AsyncMock(side_effect=fetchrows)
        return Repository(pool), pool

    async def test_cross_profile_match_auto_resolves_without_parking(self):
        repo, pool = self._repo([self._CROSS_ROW])
        await repo.queue_question_for_review(
            "Full Stack (Node.js)",
            "are you willing to relocate to gurgaon?",
            "radio",
            [],
            job_id="j1",
        )
        first_sql = pool.execute.await_args_list[0].args[0]
        self.assertIn("TRUE,'auto-fuzzy',1", first_sql)
        # A pending review row must NOT have been created.
        pool.fetchrow.assert_not_called()

    async def test_cross_profile_match_promotes_global_kb_row(self):
        repo, pool = self._repo([self._CROSS_ROW])
        await repo.queue_question_for_review(
            "Full Stack (Node.js)",
            "are you willing to relocate to gurgaon?",
            "radio",
            [],
            job_id="j1",
        )
        kb_sql = pool.execute.await_args_list[1].args[0]
        self.assertIn("VALUES (NULL, $1, $2, 20, 'auto-fuzzy')", kb_sql)

    async def test_same_profile_row_wins_tie_over_cross_profile(self):
        same = dict(self._CROSS_ROW)
        same.update(id=8, answer="No notice required",
                    profile="Full Stack (Node.js)")
        cross = dict(self._CROSS_ROW)
        cross.update(answer="30 days notice")
        repo, pool = self._repo([cross, same])
        await repo.queue_question_for_review(
            "Full Stack (Node.js)",
            "are you willing to relocate to gurgaon?",
            "radio",
            [],
            job_id="j1",
        )
        # Both rows match the question exactly; the same-profile row must win.
        auto_args = pool.execute.await_args_list[0].args
        self.assertIn("No notice required", auto_args)

    async def test_human_resolution_promotes_global_kb_row(self):
        row = dict(self._CROSS_ROW)
        row.update(question="Are you comfortable working from office in Gurgaon?")
        repo, pool = self._repo([row], fetchrows=[{**row}])
        ok = await repo.resolve_review(7, "Yes, Gurgaon is fine")
        self.assertTrue(ok)
        exec_call = pool.execute.await_args_list[0]
        self.assertIn("VALUES (NULL, $1, $2, 10, 'human')", exec_call.args[0])
        self.assertEqual(
            "yes, gurgaon is fine", str(exec_call.args[2]).lower()
        )

    async def test_human_resolution_cascades_cross_profile_pending(self):
        row = {
            "id": 11,
            "question": "Can you join within 30 days?",
            "answer": None,
            "profile": "AI / Python Engineer",
        }
        pending_other = {
            "id": 12,
            "question": "can you join within 30 days?",
            "profile": "Full Stack (Node.js)",
        }
        repo, pool = self._repo(
            fetchrows=[
                {"profile": row["profile"], "question": row["question"]},
                {"question_kind": "radio", "options": None},
            ]
        )
        # 1st fetch: cascade scan (person-wide); 2nd fetch: cross-dup sweep.
        from unittest.mock import AsyncMock

        pool.fetch = AsyncMock(side_effect=[[pending_other], []])
        ok = await repo.resolve_review(11, "Yes")
        self.assertTrue(ok)
        cascade_execs = [
            e for e in pool.execute.await_args_list
            if "resolved_by = 'auto-cascade'" in e.args[0]
        ]
        # The pending row under the OTHER profile must have been auto-answered.
        self.assertEqual(cascade_execs[0].args[1], "Yes")
        self.assertEqual(cascade_execs[0].args[2], 12)

    async def test_cascade_kb_seed_is_global(self):
        row = {
            "id": 11,
            "question": "Do you have experience with MongoDB?",
            "answer": None,
            "profile": "AI / Python Engineer",
        }
        pending_other = {
            "id": 12,
            "question": "Do you have experience with MongoDB?",
            "profile": "Full Stack (Node.js)",
        }
        # 1st fetch: cascade scan (person-wide); 2nd fetch: cross-dup sweep.
        from unittest.mock import AsyncMock

        repo, pool = self._repo(
            fetchrows=[
                {"profile": row["profile"], "question": row["question"]},
                {"question_kind": "radio", "options": None},
            ]
        )
        pool.fetch = AsyncMock(side_effect=[[pending_other], []])
        await repo.resolve_review(11, "3 years")
        kb_sql = pool.execute.await_args_list[2].args[0]
        self.assertIn("VALUES (NULL, $1, $2, 15, 'auto-cascade')", kb_sql)

    # Placeholders used in every SQL statement must line up 1:1 with the args
    # passed. A statement that references $2 while only one arg is supplied
    # passes mocked-pool tests but explodes on real Postgres with
    # IndeterminateDatatypeError ('could not determine data type of
    # parameter $1') — exactly the production failure pull-request round of
    # 2026-10-26 (resolve_review auto-cascade scan used `id <> $2` with a
    # single arg). This validator keeps placeholder-numbering slips from
    # reaching the CPU pool again.
    _PLACEHOLDER_RE = re.compile(r"\$(\d)")

    def _check_placeholder_args(self, sql: str, args: tuple) -> None:
        used = sorted({int(m.group(1)) for m in self._PLACEHOLDER_RE.finditer(sql)})
        # ::$N casts are not a thing; a bare $N inside a string literal is
        # out of scope for this validator (pool SQL contains none).
        self.assertEqual(
            used,
            list(range(1, len(used) + 1)),
            f"gaps in placeholder numbering: {used}\n{sql}",
        )
        self.assertEqual(
            len(used),
            len(args),
            f"placeholders {used} vs {len(args)} args\n{sql}\nargs={args!r}",
        )

    def _drain_pool_calls(self, pool):
        calls = [(e.args[0], e.args[1:]) for e in pool.execute.await_args_list]
        calls += [(c.args[0], c.args[1:]) for c in pool.fetch.await_args_list]
        calls += [(c.args[0], c.args[1:]) for c in pool.fetchrow.await_args_list]
        calls += [
            (c.args[0], c.args[1:]) for c in pool.executemany.await_args_list
        ]
        return calls

    async def test_resolve_review_sql_placeholders_match_args(self):
        row = {
            "id": 11,
            "question": "Can you join within 30 days?",
            "answer": None,
            "profile": "AI / Python Engineer",
        }
        repo, pool = self._repo(
            fetchrows=[
                {"profile": row["profile"], "question": row["question"]},
                {"question_kind": "radio", "options": None},
            ]
        )
        cascade_scan = [{"id": 12, "question": "can you join within 30 days?",
                         "profile": "Full Stack (Node.js)"}]
        from unittest.mock import AsyncMock

        pool.fetch = AsyncMock(side_effect=[[cascade_scan[0]], []])
        await repo.resolve_review(11, "Yes")
        for sql, args in self._drain_pool_calls(pool):
            self._check_placeholder_args(sql, args)

    async def test_queue_review_sql_placeholders_match_args(self):
        from unittest.mock import AsyncMock

        repo, pool = self._repo([self._CROSS_ROW])
        pool.fetchrow = AsyncMock(return_value=None)
        await repo.queue_question_for_review(
            "Full Stack (Node.js)",
            "are you willing to relocate to gurgaon?",
            "radio",
            [],
            job_id="j1",
        )
        for sql, args in self._drain_pool_calls(pool):
            self._check_placeholder_args(sql, args)


class TestRun628CloudiQSAdditionalQuestions(unittest.TestCase):
    """Run 628 #392-#397: CloudiQS "3/4 pages Additional Questions" on the
    Full-Stack profile. Every answer is grounded in the persona config: agents
    built/deployed with Bedrock/LangGraph on AWS, 3 years full-stack
    experience, 2 years AI/LLM hands-on, expected CTC 7. A repeat run must
    resolve all six from config instead of queueing human review."""

    # (review id, question text, kind, options, expected answer)
    CASES: ClassVar = [
        (392, ("Apply to CloudiQS 3/4 pages Additional Questions Have you built "
              "and deployed AI agents using Amazon Bedrock, Bedrock AgentCore, "
              "LangGraph or similar frameworks?"),
         "radio", ["Yes", "No"], "Yes"),
        (393, ("Apply to CloudiQS 3/4 pages Additional Questions How many years "
              "of professional experience do you have in full-stack development "
              "using React, Next.js, Python or Node.js?"),
         "text", [], "3"),
        (394, ("Apply to CloudiQS 3/4 pages Additional Questions How many years "
              "of hands-on experience do you have developing applications on "
              "AWS?"),
         "text", [], "2"),
        (395, ("Apply to CloudiQS 3/4 pages Additional Questions Do you have "
              "hands-on experience developing backend APIs using Python, "
              "FastAPI or Node.js?"),
         "radio", ["Yes", "No"], "Yes"),
        (396, ("Apply to CloudiQS 3/4 pages Additional Questions Have you worked "
              "with AI technologies such as LLMs, RAG, MCP or multi-agent "
              "orchestration?"),
         "radio", ["Yes", "No"], "Yes"),
        (397, ("Apply to CloudiQS 3/4 pages Additional Questions What are your "
              "salary expectations?"),
         "text", [], "7"),
    ]

    def _fs_eng(self):
        from naukri_agent.core.answers import AnswerEngine

        cfg = AgentConfig.load()
        prof = next(p for p in cfg.profiles if p.name == "Full Stack / Web Developer")
        return AnswerEngine(
            kb=[(k, v) for k, v in cfg.answers.items()],
            profile_answers=dict(prof.answers),
            strict=True,
            experience=cfg.experience_for(prof),
        )

    def test_cloudiqs_questions_resolve_from_config(self):
        from naukri_agent.core.models import ScreeningQuestion

        eng = self._fs_eng()
        for rid, text, kind, options, expected in self.CASES:
            with self.subTest(review=rid):
                r = eng.resolve(
                    ScreeningQuestion(text=text, kind=kind, options=list(options))
                )
                self.assertIsNotNone(r, f"#{rid} unresolved")
                self.assertEqual(r.value, expected, f"#{rid}")
                # Must be answered by our own config keys, never a KB fallback.
                self.assertEqual(r.source, "profile", f"#{rid} matched wrong source")


class TestRun631AiPythonQuestions(unittest.TestCase):
    """Run 631 #398-#402: user-confirmed screening answers on the AI/Python
    profile. #398 is a Naukri reco C# question; #399/#400/#402 come from the
    iNextLabs LinkedIn flow (linkedin-4484934350), whose stored texts carry the
    "Apply to iNextLabs 3/5 pages" prefix (and #402 is LPW's garbled radio
    label). Grounding: C# = 0 (the profile's 2 AI years do not extend to C#);
    Conversational AI and Voice AI share those same 2 AI years. The garbled
    location control is scoped to iNextLabs."""

    # (review id, question text, kind, options, expected answer)
    CASES: ClassVar = [
        (398, "How Many Years of Experience on C#", "unknown", [], "0"),
        (399, ("Apply to iNextLabs 3/5 pages Additional Questions How many years "
              "of work experience do you have with Conversational AI?"),
         "text", [], "2"),
        (400, ("How many years of experience do you currently have in Voice AI "
              "applications?"),
         "text", [], "2"),
        (402, ("(Chennai/Coimbatore)* Yes No This field is required Back Next "
              "0 notifications"),
         "radio", ["Yes", "No"], "Yes"),
    ]

    def _ai_eng(self):
        from naukri_agent.core.answers import AnswerEngine

        cfg = AgentConfig.load()
        prof = next(p for p in cfg.profiles if p.name == "AI / Python Engineer")
        return AnswerEngine(
            kb=[(k, v) for k, v in cfg.answers.items()],
            profile_answers=dict(prof.answers),
            strict=True,
            experience=cfg.experience_for(prof),
            job_screening_answers=prof.job_screening_answers,
        )

    def test_run631_questions_resolve_from_config(self):
        from naukri_agent.core.models import ScreeningQuestion

        eng = self._ai_eng()
        for rid, text, kind, options, expected in self.CASES:
            with self.subTest(review=rid):
                r = eng.resolve(
                    ScreeningQuestion(text=text, kind=kind, options=list(options)),
                    job_id="linkedin-4484934350" if rid == 402 else "",
                )
                self.assertIsNotNone(r, f"#{rid} unresolved")
                self.assertEqual(r.value, expected, f"#{rid}")
                # Must be answered by our own config keys, never a KB fallback.
                self.assertEqual(r.source, "profile", f"#{rid} matched wrong source")

    def test_conversational_ai_does_not_leak_to_python_years(self):
        """Guard: the pre-existing LinkedIn Python-years key must not answer
        the Conversational AI question via fuzzy proximity."""
        from naukri_agent.core.models import ScreeningQuestion

        eng = self._ai_eng()
        r = eng.resolve(ScreeningQuestion(
            text="How many years of work experience do you have with Conversational AI?",
            kind="text",
        ))
        self.assertIsNotNone(r)
        self.assertEqual(r.value, "2")


if __name__ == "__main__":
    unittest.main()





class TestTenureAnswerUnits(unittest.TestCase):
    def test_matched_role_tenure_fallback_and_units(self):
        from naukri_agent.core.answers import AnswerEngine, ExperienceAnswers
        from naukri_agent.core.models import ScreeningQuestion

        engine = AnswerEngine([], experience=ExperienceAnswers(
            total_years=3, default_years=1, skills={"python": 3, "cobol": 0},
        ))
        cases = [
            ("How many years have you worked with Temporal?", [], None),
            ("How many months of experience with Temporal?", [], None),
            ("How many months of experience with Python?", [], "36"),
            ("How many years of experience with Temporal?", ["1 month", "1 year"], None),
            ("How many years of experience with Temporal?", ["Less than 1 year", "1 to 2 years"], None),
            ("Do you have at least 1 year of experience with Temporal?", ["Yes", "No"], None),
            ("Do you have more than 1 year of experience with Temporal?", ["Yes", "No"], None),
            ("Do you have at least 12 months of experience with Temporal?", ["Yes", "No"], None),
            ("Do you have 1 year of experience with Temporal?", ["Yes", "No"], None),
            ("How much experience do you have in months with Python?", [], "36"),
            ("Do you have more than 2 years of experience?", ["Yes", "No"], "Yes"),
            ("Do you have at least 1 year of experience with Cobol?", ["Yes", "No"], "No"),
        ]
        for text, options, expected in cases:
            with self.subTest(text=text, options=options):
                kind = "radio" if options else "text"
                answer = engine.resolve(ScreeningQuestion(text, kind, options))
                if expected is None:
                    self.assertIsNone(answer)
                else:
                    self.assertIsNotNone(answer)
                    self.assertEqual(answer.value, expected)

    def test_cutshort_offer_ranges_use_configured_target(self):
        from naukri_agent.core.answers import AnswerEngine
        from naukri_agent.core.models import ScreeningQuestion

        engine = AnswerEngine([], profile_answers={"expected ctc": "7"})
        options = ["Yes, this works", "No, this does not work"]
        for low, high, expected in [(10, 30, options[0]), (4, 6, options[1]), (12, 25, options[0])]:
            with self.subTest(low=low, high=high):
                question = ScreeningQuestion(
                    f"This job offers around ₹{low}L - ₹{high}L / yr. Does this work for you?",
                    "radio",
                    options,
                )
                answer = engine.resolve(question)
                self.assertIsNotNone(answer)
                self.assertEqual(answer.value, expected)


class TestPlatformDryRunRegressions(unittest.IsolatedAsyncioTestCase):
    async def test_linkedin_recognizes_current_feed_and_rejects_checkpoint(self):
        from unittest.mock import AsyncMock, MagicMock, patch
        from naukri_agent.platforms import linkedin

        page = MagicMock(url="https://www.linkedin.com/feed/")
        with patch.object(linkedin, "first_visible", new=AsyncMock(return_value=object())) as visible:
            self.assertTrue(await linkedin.linkedin_signed_in(page))
            self.assertIn("/messaging/", visible.await_args.args[1][0])
            page.url = "https://www.linkedin.com/checkpoint/challenge"
            self.assertFalse(await linkedin.linkedin_signed_in(page))
            visible.assert_awaited_once()

    async def test_naukri_shell_is_distinct_from_explicit_empty_feed(self):
        from unittest.mock import AsyncMock, MagicMock, patch
        from playwright.async_api import TimeoutError
        from naukri_agent.naukri import search

        page = MagicMock()
        page.goto = AsyncMock(return_value=MagicMock(status=200))
        page.wait_for_selector = AsyncMock(side_effect=TimeoutError("no cards"))
        with (
            patch.object(search, "dismiss_overlays", new=AsyncMock()),
            patch.object(search, "scroll_page", new=AsyncMock()),
            patch.object(search, "first_visible", new=AsyncMock(return_value=None)) as empty,
        ):
            with self.assertRaises(search.TransientPageError):
                await search.JobSearcher(page)._goto_recommended()
            empty.return_value = object()
            await search.JobSearcher(page)._goto_recommended()


class TestNaukriDetailReadiness(unittest.IsolatedAsyncioTestCase):
    async def test_missing_description_blocks_native_apply(self):
        from unittest.mock import AsyncMock, MagicMock, patch
        from naukri_agent.core.models import ApplicationStatus
        from naukri_agent.core.run_policy import RunPolicy
        from naukri_agent.naukri.apply import ApplyEngine

        page = MagicMock()
        artifacts = MagicMock(capture_failure=AsyncMock(return_value=None))
        engine = ApplyEngine(
            page, MagicMock(), artifacts,
            policy=RunPolicy(dry_run=False, side_effects_enabled=True),
        )
        job = Job(job_id="reco-123456", title="Backend Developer", company="Example", url="https://www.naukri.com/job-listings-123456")
        with (
            patch.object(engine, "_open_job", new=AsyncMock()),
            patch.object(engine, "_state", new=AsyncMock(return_value="easy_apply")),
            patch.object(engine, "enrich", new=AsyncMock(return_value=False)),
            patch.object(engine, "_submit", new=AsyncMock()) as submit,
        ):
            outcome = await engine.apply(job, "Secondary", pre_submit_check=MagicMock())
        self.assertEqual(outcome.status, ApplicationStatus.FAILED)
        self.assertIn("job description did not load", outcome.detail)
        submit.assert_not_awaited()


class TestWellfoundApplicationEvidence(unittest.TestCase):
    def test_job_identity_requires_exact_id_and_wellfound_host(self):
        from naukri_agent.platforms.wellfound import _wellfound_job_page

        job_id = "wellfound-123"
        self.assertTrue(_wellfound_job_page("https://wellfound.com/jobs/123-title?src=search", job_id))
        self.assertFalse(_wellfound_job_page("https://wellfound.com/jobs/1234-title", job_id))
        self.assertFalse(_wellfound_job_page("https://wellfound.com/jobs/applied", job_id))
        self.assertFalse(_wellfound_job_page("https://wellfound.com.example/jobs/123-title", job_id))

    def test_only_compensation_span_feeds_salary_parser(self):
        from naukri_agent.naukri.parser import parse_salary_lpa
        from naukri_agent.platforms.wellfound import _INR_COMPENSATION

        card = "Frontend Engineer • 3 years • ₹10L – ₹20L • 0.5% equity • posted 2 days ago"
        match = _INR_COMPENSATION.search(card)
        self.assertIsNotNone(match)
        self.assertEqual(parse_salary_lpa(match.group()), (10.0, 20.0))
        self.assertIsNone(_INR_COMPENSATION.search("3 years • salary undisclosed • 0.5% equity"))


class TestWellfoundDetailExperience(unittest.IsolatedAsyncioTestCase):
    async def test_dialog_experience_rechecks_configured_gate_before_submit(self):
        from unittest.mock import AsyncMock, MagicMock, patch
        from naukri_agent.core.models import ApplicationStatus, FilterDecision, SkipReason
        from naukri_agent.core.run_policy import RunPolicy
        from naukri_agent.platforms import wellfound

        job = Job("wellfound-123", "Python Developer", "Example", "https://wellfound.com/jobs/123-title",
                  description="Build Python APIs", min_experience=1)
        platform = object.__new__(wellfound.WellfoundPlatform)
        platform.page = MagicMock(url=job.url, goto=AsyncMock(), evaluate=AsyncMock(return_value=""))
        platform.page.locator.return_value.first = MagicMock(count=AsyncMock(return_value=1),
            inner_text=AsyncMock(return_value="Experience: 3+ years"))
        platform.policy = RunPolicy(dry_run=False, side_effects_enabled=True)
        platform._metrics = None
        platform._application_state = AsyncMock(return_value=("open", None))
        platform._read_description = AsyncMock(return_value=True)
        platform._profile_must_skills = MagicMock(return_value=[])
        apply = MagicMock(click=AsyncMock(), is_enabled=AsyncMock(return_value=True))
        observed = []

        def check(candidate):
            observed.append(candidate.min_experience)
            return FilterDecision(candidate.min_experience <= 2, SkipReason.FILTER_EXPERIENCE, "Configured ceiling is 2")

        with patch.object(wellfound, "first_visible", new=AsyncMock(side_effect=[apply, None])), \
             patch.object(wellfound, "human_pause", new=AsyncMock()):
            outcome = await platform.apply_to_job(job, "Example", pre_submit_check=check)
        self.assertEqual(observed, [1, 3])
        self.assertEqual(outcome.status, ApplicationStatus.SKIPPED)
        self.assertEqual(outcome.reason, SkipReason.FILTER_EXPERIENCE)

    async def test_stated_tenure_replaces_title_imputation(self):
        from unittest.mock import AsyncMock, MagicMock, patch
        from naukri_agent.platforms import wellfound

        platform = object.__new__(wellfound.WellfoundPlatform)
        platform.page = MagicMock()
        node = MagicMock(inner_text=AsyncMock(return_value="Experience required: 2+ years of full-stack experience"))
        job = Job(
            job_id="wellfound-123", title="Senior MERN Stack Developer", company="Example",
            url="https://wellfound.com/jobs/123-title", min_experience=5, max_experience=10,
            experience_imputed=True,
        )
        with patch.object(wellfound, "first_visible", new=AsyncMock(return_value=node)):
            self.assertTrue(await platform._read_description(job))
        self.assertEqual((job.min_experience, job.max_experience), (2.0, None))
        self.assertFalse(job.experience_imputed)


class TestCutshortDetailGate(unittest.IsolatedAsyncioTestCase):
    async def test_full_description_experience_blocks_card_before_apply(self):
        from unittest.mock import AsyncMock, MagicMock, patch
        from naukri_agent.core.models import ApplicationStatus, FilterDecision, SkipReason
        from naukri_agent.core.run_policy import RunPolicy
        from naukri_agent.platforms import cutshort

        url = "https://cutshort.io/job/python-example"
        detail = MagicMock(url=url, goto=AsyncMock(), close=AsyncMock())
        page = MagicMock()
        page.context.new_page = AsyncMock(return_value=detail)
        description = MagicMock(inner_text=AsyncMock(
            return_value="Minimum 4 years of professional software development experience, primarily using Python."
        ))
        platform = object.__new__(cutshort.CutshortPlatform)
        platform.page = page
        platform.policy = RunPolicy(dry_run=False, side_effects_enabled=True)
        platform._cloudflare_wall = AsyncMock(return_value=False)
        job = Job(job_id="cutshort-example", title="Python Developer", company="Example", url=url, min_experience=2)

        def check(candidate):
            self.assertEqual(candidate.min_experience, 4)
            return FilterDecision(False, SkipReason.FILTER_EXPERIENCE, "requires 4 years")

        with patch.object(cutshort, "first_visible", new=AsyncMock(side_effect=[None, description])):
            outcome = await platform.apply_to_job(job, "Cutshort", pre_submit_check=check)
        self.assertEqual(outcome.status, ApplicationStatus.SKIPPED)
        self.assertEqual(outcome.reason, SkipReason.FILTER_EXPERIENCE)
        detail.close.assert_awaited_once()
        page.locator.assert_not_called()

class TestCutshortConversationReceipt(unittest.IsolatedAsyncioTestCase):
    async def test_thread_receipt_requires_same_thread_and_exact_job_link(self):
        from unittest.mock import AsyncMock, MagicMock, patch
        from naukri_agent.platforms import cutshort

        thread_url = "https://cutshort.io/profile/conversations/candidate?thread=abc"
        job_url = "https://cutshort.io/job/python-abc"
        thread = MagicMock(url=thread_url, goto=AsyncMock(), close=AsyncMock())
        page = MagicMock()
        page.context.new_page = AsyncMock(return_value=thread)
        platform = object.__new__(cutshort.CutshortPlatform)
        platform.page = page
        link = MagicMock(get_attribute=AsyncMock(return_value=job_url))
        with patch.object(cutshort, "first_visible", new=AsyncMock(return_value=link)):
            self.assertTrue(await platform._verify_job_conversation(thread_url, job_url))
            link.get_attribute.return_value = "https://cutshort.io/job/python-other"
            self.assertFalse(await platform._verify_job_conversation(thread_url, job_url))
            link.get_attribute.return_value = job_url
            thread.url = "https://cutshort.io/profile/candidate-conversations?thread=other"
            self.assertFalse(await platform._verify_job_conversation(thread_url, job_url))
        self.assertEqual(thread.close.await_count, 3)


class TestCutshortMessagesSweep(unittest.IsolatedAsyncioTestCase):
    def test_missing_full_stack_mapping_does_not_use_ai_resume(self):
        from types import SimpleNamespace
        from naukri_agent.platforms import cutshort

        config = SimpleNamespace(profiles=[
            SimpleNamespace(enabled=True, name="AI / Python Engineer", resume_file="ai.pdf"),
        ])
        job = Job("cutshort-fs", "MERN Stack Developer", "Example", "https://cutshort.io/job/example")
        with patch.object(cutshort.AgentConfig, "load", return_value=config):
            self.assertEqual(cutshort._track_resume_for(job), (None, "Full Stack Engineer"))

    async def test_preselected_unique_agency_thread_keeps_verified_job_link(self):
        from naukri_agent.platforms.cutshort import CutshortPlatform

        platform = object.__new__(CutshortPlatform)
        platform.page = MagicMock()
        pane = platform.page.locator.return_value.filter.return_value.first
        platform.page.locator.return_value.filter.return_value.count = AsyncMock(return_value=1)
        href = "/job/agency-role-AbCd1234"
        pane.evaluate = AsyncMock(return_value={"text": "workwise for job ai engineer", "href": href})
        link = pane.get_by_role.return_value
        link.count = AsyncMock(return_value=1)
        link.first.get_attribute = AsyncMock(return_value=href)

        actual_pane, actual_href = await platform._resolve_message_pane(
            "For job AI Engineer", "undefined", prev_href=href, unique_row_title=True,
        )
        self.assertIs(actual_pane, pane)
        self.assertEqual(actual_href, href)

    def test_python_track_and_resume_label_keep_tracks_distinct(self):
        from naukri_agent.platforms.cutshort import _resume_label_pattern, _track_resume_for

        job = Job("cutshort-python", "Python developer", "Example", "https://cutshort.io/job/example")
        path, track = _track_resume_for(job)
        self.assertEqual(track, "AI / Python Engineer")

        # Complex Python titles must map to AI / Python Engineer
        for py_title in [
            "Senior Backend Developer (Python) - 3-6 years",
            "Python / Django Developer",
            "Django Developer",
            "Backend Engineer (Go / Python / Java)",
        ]:
            _, py_track = _track_resume_for(Job("cutshort-py", py_title, "Ex", "https://cutshort.io/job/ex"))
            self.assertEqual(py_track, "AI / Python Engineer", f"Failed for {py_title}")

        # Pure web / frontend / fullstack roles without Python/AI map to Full Stack
        full_stack, fs_track = _track_resume_for(Job("cutshort-fs", "FullStack Developer", "Ex", "https://cutshort.io/job/ex"))
        self.assertEqual(fs_track, "Full Stack Engineer")

        self.assertTrue(_resume_label_pattern(full_stack).fullmatch(full_stack.stem + "_X9aB.pdf"))
        self.assertTrue(_resume_label_pattern(full_stack).fullmatch(full_stack.stem.rstrip("_") + "_X9aB"))
        self.assertIsNone(_resume_label_pattern(path).fullmatch(full_stack.stem.rstrip("_") + "_X9aB"))

    async def test_one_thread_with_multiple_failed_forms_counts_once(self):
        from naukri_agent.platforms import cutshort

        platform = object.__new__(cutshort.CutshortPlatform)
        platform.page = MagicMock()
        platform.answers = MagicMock()
        platform.artifacts = MagicMock(dump_html=AsyncMock())
        platform.questionnaire_stats = dict(checked=0, submitted=0, already_submitted=0, unconfirmed=0)
        pane = MagicMock()
        scopes = [MagicMock(is_visible=AsyncMock(return_value=True)) for _ in range(3)]
        pane.locator.return_value.all = AsyncMock(return_value=scopes)
        for scope in scopes:
            scope.locator.return_value.count = AsyncMock(return_value=0)
        scopes[0].locator.return_value.count.return_value = 1
        chatbot = MagicMock(
            run=AsyncMock(return_value=(False, 0, "invalid form")),
            submitted=False, already_submitted=False, unanswered=[],
        )
        with patch.object(cutshort, "CutshortChatbot", return_value=chatbot) as bot_factory:
            await platform._answer_current_chat(pane, "example", [], False)

        self.assertEqual(bot_factory.call_count, 2)
        self.assertEqual(platform.questionnaire_stats, dict(checked=1, submitted=0, already_submitted=1, unconfirmed=1))

    def test_one_day_window_requires_a_verifiable_age(self):
        from naukri_agent.platforms.cutshort import CutshortPlatform

        age = CutshortPlatform._message_age_hours
        self.assertLess(age("23 hours ago"), 24)
        self.assertEqual(age("a day ago"), 24)
        self.assertGreater(age("2 days ago"), 24)
        self.assertIsNone(age("yesterday"))
        self.assertIsNone(age(""))

    async def test_scan_continues_after_failed_row_and_has_no_count_cap(self):
        from naukri_agent.platforms import cutshort

        platform = object.__new__(cutshort.CutshortPlatform)
        platform.page = MagicMock()
        platform.questionnaire_stats = dict(stale=0, unknown_age=0, unconfirmed=0, incomplete=0)
        platform._answer_current_chat = AsyncMock(return_value=False)
        pane = MagicMock()
        pane.filter.return_value = pane
        pane.get_by_text.return_value.get_attribute = AsyncMock(return_value="/job/example")
        platform.page.locator.return_value = pane
        panel = MagicMock()
        rows = panel.locator.return_value

        by_title = {}

        def make_row(index, age, questionnaire=False):
            title = f"For job Engineer {index}"
            row = MagicMock(click=AsyncMock())
            row.filter.return_value = row
            by_title[title] = row
            return dict(title=title, company="Example", age=age, questionnaire=questionnaire), row

        recent = [make_row(i, "23 hours ago") for i in range(66)]
        recent[0][1].click.side_effect = RuntimeError("row did not open")
        stale, stale_row = make_row(100, "2 days ago")
        unknown, unknown_row = make_row(101, "yesterday")
        tagged, tagged_row = make_row(102, "2 days ago", True)
        platform.page.get_by_text.side_effect = lambda text, **_: text
        rows.filter.side_effect = lambda *, has: by_title[has]
        rows.evaluate_all = AsyncMock(return_value=[*(data for data, _ in recent), tagged, stale, unknown])
        rows.count = AsyncMock(return_value=len(recent) + 3)
        rows.last.evaluate = AsyncMock(return_value=False)

        processed = set()
        with patch.object(cutshort, "human_pause", new=AsyncMock()):
            await platform._scan_message_rows(panel, processed, [], None)

        self.assertEqual(platform._answer_current_chat.await_count, 66)
        recent[0][1].click.assert_awaited_once()
        stale_row.click.assert_not_called()
        unknown_row.click.assert_not_called()
        tagged_row.click.assert_awaited_once()
        self.assertEqual(platform.questionnaire_stats, dict(stale=1, unknown_age=1, unconfirmed=1, incomplete=0))

        self.assertEqual(rows.evaluate_all.await_count, 3)
        really_stale, really_stale_row = make_row(103, "4 days ago")
        really_stale_tagged, really_stale_tagged_row = make_row(104, "4 days ago", questionnaire=True)
        unparseable_old, unparseable_old_row = make_row(105, "15 Oct")
        fresh_tagged, fresh_tagged_row = make_row(106, "10 mins ago", questionnaire=True)
        rows.evaluate_all.return_value = [stale, unknown, really_stale, really_stale_tagged, unparseable_old, fresh_tagged]
        with patch.object(cutshort, "human_pause", new=AsyncMock()):
            await platform._scan_message_rows(panel, set(), [], None, pending=True)
        stale_row.click.assert_awaited_once()
        unknown_row.click.assert_awaited_once()
        really_stale_row.click.assert_not_called()
        really_stale_tagged_row.click.assert_not_called()
        unparseable_old_row.click.assert_not_called()
        fresh_tagged_row.click.assert_awaited_once()

    async def test_scan_stops_after_consecutive_stale_horizon(self):
        from naukri_agent.platforms import cutshort

        platform = object.__new__(cutshort.CutshortPlatform)
        platform.page = MagicMock()
        platform.questionnaire_stats = dict(stale=0, unknown_age=0, unconfirmed=0, incomplete=0)
        platform._answer_current_chat = AsyncMock(return_value=False)
        panel = MagicMock()
        rows = panel.locator.return_value

        by_title = {}
        def make_row(index, age, questionnaire=False):
            title = f"For job Horizon {index}"
            row = MagicMock(click=AsyncMock())
            row.filter.return_value = row
            by_title[title] = row
            return dict(title=title, company="Example", age=age, questionnaire=questionnaire), row

        stale_rows = [make_row(i, "4 days ago") for i in range(25)]
        beyond_row_data, beyond_row = make_row(999, "10 mins ago")
        platform.page.get_by_text.side_effect = lambda text, **_: text
        rows.filter.side_effect = lambda *, has: by_title[has]
        rows.evaluate_all = AsyncMock(return_value=[*(data for data, _ in stale_rows), beyond_row_data])
        rows.count = AsyncMock(return_value=26)
        rows.last.evaluate = AsyncMock(return_value=False)

        with patch.object(cutshort, "human_pause", new=AsyncMock()):
            await platform._scan_message_rows(panel, set(), [], None, pending=True)

        self.assertEqual(platform.questionnaire_stats["stale"], 20)
        beyond_row.click.assert_not_called()

    async def test_sweep_checks_new_application_then_waits_for_pending_rows(self):
        from naukri_agent.platforms import cutshort

        platform = object.__new__(cutshort.CutshortPlatform)
        platform.require_mutation = MagicMock()
        platform.page = MagicMock()
        job_url = "https://cutshort.io/job/example"
        thread_url = "https://cutshort.io/profile/candidate-conversations?thread=new"
        platform._applied_conversations = {job_url: thread_url}
        platform.page.goto = AsyncMock(side_effect=lambda url, **_: setattr(platform.page, "url", url))
        locator = platform.page.locator.return_value
        locator.first = locator
        locator.filter.return_value = locator
        locator.wait_for = AsyncMock()
        locator.get_attribute = AsyncMock(return_value="true")
        locator.get_by_text.return_value.get_attribute = AsyncMock(return_value="/job/example")
        events = []
        platform._answer_current_chat = AsyncMock(side_effect=lambda *a, **k: events.append("new") or True)
        platform._scan_message_rows = AsyncMock(
            side_effect=lambda *a, pending, seen_jobs, **k: events.append((pending, set(seen_jobs))),
        )
        ready = AsyncMock(side_effect=lambda *a, **k: events.append("loaded") or locator)
        with patch.object(cutshort, "first_visible", ready):
            await platform.handle_messages()
        self.assertEqual(events, ["new", "loaded", (True, {"/job/example"}), "loaded", (False, {"/job/example"})])


class TestProfileRankingPriorityAndExclusions(unittest.TestCase):
    """Ensure AI/Backend titles outrank adjacent families on Profile 1 without
    hard-blocking Python-overlapping backup roles, and ensure 0%-fit reporting/
    ERP/Airflow roles fail cleanly across both profiles."""

    def setUp(self):
        from naukri_agent.core.ranking import RankingEngine

        self.cfg = AgentConfig.load()
        self.fs_profile = next(p for p in self.cfg.profiles if "Full Stack" in p.name)
        self.ai_profile = next(p for p in self.cfg.profiles if "AI" in p.name)
        self.ai_ranker = RankingEngine(
            self.ai_profile.to_candidate_profile(self.cfg),
            rules=self.ai_profile.filters_for("recommended"),
        )

    def _job(self, job_id: str, title: str, description: str) -> Job:
        return Job(
            job_id=job_id,
            title=title,
            company="Test Corp",
            location="Bengaluru",
            url="https://example.com/job",
            platform="naukri",
            min_experience=1.0,
            max_experience=3.0,
            posted_days_ago=0,
            recommendation_tab="recommended",
            recommendation_position=3,
            description=description,
        )

    def test_ai_and_backend_outrank_adjacent_families_on_profile_1(self):
        ai_job = self._job(
            "ai-1",
            "AI Engineer",
            "Build LLM RAG pipelines with Python, FastAPI, LangGraph, and Qdrant.",
        )
        backend_job = self._job(
            "be-1",
            "Python Backend Developer",
            "Develop REST APIs using Python, FastAPI, PostgreSQL, and Redis.",
        )
        data_backup = self._job(
            "de-1",
            "Data Engineer",
            "Build Python ingestion pipelines with PostgreSQL, REST API, and Docker.",
        )
        cloud_backup = self._job(
            "cl-1",
            "Cloud Engineer",
            "Operate Python services on AWS EC2/S3 and Docker with PostgreSQL.",
        )
        poor_qa = self._job(
            "qa-1",
            "QA Engineer",
            "Manual regression and browser verification for enterprise portals.",
        )

        ranked = self.ai_ranker.rank_jobs(
            [poor_qa, cloud_backup, data_backup, backend_job, ai_job]
        )
        scores = {r.job.job_id: r.score for r in ranked}
        self.assertGreater(scores["ai-1"], scores["de-1"])
        self.assertGreater(scores["be-1"], scores["cl-1"])
        self.assertGreaterEqual(scores["de-1"], self.ai_profile.min_rank_score)
        self.assertLess(scores["qa-1"], self.ai_profile.min_rank_score)

    def test_reporting_erp_airflow_blocked_on_both_profiles(self):
        from naukri_agent.core.models import SkipReason

        for prof in (self.fs_profile, self.ai_profile):
            fe = FilterEngine(prof.filters_for("recommended"), prof.to_candidate_profile(self.cfg))
            for title in (
                "Workday Data Analyst",
                "Oracle OPERA Reporting / Data Analytics Specialist",
                "MIS Reporting Analyst",
                "Data Engineer - Apache Airflow",
            ):
                res = fe.evaluate_card(self._job("blk", title, ""))
                self.assertFalse(res.passed, f"{prof.name} must block {title!r}")

        ai_fe = FilterEngine(
            self.ai_profile.filters_for("recommended"),
            self.ai_profile.to_candidate_profile(self.cfg),
        )
        pyspark_de = self._job("de-spark", "Data Engineer", "")
        self.assertTrue(ai_fe.evaluate_card(pyspark_de).passed)
        pyspark_de.description = "Hands-on experience with PySpark and Databricks."
        self.assertEqual(ai_fe.evaluate_detail(pyspark_de).reason, SkipReason.FILTER_DESCRIPTION)

        python_de = self._job("de-py", "Data Engineer", "")
        self.assertTrue(ai_fe.evaluate_card(python_de).passed)
        python_de.description = "Build Python and FastAPI pipelines into PostgreSQL."
        self.assertTrue(ai_fe.evaluate_detail(python_de).passed)

    def test_previously_missed_title_aliases_score_above_50(self):
        from naukri_agent.core.ranking import RankingEngine

        fs_ranker = RankingEngine(
            self.fs_profile.to_candidate_profile(self.cfg),
            rules=self.fs_profile.filters_for("recommended"),
        )
        for title in (
            "Artificial Intelligence Engineer",
            "Forward Deployed Engineer",
            "Agentic Quality Engineer",
        ):
            card = Job(
                job_id=f"li-{title}",
                title=title,
                company="Startup",
                location="Bengaluru",
                url="https://example.com/job",
                platform="linkedin",
                min_experience=1.0,
                max_experience=3.0,
                posted_days_ago=0,
            )
            ranked = self.ai_ranker.rank_jobs([card])
            self.assertEqual(len(ranked), 1, f"{title!r} must pass filter")
            self.assertGreaterEqual(ranked[0].score, self.ai_profile.min_rank_score, title)

        for title in ("Node js Professional", "SDE 1 at A FinTech Company"):
            card = Job(
                job_id=f"nk-{title}",
                title=title,
                company="FinTech",
                location="Bengaluru",
                url="https://example.com/job",
                platform="naukri",
                min_experience=1.0,
                max_experience=3.0,
                posted_days_ago=0,
            )
            ranked = fs_ranker.rank_jobs([card])
            self.assertEqual(len(ranked), 1, f"{title!r} must pass filter")
            self.assertGreaterEqual(ranked[0].score, self.fs_profile.min_rank_score, title)

