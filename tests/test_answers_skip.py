"""
Skip-only option sets (run 469 reviews #31/#34): a radio whose only option
is "Skip this question" must resolve to Skip, not queue a human review.
No browser or DB needed.
"""
import unittest

from naukri_agent.core.answers import AnswerEngine, ExperienceAnswers
from naukri_agent.core.filters import FilterEngine, FilterRules, Job, impute_seniority
from naukri_agent.core.models import ScreeningQuestion, SkipReason
from naukri_agent.core.ranking import CandidateProfile

# Geography tests supply their own home city fixture; production always
# passes `candidate.location` from config.
_HOME = "Bengaluru, India"


def _engine() -> AnswerEngine:
    return AnswerEngine(
        kb=[],
        profile_answers={},
        strict=True,
        home_location=_HOME,
        experience=ExperienceAnswers(
            total_years=3.0,
            default_years=2.0,
            multi_skill_strategy="max",
            skills={"full stack": 3.0, "python": 2.0, "django": 2.0,
                    "fastapi": 2.0, "java": 0.0, "dsa": 3.0,
                    "data structures": 3.0, "algorithms": 3.0,
                    "langgraph": 2.0, "rag": 2.0, "llm": 2.0},
        ),
    )


class TestSkipOnlyOptions(unittest.TestCase):
    def test_tenure_question_with_only_skip_resolves(self):
        """Exact shape of review #34."""
        q = ScreeningQuestion(
            text="How many year of experience you have as Full Stack Developer?",
            kind="radio",
            options=["Skip this question"],
        )
        res = _engine().resolve(q)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "Skip this question")
        self.assertEqual(res.source, "option-match-skip")

    def test_real_options_still_win_over_skip(self):
        q = ScreeningQuestion(
            text="How many years of experience do you have in Python?",
            kind="radio",
            options=["0-1 years", "2-3 years", "Skip this question"],
        )
        res = _engine().resolve(q)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "2-3 years")

    def test_none_of_the_above_is_not_skip(self):
        """Unknown tenure needs review even when a low numeric band is offered."""
        q = ScreeningQuestion(
            text="How many years of experience do you have in Cobol?",
            kind="radio",
            options=["0-1 years", "None of the above"],
        )
        res = _engine().resolve(q)
        self.assertIsNone(res)


class TestTenureFramings(unittest.TestCase):
    """Sweep 2026-09-30: recruiter reframings must resolve from the map —
    no per-phrasing config entries needed."""

    def _resolve(self, text, options=None):
        return _engine().resolve(ScreeningQuestion(
            text=text, kind="radio", options=options or []))

    def test_how_long_worked_known_skill(self):
        res = self._resolve("How long have you worked with FastAPI?")
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "2")

    def test_how_long_worked_unknown_skill_reviews(self):
        res = self._resolve("How long have you worked with Cobol?")
        self.assertIsNone(res)

    def test_number_of_years_framing(self):
        res = self._resolve("Number of years working as a Python developer?")
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "2")

    def test_experienced_in_known_skill_yes(self):
        res = self._resolve("Are you experienced in Django?", ["Yes", "No"])
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "Yes")

    def test_experienced_in_unknown_skill_reviews(self):
        res = self._resolve("Are you experienced in Cobol?", ["Yes", "No"])
        self.assertIsNone(res)

    def test_experienced_in_zero_skill_no(self):
        res = self._resolve("Are you experienced in Java?", ["Yes", "No"])
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "No")

    def test_bare_years_unknown_skill_reviews(self):
        """No experience-word + unknown skill: never inherit a default."""
        res = self._resolve("3 years with Cobol?")
        self.assertIsNone(res)

    def test_built_langgraph_yes(self):
        """Run 504 shape: built/deployed framings resolve from the map."""
        res = _engine().resolve(ScreeningQuestion(
            text="Have you built and deployed multi-step AI agent workflows using LangGraph in production?",
            kind="radio", options=["Yes", "No"]))
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "Yes")

    def test_built_unknown_skill_reviews(self):
        res = _engine().resolve(ScreeningQuestion(
            text="Have you built data pipelines with Cobol?",
            kind="radio", options=["Yes", "No"]))
        self.assertIsNone(res)

    def test_built_zero_skill_no(self):
        res = _engine().resolve(ScreeningQuestion(
            text="Have you deployed Java microservices?",
            kind="radio", options=["Yes", "No"]))
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "No")


class TestTenureShortfall(unittest.TestCase):
    """Review #38: 3y vs options 4/4+ — no honest selection exists, so the
    JOB skips instead of queueing a human to pick a lie."""

    def _engine(self):
        return AnswerEngine(
            kb=[],
            profile_answers={"relevant experience": "3"},
            strict=True,
            experience=ExperienceAnswers(
                total_years=3.0, default_years=2.0,
                skills={"full stack": 3.0},
            ),
        )

    def _q(self, text, options):
        from naukri_agent.core.models import ScreeningQuestion
        return ScreeningQuestion(text=text, kind="radio", options=options)

    def test_shortfall_detected(self):
        eng = self._engine()
        detail = eng.tenure_shortfall(self._q(
            "How many year of experience you have as Full Stack Developer?",
            ["4 Yrs", "4+ Yrs"]))
        self.assertIsNotNone(detail)
        assert detail is not None
        self.assertIn("4", detail)

    def test_no_shortfall_when_option_fits(self):
        eng = self._engine()
        self.assertIsNone(eng.tenure_shortfall(self._q(
            "How many years of experience in Full Stack?",
            ["0-1 years", "2-4 years"])))

    def test_no_shortfall_without_bounds(self):
        eng = self._engine()
        self.assertIsNone(eng.tenure_shortfall(self._q(
            "How many years of experience in Full Stack?", ["Fresher", "Experienced"])))

    def test_no_shortfall_with_skip_option(self):
        eng = self._engine()
        self.assertIsNone(eng.tenure_shortfall(self._q(
            "How many years of experience in Full Stack?",
            ["4 Yrs", "Skip this question"])))

    def test_no_shortfall_overqualified(self):
        eng = self._engine()
        self.assertIsNone(eng.tenure_shortfall(self._q(
            "How many years of experience in Full Stack?", ["0-1", "1-2"])))

    def test_chatbot_result_has_unfit(self):
        from naukri_agent.naukri.chatbot import ChatbotResult
        self.assertIsNone(ChatbotResult().unfit)

    def test_motivation_names_company_no_invention(self):
        res = _engine().resolve(ScreeningQuestion(
            text="What interests you about this opportunity at Vena Solutions?",
            kind="text", options=[]))
        self.assertIsNotNone(res)
        assert res is not None
        self.assertIn("Vena Solutions", res.value)
        self.assertIn("3", res.value)
        self.assertNotIn("fintech", res.value.lower())

    def test_motivation_without_company(self):
        res = _engine().resolve(ScreeningQuestion(
            text="Why are you a good fit for this role?",
            kind="text", options=[]))
        self.assertIsNotNone(res)
        assert res is not None
        self.assertNotIn("  ", res.value)

    def test_motivation_skips_job_change(self):
        res = _engine().resolve(ScreeningQuestion(
            text="Why are you looking for a change?", kind="text", options=[]))
        self.assertIsNone(res)

    def test_motivation_skips_learning_question(self):
        res = _engine().resolve(ScreeningQuestion(
            text="Why do you want to learn Python?", kind="text", options=[]))
        self.assertIsNone(res)

    def test_serving_status_yes_not_duration_no(self):
        """'Are you SERVING …' is status (Yes), never duration-derived No."""
        eng = AnswerEngine(
            kb=[], profile_answers={"serving notice": "Yes", "notice period": "0 days"},
            strict=True, experience=ExperienceAnswers(total_years=3.0, default_years=2.0),
        )
        res = eng.resolve(ScreeningQuestion(
            text="Are you serving your notice period?",
            kind="radio", options=["Yes", "No"]))
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "Yes")

    def test_notice_duration_dropdown_immediate(self):
        eng = AnswerEngine(
            kb=[], profile_answers={"serving notice": "Yes", "notice period": "0 days"},
            strict=True, experience=ExperienceAnswers(total_years=3.0, default_years=2.0),
        )
        res = eng.resolve(ScreeningQuestion(
            text="What is your current notice period?", kind="dropdown",
            options=["Immediate Joiner", "15 Days", "30 Days"]))
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "Immediate Joiner")

    def test_named_role_tenure_reviews(self):
        """SRE-style named roles with no map hit: review, never a default."""
        res = _engine().resolve(ScreeningQuestion(
            text="How many years of experience do you have as a Site Reliability Engineer/Developer?",
            kind="radio", options=[]))
        self.assertIsNone(res)

    def test_non_home_prefers_relocate_option(self):
        """Delhi job offering both claims: relocate wins (run 480)."""
        res = _engine().resolve(ScreeningQuestion(
            text="The location of this job will be Delhi. Are you okay with this?",
            kind="radio",
            options=["I am currently in this location and okay with it",
                     "I am willing to relocate to this location"]))
        self.assertIsNotNone(res)
        assert res is not None
        self.assertIn("relocate", res.value.lower())

    def test_home_keeps_current_location(self):
        res = _engine().resolve(ScreeningQuestion(
            text="The location of this job will be Bengaluru. Are you okay with this?",
            kind="radio",
            options=["I am currently in this location and okay with it",
                     "I am willing to relocate to this location"]))
        self.assertIsNotNone(res)
        assert res is not None
        self.assertIn("currently in this location", res.value.lower())

    def test_non_home_no_relocate_reviews(self):
        """No relocate option for a non-home job: the here-claim is a FALSE
        statement of presence, not a Yes-carrier (run 539: claimed current
        location for Delhi and Pune jobs from Bengaluru). Must fall through
        to review, never resolve."""
        res = _engine().resolve(ScreeningQuestion(
            text="The location of this job will be Delhi. Are you okay with this?",
            kind="radio",
            options=["I am currently in this location and okay with it", "No"]))
        self.assertIsNone(res)

    def test_non_home_single_here_claim_reviews(self):
        """Sole here-claim option for a foreign place: quarantine empties the
        list and must NOT fall back to a bare Yes fit."""
        res = _engine().resolve(ScreeningQuestion(
            text="The location of this job will be Pune. Are you okay with this?",
            kind="radio",
            options=["I am currently in this location and okay with it"]))
        self.assertIsNone(res)

    def test_non_home_relocate_still_wins(self):
        """The truthful relocate option still resolves when present."""
        res = _engine().resolve(ScreeningQuestion(
            text="The location of this job will be Delhi. Are you okay with this?",
            kind="radio",
            options=["I am currently in this location and okay with it",
                     "I am willing to relocate to this location"]))
        self.assertIsNotNone(res)
        assert res is not None
        self.assertIn("relocate", res.value.lower())

    def test_non_home_negated_presence_relocate_resolves(self):
        """Review #57/#58 verbatim: "I am not in this location but can
        relocate" — its "not" negates presence, not willingness. The
        polarity/negation gates must not screen out the truthful answer."""
        for place in ("Delhi", "Pune"):
            res = _engine().resolve(ScreeningQuestion(
                text=f"The location of this job will be {place}. Are you okay with this?",
                kind="radio",
                options=["I am currently in this location and okay with it",
                         "I am not in this location but can relocate",
                         "I am not okay with this location"]))
            self.assertIsNotNone(res)
            assert res is not None
            self.assertIn("can relocate", res.value.lower())

    def test_non_home_relocate_refusal_reviews(self):
        """"I am not willing to relocate" is a genuine refusal: the
        carve-out must not match it, and nothing else may either."""
        res = _engine().resolve(ScreeningQuestion(
            text="The location of this job will be Delhi. Are you okay with this?",
            kind="radio",
            options=["I am currently in this location and okay with it",
                     "I am not willing to relocate",
                     "I am not okay with this location"]))
        self.assertIsNone(res)

    def test_home_here_claim_kept(self):
        """Bengaluru job: the here-claim is true and still resolves."""
        res = _engine().resolve(ScreeningQuestion(
            text="The location of this job will be Bengaluru. Are you okay with this?",
            kind="radio",
            options=["I am currently in this location and okay with it", "No"]))
        self.assertIsNotNone(res)
        assert res is not None
        self.assertIn("currently in this location", res.value.lower())

    def test_location_pick_home_city(self):
        """'Which of these locations' with home present: pick home."""
        res = _engine().resolve(ScreeningQuestion(
            text="Which of these locations are you willing to relocate to?",
            kind="checkbox",
            options=["Bengaluru", "Mumbai", "Delhi", "Pune", "No"]))
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "Bengaluru")

    def test_location_pick_relocate_city(self):
        """No home city: first non-negative city (relocate-willing policy)."""
        res = _engine().resolve(ScreeningQuestion(
            text="Which of these locations are you willing to relocate to?",
            kind="checkbox",
            options=["Mumbai", "Delhi", "Pune"]))
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "Mumbai")

    def test_take_up_interview_yes(self):
        """Mined gap: 'take up an interview' never reaches review."""
        res = _engine().resolve(ScreeningQuestion(
            text="Are you available to take up an interview(virtual)?",
            kind="radio", options=["Yes", "No", "Skip this question"]))
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "Yes")


class TestFluencyAndRating(unittest.TestCase):
    """Mined gaps: fluency questions and 1-10 self-ratings."""

    def test_fluent_known_skill_yes(self):
        res = _engine().resolve(ScreeningQuestion(
            text="Are you fluent in Python Programming?",
            kind="radio", options=["Yes", "No", "Skip this question"]))
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "Yes")

    def test_fluent_zero_skill_no(self):
        res = _engine().resolve(ScreeningQuestion(
            text="Are you fluent in Java?", kind="radio",
            options=["Yes", "No"]))
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "No")

    def test_fluent_unknown_skill_reviews(self):
        res = _engine().resolve(ScreeningQuestion(
            text="Are you fluent in Cobol?", kind="radio",
            options=["Yes", "No"]))
        self.assertIsNone(res)

    def test_self_rating_known_skill_eight(self):
        res = _engine().resolve(ScreeningQuestion(
            text="Rate yourself from 1-10 in Data Structures and Algorithms?",
            kind="text", options=[]))
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "8")

    def test_self_rating_unknown_skill_reviews(self):
        res = _engine().resolve(ScreeningQuestion(
            text="Rate yourself 1 to 10 in Cobol?", kind="text", options=[]))
        self.assertIsNone(res)

    def test_rating_never_types_yes(self):
        """Willingness must not answer a rating box with 'Yes'."""
        res = _engine().resolve(ScreeningQuestion(
            text="How would you rate your Python skills on a scale of 1-10?",
            kind="text", options=[]))
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "8")


class TestTitleDevAndEngineeringEquivalence(unittest.TestCase):
    """Verify 'dev' <-> 'developer' and 'engineering' <-> 'engineer' title normalisation."""

    def setUp(self):
        self.rules = FilterRules(
            title_must_include_any=[
                "ai developer", "ai full stack developer", "platform engineer"
            ],
            title_must_exclude_any=["manager", "lead"],
        )
        self.candidate = CandidateProfile(
            title_keywords=["ai", "python"],
            core_skills=["python", "fastapi"],
            secondary_skills=["react"],
            target_experience_years=2.5,
        )
        self.engine = FilterEngine(self.rules, self.candidate)

    def test_dev_suffix_matches_developer(self):
        job = Job(job_id="t1", platform="linkedin", title="Junior AI full stack dev", company="C", url="http://x")
        dec = self.engine.evaluate_card(job)
        self.assertTrue(dec.passed)

    def test_engineering_suffix_matches_engineer(self):
        job = Job(job_id="t2", platform="linkedin", title="AI Platform Engineering (B2B Integration)", company="C", url="http://x")
        dec = self.engine.evaluate_card(job)
        self.assertTrue(dec.passed)

    def test_senior_level_3_still_rejected_by_experience(self):
        # Even when title is included (e.g. software engineer), level-3 seniority rejects by experience ceiling
        rules_swe = FilterRules(
            title_must_include_any=["software engineer", "software development engineer"],
            title_must_exclude_any=["manager", "lead"],
        )
        engine_swe = FilterEngine(rules_swe, self.candidate)
        job = Job(job_id="t3", platform="linkedin", title="Software Development Engineer - 3 (Backend)", company="C", url="http://x")
        impute_seniority(job)
        dec = engine_swe.evaluate_card(job)
        self.assertFalse(dec.passed)
        self.assertEqual(dec.reason, SkipReason.FILTER_EXPERIENCE)

    def test_negative_answer_maps_to_skip_checkbox(self):
        """Review #613 shape: explicit 'No' maps to 'Skip this question' when checklist lacks 'No'."""
        eng = AnswerEngine(
            kb=[],
            profile_answers={"do you have the experience in below industry/ domain": "No"},
            strict=True,
            home_location=_HOME,
        )
        q = ScreeningQuestion(
            text="Do you have the experience in below industry/ Domain",
            kind="checkbox",
            options=["Healthcare", "Bio", "Medical", "Hospitality", "Clinical", "Drug", "Skip this question"],
        )
        res = eng.resolve(q)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "Skip this question")
        self.assertEqual(res.source, "option-match-skip")

    def test_manual_testing_compound_override_and_qa_variants(self):
        """Run #756 fix: compound automation + manual testing titles and QA variants pass."""
        rules_qa = FilterRules(
            title_must_include_any=[
                "qa engineer", "test engineer", "testing engineer", "qa tester",
                "frontend qa", "qa specialist", "database tester", "qa manual test engineer",
                "test analyst", "qa analyst",
            ],
            title_must_exclude_any=["manual testing", "manual test"],
        )
        engine_qa = FilterEngine(rules_qa, self.candidate)
        for title in (
            "QA Engineer - Automation & Manual testing WITH Product Company",
            "Qa Manual Test Engineer",
            "Manual Test Analyst",
            "Manual Test Analyst(Male)",
            "Frontend QA",
            "QA Tester",
            "Testing Engineer I",
            "Sr QA Specialist",
            "Database Tester",
        ):
            job = Job(job_id="qa-1", platform="naukri", title=title, company="Corp", url="http://x", min_experience=1.0, max_experience=3.0)
            self.assertTrue(engine_qa.evaluate_card(job).passed, f"Expected pass for {title}")

    def test_cutshort_resume_pattern_extended_suffix(self):
        from pathlib import Path
        from naukri_agent.platforms.cutshort import _resume_label_pattern
        fs_path = Path("resumes/Mahesh_Chitakoti_FullStack_Engineer.pdf")
        ai_path = Path("resumes/Mahesh_Chitakoti_AI_Engineer.pdf")
        self.assertIsNotNone(_resume_label_pattern(fs_path).fullmatch("Mahesh_Chitakoti_FullStack_Engineer_X9aB1234.pdf"))
        self.assertIsNone(_resume_label_pattern(ai_path).fullmatch("Mahesh_Chitakoti_FullStack_Engineer_X9aB1234.pdf"))


class TestRun758FilterFixes(unittest.TestCase):
    """Run #758 filter audits: AI systems override, FDSE/DET inclusion, frontend guard."""

    @classmethod
    def setUpClass(cls):
        from naukri_agent.config import AgentConfig
        cls.cfg = AgentConfig.load()

    def _eval(self, profile, title: str, platform: str = "naukri", min_exp: float = 2.0, max_exp: float = 4.0):
        cand = profile.to_candidate_profile(self.cfg)
        engine = FilterEngine(profile.filters, cand)
        job = Job(
            job_id=f"t-{title[:20]}",
            platform=platform,
            title=title,
            company="TestCorp",
            url="https://example.com/job/1",
            min_experience=min_exp,
            max_experience=max_exp,
        )
        impute_seniority(job)
        return engine.evaluate_card(job)

    def test_ai_systems_engineer_override_and_systems_guard(self):
        ai_prof = next(p for p in self.cfg.profiles if p.name == "AI / Python Engineer")
        profiles = [
            ("naukri", ai_prof),
            ("wellfound", self.cfg.get_unified_wellfound_profile()),
            ("instahyre", self.cfg.get_unified_instahyre_profile()),
            ("cutshort", self.cfg.get_unified_cutshort_profile()),
        ]
        for platform, prof in profiles:
            dec = self._eval(prof, "AI Systems Engineer (3+ Years Experience)", platform=platform, min_exp=3.0, max_exp=5.0)
            self.assertTrue(dec.passed, f"Expected pass on {platform}: {dec}")
            for blocked in ("Systems Engineer", "Embedded Systems Engineer", "Senior Systems Engineer"):
                blk = self._eval(prof, blocked, platform=platform, min_exp=2.0, max_exp=4.0)
                self.assertFalse(blk.passed, f"Expected {blocked!r} blocked on {platform}")

    def test_fdse_and_det_included_while_frontend_stays_blocked(self):
        fs_prof = next(p for p in self.cfg.profiles if p.name == "Full Stack / Web Developer")
        ai_prof = next(p for p in self.cfg.profiles if p.name == "AI / Python Engineer")
        insta_prof = self.cfg.get_unified_instahyre_profile()

        self.assertTrue(self._eval(ai_prof, "Forward Deployed Software Engineer", platform="naukri").passed)
        self.assertTrue(self._eval(fs_prof, "Forward Deployed Software Engineer", platform="naukri").passed)
        self.assertTrue(self._eval(insta_prof, "Senior Development Engineer in Test - 2", platform="instahyre").passed)

        for fe_title in ("Frontend Engineer", "Front End Developer", "Web developers"):
            ok = self._eval(fs_prof, fe_title, platform="naukri")
            self.assertTrue(ok.passed, f"Expected {fe_title!r} allowed on Full Stack profile")
            blk = self._eval(ai_prof, fe_title, platform="naukri")
            self.assertFalse(blk.passed, f"Expected {fe_title!r} blocked on AI profile")
        # Run 955/965: block Quantum / HPC / PySpark titles on both profiles
        for q_title in ("Quantum HPC system software engineer", "HPC Systems Engineer", "Data Engineer | AWS, Python, Pyspark | 1-3 Yrs"):
            self.assertFalse(self._eval(fs_prof, q_title, platform="linkedin").passed)
            self.assertFalse(self._eval(ai_prof, q_title, platform="linkedin").passed)
        for unified in (self.cfg.get_unified_cutshort_profile(), self.cfg.get_unified_wellfound_profile()):
            self.assertFalse(self._eval(unified, "Quantum HPC system software engineer", platform="cutshort").passed)
            self.assertFalse(self._eval(unified, "Data Engineer | AWS, Python, Pyspark", platform="wellfound").passed)


class TestCutshortSweepFixes(unittest.IsolatedAsyncioTestCase):
    """Verify real-DOM Cutshort sweep edge cases and Pending->Inbox time budget split."""

    async def test_scan_message_rows_real_dom_leading_space_undefined_duplicates_closed(self):
        from time import monotonic
        from unittest.mock import AsyncMock, MagicMock
        from playwright.async_api import async_playwright
        from naukri_agent.platforms.cutshort import CutshortPlatform

        html = """<!doctype html><html><body>
        <div id="tabpanel-awaiting" role="tabpanel">
          <ul role="list" style="height:600px;overflow:auto;">
            <div role="button" data-idx="0">
              <img alt=" Insurance advisory and distribution platform profile picture" />
              <div> Insurance advisory and distribution platform</div>
              <div>For job Senior Backend Engineer</div>
              <span>[Questionnaire]</span>
            </div>
            <div role="button" data-idx="1">
              <img alt="undefined profile picture" />
              <div></div>
              <div>For job Application Engineer</div>
              <span>[Questionnaire]</span>
            </div>
            <div role="button" data-idx="2">
              <img alt="Acme Corp profile picture" />
              <div>Acme Corp</div>
              <div>For job Full Stack Engineer</div>
              <span>[Questionnaire]</span>
            </div>
            <div role="button" data-idx="3">
              <img alt="Acme Corp profile picture" />
              <div>Acme Corp</div>
              <div>For job Full Stack Engineer</div>
              <span>[Questionnaire]</span>
            </div>
            <div role="button" data-idx="4">
              <img alt="OldStartup profile picture" />
              <div>OldStartup</div>
              <div>For job Python Developer</div>
              <span>[Questionnaire]</span>
            </div>
          </ul>
        </div>
        <div id="pane" class="sc-259ba717-13">Select a thread</div>
        <script>
        const panes = {
          "0": `<div>Insurance advisory and distribution platform</div><div>For job Senior Backend Engineer</div><a href="https://cutshort.io/job/ins-1">View full job description</a>`,
          "1": `<div>adhesives</div><div>Agency job</div><div>For job Application Engineer</div><a href="https://cutshort.io/job/agency-2">View full job description</a>`,
          "2": `<div>Acme Corp</div><div>For job Full Stack Engineer</div><a href="https://cutshort.io/job/acme-3">View full job description</a>`,
          "3": `<div>Acme Corp</div><div>For job Full Stack Engineer</div><a href="https://cutshort.io/job/acme-3b">View full job description</a>`,
          "4": `<div>OldStartup</div><div>For job Python Developer</div><div>Closed conversation thread</div>`,
        };
        document.querySelectorAll("div[role='button']").forEach(btn => {
          btn.addEventListener("click", () => {
            document.getElementById("pane").innerHTML = panes[btn.dataset.idx];
          });
        });
        </script>
        </body></html>"""

        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            page = await browser.new_page()
            try:
                await page.set_content(html)
                plat = object.__new__(CutshortPlatform)
                plat.page = page
                plat.artifacts = MagicMock(dump_html=AsyncMock())
                plat.questionnaire_stats = dict(
                    checked=0, submitted=0, already_submitted=0,
                    stale=0, unknown_age=0, unconfirmed=0, incomplete=0,
                )
                opened = []

                async def fake_answer(pane, key, unanswered, expected_questionnaire, **kwargs):
                    opened.append(key)
                    return True

                plat._answer_current_chat = fake_answer
                seen_jobs: set[str] = set()
                await plat._scan_message_rows(
                    page.locator("#tabpanel-awaiting"),
                    set(),
                    [],
                    deadline=monotonic() + 20.0,
                    pending=True,
                    seen_jobs=seen_jobs,
                )
                self.assertEqual(plat.questionnaire_stats["unconfirmed"], 0)
                self.assertIn(("Insurance advisory and distribution platform", "For job Senior Backend Engineer"), opened)
                self.assertIn(("undefined", "For job Application Engineer"), opened)
                self.assertIn(("Acme Corp", "For job Full Stack Engineer"), opened)
                self.assertIn(("OldStartup", "For job Python Developer"), opened)
                self.assertIn("thread:OldStartup:For job Python Developer", seen_jobs)
            finally:
                await browser.close()

    async def test_handle_messages_pending_timeout_still_runs_inbox(self):
        from time import monotonic
        from unittest.mock import AsyncMock, MagicMock, patch
        from naukri_agent.core.run_policy import RunPolicy
        from naukri_agent.platforms.cutshort import CutshortPlatform

        plat = object.__new__(CutshortPlatform)
        plat.policy = RunPolicy(dry_run=False, side_effects_enabled=True)
        plat.page = MagicMock()
        plat.page.goto = AsyncMock()
        tab = MagicMock(wait_for=AsyncMock(), get_attribute=AsyncMock(return_value="true"), click=AsyncMock())
        panel = MagicMock(wait_for=AsyncMock())

        def locator_side_effect(selector: str):
            if selector == "#tab-awaiting":
                return tab
            return MagicMock(first=panel)

        plat.page.locator.side_effect = locator_side_effect
        phases: list[bool] = []

        async def fake_scan(p_loc, processed, unanswered, phase_deadline, *, pending=False, seen_jobs=None):
            phases.append(pending)
            if pending:
                raise TimeoutError("pending backlog exhausted budget")

        plat._scan_message_rows = fake_scan
        with patch("naukri_agent.platforms.cutshort.first_visible", new=AsyncMock(return_value=MagicMock())):
            await plat.handle_messages(deadline=monotonic() + 30.0)

        self.assertEqual(phases, [True, False])
        self.assertEqual(plat.questionnaire_stats["incomplete"], 1)


class TestRun806AnswerResolutions(unittest.TestCase):
    """Test resolution of Run 806 reviews #720-#724."""

    @classmethod
    def setUpClass(cls):
        from naukri_agent.config import AgentConfig
        cls.cfg = AgentConfig.load()
        cls.prof = next(p for p in cls.cfg.profiles if p.name == "AI / Python Engineer")
        answers = {**cls.cfg.answers, **cls.prof.answers}
        cls.eng = AnswerEngine(
            kb=[],
            profile_answers=answers,
            experience=cls.cfg.experience_for(cls.prof),
            home_location=cls.cfg.candidate.location,
            strict=True,
        )

    def test_salutation(self):
        q = ScreeningQuestion("SALUTATION", "radio", ["Mr.", "Mrs.", "Miss"])
        res = self.eng.resolve(q)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "Mr.")

    def test_ai_platforms_checkbox(self):
        q = ScreeningQuestion(
            "Which AI platforms have you used professionally?",
            "checkbox",
            ["ChatGPT / OpenAI", "Claude", "Gemini", "Multiple of the above", "None"],
        )
        res = self.eng.resolve(q)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "Multiple of the above")

    def test_large_scale_data_processing(self):
        q = ScreeningQuestion("Have you worked on optimizing large-scale data processing jobs?", "text", [])
        res = self.eng.resolve(q)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "Yes")

    def test_tsql_experience(self):
        q = ScreeningQuestion("Experience in TSQL?", "text", [])
        res = self.eng.resolve(q)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "3")

    def test_mysql_experience_explicit_zero(self):
        q = ScreeningQuestion("How many years of experience do you have in MySQL?", "text", [])
        res = self.eng.resolve(q)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "0")

    def test_cloudwatch(self):
        q = ScreeningQuestion("Have you worked on CloudWatch?", "text", [])
        res = self.eng.resolve(q)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "Yes")


class TestRun808AnswerResolutions(unittest.TestCase):
    """Test resolution of Run 808 reviews #729-#747 and Cutshort resume matching."""

    @classmethod
    def setUpClass(cls):
        from naukri_agent.config import AgentConfig
        cls.cfg = AgentConfig.load()
        cls.ai_prof = next(p for p in cls.cfg.profiles if p.name == "AI / Python Engineer")
        cls.fs_prof = next(p for p in cls.cfg.profiles if p.name == "Full Stack / Web Developer")
        cls.eng_ai = AnswerEngine(
            kb=[],
            profile_answers={**cls.cfg.answers, **cls.ai_prof.answers},
            experience=cls.cfg.experience_for(cls.ai_prof),
            home_location=cls.cfg.candidate.location,
            strict=True,
        )
        cls.eng_fs = AnswerEngine(
            kb=[],
            profile_answers={**cls.cfg.answers, **cls.fs_prof.answers},
            experience=cls.cfg.experience_for(cls.fs_prof),
            home_location=cls.cfg.candidate.location,
            strict=True,
        )

    def test_cutshort_resume_pattern_with_counter_suffix(self):
        from pathlib import Path
        from naukri_agent.platforms.cutshort import _resume_name_matches

        fs_path = Path("resumes/Mahesh_Chitakoti_FullStack_Engineer.pdf")
        for candidate in [
            "Mahesh_Chitakoti_FullStack_Engineer.pdf",
            "Mahesh_Chitakoti_FullStack_Engineer_1.pdf",
            "Mahesh_Chitakoti_FullStack_Engineer__1.pdf",
            "Mahesh_Chitakoti_FullStack_Engineer_ab12.pdf",
            "Mahesh_Chitakoti_FullStack_Engineer (1).pdf",
        ]:
            self.assertTrue(_resume_name_matches(candidate, fs_path), f"Failed to match {candidate}")

    def test_email_id(self):
        res = self.eng_ai.resolve(ScreeningQuestion("Your Email ID", "text", []))
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "maheshrwd042@gmail.com")

    def test_az_certification_no(self):
        res = self.eng_ai.resolve(ScreeningQuestion("Do you Have certification in AZ 104 OR AZ 900?", "radio", ["YES", "NO"]))
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "NO")

    def test_trufflehog_no(self):
        res = self.eng_ai.resolve(ScreeningQuestion("Do you have experience in operational management and global governance of TruffleHog secret-scanning platform?", "text", []))
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "No")

    def test_qualification_specialization(self):
        res = self.eng_ai.resolve(ScreeningQuestion("Qualification With Specialization?", "text", []))
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "B.E. in Computer Science and Engineering")

    def test_apis_and_integrations(self):
        res = self.eng_ai.resolve(ScreeningQuestion("Have you worked with APIs and system integrations?", "radio", ["Extensive experience", "Moderate experience", "Basic experience", "No experience"]))
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "Extensive experience")

    def test_fintech_and_incident_management(self):
        res_fintech = self.eng_fs.resolve(ScreeningQuestion("Have you integrated with Indian fintech services such as KYC, credit bureaus, UPI AutoPay, eNACH or payment gateways?", "radio", ["Yes", "No"]))
        self.assertIsNotNone(res_fintech)
        assert res_fintech is not None
        self.assertEqual(res_fintech.value, "Yes")

        res_incident = self.eng_fs.resolve(ScreeningQuestion("Have you worked on production incident management, monitoring, debugging and resolution?", "radio", ["Yes", "No"]))
        self.assertIsNotNone(res_incident)
        assert res_incident is not None
        self.assertEqual(res_incident.value, "Yes")

    def test_rbi_compliance_no(self):
        res = self.eng_fs.resolve(ScreeningQuestion("Are you familiar with RBI Digital Lending Directions and related compliance requirements?", "radio", ["Yes", "No"]))
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "No")

    def test_webhooks_and_aws(self):
        res_wh = self.eng_fs.resolve(ScreeningQuestion("Have you implemented webhooks, retries, idempotency and reconciliation mechanisms?", "radio", ["Yes", "No"]))
        self.assertIsNotNone(res_wh)
        assert res_wh is not None
        self.assertEqual(res_wh.value, "Yes")

        res_aws = self.eng_fs.resolve(ScreeningQuestion("Have you independently managed or maintained production applications on AWS?", "radio", ["Yes", "No"]))
        self.assertIsNotNone(res_aws)
        assert res_aws is not None
        self.assertEqual(res_aws.value, "Yes")

    def test_jest_vitest_automated_tests(self):
        res = self.eng_fs.resolve(ScreeningQuestion("Have you written automated tests using frameworks such as Vitest or Jest?", "radio", ["Yes", "No"]))
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "Yes")

    def test_years_brackets_and_cicd(self):
        res_years = self.eng_fs.resolve(ScreeningQuestion("Please indicate your experience in number of years", "radio", ["2-4", "4-6", "6-8", "8+"]))
        self.assertIsNotNone(res_years)
        assert res_years is not None
        self.assertEqual(res_years.value, "2-4")

        res_cicd = self.eng_fs.resolve(ScreeningQuestion("Describe a CI/CD pipeline you set up from scratch. What tools did you use, and how did it improve deployment reliability or speed?", "text", []))
        self.assertIsNotNone(res_cicd)
        assert res_cicd is not None
        self.assertTrue("GitHub Actions" in res_cicd.value)

    def test_voice_speech_ai_and_experience_bracket(self):
        res_voice = self.eng_ai.resolve(ScreeningQuestion("do you have exp Voice/Speech AI + LLMs + Prompt Engineering", "radio", ["Yes", "No"]))
        self.assertIsNotNone(res_voice)
        assert res_voice is not None
        self.assertEqual(res_voice.value, "Yes")

        res_exp = self.eng_ai.resolve(ScreeningQuestion("do you have exp in 3 to  8 years", "radio", ["Yes", "No"]))
        self.assertIsNotNone(res_exp)
        assert res_exp is not None
        self.assertEqual(res_exp.value, "Yes")

    def test_education_percentages(self):
        res_edu = self.eng_fs.resolve(ScreeningQuestion("Please Mentioned your 10th, 12th, Btech/MCA/Mtech %", "text", []))
        self.assertIsNotNone(res_edu)
        assert res_edu is not None
        self.assertEqual(res_edu.value, "10th: 67%, 12th: 74%, B.E.: 60%")


class TestRun809AnswerResolutions(unittest.TestCase):
    """Run #809 fixes: RAG project description and Location vs Organization resolution."""

    @classmethod
    def setUpClass(cls):
        import yaml
        from pathlib import Path
        cfg_path = Path(__file__).resolve().parents[1] / "config" / "config.yaml"
        with open(cfg_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        cls.engine = AnswerEngine(
            kb=list(cfg.get("answers", {}).items()),
            home_location=cfg.get("candidate", {}).get("location", "Bengaluru, India"),
        )

    def test_rag_langchain_fastapi_project_description(self):
        q = ScreeningQuestion("Describe your latest project using RAG, Langchain and FastAPI", "text", [])
        res = self.engine.resolve(q)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertTrue("WorkBridge" in res.value)
        self.assertTrue("FastAPI" in res.value)
        self.assertTrue("LangChain" in res.value or "LangGraph" in res.value)

    def test_current_location_others_when_not_home(self):
        q = ScreeningQuestion("What is your current location?", "radio", ["Mumbai", "Navi Mumbai", "Others"])
        res = self.engine.resolve(q)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "Others")

    def test_current_location_home_when_present(self):
        q = ScreeningQuestion("What is your current location?", "radio", ["Bengaluru", "Mumbai", "Others"])
        res = self.engine.resolve(q)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "Bengaluru")

    def test_current_location_text(self):
        q = ScreeningQuestion("What is your current location?", "text", [])
        res = self.engine.resolve(q)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "Bengaluru")

    def test_fuzzy_domain_mismatch_location_vs_org(self):
        # A location question should never fuzzy-match an organization answer
        engine_limited = AnswerEngine(
            kb=[("what is your current organization?", "Independent Software Consultant")],
            home_location="Bengaluru, India",
        )
        q = ScreeningQuestion("What is your current location?", "radio", ["Mumbai", "Navi Mumbai", "Others"])
        res = engine_limited.resolve(q)
        # Should NOT return "Independent Software Consultant" or fit it
        self.assertIsNone(res)


class TestRun811Reviews(unittest.TestCase):
    """Reviews #752 - #768: Experience checkboxes, Gender, DO-178C, Avionics, RSU, etc."""

    @classmethod
    def setUpClass(cls):
        import yaml
        from pathlib import Path
        cfg_path = Path(__file__).resolve().parents[1] / "config" / "config.yaml"
        with open(cfg_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        cls.engine = AnswerEngine(
            kb=list(cfg.get("answers", {}).items()),
            home_location=cfg.get("candidate", {}).get("location", "Bengaluru, India"),
            candidate_gender=cfg.get("candidate", {}).get("gender", "Male"),
        )

    def test_hands_on_all_of_the_above(self):
        q = ScreeningQuestion(
            "In which of the following do you have hands-on working experience? (2+)",
            "checkbox",
            ["Python Coding", "NLP", "RAG", "LLM", "GenAI / Agentic AI", "Cloud (AWS/Azure/GCP)", "Computer Vision (Basics)", "Client Engagement", "End to End Project Delivery", "All of the above"],
        )
        res = self.engine.resolve(q)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "All of the above")

    def test_gender_resolution(self):
        q = ScreeningQuestion(
            "Gender*",
            "select",
            ["Select an option", "Male", "Female", "Trans", "Others", "Do not wish to disclose"],
        )
        res = self.engine.resolve(q)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "Male")

    def test_current_unvested_rsu(self):
        q = ScreeningQuestion("Current Unvested Options/RSU value", "text", [])
        res = self.engine.resolve(q)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "0")

    def test_do_178c_no(self):
        q = ScreeningQuestion("Experience in DO-178C?", "radio", ["Yes", "No"])
        res = self.engine.resolve(q)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "No")

    def test_debugging_root_cause_yes(self):
        q = ScreeningQuestion("Experience in debugging and root-cause analysis?", "radio", ["Yes", "No"])
        res = self.engine.resolve(q)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "Yes")

    def test_automated_testing_frameworks_yes(self):
        q = ScreeningQuestion("Understanding of automated testing methodologies and frameworks?", "radio", ["Yes", "No"])
        res = self.engine.resolve(q)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "Yes")

    def test_avionics_automotive_no(self):
        q = ScreeningQuestion(
            "Experience in the Avionics or Automotive industry will be highly preferred, with familiarity?",
            "radio",
            ["Yes", "No"],
        )
        res = self.engine.resolve(q)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "No")

    def test_happiest_minds_no(self):
        q = ScreeningQuestion("Have you been employed by Happiest Minds before?", "radio", ["Yes", "No"])
        res = self.engine.resolve(q)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "No")

    def test_communication_skills_excellent(self):
        q = ScreeningQuestion(
            "communication skills?",
            "radio",
            ["Average", "Good", "Excellent", "Skip this question"],
        )
        res = self.engine.resolve(q)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "Excellent")

    def test_automated_test_code_months(self):
        q = ScreeningQuestion(
            "How many months of professional experience do you have personally writing and maintaining automated test code, using any automation framework?",
            "text",
            [],
        )
        res = self.engine.resolve(q)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "30")

    def test_what_made_you_apply(self):
        q = ScreeningQuestion(
            "What made you apply for this role? Pick one specific thing from the job description where you think you can shine, and tell us why.",
            "text",
            [],
        )
        res = self.engine.resolve(q)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertTrue("I applied because" in res.value or "FastAPI" in res.value or "Python" in res.value)

    def test_visa_type_other(self):
        q = ScreeningQuestion(
            "Please select your visa type",
            "radio",
            ["H1B", "F1 -OPT/CPT", "L1", "B2", "Other"],
        )
        res = self.engine.resolve(q)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "Other")

    def test_playwright_built_improved_yes(self):
        q = ScreeningQuestion(
            "Have you personally built or improved reusable Playwright framework parts, e.g. fixtures, page objects, test data, test isolation or CI/CD?",
            "radio",
            ["Yes", "No"],
        )
        res = self.engine.resolve(q)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "Yes")

    def test_wipro_subsidiaries_prior_employer_no(self):
        q = ScreeningQuestion(
            "Have you ever been employed with Wipro or its subsidiaries?",
            "radio",
            ["Yes", "No"],
        )
        res = self.engine.resolve(q)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "No")

    def test_prior_interview_cooldown_always_no(self):
        for prompt in (
            "* Select an option Yes No Have you ever appeared for an Interview at any Exl location during the last 90 days?",
            "Have you interviewed with Accenture in the last 6 months?",
            "Have you previously attended an interview at TCS?",
        ):
            res = self.engine.resolve(ScreeningQuestion(prompt, "radio", ["Yes", "No"]))
            self.assertIsNotNone(res)
            assert res is not None
            self.assertEqual(res.value, "No")

    def test_total_and_engineering_experience_variants(self):
        from naukri_agent.core.answers import AnswerEngine, ExperienceAnswers

        eng = AnswerEngine([], experience=ExperienceAnswers(total_years=3))
        for prompt in (
            "What is your total years of experience ?",
            "How many years of Engineering experience do you currently have?",
        ):
            res = eng.resolve(ScreeningQuestion(prompt, "text", []))
            self.assertIsNotNone(res)
            assert res is not None
            self.assertEqual(res.value, "3")

    def test_composite_page_blob_cannot_hijack_single_salary_question(self):
        from naukri_agent.core.answers import AnswerEngine

        blob_engine = AnswerEngine(
            [(
                "apply to shuru 3/4 pages additional questions current ctc (fixed) ?* expected ctc (fixed) ?*",
                "Python: 2 years | Current CTC: 4 LPA | Expected CTC: 7 LPA",
            )],
            profile_answers={"current ctc": "4"},
        )
        res = blob_engine.resolve(ScreeningQuestion("What is your current salary?", "text", []))
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "4")

    def test_pf_for_all_employments_yes(self):
        q = ScreeningQuestion(
            "Do you have PF for all of your employments?",
            "text",
            [],
        )
        res = self.engine.resolve(q)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "Yes")

    def test_legally_authorized_to_work_yes(self):
        q = ScreeningQuestion(
            "Are you legally authorized to work in the country where you are applying?",
            "radio",
            ["Yes", "No"],
        )
        res = self.engine.resolve(q)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "Yes")

    def test_c_cpp_algorithms_dsa_yes(self):
        q = ScreeningQuestion(
            "Having knowledge about C/C++ , algorithms & data structure?",
            "radio",
            ["Yes", "No", "Skip this question"],
        )
        res = self.engine.resolve(q)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "Yes")

    def test_describe_you_gets_things_done(self):
        q = ScreeningQuestion(
            "How do people who've worked closely with you typically describe you?",
            "radio",
            ["Gets things done without being told twice", "Asks sharp questions", "Thinks it through before jumping in"],
        )
        res = self.engine.resolve(q)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "Gets things done without being told twice")

    def test_where_in_2_years(self):
        q = ScreeningQuestion(
            "Where do you want to be in 2 years — and why does this role fit that path? (3 lines max)",
            "text",
            [],
        )
        res = self.engine.resolve(q)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertIn("2 years", res.value)

    def test_raw_imperfect_datasets_extensively(self):
        q = ScreeningQuestion(
            "Have you worked with raw or imperfect datasets involving data cleaning, quality assessment, validation and combining data from multiple sources?",
            "radio",
            ["Yes, extensively", "Yes, occasionally", "Limited exposure", "No"],
        )
        res = self.engine.resolve(q)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "Yes, extensively")

    def test_genai_courses_certifications(self):
        q = ScreeningQuestion(
            "Have you done any GenAI/AI/Agentic AI related courses?",
            "text",
            [],
        )
        res = self.engine.resolve(q)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertIn("courses and certifications", res.value)

    def test_databricks_azure_skip_only(self):
        q = ScreeningQuestion(
            "Databricks , Azure ?",
            "radio",
            ["Skip this question"],
        )
        res = self.engine.resolve(q)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.value, "Skip this question")


class TestCutshortResumeVerification(unittest.TestCase):
    def test_cutshort_candidate_resume_matching(self):
        from pathlib import Path
        from naukri_agent.platforms.cutshort import _is_candidate_resume, _resume_name_matches

        fs_path = Path("resumes/Mahesh_Chitakoti_FullStack_Engineer.pdf")
        ai_path = Path("resumes/Mahesh_Chitakoti_AI_Engineer.pdf")

        # Candidate's uploaded resume with Cutshort suffix
        displayed_on_cutshort = "Mahesh_Chitakoti_AI_Engineer_3XGe"
        self.assertTrue(_is_candidate_resume(displayed_on_cutshort))
        self.assertTrue(_resume_name_matches(displayed_on_cutshort, ai_path))
        self.assertTrue(_resume_name_matches(displayed_on_cutshort, fs_path))

        # Check other variations
        self.assertTrue(_is_candidate_resume("Mahesh_Chitakoti_FullStack_Engineer_6Lth"))
        self.assertTrue(_resume_name_matches("Mahesh_Chitakoti_FullStack_Engineer_6Lth", fs_path))

        # Other candidate should NOT match
        self.assertFalse(_is_candidate_resume("John_Doe_Resume_2026"))
        self.assertFalse(_resume_name_matches("John_Doe_Resume_2026", fs_path))


class TestRun818ResolversAndCutshort(unittest.TestCase):
    def setUp(self):
        self.engine = AnswerEngine(
            kb=[],
            profile_answers={},
            strict=True,
            home_location="Bengaluru, Karnataka, India",
        )

    def test_pincode_resolution(self):
        q = ScreeningQuestion(text="Pincode", kind="text")
        res = self.engine.resolve(q)
        self.assertIsNotNone(res)
        self.assertEqual(res.value, "560060")

    def test_consent_resolution(self):
        q = ScreeningQuestion(text="I consent", kind="radio", options=["I consent"])
        res = self.engine.resolve(q)
        self.assertIsNotNone(res)
        self.assertEqual(res.value, "I consent")

    def test_flutter_resolution(self):
        q = ScreeningQuestion(text="Have you published a Flutter app on both the App Store and Play Store?", kind="radio", options=["Yes", "No"])
        res = self.engine.resolve(q)
        self.assertIsNotNone(res)
        self.assertEqual(res.value, "No")

    def test_founding_engineer_resolution(self):
        q = ScreeningQuestion(text="Are you interested to work and stay along with founders as a founding engineer?", kind="radio", options=["Yes", "No"])
        res = self.engine.resolve(q)
        self.assertIsNotNone(res)
        self.assertEqual(res.value, "Yes")

        q2 = ScreeningQuestion(text="Have you been one of the first engineers on a product and taken it from an empty repo to live users?", kind="radio", options=["Yes", "No"])
        res2 = self.engine.resolve(q2)
        self.assertIsNotNone(res2)
        self.assertEqual(res2.value, "Yes")

    def test_time_series_resolution(self):
        q = ScreeningQuestion(text="Do you have hands-on experience with time-series forecasting models such as ARIMA, SARIMA, SARIMAX, and XGBoost?", kind="radio", options=["Yes", "No", "Skip this question"])
        res = self.engine.resolve(q)
        self.assertIsNotNone(res)
        self.assertEqual(res.value, "Skip this question")


    def test_phonepe_consent_with_unknown_kind_and_dismiss_options(self):
        q = ScreeningQuestion(
            text=(
                "Apply to PhonePe 6/7 pages Additional Questions Here you can find details of our privacy notice. "
                "I allow PhonePe to collect, use, store, and process my information for evaluating my candidature "
                "and for employment purposes (if applicable), in accordance with PhonePe’s policies, including Privacy Policy. "
                "I understand and agree that I may be required to share additional information for the above-mentioned purposes during the process. "
                "* I consent This field is required Back Review 0 notifications"
            ),
            kind="unknown",
            options=["Dismiss", "Open https://www.phonepe.com/privacy-policy"],
        )
        res = self.engine.resolve(q)
        self.assertIsNotNone(res)
        self.assertEqual(res.value, "I consent")

    def test_pdi_contact_consent(self):
        q = ScreeningQuestion(
            text=(
                "Apply to PDI Technologies 4/7 pages Additional Questions I am allowing PDI Technologies to contact me about "
                "future job opportunities for up to 1 year. Privacy Policy * Yes No This field is required Back Next 0 notifications"
            ),
            kind="unknown",
            options=["Dismiss", "Open https://pditechnologies.com/wp-content/uploads/2024/08/PDI-Applicant-Privacy-Policy.pdf"],
        )
        res = self.engine.resolve(q)
        self.assertIsNotNone(res)
        self.assertEqual(res.value, "Yes")

    def test_agentic_coding(self):
        q = ScreeningQuestion(
            text="Do you currently use an agentic coding tool (Claude Code, Cursor, Codex, or similar) as your primary way of writing code — meaning agents produce the majority of the code you ship today?",
            kind="radio",
            options=["Yes", "No"],
        )
        res = self.engine.resolve(q)
        self.assertIsNotNone(res)
        self.assertEqual(res.value, "Yes")

    def test_shipped_production_feature(self):
        q = ScreeningQuestion(
            text="Have you shipped a production feature end-to-end in the last 6 months — from talking to the user or stakeholder, through building it, to seeing it live?",
            kind="radio",
            options=["Yes", "No"],
        )
        res = self.engine.resolve(q)
        self.assertIsNotNone(res)
        self.assertEqual(res.value, "Yes")

    def test_ai_product_prds(self):
        q = ScreeningQuestion(
            text="Have you written PRDs, user stories, and acceptance criteria for AI-powered products?",
            kind="radio",
            options=["Yes", "No"],
        )
        res = self.engine.resolve(q)
        self.assertIsNotNone(res)
        self.assertEqual(res.value, "Yes")

    def test_ai_tradeoffs(self):
        q = ScreeningQuestion(
            text="Have you managed trade-offs between latency, accuracy, and inference cost in production AI systems?",
            kind="radio",
            options=["Yes", "No"],
        )
        res = self.engine.resolve(q)
        self.assertIsNotNone(res)
        self.assertEqual(res.value, "Yes")

    def test_launched_ai_product(self):
        q = ScreeningQuestion(
            text="Have you successfully launched a Generative AI or Agentic AI product into production?",
            kind="text",
            options=[],
        )
        res = self.engine.resolve(q)
        self.assertIsNotNone(res)
        self.assertIn("SahioNext", res.value)

    def test_earliest_joining_date(self):
        q = ScreeningQuestion(
            text="What is your earliest available joining date? Please mention the exact date (DD/MM/YYYY).",
            kind="text",
            options=[],
        )
        res = self.engine.resolve(q)
        self.assertIsNotNone(res)
        from datetime import datetime
        self.assertEqual(res.value, datetime.now().strftime("%d/%m/%Y"))

    def test_verified_resume(self):
        q = ScreeningQuestion(
            text="Do you have a digitally signed and verified resume issued by any company or organization?",
            kind="radio",
            options=["Applied / In Progress", "Yes, I have", "No, I don't have one", "I am not sure"],
        )
        res = self.engine.resolve(q)
        self.assertIsNotNone(res)
        self.assertEqual(res.value, "No, I don't have one")

    def test_rabbitmq_yes_or_no_options(self):
        engine = AnswerEngine(
            kb=[],
            profile_answers={},
            strict=True,
            experience=ExperienceAnswers(
                total_years=3.0,
                default_years=2.0,
                skills={"rabbitmq": 0},
            ),
        )
        q = ScreeningQuestion(
            text="How many years of experience having on RabbitMQ",
            kind="radio",
            options=["yes or no", "if having how many years"],
        )
        res = engine.resolve(q)
        self.assertIsNotNone(res)
        self.assertEqual(res.value, "yes or no")

    def test_primary_experience_area_resolution(self):
        # FS profile
        fs_engine = AnswerEngine(kb=[], profile_answers={"proficiency in typescript": "3"}, strict=True)
        q = ScreeningQuestion(
            text="What area have you most experience in?",
            kind="radio",
            options=["AI/ML", "Architect", "ASP.NET", "Database", "Full-stack", "Mobile", "Testing"],
        )
        res_fs = fs_engine.resolve(q)
        self.assertIsNotNone(res_fs)
        self.assertEqual(res_fs.value, "Full-stack")

        # AI profile
        ai_engine = AnswerEngine(kb=[], profile_answers={"experience in ai": "2"}, strict=True)
        res_ai = ai_engine.resolve(q)
        self.assertIsNotNone(res_ai)
        self.assertEqual(res_ai.value, "AI/ML")

    def test_run828_screening_question_resolutions(self):
        engine = AnswerEngine(
            kb=[],
            profile_answers={},
            strict=True,
            experience=ExperienceAnswers(
                total_years=3.0,
                default_years=2.0,
                skills={
                    "generative ai, llm, or agentic ai products": 2.0,
                    "product management": 0.0,
                    "ci/cd": 3.0,
                },
            ),
        )

        # 1. Visa sponsorship -> No
        q_visa = ScreeningQuestion(
            text="Will you now or in the future require sponsorship for employment visa status, in order to begin or maintain employment with LinkedIn?",
            kind="radio",
            options=["Yes", "No"],
        )
        res_visa = engine.resolve(q_visa)
        self.assertIsNotNone(res_visa)
        self.assertEqual(res_visa.value, "No")

        # 2. Confirmed & Not Applicable
        q_conf = ScreeningQuestion(text="Confirmed", kind="radio", options=[])
        self.assertEqual(engine.resolve(q_conf).value, "Confirmed")

        q_na = ScreeningQuestion(text="Not Applicable", kind="radio", options=[])
        self.assertEqual(engine.resolve(q_na).value, "Not Applicable")

        # 3. Employer checkboxes -> No
        q_ms = ScreeningQuestion(text="I currently work at Microsoft", kind="checkbox", options=[])
        self.assertEqual(engine.resolve(q_ms).value, "No")

        q_ms_emp = ScreeningQuestion(text="Microsoft - Full Time Employee", kind="checkbox", options=[])
        self.assertEqual(engine.resolve(q_ms_emp).value, "No")

        # 4. CI/CD pipelines -> Yes
        q_cicd = ScreeningQuestion(
            text="Have you independently built and maintained CI/CD pipelines for deploying applications to staging and production environments?",
            kind="radio",
            options=["Yes", "No"],
        )
        res_cicd = engine.resolve(q_cicd)
        self.assertIsNotNone(res_cicd)
        self.assertEqual(res_cicd.value, "Yes")

        # 5. Product Management -> 0
        q_pm = ScreeningQuestion(
            text="Apply to Norwin Technologies 3/4 pages Additional Questions How many years of Product Management/Product Ownership experience do you have?",
            kind="text",
            options=[],
        )
        self.assertEqual(engine.resolve(q_pm).value, "0")

        # 6. GenAI products -> 2
        q_genai = ScreeningQuestion(
            text="How many years have you worked specifically on Generative AI, LLM, or Agentic AI products?",
            kind="text",
            options=[],
        )
        self.assertEqual(engine.resolve(q_genai).value, "2")

        # 7. Compensation based on market standards -> Yes
        q_mkt = ScreeningQuestion(
            text="Are you open to considering compensation based on market standards and your skills, experience, and interview performance?",
            kind="radio",
            options=["Yes", "No"],
        )
        self.assertEqual(engine.resolve(q_mkt).value, "Yes")

        # 8. CTC consent radio -> Yes
        q_ctc_consent = ScreeningQuestion(
            text="(Yes/No)* Yes No What is your current CTC (Fixed + Variable) in LPA (Lakhs Per Annum)?",
            kind="radio",
            options=["Yes", "No"],
        )
        self.assertEqual(engine.resolve(q_ctc_consent).value, "Yes")

    def test_exp_intent_citizenship_guard_and_review_869_to_906_fixes(self):
        # Bare willingness must never affirm US citizenship/visa status via "travel"
        bare_engine = AnswerEngine(
            kb=[("yes", "Yes")],
            profile_answers={},
            strict=True,
            home_location="Bengaluru, India",
            experience=ExperienceAnswers(
                total_years=3.0,
                skills={"postman": 3.0, "saas": 3.0, "nosql": 3.0, "uk domain": 0.0},
            ),
        )
        self.assertIsNone(bare_engine.resolve(ScreeningQuestion(
            text="Are you a citizen of the U.S., a lawful permanent resident of the U.S., or a non-U.S. citizen who is in the U.S. as an asylee or a refugee? (if you only hold a temporary work/travel/student U.S. visa, please check No)",
            kind="radio",
            options=["Yes", "No"],
        )))
        # Bare 'yes' KB row must not match inside 'If yes, how many years?' (uses postman skill map)
        res_postman = bare_engine.resolve(ScreeningQuestion(
            text="Have you worked on Postman and If yes, how many years?",
            kind="text",
        ))
        self.assertIsNotNone(res_postman)
        self.assertEqual(res_postman.value, "3")
        # 'total exp' & 'exp on <skill>'
        self.assertEqual(bare_engine.resolve(ScreeningQuestion(text="What is your total exp ?", kind="text")).value, "3")
        self.assertEqual(bare_engine.resolve(ScreeningQuestion(text="how many years of exp on UK Domain?", kind="text")).value, "0")
        # 'Which location are you applying for?' select picks home city Bengaluru
        res_loc = bare_engine.resolve(ScreeningQuestion(
            text="Which location are you applying for?",
            kind="select",
            options=["Select an option", "Bengaluru", "India"],
        ))
        self.assertIsNotNone(res_loc)
        self.assertEqual(res_loc.value, "Bengaluru")
        self.assertEqual(res_loc.matched_pattern, "intent:willingness_location_preferred")
        # Consent fits radio ["Yes"] even via 'i consent' polarity
        self.assertEqual(bare_engine.resolve(ScreeningQuestion(
            text="Ivanti has my consent to collect, store, and process my data.",
            kind="radio",
            options=["Yes"],
        )).value, "Yes")

        # Full config regression checks for #869-#906 + safety check on unlisted skill
        from naukri_agent.config import AgentConfig
        cfg = AgentConfig.load()
        fs_prof = next(p for p in cfg.profiles if "Full Stack" in p.name)
        cfg_engine = AnswerEngine(
            kb=list(cfg.answers.items()),
            profile_answers=fs_prof.answers,
            strict=True,
            experience=cfg.experience_for(fs_prof),
            home_location=cfg.candidate.location,
            job_screening_answers=fs_prof.job_screening_answers,
        )
        self.assertIsNone(cfg_engine.resolve(ScreeningQuestion(
            text="How many years of experience do you have in Cobol?", kind="text",
        )))
        self.assertEqual(cfg_engine.resolve(ScreeningQuestion(
            text="Are you comfortable with contractual role?", kind="radio", options=["Yes", "No"],
        )).value, "Yes")
        self.assertEqual(cfg_engine.resolve(ScreeningQuestion(
            text="Open for Hybrid working from noida location?(2-3 days from office)", kind="text",
        )).value, "Yes")
        self.assertEqual(cfg_engine.resolve(ScreeningQuestion(
            text="How many years of work experience do you have with NoSQL?", kind="text",
        )).value, "3")
        self.assertEqual(cfg_engine.resolve(ScreeningQuestion(
            text="Are you a citizen of the U.S., a lawful permanent resident of the U.S., or a non-U.S. citizen who is in the U.S. as an asylee or a refugee?", kind="radio", options=["Yes", "No"],
        )).value, "No")
        self.assertEqual(cfg_engine.resolve(ScreeningQuestion(
            text="Do you have LinkedIn account?", kind="text",
        )).value, "https://www.linkedin.com/in/maheshchitakoti")
        # #912 home city Yes/No uses intent:willingness_location_preferred (accepted by LinkedIn)
        res_blr = bare_engine.resolve(ScreeningQuestion(
            text="Are you able to work from Bengaluru?", kind="radio", options=["Yes", "No"],
        ))
        self.assertIsNotNone(res_blr)
        self.assertEqual(res_blr.value, "Yes")
        self.assertEqual(res_blr.matched_pattern, "intent:willingness_location_preferred")
        self.assertEqual(cfg_engine.resolve(ScreeningQuestion(
            text="Have you tested or evaluated an LLM, chatbot, RAG or AI agent system (not just used AI tools)?",
            kind="radio", options=["Yes", "No"],
        )).value, "Yes")
        self.assertEqual(cfg_engine.resolve(ScreeningQuestion(
            text="Have you run Amazon RDS, Aurora or DynamoDB in production?",
            kind="radio", options=["Yes", "No"],
        )).value, "No")
        # #936/#938 external video recording gate in chatbot -> skip_detail
        from naukri_agent.naukri.chatbot import assessment_skip_detail
        self.assertIsNotNone(assessment_skip_detail(
            "Required: record a 4-minute video at recruiting.docs-docs.com/apply/?track=engineer then type the email you used there."
        ))
        # #937 available to work from the office -> Yes
        self.assertEqual(bare_engine.resolve(ScreeningQuestion(
            text="Are you available to work from the office four days per week?",
            kind="radio", options=["Yes", "No"],
        )).value, "Yes")
        # #948/#949 out of 5 self-rating for mapped skills -> "4" (without KB)
        self.assertEqual(AnswerEngine(
            kb=[], profile_answers={}, strict=True,
            experience=ExperienceAnswers(total_years=3.0, skills={"python": 2.0, "generative ai": 2.0}),
        ).resolve(ScreeningQuestion(
            text="Rate yourself out of 5 in Python programming, including DSA, debugging and problem-solving, collectively.",
            kind="text",
        )).value, "4")
        self.assertEqual(AnswerEngine(
            kb=[], profile_answers={}, strict=True,
            experience=ExperienceAnswers(total_years=3.0, skills={"python": 2.0, "generative ai": 2.0}),
        ).resolve(ScreeningQuestion(
            text="Rate yourself out of 5 in Generative AI concepts, including RAG, embeddings, LLMs and agentic workflows.",
            kind="text",
        )).value, "4")
        # Config KB regressions for #939, #944-#947, #950
        self.assertEqual(cfg_engine.resolve(ScreeningQuestion(
            text="Are you Azure Certified in AZ-400", kind="radio", options=["Yes", "No"],
        )).value, "No")
        self.assertEqual(cfg_engine.resolve(ScreeningQuestion(
            text="Are you available for a video or in-person interview?", kind="radio", options=["No", "Yes"],
        )).value, "Yes")
        self.assertEqual(cfg_engine.resolve(ScreeningQuestion(
            text='If “Yes” to the previous question, have you subsequently either obtained citizenship, legal permanent resident status or asylum, from a country other than the ones in the previous question?',
            kind="radio", options=["Yes", "No"],
        )).value, "No")
        self.assertEqual(cfg_engine.resolve(ScreeningQuestion(
            text="If yes, please provide their name(s), their relationship to you and department(s) they work in (if known):",
            kind="text",
        )).value, "N/A")
        self.assertEqual(cfg_engine.resolve(ScreeningQuestion(
            text="If yes, please provide a list/details of the potential conflict of interest:",
            kind="text",
        )).value, "N/A")
        self.assertEqual(cfg_engine.resolve(ScreeningQuestion(
            text="Have you implemented Page Object Model (POM)?",
            kind="text",
        )).value, "Yes")

        # Diagnostics #846-#850 regressions:
        # 1. Text box + "Skip this question" chip must resolve real answer (CCTC? / ECTC?), NOT skip!
        res_cctc = cfg_engine.resolve(ScreeningQuestion(text="CCTC?", kind="text", options=["Skip this question"]))
        self.assertIsNotNone(res_cctc)
        self.assertEqual(res_cctc.value, "4")
        res_ectc = cfg_engine.resolve(ScreeningQuestion(text="ECTC?", kind="text", options=["Skip this question"]))
        self.assertIsNotNone(res_ectc)
        self.assertEqual(res_ectc.value, "7")
        # 2. Current Variable Compensation -> 0 (not Current CTC 4!)
        self.assertEqual(cfg_engine.resolve(ScreeningQuestion(text="Current Variable Compensation", kind="text")).value, "0")
        # 3. English proficiency must NOT fuzzy-match Hindi ("Conversational")
        eng_prof_engine = AnswerEngine(kb=[("what is your level of proficiency in hindi?*", "Conversational")], profile_answers={}, strict=True)
        self.assertIsNone(eng_prof_engine.resolve(ScreeningQuestion(
            text="What is your level of proficiency in English?*", kind="radio", options=["Beginner", "Conversational", "Fluent"]
        )))
        self.assertEqual(cfg_engine.resolve(ScreeningQuestion(
            text="What is your level of proficiency in English?*", kind="radio", options=["Beginner", "Conversational", "Fluent"]
        )).value, "Fluent")
        # 4. "Are you based out of Mumbai?" -> No
        self.assertEqual(bare_engine.resolve(ScreeningQuestion(
            text="Are you based out of Mumbai?", kind="radio", options=["Yes", "No"]
        )).value, "No")
        # 5. Title experience gate catches "(5-7) YOE" and "6-9 Y" when card/JD had no parsed numbers
        from naukri_agent.config import ExperienceRange
        rules = FilterRules(experience=ExperienceRange(min_years=0, max_years=3.5))
        fe = FilterEngine(rules)
        v_phonepe = fe.evaluate_card(Job("p1", "Software Engineer - Backend (5-7) YOE, Core", "PhonePe", "https://linkedin.com"))
        self.assertFalse(v_phonepe.passed)
        self.assertEqual(v_phonepe.reason, SkipReason.FILTER_EXPERIENCE)
        v_mlops = fe.evaluate_card(Job("p2", "Senior MLOps Engineer [DevOps] || 6-9 Y || Bangalore [Hybrid]", "Accedepro", "https://linkedin.com"))
        self.assertFalse(v_mlops.passed)
        self.assertEqual(v_mlops.reason, SkipReason.FILTER_EXPERIENCE)
        # 6. Extra KB/skill-map items from #846-#848
        self.assertEqual(cfg_engine.resolve(ScreeningQuestion(text="Country Code", kind="text")).value, "+91")
        self.assertEqual(cfg_engine.resolve(ScreeningQuestion(text="What Certification you have", kind="text")).value, "None")
        self.assertEqual(cfg_engine.resolve(ScreeningQuestion(text="Are you bearing Gulf Experience ?", kind="radio", options=["Yes", "No"])).value, "No")
        self.assertEqual(cfg_engine.resolve(ScreeningQuestion(text="Rel Exp in Prometheus, Grafana, Datadog?", kind="text")).value, "0")
        self.assertEqual(cfg_engine.resolve(ScreeningQuestion(
            text="If you have previously worked at LinkedIn or Microsoft, please provide your approver's name", kind="text"
        )).value, "N/A")

        # Regressions (#1090, #1091, #1098, #1102, #1103):
        self.assertEqual(
            bare_engine.resolve(ScreeningQuestion(
                text="Please note: Only submissions via the google form in JD will be reviewed. Kindly submit both, this LinkedIn submission and the Google Form - url mentioned in JD.",
                kind="radio",
                options=["Yes", "No"],
            )).value,
            "Yes",
        )
        from naukri_agent.platforms.linkedin import LinkedInPlatform
        li = object.__new__(LinkedInPlatform)
        li.answers = cfg_engine
        li._screening_review = []
        li_six = li._resolve_screening(ScreeningQuestion(
            text="Are you comfortable to work in a 6 days setup (Mon-Sat)?",
            kind="radio",
            options=["Yes", "No"],
        ))
        self.assertEqual(li_six.value, "Yes")
        self.assertEqual(li._screening_review, [])

        self.assertEqual(
            cfg_engine.resolve(ScreeningQuestion(
                text="How many years of experience do you have in Api Automation?", kind="text"
            )).value,
            "3",
        )
        self.assertEqual(
            cfg_engine.resolve(ScreeningQuestion(
                text="Do you have experience developing automation frameworks using TestNG / JUnit?", kind="text"
            )).value,
            "Yes",
        )
        self.assertEqual(
            bare_engine.resolve(ScreeningQuestion(
                text="Do you have experience developing automation frameworks using Cobol / JUnit?", kind="text"
            )).value,
            "No",
        )

        # Regressions (#1125 disability polarity, #1134 BTech/BE, #1135, #1136, #1139, #1140, #1141):
        self.assertEqual(
            cfg_engine.resolve(ScreeningQuestion(
                text="Do you have any kind of disability?", kind="radio", options=["Yes", "No"]
            )).value,
            "No",
        )
        self.assertEqual(
            bare_engine.resolve(ScreeningQuestion(
                text="Are you from a BTech/BE background?", kind="radio", options=["Yes", "No", "Skip this question"]
            )).value,
            "Yes",
        )
        self.assertEqual(
            cfg_engine.resolve(ScreeningQuestion(
                text="Availability/Notice",
                kind="select",
                options=["Select an option", "Immediate", "Less than 1 month", "1 month"],
            )).value,
            "Immediate",
        )
        self.assertEqual(
            bare_engine.resolve(ScreeningQuestion(
                text="Nationality", kind="select", options=["Select an option", "Afghanistan", "India", "United States"]
            )).value,
            "India",
        )
        self.assertEqual(
            cfg_engine.resolve(ScreeningQuestion(
                text="How many years of relevant work experience do you have?*",
                kind="select",
                options=["Select an option", "Fresher", "1 to 2 years", "2 to 4 years"],
            )).value,
            "2 to 4 years",
        )
        self.assertEqual(
            cfg_engine.resolve(ScreeningQuestion(
                text="How did you hear about this position?*",
                kind="select",
                options=["Select an option", "Walk In", "Job Portal", "Others"],
            )).value,
            "Job Portal",
        )
        self.assertTrue(bool(cfg_engine.resolve(ScreeningQuestion(text="Skill Set", kind="text")).value))
        # #1145 travel reimbursement benefit select must stay None (never pick 'Select an option')
        self.assertIsNone(cfg_engine.resolve(ScreeningQuestion(
            text="Is your travel to the office, the company provided/ reimbursement basis?",
            kind="select",
            options=["Select an option", "Company vehicle", "Own Vehicle (reimbursed)", "Own Vehicle (non-reimbursable)"],
        )))
        # Location fallback must skip 'Select an option' placeholder
        self.assertEqual(
            bare_engine.resolve(ScreeningQuestion(
                text="Preferred relocation city?",
                kind="select",
                options=["Select an option", "Mumbai", "Pune"],
            )).value,
            "Mumbai",
        )
        checklist = cfg_engine.resolve(ScreeningQuestion(
            text="Automation you have written yourself (pick all that apply)",
            kind="checkbox",
            options=["Web UI (Playwright, Cypress or Selenium)", "API", "Mobile (Appium, Maestro or Detox)", "Load (k6 or JMeter)", "None"],
        ))
        self.assertIsNotNone(checklist)
        self.assertEqual(
            checklist.value,
            "Web UI (Playwright, Cypress or Selenium) || API || Mobile (Appium, Maestro or Detox)",
        )


class TestRun899_900ReviewsAndGuards(unittest.IsolatedAsyncioTestCase):
    """Regression coverage for Run 899/900 (#1119-#1126) answers and guards."""

    def test_run899_900_screening_answers_and_plc_filter(self):
        from naukri_agent.config import AgentConfig
        from naukri_agent.core.filters import FilterEngine
        from naukri_agent.core.models import Job

        cfg = AgentConfig.load()
        ai_prof = next(p for p in cfg.profiles if p.name == "AI / Python Engineer")
        fs_prof = next(p for p in cfg.profiles if p.name == "Full Stack / Web Developer")
        eng = AnswerEngine(
            kb=[],
            profile_answers={**cfg.answers, **ai_prof.answers},
            experience=cfg.experience_for(ai_prof),
            home_location=cfg.candidate.location,
            strict=True,
        )

        self.assertEqual(
            eng.resolve(ScreeningQuestion("Current work Mode ?", "checkbox", ["Remote", "Hybrid", "WFO"])).value,
            "Remote",
        )
        self.assertEqual(
            eng.resolve(ScreeningQuestion("Are you a Fresher or Experienced?", "radio", ["Fresher", "Experienced"])).value,
            "Experienced",
        )
        self.assertEqual(
            eng.resolve(ScreeningQuestion("how much you will rate communication out of 10?", "text")).value,
            "8",
        )
        self.assertEqual(
            eng.resolve(ScreeningQuestion("How many years of experience do you have in Site Reliability Engineering?", "text")).value,
            "0",
        )
        self.assertEqual(
            eng.resolve(ScreeningQuestion("How many years of experience do you have in GA4?", "text")).value,
            "0",
        )
        self.assertEqual(
            eng.resolve(ScreeningQuestion("How many years of experience do you have in Data Analysis?", "text")).value,
            "1",
        )
        self.assertEqual(
            eng.resolve(ScreeningQuestion("How many years of experience do you have in HMI platform?", "text")).value,
            "0",
        )

        fe = FilterEngine(fs_prof.filters_for("recommended"))
        plc_job = Job(
            job_id="test-plc-hmi",
            title="Automation Engineer",
            company="Automation Systems",
            location="Bengaluru",
            url="https://example.com",
            platform="naukri",
            description="Ensure installation & commissioning, programming of PLC, HMI, VFD, SERVO.",
        )
        self.assertFalse(fe.evaluate_detail(plc_job).passed)

    async def test_impossible_disability_radio_marks_unfit_without_review_queue(self):
        from unittest.mock import AsyncMock, MagicMock, patch
        from naukri_agent.config import AgentConfig
        from naukri_agent.core.models import SkipReason
        from naukri_agent.naukri import chatbot as chatbot_mod
        from naukri_agent.naukri.chatbot import ChatbotHandler

        cfg = AgentConfig.load()
        ai_prof = next(p for p in cfg.profiles if p.name == "AI / Python Engineer")
        eng = AnswerEngine(
            kb=[],
            profile_answers={**cfg.answers, **ai_prof.answers},
            experience=cfg.experience_for(ai_prof),
            home_location=cfg.candidate.location,
            strict=True,
        )
        bot = ChatbotHandler(
            page=MagicMock(),
            answers=eng,
            policy=MagicMock(),
            max_questions=3,
            job_id="reco-test-disability",
        )
        bot.close = AsyncMock()
        bot._current_question = AsyncMock(
            return_value=ScreeningQuestion(
                text="What kind of disability do you have?",
                kind="radio",
                options=["Low Vision", "Hearing Impairment", "Specific Learning Disabilities"],
            )
        )

        on_unanswered = AsyncMock()
        with patch.object(chatbot_mod, "first_visible", new=AsyncMock(return_value=None)):
            res = await bot.run(on_unanswered=on_unanswered)
        self.assertEqual(res.unfit_reason, SkipReason.STUCK_FLOW)
        self.assertIn("disability", res.unfit.lower())
        self.assertEqual(res.unanswered, [])
        on_unanswered.assert_not_awaited()
        bot.close.assert_awaited_once()

    def test_run902_screening_answers(self):
        from naukri_agent.config import AgentConfig

        cfg = AgentConfig.load()
        fs_prof = next(p for p in cfg.profiles if p.name == "Full Stack / Web Developer")
        eng = AnswerEngine(
            kb=[],
            profile_answers={**cfg.answers, **fs_prof.answers},
            experience=cfg.experience_for(fs_prof),
            home_location=cfg.candidate.location,
            strict=True,
        )

        self.assertEqual(
            eng.resolve(ScreeningQuestion("How many years of experience do you have in Test Complete?", "text")).value,
            "0",
        )
        self.assertEqual(
            eng.resolve(ScreeningQuestion("How many years of experience do you have in A2A?", "text")).value,
            "0",
        )
        self.assertEqual(
            eng.resolve(ScreeningQuestion("How many years of work experience do you have with Assertions?", "text")).value,
            "3",
        )
        self.assertEqual(
            eng.resolve(
                ScreeningQuestion(
                    "What is your level of proficiency in English?*",
                    "select",
                    ["Select an option", "None", "Conversational", "Professional", "Native or bilingual"],
                )
            ).value,
            "Professional",
        )
        self.assertEqual(
            eng.resolve(
                ScreeningQuestion(
                    "Have you independently developed and delivered a software project or feature from initial planning to production deployment?",
                    "radio",
                    ["Yes", "No"],
                )
            ).value,
            "Yes",
        )
        self.assertEqual(
            eng.resolve(
                ScreeningQuestion(
                    "We will be doing last 5 years of extensive employment references. Please confirm if you are ok with this.",
                    "radio",
                    ["Yes", "No"],
                )
            ).value,
            "Yes",
        )
        self.assertEqual(
            eng.resolve(
                ScreeningQuestion(
                    "Have you independently managed client interactions, requirement gathering, solution design, and end-to-end application deployment?",
                    "radio",
                    ["Yes", "No"],
                )
            ).value,
            "Yes",
        )


class TestRun905_910ReviewsAndCutshortRedesign(unittest.IsolatedAsyncioTestCase):
    """Regressions for Runs #905-#910 (#1161-#1185, LinkedIn numeric blocks, Cutshort redesigned inbox)."""

    def test_run905_910_answers_and_linkedin_numeric_guards(self):
        from naukri_agent.config import AgentConfig
        from naukri_agent.platforms.linkedin import LinkedInPlatform

        cfg = AgentConfig.load()
        fs_prof = next(p for p in cfg.profiles if "Full Stack" in p.name)
        ai_prof = next(p for p in cfg.profiles if "AI" in p.name)

        def make_li(prof):
            eng = AnswerEngine(
                kb=list(cfg.answers.items()),
                profile_answers=prof.answers,
                strict=True,
                experience=cfg.experience_for(prof),
                home_location=cfg.candidate.location,
                job_screening_answers=prof.job_screening_answers,
            )
            li = object.__new__(LinkedInPlatform)
            li.answers = eng
            li._screening_review = []
            return eng, li

        ai_eng, ai_li = make_li(ai_prof)
        fs_eng, fs_li = make_li(fs_prof)

        self.assertEqual(fs_eng.resolve(ScreeningQuestion(
            "Do you currently hold a valid AZ-104 (Microsoft Azure Administrator Associate) certification?",
            "radio", ["Yes", "No"],
        )).value, "No")
        self.assertEqual(ai_li._resolve_screening(ScreeningQuestion(
            "What is your preferred pronoun?",
            "select", ["Select an option", "He/Him", "She/Her", "They/Them", "Prefer not to answer"],
        )).value, "He/Him")
        self.assertEqual(ai_li._resolve_screening(ScreeningQuestion(
            "The interview may be recorded in various formats, including audio, video, and/or transcript, and reviewed by EarnIn’s hiring team for internal evaluation purposes only.",
            "select", ["Select an option", "I understand and provide consent.", "I do not consent to a recorded interview."],
        )).value, "I understand and provide consent.")
        self.assertEqual(ai_li._resolve_screening(ScreeningQuestion(
            "Have you previously applied to a role at EarnIn?", "radio", ["Yes", "No"],
        )).value, "No")
        self.assertEqual(ai_li._resolve_screening(ScreeningQuestion(
            "Are you currently pursuing a Bachelor's or Master's degree (B.E., B.Tech, M.Tech, or equivalent) in Computer Science, Software Engineering, or a related field from an Indian university?",
            "radio", ["Yes", "No"],
        )).value, "No")
        self.assertEqual(ai_eng.resolve(ScreeningQuestion(
            "Have you completed or are you currently pursuing a Bachelor's degree?",
            "radio", ["Yes", "No"],
        )).value, "Yes")
        self.assertEqual(ai_li._resolve_screening(ScreeningQuestion(
            "Are you familiar with Python and comfortable working with APIs, data pipelines, or scripting?",
            "radio", ["Yes", "No"],
        )).value, "Yes")
        self.assertEqual(ai_li._resolve_screening(ScreeningQuestion(
            "Do you have a preferred name you would like to be called?", "text",
        )).value, "Mahesh")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion(
            "Do you have a Gulf Driving Licence ?", "radio", ["Yes", "No"],
        )).value, "No")
        self.assertEqual(fs_li._resolve_screening(ScreeningQuestion(
            "Can you able to join immediately?", "radio", ["Yes", "No"],
        )).value, "Yes")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion(
            "How many years of experience do you have as Software Engineer ?",
            "radio", ["No experience", "<3 years", "3-4 years", "4-5 years"],
        )).value, "3-4 years")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion(
            "How many years of experience do you have in QA engineer?", "text",
        )).value, "3")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion(
            "How many years of experience do you have in RCM ?",
            "radio", ["No experience", "<2 years", "2-3 years"],
        )).value, "No experience")
        # Multi Recruit SQL years box must not be hijacked by prose list "which backend experience you have?"
        sql_res = fs_eng.resolve(ScreeningQuestion(
            "How many years of experience do you have in SQL and backend database testing (SQL queries, joins, DB validation)?",
            "text",
        ))
        self.assertIsNotNone(sql_res)
        self.assertEqual(sql_res.value, "3")
        # Programmers.io "What is your experience with Docker and Kubernetes?" (text) must never answer "Yes"
        k8s_res = ai_eng.resolve(ScreeningQuestion(
            "What is your experience with Docker and Kubernetes?", "text",
        ))
        self.assertTrue(k8s_res is None or k8s_res.value != "Yes")
        # Remaining resolved reviews (#1138, #1157-#1160, #1168, #1170, #1171, #1173-#1182)
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("Street", "text")).value, "Bengaluru, Karnataka")
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("What is your primary mailing address?", "text")).value, "Bengaluru, Karnataka, India - 560060")
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("How many years of experience do you have in Apache Airflow?", "text")).value, "0")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("Have you independently managed Azure Entra ID, subscriptions, IAM, and access permissions?", "radio", ["Yes", "No"])).value, "No")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("Have you configured and managed Azure VMs, App Services, networking, and security?", "radio", ["Yes", "No"])).value, "Yes")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("Have you independently managed AWS EC2, IAM, AWS Organizations, VPC, and security groups?", "radio", ["Yes", "No"])).value, "No")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("How many years of experience do you have in JIRA?", "text")).value, "2")
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("How many years of experience do you have in ITIL Process?", "text")).value, "0")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("Have you worked for Network & Telecom Domain?", "radio", ["Yes", "No"])).value, "No")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("How many years of work experience do you have with E-Commerce Integration?", "text")).value, "0")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("How many years of experience do you have working at product-based startups?", "text")).value, "3")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("Experience in lambda & sqs?", "radio", ["Yes", "No"])).value, "No")
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("How many years of experience do you have in Openshift ?", "radio", ["No experience", "<3 years", "3-4 years"])).value, "No experience")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("How many years of experience do you have in Product Engineering?", "text")).value, "3")

    async def test_cutshort_redesigned_inbox_scan_and_pane_resolution(self):
        from time import monotonic
        from unittest.mock import AsyncMock, MagicMock
        from playwright.async_api import async_playwright
        from naukri_agent.platforms.cutshort import CutshortPlatform

        html = """<!doctype html><html><body>
        <div id="inbox-list-applied">
          <button type="button" aria-label="Product Engineer at JotPsych, last updated Yesterday">
            <span>Product Engineer</span><span>Yesterday</span><span>at JotPsych</span>
          </button>
        </div>
        <div id="right-wrapper">
          <div id="pane" class="sc-6abc3e11-3">Select a thread</div>
        </div>
        <script>
        document.querySelector("#inbox-list-applied button").addEventListener("click", () => {
          document.getElementById("pane").innerHTML = `
            <div>Product Engineer at JotPsych</div>
            <a href="https://cutshort.io/job/Product-Engineer-JotPsych-abc">View full job description</a>
            <button type="button">Got hired</button>
          `;
        });
        </script>
        </body></html>"""

        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            page = await browser.new_page()
            try:
                await page.set_content(html)
                plat = object.__new__(CutshortPlatform)
                plat.page = page
                plat.artifacts = MagicMock(dump_html=AsyncMock())
                plat.questionnaire_stats = dict(
                    checked=0, submitted=0, already_submitted=0,
                    stale=0, unknown_age=0, unconfirmed=0, incomplete=0,
                )
                opened = []

                async def fake_answer(pane, key, unanswered, expected_questionnaire, **kwargs):
                    opened.append(key)
                    return True

                plat._answer_current_chat = fake_answer
                seen_jobs: set[str] = set()
                await plat._scan_message_rows(
                    page.locator("#inbox-list-applied"),
                    set(),
                    [],
                    deadline=monotonic() + 20.0,
                    pending=True,
                    seen_jobs=seen_jobs,
                )
                self.assertEqual(plat.questionnaire_stats["unconfirmed"], 0)
                self.assertIn(("JotPsych", "Product Engineer"), opened)
                self.assertIn("/job/Product-Engineer-JotPsych-abc", seen_jobs)
            finally:
                await browser.close()


class TestRun913_914ReviewsAndFixes(unittest.TestCase):
    """Regression coverage for Run 913/914 (#1186-#1204) screening questions."""

    def test_run913_914_all_pending_questions_resolved(self):
        from naukri_agent.config import AgentConfig

        cfg = AgentConfig.load()
        ai_prof = next(p for p in cfg.profiles if p.name == "AI / Python Engineer")
        fs_prof = next(p for p in cfg.profiles if p.name == "Full Stack / Web Developer")
        ai_eng = AnswerEngine(
            kb=[],
            profile_answers={**cfg.answers, **ai_prof.answers},
            experience=cfg.experience_for(ai_prof),
            home_location=cfg.candidate.location,
            strict=True,
        )
        fs_eng = AnswerEngine(
            kb=[],
            profile_answers={**cfg.answers, **fs_prof.answers},
            experience=cfg.experience_for(fs_prof),
            home_location=cfg.candidate.location,
            strict=True,
        )

        self.assertEqual(fs_eng.resolve(ScreeningQuestion("Do you have an understanding of AWS services such as EC2, ECS, RDS or S3 and CI/CD pipelines?", "radio", ["Yes", "No"])).value, "Yes")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("How many years of Playright automation experience do you have ?", "text")).value, "3")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("How many years of work experience do you have with Distributed Systems?", "text")).value, "2")
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("Are you willing on contract as this is a contractual role", "radio", ["Yes", "No"])).value, "Yes")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("Are you fluent in both English and Hindi", "text")).value, "Yes")
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("How many years of experience do you have in L2 Production Support?", "text")).value, "0")
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("How many years of experience do you have in SDET?", "text")).value, "3")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("How many years of experience do you have in SDET?", "text")).value, "3")
        self.assertEqual(
            ai_eng.resolve(ScreeningQuestion(
                "How many years of experience do Are you an ex-Infosys employee? If Yes: Please provide your Infosys Employee ID, If No: Mention NA",
                "text",
            )).value,
            "NA",
        )
        self.assertEqual(
            fs_eng.resolve(ScreeningQuestion(
                'If you answered "Yes" to either question, will you continue these roles if employed by Ivanti?',
                "radio",
                ["Yes", "No"],
            )).value,
            "No",
        )
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("How many E's are in 17?", "text")).value, "4")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("How many years of experience do you have in JSON?", "text")).value, "3")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("How many years of experience do you have in Groovy?", "text")).value, "0")
        self.assertEqual(
            fs_eng.resolve(ScreeningQuestion(
                "How many years of experience do you have in Trading Platform ?",
                "checkbox",
                ["No experience", "<2 years", "2-3 years", "3-4 years", ">4 years"],
            )).value,
            "No experience",
        )
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("Is your current role backend heavy ?", "radio", ["Yes", "No"])).value, "Yes")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("How many years of experience do you have in Test Case Design?", "text")).value, "3")


class TestRun920_922ReviewsAndFixes(unittest.TestCase):
    """Regression coverage for Run 915-922 (#1206-#1275) screening questions."""

    def test_run920_922_all_pending_questions_resolved(self):
        from naukri_agent.config import AgentConfig

        cfg = AgentConfig.load()
        ai_prof = next(p for p in cfg.profiles if p.name == "AI / Python Engineer")
        fs_prof = next(p for p in cfg.profiles if p.name == "Full Stack / Web Developer")
        ai_eng = AnswerEngine(
            kb=[],
            profile_answers={**cfg.answers, **ai_prof.answers},
            experience=cfg.experience_for(ai_prof),
            home_location=cfg.candidate.location,
            strict=True,
        )
        fs_eng = AnswerEngine(
            kb=[],
            profile_answers={**cfg.answers, **fs_prof.answers},
            experience=cfg.experience_for(fs_prof),
            home_location=cfg.candidate.location,
            strict=True,
        )

        self.assertEqual(ai_eng.resolve(ScreeningQuestion("How many years of experience do you have in Data Operations?", "text")).value, "0")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("How many years of experience do you have with Infrastructure as Code?", "text")).value, "0")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("Location", "radio", ["Local", "Outstation"])).value, "Local")
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("Location", "radio", ["Local", "Outstation"])).value, "Local")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("How many years of experience do you have in Watermelon?", "text")).value, "0")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("How many years of experience do you have in Software Engineering?", "text")).value, "3")
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("How many years of experience do you have in Software Engineering?", "text")).value, "3")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("Experince in SQL & MySQL", "text")).value, "3")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("How many years of experience do you have in Katalon?", "text")).value, "0")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("How many years of experience do you have in Boomi?", "text")).value, "0")
        self.assertEqual(
            fs_eng.resolve(ScreeningQuestion(
                "Is your Mechanical Engineering Degree Attested by MEA, HRD & Saudi Embassy ?",
                "radio",
                ["Yes, my Degree is attested", "No, my Degree is not attested"],
            )).value,
            "No, my Degree is not attested",
        )
        self.assertIn("Depends()", ai_eng.resolve(ScreeningQuestion("what is Dependency Injection in FAST API ?", "text")).value)
        self.assertEqual(
            fs_eng.resolve(ScreeningQuestion("Please indicate your experiece in number of years", "radio", ["1-4", "4-6", "6-8", "8+"])).value,
            "1-4",
        )
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("How many years of experience do you have in Version Control?", "text")).value, "3")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("do you have experience in process Automation, workflow automation, how many years", "text")).value, "2")
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("How many years of experience do you have in Primary Research?", "text")).value, "0")
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("How many years of experience do you have in HR Analytics?", "text")).value, "0")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("How many years of experience do you have in Banking Sector?", "text")).value, "0")
        # Run 928-931 (#1277-#1279) + boolean non-numeric guard
        self.assertIn("FastAPI", fs_eng.resolve(ScreeningQuestion("What are the other techstack experience you have?", "text")).value)
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("What is your current & active WhatsApp number ?", "text")).value, "9481777227")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("Are you from test Management Domain ?", "text")).value, "No")
        self.assertEqual(
            fs_eng.resolve(ScreeningQuestion(
                "Do you have production experience with both React.js (with TypeScript) and Node.js (NestJS or Express)?",
                "text",
            )).value,
            "Yes",
        )
        # Run 933 (#1282): version digits in product names must not hijack Do-you-have checks
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("Do you have Experience in IBM ELM7?", "text")).value, "No")
        self.assertIsNone(fs_eng.resolve(ScreeningQuestion("How many years of experience do you have in IBM ELM7?", "text")))
        # Run 935 (#1283-#1285)
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("Have you worked with PostGIS or other geospatial data (maps, pipelines, coordinates)?", "text")).value, "No")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("How many years of experience do you have in Hubspot?", "text")).value, "0")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("How many years experience in application Support?", "text")).value, "0")
        # Run 936-943 (#1286-#1298, #1301)
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("Please give all ranks in any competitive exams you have taken (e. g. EAMCET 4,294, Polycet 304, GMAT 690).", "text")).value, "N/A")
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("How many years of experience do you have in Dialogflow?", "text")).value, "0")
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("what is your current city ?", "text")).value, "Bengaluru")
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("How many years of work experience do you have with 5G?", "text")).value, "0")
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("How many years of work experience do you have with AIML?", "text")).value, "2")
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("How much is your total IT work experience?", "text")).value, "3")
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("Are you from fintech/banking/insurance or similar  domain", "radio", ["Yes", "No"])).value, "No")
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("Please apply if you have 7 years of experience", "text")).value, "No")
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("Please drop your LinkedIn", "text")).value, "https://www.linkedin.com/in/maheshchitakoti")
        self.assertIn("RBAC", ai_eng.resolve(ScreeningQuestion("Have you designed application architecture involving multi-tenancy, roles, permissions and audit trails?", "text")).value)
        self.assertEqual(
            fs_eng.resolve(ScreeningQuestion(
                "Educational Qualification",
                "radio",
                ["B.E/BTech Electrical /Electronics", "M.E/M.Tech Electronics/Electrical", "Computer Science or related", "Others"],
            )).value,
            "Computer Science or related",
        )
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("Were you a top 5% performer academically in your class?", "radio", ["Yes", "No"])).value, "No")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("Are you a top 5% performer professionally in your current company?", "radio", ["Yes", "No"])).value, "No")
        self.assertEqual(
            fs_eng.resolve(ScreeningQuestion(
                "How many years of experience do you have as Software Developer ?",
                "radio",
                ["No experience", "<3 years", "3-4 years", "4-5 years", ">5 years"],
            )).value,
            "3-4 years",
        )
        # Run 945-949 (#1302-#1324) + LinkedIn blockers
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("How many years of experience do you have in RF?", "text")).value, "0")
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("How many years of experience do you have in Vector DB?", "text")).value, "2")
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("How many years of experience do you have in Codex?", "text")).value, "0")
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("Have you developed automation frameworks from scratch?", "text")).value, "Yes")
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("Which automation platform have you used most extensively?", "radio", ["n8n", "Make", "Zapier", "Power Automate", "Other"])).value, "Other")
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("How many years of experience do you have in Business Rule Engine?", "text")).value, "0")
        self.assertIn("LangGraph", ai_eng.resolve(ScreeningQuestion("Have you experimented with AI agents, LangChain, LangGraph, CrewAI or similar agent frameworks?", "text")).value)
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("How many years of experience do you have in IVR?", "text")).value, "0")
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("What is your primary scripting language?", "text")).value, "Python")
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("How much experience do you have in ETL?", "radio", ["Not much", "6 months - 1 year", "1-2 years", "2-3 years", "3-5 years", "5+ years"])).value, "6 months - 1 year")
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("Have you worked with all 3 stages of ETL?", "radio", ["No, only with 1 or 2 stages", "Yes, with all 3"])).value, "No, only with 1 or 2 stages")
        self.assertIn("RAG", ai_eng.resolve(ScreeningQuestion("Describe one feature you built recently and how you tested it.", "text")).value)
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("How many years of work experience do you have with Bedrock?", "text")).value, "0")
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("Where did you learn about Miratech?*", "select", ["Select an option", "LinkedIn", "Naukri job portal"])).value, "LinkedIn")
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("What are your financial expectations (monthly gross)?", "text")).value, "58000")
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("How would you rate your proficiency in Golang on a scale of 1 to 5?", "text")).value, "1")
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("How many years of experience you have ?", "text")).value, "3")
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("Are you using any AI tool or agent in day to day work?", "radio", ["Yes", "No"])).value, "Yes")
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("How many LLM or agent features have you personally shipped to real users (not demos or POCs)?", "text")).value, "3")
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("How many AI feature areas have you owned end to end, from design through production monitoring?", "text")).value, "2")
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("For the largest AI feature you shipped, roughly how many active users or requests per day did it serve?", "text")).value, "500")
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("How many AI security incidents or red-team findings (jailbreaks, data leakage, tool misuse) have you investigated and fixed?", "text")).value, "0")
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("In your recent AI/ML projects, have you had significant hands-on ownership of model/AI solution development, including data preparation/feature engineering, model selection or development, evaluation,", "radio", ["Yes", "No"])).value, "Yes")
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("Do you have 8 to 12 years of experience as a React Full Stack Developer using both React and Node?", "text")).value, "No")
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("Must have strong experience with CI/CD tools (Jenkins / GitHub Actions / GitLab CI)", "text")).value, "Yes")
        # Run 951-952 (#1326-#1330)
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("How many years of experience do you have in Signal Processing?", "text")).value, "0")
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("Have you independently handled client calls, requirement gathering, technical discussions and product demonstrations?", "text")).value, "Yes")
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("What is your level of experience with databases?", "radio", ["Advanced", "Intermediate", "Basic", "No experience"])).value, "Intermediate")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("How many years of experience do you have in  Quantum HPC integration?", "text")).value, "0")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("How many years of experience do you have in Flask?", "text")).value, "1")
        # Run 954-955 (#1332-#1334)
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("Have you worked on finance, accounting, or ERP-related automation projects?", "radio", ["Yes, extensively", "Yes, occasionally", "Limited exposure", "No"])).value, "No")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("How many years of work experience do you have with Application Architecture?", "text")).value, "1")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("How many years of work experience do you have with Data Architecture?", "text")).value, "0")
        # Run 965 (#1342)
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("How many years of experience do you have in GeoPandas?", "text")).value, "0")
        # Run 962/964 (#1337-#1341)
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("Available Date of Joining", "text")).value, "Immediate")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("How many years of experience do you have in Elixir?", "text")).value, "0")
        self.assertIn("WorkBridge", ai_eng.resolve(ScreeningQuestion("Describe the best AI system you shipped: the problem, your own part, the tech used and a link. (5 6 lines)", "text")).value)
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("How many years of experience do you have in Amazon Sqs?", "text")).value, "0")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("How many years of experience do you have in Dax?", "text")).value, "0")
        # Run 972/973 (#1343, #1347, #1348)
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("Please mention if you have offer, if any.", "text")).value, "No")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("How many years of experience do you have in Apache?", "text")).value, "0")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("How many years of experience do you have in Multithreading?", "text")).value, "0")
        # Run 974/980 (#1351, #1354, #1355, #1357, #1358 + Sigmoid API Gateway false positive)
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("How Much Experience in RestApi?", "text")).value, "3")
        self.assertEqual(ai_eng.resolve(ScreeningQuestion("How many years of experience do you have to automate planning fiber telecom solutions?", "text")).value, "0")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("How many years of experience do you have in Test Management?", "text")).value, "0")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("How many years of experience do you have in Phoenix Framework?", "text")).value, "0")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("How many years of experience do you have in Socket Programming?", "text")).value, "0")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("2. Do you have hands-on experience with Broadcom Layer 7 API Gateway or similar API gateways such as Apigee, Kong or Azure API Management (APIM)?", "radio", ["Yes", "No"])).value, "No")
        # Run 993/1000 (#1359-#1362)
        self.assertEqual(
            fs_eng.resolve(ScreeningQuestion(
                "What is your hands-on level with Infrastructure as Code (Terraform or AWS CloudFormation)?",
                "radio",
                [
                    "I am currently learning / only have theoretical knowledge",
                    "I have run existing Terraform scripts created by others",
                    "Written and deployed Terraform / CloudFormation from scratch in production or sandboxes",
                ],
            )).value,
            "I am currently learning / only have theoretical knowledge",
        )
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("How many years of experience do you have in Oops Programming?", "text")).value, "3")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("How many years of experience do you have in Electrical Drawings?", "text")).value, "0")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("How many years of experience do you have in RDBMS?", "text")).value, "3")
        # Run 1003 (#1365)
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("Have you written Python/Go scripts to call REST APIs, handle OAuth/API keys/tokens, and parse JSON responses?", "radio", ["Yes", "No"])).value, "Yes")
        # Run 1014 (#1366-#1367)
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("Availability for the Virtaul Interview?", "radio", ["Yes", "No", "Skip this question"])).value, "Yes")
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("How many years of experience do you have in mulesoft?", "text")).value, "0")
        # Run 1016 (#1368)
        self.assertEqual(fs_eng.resolve(ScreeningQuestion("How many years of experience do you have in Capital Market?", "text")).value, "0")


class TestCutshortPreselectedRow(unittest.IsolatedAsyncioTestCase):
    async def test_cutshort_new_inbox_layout_opens_preselected_first_row(self):
        """When Cutshort auto-selects row 0 on initial page load and styled-components
        hashes rotate (structural_fallback), row 0 still resolves cleanly without
        tripping the cross-thread href-switch guard."""
        from time import monotonic
        from unittest.mock import AsyncMock, MagicMock
        from playwright.async_api import async_playwright
        from naukri_agent.platforms.cutshort import CutshortPlatform

        html = """<!doctype html><html><body>
        <div id="tabpanel-awaiting" role="tabpanel">
          <button aria-label="Software Craftsperson/Typescript- II at Incubyte, last updated 1 hour ago">
            Software Craftsperson/Typescript- II at Incubyte
          </button>
          <button aria-label="AI Engineer at Macrosense, last updated 2 hours ago">
            AI Engineer at Macrosense
          </button>
        </div>
        <div id="main-pane">
          <div>Incubyte</div>
          <div>Software Craftsperson/Typescript- II</div>
          <div>Got hired</div>
          <a href="https://cutshort.io/job/incubyte-ts">View full job description</a>
          <div id="message_response_type_screening"></div>
        </div>
        <script>
        const panes = {
          0: `<div>Incubyte</div><div>Software Craftsperson/Typescript- II</div><div>Got hired</div><a href="https://cutshort.io/job/incubyte-ts">View full job description</a>`,
          1: `<div>Macrosense</div><div>AI Engineer</div><div>Got hired</div><a href="https://cutshort.io/job/macrosense-ai">View full job description</a>`,
        };
        document.querySelectorAll("button[aria-label]").forEach((btn, idx) => {
          btn.addEventListener("click", () => {
            document.getElementById("main-pane").innerHTML = panes[idx];
          });
        });
        </script>
        </body></html>"""

        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            page = await browser.new_page()
            try:
                await page.set_content(html)
                plat = object.__new__(CutshortPlatform)
                plat.page = page
                plat.artifacts = MagicMock(dump_html=AsyncMock())
                plat.questionnaire_stats = dict(
                    checked=0, submitted=0, already_submitted=0,
                    stale=0, unknown_age=0, unconfirmed=0, incomplete=0,
                )
                opened = []

                async def fake_answer(pane, key, unanswered, expected_questionnaire, **kwargs):
                    opened.append(key)
                    return True

                plat._answer_current_chat = fake_answer
                await plat._scan_message_rows(
                    page.locator("#tabpanel-awaiting"),
                    set(),
                    [],
                    deadline=monotonic() + 20.0,
                    pending=True,
                )
                self.assertEqual(plat.questionnaire_stats["unconfirmed"], 0)
                self.assertEqual(
                    opened,
                    [
                        ("Incubyte", "Software Craftsperson/Typescript- II"),
                        ("Macrosense", "AI Engineer"),
                    ],
                )
            finally:
                await browser.close()


if __name__ == "__main__":
    unittest.main()
