import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from naukri_agent.config import AgentConfig
from naukri_agent.core.answers import AnswerEngine, ExperienceAnswers
from naukri_agent.core.filters import FilterEngine
from naukri_agent.core.models import Job, ScreeningQuestion, SkipReason
from naukri_agent.core.orchestrator import Orchestrator
from naukri_agent.naukri.apply import ApplyEngine
from naukri_agent.naukri.search import JobSearcher
from naukri_agent.notify.notifier import header_prefix


class TestArchivedAnswerRegressions(unittest.TestCase):
    def test_listed_skill_without_verified_years_stays_in_review(self):
        config = AgentConfig.load()
        profile = config.active_profiles(account="primary")[0]
        engine = AnswerEngine([], experience=config.experience_for(profile))
        self.assertIsNone(engine.resolve(ScreeningQuestion(
            "How many years of experience do you have in Pydantic?", "text",
        )))
        self.assertEqual(engine.resolve(ScreeningQuestion(
            "Do you have experience with Pydantic?", "radio", ["Yes", "No"],
        )).value, "Yes")
        self.assertEqual(engine.resolve(ScreeningQuestion(
            "How many years of experience do you have in Appium?", "text",
        )).value, "2")

    def test_generic_testing_years_do_not_answer_unverified_tools(self):
        config = AgentConfig.load()
        profile = config.active_profiles(account="secondary")[0]
        engine = AnswerEngine([], experience=config.experience_for(profile))
        for skill in ("Cypress testing", "UnknownTool testing", "Cypress and Playwright"):
            with self.subTest(skill=skill):
                self.assertIsNone(engine.resolve(ScreeningQuestion(
                    f"How many years of experience do you have in {skill}?", "text",
                )))
        for skill in ("software testing", "Cypress or Playwright"):
            with self.subTest(skill=skill):
                self.assertEqual(engine.resolve(ScreeningQuestion(
                    f"How many years of experience do you have in {skill}?", "text",
                )).value, "3")

    def test_job_scoped_permit_answer_cannot_transfer_to_another_listing(self):
        config = AgentConfig.load()
        profile = config.active_profiles(account="secondary")[0]
        engine = AnswerEngine([], job_screening_answers=profile.job_screening_answers)
        text = "Would need a work permit to work in location of application?"
        q = ScreeningQuestion(text, "radio", ["Yes", "No"])
        self.assertEqual(engine.resolve(q, job_id="reco-051126014304").value, "No")
        self.assertIsNone(engine.resolve(q, job_id="reco-other"))
        changed = ScreeningQuestion(text, "radio", ["Yes", "No, I already hold a permit"])
        self.assertIsNone(engine.resolve(changed, job_id="reco-051126014304"))

    def test_question_alert_has_review_status(self):
        self.assertEqual(header_prefix("review"), "❓ REVIEW")

    def test_career_aspiration_does_not_get_a_willingness_answer(self):
        engine = AnswerEngine([])
        text = "Which of the following best describes your long-term career aspiration?"
        self.assertIsNone(engine.resolve(ScreeningQuestion(text, "unknown")))
        self.assertIsNone(engine.resolve(ScreeningQuestion(text, "radio", ["Technical lead", "Manager"])))
        self.assertEqual(
            engine.resolve(ScreeningQuestion("Are you willing to work onsite?", "radio", ["Yes", "No"])).value,
            "Yes",
        )

    def test_distinct_salary_and_experience_fields_do_not_reuse_generic_facts(self):
        config = AgentConfig.load()
        profile = config.active_profiles(account="secondary")[0]
        engine = AnswerEngine([], profile_answers={**config.answers, **profile.answers},
                              experience=config.experience_for(profile))
        for prompt in (
            "What is your current in hand salary ?",
            "Please select your total additional months of experience:*",
        ):
            with self.subTest(prompt=prompt):
                self.assertIsNone(engine.resolve(ScreeningQuestion(prompt, "text")))
        for prompt in (
            "How many years of experience do you have building backend services and APIs?",
            "How many years of work experience do you have with Test Automation?",
        ):
            self.assertEqual(engine.resolve(ScreeningQuestion(prompt, "text")).value, "3")
        for prompt, expected in (
            ("Total Years of Experience in Devops Role?", "2"),
            ("How many years of experience do you have in Node.js and its frameworks (Strapi, Express, NestJS)?", "3"),
        ):
            self.assertEqual(engine.resolve(ScreeningQuestion(prompt, "text")).value, expected)

    def test_explicit_genai_minimum_is_separate_from_total_experience(self):
        config = AgentConfig.load()
        profile = config.active_profiles(account="primary")[0]
        engine = FilterEngine(profile.filters_for("recommended"), profile.to_candidate_profile(config))
        job = Job("instahyre-429094", "Data Scientist - LLM Training and Fine Tuning", "Prismforce", "",
                  platform="instahyre", min_experience=3)
        job.description = "Requirements: 3-5 years of hands-on experience in Gen AI and NLP."
        self.assertEqual(engine.evaluate_detail(job).reason, SkipReason.FILTER_EXPERIENCE)
        job.description = "Requirements: 2 years of hands-on experience in Gen AI and NLP."
        self.assertTrue(engine.evaluate_detail(job).passed)

    def test_mobile_experience_cannot_use_phone_number(self):
        engine = AnswerEngine(
            [], profile_answers={"mobile": "1234567890"},
            experience=ExperienceAnswers(total_years=3, default_years=1, skills={"python": 3}),
        )
        self.assertIsNone(engine.resolve(ScreeningQuestion(
            "How many years of experience do you have in Mobile Automation Testing?", "text",
        )))

    def test_unlisted_numeric_tenure_is_reviewed(self):
        engine = AnswerEngine([], experience=ExperienceAnswers(
            total_years=3, default_years=1, skills={"python": 3},
        ))
        for skill in ("Postman", "Websocket", "Site Reliability Engineering", "Webdriver IO"):
            with self.subTest(skill=skill):
                self.assertIsNone(engine.resolve(ScreeningQuestion(
                    f"How many years of experience do you have in {skill}?", "text",
                )))

    def test_generic_testing_cannot_override_explicit_zero(self):
        engine = AnswerEngine([], profile_answers={"experience in testing": "3"},
                              experience=ExperienceAnswers(skills={"selenium": 0, "automation": 1}))
        for skill in ("Selenium Testing", "Automation Selenium"):
            answer = engine.resolve(ScreeningQuestion(
                f"How many years of experience do you have in {skill}?", "text",
            ))
            self.assertIsNotNone(answer)
            self.assertEqual(answer.value, "0")


class TestProfileSkillAnswer(unittest.IsolatedAsyncioTestCase):
    async def test_confirmation_title_and_url_do_not_prove_submission(self):
        engine = object.__new__(ApplyEngine)
        engine.page = MagicMock()
        engine.page.goto = AsyncMock()
        engine.page.title = AsyncMock(return_value="Apply Confirmation")
        engine.page.url = "https://www.naukri.com/apply/confirmation"
        engine.nav_timeout_ms = 1000
        with (
            patch("naukri_agent.naukri.apply.first_visible", new=AsyncMock(return_value=None)),
            patch("naukri_agent.naukri.apply.human_pause", new=AsyncMock()),
        ):
            self.assertEqual(await engine._verify_post_submit(
                Job(job_id="audit", title="Engineer", company="Example", url="https://www.naukri.com/job-listings-example")
            ), "unknown")
        engine.page.title.assert_not_awaited()

    async def test_skills_use_profile_and_preserve_learned_answer(self):
        config = AgentConfig.load()
        profile = config.active_profiles(account="secondary")[0]
        agent = object.__new__(Orchestrator)
        agent.config = config
        agent.repo = MagicMock()
        agent.repo.seed_answer_kb = AsyncMock()
        agent.repo.load_answer_kb = AsyncMock(return_value=[])
        engine = await agent._build_answer_engine(profile)
        result = engine.resolve(ScreeningQuestion("Top Technical Skills", "text"))
        self.assertEqual(result.value, ", ".join(profile.core_skills[:10]))
        agent.repo.load_answer_kb.return_value = [("top technical skills", "Approved skill answer")]
        engine = await agent._build_answer_engine(profile)
        self.assertEqual(engine.resolve(ScreeningQuestion("Top Technical Skills", "text")).value,
                         "Approved skill answer")


class TestNaukriExperienceSearch(unittest.IsolatedAsyncioTestCase):
    async def test_verified_search_deduplicates_and_rejects_a_lost_filter(self):
        page = MagicMock()
        page.goto = AsyncMock(return_value=MagicMock(ok=True))
        slider = MagicMock(count=AsyncMock(return_value=1), wait_for=AsyncMock())
        cards = MagicMock(count=AsyncMock(return_value=2))
        cards.first.wait_for = AsyncMock()
        duplicate = MagicMock(get_attribute=AsyncMock(return_value="123456789012"))
        new = MagicMock(get_attribute=AsyncMock(return_value="123456789013"))
        new.locator.return_value.first.count = AsyncMock(return_value=1)
        cards.all = AsyncMock(return_value=[duplicate, new])
        page.locator.side_effect = lambda selector: cards if "srp-jobtuple" in selector else slider
        searcher = JobSearcher(page, 0, 0)
        parsed = Job("reco-123456789013", "Python Developer", "Example",
                     "https://www.naukri.com/job-listings-123456789013")
        searcher._parse_card = AsyncMock(return_value=parsed)
        page.url = "https://www.naukri.com/python-developer-jobs?experience=3"
        jobs = await searcher.search_with_experience(["python developer"], 3, {"reco-123456789012"})
        self.assertEqual(jobs, [parsed])
        self.assertEqual(searcher._parse_card.await_count, 1)

        from naukri_agent.browser.resilience import TransientPageError

        page.url = "https://www.naukri.com/python-developer-jobs"
        with self.assertRaises(TransientPageError):
            await searcher.search_with_experience(["python developer"], 3, set())
        self.assertEqual(searcher._parse_card.await_count, 1)


class TestArchivedMandatoryRequirements(unittest.TestCase):
    def test_run721_specialist_requirements_block_but_python_sql_analytics_remains(self):
        profile = AgentConfig.load().active_profiles(account="primary")[0]
        filters = FilterEngine(profile.filters_for("recommended"))
        job = Job("audit", "Data Analyst", "Example", "https://example.com/job")
        for description in (
            "Candidates must have hands-on experience with complex financial datasets.",
            "We require strong expertise in Advanced Excel and Power BI.",
            "Job Requirements: Proficiency in data visualization tools such as Tableau or Power BI.",
            "Responsibilities: Design, train, and evaluate machine learning and deep learning models.",
        ):
            with self.subTest(description=description):
                job.description = description
                self.assertEqual(filters.evaluate_detail(job).reason, SkipReason.FILTER_DESCRIPTION)
        job.description = "Analyze data in Python and SQL. Tableau or Power BI is a plus."
        self.assertTrue(filters.evaluate_detail(job).passed)

    def test_naukri_ambiguous_tester_uses_the_description(self):
        profile = AgentConfig.load().active_profiles(account="primary")[0]
        filters = FilterEngine(profile.filters_for("recommended"), profile.to_candidate_profile())
        for title in ("Tester", "Testing Engineer"):
            with self.subTest(title=title):
                job = Job("audit", title, "Example", "https://example.com/job")
                self.assertTrue(filters.evaluate_card(job).passed)
                job.description = "Perform electrical testing and implement automated testing scripts."
                self.assertEqual(filters.evaluate_detail(job).reason, SkipReason.FILTER_DESCRIPTION)
                job.description = "Software testing of SaaS products with Postman and Playwright."
                self.assertTrue(filters.evaluate_detail(job).passed)

    def test_aiml_alias_still_enforces_experience_bounds(self):
        profile = AgentConfig.load().active_profiles(account="primary")[0]
        filters = FilterEngine(profile.filters_for("recommended"), profile.to_candidate_profile())
        job = Job("audit", "AIML Engineer", "Example", "https://example.com/job",
                  min_experience=2, max_experience=3)
        self.assertTrue(filters.evaluate_card(job).passed)
        job.max_experience = 11
        self.assertEqual(filters.evaluate_card(job).reason, SkipReason.FILTER_EXPERIENCE)
        job.max_experience = 10
        job.description = "Strong proficiency in Python with expertise in machine learning libraries such as scikit-learn or TensorFlow."
        self.assertEqual(filters.evaluate_detail(job).reason, SkipReason.FILTER_DESCRIPTION)

    def test_water_consultancy_does_not_match_software_qa(self):
        config = AgentConfig.load()
        for account in ("primary", "secondary"):
            with self.subTest(account=account):
                profile = config.active_profiles(account=account)[0]
                filters = FilterEngine(profile.filters_for("recommended"))
                job = Job(
                    job_id="reco-051126926708", title="Water Quality Analyst/Modeller",
                    company="AtkinsRéalis", url="https://www.naukri.com/job-listings-051126926708",
                    min_experience=2, max_experience=4,
                )
                self.assertEqual(filters.evaluate_card(job).reason, SkipReason.FILTER_TITLE)

                job.title = "Quality Analyst"
                self.assertTrue(filters.evaluate_card(job).passed)
                job.description = "Degree in Civil Engineering with 2 to 4 years of experience in the water industry. Python is a plus."
                self.assertEqual(filters.evaluate_detail(job).reason, SkipReason.FILTER_DESCRIPTION)

                job.description = "Automate browser tests with Playwright for our water quality analytics software."
                self.assertTrue(filters.evaluate_detail(job).passed)

    def test_primary_detail_catches_run716_requirements_hidden_by_generic_titles(self):
        profile = AgentConfig.load().active_profiles(account="primary")[0]
        filters = FilterEngine(profile.filters_for("recommended"))
        cases = [
            ("Data Analyst", "The Lead Data Analyst will remain hands-on while mentoring analysts."),
            ("Data Engineer", "Analytical Databases: Hands-on experience with ClickHouse."),
        ]
        for title, description in cases:
            with self.subTest(title=title):
                job = Job("audit", title, "Example", "https://example.com/job")
                self.assertTrue(filters.evaluate_card(job).passed)
                job.description = description
                self.assertEqual(filters.evaluate_detail(job).reason, SkipReason.FILTER_DESCRIPTION)

                job.description = "Build SQL and Python workflows. ClickHouse familiarity is a plus."
                self.assertTrue(filters.evaluate_detail(job).passed)

    def test_explicit_unsupported_requirements_block_generic_titles(self):
        config = AgentConfig.load()
        profile = config.active_profiles(account="secondary")[0]
        filters = FilterEngine(profile.filters_for("recommended"))
        descriptions = [
            "Excellent proficiency in QA automation using RestAssured (Java).",
            "Minimum of 3 years of experience in Web Automation testing using Selenium with Java.",
            "Strong experience with\nJava and AWS.",
            "Mandatory Skills: Strong hands-on experience in\nSelenium with Java/JavaScript.",
            "Strong in Kubernetes and GKE.",
            "Required Skills Backend:\nC#, .NET    Core / ASP.NET Core.",
            "Cloud Infrastructure & Virtualization Engineer",
            "Strong programming skills in Java and automation frameworks.",
            "Mandatory knowledge of Kubernetes.",
        ]
        for description in descriptions:
            with self.subTest(description=description):
                result = filters.evaluate_detail(Job(
                    job_id="audit", title="Software Engineer", company="Example",
                    url="https://example.com/job", description=description,
                ))
                self.assertFalse(result.passed)
                self.assertEqual(result.reason, SkipReason.FILTER_DESCRIPTION)
        for description in (
            "Strong experience with Java or Python.",
            "Automation testing backend services in Java or Python and JavaScript or TypeScript.",
            "Python is a must-have. Java, or an equivalent language is an advantage.",
        ):
            self.assertTrue(filters.evaluate_detail(Job(
                job_id="audit", title="Software Engineer", company="Example",
                url="https://example.com/job", description=description,
            )).passed)

    def test_run799_800_review_questions_resolved(self):
        config = AgentConfig.load()
        engine = AnswerEngine([], profile_answers=config.answers)

        # Q#702: Current company
        res_702 = engine.resolve(ScreeningQuestion("What is your Current Company?", "text"))
        self.assertIsNotNone(res_702)
        self.assertEqual(res_702.value, "Independent Software Consultant")

        # Q#703: Reason for exploring
        res_703 = engine.resolve(ScreeningQuestion("Reason for exploring new opportunities", "text"))
        self.assertIsNotNone(res_703)
        self.assertIn("challenging engineering problems", res_703.value)

        # Q#704: Current location (radio)
        res_704 = engine.resolve(ScreeningQuestion(
            "Mention your current location.",
            "radio",
            ["Delhi", "Gurugram / Faridabad", "Noida / Gr. Noida / Ghaziabad", "My location is not mentioned"]
        ))
        self.assertIsNotNone(res_704)
        self.assertEqual(res_704.value, "My location is not mentioned")

        # Q#705: CA/CS qualification
        res_705 = engine.resolve(ScreeningQuestion(
            "Have you completed or are you currently pursuing any professional qualification (e.g., CA, CS, CMA, CFA)?",
            "text"
        ))
        self.assertIsNotNone(res_705)
        self.assertEqual(res_705.value, "No")

        # Q#706: Base location
        res_706 = engine.resolve(ScreeningQuestion("What is your base location?", "text"))
        self.assertIsNotNone(res_706)
        self.assertEqual(res_706.value, "Bengaluru")

    def test_officer_titles_excluded(self):
        for account in ("primary", "secondary"):
            with self.subTest(account=account):
                profile = AgentConfig.load().active_profiles(account=account)[0]
                filters = FilterEngine(profile.filters_for("recommended"))
                for bad_title in ("Quality Analyst Officer", "Loan Officer", "HR Officer", "Compliance Officer"):
                    job = Job("test", bad_title, "Corp", "https://example.com/job")
                    decision = filters.evaluate_card(job)
                    self.assertFalse(decision.passed)
                    self.assertEqual(decision.reason, SkipReason.FILTER_TITLE)

    def test_cutshort_resume_name_matches_handles_sizes_and_tokens(self):
        from pathlib import Path

        from naukri_agent.platforms.cutshort import _resume_name_matches

        fs_path = Path("resumes/Mahesh_Chitakoti_FullStack_Engineer.pdf")
        ai_path = Path("resumes/Mahesh_Chitakoti_AI_Engineer.pdf")

        # File with size indicator
        self.assertTrue(_resume_name_matches("Mahesh_Chitakoti_FullStack_Engineer.pdf (1.2 MB)", fs_path))
        self.assertFalse(_resume_name_matches("Mahesh_Chitakoti_FullStack_Engineer.pdf (1.2 MB)", ai_path))

        # AI file with size indicator
        self.assertTrue(_resume_name_matches("Mahesh_Chitakoti_AI_Engineer.pdf (1.1 MB)", ai_path))
        self.assertFalse(_resume_name_matches("Mahesh_Chitakoti_AI_Engineer.pdf (1.1 MB)", fs_path))

    def test_run857_858_review_questions_and_declarative_bullets_resolved(self):
        config = AgentConfig.load()
        ai_profile = config.active_profiles(account="primary")[0]
        fs_profile = config.active_profiles(account="secondary")[0]

        def _engine(profile):
            merged_exp = config.experience_for(profile)
            return AnswerEngine([], profile_answers={**config.answers, **profile.answers}, experience=merged_exp)

        fs_engine = _engine(fs_profile)
        ai_engine = _engine(ai_profile)

        # #971 (exp in IQVIA / Healthcare -> No via KB and _resolve_skill_absence)
        self.assertEqual(
            ai_engine.resolve(ScreeningQuestion(
                "Do you have exp in IQVIA Prescription Data and Medical Claims Data or Healthcare?", "text"
            )).value,
            "No",
        )
        # #973, #974, #979 (Full Stack)
        self.assertEqual(
            fs_engine.resolve(ScreeningQuestion("How many modules or features have you built from scratch, not just maintained?", "text")).value,
            "5",
        )
        self.assertEqual(
            fs_engine.resolve(ScreeningQuestion("How much experience do you have in network protocols?", "text")).value,
            "1",
        )
        self.assertEqual(
            fs_engine.resolve(ScreeningQuestion("Have you worked on large-scale/complex web applications ?", "radio", ["Yes", "No"])).value,
            "Yes",
        )
        # #975-#978 declarative bullet radio questions (via engine skill map + unclaimed_yes)
        for q_text in (
            "•\tStrong proficiency in Python",
            "•\tExperience with Flask and/or Django",
            "•\tREST API development",
            "•\tStrong knowledge of SQL",
        ):
            res = fs_engine.resolve(ScreeningQuestion(q_text, "radio", ["Yes", "No"]))
            self.assertIsNotNone(res, q_text)
            self.assertEqual(res.value, "Yes", q_text)

        # #980-#998 (Input Zero BMC Helix vs AI agent / MCP questions)
        for q_text in (
            "Practical understanding of the BMC Helix platform.",
            "Exposure to BMC Helix ITSM, Digital Workplace, or related modules.",
        ):
            self.assertEqual(ai_engine.resolve(ScreeningQuestion(q_text, "radio", ["Yes", "No"])).value, "No")
        for q_text in (
            "Working knowledge of the BMC Helix application stack and architecture.",
            "Understanding of BMC Helix APIs, workflows, customization, and integration capabilities.",
            "Ability to develop and integrate applications within the BMC Helix ecosystem.",
        ):
            self.assertEqual(ai_engine.resolve(ScreeningQuestion(q_text, "text")).value, "No")

        for q_text in (
            "Ability to build functional AI agents, integrations, and production-ready applications.",
            "Strong debugging capabilities.",
            "Exposure to LangChain, LangGraph, or similar AI agent frameworks.",
            "Familiarity with JSON, OAuth, API authentication, cloud platforms, version control, and enterprise integration patterns.",
        ):
            self.assertEqual(ai_engine.resolve(ScreeningQuestion(q_text, "radio", ["Yes", "No"])).value, "Yes")

        for q_text in (
            "Ability to independently use AI coding assistants for application development, debugging, and optimization.",
            "Ability to connect MCP servers with enterprise applications.",
            "Practical understanding of Large Language Models (LLMs) and AI agent architecture.",
            "Hands-on exposure to AI agents, function calling, tool calling, and agent-based automation.",
            "Knowledge of integrating AI capabilities with enterprise applications.",
            "Strong application development fundamentals.",
            "Ability to build, test, debug, deploy, and maintain applications.",
            "Ability to connect multiple systems through APIs, MCP servers, and automation workflows.",
            "Experience collaborating with internal technical teams and working directly with enterprise users or clients, including translating business requirements into technical solutions.",
            "Ability to independently build and configure MCP servers.",
        ):
            self.assertEqual(ai_engine.resolve(ScreeningQuestion(q_text, "text")).value, "Yes")

        # #999, #1000 (Spydra AI & ML Python Full Stack), #1001 (Software Backend/Database Role)
        self.assertEqual(
            ai_engine.resolve(ScreeningQuestion(
                "How many years of full-stack development do you have with Python frameworks (Django / FastAPI / Flask)?", "text"
            )).value,
            "2",
        )
        self.assertEqual(
            ai_engine.resolve(ScreeningQuestion(
                "How many LLM-based features (chatbot, RAG, document Q&A, agents) have you shipped to production?", "text"
            )).value,
            "3",
        )
        self.assertEqual(
            fs_engine.resolve(ScreeningQuestion(
                "What is your role as a Software Backend / Database & Automation Developer ?", "text"
            )).value,
            "Backend, Database & Automation Software Developer",
        )
        # Known unsupported bullet resolves honestly to No; truly unlisted skill still routes to review (None)
        self.assertEqual(
            fs_engine.resolve(ScreeningQuestion("•\tStrong proficiency in Cobol", "radio", ["Yes", "No"])).value,
            "No",
        )
        self.assertIsNone(
            fs_engine.resolve(ScreeningQuestion("•\tStrong proficiency in Underwater Basketweaving", "radio", ["Yes", "No"]))
        )

    def test_linux_browser_context_never_exposes_headless_chrome_ua(self):
        import asyncio
        from unittest.mock import AsyncMock, MagicMock, patch

        from naukri_agent.browser.manager import DEFAULT_UA, EXTRA_HTTP_HEADERS, BrowserManager
        from naukri_agent.config import BrowserConfig

        bm = BrowserManager(BrowserConfig(headless=True))
        fake_browser = MagicMock(new_context=AsyncMock(return_value=MagicMock(add_init_script=AsyncMock())))
        fake_chromium = MagicMock(launch=AsyncMock(return_value=fake_browser))
        fake_pw = MagicMock(chromium=fake_chromium)
        fake_cm = MagicMock(start=AsyncMock(return_value=fake_pw))

        with patch("naukri_agent.browser.manager.async_playwright", return_value=fake_cm):
            asyncio.run(bm.start())

        ctx_kwargs = fake_browser.new_context.await_args.kwargs
        self.assertEqual(ctx_kwargs["user_agent"], DEFAULT_UA)
        self.assertNotIn("HeadlessChrome", ctx_kwargs["user_agent"])
        self.assertEqual(ctx_kwargs["extra_http_headers"], EXTRA_HTTP_HEADERS)

    def test_run860_review_questions_and_linkedin_blocked_filter(self):
        import asyncio
        from unittest.mock import MagicMock

        from naukri_agent.platforms.linkedin import LinkedInPlatform

        config = AgentConfig.load()
        fs_profile = config.active_profiles(account="secondary")[0]
        ai_profile = config.active_profiles(account="primary")[0]

        def _engine(profile):
            return AnswerEngine(
                [],
                profile_answers={**config.answers, **profile.answers},
                experience=config.experience_for(profile),
            )

        fs_engine = _engine(fs_profile)
        ai_engine = _engine(ai_profile)

        # #1002-#1005, #1007-#1008, #1010, #1012 parts, #1013, #1017, #1019
        self.assertIn("React.js", fs_engine.resolve(ScreeningQuestion("How good you are with Front end technology", "text")).value)
        self.assertEqual(
            fs_engine.resolve(ScreeningQuestion(
                "What is your current employment status?",
                "radio",
                [
                    "Currently Employed",
                    "Serving Notice Period",
                    "No Working Experience ( Freshers)",
                    "Not currently working (available to join immediately)",
                    "Skip this question",
                ],
            )).value,
            "Not currently working (available to join immediately)",
        )
        self.assertEqual(
            fs_engine.resolve(ScreeningQuestion(
                "Do you know to read, write & speak in Arabic ?",
                "radio",
                ["Yes I can speak in Arabic", "No I cannot speak in Arabic"],
            )).value,
            "No I cannot speak in Arabic",
        )
        self.assertEqual(
            ai_engine.resolve(ScreeningQuestion("Are you an ex-cyientist?", "radio", ["Yes", "No"])).value,
            "No",
        )
        self.assertEqual(
            fs_engine.resolve(ScreeningQuestion(
                "Have you written code that calls AWS, Azure or GCP SDKs to read or change resources such as security groups, IAM or VPCs? (Deploying to the cloud or writing Terraform only does not count.)",
                "radio",
                ["Yes", "No"],
            )).value,
            "No",
        )
        self.assertEqual(
            fs_engine.resolve(ScreeningQuestion(
                "Have you built and owned a feature of a product used by many customers, and stayed responsible for it after release?",
                "radio",
                ["Yes", "No"],
            )).value,
            "Yes",
        )
        self.assertEqual(
            fs_engine.resolve(ScreeningQuestion("How many years of work experience do you have with DevSecOps?", "text")).value,
            "0",
        )
        self.assertEqual(
            fs_engine.resolve(ScreeningQuestion("If not, please specify your official notice period and remaining days, if serving.", "text")).value,
            "0",
        )
        self.assertEqual(
            fs_engine.resolve(ScreeningQuestion("What is your current/last CTC ?", "text")).value,
            "3.9",
        )
        self.assertEqual(fs_engine.resolve(ScreeningQuestion("Over all experience ?", "text")).value, "3")
        self.assertEqual(
            fs_engine.resolve(ScreeningQuestion(
                "Have you built reusable React components and worked on frontend performance optimization?",
                "radio",
                ["Yes", "No"],
            )).value,
            "Yes",
        )
        self.assertEqual(
            fs_engine.resolve(ScreeningQuestion(
                "Have you personally developed/integrated REST APIs in production applications?",
                "radio",
                ["Yes", "No"],
            )).value,
            "Yes",
        )
        self.assertEqual(
            fs_engine.resolve(ScreeningQuestion(
                "Are you fluent in speaking Kannada ?",
                "radio",
                ["Yes", "No"],
            )).value,
            "Yes",
        )

        # LinkedIn blocked question extractor splits around embedded Invalid input and drops resolved siblings
        modal = MagicMock()
        modal.locator.return_value.all = AsyncMock(return_value=[])
        form_text = (
            "If not, please specify your official notice period and remaining days, if serving.* "
            "Invalid input 0/20 0 of 20 characters What is your current/last CTC ? "
            "How many years of work experience do you have with Amazon Web Services (AWS)?"
        )
        extracted = asyncio.run(LinkedInPlatform._extract_blocked_questions(modal, form_text))
        self.assertEqual([q["text"] for q in extracted], [
            "If not, please specify your official notice period and remaining days, if serving.",
            "What is your current/last CTC ?",
            "How many years of work experience do you have with Amazon Web Services (AWS)?",
        ])

        lp = object.__new__(LinkedInPlatform)
        lp._resolve_screening = lambda q, job_id="": fs_engine.resolve(q)
        items = [
            {"text": "How many years of work experience do you have with React.js?", "kind": "text", "options": []},
            {"text": "Are you fluent in speaking UnknownLangX?", "kind": "radio", "options": ["Yes", "No"]},
        ]
        filtered = lp._filter_unanswered_blocked(items, "linkedin-1")
        self.assertEqual([q["text"] for q in filtered], ["Are you fluent in speaking UnknownLangX?"])

    def test_run863_review_questions_and_lahore_abroad_guard(self):
        from naukri_agent.linkedin.analyzer import is_abroad_onsite

        config = AgentConfig.load()
        ai_profile = config.active_profiles(account="primary")[0]
        ai_engine = AnswerEngine(
            [],
            profile_answers={**config.answers, **ai_profile.answers},
            experience=config.experience_for(ai_profile),
        )

        # #1020, #1021, #1025, #1026, #1029, #1030, #1031, #1032
        self.assertEqual(
            ai_engine.resolve(ScreeningQuestion(
                "Do you have hands-on experience with PostgreSQL, REST APIs, data pipelines, and cloud deployment (AWS / Azure / GCP)?",
                "checkbox",
                ["Python + PostgreSQL + REST APIs", "Data Pipelines", "AWS / Azure / GCP", "Docker / Kubernetes", "None of the above"],
            )).value,
            "Python + PostgreSQL + REST APIs",
        )
        self.assertEqual(
            ai_engine.resolve(ScreeningQuestion(
                "Notice Period (In Days)", "radio", ["15", "30", "60", "90", "120"]
            )).value,
            "15",
        )
        self.assertEqual(
            ai_engine.resolve(ScreeningQuestion(
                "Have you ever been convicted for any criminal offence ? (If yes please provide specify)", "text"
            )).value,
            "No",
        )
        self.assertEqual(
            ai_engine.resolve(ScreeningQuestion(
                "Have you integrated AI applications with CRM, ERP, HRMS or other third-party enterprise systems?",
                "radio",
                ["Yes", "No"],
            )).value,
            "Yes",
        )
        self.assertEqual(
            ai_engine.resolve(ScreeningQuestion("How soon you can start the engagement ?", "text")).value,
            "Immediately",
        )
        self.assertEqual(
            ai_engine.resolve(ScreeningQuestion(
                "Rate your written and spoken English communication ability from 1 to 5, where 5 means you can confidently understand requirements and explain your solution to senior stakeholders.",
                "text",
            )).value,
            "5",
        )
        self.assertEqual(
            ai_engine.resolve(ScreeningQuestion(
                "What is your approximate experience split between backend and frontend development in your current/most recent role?",
                "radio",
                ["80% Backend – 20% Frontend", "60% Backend – 40% Frontend", "50% Backend – 50% Frontend", "More frontend than backend"],
            )).value,
            "80% Backend – 20% Frontend",
        )
        self.assertEqual(
            ai_engine.resolve(ScreeningQuestion(
                "Have you previously worked in a startup or product-based company?",
                "radio",
                ["Yes, currently working in a product-based company/startup", "No, primarily service-based company experience"],
            )).value,
            "Yes, currently working in a product-based company/startup",
        )
        self.assertEqual(
            ai_engine.resolve(ScreeningQuestion(
                "Are you available for a fractional/part-time engagement and comfortable independently building and integrating AI features into an existing SaaS product?",
                "radio",
                ["Yes", "No"],
            )).value,
            "Yes",
        )
        self.assertEqual(
            ai_engine.resolve(ScreeningQuestion(
                "What is your expected hourly consulting rate for a fractional engagement (in INR)?",
                "text",
            )).value,
            "1500",
        )

        # Foreign on-site guard (Run #863 transdata Lahore post)
        self.assertTrue(is_abroad_onsite("Hiring Alert On-site Lahore Junior Software Engineer"))
        self.assertFalse(is_abroad_onsite("Hiring Alert On-site Bengaluru Full Stack Engineer"))

    def test_run882_883_resolved_review_questions(self):
        config = AgentConfig.load()
        kb = list(config.answers.items())
        fs_engine = AnswerEngine(kb, config.profiles[0].answers)
        ai_engine = AnswerEngine(kb, config.profiles[1].answers)

        self.assertEqual(
            fs_engine.resolve(ScreeningQuestion("How much experience do you have in Automation Engineer?", "text")).value,
            "2",
        )
        self.assertEqual(
            fs_engine.resolve(
                ScreeningQuestion("How many years of hands-on experience do you have in Java + Selenium Automation?", "text")
            ).value,
            "0",
        )
        self.assertEqual(
            ai_engine.resolve(
                ScreeningQuestion(
                    "Have you performed data quality checks, data validation, or data anomaly identification?",
                    "radio",
                    ["yes", "no"],
                )
            ).value,
            "yes",
        )
        self.assertIn(
            "FastAPI",
            ai_engine.resolve(
                ScreeningQuestion(
                    "Describe one API integration you built end to end: which systems, what language, and how you handled errors.",
                    "text",
                )
            ).value,
        )
        self.assertEqual(
            ai_engine.resolve(
                ScreeningQuestion(
                    "Do you have experience working on financial data specifically with investment banking, stock market, financial market or capital market?",
                    "text",
                )
            ).value,
            "No",
        )
        self.assertIn(
            "10,000+",
            ai_engine.resolve(ScreeningQuestion("Do you have experience handling large volumes of data?", "text")).value,
        )
        self.assertEqual(
            fs_engine.resolve(
                ScreeningQuestion(
                    "How much of your testing is automated today?",
                    "radio",
                    ["Under 25%", "Between 25-60%", "Over 60%"],
                )
            ).value,
            "Between 25-60%",
        )
        self.assertEqual(
            fs_engine.resolve(
                ScreeningQuestion(
                    "Are you currently working in an AI Engineer, Agentic AI Engineer, AI/ML Engineer or AI-First role where 70% of your time is spent on coding?",
                    "radio",
                    ["0-1", "1-2", "2+"],
                )
            ).value,
            "1-2",
        )
        self.assertEqual(
            ai_engine.resolve(
                ScreeningQuestion(
                    "Do you have any kind of disability?",
                    "radio",
                    ["I have a disability", "I don’t have a disability"],
                )
            ).value,
            "I don’t have a disability",
        )
        self.assertEqual(
            fs_engine.resolve(
                ScreeningQuestion(
                    "Have you owned at least one non-trivial system end-to-end (design → build → production)? (Yes/No)",
                    "radio",
                    ["Yes", "No"],
                )
            ).value,
            "Yes",
        )
        self.assertEqual(
            fs_engine.resolve(
                ScreeningQuestion(
                    "How many years of experience do you have building and running production software? (Looking for 7+)",
                    "radio",
                    ["Yes", "No"],
                )
            ).value,
            "No",
        )
        self.assertIn(
            "SahioNext",
            fs_engine.resolve(
                ScreeningQuestion(
                    "In 2-3 sentences, describe a time you fixed a complex issue in a codebase or tech stack you didn’t know well. How did you approach it, and did you use any AI-assisted tools?",
                    "text",
                )
            ).value,
        )
