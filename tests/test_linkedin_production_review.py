import unittest
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from naukri_agent.config import AgentConfig
from naukri_agent.core.answers import AnswerEngine
from naukri_agent.core.mailer import ColdEmailer
from naukri_agent.core.models import Job, ScreeningQuestion, ApplicationStatus, SkipReason
from naukri_agent.linkedin.analyzer import campaign_profile_mismatch, is_experience_match, is_abroad_onsite, post_content, advertised_role
from naukri_agent.linkedin.campaign import _get_resume_path
from naukri_agent.platforms import linkedin


class TestLinkedInAttachmentAndFacts(unittest.TestCase):
    def test_validation_counter_does_not_change_screening_question(self):
        platform = object.__new__(linkedin.LinkedInPlatform)
        platform.answers = AnswerEngine([], profile_answers={
            "re:^are you currently based out of bangalore\\??$": "Yes",
        })
        question = ScreeningQuestion(
            "* Invalid input 0/20 0 of 20 characters Are you currently based out of Bangalore?", "text",
        )
        self.assertEqual(platform._resolve_screening(question).value, "Yes")

    def test_explicit_opening_title_is_distinct_from_resume_track(self):
        self.assertEqual(advertised_role('Position: Python Developer\nExperience: 2+ Years','AI / Python Engineer'),'Python Developer')
        self.assertEqual(advertised_role('Build FastAPI APIs','AI / Python Engineer'),'AI / Python Engineer')
    def test_ai_filename_does_not_match_fullstack_filename(self):
        self.assertTrue(linkedin.LinkedInPlatform._resume_name_matches('CV_2026.pdf', 'CV_2026'))
        self.assertFalse(linkedin.LinkedInPlatform._resume_name_matches('CV_2026_1_.pdf', 'CV_2026'))

    def test_explicit_python_role_uses_ai_resume_from_fullstack_search(self):
        platform = object.__new__(linkedin.LinkedInPlatform)
        platform.config = AgentConfig.load()
        platform.account = MagicMock(key='primary')
        _, path = platform._resume_for_role('Full Stack / Web Developer', 'Python Developer')
        self.assertEqual(Path(path).name, 'Mahesh_Chitakoti_AI_Engineer.pdf')
        _, path = platform._resume_for_role('Full Stack / Web Developer', 'Retail Software Engineer')
        self.assertEqual(Path(path).name, 'Mahesh_Chitakoti_FullStack_Engineer.pdf')

    def test_campaign_attachment_uses_configured_track(self):
        self.assertEqual(_get_resume_path('AI / Python Engineer', Path('resumes')).name, 'Mahesh_Chitakoti_AI_Engineer.pdf')
        self.assertEqual(_get_resume_path('Full Stack Engineer', Path('resumes')).name, 'Mahesh_Chitakoti_FullStack_Engineer.pdf')

    def test_unknown_screening_fact_is_held_for_review(self):
        platform = object.__new__(linkedin.LinkedInPlatform)
        platform.answers = AnswerEngine([])
        platform._screening_review = []
        self.assertIsNone(platform._resolve_screening(ScreeningQuestion('Years of WebdriverIO experience?', 'text')))
        self.assertEqual(len(platform._screening_review), 1)

    def test_confirmed_freelance_rate_only_answers_the_intended_job(self):
        config = AgentConfig.load()
        profile = config.active_profiles(account="primary")[0]
        platform = object.__new__(linkedin.LinkedInPlatform)
        platform.answers = AnswerEngine([], job_screening_answers=profile.job_screening_answers)
        platform._screening_review = []
        question = ScreeningQuestion("Are you comfortable with an hourly compensation of $8 USD?",
                                     "radio", ["Yes", "No"])
        self.assertEqual(platform._resolve_screening(question, job_id="linkedin-4483862172").value, "Yes")
        self.assertIsNone(platform._resolve_screening(question, job_id="linkedin-999"))

    def test_stale_location_fragment_cannot_answer_another_listing(self):
        config = AgentConfig.load()
        profile = config.active_profiles(account="primary")[0]
        engine = AnswerEngine([("chennai/coimbatore", "Yes")],
                              job_screening_answers=profile.job_screening_answers)
        text = "(Chennai/Coimbatore)* Yes No This field is required Back Next 0 notifications"
        question = ScreeningQuestion(text, "radio", ["Yes", "No"])
        self.assertEqual(engine.resolve(question, job_id="linkedin-4484934350").value, "Yes")
        self.assertIsNone(engine.resolve(question, job_id="linkedin-999"))

    def test_required_domain_years_cannot_use_total_years(self):
        config = AgentConfig.load()
        self.assertIsNotNone(campaign_profile_mismatch('Requires 3 years of experience in generative AI.', config))
        self.assertIsNone(campaign_profile_mismatch('Requires 2 years of experience in generative AI.', config))
        alternative_config = config.model_copy(deep=True)
        alternative_config.experience.skills['python'] = 3
        self.assertIsNotNone(campaign_profile_mismatch('Requires 3 years of experience in Python and generative AI.', alternative_config))
        self.assertIsNone(campaign_profile_mismatch('Requires 3 years of experience in Python or generative AI.', alternative_config))
        self.assertIsNotNone(campaign_profile_mismatch('Requires 1 year of experience in UnknownTool.', config))
        self.assertIsNone(campaign_profile_mismatch('Build Python services. Preferred Qualifications: 5 years of experience in generative AI.', config))

    def test_plain_high_tenure_is_rejected(self):
        self.assertFalse(is_experience_match('Hiring Python developers with 5 years of experience.'))

    def test_job_seeker_and_explicit_java_role_do_not_become_email_leads(self):
        config = AgentConfig.load()
        self.assertIsNotNone(campaign_profile_mismatch("I'm actively looking for a job in Python. My email is me@example.test", config))
        self.assertIsNotNone(campaign_profile_mismatch('Hiring Java Developer. Python exposure is a bonus.', config))

    def test_us_scoped_remote_is_distinct_from_worldwide_remote(self):
        self.assertIsNotNone(campaign_profile_mismatch('Hiring Gen AI Engineer\nUS Remote\nLong term', AgentConfig.load()))
        self.assertTrue(is_abroad_onsite('Location: U.S. (Remote)'))
        self.assertTrue(is_abroad_onsite('Remote - US'))
        self.assertFalse(is_abroad_onsite('Join us remotely from anywhere in India.'))
        self.assertTrue(is_abroad_onsite('Hiring an AI engineer for a remote position in US.'))
        self.assertTrue(is_abroad_onsite('United States (Remote)'))
        self.assertFalse(is_abroad_onsite('Remote India or worldwide remote.'))
        self.assertTrue(is_abroad_onsite('Job Location: Toronto, ON (required 3 days per week)'))
        self.assertTrue(is_abroad_onsite('Toronto, ON (Hybrid)'))

    def test_immediate_start_uses_verified_notice_without_generic_consent(self):
        platform = object.__new__(linkedin.LinkedInPlatform)
        platform._screening_review = []
        platform.answers = AnswerEngine([], profile_answers={"notice period": "0 days"})
        for text in ("Can you join immediately or within 1 month?",
                     "We must fill this position urgently. Can you start immediately?"):
            result = platform._resolve_screening(ScreeningQuestion(text, "radio", ["Yes", "No"]))
            self.assertEqual(result.value, "Yes")
            self.assertEqual(result.matched_pattern, "notice:immediate_start")
        other_terms = "Can you start immediately and work overnight?"
        self.assertIsNone(platform._resolve_screening(ScreeningQuestion(other_terms, "radio", ["Yes", "No"])))
        platform.answers = AnswerEngine([], profile_answers={"notice period": "60 days"})
        self.assertIsNone(platform._resolve_screening(ScreeningQuestion("Can you start immediately?", "radio", ["Yes", "No"])))

    def test_recruiter_seniority_does_not_become_job_seniority(self):
        headline = 'Senior Talent Acquisition Specialist'
        body = post_content(f'Feed post\nRecruiter Name\n{headline}\n2h\nHiring Python Developer with 2 years of experience.', headline)
        self.assertTrue(is_experience_match(body))
        self.assertFalse(is_experience_match(post_content(f'{headline}\nHiring Senior Python Developer with 5 years of experience.', headline)))

    def test_email_fallback_separates_total_from_domain_experience(self):
        mailer = ColdEmailer('candidate@example.test', 'test')
        mailer.gemini_writer.generate_email_body = MagicMock(return_value=None)
        body = mailer._generate_body('AI / Python Engineer', 'Python RAG role', 'Example')
        self.assertIn('of software engineering experience', body)
        self.assertNotIn('Over the past', body)
        self.assertIn('(Software Engineering)', body)

    def test_reviewed_email_body_is_sent_once_and_has_smtp_receipt_id(self):
        mailer = ColdEmailer('candidate@example.test', 'test')
        mailer._generate_body = MagicMock(side_effect=AssertionError('must not regenerate reviewed copy'))
        server = MagicMock()
        server.__enter__.return_value = server
        server.send_message.return_value = {}
        with tempfile.TemporaryDirectory() as folder:
            resume = Path(folder) / 'resume.pdf'
            resume.write_bytes(b'%PDF-1.4 test')
            with patch('naukri_agent.core.mailer.smtplib.SMTP_SSL', return_value=server):
                self.assertTrue(mailer.send_application('hr@example.test', 'Python Engineer', resume,
                                                       prepared_body='Reviewed application body.'))
        self.assertEqual(server.send_message.call_count, 1)
        self.assertEqual(server.send_message.call_args.args[0].get_body(preferencelist=('plain',)).get_content().strip(), 'Reviewed application body.')
        self.assertEqual(mailer.last_send_status, 'smtp_accepted')
        self.assertTrue(mailer.last_message_id)


class TestLinkedInReceiptScope(unittest.IsolatedAsyncioTestCase):
    async def test_exact_listing_reload_can_confirm_modern_paragraph_receipt(self):
        platform = object.__new__(linkedin.LinkedInPlatform)
        platform.page = MagicMock(url='https://www.linkedin.com/jobs/view/123/')
        platform.page.goto = AsyncMock()
        job = Job('linkedin-123', 'Developer', 'Example', 'https://www.linkedin.com/jobs/view/123/')
        with patch.object(linkedin, 'first_visible', new=AsyncMock(side_effect=[None, None, MagicMock()])) as find:
            self.assertTrue(await platform._verify_submit(None, job))
        platform.page.goto.assert_awaited_once_with(job.url,wait_until='domcontentloaded',timeout=25000)
        self.assertIn("main p:text-is('Application submitted')",find.await_args.args[1])

    async def test_similar_skill_wording_cannot_resolve_unknown_tenure(self):
        from naukri_agent.db.repository import Repository
        pool = AsyncMock()
        pool.fetch.return_value = [{'id':1,'question':'How many years of work experience do you have with MongoDB?', 'answer':'3','profile':'Example'}]
        pool.fetchrow.return_value = None
        repo = Repository(pool)
        with tempfile.TemporaryDirectory() as folder, patch('naukri_agent.config.PROJECT_ROOT', Path(folder)):
            await repo.queue_question_for_review('Example', 'How many years of work experience do you have with Appium?', 'text', [], job_id='linkedin-123')
        pool.execute.assert_not_awaited()
        self.assertIn('RETURNING id, times_seen', pool.fetchrow.await_args.args[0])

    async def test_human_answer_does_not_cascade_to_different_skill(self):
        from naukri_agent.db.repository import Repository
        pool = AsyncMock()
        pool.fetchrow.side_effect = [{'profile':'Example','question':'Years of experience with MongoDB?'}, None]
        pool.fetch.side_effect = [[{'id':2,'question':'Years of experience with Appium?','profile':'Example'}], []]
        await Repository(pool).resolve_review(1,'3')
        self.assertFalse(any("resolved_by = 'auto-cascade'" in call.args[0] for call in pool.execute.await_args_list))

    async def test_native_shortened_post_link_is_resolved_before_acceptance(self):
        from naukri_agent.linkedin.scraper import LinkedInHunter
        page = MagicMock()
        page.evaluate = AsyncMock(side_effect=[True, 'https://lnkd.in/p/example', None])
        page.wait_for_function = AsyncMock()
        page.keyboard.press = AsyncMock()
        copy = MagicMock()
        copy.wait_for = AsyncMock()
        copy.count = AsyncMock(return_value=1)
        copy.click = AsyncMock()
        page.get_by_text.return_value = copy
        canonical = 'https://www.linkedin.com/posts/recruiter_activity-123-example/'
        page.context.request.get = AsyncMock(return_value=MagicMock(url=canonical))
        card = MagicMock()
        menu = card.locator.return_value.first
        menu.count = AsyncMock(return_value=1)
        menu.click = AsyncMock()
        self.assertEqual(await LinkedInHunter()._copy_post_permalink(page, card), canonical)
        page.context.request.get.assert_awaited_once_with('https://lnkd.in/p/example', timeout=15000)
        page.evaluate.assert_awaited()

    async def test_post_short_link_redirecting_off_linkedin_is_rejected(self):
        from naukri_agent.linkedin.scraper import LinkedInHunter
        page = MagicMock()
        page.evaluate = AsyncMock(side_effect=[True, 'https://lnkd.in/p/example', None])
        page.wait_for_function = AsyncMock()
        page.keyboard.press = AsyncMock()
        copy = page.get_by_text.return_value
        copy.wait_for = AsyncMock()
        copy.count = AsyncMock(return_value=1)
        copy.click = AsyncMock()
        page.context.request.get = AsyncMock(return_value=MagicMock(url='https://example.test/'))
        card = MagicMock()
        card.locator.return_value.first.count = AsyncMock(return_value=1)
        card.locator.return_value.first.click = AsyncMock()
        self.assertEqual(await LinkedInHunter()._copy_post_permalink(page, card), '')

    async def test_receipt_on_other_job_is_not_accepted(self):
        platform = object.__new__(linkedin.LinkedInPlatform)
        platform.page = MagicMock(url='https://www.linkedin.com/jobs/view/999/')
        job = Job('linkedin-123', 'Developer', 'Example', 'https://www.linkedin.com/jobs/view/123/')
        with patch.object(linkedin, 'first_visible', new=AsyncMock(return_value=MagicMock())) as find:
            self.assertFalse(await platform._verify_submit(MagicMock(), job))
        find.assert_not_awaited()

    def test_run753_screening_resolution(self):
        from naukri_agent.config import load_config
        from naukri_agent.core.answers import AnswerEngine
        from naukri_agent.core.models import ScreeningQuestion

        cfg = load_config(Path("config/config.yaml"))
        answers = AnswerEngine(
            kb=[],
            profile_answers=cfg.answers,
            strict=False,
            experience=cfg.experience_for(cfg.profiles[0]),
            home_location=cfg.candidate.location,
        )

        # Q#602: remote setting
        res_602 = answers.resolve(ScreeningQuestion(text="Are you comfortable working in a remote setting?", kind="radio", options=["Yes", "No"]))
        self.assertIsNotNone(res_602)
        self.assertEqual(res_602.value, "Yes")

        # Q#603: MarkLogic
        res_603 = answers.resolve(ScreeningQuestion(text="How many years of work experience do you have with MarkLogic?", kind="text"))
        self.assertIsNotNone(res_603)
        self.assertEqual(res_603.value, "0")

        # Q#604: Energy Exemplar consent
        res_604 = answers.resolve(ScreeningQuestion(text="Energy Exemplar has my consent to collect, store, and process my data for the purpose of considering me for employment, and for up to 365 days thereafter.*", kind="checkbox"))
        self.assertIsNotNone(res_604)
        self.assertEqual(res_604.value, "Yes")

        # Q#608: Expected CTC
        res_608 = answers.resolve(ScreeningQuestion(text="(Base + Bonus)* 3/127 3 of 127 characters What is your Expected CTC in LPA?", kind="text"))
        self.assertIsNotNone(res_608)
        self.assertEqual(res_608.value, "7")

        # Join date
        res_join = answers.resolve(ScreeningQuestion(text="When did you join your current employer? (Year/Month)", kind="text"))
        self.assertIsNotNone(res_join)
        self.assertEqual(res_join.value, "2023/06")

    async def test_closed_job_returns_stale_job_status(self):
        platform = object.__new__(linkedin.LinkedInPlatform)
        platform.page = MagicMock(url='https://www.linkedin.com/jobs/view/4487942897/')
        platform.page.goto = AsyncMock()
        platform.evaluate_job_suitability = MagicMock(return_value=(True, "Matched", 90))
        platform.config = MagicMock(profiles=[])
        platform._metrics = None
        platform._submission_attempts = set()
        platform._screening_review = []
        job = Job('linkedin-4487942897', 'Backend developer', 'Appzlogic', 'https://www.linkedin.com/jobs/view/4487942897/')
        job.description = "Backend developer role with XML and MarkLogic"

        # Mock first_visible:
        # 1. desc_el (lines 1327-1331) -> desc_el with text
        # 2. apply_btn -> None
        # 3. applied check -> None
        # 4. stale/closed check -> found visible closed indicator
        desc_el = MagicMock()
        stale_el = MagicMock()
        with patch.object(linkedin, 'first_visible', new=AsyncMock(side_effect=[desc_el, None, None, stale_el])), \
             patch.object(linkedin, 'safe_text', new=AsyncMock(return_value=job.description)):
            outcome = await platform.apply_to_job(job, "Full Stack / Web Developer", pre_submit_check=lambda j: MagicMock(passed=True))
            self.assertEqual(outcome.status, ApplicationStatus.SKIPPED)
            self.assertEqual(outcome.reason, SkipReason.STALE_JOB)

    async def test_easy_apply_still_visible_rejects_confirmation(self):
        platform = object.__new__(linkedin.LinkedInPlatform)
        platform.page = MagicMock(url='https://www.linkedin.com/jobs/view/123/')
        job = Job('linkedin-123', 'Developer', 'Example', 'https://www.linkedin.com/jobs/view/123/')
        with patch.object(linkedin, 'first_visible', new=AsyncMock(return_value=MagicMock())), \
             patch.object(linkedin, '_is_easy_apply_still_visible', new=AsyncMock(return_value=True)):
            self.assertFalse(await platform._verify_submit(MagicMock(), job))

    async def test_sidebar_receipt_is_rejected(self):
        platform = object.__new__(linkedin.LinkedInPlatform)
        platform.page = MagicMock(url='https://www.linkedin.com/jobs/view/123/')
        platform.page.goto = AsyncMock()
        job = Job('linkedin-123', 'Developer', 'Example', 'https://www.linkedin.com/jobs/view/123/')
        sidebar_el = MagicMock()
        sidebar_el.evaluate = AsyncMock(return_value=True)  # indicates inside sidebar
        with patch.object(linkedin, 'first_visible', new=AsyncMock(side_effect=[None, sidebar_el, None])):
            self.assertFalse(await platform._verify_submit(MagicMock(), job))

    async def test_guest_page_sign_in_control_fails_signed_in(self):
        page = MagicMock(url="https://www.linkedin.com/jobs/search/?keywords=python")
        guest_locator = MagicMock()
        guest_locator.is_visible = AsyncMock(return_value=True)
        page.locator.return_value.first = guest_locator
        self.assertFalse(await linkedin.linkedin_signed_in(page))

    def test_suitability_us_remote_and_hardware_and_hybrid(self):
        platform = object.__new__(linkedin.LinkedInPlatform)
        # US-only remote job must be rejected for India-based candidate
        us_job = Job('1', 'Python Engineer', 'US Corp', 'https://linkedin.com/jobs/view/1/')
        us_job.location = 'United States (Remote)'
        us_job.description = 'We are hiring a Python Engineer. US work authorization required. Must reside in the US.'
        suitable, reason, _ = platform.evaluate_job_suitability(us_job)
        self.assertFalse(suitable)
        self.assertTrue("US" in reason)

        # Embedded/firmware role must be rejected
        emb_job = Job('2', 'Embedded Firmware Engineer', 'Hardware Corp', 'https://linkedin.com/jobs/view/2/')
        emb_job.location = 'Bengaluru, India'
        emb_job.description = 'Firmware development with C and RTOS.'
        suitable, reason, _ = platform.evaluate_job_suitability(emb_job)
        self.assertFalse(suitable)
        self.assertIn("Excluded role", reason)

        # Hybrid Python or Java Developer role should be allowed
        hybrid_job = Job('3', 'Python / Java Developer', 'Tech Corp', 'https://linkedin.com/jobs/view/3/')
        hybrid_job.location = 'Bengaluru, India'
        hybrid_job.description = 'Build backend services using Python, FastAPI, and Java.'
        suitable, reason, _ = platform.evaluate_job_suitability(hybrid_job)
        self.assertTrue(suitable)

        # Company tenure ("in business for 10 years") should not trigger senior experience rejection
        tenure_job = Job('4', 'Senior Software Engineer', 'Established Corp', 'https://linkedin.com/jobs/view/4/')
        tenure_job.location = 'Bengaluru, India'
        tenure_job.description = 'Established company in business for 10 years. Looking for Python and React developers.'
        suitable, reason, _ = platform.evaluate_job_suitability(tenure_job)
        self.assertTrue(suitable)

    def test_resume_routing_for_generic_titles(self):
        platform = object.__new__(linkedin.LinkedInPlatform)
        platform.config = AgentConfig.load()
        platform.account = MagicMock(key='primary')

        # Generic title under AI profile gets AI resume
        _, path = platform._resume_for_role('AI / Python Engineer', 'Forward Deployed Engineer')
        self.assertEqual(Path(path).name, 'Mahesh_Chitakoti_AI_Engineer.pdf')

        # Generic title with AI stack in JD gets AI resume even if profile is Full Stack
        _, path = platform._resume_for_role(
            'Full Stack / Web Developer',
            'Forward Deployed Engineer',
            'Build RAG pipelines with LangChain and FastAPI.'
        )
        self.assertEqual(Path(path).name, 'Mahesh_Chitakoti_AI_Engineer.pdf')

        # Generic title without AI stack under Full Stack profile gets Full Stack resume
        _, path = platform._resume_for_role(
            'Full Stack / Web Developer',
            'Forward Deployed Engineer',
            'Build React frontend and Express backend services.'
        )
        self.assertEqual(Path(path).name, 'Mahesh_Chitakoti_FullStack_Engineer.pdf')

    def test_page_header_wrapper_stripped_from_screening_questions(self):
        platform = object.__new__(linkedin.LinkedInPlatform)
        platform.answers = AnswerEngine([], profile_answers={})
        platform._screening_review = []
        res = platform._resolve_screening(ScreeningQuestion(
            "Apply to Zluri 3/4 pages Additional Questions Have you completed the following level of education: Bachelor's Degree?",
            "radio",
            ["Yes", "No"],
        ))
        self.assertIsNotNone(res)
        self.assertEqual(res.value, "Yes")
        self.assertEqual(platform._screening_review, [])

    def test_resume_name_matching_blocks_ai_vs_fullstack_collision(self):
        self.assertTrue(linkedin.LinkedInPlatform._resume_name_matches("CV_Mahesh_Chitakoti_2026.pdf Uploaded 2026-11-20", "CV_Mahesh_Chitakoti_2026"))
        self.assertFalse(linkedin.LinkedInPlatform._resume_name_matches("CV_Mahesh_Chitakoti_2026_1_.pdf Uploaded 2026-11-20", "CV_Mahesh_Chitakoti_2026"))
        self.assertTrue(linkedin.LinkedInPlatform._resume_name_matches("CV_Mahesh_Chitakoti_2026_1_.pdf Uploaded 2026-11-20", "CV_Mahesh_Chitakoti_2026_1_"))
        self.assertTrue(linkedin.LinkedInPlatform._resume_name_matches("Mahesh_Chitakoti_AI_Engineer.pdf Uploaded 2026-12-10", "Mahesh_Chitakoti_AI_Engineer"))
        self.assertFalse(linkedin.LinkedInPlatform._resume_name_matches("Mahesh_Chitakoti_FullStack_Engineer.pdf Uploaded 2026-12-10", "Mahesh_Chitakoti_AI_Engineer"))
        self.assertTrue(linkedin.LinkedInPlatform._resume_name_matches("Mahesh_Chitakoti_FullStack_Engineer (1).pdf Uploaded 2026-12-10", "Mahesh_Chitakoti_FullStack_Engineer"))

    def test_sibling_required_bleed_without_asterisk_and_review_summary_blocked(self):
        platform = object.__new__(linkedin.LinkedInPlatform)
        platform.answers = AnswerEngine([], profile_answers={})
        platform._screening_review = []

        # Run 891 #1095: sibling radio options + "This field is required" (no '*')
        raw_q = (
            "– AWS Yes – Azure Yes – Both Not Applicable This field is required "
            "Do you have hands-on experience building modern frontend applications "
            "using frameworks such as React.js, Next.js, Angular, Vue.js, or similar, "
            "and do you regularly use AI-assisted development tools "
            "(e.g., Claude Code, GitHub Copilot, Cursor) in your daily workflow?"
        )
        res = platform._resolve_screening(ScreeningQuestion(raw_q, "radio", ["Yes", "No"]))
        self.assertIsNotNone(res)
        self.assertEqual(res.value, "Yes")
        self.assertEqual(platform._screening_review, [])

        # Run 891 #1093 / #1096: Review-page summary must never pollute review queue
        review_blob = (
            "Work experience Edit Please enter your notice period in days 0 "
            "Please enter your current ctc in INR 400000"
        )
        self.assertIsNone(platform._resolve_screening(ScreeningQuestion(review_blob, "checkbox", [])))
        self.assertEqual(platform._screening_review, [])

        # Run 896 #1109-#1112/#1117: LinkedIn Follow-company checkboxes must not enter review
        self.assertIsNone(
            platform._resolve_screening(
                ScreeningQuestion("Follow Xcel HR Solutions to stay up to date with their page", "checkbox", [])
            )
        )
        self.assertEqual(platform._screening_review, [])

        # Run 896 #1113-#1116: _filter_unanswered_blocked must drop already-resolved items even if all resolve
        platform.answers = AnswerEngine([], profile_answers={"notice period": "0 days"})
        filtered = platform._filter_unanswered_blocked(
            [{"text": "What is your notice period*", "kind": "text", "options": []}],
            "linkedin-4436070976",
        )
        self.assertEqual(filtered, [])


class TestLinkedInBlockedSplitAsync(unittest.IsolatedAsyncioTestCase):
    async def test_extract_blocked_questions_splits_asterisk_fields(self):
        modal = MagicMock()
        modal.locator = MagicMock(return_value=MagicMock(all=AsyncMock(return_value=[])))
        blob = "What is your notice period* What is your current compensation* What is your expected compensation?"
        items = await linkedin.LinkedInPlatform._extract_blocked_questions(modal, blob)
        self.assertEqual(
            [item["text"] for item in items],
            [
                "What is your notice period*",
                "What is your current compensation*",
                "What is your expected compensation?",
            ],
        )

