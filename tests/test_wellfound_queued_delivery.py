import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from naukri_agent.config import AgentConfig
from naukri_agent.core.filters import FilterEngine
from naukri_agent.core.models import Job, SkipReason
from naukri_agent.platforms import wellfound


def job():
    return Job('wellfound-123', 'AI Engineer', 'Example', 'https://wellfound.com/jobs/123-example')


class TestWellfoundQueuedDelivery(unittest.IsolatedAsyncioTestCase):
    def platform(self):
        platform = object.__new__(wellfound.WellfoundPlatform)
        platform.page = MagicMock(url=job().url, goto=AsyncMock())
        return platform

    async def test_persisted_undo_is_pending_not_applied(self):
        platform = self.platform()
        detail = MagicMock()
        undo = MagicMock(inner_text=AsyncMock(return_value='Undo · 4:50'))
        with patch.object(wellfound, 'first_visible', new=AsyncMock(side_effect=[detail, undo])):
            self.assertEqual(await platform._application_state(job()), ('pending', 290))
        undo.click.assert_not_called()

    async def test_wrong_job_cannot_establish_receipt(self):
        platform = self.platform()
        platform.page.url = 'https://wellfound.com/jobs/1234-other'
        with patch.object(wellfound, 'first_visible', new=AsyncMock()) as find:
            self.assertEqual(await platform._application_state(job()), ('unknown', None))
        find.assert_not_awaited()

    async def test_navigation_applied_without_target_detail_is_not_receipt(self):
        platform = self.platform()
        with patch.object(wellfound, 'first_visible', new=AsyncMock(return_value=None)):
            self.assertEqual(await platform._application_state(job()), ('unknown', None))

    async def test_active_apply_conflicts_with_applied_elsewhere(self):
        platform = self.platform()
        with patch.object(wellfound, 'first_visible', new=AsyncMock(side_effect=[MagicMock(), None, MagicMock()])) as find:
            self.assertEqual(await platform._application_state(job()), ('unknown', None))
        self.assertEqual(find.await_count, 3)

    async def test_queued_send_requires_later_reloaded_applied_state(self):
        platform = self.platform()
        platform._application_state = AsyncMock(side_effect=[('pending', 290), ('pending', 2), ('applied', None)])
        with patch.object(wellfound.asyncio, 'sleep', new=AsyncMock()) as sleep:
            self.assertEqual(await platform._verify_application(job()), 'applied')
        self.assertEqual(platform.page.goto.await_count, 3)
        self.assertEqual(sleep.await_count, 2)
        self.assertLessEqual(sleep.await_args_list[0].args[0], 30)
        platform.page.click.assert_not_called()

    async def test_initial_unknown_gets_bounded_read_only_rechecks(self):
        platform = self.platform()
        platform._application_state = AsyncMock(side_effect=[('unknown', None), ('unknown', None), ('applied', None)])
        with patch.object(wellfound.asyncio, 'sleep', new=AsyncMock()):
            self.assertEqual(await platform._verify_application(job()), 'applied')
        self.assertEqual(platform.page.goto.await_count, 3)
        platform.page.click.assert_not_called()

    async def test_cancelled_or_unavailable_send_never_becomes_applied(self):
        platform = self.platform()
        platform._application_state = AsyncMock(side_effect=[('pending', 2), ('unknown', None)])
        with patch.object(wellfound.asyncio, 'sleep', new=AsyncMock()):
            self.assertEqual(await platform._verify_application(job()), 'unknown')

    async def test_stuck_countdown_has_bounded_wait(self):
        platform = self.platform()
        platform._application_state = AsyncMock(return_value=('pending', 290))
        clock = MagicMock(time=MagicMock(side_effect=[0, 0, 331]))
        with (patch.object(wellfound.asyncio, 'get_running_loop', return_value=clock),
              patch.object(wellfound.asyncio, 'sleep', new=AsyncMock()) as sleep):
            self.assertEqual(await platform._verify_application(job()), 'pending')
        self.assertEqual(sleep.await_count, 1)
        self.assertEqual(platform.page.goto.await_count, 2)

    async def test_existing_pending_send_cannot_reach_apply_button(self):
        platform = self.platform()
        platform.policy = wellfound.RunPolicy(dry_run=False)
        platform._metrics = None
        platform._application_state = AsyncMock(return_value=('pending', 290))
        platform._verify_application = AsyncMock(return_value='pending')
        platform._read_description = AsyncMock()
        with patch.object(wellfound, 'human_pause', new=AsyncMock()):
            outcome = await platform.apply_to_job(job(), 'Example')
        self.assertEqual(outcome.reason, SkipReason.SUBMISSION_UNCONFIRMED)
        platform._read_description.assert_not_awaited()
        platform.page.click.assert_not_called()

    async def test_undo_detaching_during_inner_text_returns_unknown_not_crash(self):
        platform = self.platform()
        detail = MagicMock()
        undo = MagicMock(inner_text=AsyncMock(side_effect=TimeoutError("detached")))
        with patch.object(wellfound, 'first_visible', new=AsyncMock(side_effect=[detail, undo])):
            self.assertEqual(await platform._application_state(job()), ('unknown', None))
        undo.inner_text.assert_awaited_once_with(timeout=2500)

    async def test_verify_application_retries_transient_goto_timeout(self):
        platform = self.platform()
        platform.page.goto = AsyncMock(side_effect=[TimeoutError("nav timeout"), None])
        platform._application_state = AsyncMock(return_value=('applied', None))
        with patch.object(wellfound.asyncio, 'sleep', new=AsyncMock()) as sleep:
            self.assertEqual(await platform._verify_application(job()), 'applied')
        self.assertEqual(platform.page.goto.await_count, 2)
        sleep.assert_awaited_once_with(2)

    async def test_dismiss_profile_staleness_modal_clicks_close_only(self):
        platform = self.platform()
        modal = MagicMock(count=AsyncMock(return_value=1), is_visible=AsyncMock(return_value=True))
        platform.page.locator = MagicMock(return_value=MagicMock(first=modal))
        close_btn = MagicMock(click=AsyncMock())
        with (patch.object(wellfound, 'first_visible', new=AsyncMock(return_value=close_btn)),
              patch.object(wellfound, 'human_pause', new=AsyncMock())):
            self.assertTrue(await platform._dismiss_profile_staleness_modal())
        close_btn.click.assert_awaited_once()
        platform.page.keyboard.press.assert_not_called()

    async def test_dismiss_profile_staleness_modal_noop_when_absent(self):
        platform = self.platform()
        modal = MagicMock(count=AsyncMock(return_value=0), is_visible=AsyncMock(return_value=False))
        platform.page.locator = MagicMock(return_value=MagicMock(first=modal))
        with patch.object(wellfound, 'first_visible', new=AsyncMock()) as find:
            self.assertFalse(await platform._dismiss_profile_staleness_modal())
        find.assert_not_awaited()


class TestWellfoundMandatoryTraining(unittest.TestCase):
    def test_small_absolute_rupee_range_needs_pay_period(self):
        candidate = job()
        candidate.salary_text = '₹20,000 – ₹25,000'
        candidate.min_salary_lpa, candidate.max_salary_lpa = .2, .25
        self.assertTrue(wellfound._ambiguous_pay_period(candidate))
        for text in ('₹20,000 – ₹25,000 per month', '₹20,000 – ₹25,000 per annum', '₹4L – ₹12L'):
            candidate.salary_text = text
            self.assertFalse(wellfound._ambiguous_pay_period(candidate))

    def test_training_ownership_blocks_but_optional_exposure_does_not(self):
        profile = AgentConfig.load().get_unified_wellfound_profile()
        filters = FilterEngine(profile.filters)
        candidate = job()
        candidate.description = 'Own the full MLOps lifecycle: model training, evaluation, deployment and retraining.'
        self.assertFalse(filters.evaluate_detail(candidate).passed)
        candidate.description = 'Build Python APIs and RAG workflows. Optional MLOps exposure is a bonus.'
        self.assertTrue(filters.evaluate_detail(candidate).passed)
        self.assertNotIn('mlops', profile.core_skills)


class TestWellfoundStructuredExperience(unittest.IsolatedAsyncioTestCase):
    async def test_structured_metadata_experience_overrides_imputed_senior(self):
        platform = object.__new__(wellfound.WellfoundPlatform)
        platform.page = MagicMock()

        desc_node = MagicMock(inner_text=AsyncMock(return_value="Design modular POM architecture using Playwright."))
        exp_node = MagicMock(inner_text=AsyncMock(return_value="3+ years"))

        target_job = Job(
            job_id="wellfound-4953796",
            title="Senior Automation Engineer",
            company="Workong",
            url="https://wellfound.com/jobs/4953796-senior-automation-engineer",
            min_experience=5.0,
            max_experience=10.0,
            experience_imputed=True,
        )

        with patch.object(wellfound, "first_visible", new=AsyncMock(side_effect=[desc_node, exp_node])):
            self.assertTrue(await platform._read_description(target_job))

        self.assertEqual(target_job.min_experience, 3.0)
        self.assertIsNone(target_job.max_experience)
        self.assertFalse(target_job.experience_imputed)

    async def test_page_body_regex_fallback_overrides_imputed_senior(self):
        platform = object.__new__(wellfound.WellfoundPlatform)
        desc_node = MagicMock(inner_text=AsyncMock(return_value="Design modular POM architecture using Playwright."))

        main_elem = MagicMock(
            count=AsyncMock(return_value=1),
            inner_text=AsyncMock(return_value="Location\nBengaluru\nExperience\n3+ years\nSkills\nPlaywright"),
        )
        platform.page = MagicMock()
        platform.page.locator = MagicMock(return_value=MagicMock(first=main_elem))

        target_job = Job(
            job_id="wellfound-4953796",
            title="Senior Automation Engineer",
            company="Workong",
            url="https://wellfound.com/jobs/4953796-senior-automation-engineer",
            min_experience=5.0,
            max_experience=10.0,
            experience_imputed=True,
        )

        with patch.object(wellfound, "first_visible", new=AsyncMock(side_effect=[desc_node, None])):
            self.assertTrue(await platform._read_description(target_job))

        self.assertEqual(target_job.min_experience, 3.0)
        self.assertIsNone(target_job.max_experience)
        self.assertFalse(target_job.experience_imputed)


class TestWellfoundCustomQuestionsAndVisibleModal(unittest.IsolatedAsyncioTestCase):
    async def test_custom_questions_route_to_review_without_submitting(self):
        from naukri_agent.core.models import ApplicationStatus, FilterDecision

        platform = object.__new__(wellfound.WellfoundPlatform)
        platform.policy = wellfound.RunPolicy(dry_run=False)
        platform._metrics = None
        platform._config = AgentConfig.load()
        platform.answers = None
        platform.gemini = MagicMock(generate_wellfound_pitch=MagicMock(return_value="P" * 180))
        platform.artifacts = MagicMock(capture_failure=AsyncMock(return_value="/tmp/wf_custom.png"))

        visible_dialog = MagicMock()
        visible_dialog.count = AsyncMock(return_value=1)
        visible_dialog.inner_text = AsyncMock(return_value="APPLY TO\ntroveo\nExperience\n3+ years")

        interest_ta = MagicMock()
        interest_ta.is_visible = AsyncMock(return_value=True)
        interest_ta.evaluate = AsyncMock(return_value="What interests you about working for this company?*")
        interest_ta.get_attribute = AsyncMock(side_effect=lambda attr: "true" if attr == "aria-required" else None)
        interest_ta.fill = AsyncMock()
        interest_ta.dispatch_event = AsyncMock()

        essay_ta = MagicMock()
        essay_ta.is_visible = AsyncMock(return_value=True)
        essay_ta.evaluate = AsyncMock(return_value="Tell me about a feature you built from the UI down to the API?*")
        essay_ta.get_attribute = AsyncMock(side_effect=lambda attr: "true" if attr == "aria-required" else None)
        essay_ta.fill = AsyncMock()
        essay_ta.dispatch_event = AsyncMock()

        custom_loc = MagicMock()
        custom_loc.all = AsyncMock(return_value=[interest_ta, essay_ta])
        visible_dialog.locator = MagicMock(return_value=custom_loc)

        apply_btn = MagicMock(is_enabled=AsyncMock(return_value=True), click=AsyncMock())

        platform.page = MagicMock()
        platform.page.url = "https://wellfound.com/jobs/5192626-frontend-full-stack-engineer"
        platform.page.goto = AsyncMock()
        platform.page.evaluate = AsyncMock(return_value="POSTED TODAY")
        platform.page.locator = MagicMock(
            return_value=MagicMock(count=AsyncMock(return_value=1), first=visible_dialog)
        )
        platform._application_state = AsyncMock(return_value=("unknown", None))
        platform._read_description = AsyncMock(return_value=True)
        platform._profile_must_skills = MagicMock(return_value=[])

        target_job = Job(
            job_id="wellfound-5192626",
            title="Frontend Full Stack Engineer",
            company="troveo",
            url="https://wellfound.com/jobs/5192626-frontend-full-stack-engineer",
            location="India",
        )
        target_job.description = "Build React + API systems."

        with (
            patch.object(wellfound, "retry_async", new=AsyncMock()),
            patch.object(wellfound, "human_pause", new=AsyncMock()),
            # 1: apply_btn, 2: unauth_prompt, 3: location-gated, 4: relocate, 5: textarea (pitch)
            patch.object(
                wellfound,
                "first_visible",
                new=AsyncMock(side_effect=[apply_btn, None, None, None, None]),
            ),
        ):
            outcome = await platform.apply_to_job(
                target_job,
                "Wellfound Unified (AI & Full Stack)",
                pre_submit_check=lambda _j: FilterDecision(passed=True),
            )

        self.assertEqual(outcome.status, ApplicationStatus.NEEDS_REVIEW)
        self.assertEqual(outcome.reason, SkipReason.STUCK_FLOW)
        self.assertEqual(len(outcome.unanswered_questions), 1)
        self.assertIn("Tell me about a feature you built", outcome.unanswered_questions[0]["text"])
        interest_ta.fill.assert_awaited_once()
        essay_ta.fill.assert_not_awaited()

    async def test_delayed_visible_dialog_falls_back_to_page_submit_button(self):
        """Even when the first dialog check misses slow hydration and a later visible
        dialog renders outside the initial modal handle, page-level submit fallback succeeds."""
        from naukri_agent.core.models import ApplicationStatus, FilterDecision

        platform = object.__new__(wellfound.WellfoundPlatform)
        platform.policy = wellfound.RunPolicy(dry_run=False, side_effects_enabled=True)
        platform._metrics = None
        platform._config = AgentConfig.load()
        platform.answers = None
        platform.gemini = MagicMock(generate_wellfound_pitch=MagicMock(return_value="P" * 180))
        platform.artifacts = MagicMock(capture_failure=AsyncMock(return_value="/tmp/wf_submit.png"))

        visible_dialog = MagicMock()
        # First pass before re-click has count=0; after re-click count=0 still so modal_loc=None,
        # then before submit check count=1 via visible_dialog
        visible_dialog.count = AsyncMock(side_effect=[0, 0, 1])
        visible_dialog.wait_for = AsyncMock(side_effect=TimeoutError("delayed"))
        visible_dialog.inner_text = AsyncMock(return_value="APPLY TO\nPropsoch")
        visible_dialog.locator = MagicMock(return_value=MagicMock(all=AsyncMock(return_value=[])))

        apply_btn = MagicMock(
            count=AsyncMock(return_value=1),
            is_enabled=AsyncMock(return_value=True),
            is_visible=AsyncMock(return_value=True),
            click=AsyncMock(),
        )
        submit_btn = MagicMock(click=AsyncMock())

        platform.page = MagicMock()
        platform.page.url = "https://wellfound.com/jobs/5307592-full-stack-developer"
        platform.page.goto = AsyncMock()
        platform.page.evaluate = AsyncMock(return_value="POSTED TODAY")
        platform.page.locator = MagicMock(
            return_value=MagicMock(
                count=AsyncMock(return_value=1),
                all=AsyncMock(return_value=[]),
                first=visible_dialog,
            )
        )
        platform._application_state = AsyncMock(return_value=("unknown", None))
        platform._verify_application = AsyncMock(return_value="applied")
        platform._read_description = AsyncMock(return_value=True)
        platform._profile_must_skills = MagicMock(return_value=[])

        target_job = Job(
            job_id="wellfound-5307592",
            title="Full Stack Developer",
            company="Propsoch",
            url="https://wellfound.com/jobs/5307592-full-stack-developer",
            location="Bengaluru",
        )
        target_job.description = "Build React + Node.js systems."

        with (
            patch.object(wellfound, "retry_async", new=AsyncMock()),
            patch.object(wellfound, "human_pause", new=AsyncMock()),
            # 1: apply_btn, 2: unauth_prompt, 3: location-gated, 4: relocate,
            # 5: pitch textarea, 6: form submit (None), 7: modal_loc submit (None),
            # 8: page fallback submit, 9: instant_confirmation (None)
            patch.object(
                wellfound,
                "first_visible",
                new=AsyncMock(side_effect=[apply_btn, None, None, None, None, None, None, submit_btn, None]),
            ),
        ):
            outcome = await platform.apply_to_job(
                target_job,
                "Wellfound Unified (AI & Full Stack)",
                pre_submit_check=lambda _j: FilterDecision(passed=True),
            )

        self.assertEqual(outcome.status, ApplicationStatus.APPLIED)
        self.assertEqual(apply_btn.click.await_count, 2)
        submit_btn.click.assert_awaited_once()



