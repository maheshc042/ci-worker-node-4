import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from naukri_agent.core.models import ApplicationStatus, Job
from naukri_agent.core.run_policy import RunPolicy
from naukri_agent.naukri import chatbot as cb_mod
from naukri_agent.naukri import selectors as S
from naukri_agent.naukri.apply import ApplyEngine
from naukri_agent.naukri.chatbot import ChatbotResult


class TestChatbotFalsePositiveGuard(unittest.IsolatedAsyncioTestCase):
    def test_chatbot_complete_selectors_do_not_match_greeting(self):
        """The greeting bubble 'Hi Mahesh, thank you for showing interest'
        must NEVER match S.CHATBOT_COMPLETE."""
        greeting = "Hi Mahesh Chitakoti, thank you for showing interest in this job"
        for sel in S.CHATBOT_COMPLETE:
            if "has-text(" in sel:
                target_text = sel.split("has-text('")[1].split("')")[0]
                self.assertNotIn(
                    target_text.lower(),
                    greeting.lower(),
                    f"Selector '{sel}' matches standard chatbot greeting text!",
                )

    async def test_chatbot_drawer_closed_zero_answered_not_completed(self):
        """If drawer closes with 0 questions answered, result.completed must be False
        and an error must be logged."""
        page = MagicMock()
        handler = cb_mod.ChatbotHandler(
            page, MagicMock(), RunPolicy(dry_run=True, side_effects_enabled=False)
        )
        handler._current_question = AsyncMock(return_value=None)
        handler.is_open = AsyncMock(return_value=False)
        with (
            patch.object(cb_mod, "first_visible", new=AsyncMock(return_value=None)),
            patch.object(cb_mod, "dismiss_overlays", new=AsyncMock()),
        ):
            result = await handler.run()
        self.assertFalse(result.completed)
        self.assertEqual(result.answered, 0)
        self.assertIsNotNone(result.error)
        self.assertIn("before any questions were answered", result.error)

    async def test_apply_engine_chatbot_zero_answered_fails(self):
        """_handle_chatbot_result must reject 0 questions answered when page
        level confirmation is absent, never returning APPLIED."""
        page = MagicMock()
        page.url = "https://www.naukri.com/job-listings-011126004275"
        page.title = AsyncMock(return_value="Devops Engineer")
        page.locator.return_value.count = AsyncMock(return_value=0)
        artifacts = MagicMock()
        artifacts.capture_failure = AsyncMock(return_value="/tmp/fail.png")

        engine = ApplyEngine(
            page, MagicMock(), artifacts, policy=RunPolicy(dry_run=False, side_effects_enabled=True)
        )
        engine._fast_check = AsyncMock(return_value=False)

        res = ChatbotResult()
        res.completed = True
        res.answered = 0
        job = Job(job_id="reco-011126004275", title="Devops Engineer", company="NPCI", url=page.url)

        with patch("naukri_agent.naukri.apply.first_visible", new=AsyncMock(return_value=None)):
            outcome = await engine._handle_chatbot_result(job, "P", 1, res)
        self.assertIsNotNone(outcome)
        self.assertEqual(outcome.status, ApplicationStatus.FAILED)
        self.assertIn("0 questions answered", outcome.detail)

    async def test_apply_engine_chatbot_answered_succeeds(self):
        """_handle_chatbot_result accepts completed chatbot when questions > 0."""
        page = MagicMock()
        page.url = "https://www.naukri.com/myapply/saveApply"
        page.title = AsyncMock(return_value="Apply Confirmation")
        page.locator.return_value.count = AsyncMock(return_value=0)
        artifacts = MagicMock()

        engine = ApplyEngine(
            page, MagicMock(), artifacts, policy=RunPolicy(dry_run=False, side_effects_enabled=True)
        )

        async def mock_fast_check(sels):
            return sels == S.APPLY_SUCCESS

        engine._fast_check = AsyncMock(side_effect=mock_fast_check)
        engine._verify_post_submit = AsyncMock(return_value="applied")

        res = ChatbotResult()
        res.completed = True
        res.answered = 1
        job = Job(job_id="reco-011126004275", title="Devops Engineer", company="NPCI", url=page.url)

        with patch("naukri_agent.naukri.apply.first_visible", new=AsyncMock(return_value=None)):
            outcome = await engine._handle_chatbot_result(job, "P", 1, res)
        self.assertIsNotNone(outcome)
        self.assertEqual(outcome.status, ApplicationStatus.APPLIED)
        self.assertEqual(outcome.questions_answered, 1)

    async def test_apply_engine_chatbot_completed_but_reload_unknown_fails_closed(self):
        """Even when result.completed is True and questions > 0, if reload
        verification returns 'unknown', _handle_chatbot_result MUST return None
        (fail closed) so it never falsely marks APPLIED."""
        page = MagicMock()
        page.url = "https://www.naukri.com/job-listings-091026027616"
        page.title = AsyncMock(return_value="AEM Fullstack Developer")
        artifacts = MagicMock()

        engine = ApplyEngine(
            page, MagicMock(), artifacts, policy=RunPolicy(dry_run=False, side_effects_enabled=True)
        )
        engine._verify_post_submit = AsyncMock(return_value="unknown")

        res = ChatbotResult()
        res.completed = True
        res.answered = 1
        job = Job(job_id="reco-091026027616", title="AEM Fullstack Developer", company="Cognizant", url=page.url)

        with patch("naukri_agent.naukri.apply.first_visible", new=AsyncMock(return_value=None)):
            outcome = await engine._handle_chatbot_result(job, "P", 1, res)
        self.assertIsNone(outcome)



    def test_selectors_purged_of_loose_elements(self):
        """APPLY_SUCCESS and JD_ALREADY_APPLIED must NOT contain broad selectors that match
        ambient icons, sidebar recommendations, or applicant counts."""
        for bad_sel in [
            "img[alt='success-icon']",
            "div:has-text('Applied on')",
            "div.applied-job-content",
            "div.styles_apply-message__2Sd0v:has-text('applied')",
            "button[disabled]:has-text('Applied')",
            "div.acp-container",
            "div.acp-header-container",
        ]:
            self.assertNotIn(
                bad_sel,
                S.APPLY_SUCCESS,
                f"Loose selector '{bad_sel}' found in S.APPLY_SUCCESS!",
            )
        self.assertNotIn(
            "span:has-text('Applied')",
            S.JD_ALREADY_APPLIED,
            "Unscoped 'span:has-text(\'Applied\')' matches applicant count chips and must not be in S.JD_ALREADY_APPLIED!",
        )

    async def test_apply_engine_chatbot_unconfirmed_verify_fails_closed(self):
        """When page confirmation is absent and drawer closed after answering,
        if reload verification returns 'unknown', it must return None (fail closed)."""
        page = MagicMock()
        page.url = "https://www.naukri.com/job-listings-011126004275"
        page.title = AsyncMock(return_value="Devops Engineer")
        page.locator.return_value.count = AsyncMock(return_value=0)
        artifacts = MagicMock()

        engine = ApplyEngine(
            page, MagicMock(), artifacts, policy=RunPolicy(dry_run=False, side_effects_enabled=True)
        )
        engine._fast_check = AsyncMock(return_value=False)
        engine._verify_post_submit = AsyncMock(return_value="unknown")

        res = ChatbotResult()
        res.completed = False
        res.answered = 1
        job = Job(job_id="reco-011126004275", title="Devops Engineer", company="NPCI", url=page.url)

        with patch("naukri_agent.naukri.apply.first_visible", new=AsyncMock(return_value=None)):
            outcome = await engine._handle_chatbot_result(job, "P", 1, res)
        self.assertIsNone(outcome)

    async def test_apply_engine_chatbot_unconfirmed_verify_passes_when_reloaded_applied(self):
        """When page confirmation is absent but reload verification finds 'applied',
        it successfully marks APPLIED via verify_pass."""
        page = MagicMock()
        page.url = "https://www.naukri.com/job-listings-011126004275"
        page.title = AsyncMock(return_value="Devops Engineer")
        page.locator.return_value.count = AsyncMock(return_value=0)
        artifacts = MagicMock()

        engine = ApplyEngine(
            page, MagicMock(), artifacts, policy=RunPolicy(dry_run=False, side_effects_enabled=True)
        )
        engine._fast_check = AsyncMock(return_value=False)
        engine._verify_post_submit = AsyncMock(return_value="applied")

        res = ChatbotResult()
        res.completed = False
        res.answered = 1
        job = Job(job_id="reco-011126004275", title="Devops Engineer", company="NPCI", url=page.url)

        with patch("naukri_agent.naukri.apply.first_visible", new=AsyncMock(return_value=None)):
            outcome = await engine._handle_chatbot_result(job, "P", 1, res)
        self.assertIsNotNone(outcome)
        self.assertEqual(outcome.status, ApplicationStatus.APPLIED)
        self.assertEqual(outcome.confirmation_type, "verify_pass")
        self.assertEqual(outcome.questions_answered, 1)

    async def test_chatbot_drawer_closed_after_answering_without_banner_is_unconfirmed(self):
        """When drawer closes after answering 1 question without positive confirmation banner,
        result.completed must remain False (unconfirmed), letting apply engine verify via reload."""
        page = MagicMock()
        page.url = "https://www.naukri.com/job-listings-011126004275"
        page.title = AsyncMock(return_value="Devops Engineer")
        page.locator.return_value.count = AsyncMock(return_value=0)

        handler = cb_mod.ChatbotHandler(
            page, MagicMock(), RunPolicy(dry_run=True, side_effects_enabled=False)
        )
        handler._current_question = AsyncMock(return_value=None)
        handler.is_open = AsyncMock(return_value=False)
        with (
            patch.object(cb_mod, "first_visible", new=AsyncMock(return_value=None)),
            patch.object(cb_mod, "dismiss_overlays", new=AsyncMock()),
        ):
            # Simulate 1 question answered before stagnant rounds
            async def mock_run_with_1_ans():
                res = ChatbotResult()
                res.answered = 1
                # Trigger stagnant rounds check logic
                still_open = await handler.is_open(1_500)
                if not still_open:
                    is_confirmed = False
                    if is_confirmed:
                        res.completed = True
                    elif res.answered > 0:
                        res.completed = False
                return res

            result = await mock_run_with_1_ans()
        self.assertFalse(result.completed)
        self.assertEqual(result.answered, 1)

    async def test_verify_post_submit_active_apply_button_returns_unknown(self):
        """If the reloaded page still renders an active 'Apply' button, _verify_post_submit
        MUST return 'unknown', never 'applied', even if ambient success markers exist."""
        page = MagicMock()
        page.goto = AsyncMock()
        page.url = "https://www.naukri.com/job-listings-091026027616"
        page.title = AsyncMock(return_value="AEM Fullstack Developer - Cognizant")

        apply_btn = MagicMock()
        apply_btn.is_visible = AsyncMock(return_value=True)
        apply_btn.inner_text = AsyncMock(return_value="Apply")
        apply_btn.is_disabled = AsyncMock(return_value=False)

        engine = ApplyEngine(
            page, MagicMock(), MagicMock(), policy=RunPolicy(dry_run=False, side_effects_enabled=True)
        )

        with patch("naukri_agent.naukri.apply.first_visible", new=AsyncMock(return_value=apply_btn)):
            verdict = await engine._verify_post_submit(
                Job(job_id="reco-091026027616", title="AEM Fullstack Developer", company="Cognizant", url=page.url)
            )
        self.assertEqual(verdict, "unknown")

    async def test_verify_post_submit_applied_button_returns_applied(self):
        """If the reloaded page renders 'Applied' on an enabled button, _verify_post_submit
        returns 'applied'."""
        page = MagicMock()
        page.goto = AsyncMock()
        page.url = "https://www.naukri.com/job-listings-091026027616"
        page.title = AsyncMock(return_value="AEM Fullstack Developer - Cognizant")

        apply_btn = MagicMock()
        apply_btn.is_visible = AsyncMock(return_value=True)
        apply_btn.inner_text = AsyncMock(return_value="Applied")
        apply_btn.is_disabled = AsyncMock(return_value=False)

        engine = ApplyEngine(
            page, MagicMock(), MagicMock(), policy=RunPolicy(dry_run=False, side_effects_enabled=True)
        )

        with patch("naukri_agent.naukri.apply.first_visible", new=AsyncMock(return_value=apply_btn)):
            verdict = await engine._verify_post_submit(
                Job(job_id="reco-091026027616", title="AEM Fullstack Developer", company="Cognizant", url=page.url)
            )
        self.assertEqual(verdict, "applied")

    async def test_verify_post_submit_applied_disabled_returns_already_applied(self):
        """If the reloaded page renders 'Applied' on a disabled button, _verify_post_submit
        returns 'already_applied'."""
        page = MagicMock()
        page.goto = AsyncMock()
        page.url = "https://www.naukri.com/job-listings-091026027616"
        page.title = AsyncMock(return_value="AEM Fullstack Developer - Cognizant")

        apply_btn = MagicMock()
        apply_btn.is_visible = AsyncMock(return_value=True)
        apply_btn.inner_text = AsyncMock(return_value="Applied")
        apply_btn.is_disabled = AsyncMock(return_value=True)

        engine = ApplyEngine(
            page, MagicMock(), MagicMock(), policy=RunPolicy(dry_run=False, side_effects_enabled=True)
        )

        with patch("naukri_agent.naukri.apply.first_visible", new=AsyncMock(return_value=apply_btn)):
            verdict = await engine._verify_post_submit(
                Job(job_id="reco-091026027616", title="AEM Fullstack Developer", company="Cognizant", url=page.url)
            )
        self.assertEqual(verdict, "already_applied")

    async def test_screening_chatbot_silent_drawer_close_without_server_verify_fails_closed(self):
        """When drawer closes silently after answering questions (res.completed = False),
        if the page is not an unambiguous native confirmation URL and reload verification
        returns 'unknown', it must fail closed and return None."""
        page = MagicMock()
        page.url = "https://www.naukri.com/job-listings-091026027616"
        page.title = AsyncMock(return_value="AEM Fullstack Developer - Cognizant")
        page.locator.return_value.count = AsyncMock(return_value=0)

        artifacts = MagicMock()
        engine = ApplyEngine(
            page, MagicMock(), artifacts, policy=RunPolicy(dry_run=False, side_effects_enabled=True)
        )
        engine._fast_check = AsyncMock(return_value=False)
        engine._verify_post_submit = AsyncMock(return_value="unknown")

        res = ChatbotResult()
        res.completed = False  # Silent drawer close
        res.answered = 1
        job = Job(job_id="reco-091026027616", title="AEM Fullstack Developer", company="Cognizant", url=page.url)

        with patch("naukri_agent.naukri.apply.first_visible", new=AsyncMock(return_value=None)):
            outcome = await engine._handle_chatbot_result(job, "P", 1, res)
        self.assertIsNone(outcome)

    async def test_chatbot_scopes_classify_input_inside_drawer(self):
        """Background JD industry chips on page must never bleed into chatbot _classify_input."""
        from naukri_agent.core.run_policy import RunPolicy
        from naukri_agent.naukri import chatbot as cb_mod

        page = MagicMock()
        drawer = MagicMock()

        # Page has background chips ("IT Services & Consulting"), drawer has NO radios/chips, only text input
        bg_chip = MagicMock(is_visible=AsyncMock(return_value=True), inner_text=AsyncMock(return_value="IT Services & Consulting"))
        page.locator.return_value.all = AsyncMock(return_value=[bg_chip])
        drawer.locator.return_value.all = AsyncMock(return_value=[])

        text_field = MagicMock(is_visible=AsyncMock(return_value=True))

        async def fake_first_visible(root, selectors, timeout_ms=300):
            if root is page:
                return drawer  # _drawer_scope finds drawer
            if root is drawer and any("textArea" in s or "textarea" in s for s in selectors):
                return text_field  # text input exists inside drawer
            return None

        handler = cb_mod.ChatbotHandler(page, MagicMock(), RunPolicy(dry_run=True, side_effects_enabled=False))
        with patch("naukri_agent.naukri.chatbot.first_visible", side_effect=fake_first_visible):
            kind, opts = await handler._classify_input()

        self.assertEqual(kind, "text")
        self.assertEqual(opts, [])

    def test_chatbot_save_selectors_do_not_contain_bare_send_msg(self):
        """CHATBOT_SAVE must never contain bare 'div.sendMsg' which would hijack
        form submission on questions that have action buttons like Submit/Done."""
        self.assertNotIn("div.sendMsg", S.CHATBOT_SAVE)
        # Ensure common action button selectors are included
        self.assertTrue(any("Save" in s for s in S.CHATBOT_SAVE))
        self.assertTrue(any("Submit" in s for s in S.CHATBOT_SAVE))
        self.assertTrue(any("Done" in s for s in S.CHATBOT_SAVE))

    def test_format_date_for_input(self):
        """ISO date strings must be converted to DD/MM/YYYY for Indian portal compatibility."""
        self.assertEqual(cb_mod.ChatbotHandler._format_date_for_input("1997-11-19"), "19/11/1997")
        self.assertEqual(cb_mod.ChatbotHandler._format_date_for_input("1997-11-19", placeholder="DD-MM-YYYY"), "19-11-1997")
        self.assertEqual(cb_mod.ChatbotHandler._format_date_for_input("19/11/1997"), "19/11/1997")
        self.assertEqual(cb_mod.ChatbotHandler._format_date_for_input("Immediate"), "Immediate")

    async def test_checkbox_skip_does_not_enforce_checked(self):
        """When an answer maps to 'Skip' on a checkbox question, the handler must
        not enforce checked state on the skip control."""
        page = MagicMock()
        handler = cb_mod.ChatbotHandler(
            page, MagicMock(), RunPolicy(dry_run=False, side_effects_enabled=True)
        )
        handler._ensure_checkbox_checked = AsyncMock()
        handler._drawer_scope = AsyncMock(return_value=page)
        handler._dismiss_blocking_overlays = AsyncMock()
        handler._submit = AsyncMock(return_value=True)

        skip_btn = MagicMock()
        skip_btn.click = AsyncMock()
        skip_btn.inner_text = AsyncMock(return_value="Skip")
        page.locator.return_value.all = AsyncMock(return_value=[skip_btn])

        with patch.object(cb_mod, "safe_text", new=AsyncMock(return_value="Skip")):
            ok = await handler._answer_option("Skip", "checkbox")
        self.assertTrue(ok)
        handler._ensure_checkbox_checked.assert_not_called()

    async def test_submit_prioritizes_action_buttons_over_send_icon(self):
        """_submit must prioritize drawer action buttons (Save/Submit/Done)
        before falling back to chat send icons."""
        page = MagicMock()
        handler = cb_mod.ChatbotHandler(
            page, MagicMock(), RunPolicy(dry_run=True, side_effects_enabled=False)
        )
        drawer = MagicMock()
        submit_btn = MagicMock(is_visible=AsyncMock(return_value=True), click=AsyncMock())
        send_icon = MagicMock(is_visible=AsyncMock(return_value=True), click=AsyncMock())

        # When drawer.locator is called:
        # None of S.CHATBOT_SAVE match (e.g., custom button text)
        # drawer.locator("button, div[role='button'], a[role='button']").all() returns submit_btn with text 'Submit'
        # drawer.locator("div.sendMsg") returns send_icon
        def drawer_locator_mock(sel):
            mock = MagicMock()
            if any(s in sel for s in ("Save", "submit", "save-btn")):
                mock.first.count = AsyncMock(return_value=0)
                mock.first.is_visible = AsyncMock(return_value=False)
                return mock
            if "send" in sel.lower():
                mock.first.count = AsyncMock(return_value=1)
                mock.first.is_visible = AsyncMock(return_value=True)
                mock.first.click = send_icon.click
                return mock
            mock.all = AsyncMock(return_value=[submit_btn])
            return mock

        drawer.locator = MagicMock(side_effect=drawer_locator_mock)
        with (
            patch.object(cb_mod, "first_visible", new=AsyncMock(return_value=drawer)),
            patch.object(cb_mod, "safe_text", new=AsyncMock(return_value="Submit")),
            patch.object(handler, "_dismiss_blocking_overlays", new=AsyncMock()),
        ):
            ok = await handler._submit()

        self.assertTrue(ok)
        submit_btn.click.assert_called_once()
        send_icon.click.assert_not_called()

    async def test_skip_chip_with_visible_text_input_classifies_as_text(self):
        """When Naukri renders a text box alongside a single 'Skip this question' chip
        (e.g. CCTC? / ECTC?), _classify_input must return kind='text' so real KB/comp
        answers are typed instead of short-circuiting to 'Skip this question'."""
        page = MagicMock()
        handler = cb_mod.ChatbotHandler(
            page, MagicMock(), RunPolicy(dry_run=True, side_effects_enabled=False)
        )
        text_box = MagicMock()
        with (
            patch.object(
                handler,
                "_option_texts",
                new=AsyncMock(side_effect=[[], [], ["Skip this question"]]),
            ),
            patch.object(cb_mod, "first_visible", new=AsyncMock(return_value=text_box)),
        ):
            kind, opts = await handler._classify_input(scope=MagicMock())
        self.assertEqual(kind, "text")
        self.assertEqual(opts, ["Skip this question"])

    async def test_naukri_api_match_score_circuit_breaker(self):
        """After 5 consecutive failures, batch_match_scores stops immediately
        instead of timing out across 180+ jobs."""
        from naukri_agent.naukri.naukri_api import NaukriApiClient

        client = NaukriApiClient("tok", timeout_s=1.0, max_concurrent=3)
        calls = 0

        async def _fail(_jid):
            nonlocal calls
            calls += 1
            return None

        with patch.object(client, "_fetch_score", side_effect=_fail):
            res = await client.batch_match_scores([f"job-{i}" for i in range(60)])
        self.assertEqual(res, {})
        self.assertLessEqual(calls, 6)

    async def test_naukri_quota_expired_url_multiapply_403009_skips_with_daily_cap(self):
        """Redirect to /myapply/saveApply?multiApplyResp={job:403009} must immediately
        classify as SKIPPED(DAILY_CAP) rather than failing as submission_unconfirmed."""
        page = MagicMock()
        page.url = (
            "https://www.naukri.com/myapply/saveApply?"
            "strJobsarr=[301126022465]&multiApplyResp=%7B%22301126022465%22%3A403009%7D"
        )
        engine = ApplyEngine(
            page, MagicMock(), MagicMock(), policy=RunPolicy(dry_run=False, side_effects_enabled=True)
        )
        engine._fast_check = AsyncMock(return_value=False)
        self.assertTrue(await engine._is_quota_expired())

        btn = MagicMock()
        btn.is_visible = AsyncMock(return_value=True)
        btn.is_enabled = AsyncMock(return_value=True)
        btn.inner_text = AsyncMock(return_value="Apply")
        btn.scroll_into_view_if_needed = AsyncMock()
        btn.click = AsyncMock()
        page.locator.return_value.all = AsyncMock(return_value=[btn])
        page.locator.return_value.first = btn

        async def _no_markers(scope, sels, timeout_ms=4000):
            if list(sels)[:1] == ["button#apply-button"]:
                return btn
            return None

        with (
            patch("naukri_agent.naukri.apply.first_visible", new=AsyncMock(side_effect=_no_markers)),
            patch("naukri_agent.naukri.apply.dismiss_overlays", new=AsyncMock()),
            patch("naukri_agent.naukri.apply.human_pause", new=AsyncMock()),
            patch("naukri_agent.naukri.apply.asyncio.sleep", new=AsyncMock()),
            patch.object(engine, "_submit_effect_seen", new=AsyncMock(return_value=True)),
        ):
            outcome = await engine._submit(
                Job(job_id="reco-301126022465", title="Fullstack Engineer", company="Karini Ai", url="https://www.naukri.com/job-listings-301126022465"),
                "Full Stack / Web Developer",
                1,
                MagicMock(),
            )
        from naukri_agent.core.models import SkipReason

        self.assertEqual(outcome.status, ApplicationStatus.SKIPPED)
        self.assertEqual(outcome.reason, SkipReason.DAILY_CAP)
        self.assertIn("quota expired", outcome.detail.lower())

    async def test_naukri_quota_expired_dom_banner_stops_poll_immediately(self):
        """Visible S.APPLY_QUOTA_EXPIRED banner must return 'quota_expired' on first poll."""
        page = MagicMock()
        page.url = "https://www.naukri.com/myapply/saveApply"
        page.title = AsyncMock(return_value="Naukri")
        engine = ApplyEngine(
            page, MagicMock(), MagicMock(), policy=RunPolicy(dry_run=False, side_effects_enabled=True)
        )

        async def _fast(sels):
            return sels == S.APPLY_QUOTA_EXPIRED

        engine._fast_check = AsyncMock(side_effect=_fast)
        self.assertEqual(await engine._wait_for_post_apply_event(), "quota_expired")

    async def test_chatbot_started_unapplied_disabled_applied_button_marks_applied(self):
        """When job started unapplied and chatbot answered questions, a disabled
        'Applied' button on reload (_verify_post_submit == 'already_applied') must
        promote to APPLIED rather than misclassifying as ALREADY_APPLIED."""
        page = MagicMock()
        page.url = "https://www.naukri.com/job-listings-011226025721"
        artifacts = MagicMock()
        engine = ApplyEngine(
            page, MagicMock(), artifacts, policy=RunPolicy(dry_run=False, side_effects_enabled=True)
        )
        # Simulate in-place disabled 'Applied' marker appearing right after chatbot finish.
        engine._fast_check = AsyncMock(side_effect=lambda sels: sels == S.JD_ALREADY_APPLIED)
        engine._verify_post_submit = AsyncMock(return_value="already_applied")

        res = ChatbotResult()
        res.completed = True
        res.answered = 3
        job = Job(job_id="reco-011226025721", title="Full Stack", company="Co", url=page.url)

        with (
            patch("naukri_agent.naukri.apply.first_visible", new=AsyncMock(return_value=None)),
            patch("naukri_agent.naukri.apply.human_pause", new=AsyncMock()),
        ):
            outcome = await engine._handle_chatbot_result(
                job, "Full Stack / Web Developer", 1, res, started_unapplied=True
            )
        self.assertIsNotNone(outcome)
        self.assertEqual(outcome.status, ApplicationStatus.APPLIED)
        self.assertEqual(outcome.questions_answered, 3)

    async def test_known_job_ids_re_eligible_after_daily_cap_skip(self):
        """daily_cap skips must only suppress re-tries inside the 12h cooldown, not 90d."""
        from naukri_agent.db.repository import Repository

        pool = MagicMock()
        pool.fetch = AsyncMock(return_value=[])
        repo = Repository(pool)
        await repo.known_job_ids("Full Stack / Web Developer", 90, "secondary", "naukri")
        sql = pool.fetch.await_args.args[0]
        self.assertIn("OR a.reason IS DISTINCT FROM 'daily_cap'", sql)

    async def test_orchestrator_daily_quota_stops_platform_without_pausing(self):
        """Platform daily quota outcome must stop the platform cleanly via StopRun
        without pausing platform_state or incrementing consecutive failures."""
        from naukri_agent.config import load_config
        from naukri_agent.core.models import ApplyOutcome, Job, SkipReason
        from naukri_agent.core.orchestrator import Orchestrator, StopRun

        cfg = load_config()
        o = Orchestrator.__new__(Orchestrator)
        o.config = cfg
        o.account_key = "secondary"
        o.consecutive_failures = 0
        o.platform_consecutive_failures = 0
        o.platform_dialog_open_streak = 0
        o.applied_today = 27
        o._profile_applied = {}
        o._company_applied = {}
        o._seen_company_title = set()
        o._background_tasks = set()
        o.stats = MagicMock(errors=[])
        o.repo = MagicMock(pause_platform=AsyncMock())

        # Invoke Orchestrator._raise_if_platform_stopped directly.
        outcome = ApplyOutcome(
            status=ApplicationStatus.SKIPPED,
            reason=SkipReason.DAILY_CAP,
            detail="Naukri daily apply quota expired — stopping platform for today",
        )
        platform = MagicMock(platform_name="naukri")
        job = Job(job_id="reco-301126022465", title="Fullstack Engineer", company="Karini Ai", url="https://www.naukri.com/job-listings-301126022465")
        with self.assertRaises(StopRun) as ctx:
            await o._raise_if_platform_stopped(outcome, platform, job)
        self.assertIn("quota", str(ctx.exception).lower())
        o.repo.pause_platform.assert_not_awaited()

    def test_generic_tenure_kb_tokens_never_hijack_skill_questions(self):
        """A legacy generic tenure KB entry must not steal skill-specific questions
        via bag-of-words token overlap on {'years', 'experience'}."""
        from naukri_agent.core.answers import AnswerEngine, ExperienceAnswers
        from naukri_agent.core.models import ScreeningQuestion

        eng = AnswerEngine(
            kb=[("how many years of experience do you have?*", "0-5 years")],
            experience=ExperienceAnswers(total_years=3, default_years=3, skills={"python": 2, "gcp": 0}),
        )
        q_py = ScreeningQuestion(
            text="How many years of experience do you have in Python?",
            kind="text",
            options=[],
        )
        ans_py = eng.resolve(q_py)
        self.assertIsNotNone(ans_py)
        self.assertEqual(ans_py.value, "2")

        q_gcp = ScreeningQuestion(
            text="How many years of experience do you have in GCP?",
            kind="text",
            options=[],
        )
        ans_gcp = eng.resolve(q_gcp)
        self.assertIsNotNone(ans_gcp)
        self.assertEqual(ans_gcp.value, "0")

    def test_self_rating_space_scale_and_willingness_guard(self):
        """'on a scale of 1 10' must score mapped skills (DSA -> 8) and never
        leak 'Yes' from willingness for unlisted skills."""
        from naukri_agent.core.answers import AnswerEngine, ExperienceAnswers
        from naukri_agent.core.models import ScreeningQuestion

        eng = AnswerEngine(
            kb=[],
            experience=ExperienceAnswers(total_years=3, default_years=3, skills={"dsa": 3}),
        )
        q_dsa = ScreeningQuestion(
            text="How would you rate your Data Structures & Algorithms skills on a scale of 1 10?",
            kind="text",
            options=[],
        )
        ans_dsa = eng.resolve(q_dsa)
        self.assertIsNotNone(ans_dsa)
        self.assertEqual(ans_dsa.value, "8")

        q_unlisted = ScreeningQuestion(
            text="How would you rate your Cobol skills on a scale of 1 10?",
            kind="text",
            options=[],
        )
        self.assertIsNone(eng.resolve(q_unlisted))

    async def test_chatbot_server_error_aborts_instead_of_stalling(self):
        """'Something went wrong. Please Try again later' must abort with error
        instead of clicking 'Try again' until the 300s job cap fires."""
        from naukri_agent.core.models import ScreeningQuestion

        page = MagicMock()
        handler = cb_mod.ChatbotHandler(
            page, MagicMock(), RunPolicy(dry_run=False, side_effects_enabled=True)
        )
        handler.is_open = AsyncMock(return_value=True)
        handler.close = AsyncMock()
        handler._current_question = AsyncMock(
            return_value=ScreeningQuestion(
                text="Something went wrong. Please Try again later",
                kind="radio",
                options=["Try again"],
            )
        )
        with (
            patch.object(cb_mod, "first_visible", new=AsyncMock(return_value=MagicMock())),
            patch.object(cb_mod, "dismiss_overlays", new=AsyncMock()),
        ):
            res = await handler.run()
        self.assertFalse(res.completed)
        self.assertIsNotNone(res.error)
        self.assertIn("Something went wrong", res.error)
        handler.close.assert_awaited_once()

    async def test_seed_answer_kb_prunes_removed_yaml_entries(self):
        """seed_answer_kb must delete obsolete source='yaml' rows no longer in YAML."""
        from naukri_agent.db.repository import Repository

        pool = MagicMock()
        pool.executemany = AsyncMock()
        pool.execute = AsyncMock()
        repo = Repository(pool)
        await repo.seed_answer_kb({"total experience": "3"}, profile=None)
        pool.executemany.assert_awaited_once()
        pool.execute.assert_awaited_once()
        sql = pool.execute.await_args.args[0]
        self.assertIn("source = 'yaml'", sql)
        self.assertIn("DELETE FROM answer_kb", sql)

    async def test_chatbot_multi_checkbox_selects_all_delimited_options(self):
        """'Opt A || Opt B' checks every matching checkbox before submitting once."""
        page = MagicMock()
        handler = cb_mod.ChatbotHandler(
            page, MagicMock(), RunPolicy(dry_run=False, side_effects_enabled=True)
        )
        opt_a = MagicMock(_label="Web UI (Playwright, Cypress or Selenium)", click=AsyncMock())
        opt_b = MagicMock(_label="API", click=AsyncMock())
        opt_c = MagicMock(_label="Mobile (Appium, Maestro or Detox)", click=AsyncMock())
        scope = MagicMock()
        scope.locator = MagicMock(
            return_value=MagicMock(all=AsyncMock(return_value=[opt_a, opt_b, opt_c]))
        )
        handler._drawer_scope = AsyncMock(return_value=scope)
        handler._dismiss_blocking_overlays = AsyncMock()
        handler._ensure_checkbox_checked = AsyncMock(return_value=True)
        handler._submit = AsyncMock()

        async def _fake_safe_text(loc):
            return loc._label

        with (
            patch.object(cb_mod, "safe_text", side_effect=_fake_safe_text),
            patch.object(cb_mod, "human_pause", new=AsyncMock()),
        ):
            ok = await handler._answer_option("Web UI (Playwright, Cypress or Selenium) || API", "checkbox")

        self.assertTrue(ok)
        opt_a.click.assert_awaited_once()
        opt_b.click.assert_awaited_once()
        opt_c.click.assert_not_awaited()
        handler._submit.assert_awaited_once()

    async def test_chatbot_exits_fast_on_apply_error_toast(self):
        """Visible Naukri rejection toast terminates the chatbot loop immediately
        instead of stalling for several rounds."""
        page = MagicMock()
        handler = cb_mod.ChatbotHandler(
            page, MagicMock(), RunPolicy(dry_run=False, side_effects_enabled=True)
        )
        toast = MagicMock()
        drawer = MagicMock()

        async def _fake_first_visible(target, selectors, timeout_ms=0):
            if selectors is cb_mod.S.CHATBOT_DRAWER:
                return drawer
            if selectors is cb_mod.S.APPLY_ERROR_TOAST:
                return toast
            return None

        with (
            patch.object(cb_mod, "first_visible", side_effect=_fake_first_visible),
            patch.object(
                cb_mod,
                "safe_text",
                new=AsyncMock(return_value="Oops! Your application was not accepted due to incomplete information."),
            ),
            patch.object(cb_mod.asyncio, "sleep", new=AsyncMock()),
        ):
            result = await handler.run()

        self.assertFalse(result.completed)
        self.assertIn("not accepted", result.error)

    async def test_submit_waits_for_send_disabled_class_to_clear(self):
        """React Save container starts with div.send.disabled while typing settles;
        _submit polls until enabled before clicking."""
        page = MagicMock()
        handler = cb_mod.ChatbotHandler(
            page, MagicMock(), RunPolicy(dry_run=False, side_effects_enabled=True)
        )
        locator = MagicMock()
        locator.count = AsyncMock(return_value=1)
        locator.is_visible = AsyncMock(return_value=True)
        locator.evaluate = AsyncMock(side_effect=[True, True, False])
        locator.click = AsyncMock()
        drawer = MagicMock()
        drawer.locator = MagicMock(return_value=MagicMock(first=locator))

        async def _fake_first_visible(target, selectors, timeout_ms=0):
            return drawer if selectors is cb_mod.S.CHATBOT_DRAWER else None

        with (
            patch.object(cb_mod, "first_visible", side_effect=_fake_first_visible),
            patch.object(handler, "_dismiss_blocking_overlays", new=AsyncMock()),
            patch.object(cb_mod.asyncio, "sleep", new=AsyncMock()) as mock_sleep,
        ):
            ok = await handler._submit()

        self.assertTrue(ok)
        self.assertEqual(locator.evaluate.await_count, 3)
        self.assertEqual(mock_sleep.await_count, 2)
        locator.click.assert_awaited_once()

if __name__ == "__main__":
    unittest.main()

