import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from naukri_agent.browser.manager import BrowserManager
from naukri_agent.config import BrowserConfig
from naukri_agent.platforms.cutshort import CutshortPlatform
from naukri_agent.platforms.wellfound import WellfoundPlatform


class TestPlatformSessionAuth(unittest.IsolatedAsyncioTestCase):
    async def test_wellfound_is_authenticated_rejects_guest_page_with_candidate_marketing_link(self):
        plat = object.__new__(WellfoundPlatform)
        page = MagicMock()
        page.url = "https://wellfound.com/jobs"

        def _locator(sel: str):
            loc = MagicMock()
            first = MagicMock()
            # Public /jobs shows Log In + Sign up AND public /candidates/overview link matching a[href*='/candidate']
            visible = sel in {
                "a[href*='/login']",
                "a:has-text('Log In')",
                "button:has-text('Sign up')",
                "a[href*='/candidate']",
            }
            first.is_visible = AsyncMock(return_value=visible)
            loc.first = first
            return loc

        page.locator = MagicMock(side_effect=_locator)
        ctx = MagicMock()
        ctx.pages = [page]
        ctx.cookies = AsyncMock(
            return_value=[{"name": "ajs_user_id", "domain": ".wellfound.com", "value": "anon", "expires": -1}]
        )
        page.context = ctx
        plat.page = page

        self.assertFalse(await plat._is_authenticated())

    async def test_cutshort_ensure_logged_in_fails_fast_when_headless(self):
        plat = object.__new__(CutshortPlatform)
        plat.config = SimpleNamespace(browser=BrowserConfig(headless=True))
        page = MagicMock()
        page.url = "https://cutshort.io/?redirect_url=%2Fprofile%2Frecommended-jobs"
        page.goto = AsyncMock()
        loc = MagicMock()
        loc.first = MagicMock()
        loc.first.is_visible = AsyncMock(return_value=True)
        loc.count = AsyncMock(return_value=1)
        page.locator = MagicMock(return_value=loc)
        plat.page = page

        self.assertFalse(await plat.ensure_logged_in())

    async def test_invalidate_session_domains_preserves_other_platforms(self):
        repo = MagicMock()
        repo.load_session = AsyncMock(
            return_value={
                "cookies": [
                    {"name": "nauk_at", "domain": ".naukri.com", "value": "x"},
                    {"name": "sessionid", "domain": "www.instahyre.com", "value": "y"},
                    {"name": "cutshort_authentication", "domain": "cutshort.io", "value": "z"},
                ],
                "origins": [
                    {"origin": "https://www.naukri.com", "localStorage": []},
                    {"origin": "https://cutshort.io", "localStorage": []},
                ],
            }
        )
        repo.save_session = AsyncMock()
        repo.clear_session = AsyncMock()

        mgr = BrowserManager(BrowserConfig(), repo, session_key="naukri:session:primary")
        mgr._context = MagicMock()
        mgr._context.clear_cookies = AsyncMock()

        await mgr.invalidate_session(domains=("naukri.com",))

        repo.clear_session.assert_not_called()
        repo.save_session.assert_awaited_once()
        _, saved_state = repo.save_session.call_args.args
        saved_domains = [c["domain"] for c in saved_state["cookies"]]
        self.assertEqual(saved_domains, ["www.instahyre.com", "cutshort.io"])
        self.assertEqual([o["origin"] for o in saved_state["origins"]], ["https://cutshort.io"])

    def test_linkedin_clean_question_text_and_stub_quarantine(self):
        from naukri_agent.core.answers import AnswerEngine
        from naukri_agent.core.models import ScreeningQuestion
        from naukri_agent.platforms.linkedin import LinkedInPlatform

        cases = [
            (
                "* Select an option Yes No Are you willing to work in shifts (Including Night Shifts) ?",
                "Are you willing to work in shifts (Including Night Shifts) ?",
            ),
            (
                "* Select an option Less than 15 Days 15 Days 30 Days 45 Days 60 Days 90 Days What is your current salary?",
                "What is your current salary?",
            ),
            (
                "If 'Yes' then please mention the date :* What is your notice period?",
                "What is your notice period?",
            ),
            (
                "(If yes please provide specify)* Have you passed through any ailment. If yes Please specify :* Do you have a Valid Indian Passport ?",
                "Do you have a Valid Indian Passport ?",
            ),
            (
                "Have you Worked with exlservice.com before : * This field is required Have you ever been convicted for any criminal offence ?",
                "Have you ever been convicted for any criminal offence ?",
            ),
        ]
        for raw, expected in cases:
            self.assertEqual(LinkedInPlatform._clean_question_text(raw), expected)

        plat = object.__new__(LinkedInPlatform)
        plat.answers = AnswerEngine([], profile_answers={"current ctc": "4"})
        plat._screening_review = []
        self.assertIsNone(plat._resolve_screening(ScreeningQuestion("Yes – AWS", "radio", [])))
        self.assertEqual(plat._screening_review, [])

    async def test_clean_identity_omits_spoofed_ua_headers_and_stealth(self):
        from unittest.mock import patch

        ctx = MagicMock(
            add_init_script=AsyncMock(),
            route=AsyncMock(),
        )
        fake_browser = MagicMock(new_context=AsyncMock(return_value=ctx))
        fake_chromium = MagicMock(launch=AsyncMock(return_value=fake_browser))
        fake_pw = MagicMock(chromium=fake_chromium)
        fake_cm = MagicMock(start=AsyncMock(return_value=fake_pw))

        bm = BrowserManager(BrowserConfig(headless=False, block_resources=["image"]), clean_identity=True)
        with patch("naukri_agent.browser.manager.async_playwright", return_value=fake_cm):
            await bm.start()

        ctx_kwargs = fake_browser.new_context.await_args.kwargs
        self.assertNotIn("user_agent", ctx_kwargs)
        self.assertNotIn("extra_http_headers", ctx_kwargs)
        ctx.add_init_script.assert_not_awaited()
        ctx.route.assert_not_awaited()
        launch_kwargs = fake_chromium.launch.await_args.kwargs
        self.assertEqual(launch_kwargs["ignore_default_args"], ["--enable-automation"])
        self.assertNotIn("--disable-gpu", launch_kwargs["args"])
        self.assertNotIn("--no-sandbox", launch_kwargs["args"])

    def test_merge_storage_states_preserves_other_platform_cookies(self):
        from naukri_agent.browser.manager import merge_storage_states

        existing = {
            "cookies": [
                {"domain": ".naukri.com", "name": "nauk_at", "path": "/", "value": "old_nauk"},
                {"domain": "www.instahyre.com", "name": "sessionid", "path": "/", "value": "ih123"},
            ],
            "origins": [{"origin": "https://www.naukri.com", "localStorage": [{"name": "a", "value": "1"}]}],
        }
        incoming = {
            "cookies": [
                {"domain": "cutshort.io", "name": "cutshort_authentication", "path": "/", "value": "cs999"},
            ],
            "origins": [{"origin": "https://cutshort.io", "localStorage": [{"name": "token", "value": "t"}]}],
        }
        merged = merge_storage_states(existing, incoming)
        by_name = {c["name"]: c["value"] for c in merged["cookies"]}
        self.assertEqual(by_name["nauk_at"], "old_nauk")
        self.assertEqual(by_name["sessionid"], "ih123")
        self.assertEqual(by_name["cutshort_authentication"], "cs999")
        self.assertEqual({o["origin"] for o in merged["origins"]}, {"https://www.naukri.com", "https://cutshort.io"})

    def test_cli_login_has_no_shadowed_runpolicy_closure(self):
        from naukri_agent import cli

        names_in_main_closure = []
        for const in cli.login.__code__.co_consts:
            if getattr(const, "co_name", "") == "_main":
                names_in_main_closure.extend(const.co_cellvars)
        self.assertNotIn("RunPolicy", names_in_main_closure)

    async def test_linkedin_signed_out_feed_raises_platform_walled_and_orchestrator_propagates(self):
        from unittest.mock import patch
        from naukri_agent.core.models import ApplicationStatus, Job
        from naukri_agent.core.orchestrator import Orchestrator
        from naukri_agent.core.run_policy import RunPolicy
        from naukri_agent.platforms.base import PlatformWalledError
        from naukri_agent.platforms import linkedin

        plat = object.__new__(linkedin.LinkedInPlatform)
        plat.platform_name_val = "linkedin"
        plat.policy = RunPolicy(dry_run=False, side_effects_enabled=True)
        plat._metrics = None
        plat._submission_attempts = set()
        plat._screening_review = []
        plat.artifacts = MagicMock(capture_failure=AsyncMock(return_value="/tmp/li.png"))
        plat.page = MagicMock(url="https://www.linkedin.com/jobs/view/4499942234/", goto=AsyncMock())

        job = Job("linkedin-4499942234", "Node.js Engineer", "Acme", "https://www.linkedin.com/jobs/view/4499942234/")

        # Case 1: /feed/ is genuinely signed out -> raises PlatformWalledError immediately on 1st job
        with (
            patch.object(linkedin, "first_visible", new=AsyncMock(side_effect=[None, MagicMock()])),
            patch.object(linkedin, "safe_text", new=AsyncMock(return_value="")),
            patch.object(linkedin, "linkedin_signed_in", new=AsyncMock(return_value=False)),
        ):
            with self.assertRaises(PlatformWalledError):
                await plat.apply_to_job(job, "Full Stack")

        # Case 2: transient guest view while /feed/ is still signed in -> reloads target listing and succeeds
        with (
            patch.object(linkedin, "first_visible", new=AsyncMock(side_effect=[None, MagicMock(), MagicMock()])),
            patch.object(linkedin, "safe_text", new=AsyncMock(side_effect=["", "Node.js backend role", ""])),
            patch.object(linkedin, "linkedin_signed_in", new=AsyncMock(return_value=True)),
            patch.object(linkedin, "human_pause", new=AsyncMock()),
            patch.object(plat, "_fit_check", new=AsyncMock(return_value=MagicMock(status=ApplicationStatus.SKIPPED)), create=True),
        ):
            # After reload recovers description cleanly, ensure it doesn't raise PlatformWalledError
            plat.apply_dry = False
            plat.pre_check = None
            plat.answers = MagicMock()
            # Stop right after top_meta/fit check via pre_submit_check returning SKIPPED
            from naukri_agent.core.models import FilterDecision, SkipReason
            out = await plat.apply_to_job(
                job,
                "Full Stack",
                pre_submit_check=lambda _j: FilterDecision(False, SkipReason.FILTER_DESCRIPTION, "ok"),
            )
            self.assertEqual(out.status, ApplicationStatus.SKIPPED)
            self.assertEqual(plat._signed_out_streak, 0)

        # Case 3: Orchestrator._process_job propagates PlatformWalledError (never swallows as FAILED)
        orch = Orchestrator.__new__(Orchestrator)
        orch.stats = MagicMock()
        orch.repo = MagicMock()
        failing_plat = MagicMock(
            platform_name="linkedin",
            apply_to_job=AsyncMock(side_effect=PlatformWalledError("lost auth")),
        )
        filters = MagicMock(evaluate_card=MagicMock(return_value=MagicMock(passed=True)))
        prof = MagicMock(name="Full Stack / Web Developer")
        with self.assertRaises(PlatformWalledError):
            await orch._process_job(job, prof, filters, failing_plat, plat.page, MagicMock())
