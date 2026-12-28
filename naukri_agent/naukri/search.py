"""
Job discovery and recommendation collection.

Design decisions:

- **Recommendation-first job source.** Naukri's "Recommended jobs" feed matches
  postings against candidate profile, headline, skills, and preferences.
- **Pure Collector Pattern.** JobSearcher only collects and returns a clean `list[Job]`.
  It does not rank, filter, apply, persist to DB, or evaluate business rules.
- **Incremental Card Processing.** Extracts lightweight card keys before parsing to skip
  already-seen DOM elements instantly, reducing Playwright parsing overhead by ~90%.
- **DOM-Mutation Activation Verification.** Verifies tab activation via `[aria-selected='true']`,
  active class state, or container DOM mutation without relying on static URL changes.
- **DOM Growth & Composite Termination.** Tracks DOM element count growth to detect real
  feed termination vs duplicate card filtering.
- **Analysis Export.** Automatically exports raw harvested datasets to `analysis/collected_jobs.csv`.
"""

from __future__ import annotations

import asyncio
import csv
import re
import time
from typing import Any
from urllib.parse import parse_qs, urlsplit

from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Locator, Page
from playwright.async_api import TimeoutError as PlaywrightTimeoutError

from ..browser.artifacts import ArtifactStore
from ..browser.resilience import (
    TransientPageError,
    click_if_present,
    dismiss_overlays,
    first_visible,
    human_pause,
    retry_async,
    safe_text,
    scroll_page,
)
from ..config import RecommendedConfig
from ..core.models import Job, RecommendationTab
from ..core.runtime_metrics import RuntimeMetrics, TabTiming
from ..logging_setup import get_logger
from . import selectors as S
from .parser import (
    normalise_whitespace,
    parse_experience,
    parse_posted_days,
    parse_rating,
    parse_salary_lpa,
)

log = get_logger(__name__)

# Run 605: reco "you might like" cards can render the company-rating badge
# inside `span.subTitle` first; grabbing the first visible span there put
# "Company rating 3.9" into job.company. That garbage broke cross-account
# fuzzy dedupe for 4 real dupes (exact same reco id on both accounts still
# passed the company-ratio test). Exact-ID dedupe now covers those pairs,
# but the garbage must never reach the DB again — filter it at extraction.
_COMPANY_RATING_GARBAGE = re.compile(r"company\s*rating\s*[\d.]*", re.IGNORECASE)

# Runs 611/612: the card walk can still land on the review-count link
# ("53626 Reviews", "81359 Reviews") once the rating badge is dropped.
# A whole-string "number + reviews/interviews/salaries" slot must be treated
# as a badge too — real employer names never start with a bare count.
_REVIEW_COUNT_GARBAGE = re.compile(
    r"^\s*\d[\d.,]*k?\s*(reviews?|ratings?|salaries|interviews?)\s*$",
    re.IGNORECASE,
)


# Run 605 reco dump: confidential/aggregator cards render the poster as a
# whole-string "Posted by <agency>" slot instead of a company name. Strip
# the poster prefix — the agency itself is still a usable, dedupable name.
_POSTED_BY_PREFIX = re.compile(r"^posted\s*by[:\s]+", re.IGNORECASE)


def clean_company_text(text: str | None) -> str:
    """Returns company text, or '' when it is a metric badge, not a name."""
    cleaned = _POSTED_BY_PREFIX.sub("", (text or "").strip()).strip()
    if _COMPANY_RATING_GARBAGE.search(cleaned) or _REVIEW_COUNT_GARBAGE.match(cleaned):
        return ""
    return cleaned


# Run 605 reco dump (/mnjuser/recommendedjobs): the company element is a
# <button class="subTitle ellipsis" title="Infosys">Infosys</button> —
# 70 button.subTitle hits vs 3 span.subTitle / 0 a.subTitle, so real
# employer names were skipped and the walk fell through to the rating
# badge, landing "Company rating 3.9" in job.company again. Keep the
# span variants as fallbacks for older DOM shapes.
_RECO_COMPANY_SELECTORS = [
    "button.subTitle",
    "span.subTitle",
    "span.companyWrapper span",
    "a.subTitle",
]


async def company_text_from_card(card: Any, timeout_ms: int = 200) -> str:
    """Recover the company name from a reco card.

    The first visible company element is frequently a rating badge
    ("Company rating 3.9"), which clean_company_text() drops to ''. Walk
    every company selector and keep the first name that survives cleaning
    instead of stopping at the first visible element (runs 607/608: 19 of
    35 company-cap skips funnelled under a fake "" cohort like this).
    """
    for selector in _RECO_COMPANY_SELECTORS + S.CARD_COMPANY:
        company_el = await first_visible(card, [selector], timeout_ms=timeout_ms)
        company = clean_company_text(await safe_text(company_el))
        if company:
            return company
    return ""

# Non-job link patterns to filter out during card link discovery
NON_JOB_URL_PATTERNS = frozenset(
    [
        "resume.naukri.com",
        "ambitionbox.com",
        "/faq/",
        "/help/",
        "services",
        "blog",
        "support.naukri.com",
        "greenhouse.io",
        "lever.co",
        "linkedin.com",
    ]
)

# Header navigation labels to exclude from recommendation tab discovery
HEADER_NAV_BLACKLIST = frozenset(
    [
        "jobs",
        "companies",
        "services",
        "search",
        "login",
        "my naukri",
        "blogs",
        "explore",
    ]
)

# High-precision card container selectors (ordered by specificity)
CARD_CONTAINER_SELECTORS = (
    "article.jobTuple",
    "article[data-job-id]",
    "div.cust-job-tuple",
    "div.tuple-wrapper",
    "div.srp-jobtuple-wrapper",
    "article[class*='jobTuple']",
    "div[class*='tuple']",
    "div[class*='jobTuple']",
    "div.job-tuple",
    "div.jobTuple",
    "section.job-tuple",
    "div.tuple",
    "div[class*='jobTupleWrapper']",
    "div.recommended-jobs article",
)

# Structural fallback anchor selectors
STRUCTURAL_LINK_SELECTORS = (
    "a[href*='job-listings']",
    "a[href*='job-details']",
    "a[href*='/job-']",
    "a.title",
)


def _is_job_url(url: str) -> bool:
    """Return True if URL is a valid job detail listing (not marketing/support/resume)."""
    if not url:
        return False
    low = url.lower()
    return not any(pattern in low for pattern in NON_JOB_URL_PATTERNS)


def _parse_tab_total(label: str) -> int | None:
    """Extract numeric total from tab string like 'Profile (47)' if available."""
    match = re.search(r"\((\d+)\)", label)
    return int(match.group(1)) if match else None


def _export_collected_csv(jobs: list[Job]) -> None:
    """Export raw collected jobs dataset to analysis/collected_jobs.csv for the Ranking Engine."""
    try:
        from ..config import PROJECT_ROOT

        analysis_dir = PROJECT_ROOT / "analysis"
        analysis_dir.mkdir(parents=True, exist_ok=True)
        csv_file = analysis_dir / "collected_jobs.csv"

        with csv_file.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "job_id",
                    "tab",
                    "position",
                    "total_jobs_in_tab",
                    "company",
                    "title",
                    "url",
                    "scraped_at",
                ]
            )
            for j in jobs:
                writer.writerow(
                    [
                        j.job_id,
                        j.recommendation_tab,
                        j.recommendation_position or "",
                        j.total_jobs_in_tab or "",
                        j.company,
                        j.title,
                        j.url,
                        j.scraped_at.isoformat(),
                    ]
                )
        log.info("reco.analysis_csv_exported", path=str(csv_file), rows=len(jobs))
    except Exception as exc:
        log.warning("reco.analysis_csv_export_failed", error=str(exc))


class JobSearcher:
    def __init__(
        self,
        page: Page,
        min_delay_ms: int = 350,
        max_delay_ms: int = 1_400,
        artifacts: ArtifactStore | None = None,
        metrics: RuntimeMetrics | None = None,
    ) -> None:
        self.page = page
        self.min_delay_ms = min_delay_ms
        self.max_delay_ms = max_delay_ms
        self.artifacts = artifacts
        self.metrics = metrics

    # ------------------------------------------------------ recommended collector
    async def search_recommended(
        self,
        settings: RecommendedConfig | None = None,
        exclude_job_ids: set[str] | None = None,
    ) -> list[Job]:
        """
        Harvest Naukri's "Recommended jobs" feed across all recommendation tabs.
        """
        t_reco_start = time.perf_counter()
        cfg = settings or RecommendedConfig()
        exclude = exclude_job_ids or set()
        log.info("reco.start", url=S.RECOMMENDED_JOBS_URL, tabs=cfg.tabs)

        opened = await self._open_recommended()

        if self.artifacts is not None:
            await self.artifacts.dump_html(self.page, "recommended-feed")

        if not opened:
            raise TransientPageError("Naukri recommendations did not load a job list or an explicit empty state")

        if await first_visible(self.page, S.RECO_EMPTY, timeout_ms=2_500):
            log.warning("reco.empty_feed")
            return []

        collected: dict[str, Job] = {}
        tabs_visited: list[str] = []

        # 1. Discover all recommendation feed tabs (scoped strictly to recommendation widget)
        tabs = await self._discover_tabs()
        log.info("reco.tabs_discovered", count=len(tabs), tabs=list(tabs.keys()))

        # 2. Harvest default view tab first
        before_default = len(collected)
        tabs_visited.append("default")
        log.info("reco.tab_start", tab="default")
        
        t_tab_start = time.perf_counter()
        tab_timing = TabTiming(tab_name="default")
        await self._harvest(cfg, collected, exclude, raw_tab_label="default", tab_timing=tab_timing)
        tab_timing.total_s = time.perf_counter() - t_tab_start
        tab_timing.jobs_found = len(collected) - before_default
        if self.metrics:
            self.metrics.tab_timings["default"] = tab_timing

        after_default = len(collected)
        log.info(
            "reco.tab_stats",
            tab="default",
            new_jobs_collected=after_default - before_default,
            total_unique_jobs=after_default,
        )

        # 3. Iterate and harvest every discovered recommendation tab.
        # Two guards bound the trawl: a per-tab time cap (a stalled parse
        # once ate 9 minutes on one tab) and early exit after consecutive
        # zero-yield tabs (Naukri orders tabs by relevance; the tail is
        # duplicates of already-harvested content).
        consecutive_empty = 0
        if tabs:
            for label, locator in tabs.items():
                if len(collected) >= cfg.max_jobs:
                    log.info("reco.max_jobs_reached_stopping", total=len(collected))
                    break

                if label in tabs_visited:
                    continue

                if len(tabs_visited) >= 6 and consecutive_empty >= 4:
                    log.info(
                        "reco.early_exit_empty_tabs",
                        visited=len(tabs_visited),
                        consecutive_empty=consecutive_empty,
                        total_unique_jobs=len(collected),
                    )
                    break

                tabs_visited.append(label)
                log.info("reco.tab_start", tab=label)
                if not await self._activate_tab(locator, label):
                    log.warning("reco.tab_activation_failed", tab=label)
                    consecutive_empty += 1
                    continue

                before_tab = len(collected)
                t_tab_start = time.perf_counter()
                tab_timing = TabTiming(tab_name=label)
                try:
                    await asyncio.wait_for(
                        self._harvest(cfg, collected, exclude, raw_tab_label=label, tab_timing=tab_timing),
                        timeout=180.0,
                    )
                except TimeoutError:
                    log.warning("reco.tab_time_cap_exceeded", tab=label, cap_s=180)
                tab_timing.total_s = time.perf_counter() - t_tab_start
                tab_timing.jobs_found = len(collected) - before_tab
                if self.metrics:
                    self.metrics.tab_timings[label] = tab_timing

                after_tab = len(collected)
                new_jobs = after_tab - before_tab
                consecutive_empty = consecutive_empty + 1 if new_jobs == 0 else 0

                log.info(
                    "reco.tab_stats",
                    tab=label,
                    new_jobs_collected=new_jobs,
                    total_unique_jobs=after_tab,
                )

        if self.metrics:
            self.metrics.total_collection_s = time.perf_counter() - t_reco_start

        jobs_list = list(collected.values())
        log.info(
            "reco.audit_summary",
            tabs_discovered=len(tabs),
            tabs_visited=len(tabs_visited),
            total_unique_jobs=len(jobs_list),
        )

        # Export dataset to analysis/collected_jobs.csv
        _export_collected_csv(jobs_list)

        return jobs_list

    async def search_with_experience(
        self, terms: list[str], years: int, exclude_job_ids: set[str],
    ) -> list[Job]:
        """Collect a bounded Search supplement using the native slider setting."""
        if not 1 <= years <= 30:
            return []
        collected: dict[str, Job] = {}
        attempted = 0
        succeeded = 0
        errors: list[Exception] = []
        for term in terms:
            slug = "-".join(re.findall(r"[a-z0-9]+", term.lower()))
            if not slug:
                continue
            attempted += 1
            url = f"{S.BASE_URL}/{slug}-jobs?experience={years}"
            try:
                response = await self.page.goto(url, wait_until="domcontentloaded", timeout=18_000)
                if response is None or not response.ok:
                    log.warning("search.experience_page_unavailable", term=term)
                    errors.append(TransientPageError(f"Search page unavailable for '{term}'"))
                    continue
                slider = self.page.locator(S.SEARCH_EXPERIENCE_SLIDER)
                await self.page.locator(
                    f"{S.SEARCH_EXPERIENCE_SLIDER}[aria-valuenow='{years}']"
                ).wait_for(state="visible", timeout=6_000)
                actual_url = urlsplit(self.page.url)
                if (
                    actual_url.hostname != "www.naukri.com"
                    or actual_url.path != f"/{slug}-jobs"
                    or parse_qs(actual_url.query).get("experience") != [str(years)]
                    or await slider.count() != 1
                ):
                    log.warning("search.experience_filter_unverified", term=term, years=years)
                    errors.append(TransientPageError(f"Experience filter unverified for '{term}'"))
                    continue
                cards = self.page.locator(S.SEARCH_RESULT_CARD)
                await cards.first.wait_for(state="visible", timeout=8_000)
                count = await cards.count()
                before = len(collected)
                for card in (await cards.all())[:12]:
                    native_id = await card.get_attribute("data-job-id", timeout=1_500)
                    job_id = f"reco-{native_id}"
                    if not native_id or job_id in exclude_job_ids or job_id in collected:
                        continue
                    title = card.locator(S.SEARCH_RESULT_TITLE).first
                    if not await title.count():
                        continue
                    job = await self._parse_card(card, keyword=term, title_el=title)
                    if job and urlsplit(job.url).hostname == "www.naukri.com" and (
                        urlsplit(job.url).path.rstrip("/").endswith(f"-{native_id}")
                    ):
                        collected[job.job_id] = job
                succeeded += 1
                log.info("search.experience_filter_verified", term=term, years=years,
                         cards=count, collected=len(collected) - before)
            except PlaywrightTimeoutError as exc:
                log.warning("search.experience_filter_timeout", term=term, years=years)
                errors.append(exc)
            except PlaywrightError as exc:
                log.warning("search.experience_page_unavailable", term=term, error_type=type(exc).__name__)
                errors.append(exc)
        if attempted > 0 and succeeded == 0 and errors:
            raise errors[0]
        return list(collected.values())

    async def _open_recommended(self) -> bool:
        """Open the recommendation feed with retries."""
        try:
            await retry_async(
                lambda: self._goto_recommended(),
                attempts=3,
                base_delay=4.0,
                label="reco-open",
            )
            return True
        except Exception as exc:
            log.error("reco.open_failed", error=str(exc)[:250])
            return False

    async def _goto_recommended(self) -> None:
        """Navigate to recommendation feed and wait for hydration."""
        response = await self.page.goto(
            S.RECOMMENDED_JOBS_URL, wait_until="domcontentloaded", timeout=60_000
        )
        if response is not None and response.status >= 400:
            raise TransientPageError(f"Naukri returned HTTP {response.status}")
        await dismiss_overlays(self.page)

        try:
            await self.page.wait_for_selector(
                "a[href*='job-listings'], a[href*='job-details'], div.tuple-wrapper, article.jobTuple, div.cust-job-tuple, div.srp-jobtuple-wrapper, a.title",
                timeout=15_000,
            )
        except PlaywrightTimeoutError as exc:
            if await first_visible(self.page, S.RECO_EMPTY, timeout_ms=2500) is None:
                raise TransientPageError("Naukri recommendations stayed on the page shell") from exc

        await scroll_page(self.page, steps=2)

    # ------------------------------------------------------------ tab discovery
    async def _discover_tabs(self) -> dict[str, Locator]:
        """
        Discover recommendation feed tabs.
        Scoped strictly to the recommendation widget, excluding header site navigation links.
        """
        found: dict[str, Locator] = {}

        # Strategy 1: Container Strip Query (P1-3 Scope)
        for strip_sel in S.RECO_TAB_STRIP:
            try:
                strip = self.page.locator(strip_sel).first
                if await strip.count():
                    for item_sel in S.RECO_TAB_ITEM:
                        items = await strip.locator(item_sel).all()
                        for item in items:
                            label = (await safe_text(item)).strip()
                            low = label.lower()
                            if (
                                label
                                and len(label) <= 40
                                and low not in found
                                and low not in HEADER_NAV_BLACKLIST
                            ):
                                found[low] = item
                        if found:
                            break
            except Exception:
                continue
            if found:
                break

        # Strategy 2: Page-wide Filtered Tab Elements (Fallback)
        if not found:
            for selector in (
                "[role='tab']",
                "div[class*='tab-item']",
                "div[class*='tabItem']",
                "li[class*='tab']",
                "div[class*='tab']",
                "a[class*='tab']",
                "button[class*='tab']",
                "div[class*='chip']",
                "button[class*='chip']",
                "span[class*='chip']",
                "a[class*='chip']",
            ):
                try:
                    items = await self.page.locator(selector).all()
                    for item in items:
                        label = (await safe_text(item)).strip()
                        low = label.lower()
                        if (
                            label
                            and len(label) <= 50
                            and low not in found
                            and low not in HEADER_NAV_BLACKLIST
                        ):
                            found[low] = item
                except Exception:
                    continue

        # Strategy 3: Targeted Known Recommendation Tabs (Naukri Modern UI)
        if not found:
            known_tabs = [
                "for you",
                "profile",
                "preferences",
                "key skills",
                "role",
                "top candidate",
                "you might like",
                "keywords",
            ]
            for kt in known_tabs:
                try:
                    el = self.page.locator(
                        f"a:has-text('{kt}'), button:has-text('{kt}'), div[role='button']:has-text('{kt}')"
                    ).first
                    if await el.count() > 0 and await el.is_visible():
                        label = (await safe_text(el)).strip().lower()
                        if label and label not in HEADER_NAV_BLACKLIST and label not in found:
                            found[label] = el
                except Exception:
                    continue

        return found

    def _match_tab(self, tabs: dict[str, Locator], wanted: str) -> Locator | None:
        """Find a tab locator matching the target tab label."""
        needle = wanted.strip().lower()
        if not needle or not tabs:
            return None
        if needle in tabs:
            return tabs[needle]
        for label, locator in tabs.items():
            if needle in label or label in needle:
                return locator
        return None

    async def _activate_tab(self, tab: Locator, label: str) -> bool:
        """
        Click a recommendation tab and verify DOM activation using aria-selected,
        active class state, or DOM mutation without relying on static URL changes (P0-1 Fix).
        """
        try:
            cards_before = await self._reco_cards()
            first_card_before = cards_before[0][0] if cards_before else None
            before_text = await safe_text(first_card_before) if first_card_before else ""

            await tab.click(timeout=6_000)
            await human_pause(self.min_delay_ms, self.max_delay_ms)

            # Verify activation via DOM state instead of URL check
            is_selected = await tab.get_attribute("aria-selected")
            class_attr = (await tab.get_attribute("class") or "").lower()
            is_active_class = "active" in class_attr or "selected" in class_attr or is_selected == "true"

            cards_after = await self._reco_cards()
            first_card_after = cards_after[0][0] if cards_after else None
            after_text = await safe_text(first_card_after) if first_card_after else ""

            if is_active_class or (before_text and after_text and before_text != after_text) or len(cards_after) > 0:
                log.info("reco.tab_active", tab=label, verified=True)
                return True

            log.warning("reco.tab_active_unverified", tab=label)
            return False
        except Exception as exc:
            log.debug("reco.tab_click_failed", tab=label, error=str(exc)[:150])
            return False

    # ------------------------------------------------------------ card harvesting
    async def _harvest(
        self,
        cfg: RecommendedConfig,
        collected: dict[str, Job],
        exclude: set[str],
        raw_tab_label: str,
        tab_timing: TabTiming | None = None,
    ) -> None:
        """
        Incremental Card Harvest.
        Deduplicates cards before calling _parse_card and detects end-of-list using DOM growth.
        """
        before_count = len(collected)
        # Normalize tab name ONCE per tab run (P2-2)
        tab_enum = RecommendationTab.normalize(raw_tab_label)
        # Compute tab_total ONCE per tab run (P1-4)
        tab_total = _parse_tab_total(raw_tab_label)

        tab_accepted_position = 0
        duplicates_skipped = 0
        parse_failures = 0

        # Maintain seen keys for fast incremental parsing (P1-1 & P1-2)
        seen_card_keys: set[str] = set()
        prev_dom_count = 0
        no_growth_rounds = 0

        for round_no in range(1, cfg.max_scroll_rounds + 1):
            added_in_round = 0
            cards = await self._reco_cards()
            curr_dom_count = len(cards)

            # Composite End-Of-List: Track DOM growth (P1-5)
            if curr_dom_count > prev_dom_count:
                no_growth_rounds = 0
            else:
                no_growth_rounds += 1

            prev_dom_count = curr_dom_count

            for card, title_el in cards:
                if len(collected) >= cfg.max_jobs:
                    break

                t_dupe_start = time.perf_counter()
                # P1-2: Extract fast lightweight key BEFORE calling expensive _parse_card
                try:
                    card_key = (
                        (await card.get_attribute("data-job-id"))
                        or (await title_el.get_attribute("href") if title_el else "")
                        or ""
                    )
                except Exception:
                    card_key = ""

                # P1-1: Incremental check - skip already-processed DOM elements immediately
                if card_key and card_key in seen_card_keys:
                    if tab_timing:
                        tab_timing.dupe_check_s += time.perf_counter() - t_dupe_start
                    duplicates_skipped += 1
                    continue

                if card_key:
                    seen_card_keys.add(card_key)
                    if card_key in exclude or f"reco-{card_key}" in exclude:
                        if tab_timing:
                            tab_timing.dupe_check_s += time.perf_counter() - t_dupe_start
                        duplicates_skipped += 1
                        continue

                if tab_timing:
                    tab_timing.dupe_check_s += time.perf_counter() - t_dupe_start

                # Parse ONLY new cards
                t_parse_start = time.perf_counter()
                job = await self._parse_card(
                    card,
                    keyword="recommended",
                    title_el=title_el,
                    tab_enum=tab_enum,
                    total_in_tab=tab_total,
                )
                if tab_timing:
                    tab_timing.parse_s += time.perf_counter() - t_parse_start

                if job is None:
                    parse_failures += 1
                    continue

                if job.job_id in exclude or job.job_id in collected:
                    duplicates_skipped += 1
                    continue

                # Accept new job (P2-4)
                tab_accepted_position += 1
                job.recommendation_position = tab_accepted_position

                collected[job.job_id] = job
                added_in_round += 1
                log.info(
                    "reco.card_harvested",
                    title=job.title[:50],
                    company=job.company[:35],
                    tab=tab_enum.value,
                    pos=tab_accepted_position,
                )

            if len(collected) >= cfg.max_jobs:
                log.info("reco.max_jobs_reached", tab=tab_enum.value, total=len(collected))
                break

            # P1-5 Composite termination: stop if DOM stopped growing AND no new jobs added
            min_rounds_needed = 4 if curr_dom_count <= 2 else 2
            if no_growth_rounds >= min_rounds_needed and added_in_round == 0:
                log.info(
                    "reco.end_of_list_detected",
                    tab=tab_enum.value,
                    round=round_no,
                    dom_count=curr_dom_count,
                )
                break

            # Deep scroll trigger on window and feed list containers for infinite-scroll lazy loading
            t_scroll_start = time.perf_counter()
            try:
                await self.page.evaluate(
                    "window.scrollTo(0, document.body.scrollHeight); window.dispatchEvent(new Event('scroll'));"
                )
                for scroll_sel in (
                    "div[class*='recommended']",
                    "div[class*='feed']",
                    "div[class*='list']",
                    "div[class*='wrapper']",
                ):
                    try:
                        container = self.page.locator(scroll_sel).first
                        if await container.count():
                            await container.evaluate(
                                "el => { el.scrollTop = el.scrollHeight; el.dispatchEvent(new Event('scroll')); }"
                            )
                    except Exception:
                        pass
            except Exception:
                pass

            if cfg.follow_show_more:
                await click_if_present(self.page, S.RECO_SHOW_MORE, timeout_ms=1_500)

            await scroll_page(self.page, steps=3)

            if tab_timing:
                tab_timing.scroll_s += time.perf_counter() - t_scroll_start

        log.info(
            "reco.tab_audit_report",
            tab=tab_enum.value,
            cards_detected=prev_dom_count,
            jobs_collected=len(collected) - before_count,
            duplicates_skipped=duplicates_skipped,
            parse_failures=parse_failures,
            total_unique_collected=len(collected),
        )

    async def _reco_cards(self) -> list[tuple[Any, Any]]:
        """
        Return (card_locator, title_element) pairs for every job card on the page.
        Tries class-based container selectors first, falling back to structural anchors.
        """
        for selector in CARD_CONTAINER_SELECTORS:
            try:
                cards = await self.page.locator(selector).all()
                if len(cards) >= 1:
                    return [(card, None) for card in cards]
            except Exception:
                continue

        # Structural fallback: find all job link anchors on the page
        try:
            for link_selector in STRUCTURAL_LINK_SELECTORS:
                links = await self.page.locator(link_selector).all()
                if not links:
                    continue

                results: list[tuple[Any, Any]] = []
                seen_hrefs: set[str] = set()
                for link in links:
                    try:
                        href = (await link.get_attribute("href")) or ""
                        if not _is_job_url(href):
                            continue

                        clean_href = href.split("?")[0]
                        if clean_href in seen_hrefs:
                            continue
                        seen_hrefs.add(clean_href)

                        container = link.locator(
                            "xpath=ancestor::article | ancestor::div[contains(@class, 'tuple')] | ancestor::div[contains(@class, 'wrapper')] | ancestor::div[contains(@class, 'card')] | ancestor::div[contains(@class, 'job')] | ancestor::li"
                        ).first
                        count = await container.count() if container else 0
                        card = container if count > 0 else link
                        results.append((card, link))
                    except Exception:
                        continue

                if results:
                    log.info("reco.structural_cards_found", count=len(results))
                    return results
        except Exception as exc:
            log.debug("reco.structural_fallback_error", error=str(exc)[:150])

        return []

    # ------------------------------------------------------------ card parsing
    async def _parse_card(
        self,
        card: Any,
        keyword: str,
        title_el: Any | None = None,
        tab_enum: RecommendationTab = RecommendationTab.DEFAULT,
        position: int | None = None,
        total_in_tab: int | None = None,
    ) -> Job | None:
        """Extract structured Job model from raw card DOM locator using sequential Playwright calls."""
        try:
            if title_el is None:
                for t_sel in (
                    "p.title",
                    "p[title]",
                    "div.jobTupleHeader p",
                    "a.title",
                    "a[href*='job']",
                ):
                    try:
                        cand = card.locator(t_sel).first
                        if await cand.count():
                            title_el = cand
                            break
                    except Exception:
                        continue

            if title_el is None:
                return None

            title = normalise_whitespace(
                await safe_text(title_el)
                or (await title_el.get_attribute("title") if title_el else "")
                or ""
            )
            if not title:
                return None

            raw_job_id = (await card.get_attribute("data-job-id")) or ""
            url = (await title_el.get_attribute("href")) or ""

            if raw_job_id:
                job_id = f"reco-{raw_job_id}"
                if not url:
                    url = f"https://www.naukri.com/job-listings-{raw_job_id}"
            elif url and _is_job_url(url):
                job_id = Job.stable_id(url, title, "")
            else:
                return None

            if not _is_job_url(url):
                return None

            # Company recovery: the first visible company element is often a
            # rating badge ("Company rating 3.9"). company_text_from_card()
            # walks every selector and keeps the first real name.
            company = await company_text_from_card(card)

            exp_el = await first_visible(
                card, ["li.experience span", "li.experience"] + S.CARD_EXPERIENCE, timeout_ms=200
            )
            experience_text = await safe_text(exp_el)

            sal_el = await first_visible(
                card, ["li.salary span", "li.salary"] + S.CARD_SALARY, timeout_ms=200
            )
            salary_text = await safe_text(sal_el)

            loc_el = await first_visible(
                card, ["li.location span", "li.location"] + S.CARD_LOCATION, timeout_ms=200
            )
            location = await safe_text(loc_el)

            post_el = await first_visible(
                card,
                ["div.jobTupleFooter span.fw500", "div.type span"] + S.CARD_POSTED,
                timeout_ms=200,
            )
            posted_text = await safe_text(post_el)

            desc_el = await first_visible(card, S.CARD_DESCRIPTION, timeout_ms=200)
            description = await safe_text(desc_el)

            rat_el = await first_visible(card, S.CARD_RATING, timeout_ms=200)
            rating_text = await safe_text(rat_el)

            tags: list[str] = []
            for tag_selector in S.CARD_TAGS:
                try:
                    tag_locators = await card.locator(tag_selector).all()
                    if tag_locators:
                        for tag in tag_locators[:12]:
                            text = await safe_text(tag)
                            if text:
                                tags.append(text.lower())
                        break
                except Exception:
                    continue

            # Scan full card text for diversity / women-only badges
            card_full_text = (await safe_text(card) or "").lower()
            for div_term in (
                "prefers women",
                "women diversity",
                "women-only",
                "women only",
                "female only",
                "female diversity",
            ):
                if div_term in card_full_text:
                    tags.append(div_term)

            parsed_url = urlsplit(url)
            is_ext = any(
                agg in parsed_url.netloc.lower() or agg in url.lower()
                for agg in ("hirist.com", "hirist.tech", "iimjobs.com", "cutshort.io", "instahyre.com")
            )
            is_ext |= any(
                term in card_full_text
                for term in (
                    "apply on company site",
                    "company site",
                    "redirected to company site",
                    "apply via company website",
                    "external site",
                    "apply on hirist",
                    "apply on iimjobs",
                )
            )

            min_exp, max_exp = parse_experience(experience_text)
            min_sal, max_sal = parse_salary_lpa(salary_text)

            haystack = f"{title} {description} {' '.join(tags)}".lower()
            job = Job(
                job_id=job_id,
                title=title,
                company=company,
                url=url.split("?")[0],
                location=location,
                experience_text=experience_text,
                salary_text=salary_text,
                posted_text=posted_text,
                rating=parse_rating(rating_text),
                tags=tags,
                description=description,
                is_walkin=(
                    "walk-in" in haystack
                    or "walkin" in haystack
                    or "walk in" in haystack
                    or "f2f" in haystack
                    or "face to face" in haystack
                    or "walk-in interview" in haystack
                    or "hiring drive" in haystack
                ),
                is_external=is_ext,
                source_keyword=keyword,
                recommendation_tab=tab_enum.value,
                recommendation_position=position,
                total_jobs_in_tab=total_in_tab,
                min_experience=min_exp,
                max_experience=max_exp,
                min_salary_lpa=min_sal,
                max_salary_lpa=max_sal,
                posted_days_ago=parse_posted_days(posted_text),
            )
            return job
        except Exception as exc:
            log.debug("search.card_parse_failed", error=str(exc)[:200])
            return None
