"""
Persistence API.

Design decision: a thin repository object instead of an ORM. Every statement is
explicit, parameterised (`$1`, `$2` — asyncpg native, so SQL injection is not
possible) and tuned for the exact access pattern the agent needs. This keeps
cold-start cost near zero and makes the queries auditable.
"""

from __future__ import annotations

import asyncio
import json
import re
import socket
from datetime import UTC, datetime
from difflib import SequenceMatcher
from typing import Any

import asyncpg

from ..core.answers import ASSESSMENT_GATE_NOTE, is_assessment_instruction
from ..core.models import (
    ApplyOutcome,
    Job,
    RunStats,
    RunStatus,
)
from ..core.session_crypto import SessionCipher, SessionDecryptionError
from ..logging_setup import get_logger
from .pool import get_pool

log = get_logger(__name__)


# A needs_review job is re-opened once its questions are answered, but only
# while it still has budget. Past this many attempts the failure is structural
# (modal/field behaviour), so both the retry pass and the feed-level dedupe
# treat the job as decided. Keep the two SQL paths on one constant.
MAX_NEEDS_REVIEW_ATTEMPTS = 3


# One row per (run, job, platform). The scraped pass inserts, the outcome pass
# upserts, so a job appears exactly once no matter how many times it is seen.
#
# Decision precedence: once a real decision (applied / needs_review / failed /
# already_applied / external) is recorded, a later pass that merely re-sees
# the job (second profile, cross-platform dedupe, review-retry pass) must NOT
# overwrite it with a skip row — run 609 showed an applied-pass decision being
# clobbered to "cross-platform duplicate" with the applications row telling a
# different story. A later decision always supersedes (failed -> applied), and
# skip-detail refinement proceeds normally while no decision exists.
_AUDIT_DECISION_OUTCOMES_SQL = (
    "'applied', 'already_applied', 'external', 'needs_review', 'failed'"
)
_AUDIT_UPSERT_SQL = f"""
INSERT INTO run_audits
    (run_id, job_id, platform, title, company, outcome,
     filter_reason, detail, rank_score, location,
     experience_text, salary_text)
VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12)
ON CONFLICT (run_id, job_id, platform) DO UPDATE SET
    outcome      = CASE WHEN run_audits.outcome IN ({_AUDIT_DECISION_OUTCOMES_SQL})
                             AND EXCLUDED.outcome NOT IN ({_AUDIT_DECISION_OUTCOMES_SQL})
                        THEN run_audits.outcome
                        ELSE EXCLUDED.outcome END,
    filter_reason = CASE WHEN run_audits.outcome IN ({_AUDIT_DECISION_OUTCOMES_SQL})
                              AND EXCLUDED.outcome NOT IN ({_AUDIT_DECISION_OUTCOMES_SQL})
                         THEN run_audits.filter_reason
                         WHEN EXCLUDED.outcome = 'scraped'
                         THEN run_audits.filter_reason
                         ELSE EXCLUDED.filter_reason END,
    detail       = CASE WHEN run_audits.outcome IN ({_AUDIT_DECISION_OUTCOMES_SQL})
                             AND EXCLUDED.outcome NOT IN ({_AUDIT_DECISION_OUTCOMES_SQL})
                        THEN run_audits.detail
                        ELSE COALESCE(NULLIF(EXCLUDED.detail, ''), run_audits.detail) END,
    rank_score   = COALESCE(EXCLUDED.rank_score, run_audits.rank_score),
    title        = COALESCE(NULLIF(EXCLUDED.title, ''), run_audits.title),
    company      = COALESCE(NULLIF(EXCLUDED.company, ''), run_audits.company),
    location     = COALESCE(NULLIF(EXCLUDED.location, ''), run_audits.location),
    experience_text = COALESCE(NULLIF(EXCLUDED.experience_text, ''), run_audits.experience_text),
    salary_text  = COALESCE(NULLIF(EXCLUDED.salary_text, ''), run_audits.salary_text)
"""

# A reco card's rating badge ("Company rating 3.9") was once harvested as the
# company name. The extractor now filters it (search.clean_company_text), but
# historical DB rows may still carry it, and two such strings share a high
# SequenceMatcher ratio — so either side matching this pattern must void the
# fuzzy dedupe comparison, never drive it.
_RATING_GARBAGE = re.compile(r"company\s*rating\s*[\d.]*", re.IGNORECASE)


class Repository:
    def __init__(
        self,
        pool: asyncpg.Pool,
        session_cipher: SessionCipher | None = None,
    ) -> None:
        self.pool = pool
        self.session_cipher = session_cipher

    async def _execute_with_retry(self, query: str, *args: Any, retries: int = 3) -> Any:
        for attempt in range(1, retries + 1):
            try:
                async with asyncio.timeout(30.0):
                    return await self.pool.execute(query, *args)
            except (OSError, socket.gaierror, asyncpg.PostgresError, asyncpg.InterfaceError, TimeoutError) as exc:
                if attempt == retries:
                    log.warning("db.execute_failed_after_retries", error=str(exc), attempt=attempt)
                    raise
                log.warning("db.execute_retry", attempt=attempt, error=str(exc))
                await asyncio.sleep(0.5 * attempt)

    async def _fetchrow_with_retry(self, query: str, *args: Any, retries: int = 3) -> Any:
        for attempt in range(1, retries + 1):
            try:
                async with asyncio.timeout(30.0):
                    return await self.pool.fetchrow(query, *args)
            except (OSError, socket.gaierror, asyncpg.PostgresError, asyncpg.InterfaceError, TimeoutError) as exc:
                if attempt == retries:
                    log.warning("db.fetchrow_failed_after_retries", error=str(exc), attempt=attempt)
                    raise
                log.warning("db.fetchrow_retry", attempt=attempt, error=str(exc))
                await asyncio.sleep(0.5 * attempt)

    async def _fetch_with_retry(self, query: str, *args: Any, retries: int = 3) -> Any:
        for attempt in range(1, retries + 1):
            try:
                async with asyncio.timeout(30.0):
                    return await self.pool.fetch(query, *args)
            except (OSError, socket.gaierror, asyncpg.PostgresError, asyncpg.InterfaceError, TimeoutError) as exc:
                if attempt == retries:
                    log.warning("db.fetch_failed_after_retries", error=str(exc), attempt=attempt)
                    raise
                log.warning("db.fetch_retry", attempt=attempt, error=str(exc))
                await asyncio.sleep(0.5 * attempt)

    @classmethod
    async def create(cls) -> Repository:
        from ..config import get_settings

        settings = get_settings()
        return cls(
            await get_pool(),
            session_cipher=SessionCipher(settings.browser_session_secret),
        )

    # --------------------------------------- sidekick dispatch outbox (v1)
    # Transactional outbox for the Sidekick handoff. Producers (any platform
    # outcome recorded as EXTERNAL) enqueue; ExternalJobDispatcher claims and
    # POSTs to Sidekick /apply. Claim uses FOR UPDATE SKIP LOCKED so parallel
    # runs never double-deliver the same row.
    async def enqueue_external_job(
        self,
        job_id: str,
        url: str,
        company: str,
        title: str,
        platform: str,
        profile: str = "",
        account: str = "primary",
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        """Insert idempotently. Returns True when this call created the row."""
        row = await self._fetchrow_with_retry(
            """
            INSERT INTO external_dispatch_queue
                (job_id, url, company, title, platform, profile, account, source_metadata)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8::jsonb)
            ON CONFLICT (job_id) DO NOTHING
            RETURNING id
            """,
            job_id, url, company, title, platform, profile, account,
            json.dumps(metadata or {}),
        )
        return row is not None

    async def claim_pending_dispatches(self, limit: int = 25) -> list[dict[str, Any]]:
        """Atomically claim due rows (pending or retry-due) for delivery."""
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                rows = await conn.fetch(
                    """
                    SELECT id, job_id, url, company, title, platform, profile,
                           account, source_metadata, attempts
                      FROM external_dispatch_queue
                     WHERE status IN ('pending', 'retry')
                       AND (next_retry_at IS NULL OR next_retry_at <= now())
                     ORDER BY created_at ASC
                     LIMIT $1
                     FOR UPDATE SKIP LOCKED
                    """,
                    limit,
                )
                if not rows:
                    return []
                ids = [r["id"] for r in rows]
                await conn.execute(
                    "UPDATE external_dispatch_queue "
                    "SET status = 'dispatching' WHERE id = ANY($1::bigint[])",
                    ids,
                )
                return [dict(r) for r in rows]

    async def mark_dispatched(self, row_id: int) -> None:
        await self._execute_with_retry(
            "UPDATE external_dispatch_queue "
            "SET status = 'dispatched', dispatched_at = now(), last_error = NULL "
            "WHERE id = $1",
            row_id,
        )

    async def mark_dispatch_failed(self, row_id: int, error: str, next_retry_at: datetime) -> None:
        await self._execute_with_retry(
            "UPDATE external_dispatch_queue "
            "SET status = 'retry', attempts = attempts + 1, "
            "    last_error = $2, next_retry_at = $3 "
            "WHERE id = $1",
            row_id, error[:500], next_retry_at,
        )

    async def mark_dispatch_dead(self, row_id: int, error: str) -> None:
        await self._execute_with_retry(
            "UPDATE external_dispatch_queue "
            "SET status = 'dead', last_error = $2, next_retry_at = NULL "
            "WHERE id = $1",
            row_id, error[:500],
        )

    async def pending_dispatch_count(self) -> int:
        row = await self._fetchrow_with_retry(
            "SELECT COUNT(*) AS c FROM external_dispatch_queue "
            "WHERE status IN ('pending', 'retry')"
        )
        return int(row["c"]) if row else 0

    async def revive_dead_dispatches(self) -> int:
        """Resets ConnectError dead rows to pending (server was down, not the job).

        Only connection failures qualify: validation-dead rows stay dead.
        """
        result = await self._execute_with_retry(
            "UPDATE external_dispatch_queue "
            "SET status = 'pending', attempts = 0, "
            "    last_error = NULL, next_retry_at = NULL "
            "WHERE status = 'dead' AND last_error LIKE 'ConnectError%'"
        )
        try:
            return int(str(result).split()[-1])
        except Exception:
            return 0

    # ------------------------------------------------------------------ runs
    async def start_run(
        self, mode: str, profiles: list[str], account: str = "primary"
    ) -> int:
        row = await self.pool.fetchrow(
            """
            INSERT INTO runs (mode, status, profiles, account)
            VALUES ($1, $2, $3, $4)
            RETURNING id
            """,
            mode,
            RunStatus.RUNNING.value,
            profiles,
            account,
        )
        return int(row["id"])

    async def finish_run(
        self,
        run_id: int,
        status: RunStatus,
        stats: RunStats,
        error: str | None = None,
    ) -> None:
        await self.pool.execute(
            """
            UPDATE runs
               SET status = $2,
                   finished_at = now(),
                   duration_s = GREATEST(0, EXTRACT(EPOCH FROM (now() - started_at))::int),
                   stats = $3::jsonb,
                   error = $4
             WHERE id = $1
            """,
            run_id,
            status.value,
            json.dumps(stats.as_dict()),
            error,
        )

    async def log_event(
        self,
        run_id: int | None,
        event: str,
        level: str = "info",
        job_id: str | None = None,
        profile: str | None = None,
        payload: dict[str, Any] | None = None,
        account: str | None = None,
    ) -> None:
        """
        Best-effort audit trail; never let telemetry break a run.

        `account` is a real column (added in migration 0005) rather than only a
        payload key, so "show me everything account B did last Tuesday" is an
        indexed query instead of a JSONB scan.
        """
        try:
            await self.pool.execute(
                """
                INSERT INTO run_events
                    (run_id, level, event, job_id, profile, payload, account)
                VALUES ($1, $2, $3, $4, $5, $6::jsonb, $7)
                """,
                run_id,
                level,
                event,
                job_id,
                profile,
                json.dumps(payload or {}),
                account,
            )
        except Exception as exc:  # pragma: no cover - telemetry must not raise
            log.warning("db.event_log_failed", error=str(exc), logged_event=event)

    async def record_audit(
        self,
        run_id: int,
        job_id: str,
        platform: str,
        title: str = "",
        company: str = "",
        outcome: str = "pending",
        filter_reason: str = "",
        detail: str = "",
        rank_score: float | None = None,
        location: str = "",
        experience_text: str = "",
        salary_text: str = "",
    ) -> None:
        """Record a per-job audit trail entry (best-effort, never raises)."""
        # `platform` is part of the upsert key. Normalise here so a caller
        # passing "Naukri" and another passing "naukri" can never create two
        # rows for the same job.
        platform = str(platform).lower()
        try:
            await self.pool.execute(
                _AUDIT_UPSERT_SQL,
                run_id, job_id, platform, title, company, outcome,
                filter_reason, detail[:500] if detail else "",
                rank_score, location, experience_text, salary_text,
            )
        except Exception as exc:
            log.warning("db.audit_record_failed", error=str(exc)[:120])

    async def record_audits(
        self,
        run_id: int,
        platform: str,
        rows: list[dict[str, Any]],
        profile: str | None = None,
    ) -> None:
        """Batch-record audit rows in one round-trip (best-effort, never raises).

        `profile` stamps the originating profile name into each row's detail.
        run_audits has no profile column and the upsert key is
        (run_id, job_id, platform), so without this stamp a filter rejection
        row is ambiguous whenever both profiles are configured — the row
        records whichever profile last scraped/skipped the job this run.
        """
        if not rows:
            return
        # Same upsert-key normalisation as `record_audit`.
        platform = str(platform).lower()
        prepped: list[dict[str, Any]] = []
        for r in rows:
            out = dict(r)
            if profile:
                detail = (out.get("detail") or "")
                out["detail"] = f"[{profile}] {detail}".strip()
            prepped.append(out)
        try:
            async with asyncio.timeout(30.0):
                await self.pool.executemany(
                    _AUDIT_UPSERT_SQL,
                    [
                        (
                            run_id,
                            r["job_id"],
                            platform,
                            r.get("title", ""),
                            r.get("company", ""),
                            r.get("outcome", "scraped"),
                            r.get("filter_reason", ""),
                            (r.get("detail") or "")[:500],
                            r.get("rank_score"),
                            r.get("location", ""),
                            r.get("experience_text", ""),
                            r.get("salary_text", ""),
                        )
                        for r in prepped
                    ],
                )
        except Exception as exc:
            log.warning("db.audit_batch_failed", error=str(exc)[:120], count=len(rows))

    async def audit_report(self, days: int = 3) -> list[dict[str, Any]]:
        """Fetch audit records for the last N days."""
        rows = await self.pool.fetch(
            """
            SELECT run_id, job_id, platform, title, company, outcome,
                   filter_reason, detail, rank_score, location,
                   experience_text, salary_text, scraped_at
              FROM run_audits
             WHERE scraped_at > now() - ($1 || ' days')::interval
             ORDER BY run_id DESC, scraped_at DESC
            """,
            str(days),
        )
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------ jobs
    async def upsert_job(self, job: Job, platform: str | Any = "naukri") -> bool:
        """Persist the parent job row. Returns False on failure so callers can
        skip dependent writes instead of tripping FK violations silently."""
        try:
            platform_str = getattr(platform, "platform_name", str(platform))
            row = job.to_row()
            await self._execute_with_retry(
                """
                INSERT INTO jobs (
                    job_id, title, company, url, location, experience_text, salary_text,
                    posted_text, rating, tags, min_experience, max_experience,
                    min_salary_lpa, posted_days_ago, is_walkin, source_keyword, platform,
                    description_snippet
                )
                VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18)
                ON CONFLICT (job_id, platform) DO UPDATE
                   SET last_seen_at = now(),
                       salary_text = EXCLUDED.salary_text,
                       posted_text = EXCLUDED.posted_text,
                       posted_days_ago = EXCLUDED.posted_days_ago,
                       rating = COALESCE(EXCLUDED.rating, jobs.rating),
                       platform = EXCLUDED.platform,
                       description_snippet = CASE
                           WHEN EXCLUDED.description_snippet <> '' THEN EXCLUDED.description_snippet
                           ELSE jobs.description_snippet
                       END,
                       -- Self-heal legacy rows whose company was scraped as a
                       -- rating badge ("Company rating 3.9") before the
                       -- parser was fixed: overwrite with a clean name when
                       -- we get one; never downgrade a real name.
                       company = CASE
                           WHEN EXCLUDED.company = '' OR EXCLUDED.company ILIKE 'company rating%'
                               THEN jobs.company
                           WHEN jobs.company = '' OR jobs.company ILIKE 'company rating%'
                               THEN EXCLUDED.company
                           ELSE jobs.company
                       END
                """,
                row["job_id"],
                row["title"],
                row["company"],
                row["url"],
                row["location"],
                row["experience_text"],
                row["salary_text"],
                row["posted_text"],
                row["rating"],
                row["tags"],
                row["min_experience"],
                row["max_experience"],
                row["min_salary_lpa"],
                row["posted_days_ago"],
                row["is_walkin"],
                row["source_keyword"],
                platform_str,
                row["description_snippet"],
            )
            return True
        except Exception as exc:
            log.warning("db.upsert_job_failed", error=str(exc), job_id=job.job_id)
            return False

    async def known_job_ids(
        self,
        profile: str,
        window_days: int,
        account: str = "primary",
        platform: str = "naukri",
        max_attempts: int = MAX_NEEDS_REVIEW_ATTEMPTS,
        failed_cooldown_hours: int = 0,
    ) -> set[str]:
        """Jobs already decided for this account and platform inside the window.

        A ``needs_review`` job is normally re-opened once all of its questions
        are answered, so it can be retried. That carve-out has to respect the
        same attempt budget as :meth:`needs_review_retries`: a job that has
        already burned ``max_attempts`` is structurally stuck, and repeatedly
        re-surfacing in the feed must not keep spending apply budget on it
        (run 590 retried six LinkedIn jobs 8-9 times this way).

        A ``failed`` job is normally re-offered on the next run — that is the
        retry channel. But re-offering it on the SAME day wastes applies when
        the failure is durable (run 602 -> run 605: the same dead-click jobs
        re-attempted three times within hours). ``failed_cooldown_hours``
        keeps ordinary failures inside the known set until they are that old.
        Unconfirmed submissions remain known for the entire dedupe window;
        they may already have landed.
        A zero cooldown makes only ordinary failures immediately re-eligible.
        """
        try:
            rows = await self._fetch_with_retry(
                """
                SELECT a.job_id
                  FROM applications a
                 WHERE a.platform = $2
                   AND a.account = $3
                   AND a.created_at > now() - ($1 || ' days')::interval
                   AND (
                        (
                            a.status <> 'failed'
                            AND (
                                a.status <> 'skipped'
                                OR a.reason IS DISTINCT FROM 'daily_cap'
                                OR a.created_at > now() - interval '12 hours'
                            )
                        )
                        OR a.reason = 'submission_unconfirmed'
                        OR a.created_at > now() - ($5 || ' hours')::interval
                   )
                   AND NOT (
                         a.status = 'needs_review'
                     AND a.attempts < $4
                     AND NOT EXISTS (
                              SELECT 1
                                FROM question_review q
                               WHERE q.job_id = a.job_id
                                 AND q.resolved = FALSE
                          )
                      )
                """,
                str(window_days),
                platform,
                account,
                max_attempts,
                str(failed_cooldown_hours),
            )
            return {row["job_id"] for row in rows}
        except Exception as exc:
            log.warning("db.known_job_ids_failed", error=str(exc))
            return set()

    async def needs_review_retries(
        self,
        profile: str,
        platform: str,
        account: str = "primary",
        window_days: int = 90,
        limit: int = 5,
        max_attempts: int = MAX_NEEDS_REVIEW_ATTEMPTS,
    ) -> list[Job]:
        """Jobs stranded on needs_review whose blockers are now all answered.

        Mirrors the known_job_ids carve-out, but deterministically: instead of
        hoping the feed re-surfaces the job, return it for direct re-processing.
        A job qualifies only when it has at least one review row and ZERO
        unresolved ones for this profile, has no terminal outcome
        (applied/already_applied/external) anywhere, and has fewer than
        ``max_attempts`` recorded attempts. Attempts live on the single
        per-job `applications` row, so a row-count guard can never trip —
        the accumulative `attempts` counter is the real signal.
        Freshest first; never raises.
        """
        try:
            rows = await self._fetch_with_retry(
                """
                SELECT j.job_id, j.title, j.company, j.url, j.location,
                       j.experience_text, j.salary_text, j.posted_text,
                       j.rating, j.tags, j.min_experience, j.max_experience,
                       j.min_salary_lpa, j.posted_days_ago, j.is_walkin,
                       j.source_keyword, j.platform, j.description_snippet
                  FROM jobs j
                 WHERE j.platform = $2
                   AND EXISTS (
                         SELECT 1 FROM applications a
                          WHERE a.job_id = j.job_id
                            AND a.profile = $1
                            AND a.status = 'needs_review'
                            AND a.attempts < $5
                       )
                   AND EXISTS (
                         SELECT 1 FROM question_review q
                          WHERE q.job_id = j.job_id
                            AND q.profile = $1
                       )
                   AND NOT EXISTS (
                         SELECT 1 FROM question_review q2
                          WHERE q2.job_id = j.job_id
                            AND q2.profile = $1
                            AND q2.resolved IS NOT TRUE
                       )
                   AND NOT EXISTS (
                         SELECT 1 FROM applications a2
                          WHERE a2.job_id = j.job_id
                            AND a2.status IN ('applied', 'already_applied', 'external')
                       )
                   AND j.last_seen_at > now() - ($3 || ' days')::interval
                 ORDER BY j.last_seen_at DESC
                 LIMIT $4
                """,
                profile,
                platform,
                str(window_days),
                limit,
                max_attempts,
            )
        except Exception as exc:
            log.warning("db.review_retries_failed", error=str(exc))
            return []
        jobs: list[Job] = []
        for row in rows or []:
            try:
                tags = row["tags"]
                if isinstance(tags, str):
                    tags = [t.strip() for t in tags.split(",") if t.strip()]
                try:
                    snippet = row["description_snippet"] or ""
                except (KeyError, IndexError, TypeError):
                    snippet = ""
                jobs.append(Job(
                    job_id=row["job_id"],
                    title=row["title"] or "",
                    company=row["company"] or "",
                    url=row["url"] or "",
                    location=row["location"] or "",
                    experience_text=row["experience_text"] or "",
                    salary_text=row["salary_text"] or "",
                    posted_text=row["posted_text"] or "",
                    rating=row["rating"],
                    tags=list(tags or []),
                    min_experience=float(row["min_experience"]) if row["min_experience"] is not None else None,
                    max_experience=float(row["max_experience"]) if row["max_experience"] is not None else None,
                    min_salary_lpa=float(row["min_salary_lpa"]) if row["min_salary_lpa"] is not None else None,
                    posted_days_ago=row["posted_days_ago"],
                    is_walkin=bool(row["is_walkin"]),
                    source_keyword=row["source_keyword"] or "",
                    platform=row["platform"] or platform,
                    description=snippet,
                ))
            except Exception as exc:
                log.warning("db.review_retry_row_skipped", error=str(exc))
        return jobs

    async def filter_cross_platform_duplicates(
        self,
        jobs: list[Job],
        window_days: int,
        account: str = "primary",
        profile: str | None = None,
    ) -> list[Job]:
        """Filters out jobs that fuzzy-match recently applied jobs across any platform.

        INVARIANT (do not re-add account scoping): both Naukri accounts belong
        to the same human. An application from EITHER account blocks the same
        job on the other — same job_id or fuzzy company+title match. Replays
        across accounts double-apply the same person to the same recruiter
        (Oct 2026 audit: 184 duplicate groups, e.g. Tundra/Trukker/Flynaut
        applied primary+secondary) and burn daily cap on both accounts for
        zero extra coverage. The `account` parameter is kept for signature
        compatibility and logging only.
        Terminal outcomes only (applied/already_applied/external): profile-
        specific SKIPS stay per-account on purpose — an AI-tenure shortfall
        must never block the Full Stack account.
        needs_review is profile-scoped: another profile's stuck job does NOT
        block this one — different KBs resolve differently, so the second
        profile gets its attempt and queues its own review if it also stalls.
        Only the same profile stuck on the same job suppresses retries.
        """
        if not jobs:
            return []

        try:
            rows = await self._fetch_with_retry(
                """
                SELECT a.job_id, j.company, j.title, a.platform, a.profile, a.status
                  FROM applications a
                  JOIN jobs j ON j.job_id = a.job_id AND j.platform = a.platform
                 WHERE a.status IN ('applied', 'needs_review', 'external', 'already_applied')
                   AND a.created_at > now() - ($1 || ' days')::interval
                """,
                str(window_days),
            )
        except Exception as exc:
            log.warning("db.filter_cross_platform_duplicates_failed", error=str(exc))
            return jobs

        recent = []
        for row in rows:
            company = str(row["company"] or "").strip().lower()
            title = str(row["title"] or "").strip().lower()
            recent.append((row["job_id"], company, title, row["platform"],
                           row["profile"], row["status"]))

        def is_duplicate(job: Job) -> bool:
            j_company = str(job.company or "").strip().lower()
            j_title = str(job.title or "").strip().lower()

            for r_job_id, c_company, c_title, _prev_platform, row_profile, row_status in recent:
                # No same-platform exemption: known_job_ids is account-scoped,
                # so only this match sees same-platform cross-account pairs
                # (primary applied X + secondary evaluating X).

                # Another profile's stuck job: this profile's KB may
                # resolve what the other could not — attempt, don't block
                # (carve-out applies to exact-ID and fuzzy alike).
                if row_status == "needs_review" and profile is not None \
                        and (row_profile or "") != profile:
                    continue

                # Exact same job_id -> duplicate regardless of stored
                # company/title text. Naukri reco ids (`reco-*`) are stable
                # across accounts, and run 605 leaked 4 cross-account dupes
                # because the harvested Job object carried a garbage company
                # ("Company rating 3.9") that broke the fuzzy ratios — the
                # DB row was clean, the in-memory object was not. Same
                # recruiter posting, same human: block it.
                if job.job_id == r_job_id:
                    return True

                # Fuzzy match needs readable text on BOTH sides; a garbage
                # or empty side must never fuzzy-block (falls back above).
                if not (j_company and j_title and c_company and c_title):
                    continue
                # Also void on rating-badge garbage — two such strings are
                # near-identical to SequenceMatcher and would falsely block.
                if _RATING_GARBAGE.fullmatch(j_company) or _RATING_GARBAGE.fullmatch(c_company):
                    continue
                company_matcher = SequenceMatcher(None, j_company, c_company)
                # Both are documented upper bounds on ratio(), so this
                # eliminates impossible matches without changing decisions.
                if company_matcher.real_quick_ratio() <= 0.85 or company_matcher.quick_ratio() <= 0.85:
                    continue
                comp_ratio = company_matcher.ratio()
                if comp_ratio <= 0.85:
                    continue
                title_ratio = SequenceMatcher(None, j_title, c_title).ratio()
                if title_ratio > 0.8:
                    return True
            return False

        return [j for j in jobs if not is_duplicate(j)]

    async def classification_strike_jobs(
        self,
        platform: str,
        account: str = "primary",
        min_prior: int = 3,
    ) -> set[str]:
        """Jobs that failed page classification `min_prior`+ times.

        Failed outcomes upsert onto one row per (job, profile, platform,
        account) with an accumulating `attempts` counter — so the signal is
        `attempts`, not row counts. Skipped here pre-plan (visible via
        filtered_out). Self-healing: a job that ever renders flips status
        away from failed and leaves the set automatically.
        """
        try:
            rows = await self._fetch_with_retry(
                """
                SELECT job_id
                  FROM applications
                 WHERE platform = $1
                   AND account = $2
                   AND status = 'failed'
                   AND detail LIKE 'Page classification failed%'
                   AND attempts >= $3
                """,
                platform,
                account,
                min_prior,
            )
            return {row["job_id"] for row in rows}
        except Exception as exc:
            log.warning("db.classification_strike_jobs_failed", error=str(exc))
            return set()

    async def applied_today(self, account: str = "primary", tz: str = "Asia/Kolkata") -> int:
        """
        Applications submitted TODAY by THIS account, in the given IANA timezone day.
        """
        try:
            row = await self._fetchrow_with_retry(
                """
                SELECT count(*) AS n
                  FROM applications
                 WHERE submitted_at IS NOT NULL
                   AND account = $1
                   AND (submitted_at AT TIME ZONE $2)::date
                       = (now() AT TIME ZONE $2)::date
                """,
                account,
                tz,
            )
            return int(row["n"] or 0) if row else 0
        except Exception as exc:
            log.warning("db.applied_today_failed", error=str(exc))
            return 0

    async def record_outcome(
        self,
        job: Job,
        profile: str,
        run_id: int | None,
        outcome: ApplyOutcome,
        account: str = "primary",
        platform: str | Any = "naukri",
        rank_score: float | None = None,
    ) -> None:
        try:
            platform_str = getattr(platform, "platform_name", str(platform))
            if not await self.upsert_job(job, platform=platform_str):
                log.error(
                    "db.record_outcome_parent_missing",
                    job_id=job.job_id,
                    detail="parent job row missing; outcome not recorded",
                )
                return

            await self._execute_with_retry(
                """
                INSERT INTO applications (
                    job_id, run_id, profile, status, reason, detail, attempts,
                    questions_answered, screenshot_path, account, platform,
                    confirmation_type, confirmation_evidence, submitted_at,
                    rank_score
                )
                VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,
                        CASE WHEN $4 = 'applied' THEN now() ELSE NULL END,
                        $14)
                ON CONFLICT (job_id, profile, platform, account) DO UPDATE
                   SET status = CASE
                           WHEN applications.status = 'applied'
                            AND EXCLUDED.status <> 'applied'
                           THEN applications.status
                           ELSE EXCLUDED.status
                       END,
                       reason = EXCLUDED.reason,
                       detail = EXCLUDED.detail,
                       run_id = EXCLUDED.run_id,
                       account = EXCLUDED.account,
                       attempts = applications.attempts + EXCLUDED.attempts,
                       questions_answered = EXCLUDED.questions_answered,
                       screenshot_path = COALESCE(EXCLUDED.screenshot_path, applications.screenshot_path),
                       confirmation_type = COALESCE(EXCLUDED.confirmation_type, applications.confirmation_type),
                       confirmation_evidence = COALESCE(EXCLUDED.confirmation_evidence, applications.confirmation_evidence),
                       submitted_at = COALESCE(applications.submitted_at, EXCLUDED.submitted_at),
                       rank_score = COALESCE(EXCLUDED.rank_score, applications.rank_score)
                """,
                job.job_id,
                run_id,
                profile,
                outcome.status.value,
                outcome.reason.value if outcome.reason else None,
                outcome.detail[:2000] if outcome.detail else None,
                outcome.attempts,
                outcome.questions_answered,
                outcome.screenshot_path,
                account,
                platform_str,
                outcome.confirmation_type,
                outcome.confirmation_evidence[:500] if outcome.confirmation_evidence else None,
                rank_score,
            )
        except Exception as exc:
            log.warning("db.record_outcome_failed", error=str(exc), job_id=job.job_id)

    # ------------------------------------------------- post-apply outcomes
    # What the recruiter did AFTER the apply. Recorded manually via
    # `python -m naukri_agent outcome ...` (auto-detection from provider
    # inboxes is a separate project). Joined with rank_score this calibrates
    # ranking weights and the selection cutoff — the learning loop.
    POST_APPLY_OUTCOMES = ("callback", "interview", "offer", "rejected", "ghost", "withdrawn")
    POSITIVE_OUTCOMES = ("callback", "interview", "offer")

    async def record_post_apply_outcome(
        self,
        *,
        job_id: str,
        profile: str,
        platform: str,
        account: str = "primary",
        outcome: str,
        note: str | None = None,
        source: str = "manual",
    ) -> dict[str, Any] | None:
        """Upsert a recruiter outcome. Returns the row, or None on bad input."""
        outcome = (outcome or "").strip().lower()
        if outcome not in self.POST_APPLY_OUTCOMES:
            return None
        try:
            row = await self._fetchrow_with_retry(
                """
                INSERT INTO application_outcomes
                    (job_id, profile, platform, account, outcome, source, note, updated_at)
                VALUES ($1, $2, $3, $4, $5, $6, $7, now())
                ON CONFLICT (job_id, profile, platform, account) DO UPDATE
                   SET outcome = EXCLUDED.outcome,
                       source = EXCLUDED.source,
                       note = COALESCE(EXCLUDED.note, application_outcomes.note),
                       updated_at = now()
                RETURNING job_id, profile, platform, account, outcome, source, note
                """,
                job_id,
                profile,
                platform,
                account,
                outcome,
                source,
                (note or "").strip() or None,
            )
            return dict(row) if row else None
        except Exception as exc:
            log.warning("db.post_apply_outcome_failed", error=str(exc), job_id=job_id)
            return None

    async def find_applied(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        """Find submitted applications by job-id fragment, title or company."""
        like = f"%{query.strip()}%"
        try:
            rows = await self._fetch_with_retry(
                """
                SELECT a.job_id, a.profile, a.platform, a.account, a.rank_score,
                       a.submitted_at, j.title, j.company,
                       o.outcome AS recorded_outcome
                  FROM applications a
                  JOIN jobs j
                    ON j.job_id = a.job_id AND j.platform = a.platform
                  LEFT JOIN application_outcomes o
                    ON o.job_id = a.job_id AND o.profile = a.profile
                   AND o.platform = a.platform AND o.account = a.account
                 WHERE a.status = 'applied'
                   AND (a.job_id ILIKE $1 OR j.title ILIKE $1 OR j.company ILIKE $1)
                 ORDER BY a.submitted_at DESC NULLS LAST
                 LIMIT $2
                """,
                like,
                limit,
            )
            return [dict(row) for row in rows]
        except Exception as exc:
            log.warning("db.find_applied_failed", error=str(exc))
            return []

    async def outcome_funnel(self) -> dict[str, Any]:
        """Applied -> recruiter-response conversion, by platform/profile/score."""
        try:
            by_platform = await self._fetch_with_retry(
                """
                SELECT a.platform, a.profile,
                       count(*) AS applied,
                       count(*) FILTER (WHERE o.outcome IN ('callback','interview','offer')) AS positive,
                       count(*) FILTER (WHERE o.outcome = 'interview' OR o.outcome = 'offer') AS deep,
                       count(*) FILTER (WHERE o.outcome IS NULL) AS pending
                  FROM applications a
                  LEFT JOIN application_outcomes o
                    ON o.job_id = a.job_id AND o.profile = a.profile
                   AND o.platform = a.platform AND o.account = a.account
                 WHERE a.status = 'applied'
                 GROUP BY 1, 2
                 ORDER BY 1, 2
                """
            )
            by_score = await self._fetch_with_retry(
                """
                SELECT CASE
                         WHEN a.rank_score IS NULL THEN 'unscored'
                         WHEN a.rank_score < 45 THEN '<45'
                         WHEN a.rank_score < 55 THEN '45-55'
                         WHEN a.rank_score < 65 THEN '55-65'
                         ELSE '65+'
                       END AS bucket,
                       count(*) AS applied,
                       count(*) FILTER (WHERE o.outcome IN ('callback','interview','offer')) AS positive
                  FROM applications a
                  LEFT JOIN application_outcomes o
                    ON o.job_id = a.job_id AND o.profile = a.profile
                   AND o.platform = a.platform AND o.account = a.account
                 WHERE a.status = 'applied'
                 GROUP BY 1
                """
            )
            return {
                "by_platform": [dict(row) for row in by_platform],
                "by_score": [dict(row) for row in by_score],
            }
        except Exception as exc:
            log.warning("db.outcome_funnel_failed", error=str(exc))
            return {"by_platform": [], "by_score": []}


    async def recent_applications(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = await self.pool.fetch(
            """
            SELECT a.status, a.reason, a.profile, a.account, a.created_at,
                   j.title, j.company, j.url
              FROM applications a
              JOIN jobs j
                ON j.job_id = a.job_id AND j.platform = a.platform
             ORDER BY a.created_at DESC
             LIMIT $1
            """,
            limit,
        )
        return [dict(row) for row in rows]

    async def applied_today_by_account(self) -> list[dict[str, Any]]:
        """Today's per-account application count — the live view of both budgets."""
        rows = await self.pool.fetch(
            """
            SELECT account,
                   count(*) FILTER (WHERE status = 'applied')      AS applied,
                   count(*) FILTER (WHERE status = 'failed')       AS failed,
                   count(*) FILTER (WHERE status = 'needs_review') AS needs_review
              FROM applications
             WHERE (created_at AT TIME ZONE 'Asia/Kolkata')::date
                   = (now() AT TIME ZONE 'Asia/Kolkata')::date
             GROUP BY account
             ORDER BY account
            """
        )
        return [dict(row) for row in rows]

    # --------------------------------------------------------------- answers
    async def load_answer_kb(self, profile: str) -> list[tuple[str, str]]:
        """Profile-specific rows first, then globals, ordered by priority."""
        rows = await self.pool.fetch(
            """
            SELECT pattern, answer
              FROM answer_kb
             WHERE profile IS NULL OR profile = $1
             ORDER BY (profile IS NULL), priority, length(pattern) DESC
            """,
            profile,
        )
        return [(row["pattern"], row["answer"]) for row in rows]

    async def seed_answer_kb(self, answers: dict[str, str], profile: str | None = None) -> int:
        """
        Sync YAML answers into the DB. YAML is the source of truth for seeded
        entries; obsolete `source='yaml'` rows removed from config.yaml are
        pruned for this scope so stale wildcard/broad patterns cannot linger.
        Human-resolved review answers live under other sources and are kept.
        """
        records = [(profile, pattern.strip().lower(), answer) for pattern, answer in answers.items()]
        active_patterns = [pat for _, pat, _ in records]
        if records:
            await self.pool.executemany(
                """
                INSERT INTO answer_kb (profile, pattern, answer, priority, source)
                VALUES ($1, $2, $3, 100, 'yaml')
                ON CONFLICT ON CONSTRAINT answer_kb_profile_pattern_key DO UPDATE
                   SET answer = EXCLUDED.answer, source = 'yaml', updated_at = now()
                """,
                records,
            )
        await self.pool.execute(
            """
            DELETE FROM answer_kb
             WHERE profile IS NOT DISTINCT FROM $1
               AND source = 'yaml'
               AND NOT (pattern = ANY($2::text[]))
            """,
            profile,
            active_patterns,
        )
        return len(records)

    async def bump_answer_hits(self, hits: dict[tuple[str, str], int], profile: str) -> None:
        """
        Record which KB patterns actually answered a question.

        `answer_kb.hits` existed but nothing ever incremented it, so there was no
        way to tell a load-bearing pattern from a typo that has never matched.
        Called once per profile at the end of a run, not per answer, to keep the
        write count proportional to profiles rather than to questions.
        """
        if not hits:
            return
        records = [
            (pattern, None if source == "kb" else profile, count)
            for (pattern, source), count in hits.items()
            # Synthetic patterns from the experience map have no KB row.
            if not pattern.startswith("experience:")
        ]
        if not records:
            return
        try:
            await self.pool.executemany(
                """
                UPDATE answer_kb
                   SET hits = hits + $3
                 WHERE pattern = $1
                   AND (profile = $2 OR ($2 IS NULL AND profile IS NULL))
                """,
                records,
            )
        except Exception as exc:  # pragma: no cover - accounting must not raise
            log.warning("db.answer_hits_failed", error=str(exc)[:200])

    async def resolved_review_answers(self, profile: str) -> list[tuple[str, str]]:
        # Person-scoped (2026-10-26): answers are candidate facts, so the
        # profile parameter is kept for interface stability but no longer
        # narrows the scan.
        rows = await self.pool.fetch(
            """
            SELECT question, answer
              FROM question_review
             WHERE resolved = TRUE AND answer IS NOT NULL
            """,
        )
        return [(row["question"], row["answer"]) for row in rows]

    async def _quarantine_assessment(
        self,
        job_id: str | None,
        profile: str,
        question: str,
        kind: str,
        screenshot_path: str | None,
    ) -> None:
        """Auto-resolve an external assessment instruction (review #28/#30 RCA).

        Mirrors the human resolution of review #28 (2026-09-29): resolved with
        ASSESSMENT_GATE_NOTE and promoted to the KB, so the next encounter —
        by any profile — is answered identically without touching review flow.
        """
        await self.pool.execute(
            """
            INSERT INTO question_review
                (job_id, profile, question, question_kind, options,
                 screenshot_path, resolved, answer, auto_resolved,
                 resolved_by, times_seen)
            VALUES ($1,$2,$3,$4,$5::jsonb,$6,TRUE,$7,TRUE,'assessment-gate',1)
            ON CONFLICT (profile, question) DO UPDATE
               SET times_seen = question_review.times_seen + 1,
                   resolved = TRUE,
                   answer = EXCLUDED.answer,
                   auto_resolved = TRUE,
                   resolved_by = 'assessment-gate',
                   updated_at = now()
            """,
            job_id, profile, question, kind,
            json.dumps([]), screenshot_path, ASSESSMENT_GATE_NOTE,
        )
        # Promote to the KB as a global row (profile=NULL): assessment notes
        # are candidate facts shared across profiles, per the person-scoped
        # answer policy of 2026-10-26.
        await self.pool.execute(
            """
            INSERT INTO answer_kb (profile, pattern, answer, priority, source)
            VALUES (NULL, $1, $2, 20, 'assessment-gate')
            ON CONFLICT (profile, pattern) DO UPDATE
               SET answer = EXCLUDED.answer,
                   priority = LEAST(answer_kb.priority, 20),
                   source = 'assessment-gate',
                   updated_at = now()
            """,
            question.strip().lower(), ASSESSMENT_GATE_NOTE,
        )
        log.info(
            "answer_learn.assessment_quarantined",
            question=question[:80],
            answer=ASSESSMENT_GATE_NOTE[:40],
        )

    async def queue_question_for_review(
        self,
        profile: str,
        question: str,
        kind: str,
        options: list[str],
        job_id: str | None = None,
        screenshot_path: str | None = None,
    ) -> None:
        """
        Queue an unknown question for human review.

        Reuse an already-resolved question across profiles only when its
        normalized wording is identical. Similar wording cannot establish
        that a skill, location or eligibility fact is the same.
        """
        q_norm = question.strip()[:1000]

        # Assessment-gate backstop (review #30 RCA, policy confirmed
        # 2026-10-26): external assessment instructions must never land in
        # human review, no matter which platform produced them (Cutshort's
        # questionnaire sweep queues them too). Auto-resolve with the user's
        # own signed-off status note instead of creating a pending row.
        if is_assessment_instruction(q_norm) and not options:
            await self._quarantine_assessment(
                job_id, profile, q_norm, kind, screenshot_path
            )
            return

        # --- fuzzy dedup: look for resolved questions with similar text -------
        # Person-scoped (2026-10-26 decision, user-approved): screening
        # questions are candidate facts, and both profiles answer for the
        # same human — an answer given under one profile must carry to the
        # other. Same-profile matches receive a small tie-bonus so a
        # deliberate per-profile override can never be silently shadowed.
        resolved_rows = await self.pool.fetch(
            """
            SELECT id, question, answer, profile
              FROM question_review
             WHERE resolved = TRUE
               AND answer IS NOT NULL
               AND COALESCE(resolved_by, 'human') NOT IN ('auto-fuzzy', 'auto-cascade', 'configured-profile')
            """
        )
        best_ratio = 0.0
        best_score = 0.0
        best_row: Any = None
        TIE_BONUS_SAME_PROFILE = 0.02
        q_lower = q_norm.lower()
        numbers = re.findall(r"\d+(?:\.\d+)?", q_lower)
        for row in resolved_rows:
            other_question = (row["question"] or "").lower()
            if ' '.join(other_question.split()) != ' '.join(q_lower.split()):
                continue
            if re.findall(r"\d+(?:\.\d+)?", other_question) != numbers:
                continue
            ratio = SequenceMatcher(None, q_lower, other_question, autojunk=False).ratio()
            same_profile = row["profile"] == profile
            score = ratio + (TIE_BONUS_SAME_PROFILE if same_profile else 0.0)
            if score > best_score:
                best_score = score
                best_ratio = ratio
                best_row = row

        AUTO_RESOLVE_THRESHOLD = 0.85
        if best_row is not None and best_ratio >= AUTO_RESOLVE_THRESHOLD:
            # Auto-resolve: this question is close enough to one already answered.
            await self.pool.execute(
                """
                INSERT INTO question_review
                    (job_id, profile, question, question_kind, options,
                     screenshot_path, resolved, answer, auto_resolved,
                     resolved_by, times_seen)
                VALUES ($1,$2,$3,$4,$5::jsonb,$6,TRUE,$7,TRUE,'auto-fuzzy',1)
                ON CONFLICT (profile, question) DO UPDATE
                   SET times_seen = question_review.times_seen + 1,
                       resolved = TRUE,
                       answer = EXCLUDED.answer,
                       auto_resolved = TRUE,
                       resolved_by = 'auto-fuzzy',
                       updated_at = now()
                """,
                job_id, profile, q_norm, kind,
                json.dumps(options), screenshot_path, best_row["answer"],
            )
            # Also promote to KB so the answer engine uses it immediately
            # (global row — candidate facts apply to both profiles).
            await self.pool.execute(
                """
                INSERT INTO answer_kb (profile, pattern, answer, priority, source)
                VALUES (NULL, $1, $2, 20, 'auto-fuzzy')
                ON CONFLICT (profile, pattern) DO UPDATE
                   SET answer = EXCLUDED.answer,
                       priority = LEAST(answer_kb.priority, 20),
                       source = 'auto-fuzzy',
                       updated_at = now()
                """,
                q_norm.lower(), best_row["answer"],
            )
            log.info(
                "answer_learn.auto_resolved",
                question=q_norm[:80],
                matched=best_row["question"][:80],
                ratio=round(best_ratio, 3),
                answer=best_row["answer"][:40],
                learned_from_profile=best_row["profile"],
            )
            return  # Do NOT create a pending review row

        # A prior configuration-derived closure is stale if this question needs review again.
        row = await self.pool.fetchrow(
            """
            INSERT INTO question_review
                (job_id, profile, question, question_kind, options, screenshot_path)
            VALUES ($1,$2,$3,$4,$5::jsonb,$6)
            ON CONFLICT (profile, question) DO UPDATE
               SET times_seen = CASE WHEN question_review.resolved_by = 'configured-profile'
                                     THEN 1 ELSE question_review.times_seen + 1 END,
                   job_id = CASE WHEN question_review.resolved_by = 'configured-profile'
                                 THEN EXCLUDED.job_id ELSE question_review.job_id END,
                   resolved = CASE WHEN question_review.resolved_by = 'configured-profile'
                                   THEN FALSE ELSE question_review.resolved END,
                   answer = CASE WHEN question_review.resolved_by = 'configured-profile'
                                 THEN NULL ELSE question_review.answer END,
                   auto_resolved = CASE WHEN question_review.resolved_by = 'configured-profile'
                                        THEN FALSE ELSE question_review.auto_resolved END,
                   resolved_by = NULLIF(question_review.resolved_by, 'configured-profile'),
                   updated_at = now(),
                   options = EXCLUDED.options,
                   screenshot_path = COALESCE(EXCLUDED.screenshot_path,
                                              question_review.screenshot_path)
            RETURNING id, times_seen
            """,
            job_id,
            profile,
            q_norm,
            kind,
            json.dumps(options),
            screenshot_path,
        )
        review_id = row["id"] if row else None

        # Send Interactive Telegram Alert with [#review_id]
        if review_id and row.get("times_seen", 1) == 1:
            try:
                from ..config import AgentConfig, get_settings
                from ..notify.notifier import build_notifier
                settings = get_settings()
                config = AgentConfig.load()
                notifier = build_notifier(
                    telegram_enabled=config.notifications.telegram_enabled,
                    bot_token=settings.telegram_bot_token,
                    chat_id=settings.telegram_chat_id,
                )
                opts_str = " | ".join(str(o) for o in options) if options else "Text Input"
                alert_body = (
                    f"Unanswered Question [#{review_id}]\n"
                    f"Profile: {profile}\n"
                    f"Question: \"{q_norm}\"\n"
                    f"Type: {kind}\n"
                    f"Options: {opts_str}\n\n"
                    "Reply directly to this message with your answer."
                )
                await notifier.send(f"Question Review Required [#{review_id}]", alert_body, level="review")
            except Exception as exc:
                log.warning("telegram_review_alert_failed", error=str(exc)[:150])

        try:
            from ..config import PROJECT_ROOT
            json_file = PROJECT_ROOT / "unresolved_questions.json"
            data = []
            if json_file.exists():
                try:
                    data = json.loads(json_file.read_text(encoding="utf-8"))
                except Exception:
                    data = []
            existing = next((item for item in data if item.get("question") == question.strip()), None)
            if existing:
                existing["times_seen"] = existing.get("times_seen", 1) + 1
            else:
                data.append({
                    "id": review_id,
                    "question": question.strip(),
                    "kind": kind,
                    "options": options,
                    "profile": profile,
                    "job_id": job_id,
                    "times_seen": 1,
                })
            json_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except Exception as exc:
            log.warning("unresolved_json_save_failed", error=str(exc))

    async def pending_reviews(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = await self.pool.fetch(
            """
            SELECT id, profile, question, question_kind, options, times_seen, created_at
              FROM question_review
             WHERE resolved = FALSE
             ORDER BY times_seen DESC, created_at DESC
             LIMIT $1
            """,
            limit,
        )
        return [dict(row) for row in rows]

    @staticmethod
    def _options_key(options) -> tuple:
        """Normalized options for exact-duplicate comparison (pure)."""
        if not options:
            return ()
        if isinstance(options, str):
            import json as _json

            try:
                options = _json.loads(options)
            except Exception:
                return (options.strip().lower(),)
        try:
            return tuple(sorted(str(o).strip().lower() for o in options))
        except TypeError:
            return ()

    async def resolve_review(self, review_id: int, answer: str) -> bool:
        row = await self.pool.fetchrow(
            """
            UPDATE question_review
               SET resolved = TRUE, answer = $2, resolved_by = 'human', updated_at = now()
             WHERE id = $1
            RETURNING profile, question
            """,
            review_id,
            answer,
        )
        if not row:
            return False
        profile = row["profile"]
        question = row["question"]

        # Promote the human answer into the KB as a GLOBAL row (profile=NULL):
        # screening answers are candidate facts (person-scoped answer policy,
        # 2026-10-26), so both profiles answer with the same value on first
        # encounter. Per-profile YAML seeds still win via load_answer_kb
        # ordering.
        await self.pool.execute(
            """
            INSERT INTO answer_kb (profile, pattern, answer, priority, source)
            VALUES (NULL, $1, $2, 10, 'human')
            ON CONFLICT (profile, pattern) DO UPDATE
               SET answer = EXCLUDED.answer,
                   priority = 10,
                   source = 'human',
                   updated_at = now()
            """,
            question.strip().lower(),
            answer,
        )

        # Auto-cascade: find other UNRESOLVED questions (any profile — same
        # human) that are similar enough to auto-answer with the same value.
        unresolved = await self.pool.fetch(
            """
            SELECT id, question, profile
              FROM question_review
             WHERE resolved = FALSE
               AND answer IS NULL
               AND id <> $1
            """,
            review_id,
        )
        AUTO_CASCADE_THRESHOLD = 0.82
        cascaded = 0
        q_lower = question.lower()
        for pending in unresolved:
            if ' '.join((pending["question"] or "").lower().split()) != ' '.join(q_lower.split()):
                continue
            ratio = SequenceMatcher(
                None, q_lower, (pending["question"] or "").lower(), autojunk=False
            ).ratio()
            if ratio >= AUTO_CASCADE_THRESHOLD:
                await self.pool.execute(
                    """
                    UPDATE question_review
                       SET resolved = TRUE,
                           answer = $1,
                           auto_resolved = TRUE,
                           resolved_by = 'auto-cascade',
                           updated_at = now()
                     WHERE id = $2
                    """,
                    answer, pending["id"],
                )
                # Also add to KB (global row — person-scoped answer policy).
                await self.pool.execute(
                    """
                    INSERT INTO answer_kb (profile, pattern, answer, priority, source)
                    VALUES (NULL, $1, $2, 15, 'auto-cascade')
                    ON CONFLICT (profile, pattern) DO UPDATE
                       SET answer = EXCLUDED.answer,
                           priority = LEAST(answer_kb.priority, 15),
                           source = 'auto-cascade',
                           updated_at = now()
                    """,
                    pending["question"].strip().lower(),
                    answer,
                )
                cascaded += 1

        if cascaded:
            log.info(
                "answer_learn.cascade_resolved",
                from_question=question[:80],
                cascaded=cascaded,
                answer=answer[:40],
            )

        # Cross-profile exact duplicates: a VERBATIM identical question
        # (normalized text) with the same kind AND same options is the same
        # widget for the same human. The person-scoped fuzzy cascade above
        # normally covers this too; this block is a defensive catch for rows
        # that arrive between the fetch and the insert.
        try:
            self_row = await self.pool.fetchrow(
                "SELECT question_kind, options FROM question_review WHERE id = $1",
                review_id,
            )
            if self_row is not None:
                cross_rows = await self.pool.fetch(
                    """
                    SELECT id, profile, question, question_kind, options FROM question_review
                     WHERE resolved = FALSE AND profile <> $1 LIMIT 20
                    """,
                    profile,
                )
                q_norm = (question or "").strip().lower()
                self_kind = self_row["question_kind"]
                self_opts = self._options_key(self_row["options"])
                for other in cross_rows:
                    if (other["question"] or "").strip().lower() != q_norm:
                        continue
                    if other["question_kind"] != self_kind:
                        continue
                    if self._options_key(other["options"]) != self_opts:
                        continue
                    await self.pool.execute(
                        """
                        UPDATE question_review
                           SET resolved = TRUE,
                               answer = $1,
                               auto_resolved = TRUE,
                               resolved_by = 'auto-cascade-cross-profile',
                               updated_at = now()
                         WHERE id = $2
                        """,
                        answer, other["id"],
                    )
                    await self.pool.execute(
                        """
                        INSERT INTO answer_kb (profile, pattern, answer, priority, source)
                        VALUES ($1, $2, $3, 15, 'auto-cascade')
                        ON CONFLICT (profile, pattern) DO UPDATE
                           SET answer = EXCLUDED.answer,
                               priority = LEAST(answer_kb.priority, 15),
                               source = 'auto-cascade',
                               updated_at = now()
                        """,
                        other["profile"],
                        (other["question"] or "").strip().lower(),
                        answer,
                    )
                    log.info("answer_learn.cross_profile_cascade",
                             from_profile=profile, to_profile=other["profile"],
                             question=question[:80])
        except Exception as exc:
            log.warning("answer_learn.cross_cascade_failed", error=str(exc)[:150])
        return True

    # ------------------------------------------------------- profile refresh
    async def last_profile_refresh(self, account: str) -> dict[str, Any] | None:
        """The most recent SUCCESSFUL refresh for this account, or None."""
        row = await self.pool.fetchrow(
            """
            SELECT strategy, created_at, last_updated_text,
                   EXTRACT(EPOCH FROM (now() - created_at)) / 3600.0 AS hours_ago
              FROM profile_updates
             WHERE account = $1 AND ok = TRUE
             ORDER BY created_at DESC
             LIMIT 1
            """,
            account,
        )
        return dict(row) if row else None

    async def profile_refresh_due(self, account: str, min_hours_between: int) -> bool:
        """
        Idempotency gate for the daily touch.

        Enforced in SQL rather than in memory because the refresh has three
        independent triggers (the apply run, the standalone cron, and a manual
        CLI call) plus container restarts. Repeatedly editing a profile in one
        day is exactly what Naukri's abuse heuristics look for, so "did we
        already do this?" has to survive process death.
        """
        last = await self.last_profile_refresh(account)
        if last is None:
            return True
        return float(last["hours_ago"] or 0) >= float(min_hours_between)

    async def record_profile_refresh(
        self,
        account: str,
        run_id: int | None,
        *,
        ok: bool,
        strategy: str = "",
        detail: str = "",
        headline_before: str = "",
        headline_after: str = "",
        last_updated_text: str = "",
    ) -> None:
        await self.pool.execute(
            """
            INSERT INTO profile_updates
                (account, run_id, strategy, ok, detail,
                 headline_before, headline_after, last_updated_text)
            VALUES ($1,$2,$3,$4,$5,$6,$7,$8)
            """,
            account,
            run_id,
            strategy,
            ok,
            (detail or "")[:1000],
            (headline_before or "")[:500],
            (headline_after or "")[:500],
            (last_updated_text or "")[:200],
        )

    async def profile_freshness(self) -> list[dict[str, Any]]:
        rows = await self.pool.fetch(
            """
            SELECT account, last_success_at, last_attempt_at, successes, failures
              FROM profile_freshness
             ORDER BY account
            """
        )
        return [dict(row) for row in rows]

    # --------------------------------------------------------------- session
    def _require_session_cipher(self) -> SessionCipher:
        if self.session_cipher is None:
            raise RuntimeError("session encryption is not configured")
        return self.session_cipher

    async def save_session(self, key: str, state: dict[str, Any], ttl_hours: int = 240) -> None:
        cipher = self._require_session_cipher()
        # Keep all cookies, but only retain localStorage origins for supported job
        # platforms so third-party ATS/career sites cannot bloat the session row.
        if isinstance(state.get("origins"), list) and state["origins"]:
            keep = ("naukri.com", "cutshort.io", "wellfound.com", "instahyre.com", "linkedin.com", "hiring.cafe", "google.com")
            state = {
                **state,
                "origins": [
                    o for o in state["origins"]
                    if isinstance(o, dict) and any(k in (o.get("origin") or "").lower() for k in keep)
                ],
            }
        await self.pool.execute(
            """
            INSERT INTO browser_sessions
                (key, state, encrypted_state, key_version, valid_until, updated_at)
            VALUES ($1, NULL, $2, $3, now() + ($4 || ' hours')::interval, now())
            ON CONFLICT (key) DO UPDATE
            SET state = NULL,
                encrypted_state = EXCLUDED.encrypted_state,
                key_version = EXCLUDED.key_version,
                valid_until = EXCLUDED.valid_until,
                updated_at = now()
            """,
            key,
            cipher.encrypt(state),
            cipher.key_version,
            str(ttl_hours),
        )

    async def load_session(self, key: str) -> dict[str, Any] | None:
        row = await self.pool.fetchrow(
            """
            SELECT state, encrypted_state FROM browser_sessions
            WHERE key = $1 AND (valid_until IS NULL OR valid_until > now())
            """,
            key,
        )
        if not row:
            return None

        cipher = self._require_session_cipher()
        encrypted = row["encrypted_state"]
        if encrypted is not None:
            try:
                return cipher.decrypt(bytes(encrypted))
            except SessionDecryptionError:
                log.error("db.session_decryption_failed", session_key=key)
                await self.clear_session(key)
                return None

        # One-time forward migration for legacy plaintext rows. The next write
        # removes the JSONB value, so credentials are not left duplicated.
        legacy = row["state"]
        if legacy is None:
            return None
        state = json.loads(legacy) if isinstance(legacy, str) else dict(legacy)
        await self.save_session(key, state)
        log.info("db.session_encrypted", session_key=key)
        return state


    async def clear_session(self, key: str) -> None:
        await self.pool.execute("DELETE FROM browser_sessions WHERE key = $1", key)

    # ---------------------------------------------------------- platform state
    async def platform_pause_reason(self, account: str, platform: str) -> str | None:
        try:
            row = await self._fetchrow_with_retry(
                """
                SELECT reason FROM platform_state
                WHERE account = $1 AND platform = $2 AND paused = TRUE
                """,
                account,
                platform,
            )
            return str(row["reason"] or "operator intervention required") if row else None
        except Exception as exc:
            log.warning("db.platform_pause_reason_failed", error=str(exc), platform=platform)
            return None

    async def platform_pause_age_hours(self, account: str, platform: str) -> float | None:
        """Hours since the platform was paused; None when not paused. Never raises."""
        try:
            row = await self._fetchrow_with_retry(
                """
                SELECT EXTRACT(EPOCH FROM (now() - paused_at)) / 3600.0 AS age_h
                  FROM platform_state
                 WHERE account = $1 AND platform = $2 AND paused = TRUE
                """,
                account,
                platform,
            )
            if not row or row["age_h"] is None:
                return None
            return float(row["age_h"])
        except Exception as exc:
            log.warning("db.platform_pause_age_failed", error=str(exc), platform=platform)
            return None

    async def prune_audit_data(self, keep_days: int = 30) -> int:
        """Delete audit records older than keep_days. Returns count deleted."""
        try:
            status = await self.pool.execute(
                "DELETE FROM run_audits WHERE scraped_at < now() - ($1 || ' days')::interval",
                str(keep_days),
            )
            deleted = int(status.rsplit(" ", 1)[-1]) if status else 0
            log.info("db.audit_pruned", deleted=deleted)
            return deleted
        except Exception as exc:
            log.warning("db.audit_prune_failed", error=str(exc)[:120])
            return 0

    async def pause_platform(self, account: str, platform: str, reason: str) -> None:
        await self.pool.execute(
            """
            INSERT INTO platform_state
                (account, platform, paused, reason, paused_at, updated_at)
            VALUES ($1, $2, TRUE, $3, now(), now())
            ON CONFLICT (account, platform) DO UPDATE
            SET paused = TRUE,
                reason = EXCLUDED.reason,
                paused_at = now(),
                updated_at = now()
            """,
            account,
            platform,
            reason[:500],
        )

    async def resume_platform(self, account: str, platform: str) -> None:
        await self.pool.execute(
            """
            INSERT INTO platform_state (account, platform, paused, updated_at)
            VALUES ($1, $2, FALSE, now())
            ON CONFLICT (account, platform) DO UPDATE
            SET paused = FALSE, reason = NULL, paused_at = NULL, updated_at = now()
            """,
            account,
            platform,
        )

    # ----------------------------------------------------------------- stats
    async def summary(self) -> dict[str, Any]:
        row = await self.pool.fetchrow(
            """
            SELECT
              (SELECT count(*) FROM applications WHERE status = 'applied') AS total_applied,
              (SELECT count(*) FROM applications WHERE status = 'failed') AS total_failed,
              (SELECT count(*) FROM applications WHERE status = 'skipped') AS total_skipped,
              (SELECT count(*) FROM jobs) AS total_jobs,
              (SELECT count(*) FROM question_review WHERE resolved = FALSE) AS pending_reviews,
              (SELECT max(finished_at) FROM runs WHERE status <> 'running') AS last_run_at
            """
        )
        data = dict(row or {})
        data["fetched_at"] = datetime.now(UTC).isoformat()
        return data

    async def prune_stale_data(self, keep_days: int = 30) -> dict[str, int]:
        """Prune old run events and expired sessions to keep database lean."""
        deleted_events = await self.pool.execute(
            "DELETE FROM run_events WHERE created_at < now() - ($1 || ' days')::interval",
            str(keep_days),
        )
        deleted_sessions = await self.pool.execute(
            "DELETE FROM browser_sessions WHERE valid_until < now()"
        )
        log.info("db.pruned", events=deleted_events, sessions=deleted_sessions)
        return {"events": deleted_events, "sessions": deleted_sessions}

    # ----------------------------------------------------------- match scores
    async def cached_match_score(
        self, job_id: str, platform: str = "naukri"
    ) -> dict[str, Any] | None:
        """Return a cached match score if fetched within the last 24 hours."""
        row = await self.pool.fetchrow(
            """
            SELECT keyskills_score, experience_match, overall_score
              FROM match_scores
             WHERE job_id = $1
               AND platform = $2
               AND fetched_at > now() - interval '24 hours'
            """,
            job_id,
            platform,
        )
        return dict(row) if row else None

    async def cache_match_score(
        self,
        job_id: str,
        keyskills_score: int,
        experience_match: bool,
        overall_score: int,
        platform: str = "naukri",
    ) -> None:
        """Persist a match score result to the cache table."""
        try:
            await self.pool.execute(
                """
                INSERT INTO match_scores
                    (job_id, platform, keyskills_score, experience_match, overall_score, fetched_at)
                VALUES ($1, $2, $3, $4, $5, now())
                ON CONFLICT (job_id, platform) DO UPDATE
                   SET keyskills_score = EXCLUDED.keyskills_score,
                       experience_match = EXCLUDED.experience_match,
                       overall_score = EXCLUDED.overall_score,
                       fetched_at = now()
                """,
                job_id, platform, keyskills_score, experience_match, overall_score,
            )
        except Exception as exc:  # pragma: no cover - cache must not raise
            log.warning("db.match_score_cache_failed", error=str(exc)[:120])

    # ------------------------------------------------------------ analytics
    async def daily_stats(self, days: int = 7) -> list[dict[str, Any]]:
        """Per-day, per-account breakdown for the stats CLI."""
        rows = await self.pool.fetch(
            """
            SELECT (created_at AT TIME ZONE 'Asia/Kolkata')::date AS day,
                   account,
                   count(*) FILTER (WHERE status = 'applied')      AS applied,
                   count(*) FILTER (WHERE status = 'failed')       AS failed,
                   count(*) FILTER (WHERE status = 'skipped')      AS skipped,
                   count(*) FILTER (WHERE status = 'needs_review') AS needs_review
              FROM applications
             WHERE created_at > now() - ($1 || ' days')::interval
             GROUP BY 1, 2
             ORDER BY 1 DESC, 2
            """,
            str(days),
        )
        return [dict(row) for row in rows]

    async def success_rate(self, days: int = 7) -> dict[str, Any]:
        """Overall success metrics for the requested window."""
        row = await self.pool.fetchrow(
            """
            SELECT
                count(*) FILTER (WHERE status = 'applied')      AS applied,
                count(*) FILTER (WHERE status = 'failed')       AS failed,
                count(*) FILTER (WHERE status = 'needs_review') AS needs_review,
                count(*) FILTER (WHERE status = 'skipped')      AS skipped,
                count(*) FILTER (
                    WHERE status = 'skipped'
                    AND reason = 'low_match_score'
                )                                               AS skipped_by_score
              FROM applications
             WHERE created_at > now() - ($1 || ' days')::interval
            """,
            str(days),
        )
        data = dict(row or {})
        total = (data.get("applied") or 0) + (data.get("failed") or 0) + (data.get("needs_review") or 0)
        data["success_rate_pct"] = round(100 * (data.get("applied") or 0) / total, 1) if total else 0.0
        data["days"] = days
        return data

    async def top_unanswered(self, limit: int = 10) -> list[dict[str, Any]]:
        """Most-seen unresolved screening questions — your action list."""
        rows = await self.pool.fetch(
            """
            SELECT id, profile, question, question_kind, options, times_seen
              FROM question_review
             WHERE resolved = FALSE
             ORDER BY times_seen DESC, created_at DESC
             LIMIT $1
            """,
            limit,
        )
        return [dict(row) for row in rows]

    async def answer_coverage(self) -> dict[str, Any]:
        """What fraction of screening questions the KB covers, and dead-weight entries."""
        total_questions = await self.pool.fetchval(
            "SELECT count(*) FROM question_review"
        ) or 0
        resolved = await self.pool.fetchval(
            "SELECT count(*) FROM question_review WHERE resolved = TRUE"
        ) or 0
        pending = await self.pool.fetchval(
            "SELECT count(*) FROM question_review WHERE resolved = FALSE"
        ) or 0
        kb_entries = await self.pool.fetchval(
            "SELECT count(*) FROM answer_kb"
        ) or 0
        zero_hit_entries = await self.pool.fetchval(
            "SELECT count(*) FROM answer_kb WHERE hits = 0"
        ) or 0
        auto_resolved = await self.pool.fetchval(
            "SELECT count(*) FROM question_review WHERE auto_resolved = TRUE"
        ) or 0
        return {
            "total_questions": total_questions,
            "resolved": resolved,
            "pending": pending,
            "auto_resolved": auto_resolved,
            "coverage_pct": round(100 * resolved / total_questions, 1) if total_questions else 0.0,
            "kb_entries": kb_entries,
            "zero_hit_kb_entries": zero_hit_entries,
        }

    async def answer_hit_report(
        self, profile: str | None = None, limit: int = 50
    ) -> list[dict[str, Any]]:
        """
        KB entries sorted by hit count (desc). Entries with zero hits are dead
        weight — the operator can safely remove them from config.yaml.
        """
        rows = await self.pool.fetch(
            """
            SELECT pattern, answer, source, hits, priority, updated_at
              FROM answer_kb
             WHERE ($1::text IS NULL OR profile = $1 OR profile IS NULL)
             ORDER BY hits DESC, priority, length(pattern) DESC
             LIMIT $2
            """,
            profile, limit,
        )
        return [dict(row) for row in rows]

    # ------------------------------------------------------------ cold emails
    async def has_emailed(self, email: str, within_days: int = 60) -> bool:
        """Check if we have pitched this recruiter within the last N days (default: 60 days)."""
        clean_email = (email or "").strip().lower()
        if not clean_email:
            return False
        val = await self.pool.fetchval(
            """
            SELECT 1 FROM contacted_recruiters
             WHERE email = $1
               AND contacted_at >= now() - ($2 * interval '1 day')
            """,
            clean_email,
            within_days,
        )
        return val is not None

    async def count_contacted_today(self) -> int:
        """Count recruiters emailed today in Asia/Kolkata calendar day (for daily cap)."""
        val = await self.pool.fetchval(
            """
            SELECT count(*) FROM contacted_recruiters
             WHERE (contacted_at AT TIME ZONE 'Asia/Kolkata')::date
                   = (now() AT TIME ZONE 'Asia/Kolkata')::date
            """
        )
        return int(val or 0)

    async def reserve_outbox_email(
        self,
        email: str,
        role_pitched: str,
        post_url: str,
        message_id: str,
        *,
        daily_limit: int = 20,
        dedupe_days: int = 60,
    ) -> tuple[int | None, str]:
        """Atomically reserve recipient + daily IST quota before SMTP submission.

        Uses a transaction-scoped advisory lock so concurrent campaign runs cannot
        exceed daily_limit or double-send to the same recruiter.
        Returns (outbox_id, 'reserved') or (None, reason).
        """
        clean_email = (email or "").strip().lower()
        if not clean_email:
            return None, "empty_email"
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT pg_advisory_xact_lock(hashtext('linkedin_smtp_outbox'))")
                recent = await conn.fetchval(
                    """
                    SELECT 1 FROM contacted_recruiters
                     WHERE lower(email) = $1
                       AND contacted_at >= now() - ($2::int || ' days')::interval
                     LIMIT 1
                    """,
                    clean_email,
                    dedupe_days,
                )
                if recent is not None:
                    return None, "already_contacted"
                active = await conn.fetchval(
                    """
                    SELECT status FROM linkedin_email_outbox
                     WHERE lower(email) = $1
                       AND status IN ('SENDING', 'SMTP_ACCEPTED', 'DELIVERY_UNKNOWN')
                     LIMIT 1
                    """,
                    clean_email,
                )
                if active is not None:
                    return None, f"outbox_{str(active).lower()}"
                used_today = await conn.fetchval(
                    """
                    SELECT count(*) FROM linkedin_email_outbox
                     WHERE ist_date = (now() AT TIME ZONE 'Asia/Kolkata')::date
                       AND status IN ('SENDING', 'SMTP_ACCEPTED', 'DELIVERY_UNKNOWN')
                    """
                )
                if int(used_today or 0) >= daily_limit:
                    return None, "daily_quota_exhausted"
                outbox_id = await conn.fetchval(
                    """
                    INSERT INTO linkedin_email_outbox
                        (email, message_id, role_pitched, post_url, status, reserved_at)
                    VALUES ($1, $2, $3, $4, 'SENDING', now())
                    RETURNING id
                    """,
                    clean_email,
                    message_id,
                    role_pitched,
                    post_url[:1000],
                )
                return int(outbox_id), "reserved"

    async def finalize_outbox_email(
        self,
        outbox_id: int,
        status: str,
        error_detail: str = "",
    ) -> None:
        """Transition a SENDING outbox row to SMTP_ACCEPTED, DELIVERY_UNKNOWN, or REJECTED."""
        if status not in ("SMTP_ACCEPTED", "DELIVERY_UNKNOWN", "REJECTED"):
            raise ValueError(f"Invalid outbox final status: {status}")
        await self.pool.execute(
            """
            UPDATE linkedin_email_outbox
               SET status = $2,
                   error_detail = $3,
                   sent_at = CASE WHEN $2 = 'SMTP_ACCEPTED' THEN now() ELSE sent_at END,
                   updated_at = now()
             WHERE id = $1
            """,
            outbox_id,
            status,
            (error_detail or "")[:500],
        )

    async def mark_stale_outbox_unknown(self, stale_minutes: int = 15) -> int:
        """Crash recovery: move stuck SENDING rows to DELIVERY_UNKNOWN (never auto-resend)."""
        res = await self.pool.execute(
            """
            UPDATE linkedin_email_outbox
               SET status = 'DELIVERY_UNKNOWN',
                   error_detail = 'stale SENDING reservation moved to DELIVERY_UNKNOWN on recovery',
                   updated_at = now()
             WHERE status = 'SENDING'
               AND reserved_at < now() - ($1::int || ' minutes')::interval
            """,
            stale_minutes,
        )
        try:
            return int(str(res).split()[-1])
        except Exception:
            return 0

    async def record_contacted_recruiter(
        self, email: str, role_pitched: str, snippet: str = "", post_url: str = ""
    ) -> None:
        """Log a successful cold email."""
        clean_email = (email or "").strip().lower()
        if not clean_email:
            return
        await self.pool.execute(
            """
            INSERT INTO contacted_recruiters (email, role_pitched, post_snippet, post_url)
            VALUES ($1, $2, $3, $4)
            ON CONFLICT (email) DO UPDATE
               SET role_pitched = EXCLUDED.role_pitched,
                   post_snippet = COALESCE(EXCLUDED.post_snippet, contacted_recruiters.post_snippet),
                   post_url = COALESCE(EXCLUDED.post_url, contacted_recruiters.post_url),
                   contacted_at = now()
            """,
            clean_email,
            role_pitched,
            snippet[:500],
            post_url[:1000],
        )

    async def recent_contacts(self, days: int = 30) -> list[dict]:
        """Contacted recruiters (for reply detection), newest first."""
        rows = await self.pool.fetch(
            """
            SELECT email, role_pitched, contacted_at, replied, replied_at
              FROM contacted_recruiters
             WHERE contacted_at >= now() - ($1 * interval '1 day')
             ORDER BY contacted_at DESC
            """,
            days,
        )
        return [dict(row) for row in rows]

    async def mark_replied(self, email: str, subject: str = "",
                           snippet: str = "", replied_at: Any | None = None) -> None:
        """Record an inbound recruiter reply (idempotent per email)."""
        clean_email = (email or "").strip().lower()
        if not clean_email:
            return
        await self.pool.execute(
            """
            UPDATE contacted_recruiters
               SET replied = TRUE,
                   replied_at = COALESCE($2, now()),
                   reply_subject = COALESCE(NULLIF($3, ''), reply_subject),
                   reply_snippet = COALESCE(NULLIF($4, ''), reply_snippet)
             WHERE email = $1
            """,
            clean_email,
            replied_at,
            (subject or "")[:200],
            (snippet or "")[:500],
        )

    async def close(self) -> None:
        """Closes the underlying asyncpg connection pool."""
        from .pool import close_pool
        await close_pool()
