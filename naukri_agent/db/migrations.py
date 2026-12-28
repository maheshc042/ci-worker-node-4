"""
Schema management.

Design decision: forward-only, idempotent SQL applied at startup, tracked in
`naukri.schema_migrations`. A full migration framework (Alembic) is overkill for
a single-service agent, but blindly running `CREATE TABLE IF NOT EXISTS` loses
the ability to evolve columns. The version table gives us both: cheap and
ordered.

All objects live in the `naukri` schema so the agent never collides with
application or `neon_auth` tables in the same Neon database.
"""

from __future__ import annotations

import asyncpg

from ..config import get_settings
from ..logging_setup import get_logger
from .pool import get_pool

log = get_logger(__name__)

MIGRATIONS: list[tuple[str, str]] = [
    (
        "0001_core_tables",
        """
        CREATE TABLE IF NOT EXISTS jobs (
            job_id           TEXT PRIMARY KEY,
            title            TEXT NOT NULL,
            company          TEXT NOT NULL DEFAULT '',
            url              TEXT NOT NULL,
            location         TEXT NOT NULL DEFAULT '',
            experience_text  TEXT NOT NULL DEFAULT '',
            salary_text      TEXT NOT NULL DEFAULT '',
            posted_text      TEXT NOT NULL DEFAULT '',
            rating           NUMERIC(3,1),
            tags             TEXT[] NOT NULL DEFAULT '{}',
            min_experience   NUMERIC(4,1),
            max_experience   NUMERIC(4,1),
            min_salary_lpa   NUMERIC(6,2),
            posted_days_ago  INTEGER,
            is_walkin        BOOLEAN NOT NULL DEFAULT FALSE,
            source_keyword   TEXT NOT NULL DEFAULT '',
            first_seen_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
            last_seen_at     TIMESTAMPTZ NOT NULL DEFAULT now()
        );

        CREATE TABLE IF NOT EXISTS runs (
            id              BIGSERIAL PRIMARY KEY,
            mode            TEXT NOT NULL DEFAULT 'manual',
            status          TEXT NOT NULL DEFAULT 'running',
            profiles        TEXT[] NOT NULL DEFAULT '{}',
            started_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
            finished_at     TIMESTAMPTZ,
            duration_s      INTEGER,
            stats           JSONB NOT NULL DEFAULT '{}'::jsonb,
            error           TEXT
        );

        CREATE TABLE IF NOT EXISTS applications (
            id               BIGSERIAL PRIMARY KEY,
            job_id           TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,
            run_id           BIGINT REFERENCES runs(id) ON DELETE SET NULL,
            profile          TEXT NOT NULL,
            status           TEXT NOT NULL,
            reason           TEXT,
            detail           TEXT,
            attempts         INTEGER NOT NULL DEFAULT 1,
            questions_answered INTEGER NOT NULL DEFAULT 0,
            screenshot_path  TEXT,
            created_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE (job_id, profile)
        );

        CREATE INDEX IF NOT EXISTS applications_status_idx ON applications(status);
        CREATE INDEX IF NOT EXISTS applications_created_idx ON applications(created_at DESC);
        CREATE INDEX IF NOT EXISTS applications_run_idx ON applications(run_id);

        CREATE TABLE IF NOT EXISTS run_events (
            id          BIGSERIAL PRIMARY KEY,
            run_id      BIGINT REFERENCES runs(id) ON DELETE CASCADE,
            level       TEXT NOT NULL DEFAULT 'info',
            event       TEXT NOT NULL,
            job_id      TEXT,
            profile     TEXT,
            payload     JSONB NOT NULL DEFAULT '{}'::jsonb,
            created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
        );

        CREATE INDEX IF NOT EXISTS run_events_run_idx ON run_events(run_id, created_at);
        """,
    ),
    (
        "0002_answers_and_review",
        """
        -- Knowledge base for screening questions. `pattern` is matched
        -- case-insensitively as a substring, then as a regex if it compiles.
        CREATE TABLE IF NOT EXISTS answer_kb (
            id          BIGSERIAL PRIMARY KEY,
            profile     TEXT,                       -- NULL = applies to all profiles
            pattern     TEXT NOT NULL,
            answer      TEXT NOT NULL,
            priority    INTEGER NOT NULL DEFAULT 100,
            hits        INTEGER NOT NULL DEFAULT 0,
            updated_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE (profile, pattern)
        );

        -- Questions the agent could not answer confidently. The run skips the
        -- job and a human fills `answer` here; the next run picks it up.
        CREATE TABLE IF NOT EXISTS question_review (
            id            BIGSERIAL PRIMARY KEY,
            job_id        TEXT,
            profile       TEXT NOT NULL,
            question      TEXT NOT NULL,
            question_kind TEXT NOT NULL DEFAULT 'unknown',
            options       JSONB NOT NULL DEFAULT '[]'::jsonb,
            screenshot_path TEXT,
            times_seen    INTEGER NOT NULL DEFAULT 1,
            resolved      BOOLEAN NOT NULL DEFAULT FALSE,
            answer        TEXT,
            created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE (profile, question)
        );
        """,
    ),
    (
        "0003_session_state",
        """
        -- Playwright storage_state (cookies + localStorage) persisted in the DB
        -- so a stateless container keeps the Naukri login across restarts.
        CREATE TABLE IF NOT EXISTS browser_sessions (
            key         TEXT PRIMARY KEY,
            state       JSONB NOT NULL,
            valid_until TIMESTAMPTZ,
            updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        """,
    ),
    (
        "0004_daily_counter_view",
        """
        CREATE OR REPLACE VIEW daily_application_counts AS
        SELECT (created_at AT TIME ZONE 'Asia/Kolkata')::date AS day,
               profile,
               count(*) FILTER (WHERE status = 'applied') AS applied,
               count(*) FILTER (WHERE status = 'failed') AS failed,
               count(*) FILTER (WHERE status = 'skipped') AS skipped
        FROM applications
        GROUP BY 1, 2;
        """,
    ),
    (
        "0005_multi_account",
        """
        -- Two Naukri logins, each with its own resume, share this database.
        -- Without an account column the daily cap was global: account A's
        -- applications consumed account B's budget, and the two accounts could
        -- not be reported on separately.
        ALTER TABLE applications ADD COLUMN IF NOT EXISTS account TEXT NOT NULL DEFAULT 'primary';
        ALTER TABLE runs         ADD COLUMN IF NOT EXISTS account TEXT NOT NULL DEFAULT 'primary';
        ALTER TABLE run_events   ADD COLUMN IF NOT EXISTS account TEXT;

        CREATE INDEX IF NOT EXISTS applications_account_created_idx
            ON applications(account, created_at DESC);
        CREATE INDEX IF NOT EXISTS applications_account_status_idx
            ON applications(account, status);
        CREATE INDEX IF NOT EXISTS runs_account_idx ON runs(account, started_at DESC);

        -- The view gains a column, so CREATE OR REPLACE is not enough.
        DROP VIEW IF EXISTS daily_application_counts;
        CREATE VIEW daily_application_counts AS
        SELECT (created_at AT TIME ZONE 'Asia/Kolkata')::date AS day,
               account,
               profile,
               count(*) FILTER (WHERE status = 'applied') AS applied,
               count(*) FILTER (WHERE status = 'failed') AS failed,
               count(*) FILTER (WHERE status = 'skipped') AS skipped,
               count(*) FILTER (WHERE status = 'needs_review') AS needs_review
        FROM applications
        GROUP BY 1, 2, 3;
        """,
    ),
    (
        "0006_profile_updates",
        """
        -- Daily profile refresh log. Naukri ranks recruiter-search results by
        -- "profile last updated", so the agent touches the profile once a day.
        --
        -- This table is the idempotency guard: `min_hours_between` is enforced
        -- by querying the last successful row, so three runs in one day still
        -- produce exactly one profile edit and a container restart cannot
        -- double-touch (repeated edits in one day is what Naukri flags).
        CREATE TABLE IF NOT EXISTS profile_updates (
            id            BIGSERIAL PRIMARY KEY,
            account       TEXT NOT NULL,
            run_id        BIGINT REFERENCES runs(id) ON DELETE SET NULL,
            strategy      TEXT NOT NULL DEFAULT '',
            ok            BOOLEAN NOT NULL DEFAULT FALSE,
            detail        TEXT,
            headline_before TEXT,
            headline_after  TEXT,
            last_updated_text TEXT,
            created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
        );

        -- The hot query is "last successful refresh for this account".
        CREATE INDEX IF NOT EXISTS profile_updates_account_idx
            ON profile_updates(account, ok, created_at DESC);

        -- run_events gained an `account` column in 0005 but nothing wrote to it,
        -- so per-account log filtering silently returned nothing.
        CREATE INDEX IF NOT EXISTS run_events_account_idx
            ON run_events(account, created_at DESC);

        CREATE OR REPLACE VIEW profile_freshness AS
        SELECT account,
               max(created_at) FILTER (WHERE ok) AS last_success_at,
               max(created_at)                   AS last_attempt_at,
               count(*) FILTER (WHERE ok)        AS successes,
               count(*) FILTER (WHERE NOT ok)    AS failures
        FROM profile_updates
        GROUP BY account;
        """,
    ),
    (
        "0007_answer_learning",
        """
        -- Self-learning answer system: track where KB entries came from, and
        -- whether review resolutions were auto-resolved by fuzzy matching.
        ALTER TABLE answer_kb ADD COLUMN IF NOT EXISTS source TEXT NOT NULL DEFAULT 'yaml';
        ALTER TABLE answer_kb ADD COLUMN IF NOT EXISTS auto_resolved_from INTEGER;

        ALTER TABLE question_review ADD COLUMN IF NOT EXISTS auto_resolved BOOLEAN NOT NULL DEFAULT FALSE;
        ALTER TABLE question_review ADD COLUMN IF NOT EXISTS resolved_by TEXT;

        -- Index for finding similar unresolved questions during auto-resolve.
        CREATE INDEX IF NOT EXISTS question_review_unresolved_idx
            ON question_review(resolved, profile);
        """,
    ),
    (
        "0008_stats_and_match_score",
        """
        -- Weekly application counts view for the stats CLI.
        CREATE OR REPLACE VIEW weekly_application_counts AS
        SELECT date_trunc('week', created_at AT TIME ZONE 'Asia/Kolkata')::date AS week_start,
               account,
               profile,
               count(*) FILTER (WHERE status = 'applied') AS applied,
               count(*) FILTER (WHERE status = 'failed') AS failed,
               count(*) FILTER (WHERE status = 'skipped') AS skipped,
               count(*) FILTER (WHERE status = 'needs_review') AS needs_review
        FROM applications
        GROUP BY 1, 2, 3;

        -- Match score cache: avoids re-fetching scores for jobs we have seen.
        CREATE TABLE IF NOT EXISTS match_scores (
            job_id          TEXT PRIMARY KEY REFERENCES jobs(job_id) ON DELETE CASCADE,
            keyskills_score INTEGER NOT NULL DEFAULT 0,
            experience_match BOOLEAN NOT NULL DEFAULT FALSE,
            overall_score   INTEGER NOT NULL DEFAULT 0,
            fetched_at      TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        """,
    ),
    (
        "0009_cold_email_tracking",
        """
        -- Tracks recruiters we have cold-emailed to prevent duplicate spam.
        CREATE TABLE IF NOT EXISTS contacted_recruiters (
            email TEXT PRIMARY KEY,
            role_pitched TEXT NOT NULL,
            post_snippet TEXT,
            contacted_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        """,
    ),
    (
        "0010_linkedin_post_url",
        """
        -- Adds post_url column to contacted_recruiters table.
        ALTER TABLE contacted_recruiters ADD COLUMN IF NOT EXISTS post_url TEXT;
        """,
    ),
    (
        "0011_multi_platform",
        """
        -- Add platform tracking to keep Naukri, Instahyre, and Cutshort separate
        ALTER TABLE jobs ADD COLUMN IF NOT EXISTS platform TEXT NOT NULL DEFAULT 'naukri';
        ALTER TABLE applications ADD COLUMN IF NOT EXISTS platform TEXT NOT NULL DEFAULT 'naukri';

        -- Drop the old unique constraint and create a new one that includes the platform
        ALTER TABLE applications DROP CONSTRAINT IF EXISTS applications_job_id_profile_key;
        ALTER TABLE applications ADD CONSTRAINT applications_job_id_profile_platform_key UNIQUE (job_id, profile, platform);

        -- Add indexes for fast querying by platform
        CREATE INDEX IF NOT EXISTS applications_platform_idx ON applications(platform, created_at DESC);
        CREATE INDEX IF NOT EXISTS jobs_platform_idx ON jobs(platform, last_seen_at DESC);
        """
    ),
    (
        "0012_encrypted_sessions_and_platform_state",
        """
        -- Keep the legacy JSONB column temporarily so existing sessions can be
        -- encrypted on first read without forcing every account to log in again.
        ALTER TABLE browser_sessions ALTER COLUMN state DROP NOT NULL;
        ALTER TABLE browser_sessions ADD COLUMN IF NOT EXISTS encrypted_state BYTEA;
        ALTER TABLE browser_sessions ADD COLUMN IF NOT EXISTS key_version INTEGER;

        CREATE TABLE IF NOT EXISTS platform_state (
            account     TEXT NOT NULL,
            platform    TEXT NOT NULL,
            paused      BOOLEAN NOT NULL DEFAULT FALSE,
            reason      TEXT,
            paused_at   TIMESTAMPTZ,
            updated_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
            PRIMARY KEY (account, platform)
        );
        """,
    ),
    (
        "0013_platform_identity_and_submission_evidence",
        """
        -- A provider's job ID is unique only within that provider. Replace the
        -- original global identity with a platform-aware key before additional
        -- adapters can be enabled.
        ALTER TABLE match_scores ADD COLUMN IF NOT EXISTS platform TEXT NOT NULL DEFAULT 'naukri';
        ALTER TABLE applications ADD COLUMN IF NOT EXISTS confirmation_type TEXT;
        ALTER TABLE applications ADD COLUMN IF NOT EXISTS confirmation_evidence TEXT;
        ALTER TABLE applications ADD COLUMN IF NOT EXISTS submitted_at TIMESTAMPTZ;

        UPDATE applications
           SET submitted_at = created_at
         WHERE status = 'applied' AND submitted_at IS NULL;

        ALTER TABLE applications DROP CONSTRAINT IF EXISTS applications_job_id_fkey;
        ALTER TABLE match_scores DROP CONSTRAINT IF EXISTS match_scores_job_id_fkey;
        ALTER TABLE jobs DROP CONSTRAINT IF EXISTS jobs_pkey;
        ALTER TABLE jobs ADD CONSTRAINT jobs_pkey PRIMARY KEY (job_id, platform);

        ALTER TABLE match_scores DROP CONSTRAINT IF EXISTS match_scores_pkey;
        ALTER TABLE match_scores ADD CONSTRAINT match_scores_pkey PRIMARY KEY (job_id, platform);
        ALTER TABLE applications ADD CONSTRAINT applications_job_platform_fkey
            FOREIGN KEY (job_id, platform) REFERENCES jobs(job_id, platform) ON DELETE CASCADE;
        ALTER TABLE match_scores ADD CONSTRAINT match_scores_job_platform_fkey
            FOREIGN KEY (job_id, platform) REFERENCES jobs(job_id, platform) ON DELETE CASCADE;

        CREATE INDEX IF NOT EXISTS applications_account_submitted_idx
            ON applications(account, submitted_at DESC) WHERE submitted_at IS NOT NULL;
        """,
    ),
    (
        "0014_account_scoped_application_identity",
        """
        -- Separate application histories for multiple candidate accounts while
        -- preserving platform-aware job identity.
        ALTER TABLE applications
            DROP CONSTRAINT IF EXISTS applications_job_id_profile_platform_key;
        ALTER TABLE applications
            DROP CONSTRAINT IF EXISTS applications_job_id_profile_key;
        ALTER TABLE applications
            ADD CONSTRAINT applications_job_profile_platform_account_key
            UNIQUE (job_id, profile, platform, account);
        CREATE INDEX IF NOT EXISTS applications_dedupe_idx
            ON applications(account, platform, created_at DESC, job_id);
        """,
    ),
    (
        "0015_rank_score_and_post_apply_outcomes",
        """
        -- Learning-loop foundation: persist the ranking score that selected each
        -- job, and track what recruiters did AFTER the apply (callback,
        -- interview, offer...). Joining the two is what calibrates weights.
        ALTER TABLE applications ADD COLUMN IF NOT EXISTS rank_score NUMERIC(5,2);

        CREATE TABLE IF NOT EXISTS application_outcomes (
            job_id      TEXT NOT NULL,
            profile     TEXT NOT NULL,
            platform    TEXT NOT NULL DEFAULT 'naukri',
            account     TEXT NOT NULL DEFAULT 'primary',
            outcome     TEXT NOT NULL,
            source      TEXT NOT NULL DEFAULT 'manual',
            note        TEXT,
            recorded_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
            PRIMARY KEY (job_id, profile, platform, account)
        );
        CREATE INDEX IF NOT EXISTS application_outcomes_outcome_idx
            ON application_outcomes(outcome, recorded_at DESC);
        """,
    ),
    (
        "0016_answer_kb_nullsafe_dedupe",
        """
        -- Global KB rows (profile IS NULL) never matched the plain
        -- UNIQUE (profile, pattern) constraint (NULLs are distinct), so every
        -- seed re-inserted them: 237 copies of core patterns, 30k junk rows.
        -- Dedupe (merging hits), then enforce NULL-safe uniqueness so the
        -- seed upsert actually fires.
        UPDATE answer_kb keep
           SET hits = keep.hits + COALESCE(
               (SELECT sum(dup.hits) FROM answer_kb dup
                 WHERE dup.id > keep.id
                   AND dup.profile IS NOT DISTINCT FROM keep.profile
                   AND dup.pattern = keep.pattern), 0)
          FROM (SELECT min(id) AS id FROM answer_kb GROUP BY profile, pattern) first
         WHERE keep.id = first.id;

        DELETE FROM answer_kb a
         USING answer_kb b
         WHERE a.id > b.id
           AND a.profile IS NOT DISTINCT FROM b.profile
           AND a.pattern = b.pattern;

        ALTER TABLE answer_kb DROP CONSTRAINT IF EXISTS answer_kb_profile_pattern_key;
        ALTER TABLE answer_kb
            ADD CONSTRAINT answer_kb_profile_pattern_key
            UNIQUE NULLS NOT DISTINCT (profile, pattern);
        """,
    ),
    (
        "0017_sidekick_dispatch_queue",
        """
        -- Transactional outbox for the Sidekick handoff (contract v1).
        -- Producers: any platform outcome recorded as EXTERNAL.
        -- Consumer: ExternalJobDispatcher POSTs rows to Sidekick /apply.
        CREATE TABLE IF NOT EXISTS external_dispatch_queue (
            id              BIGSERIAL PRIMARY KEY,
            job_id          TEXT NOT NULL UNIQUE,
            url             TEXT NOT NULL,
            company         TEXT NOT NULL DEFAULT '',
            title           TEXT NOT NULL DEFAULT '',
            platform        TEXT NOT NULL DEFAULT '',
            profile         TEXT NOT NULL DEFAULT '',
            account         TEXT NOT NULL DEFAULT '',
            source_metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
            status          TEXT NOT NULL DEFAULT 'pending',
            attempts        INTEGER NOT NULL DEFAULT 0,
            last_error      TEXT,
            next_retry_at   TIMESTAMPTZ,
            created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
            dispatched_at   TIMESTAMPTZ
        );

        CREATE INDEX IF NOT EXISTS idx_dispatch_status
            ON external_dispatch_queue(status, created_at);
        CREATE INDEX IF NOT EXISTS idx_dispatch_job
            ON external_dispatch_queue(job_id);
        """,
    ),
    (
        "0018_recruiter_reply_tracking",
        """
        -- Reply detection for cold outreach (interview convertibility loop).
        -- The IMAP checker marks rows when a contacted recruiter writes back;
        -- unmarked rows with fresh inbound mail are "new replies" to alert on.
        ALTER TABLE contacted_recruiters
            ADD COLUMN IF NOT EXISTS replied BOOLEAN NOT NULL DEFAULT FALSE,
            ADD COLUMN IF NOT EXISTS replied_at TIMESTAMPTZ,
            ADD COLUMN IF NOT EXISTS reply_subject TEXT,
            ADD COLUMN IF NOT EXISTS reply_snippet TEXT;
        CREATE INDEX IF NOT EXISTS idx_contacted_replied
            ON contacted_recruiters(replied, contacted_at DESC);
        """,
    ),
    (
        "0019_job_description_snippet",
        """
        -- Persist a truncated card/JD snippet per job so filter audits can
        -- replay description-level gates offline (Oct 2026: description
        -- rejects were invisible to every audit — only titles replayed).
        -- 2KB cap bounds growth (~12MB at 6k rows); unknown stays ''.
        ALTER TABLE jobs ADD COLUMN IF NOT EXISTS description_snippet TEXT NOT NULL DEFAULT '';
        """,
    ),
    (
        "0020_run_audits",
        """
        -- Per-job audit trail: every job seen by the agent, its outcome, and
        -- the filter reason. Powers `naukri-agent audit` from any machine.
        CREATE TABLE IF NOT EXISTS run_audits (
            id BIGSERIAL PRIMARY KEY,
            run_id BIGINT REFERENCES runs(id) ON DELETE CASCADE,
            job_id TEXT NOT NULL,
            platform TEXT NOT NULL,
            title TEXT NOT NULL DEFAULT '',
            company TEXT NOT NULL DEFAULT '',
            location TEXT DEFAULT '',
            experience_text TEXT DEFAULT '',
            salary_text TEXT DEFAULT '',
            outcome TEXT NOT NULL DEFAULT 'pending',
            filter_reason TEXT DEFAULT '',
            detail TEXT DEFAULT '',
            rank_score NUMERIC,
            scraped_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        CREATE INDEX IF NOT EXISTS run_audits_run_idx ON run_audits(run_id, scraped_at);
        CREATE INDEX IF NOT EXISTS run_audits_outcome_idx ON run_audits(outcome);
        """,
    ),
    (
        "0021_run_audits_unique_job",
        """
        -- One audit row per (run, job, platform): the scraped pass inserts,
        -- outcome passes upsert on top instead of appending duplicates.
        DELETE FROM run_audits a
              USING run_audits b
              WHERE a.id < b.id
                AND a.run_id = b.run_id
                AND a.job_id = b.job_id
                AND a.platform = b.platform;
        CREATE UNIQUE INDEX IF NOT EXISTS run_audits_unique_job_idx
            ON run_audits(run_id, job_id, platform);
        """,
    ),
    (
        "0022_linkedin_smtp_outbox",
        """
        -- Durable SMTP outbox for LinkedIn cold-email outreach.
        -- Prevents duplicate sends across concurrent runs and preserves
        -- DELIVERY_UNKNOWN rows so uncertain SMTP drops are NEVER auto-resent.
        CREATE TABLE IF NOT EXISTS linkedin_email_outbox (
            id              BIGSERIAL PRIMARY KEY,
            email           TEXT NOT NULL,
            message_id      TEXT UNIQUE,
            role_pitched    TEXT NOT NULL DEFAULT '',
            post_url        TEXT NOT NULL DEFAULT '',
            status          TEXT NOT NULL
                CHECK (status IN ('PENDING', 'SENDING', 'SMTP_ACCEPTED', 'DELIVERY_UNKNOWN', 'REJECTED')),
            ist_date        DATE NOT NULL DEFAULT ((now() AT TIME ZONE 'Asia/Kolkata')::date),
            error_detail    TEXT NOT NULL DEFAULT '',
            reserved_at     TIMESTAMPTZ,
            sent_at         TIMESTAMPTZ,
            created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        CREATE UNIQUE INDEX IF NOT EXISTS linkedin_email_outbox_active_recipient_idx
            ON linkedin_email_outbox(lower(email))
            WHERE status IN ('SENDING', 'SMTP_ACCEPTED', 'DELIVERY_UNKNOWN');
        CREATE INDEX IF NOT EXISTS linkedin_email_outbox_ist_date_status_idx
            ON linkedin_email_outbox(ist_date, status);
        """,
    ),
]



async def run_migrations() -> list[str]:
    settings = get_settings()
    pool = await get_pool()
    applied: list[str] = []

    async with pool.acquire() as conn:
        await conn.execute(f'CREATE SCHEMA IF NOT EXISTS "{settings.db_schema}"')
        await conn.execute(f'SET search_path TO "{settings.db_schema}", public')
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version     TEXT PRIMARY KEY,
                applied_at  TIMESTAMPTZ NOT NULL DEFAULT now()
            );
            """
        )
        done = {
            row["version"] for row in await conn.fetch("SELECT version FROM schema_migrations")
        }
        for version, sql in MIGRATIONS:
            if version in done:
                continue
            try:
                async with conn.transaction():
                    await conn.execute(sql)
                    await conn.execute(
                        "INSERT INTO schema_migrations (version) VALUES ($1)", version
                    )
            except asyncpg.PostgresError as exc:
                log.error("db.migration_failed", version=version, error=str(exc))
                raise
            applied.append(version)
            log.info("db.migration_applied", version=version)

    if not applied:
        log.info("db.schema_up_to_date", schema=settings.db_schema)
    return applied
