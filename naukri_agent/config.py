"""
Configuration: environment (secrets) + YAML (behaviour).

The split is deliberate and load-bearing:

- **`Settings` (environment)** holds everything that is a secret or deployment
  specific: the two Naukri logins, `DATABASE_URL`, the Telegram token, paths.
  These must never be committed, and on Vercel/Fly/ECS they arrive as env vars.
- **`AgentConfig` (config/config.yaml)** holds behaviour: filters, caps, pacing,
  screening answers, schedules. It is reviewable in git and mounted read-only
  into the container, because the agent must never rewrite its own rules.

Design decisions
----------------

- **Pydantic models with `extra="forbid"`.** A misspelled key (`max_posted_day`)
  in a silently-ignoring loader means a filter that never runs, and you only
  discover it weeks later from the applications table. Here it is a startup
  error with the key name in it.
- **Validation happens once, at load.** By the time the orchestrator touches
  `config.run.daily_application_cap` it is an int in range, so no call site does
  defensive parsing.
- **Per-account credentials are resolved lazily via `validate_for_run()`.** A run
  targeting `secondary` must fail loudly if only account 1 is configured, rather
  than silently applying with the wrong resume — which is the single most
  expensive mistake this agent can make.
- **`FilterRules.relaxed()`** exists because Naukri's recommended feed has
  already matched the job to the profile: inclusion keyword lists and the
  freshness cap only throw good jobs away there, while every blocklist and the
  experience sanity check must still apply.
- **`${VAR}` interpolation** in the YAML, so a value can reference the
  environment without turning the config into a template language.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from .core.answers import ExperienceAnswers

# Repository root: <root>/naukri_agent/config.py -> <root>
PROJECT_ROOT = Path(__file__).resolve().parent.parent

_ENV_REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

ACCOUNT_KEYS = ("primary", "secondary")


class ConfigError(RuntimeError):
    """Raised for any unusable configuration; the CLI turns it into exit code 2."""


def validate_account_platform(account: str, platform: str | None) -> None:
    """Keep single-login platforms out of a secondary Naukri session."""
    if account != "primary" and platform is not None and platform != "naukri":
        raise ConfigError(
            f"{platform} uses its configured login under primary. "
            "Secondary is a separate Naukri account. Select primary for this platform."
        )


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class NaukriAccount:
    """One Naukri login. One account == one resume == one job family."""

    key: str
    email: str
    password: str

    @property
    def masked_email(self) -> str:
        name, _, domain = self.email.partition("@")
        head = name[:2] if len(name) > 2 else name
        return f"{head}{'*' * max(0, len(name) - 2)}@{domain}" if domain else "unset"

    @property
    def session_key(self) -> str:
        """Storage-state row key. Per account: a shared key made the two logins
        overwrite each other's cookies on every run."""
        return f"naukri:session:{self.key}"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(PROJECT_ROOT / ".env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- accounts ---------------------------------------------------------
    naukri_email: str = ""
    naukri_password: str = ""
    naukri_email_2: str = ""
    naukri_password_2: str = ""
    instahyre_email: str = ""
    instahyre_password: str = ""
    cutshort_email: str = ""
    cutshort_password: str = ""
    linkedin_email: str = ""
    linkedin_password: str = ""
    linkedin_li_at: str = ""
    default_account: str = "primary"


    # --- database ---------------------------------------------------------
    database_url: str = ""
    db_schema: str = "naukri"
    db_pool_min_size: int = Field(default=1, ge=1, le=20)
    db_pool_max_size: int = Field(default=5, ge=1, le=50)
    # Escape hatch for self-hosted Postgres with a self-signed certificate.
    # Off by default: skipping verification on a managed provider would trade a
    # real MITM protection for nothing.
    db_ssl_insecure: bool = False

    # --- notifications ----------------------------------------------------
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    gemini_api_key: str = ""
    # Single pinned Gemini model for all AI copy. Overridable via GEMINI_MODEL
    # env var; there is exactly one serving model per run so logs stay truthful.
    gemini_model: str = "gemini-3.1-flash-lite"
    browser_session_secret: str = ""


    # --- paths ------------------------------------------------------------
    config_path: Path = Path("config/config.yaml")
    artifacts_dir: Path = Path("artifacts")
    log_dir: Path = Path("logs")
    resume_dir: Path = Path("resumes")

    # --- runtime knobs ----------------------------------------------------
    # None means "whatever config.yaml says"; set HEADLESS to override it.
    headless: bool | None = None
    log_level: str = "INFO"
    log_json: bool = False
    dry_run: bool = False
    # Emergency kill switch. False blocks external mutations even when a caller
    # forgets to request dry-run; enforced again at each submission boundary.
    side_effects_enabled: bool = True
    # Outreach remains off until match scoring, suppression, and conversion
    # tracking pass the Naukri production gates.
    matched_outreach_enabled: bool = False

    @field_validator(
        "matched_outreach_enabled",
        "db_ssl_insecure",
        "log_json",
        "dry_run",
        "side_effects_enabled",
        mode="before",
    )
    @classmethod
    def _coerce_booleans(cls, v: Any) -> bool:
        if v is None:
            return False
        if isinstance(v, bool):
            return v
        if isinstance(v, (int, float)):
            return bool(v)
        if isinstance(v, str):
            cleaned = v.strip().strip("'\"")
            if "=" in cleaned:
                cleaned = cleaned.split("=", 1)[1].strip().strip("'\"")
            lower = cleaned.lower()
            if not lower or lower in ("none", "null", "unset", "undefined"):
                return False
            if lower in ("true", "1", "yes", "y", "on", "t", "enable", "enabled"):
                return True
            if lower in ("false", "0", "no", "n", "off", "f", "disable", "disabled"):
                return False
        return bool(v)

    @field_validator("headless", mode="before")
    @classmethod
    def _coerce_headless(cls, v: Any) -> bool | None:
        if v is None:
            return None
        if isinstance(v, str):
            cleaned = v.strip().strip("'\"").lower()
            if not cleaned or cleaned in ("none", "null", "unset", "undefined"):
                return None
        return cls._coerce_booleans(v)

    @field_validator("db_pool_min_size", mode="before")
    @classmethod
    def _coerce_db_pool_min(cls, v: Any) -> int:
        if v is None:
            return 1
        if isinstance(v, str):
            cleaned = v.strip().strip("'\"")
            if not cleaned or cleaned.lower() in ("none", "null", "unset"):
                return 1
            try:
                return int(cleaned)
            except ValueError:
                return 1
        try:
            return int(v)
        except (ValueError, TypeError):
            return 1

    @field_validator("db_pool_max_size", mode="before")
    @classmethod
    def _coerce_db_pool_max(cls, v: Any) -> int:
        if v is None:
            return 5
        if isinstance(v, str):
            cleaned = v.strip().strip("'\"")
            if not cleaned or cleaned.lower() in ("none", "null", "unset"):
                return 5
            try:
                return int(cleaned)
            except ValueError:
                return 5
        try:
            return int(v)
        except (ValueError, TypeError):
            return 5

    @field_validator("config_path", "artifacts_dir", "log_dir", "resume_dir")
    @classmethod
    def _absolutise(cls, value: Path) -> Path:
        """Relative paths are relative to the repo root, not to the CWD, so a
        cron entry that does not `cd` first still finds the config."""
        return value if value.is_absolute() else (PROJECT_ROOT / value)

    @field_validator("db_schema")
    @classmethod
    def _safe_schema(cls, value: str) -> str:
        # Interpolated into `SET search_path` / `CREATE SCHEMA`, which cannot be
        # parameterised, so it must be an identifier and nothing else.
        if not _IDENTIFIER.match(value):
            raise ValueError(f"DB_SCHEMA must be a plain SQL identifier, got {value!r}")
        return value

    @field_validator("default_account")
    @classmethod
    def _known_account(cls, value: str) -> str:
        key = value.strip().lower()
        if key not in ACCOUNT_KEYS:
            raise ValueError(f"DEFAULT_ACCOUNT must be one of {ACCOUNT_KEYS}, got {value!r}")
        return key

    @field_validator("gemini_model")
    @classmethod
    def _non_empty_model(cls, value: str) -> str:
        model = str(value or "").strip()
        if not model:
            raise ValueError("GEMINI_MODEL must be a non-empty model name")
        return model

    @model_validator(mode="after")
    def _pool_sizes(self) -> Settings:
        if self.db_pool_max_size < self.db_pool_min_size:
            raise ValueError("DB_POOL_MAX_SIZE must be >= DB_POOL_MIN_SIZE")
        return self

    # ------------------------------------------------------------- database
    @property
    def requires_ssl(self) -> bool:
        if not self.database_url:
            return False
        parts = urlsplit(self.database_url)
        params = dict(parse_qsl(parts.query))
        mode = params.get("sslmode", "").lower()
        if mode in ("disable", "allow"):
            return False
        if mode:
            return True
        # No explicit mode: local Postgres has no TLS, managed providers do.
        return (parts.hostname or "") not in ("localhost", "127.0.0.1", "::1", "postgres", "db")

    @property
    def asyncpg_dsn(self) -> str:
        """
        asyncpg rejects libpq-only query parameters that managed providers put in
        their connection strings (`sslmode`, `channel_binding`, `options=...`), so
        they are stripped here and TLS is passed as an `ssl` object instead.
        """
        if not self.database_url:
            raise ConfigError("DATABASE_URL is not set")
        parts = urlsplit(self.database_url)
        scheme = "postgresql" if parts.scheme in ("postgres", "postgresql") else parts.scheme
        libpq_only = {
            "sslmode",
            "channel_binding",
            "sslrootcert",
            "sslcert",
            "sslkey",
            "gssencmode",
            "options",
            "target_session_attrs",
            "connect_timeout",
            "application_name",
        }
        kept = [(k, v) for k, v in parse_qsl(parts.query) if k.lower() not in libpq_only]
        return urlunsplit((scheme, parts.netloc, parts.path, urlencode(kept), ""))

    # ------------------------------------------------------------- accounts
    def account(self, key: str | None = None) -> NaukriAccount:
        """Credentials for one account key; may be blank (see validate_for_run)."""
        resolved = (key or self.default_account or "primary").strip().lower()
        if resolved not in ACCOUNT_KEYS:
            raise ConfigError(f"Unknown account '{resolved}'. Use one of {ACCOUNT_KEYS}.")
        if resolved == "primary":
            return NaukriAccount("primary", self.naukri_email.strip(), self.naukri_password)
        return NaukriAccount("secondary", self.naukri_email_2.strip(), self.naukri_password_2)

    def configured_accounts(self) -> list[NaukriAccount]:
        """Only the accounts that actually have both an email and a password."""
        return [
            account
            for account in (self.account(key) for key in ACCOUNT_KEYS)
            if account.email and account.password
        ]

    def validate_for_run(self, key: str | None = None) -> NaukriAccount:
        """
        Resolve + assert the credentials for THIS account. Called at the top of
        every run so a misconfigured second account fails immediately instead of
        applying with account 1's resume.
        """
        if not self.database_url:
            raise ConfigError("DATABASE_URL is required. Copy .env.example to .env and fill it in.")
        if len(self.browser_session_secret) < 32:
            raise ConfigError(
                "BROWSER_SESSION_SECRET must be set to at least 32 characters "
                "so stored login sessions can be encrypted"
            )
        account = self.account(key)
        if not account.email or not account.password:
            env = "NAUKRI_EMAIL/NAUKRI_PASSWORD" if account.key == "primary" else "NAUKRI_EMAIL_2/NAUKRI_PASSWORD_2"
            raise ConfigError(f"Account '{account.key}' is not configured — set {env} in .env")
        return account

    def ensure_dirs(self) -> None:
        for directory in (self.artifacts_dir, self.log_dir, self.resume_dir):
            try:
                Path(directory).mkdir(parents=True, exist_ok=True)
            except OSError:
                # Read-only mounts are acceptable: artifacts/logs degrade, the
                # run itself does not depend on them.
                pass


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    try:
        return Settings()
    except Exception as exc:  # pydantic ValidationError -> readable message
        raise ConfigError(f"Invalid environment configuration: {exc}") from exc


# ---------------------------------------------------------------------------
# YAML behaviour config
# ---------------------------------------------------------------------------
class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


def _stringify_answers(value: Any) -> dict[str, str]:
    """
    Answer keys are matched case-insensitively, so they are normalised once here
    rather than at every lookup. Values are coerced to `str` because YAML turns
    `expected ctc: 18` into an int and every downstream consumer types text.
    """
    if value in (None, ""):
        return {}
    if not isinstance(value, dict):
        raise ValueError("`answers` must be a mapping of question pattern -> answer")  # noqa: TRY004
    normalised: dict[str, str] = {}
    for key, answer in value.items():
        pattern = str(key).strip().lower()
        if not pattern:
            continue
        if isinstance(answer, bool):
            normalised[pattern] = "Yes" if answer else "No"
        else:
            normalised[pattern] = "" if answer is None else str(answer).strip()
    return normalised


class BrowserConfig(_Model):
    headless: bool = True
    slow_mo_ms: int = Field(default=0, ge=0, le=5_000)
    viewport_width: int = Field(default=1440, ge=800)
    viewport_height: int = Field(default=900, ge=600)
    locale: str = "en-IN"
    timezone: str = "Asia/Kolkata"
    default_timeout_ms: int = Field(default=30_000, ge=1_000)
    navigation_timeout_ms: int = Field(default=60_000, ge=1_000)
    min_action_delay_ms: int = Field(default=350, ge=0)
    max_action_delay_ms: int = Field(default=1_400, ge=0)
    block_resources: list[str] = Field(default_factory=list)
    user_agent: str = ""
    # HiringCafe Cloudflare experiment (default OFF). When True, the
    # HiringCafe platform gets an isolated clean-room context: real browser
    # identity (no UA/header overrides), no stealth init script, no request
    # interception. The shared run context used by Naukri/LinkedIn is
    # untouched — a paused feed must never risk working platforms.
    hiringcafe_clean_context: bool = False

    @model_validator(mode="after")
    def _ordered_delays(self) -> BrowserConfig:
        if self.max_action_delay_ms < self.min_action_delay_ms:
            raise ValueError("browser.max_action_delay_ms must be >= min_action_delay_ms")
        return self


class RunConfig(_Model):
    daily_application_cap: int = Field(default=60, ge=1, le=500)
    dedupe_window_days: int = Field(default=90, ge=1, le=3_650)
    max_consecutive_failures: int = Field(default=5, ge=1, le=100)
    # Session-level breaker, tighter than max_consecutive_failures: repeated
    # "Apply dialog never opened" dead clicks (run 605: 8 x ~80s SLA each)
    # mean the browser session is wedged, not that these specific jobs are
    # bad. Two dead clicks trip the platform for the rest of the run.
    max_dialog_open_failures: int = Field(default=2, ge=1, le=50)
    # A job that FAILED is still eligible for a later retry (known_job_ids
    # excludes failed rows) — but re-offering it on the SAME day wastes
    # apply slots when the failure is durable (dead click, missing marker).
    # Failed rows younger than this many hours also count as known.
    # 0 restores the old behaviour (failed jobs immediately re-eligible).
    failed_retry_cooldown_hours: int = Field(default=12, ge=0, le=168)
    min_delay_between_applies_s: float = Field(default=8, ge=0)
    max_delay_between_applies_s: float = Field(default=25, ge=0)
    max_retries_per_job: int = Field(default=2, ge=1, le=5)
    strict_answers: bool = True
    screenshot_on_failure: bool = True
    screenshot_on_success: bool = False
    run_timeout_minutes: int = Field(default=90, ge=1, le=1_440)
    cutshort_questionnaire_timeout_minutes: int = Field(default=15, ge=1, le=90)
    # Max submits to a single company per run. Five applications to one
    # employer in ten minutes reads as spam to recruiters and burns slots
    # better spent across companies. Override in config.yaml under `run:`.
    max_applications_per_company_per_day: int = Field(default=2, ge=1, le=50)

    @model_validator(mode="after")
    def _ordered_delays(self) -> RunConfig:
        if self.max_delay_between_applies_s < self.min_delay_between_applies_s:
            raise ValueError("run.max_delay_between_applies_s must be >= min_delay_between_applies_s")
        return self


class RecommendedConfig(_Model):
    """Naukri's own 'Recommended jobs' feed — the primary job source."""

    enabled: bool = True
    tabs: list[str] = Field(
        default_factory=lambda: ["top candidate", "preferences", "profile", "you might like"]
    )
    max_scroll_rounds: int = Field(default=14, ge=1, le=100)
    stall_rounds_before_stop: int = Field(default=3, ge=1, le=20)
    max_jobs: int = Field(default=250, ge=1, le=2_000)
    follow_show_more: bool = True

    @model_validator(mode="after")
    def _validate_rounds(self) -> RecommendedConfig:
        if self.max_scroll_rounds < self.stall_rounds_before_stop:
            raise ValueError(
                f"recommended.max_scroll_rounds ({self.max_scroll_rounds}) "
                f"must be >= stall_rounds_before_stop ({self.stall_rounds_before_stop})"
            )
        return self


class ScheduleConfig(_Model):
    enabled: bool = True
    cron: str = "30 9 * * 1-5"
    # The two accounts MUST be hours apart: two logins from one IP inside the
    # same window is the pattern most likely to trigger Naukri's challenge.
    cron_by_account: dict[str, str] = Field(default_factory=dict)
    timezone: str = "Asia/Kolkata"
    jitter_seconds: int = Field(default=600, ge=0, le=7_200)
    run_on_start: bool = False

    @field_validator("timezone")
    @classmethod
    def _valid_timezone(cls, value: str) -> str:
        from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

        zone = str(value or "").strip()
        if not zone:
            raise ValueError("schedule.timezone must be a non-empty IANA timezone")
        try:
            ZoneInfo(zone)
        except ZoneInfoNotFoundError as exc:
            raise ValueError(f"schedule.timezone is not a known IANA timezone: {zone!r}") from exc
        return zone

    @field_validator("cron_by_account")
    @classmethod
    def _known_accounts(cls, value: dict[str, str]) -> dict[str, str]:
        cleaned = {str(k).strip().lower(): str(v) for k, v in (value or {}).items()}
        unknown = set(cleaned) - set(ACCOUNT_KEYS)
        if unknown:
            raise ValueError(f"schedule.cron_by_account has unknown accounts: {sorted(unknown)}")
        return cleaned

    def cron_for(self, account: str) -> str:
        return self.cron_by_account.get(account.strip().lower(), self.cron)


class NotificationsConfig(_Model):
    telegram_enabled: bool = False
    notify_on_success: bool = True
    notify_on_failure: bool = True
    include_job_list: bool = True
    max_jobs_in_message: int = Field(default=15, ge=1, le=100)


class ProfileRefreshConfig(_Model):
    """
    Daily 'touch the profile so recruiter search ranks it' pass.

    Recruiter-side search sorts by *profile last updated*, so this is often worth
    more inbound contact than the applications themselves — and it has no quota.
    `min_hours_between` is enforced against the `profile_updates` table, so three
    runs a day still produce exactly one edit.
    """

    enabled: bool = True
    strategies: list[str] = Field(default_factory=lambda: ["headline"])
    min_hours_between: int = Field(default=12, ge=1, le=168)
    verify: bool = True
    headline_variants: list[str] = Field(default_factory=list)

    @field_validator("strategies")
    @classmethod
    def _known_strategies(cls, value: list[str]) -> list[str]:
        allowed = {"headline", "resume", "skills"}
        cleaned = [str(item).strip().lower() for item in value if str(item).strip()]
        unknown = set(cleaned) - allowed
        if unknown:
            raise ValueError(f"profile_refresh.strategies has unknown entries: {sorted(unknown)}")
        return cleaned


class MatchScoreConfig(_Model):
    """Use Naukri's internal matchscore API as a fast pre-filter.

    The API returns a skill-match score (0–100) without loading the job page.
    Jobs scoring below `min_keyskills_score` are skipped before browser
    navigation, saving ~4 seconds per job.

    Fail-open by default: if the API is down or returns an error, the job
    proceeds to the normal Playwright flow rather than being skipped.
    """

    enabled: bool = True
    min_keyskills_score: int = Field(default=1, ge=0, le=100)
    request_timeout_s: float = Field(default=5.0, ge=1, le=30)
    max_concurrent: int = Field(default=3, ge=1, le=10)
    fail_open: bool = True


class ExperienceRange(_Model):
    min_years: float = Field(default=0, ge=0, le=50)
    max_years: float = Field(default=99, ge=0, le=50)

    @model_validator(mode="after")
    def _ordered(self) -> ExperienceRange:
        if self.max_years < self.min_years:
            raise ValueError("filters.experience.max_years must be >= min_years")
        return self


class FilterRules(_Model):
    title_must_include_any: list[str] = Field(default_factory=list)
    title_must_exclude_any: list[str] = Field(default_factory=list)
    description_must_include_any: list[str] = Field(default_factory=list)
    description_must_exclude_any: list[str] = Field(default_factory=list)
    allowed_locations: list[str] = Field(default_factory=list)
    blocked_locations: list[str] = Field(default_factory=list)
    blocked_companies: list[str] = Field(default_factory=list)
    experience: ExperienceRange = Field(default_factory=ExperienceRange)
    min_salary_lpa: float | None = Field(default=None, ge=0)
    max_posted_days: int | None = Field(default=None, ge=0)
    max_applicants: int | None = Field(default=None, ge=1)
    min_rating: float | None = Field(default=None, ge=0, le=5)
    require_easy_apply: bool = True
    skip_walkin: bool = True
    # --- Centralized experience-policy knobs (single source of truth) ---
    # Previously hardcoded in core/filters.py across three gates; override any
    # of these per-profile under `filters:` in config.yaml, e.g.
    # `dedicated_ai_max_years: 3.0`. Unified platform profiles inherit these.
    # Dedicated (non-hybrid) AI/ML titles above this are skipped: the candidate
    # has ~2y commercial AI work, so a >2y pure AI/ML requisition is a recruiter
    # reject. Adjacent software families (data engineering, QA, DevOps, cloud,
    # platform/SRE, database, support) are judged on total software tenure via
    # the general experience gates instead of a family-specific cap.
    dedicated_ai_max_years: float = Field(default=3.0, ge=0, le=50)
    # Upper end of wide startup bands (e.g. "2-10 years") at or below this is
    # shortlisted; above it the requisition reads senior. Bands starting above
    # the 3.5y general ceiling keep a fixed 6.0y net in the engine.
    max_experience_band_ceiling: float = Field(default=10.0, ge=0, le=50)

    @field_validator(
        "title_must_include_any",
        "title_must_exclude_any",
        "description_must_include_any",
        "description_must_exclude_any",
        "allowed_locations",
        "blocked_locations",
        "blocked_companies",
    )
    @classmethod
    def _lower(cls, value: list[str]) -> list[str]:
        # Every comparison in filters.py is done on a lowercased haystack.
        return [str(item).strip().lower() for item in value if str(item).strip()]

    def relaxed(self) -> FilterRules:
        """
        Ruleset for Naukri's recommended feed.

        Enforces title matching, freshness caps, experience bounds, and blocklists.
        """
        return self.model_copy(
            update={
                "description_must_include_any": [],
                "min_rating": None,
            }
        )


class ExperienceConfig(_Model):
    """
    Declarative skill -> years map for the open-ended "how many years of X?"
    family of screening questions, which no finite answer table can cover.
    """

    total_years: float | None = Field(default=None, ge=0, le=50)
    default_years: float | None = Field(default=None, ge=0, le=50)
    multi_skill_strategy: str = "max"
    skills: dict[str, float] = Field(default_factory=dict)
    # Hybrid unclaimed-skill policy (adjacency lists, see answers.py):
    # token lists judged against screening questions naming skills the map
    # never mentions. "Yes" = adjacent to the claimed stack; "No" = clearly
    # unrelated specialisation the resume cannot support; anything else
    # defaults to "No".
    unclaimed_yes: list[str] = Field(default_factory=list)
    unclaimed_no: list[str] = Field(default_factory=list)

    @field_validator("multi_skill_strategy")
    @classmethod
    def _known_strategy(cls, value: str) -> str:
        strategy = str(value).strip().lower()
        if strategy not in ("max", "min", "avg"):
            raise ValueError("experience.multi_skill_strategy must be max, min or avg")
        return strategy

    @field_validator("skills", mode="before")
    @classmethod
    def _normalise_skills(cls, value: Any) -> dict[str, float]:
        if value in (None, ""):
            return {}
        if not isinstance(value, dict):
            raise ValueError("experience.skills must be a mapping of skill -> years")  # noqa: TRY004
        out: dict[str, float] = {}
        for skill, years in value.items():
            name = " ".join(str(skill).strip().lower().split())
            if not name:
                continue
            try:
                out[name] = float(years)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"experience.skills['{skill}'] must be a number") from exc
        return out

    def to_answers(self) -> ExperienceAnswers:
        return ExperienceAnswers(
            total_years=self.total_years,
            default_years=self.default_years,
            multi_skill_strategy=self.multi_skill_strategy,
            skills=dict(self.skills),
            unclaimed_yes=list(self.unclaimed_yes),
            unclaimed_no=list(self.unclaimed_no),
        )


class JobProfile(_Model):
    name: str
    enabled: bool = True
    priority: int = 100
    # One account == one resume == one job family (Naukri attaches whatever CV
    # sits on the profile; there is no per-application picker).
    account: str = "primary"
    experience_years: float = Field(default=0, ge=0, le=50)
    use_recommended: bool = True
    naukri_experience_search_terms: list[str] = Field(default_factory=list)
    max_applications_per_run: int = Field(default=15, ge=1, le=500)
    platform_limits: dict[str, int] = Field(default_factory=dict)
    min_rank_score: float = Field(default=0.0, ge=0.0, le=100.0)
    resume_label: str | None = None
    resume_file: str | None = None
    filters: FilterRules = Field(default_factory=FilterRules)
    answers: dict[str, str] = Field(default_factory=dict)
    job_screening_answers: dict[str, dict[str, str]] = Field(default_factory=dict)
    experience: ExperienceConfig | None = None

    # Optional ranking overrides
    title_keywords: list[str] = Field(default_factory=list)
    core_skills: list[str] = Field(default_factory=list)
    secondary_skills: list[str] = Field(default_factory=list)
    bonus_skills: list[str] = Field(default_factory=list)

    @field_validator("answers", mode="before")
    @classmethod
    def _answers(cls, value: Any) -> dict[str, str]:
        return _stringify_answers(value)

    @field_validator("account")
    @classmethod
    def _account(cls, value: str) -> str:
        key = str(value).strip().lower()
        if key not in ACCOUNT_KEYS:
            raise ValueError(f"profiles[].account must be one of {ACCOUNT_KEYS}, got {value!r}")
        return key

    def filters_for(self, source: str) -> FilterRules:
        """`recommended` gets the relaxed ruleset; keyword search gets the full one."""
        return self.filters.relaxed() if source == "recommended" else self.filters

    def to_candidate_profile(self, config: AgentConfig | None = None) -> Any:
        """
        Derive CandidateProfile from the active JobProfile without hardcoded defaults.
        Fails with ConfigError if insufficient info exists to build a CandidateProfile.
        """
        from .core.ranking import CandidateProfile

        # 1. Derive title keywords
        title_kws = [k.strip() for k in self.title_keywords if k.strip()]
        if not title_kws:
            if self.filters and self.filters.title_must_include_any:
                title_kws = [k.strip() for k in self.filters.title_must_include_any if k.strip()]
            elif self.name:
                title_kws = [w.strip().lower() for w in re.split(r"[/,|\s]+", self.name) if len(w.strip()) > 2]

        # 2. Derive skill tiers
        c_skills = [s.strip() for s in self.core_skills if s.strip()]
        s_skills = [s.strip() for s in self.secondary_skills if s.strip()]
        b_skills = [s.strip() for s in self.bonus_skills if s.strip()]

        if not c_skills:
            skill_years: dict[str, float] = {}

            # Include profile answers ("experience in <skill>": "<years>")
            for key, val in self.answers.items():
                k_low = key.lower().strip()
                if k_low.startswith("experience in "):
                    skill_name = k_low.replace("experience in ", "").strip()
                    try:
                        yrs = float(val)
                        if yrs > 0:
                            skill_years[skill_name] = max(skill_years.get(skill_name, 0.0), yrs)
                    except ValueError:
                        pass

            # Include config experience skill map if provided
            if config is not None:
                exp_ans = config.experience_for(self)
                if exp_ans and exp_ans.skills:
                    for s, yrs in exp_ans.skills.items():
                        if yrs > 0:
                            skill_name = s.strip().lower()
                            skill_years[skill_name] = max(skill_years.get(skill_name, 0.0), yrs)

            # Fallback to tech words from title_must_include_any if no explicit skill years found
            if not skill_years and self.filters and self.filters.title_must_include_any:
                excluded_generic = {"developer", "engineer", "software", "qa", "testing", "tester", "lead", "manager"}
                for term in self.filters.title_must_include_any:
                    t = term.strip().lower()
                    if t and t not in excluded_generic:
                        skill_years[t] = 1.0

            if skill_years:
                sorted_skills = [s for s, y in sorted(skill_years.items(), key=lambda item: (-item[1], item[0]))]
                broad_role_words = {"developer", "engineer", "software", "web", "full stack", "fullstack"}
                tech_skills = [s for s in sorted_skills if s not in broad_role_words] or sorted_skills

                c_skills = tech_skills[:6]
                if not s_skills:
                    s_skills = tech_skills[6:12]
                if not b_skills:
                    b_skills = tech_skills[12:]

        # Validation: raise ConfigError if profile lacks sufficient data
        if not title_kws and not c_skills:
            raise ConfigError(
                f"Profile '{self.name}' does not contain enough information "
                "(title keywords or skills) to construct a CandidateProfile for ranking."
            )

        target_exp = self.experience_years
        if target_exp <= 0 and config is not None and config.experience.total_years:
            target_exp = config.experience.total_years
        if target_exp <= 0:
            # No configured tenure: keep it unset (0) rather than invent one.
            target_exp = 0.0

        return CandidateProfile(
            title_keywords=title_kws,
            core_skills=c_skills,
            secondary_skills=s_skills,
            bonus_skills=b_skills,
            target_experience_years=target_exp,
            min_acceptable_salary_lpa=self.filters.min_salary_lpa if self.filters else None,
            location=(config.candidate.location if config is not None else ""),
            generative_ai_years=config.experience_for(self).skills.get("generative ai") if config else None,
        )


class PlatformsConfig(_Model):
    naukri: bool = True
    instahyre: bool = True
    cutshort: bool = True
    wellfound: bool = True
    linkedin: bool = True
    hiringcafe: bool = True


class LinkedInConfig(_Model):
    days: int = Field(default=3, ge=1, le=30)


class InstahyreConfig(_Model):
    skills: list[str] = Field(
        default_factory=lambda: [
            "Python",
            "FastAPI",
            "Generative AI",
            "LLMs",
            "RAG",
            "LangChain",
            "LangGraph",
            "React.js",
            "Node.js",
            "TypeScript",
            "Next.js",
            "PostgreSQL",
            "AWS",
            "Docker",
            "SDET",
        ]
    )
    experience_years: int = Field(default=2, ge=0, le=30)
    # Skill-filtered search is relevance-ordered (decay, not cliff). 5 keeps
    # a 2-page margin past page 3, the last page with observed eligible jobs.
    max_pages: int = Field(default=5, ge=1, le=20)


class HiringCafeConfig(_Model):
    max_days: int = Field(default=3, ge=1, le=30)
    max_experience: int = Field(default=3, ge=0, le=30)
    target_jobs_per_run: int = Field(default=25, ge=1, le=200)
    # SSR search pages per term: page 1 already renders ~40 cards, so 2 is a
    # margin for thin terms. Each page + each detail visit is one normal
    # navigation — the human-like path Cloudflare allows. Ceiling 10 to
    # admit operator-tuned values without silent clamping.
    max_pages: int = Field(default=2, ge=1, le=10)
    base_url: str = "https://hiring.cafe"


class SidekickConfig(_Model):
    enabled: bool = True
    api_url: str = "http://127.0.0.1:8000"
    auto_flush_on_startup: bool = True
    # Sidekick answers 202 fast, but a cold pipeline build + queued
    # background work can stall the socket; 60s avoids false retries
    # (retries are idempotent anyway via Idempotency-Key).
    request_timeout_s: int = Field(default=60, ge=1, le=300)
    # Delivery mode. "push" (default): this agent POSTs due outbox rows to
    # Sidekick at flush. "pickup": this agent ONLY enqueues — Sidekick drains
    # `external_dispatch_queue` itself whenever it runs (see
    # SIDEKICK_PICKUP.md). Pickup removes all schedule choreography between
    # the two apps; no POSTs, no retries, no undispatched warnings.
    mode: str = "push"

    @field_validator("mode")
    @classmethod
    def _known_mode(cls, value: str) -> str:
        mode = str(value or "").strip().lower()
        if mode not in ("push", "pickup"):
            raise ValueError(
                f"sidekick_integration.mode must be 'push' or 'pickup', got {value!r}"
            )
        return mode

    @property
    def push_enabled(self) -> bool:
        return self.mode == "push"



_IDENTITY_PLACEHOLDERS = (
    "[email_address]",
    "your_email",
    "youremail",
    "your-email",
    "your email",
    "your.name@example.com",
    "name@example.com",
)


def _is_placeholder_identity(value: str) -> bool:
    """True when a configured identity value is scaffolding, not a fact.

    A placeholder is non-empty, so it slips past `if not value` checks and then
    gets used as if it were a real name/email/phone. Treat it as unset.
    """
    low = (value or "").strip().lower()
    if not low:
        return True
    if "[" in low or "]" in low or "<" in low or ">" in low:
        return True
    if any(token in low for token in _IDENTITY_PLACEHOLDERS):
        return True
    return "example.com" in low or low in {"email", "name", "phone", "location"}


class CandidateConfig(_Model):
    """Centralized candidate profile — single source of truth for ALL platforms.
    Update this when candidate details change; no code edits needed elsewhere."""

    name: str = ""
    email: str = ""
    phone: str = ""
    phone_intl: str = ""
    location: str = ""
    gender: str = ""
    title: str = ""
    company: str = ""
    current_ctc: str = ""
    expected_ctc: str = ""
    expected_ctc_display: str = ""
    experience_label: str = ""
    notice_label: str = ""
    bio: str = ""
    achievements: list[str] = Field(default_factory=list)
    wellfound_pitch: str = ""


class AgentConfig(_Model):
    platforms: PlatformsConfig = Field(default_factory=PlatformsConfig)
    linkedin: LinkedInConfig = Field(default_factory=LinkedInConfig)
    instahyre: InstahyreConfig = Field(default_factory=InstahyreConfig)
    hiringcafe: HiringCafeConfig = Field(default_factory=HiringCafeConfig)
    sidekick_integration: SidekickConfig = Field(default_factory=SidekickConfig)
    browser: BrowserConfig = Field(default_factory=BrowserConfig)
    run: RunConfig = Field(default_factory=RunConfig)
    recommended: RecommendedConfig = Field(default_factory=RecommendedConfig)
    schedule: ScheduleConfig = Field(default_factory=ScheduleConfig)
    notifications: NotificationsConfig = Field(default_factory=NotificationsConfig)
    profile_refresh: ProfileRefreshConfig = Field(default_factory=ProfileRefreshConfig)
    match_score_prefilter: MatchScoreConfig = Field(default_factory=MatchScoreConfig)
    answers: dict[str, str] = Field(default_factory=dict)
    experience: ExperienceConfig = Field(default_factory=ExperienceConfig)
    candidate: CandidateConfig = Field(default_factory=CandidateConfig)
    profiles: list[JobProfile] = Field(default_factory=list)

    # User Identity & Contacts — no literals: empty means unconfigured and the
    # run must fail closed via validate_for_run() instead of applying as someone.
    applicant_name: str = ""
    applicant_location: str = ""
    applicant_email: str = ""
    applicant_phone: str = ""
    applicant_linkedin: str = ""
    applicant_github: str = ""
    applicant_portfolio: str = ""

    @field_validator("answers", mode="before")
    @classmethod
    def _answers(cls, value: Any) -> dict[str, str]:
        return _stringify_answers(value)

    @model_validator(mode="after")
    def _unique_names(self) -> AgentConfig:
        names = [profile.name.strip().lower() for profile in self.profiles]
        duplicates = {name for name in names if names.count(name) > 1}
        if duplicates:
            # Profile name is the persistence key (applications.profile), so a
            # duplicate would silently merge two profiles' dedupe state.
            raise ValueError(f"duplicate profile names: {sorted(duplicates)}")
        return self

    # ------------------------------------------------------------- selection
    @model_validator(mode="after")
    def _sync_candidate_identity(self) -> AgentConfig:
        """`candidate:` is authoritative; mirror it into the legacy applicant_* fields.

        applicant_* predates CandidateConfig and is still read by resume
        rendering, form filling, and the writer. Mirroring here means a
        candidate edit touches exactly one block in config.yaml. Explicit
        applicant_* values survive only while `candidate:` leaves the field
        blank, so a half-migrated config cannot silently keep a stale identity.
        """
        candidate = self.candidate
        pairs = (
            (candidate.name, "applicant_name"),
            (candidate.email, "applicant_email"),
            (candidate.phone, "applicant_phone"),
            (candidate.location, "applicant_location"),
        )
        for source, attr in pairs:
            if _is_placeholder_identity(source):
                continue
            object.__setattr__(self, attr, source.strip())

        # A placeholder in the legacy field is not an identity either.
        if _is_placeholder_identity(self.applicant_email):
            object.__setattr__(self, "applicant_email", "")
        return self

    def active_profiles(
        self, only: list[str] | None = None, account: str | None = None
    ) -> list[JobProfile]:
        """Enabled profiles for one account, highest priority (lowest number) first."""
        wanted = {name.strip().lower() for name in (only or []) if name.strip()}
        key = (account or "").strip().lower()
        selected = [
            profile
            for profile in self.profiles
            if profile.enabled
            and (not wanted or profile.name.strip().lower() in wanted)
            and (not key or profile.account == key)
        ]
        return sorted(selected, key=lambda profile: (profile.priority, profile.name))

    def accounts_in_use(self) -> list[str]:
        """Accounts referenced by at least one enabled profile, in config order."""
        seen: list[str] = []
        for profile in self.profiles:
            if profile.enabled and profile.account not in seen:
                seen.append(profile.account)
        return seen

    def experience_for(self, profile: JobProfile) -> ExperienceAnswers:
        """Global skill map, overridden (and merged) by the profile's own."""
        base = self.experience.to_answers()
        override = profile.experience.to_answers() if profile.experience else None
        merged = base.merged_with(override)

        # Determine the fallback experience value (prefer configured default, then profile exp, else 2.0)
        fallback_years = merged.default_years
        if fallback_years is None:
            fallback_years = profile.experience_years if profile.experience_years else 2.0

        # Keep the legacy default separate from approved skill tenure.
        merged.default_years = fallback_years

        # A listed skill can establish familiarity but does not establish years.
        merged.listed_skills = tuple(dict.fromkeys(
            skill.strip().lower()
            for skill in (*profile.core_skills, *profile.secondary_skills, *profile.bonus_skills)
            if skill.strip()
        ))

        return merged

    def resume_for(self, account: str) -> str | None:
        """First configured resume file for an account (used by the refresher)."""
        for profile in self.profiles:
            if profile.enabled and profile.account == account and profile.resume_file:
                return profile.resume_file
        return None

    def get_unified_instahyre_profile(self) -> JobProfile:
        """
        Synthesize a single unified JobProfile for Instahyre combining
        Full Stack and AI/Python engineering tracks. Instahyre only has one
        candidate account, so this prevents running twice and eliminates
        cross-profile false rejections.

        NOTE: "lead" is deliberately NOT blocked here (same as Cutshort and
        LinkedIn): with 3y experience the candidate is offered full-stack
        lead roles, and seniority is guarded by the 0-3.5y experience gate,
        not the title blocklist.
        """
        active = [p for p in self.profiles if p.enabled]
        if not active:
            raise ConfigError("No active profiles configured to synthesize Instahyre profile.")

        if len(active) == 1:
            return active[0]

        combined_includes: list[str] = []
        seen_inc: set[str] = set()
        for p in active:
            if p.filters and p.filters.title_must_include_any:
                for term in p.filters.title_must_include_any:
                    t = term.strip().lower()
                    if t and t not in seen_inc:
                        seen_inc.add(t)
                        combined_includes.append(t)

        forbidden_tech_and_seniority = {
            "principal", "architect", "manager", "trainer", "sales", "presales", "pre-sales", "bpo",
            "php", "wordpress", ".net", "dotnet", "dot net", "spring boot", "asp.net", "c#", "c++",
            "golang", "golang developer", "golang engineer", "go developer", "go engineer", "java",
            "mainframe", "sap", "salesforce", "drupal", "magento", "engineering manager",
            "project manager", "product manager", "general manager", "solution architect",
            "enterprise architect", "tech architect", "technical architect", "sr. manager",
            "gis", "oac", "intershop", "erp", "pega", "servicenow", "intern", "internship",
            "it support", "helpdesk", "service desk", "it engineer",
            # Support family (run-631 dump audit): the yaml profiles block the
            # full support family, but the hardcoded unified set only carried
            # it_support/helpdesk/service_desk — hybrid titles leaked
            # ("Support Engineer, Backend", "Software Engineer - Technical
            # Support" both applied). "Application support involving debugging"
            # is still a support role, not a development requisition.
            "technical support", "application support", "support engineer",
            "product support", "desktop support",
            "systems engineer", "security engineer", "cybersecurity", "infosec", "soc analyst",
            "data scientist", "etl", "big data", "snowflake", "teradata", "bi developer",
            "powerbi", "tableau", "data warehousing", "databricks", "dba", "database administrator",
            "oracle dba", "content writer", "seo",
            # Pure mobile development (no candidate skills)
            "android", "ios", "react native", "mobile", "mobile app", "mobile developer", "mobile engineer", "mobile application developer",
            "flutter", "swift", "kotlin",
            # Infra-only roles stay out; DevOps/Cloud/SRE are in scope.
            "infrastructure engineer",
            # PhD / Research
            "phd", "ph.d", "research scientist", "ai researcher",
            # Core ML / research / tool-only-data titles: this resume has no
            # model training, CV, MLOps, or BI/ETL/warehouse history, so these
            # burn quota on recruiter rejections. AI-application roles stay
            # eligible; data-engineering, QA, DevOps and SRE titles are in scope
            # and are deliberately absent from this list.
            # NOTE (runs 633/641): bare "ml" must NOT sit in this set — the
            # token-boundary match also fires on "AI/ML"/"AI ML" *application*
            # titles that the combined include list deliberately wants
            # ('ai ml', 'ai/ml'), and exclude-first ordering made that include
            # entry dead (11 collateral rejects since run 630). Phrase guards
            # ("ml engineer", "ml developer", "machine learning") still block
            # ("ml engineer", "ml developer") also token-match "AI/ML Engineer"
            # (slash = boundary), so they live in the INCLUDE list instead:
            # pure-ML titles ("ML Engineer") match zero include terms and
            # reject at the include gate; AI/ML combos win on 'ai ml'/'ai/ml'.
            "machine learning",
            "deep learning", "nlp", "computer vision", "prompt engineer",
            "research associate", "research analyst", "applied scientist",
            "mlops", "mlops engineer", "rpa", "automation anywhere", "uipath", "ui path", "blue prism", "blueprism", "power automate", "flexcube",
            "scala", "sugar crm", "sugarcrm",
            "ux designer", "ui designer", "product designer", "graphic designer",
            "quantum", "hpc", "pyspark", "pl/sql", "plsql", "pl sql", "odi", "oracle data integrator", "staff", "apprentice", "outsystems", "geospatial", "oci", "oracle cloud infrastructure", "sfmc",
        }

        c_skills = [
            "python", "node", "react", "typescript", "fastapi", "nextjs", "aws",
            "generative ai", "llm", "rag", "django", "mern", "frontend", "backend", "full stack"
        ]
        s_skills = [
            "api", "rest", "graphql", "postgresql", "mongodb", "redis", "docker",
            "kubernetes", "qa", "automation", "sdet", "ci/cd", "microservices"
        ]
        b_skills = ["testing", "pytest", "jest", "git", "github", "jira", "agile", "scrum", "debugging"]

        instahyre_limit = max((p.platform_limits.get("instahyre", 150) for p in active), default=150)

        max_exp = max((p.filters.experience.max_years for p in active if p.filters and p.filters.experience), default=3.5)
        unified_filters = FilterRules(
            title_must_include_any=combined_includes,
            title_must_exclude_any=sorted(forbidden_tech_and_seniority),
            description_must_exclude_any=[
                "bpo", "commission only", "unpaid", "registration fee", "security deposit",
                # Explicit mandatory backend / ML requirements from run 707.
                "using java or kotlin and kafka",
                "proficient in ml libraries: scikit-learn, tensorflow or pytorch",
                "prefers women", "women diversity", "women-only", "women only", "female only", "female diversity", "diversity drive"
            ],
            experience=ExperienceRange(min_years=0, max_years=max_exp),
            min_salary_lpa=5.0,
            max_posted_days=3,
            require_easy_apply=True,
            skip_walkin=True,
        )

        merged_answers: dict[str, str] = {}
        for p in reversed(active):
            merged_answers.update(p.answers)

        return JobProfile(
            name="Instahyre Unified (AI & Full Stack)",
            enabled=True,
            priority=1,
            account="primary",
            experience_years=float(
                self.experience.total_years
                if self.experience.total_years is not None
                else (self.experience.default_years or 0)
            ),
            use_recommended=True,
            platform_limits={"instahyre": instahyre_limit},
            min_rank_score=0.0,
            title_keywords=combined_includes[:30],
            core_skills=c_skills,
            secondary_skills=s_skills,
            bonus_skills=b_skills,
            filters=unified_filters,
            answers=merged_answers,
        )

    def get_unified_cutshort_profile(self) -> JobProfile:
        """
        Synthesize a single unified JobProfile for Cutshort combining
        Full Stack and AI/Python engineering tracks. Cutshort only has one
        candidate account, so this prevents running twice and eliminates
        cross-profile false rejections while enabling dynamic resume selection.

        NOTE: "lead" is deliberately NOT blocked here (unlike the other
        unified profiles): with 2.5y experience the candidate is offered
        full-stack lead roles, and seniority is guarded by the 0-3.5y
        experience gate, not the title blocklist.
        """
        active = [p for p in self.profiles if p.enabled]
        if not active:
            raise ConfigError("No active profiles configured to synthesize Cutshort profile.")

        if len(active) == 1:
            return active[0]

        combined_includes: list[str] = []
        seen_inc: set[str] = set()
        for p in active:
            if p.filters and p.filters.title_must_include_any:
                for term in p.filters.title_must_include_any:
                    t = term.strip().lower()
                    if t and t not in seen_inc:
                        seen_inc.add(t)
                        combined_includes.append(t)

        forbidden_tech_and_seniority = {
            "principal", "architect", "manager", "trainer", "sales", "presales", "pre-sales", "bpo",
            "php", "wordpress", ".net", "dotnet", "dot net", "spring boot", "asp.net", "c#", "c++",
            "golang", "golang developer", "golang engineer", "go developer", "go engineer", "java",
            "mainframe", "sap", "salesforce", "drupal", "magento", "engineering manager",
            "project manager", "product manager", "general manager", "solution architect",
            "enterprise architect", "tech architect", "technical architect", "sr. manager",
            "gis", "oac", "intershop", "erp", "pega", "servicenow", "intern", "internship",
            "it support", "helpdesk", "service desk", "it engineer",
            # Support family (run-631 dump audit): matches the Instahyre
            # unified set — hybrid titles leaked there ("Support Engineer,
            # Backend"); same gap here.
            "technical support", "application support", "support engineer",
            "product support", "desktop support",
            "systems engineer", "security engineer", "cybersecurity", "infosec", "soc analyst",
            "data scientist", "etl", "big data", "snowflake", "teradata", "bi developer",
            "powerbi", "tableau", "data warehousing", "databricks", "dba", "database administrator",
            "oracle dba", "content writer", "seo",
            "android", "ios", "react native", "mobile", "mobile app", "mobile developer", "mobile engineer", "mobile application developer",
            "flutter", "swift", "kotlin",
            # Infra-only roles stay out; DevOps/Cloud/SRE are in scope.
            "infrastructure engineer",
            "phd", "ph.d", "research scientist", "ai researcher",
            # Core ML / research / tool-only-data titles: this resume has no
            # model training, CV, MLOps, or BI/ETL/warehouse history, so these
            # burn quota on recruiter rejections. AI-application roles stay
            # eligible; data-engineering, QA, DevOps and SRE titles are in scope
            # and are deliberately absent from this list.
            # NOTE (runs 633/641): bare "ml" must NOT sit in this set — the
            # token-boundary match also fires on "AI/ML"/"AI ML" *application*
            # titles that the combined include list deliberately wants
            # ('ai ml', 'ai/ml'), and exclude-first ordering made that include
            # entry dead (11 collateral rejects since run 630). Phrase guards
            # ("ml engineer", "ml developer", "machine learning") still block
            # ("ml engineer", "ml developer") also token-match "AI/ML Engineer"
            # (slash = boundary), so they live in the INCLUDE list instead:
            # pure-ML titles ("ML Engineer") match zero include terms and
            # reject at the include gate; AI/ML combos win on 'ai ml'/'ai/ml'.
            "machine learning",
            "deep learning", "nlp", "computer vision", "prompt engineer",
            "research associate", "research analyst", "applied scientist",
            "mlops", "mlops engineer", "rpa", "automation anywhere", "uipath", "ui path", "blue prism", "blueprism", "power automate", "flexcube",
            "scala", "sugar crm", "sugarcrm",
            "ux designer", "ui designer", "product designer", "graphic designer",
            "quantum", "hpc", "pyspark", "pl/sql", "plsql", "pl sql", "odi", "oracle data integrator", "staff", "apprentice", "outsystems", "geospatial", "oci", "oracle cloud infrastructure", "sfmc",
        }

        c_skills = [
            "python", "node", "react", "typescript", "fastapi", "nextjs", "aws",
            "generative ai", "agentic ai", "llm", "rag", "mlops", "langgraph", "django", "mern", "frontend", "backend", "full stack"
        ]
        s_skills = [
            "api", "rest", "graphql", "postgresql", "mongodb", "redis", "docker",
            "kubernetes", "aws bedrock", "prompt engineering", "vector database", "qa", "automation", "sdet", "ci/cd", "microservices"
        ]
        b_skills = ["testing", "pytest", "jest", "git", "github", "jira", "agile", "scrum", "debugging"]

        cutshort_limit = max((p.platform_limits.get("cutshort", 40) for p in active), default=40)

        max_exp = max((p.filters.experience.max_years for p in active if p.filters and p.filters.experience), default=3.5)
        unified_filters = FilterRules(
            title_must_include_any=combined_includes,
            title_must_exclude_any=sorted(forbidden_tech_and_seniority),
            description_must_exclude_any=[
                "bpo", "commission only", "unpaid", "registration fee", "security deposit",
                "prefers women", "women diversity", "women-only", "women only", "female only", "female diversity", "diversity drive"
            ],
            experience=ExperienceRange(min_years=0, max_years=max_exp),
            min_salary_lpa=5.0,
            max_posted_days=3,
            require_easy_apply=True,
            skip_walkin=True,
        )

        merged_answers: dict[str, str] = {}
        for p in reversed(active):
            merged_answers.update(p.answers)

        return JobProfile(
            name="Cutshort Unified (AI & Full Stack)",
            enabled=True,
            priority=1,
            account="primary",
            experience_years=float(
                self.experience.total_years
                if self.experience.total_years is not None
                else (self.experience.default_years or 0)
            ),
            use_recommended=True,
            platform_limits={"cutshort": cutshort_limit},
            min_rank_score=0.0,
            title_keywords=combined_includes[:30],
            core_skills=c_skills,
            secondary_skills=s_skills,
            bonus_skills=b_skills,
            filters=unified_filters,
            answers=merged_answers,
        )

    # NOTE: LinkedIn runs per-profile SEQUENTIALLY (no unified pass): each
    # profile issues its own targeted track query. The synthesizer that used
    # to merge both personas into one pass was removed 2026-10-04 (low
    # volume under one broad query); other single-account platforms keep
    # their own unified builders below.
    def get_unified_hiringcafe_profile(self) -> JobProfile:
        """
        Synthesize a single unified JobProfile for HiringCafe covering both
        job families in one pass. HiringCafe is login-free and every item is
        a direct company ATS link, so the platform never applies — the only
        consumer is the Sidekick outbox. One profile per run keeps discovery
        to a single scrape instead of N per-profile passes.
        """
        active = [p for p in self.profiles if p.enabled]
        if not active:
            raise ConfigError("No active profiles configured to synthesize HiringCafe profile.")
        if len(active) == 1:
            return active[0]

        # Interleaved title keywords (round-robin across personas) so the
        # platform's [:8] search-term slice stays persona-balanced instead of
        # inheriting whichever profile happens to be listed first.
        per_profile_terms: list[list[str]] = []
        for p in active:
            terms = [t.strip().lower() for t in (getattr(p, "title_keywords", []) or [])]
            per_profile_terms.append([t for t in terms if t])
        search_terms: list[str] = []
        seen_terms: set[str] = set()
        for group in zip(*per_profile_terms):
            for t in group:
                if t not in seen_terms:
                    seen_terms.add(t)
                    search_terms.append(t)
        for terms in per_profile_terms:
            for t in terms:
                if t not in seen_terms:
                    seen_terms.add(t)
                    search_terms.append(t)

        hc_limit = max((p.platform_limits.get("hiringcafe", 25) for p in active), default=25)
        max_exp = max((p.filters.experience.max_years for p in active if p.filters and p.filters.experience), default=3.5)

        merged_answers: dict[str, str] = {}
        for p in reversed(active):
            merged_answers.update(p.answers or {})

        return JobProfile(
            name="HiringCafe Unified (AI & Full Stack)",
            enabled=True,
            priority=1,
            account="primary",
            experience_years=float(
                self.experience.total_years
                if self.experience.total_years is not None
                else (self.experience.default_years or 0)
            ),
            use_recommended=True,
            platform_limits={"hiringcafe": hc_limit},
            min_rank_score=0.0,
            title_keywords=search_terms[:30],
            core_skills=[
                "python", "node", "react", "typescript", "fastapi", "nextjs", "aws",
                "generative ai", "agentic ai", "llm", "rag", "mlops", "langgraph", "django",
                "mern", "frontend", "backend", "full stack",
            ],
            secondary_skills=[
                "api", "rest", "graphql", "postgresql", "mongodb", "redis", "docker",
                "kubernetes", "aws bedrock", "prompt engineering", "vector database",
                "qa", "automation", "sdet", "ci/cd", "microservices",
            ],
            bonus_skills=["testing", "pytest", "jest", "git", "github", "jira", "agile", "scrum", "debugging"],
            filters=FilterRules(
                # NOTE: "lead" stays allowed (repo-wide policy: seniority is
                # guarded by the 0-3.5y experience gate, and Sidekick's /apply
                # path applies lead-titled roles without a title check).
                title_must_include_any=list(search_terms),
                title_must_exclude_any=[
                    "principal", "architect", "manager",
                    "trainer", "sales", "presales", "pre-sales", "bpo",
                    "php", "wordpress", ".net", "dotnet", "dot net",
                    "intern", "internship",
                    # Core ML / research / tool-only-data roles: no resume
                    # support, so they waste the queue. Data-engineering, QA and
                    # SRE titles are in scope (see unified profile notes).
                    # NOTE (run 641 mirrors): bare "ml" (and the "ml engineer"/
                    # "ml developer" phrases) must NOT sit here — they token-
                    # match "AI/ML" application titles wanted by the include
                    # list. Caveat: this hiringcafe include set contains the
                    # bare term "developer", so a pure "ML Developer" title
                    # passes its include gate (accepted trade-off: no such
                    # reject recorded in runs >= 630, and AI-application
                    # eligibility wins per user policy). "machine learning"
                    # still blocks pure-ML research titles.
                    "machine learning",
                    "deep learning", "nlp", "computer vision", "prompt engineer",
                    "research associate", "research analyst", "applied scientist",
                    "mlops", "mlops engineer", "rpa", "automation anywhere", "uipath", "ui path", "blue prism", "blueprism", "power automate", "flexcube",
                    "golang", "java",
                    "android", "ios", "flutter", "swift", "kotlin",
                    "scala", "sugar crm", "sugarcrm",
                    "ux designer", "ui designer", "product designer", "graphic designer",
                    "quantum", "hpc", "pyspark", "pl/sql", "plsql", "pl sql", "odi", "oracle data integrator", "staff", "apprentice", "outsystems", "geospatial", "oci", "oracle cloud infrastructure", "sfmc",
                ],
                description_must_exclude_any=[
                    "bpo", "commission only", "unpaid", "registration fee", "security deposit",
                ],
                experience=ExperienceRange(min_years=0, max_years=max_exp),
                min_salary_lpa=None,
                max_posted_days=3,
                min_rating=None,
                require_easy_apply=False,
                skip_walkin=True,
            ),
            answers=merged_answers,
        )

    def get_unified_wellfound_profile(self) -> JobProfile:
        """
        Synthesize a single unified JobProfile for Wellfound combining
        Full Stack and AI/Python engineering tracks. Wellfound only has one
        candidate account, so this covers both job families in a single
        session while enforcing strict 7-day (past week) freshness.
        """
        active = [p for p in self.profiles if p.enabled]
        if not active:
            raise ConfigError("No active profiles configured to synthesize Wellfound profile.")

        if len(active) == 1:
            return active[0]

        combined_includes: list[str] = []
        seen_inc: set[str] = set()
        for p in active:
            if p.filters and p.filters.title_must_include_any:
                for term in p.filters.title_must_include_any:
                    t = term.strip().lower()
                    if t and t not in seen_inc:
                        seen_inc.add(t)
                        combined_includes.append(t)

        # Startup title variants verified against full application-engineering JDs.
        for term in ("voice engineer", "ai deployment specialist"):
            if term not in seen_inc:
                combined_includes.append(term)

        # User-first policy: title allowlists come from the base profiles
        # (which explicitly want QA/testing roles). No per-platform QA strip
        # here — seniority is guarded by the experience gates, not the title
        # blocklist (same as LinkedIn/Cutshort/Instahyre: "lead" stays allowed).
        forbidden_tech_and_seniority = {
            "principal", "architect", "manager", "director", "head of",
            "trainer", "sales", "presales", "pre-sales", "bpo",
            "php", "wordpress", ".net", "dotnet", "dot net", "spring boot", "asp.net", "c#", "c++",
            "golang", "golang developer", "golang engineer", "go developer", "go engineer", "java",
            "mainframe", "sap", "salesforce", "drupal", "magento", "engineering manager",
            "project manager", "product manager", "general manager", "solution architect",
            "enterprise architect", "tech architect", "technical architect", "sr. manager",
            "gis", "oac", "intershop", "erp", "pega", "servicenow", "intern", "internship",
            "it support", "helpdesk", "service desk", "it engineer",
            # Support family (run-631 dump audit): matches the Instahyre
            # unified set — hybrid titles leaked there ("Support Engineer,
            # Backend"); same gap here.
            "technical support", "application support", "support engineer",
            "product support", "desktop support",
            "systems engineer", "security engineer", "cybersecurity", "infosec", "soc analyst",
            "data scientist", "etl", "big data", "snowflake", "teradata", "bi developer",
            "powerbi", "tableau", "data warehousing", "databricks", "dba", "database administrator",
            "oracle dba", "content writer", "seo",
            "android", "ios", "react native", "mobile", "mobile app", "mobile developer", "mobile engineer", "mobile application developer",
            "flutter", "swift", "kotlin",
            "infrastructure engineer",
            "phd", "ph.d", "research scientist", "ai researcher",
            # Core ML / research / tool-only-data titles: this resume has no
            # model training, CV, MLOps, or BI/ETL/warehouse history, so these
            # burn quota on recruiter rejections. AI-application roles stay
            # eligible; data-engineering, QA, DevOps and SRE titles are in scope
            # and are deliberately absent from this list.
            # NOTE (runs 633/641): bare "ml" must NOT sit in this set — the
            # token-boundary match also fires on "AI/ML"/"AI ML" *application*
            # titles that the combined include list deliberately wants
            # ('ai ml', 'ai/ml'), and exclude-first ordering made that include
            # entry dead (11 collateral rejects since run 630). Phrase guards
            # ("ml engineer", "ml developer", "machine learning") still block
            # ("ml engineer", "ml developer") also token-match "AI/ML Engineer"
            # (slash = boundary), so they live in the INCLUDE list instead:
            # pure-ML titles ("ML Engineer") match zero include terms and
            # reject at the include gate; AI/ML combos win on 'ai ml'/'ai/ml'.
            "machine learning",
            "deep learning", "nlp", "computer vision", "prompt engineer",
            "research associate", "research analyst", "applied scientist",
            "mlops", "mlops engineer", "rpa", "automation anywhere", "uipath", "ui path", "blue prism", "blueprism", "power automate", "flexcube",
            "scala", "sugar crm", "sugarcrm",
            "ux designer", "ui designer", "product designer", "graphic designer",
            "quantum", "hpc", "pyspark", "pl/sql", "plsql", "pl sql", "odi", "oracle data integrator", "staff", "apprentice", "outsystems", "geospatial", "oci", "oracle cloud infrastructure", "sfmc",
        }

        c_skills = [
            "python", "node", "react", "typescript", "fastapi", "nextjs", "aws",
            "generative ai", "agentic ai", "llm", "rag", "langgraph", "django", "mern", "frontend", "backend", "full stack"
        ]
        s_skills = [
            "api", "rest", "graphql", "postgresql", "mongodb", "redis", "docker",
            "kubernetes", "aws bedrock", "prompt engineering", "vector database", "ci/cd", "microservices"
        ]
        b_skills = ["testing", "pytest", "jest", "git", "github", "jira", "agile", "scrum", "debugging"]

        wellfound_limit = max((p.platform_limits.get("wellfound", 50) for p in active), default=50)

        max_exp = max((p.filters.experience.max_years for p in active if p.filters and p.filters.experience), default=3.5)
        unified_filters = FilterRules(
            title_must_include_any=combined_includes,
            title_must_exclude_any=sorted(forbidden_tech_and_seniority),
            description_must_exclude_any=[
                "bpo", "commission only", "unpaid", "registration fee", "security deposit",
                # Mandatory model-training ownership in run 706's FractionAI JD;
                # optional MLOps exposure must not block application-AI roles.
                "own the full mlops lifecycle", "deep expertise in data science workflows",
                "prefers women", "women diversity", "women-only", "women only", "female only", "female diversity", "diversity drive"
            ],
            experience=ExperienceRange(min_years=0, max_years=max_exp),
            min_salary_lpa=5.0,
            max_posted_days=7,
            require_easy_apply=False,
            skip_walkin=True,
        )

        merged_answers: dict[str, str] = {}
        for p in reversed(active):
            merged_answers.update(p.answers)

        return JobProfile(
            name="Wellfound Unified (AI & Full Stack)",
            enabled=True,
            priority=1,
            account="primary",
            experience_years=float(
                self.experience.total_years
                if self.experience.total_years is not None
                else (self.experience.default_years or 0)
            ),
            use_recommended=True,
            platform_limits={"wellfound": wellfound_limit},
            min_rank_score=0.0,
            title_keywords=combined_includes[:30],
            core_skills=c_skills,
            secondary_skills=s_skills,
            bonus_skills=b_skills,
            filters=unified_filters,
            answers=merged_answers,
        )



    # ------------------------------------------------------------------ load
    @classmethod
    def load(cls, path: Path | str | None = None) -> AgentConfig:
        settings = get_settings()
        target = Path(path) if path else settings.config_path
        if not target.is_absolute():
            target = PROJECT_ROOT / target
        if not target.exists():
            example = target.with_name("config.example.yaml")
            hint = f" Copy {example} to {target} and edit it." if example.exists() else ""
            raise ConfigError(f"Config file not found: {target}.{hint}")

        try:
            raw = yaml.safe_load(_interpolate(target.read_text(encoding="utf-8"))) or {}
        except yaml.YAMLError as exc:
            raise ConfigError(f"{target} is not valid YAML: {exc}") from exc
        if not isinstance(raw, dict):
            raise ConfigError(f"{target} must contain a YAML mapping at the top level")

        try:
            config = cls.model_validate(raw)
        except Exception as exc:
            raise ConfigError(f"Invalid configuration in {target}:\n{exc}") from exc

        # HEADLESS in the environment is an operational override (a human
        # debugging a run needs to see the browser), so it wins over the file.
        if settings.headless is not None:
            config.browser.headless = settings.headless
        if not config.profiles:
            raise ConfigError(f"{target} defines no profiles — nothing to run")
        return config


def _interpolate(text: str) -> str:
    """Expand `${VAR}` and `${VAR:-default}` from the environment."""

    def replace(match: re.Match[str]) -> str:
        name, default = match.group(1), match.group(2)
        value = os.environ.get(name)
        if value is None:
            if default is None:
                raise ConfigError(f"config references ${{{name}}} but it is not set")
            return default
        return value

    return _ENV_REF.sub(replace, text)


def load_config(path: Path | str | None = None) -> AgentConfig:
    """Module-level convenience wrapper used by the CLI and the scheduler."""
    return AgentConfig.load(path)
