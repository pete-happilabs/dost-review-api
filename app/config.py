from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    database_url: str = "postgresql://dost:dost@localhost:5433/dost_reviews"
    anthropic_api_key: str = ""
    batch_cadence_cron: str = "0 6 * * *"
    max_reviews_per_batch: int = 10_000
    rate_limit_per_rater_per_target: int = 5
    engine_path: str = ""
    # C1: Guard access key for API authentication
    guard_access_key: str = ""
    # Onboard DB for profile validation (read-only). Empty = skip validation.
    onboard_database_url: str = ""
    # Hard bound on a single Onboard lookup. Onboard is an optional dependency on
    # the request path: without this, a wedged (as opposed to erroring) Onboard DB
    # hangs review submission forever — the fail-open handler only catches raises.
    onboard_query_timeout: float = 2.0
    # H3: Max retries before dead-lettering a review
    max_review_retries: int = 3
    # H3: RUNNING batches older than this are considered dead (process crashed)
    # and get swept — their PROCESSING reviews are requeued as GATED.
    stale_batch_after_minutes: int = 60
    # M8: Batch scheduler timezone
    batch_timezone: str = "UTC"
    # Fraud layer wave 2: how long the risk path keeps what it stores. Raw signal records,
    # linkage rows, reports, conversation state and CLOSED review items older than this
    # many days are deleted by the daily purge (app/risk/service.purge_expired). Evidence
    # of an OPEN review item is never deleted, whatever its age. Below 1 the purge is off.
    risk_retention_days: int = 180
    risk_purge_cron: str = "30 3 * * *"
    # Which salt the gate's linkage hashes were made with (the gate's record carries no
    # salt id of its own). Rotating CLASSIFIER_HASH_SALT changes every hash, so bump this
    # in the same deploy: rows are joined only within one version, never across.
    risk_linkage_salt_version: str = "1"
    # Linkage hashes that many unrelated accounts legitimately share (the marketplace's
    # own collect handle, a support number), as "kind:hash,kind:hash". Never ringed.
    risk_linkage_ignore: str = ""
    # Fraud layer wave 3: an OPEN review item nobody has worked for this many days is
    # closed as "unsure" by reviewer "expired" (no engine signal), so that what it held
    # back from the purge goes on the normal schedule. Below 1 nothing expires.
    risk_review_max_age_days: int = 60

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Settings()
