import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.auth import verify_guard_key
from app.batch_engine import load_engine_module
from app.batch_runner import sweep_stale_batches
from app.config import settings
from app.database import close_pool, create_onboard_pool, create_pool, run_migrations
from app.models import MULTIMEDIA_MAX_BYTES, REVIEW_TEXT_MAX_CHARS
from app.routes import batch, health, outcomes, reports, reputation, reviews, risk, signals
from app.scheduler import start_scheduler, stop_scheduler

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # M4: Set API key env var for engine — document this contract
    os.environ.setdefault("ANTHROPIC_API_KEY", settings.anthropic_api_key)

    # M4: Warn loudly if API key is empty
    if not settings.anthropic_api_key:
        logger.warning("ANTHROPIC_API_KEY is not set — batch processing will fail")

    # C1: Auth fails OPEN when no key is configured (dev convenience) — make
    # that state impossible to miss in logs so it never reaches production silently.
    if not settings.guard_access_key:
        logger.warning(
            "GUARD_ACCESS_KEY is not set — API authentication is DISABLED; "
            "all endpoints are open"
        )

    pool = await create_pool(settings.database_url)
    await run_migrations(pool)

    # Profile validation fails open at query time by design, so it must fail open
    # at startup too: an unguarded create_onboard_pool() turns an optional read-only
    # dependency into a hard boot dependency, and every pod restarting during an
    # Onboard blip crash-loops instead of serving with validation disabled.
    if settings.onboard_database_url:
        try:
            await create_onboard_pool(
                settings.onboard_database_url,
                command_timeout=settings.onboard_query_timeout,
            )
            logger.info("Onboard DB connected — profile validation enabled")
        except Exception:
            logger.exception(
                "Onboard DB unreachable — profile validation DISABLED; "
                "reviews will be accepted without profile checks"
            )
    else:
        logger.warning("ONBOARD_DATABASE_URL not set — profile validation disabled")

    # H3: Sweep stale RUNNING batches from previous process crashes
    await sweep_stale_batches(pool)

    preload_engine()

    start_scheduler()
    logger.info("Review API started — batch cron: %s", settings.batch_cadence_cron)
    yield
    stop_scheduler()
    await close_pool()


def preload_engine() -> bool:
    """Import the engine at boot instead of inside the first ingest (finding F1).

    Loaded lazily, the first record after every deploy paid for the import inside its
    request, and a missing or broken engine file was only discovered by that record: the
    service came up green and every ingest answered 500. Loaded here, the cost is paid
    before the port opens and the failure is one loud line in the boot log.

    A failure does not stop the boot: reviews, reputation reads and the status route do
    not need the engine, and /api/v1/risk/status is where the error is then reported.
    """
    try:
        module = load_engine_module()
    except Exception:
        logger.exception("Engine could not be loaded at startup - risk ingest and the "
                         "reputation batch will fail until it can")
        return False
    logger.info("Engine loaded from %s", getattr(module, "__file__", "?"))
    return True


app = FastAPI(title="DOST Review API", version="1.0.0", lifespan=lifespan)


# C1: Auth middleware — verify Guard access key on all non-public endpoints
@app.middleware("http")
async def auth_middleware(request: Request, call_next):
    try:
        await verify_guard_key(request)
    except Exception as exc:
        if hasattr(exc, "status_code"):
            return JSONResponse(
                {"detail": exc.detail}, status_code=exc.status_code
            )
        raise
    return await call_next(request)


# Fraud layer wave 3 (contract W3 section 5, finding W2-I9): every POST body is capped
# BEFORE anything parses it. The records and reports this service takes are a few KB; the
# record model keeps undeclared fields verbatim, so a 2 MB record was stored as sent and
# then kept for the whole retention period. The one larger body is a review, and its cap
# is sized from what its model accepts (app/models.py), so no review the model takes is
# refused: MULTIMEDIA_MAX_BYTES as the model measures it (json.dumps, non-ASCII escaped,
# which is also how most clients send it), plus the text at its worst on the wire - a
# character outside the BMP escaped as a surrogate pair, "\udXXX\udXXX", 12 bytes - plus
# room for the ids, the timestamp and the keys. A flat 128 KB refused a valid review of
# Hindi text and emoji sent with escaped non-ASCII (finding RV3-RISK-10).
BODY_LIMIT_BYTES = 64 * 1024
REVIEW_ESCAPED_CHAR_MAX_BYTES = 12
REVIEW_ENVELOPE_BYTES = 4096
REVIEW_BODY_LIMIT_BYTES = (MULTIMEDIA_MAX_BYTES
                           + REVIEW_TEXT_MAX_CHARS * REVIEW_ESCAPED_CHAR_MAX_BYTES
                           + REVIEW_ENVELOPE_BYTES)
BODY_LIMIT_BYTES_BY_PATH = {"/api/v1/reviews": REVIEW_BODY_LIMIT_BYTES}
_CAPPED_METHODS = ("POST", "PUT", "PATCH")


def body_limit(path: str) -> int:
    return BODY_LIMIT_BYTES_BY_PATH.get(path.rstrip("/") or path, BODY_LIMIT_BYTES)


class BodyLimit:
    """413 for a request body over body_limit(path), decided from Content-Length when
    the client sends it and by counting otherwise (a chunked body declares none). The
    body is read here, at most the limit, and handed on unchanged: a route never sees
    the first byte of one that is too large."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("method") not in _CAPPED_METHODS:
            await self.app(scope, receive, send)
            return
        limit = body_limit(scope.get("path", ""))
        declared = dict(scope.get("headers") or []).get(b"content-length")
        if declared is not None:
            try:
                too_large = int(declared) > limit
            except ValueError:
                too_large = False      # counted below like a body that declares nothing
            if too_large:
                await self._refuse(scope, receive, send, limit)
                return
        messages: list[Message] = []
        size = 0
        while True:
            message = await receive()
            messages.append(message)
            if message["type"] != "http.request":
                break                  # the client went away; the app sees that too
            size += len(message.get("body", b""))
            if size > limit:
                await self._refuse(scope, receive, send, limit)
                return
            if not message.get("more_body"):
                break

        async def replay() -> Message:
            return messages.pop(0) if messages else await receive()

        await self.app(scope, replay, send)

    @staticmethod
    async def _refuse(scope: Scope, receive: Receive, send: Send, limit: int) -> None:
        logger.warning("request body over %d bytes refused: %s %s", limit,
                       scope.get("method"), scope.get("path"))
        await JSONResponse({"detail": f"request body is larger than {limit} bytes"},
                           status_code=413)(scope, receive, send)


# Added after the auth middleware, so it wraps it: the size is checked first.
app.add_middleware(BodyLimit)

app.include_router(health.router)
app.include_router(reviews.router)
app.include_router(reputation.router)
app.include_router(batch.router)
app.include_router(signals.router)
app.include_router(risk.router)
app.include_router(outcomes.router)
app.include_router(reports.router)
