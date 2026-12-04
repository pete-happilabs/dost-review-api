import inspect
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import urlsplit

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from app import batch_engine
from app.config import settings
from app.database import (
    close_onboard_pool,
    close_pool,
    create_onboard_pool,
    create_pool,
    run_migrations,
)
from app.main import app
from app.risk import mapping, metrics, service, store
from tests import risk_fakes
from tests.risk_fakes import FakeStore

VENDORED_ENGINE = Path(__file__).resolve().parent.parent / "vendor" / "engine.py"

# Finding F2: the suite tests the engine that SHIPS. app/batch_engine.py prefers
# ENGINE_PATH (the environment, or a developer's .env) over vendor/engine.py, so on a
# machine with a sibling dost-reputation checkout every test ran against that checkout
# and a stale vendored copy passed. Pinned here, at import, before anything can load an
# engine; the `vendored_engine` fixture below then checks that it held.
settings.engine_path = ""
batch_engine._engine_mod = None
batch_engine._engine_fn = None

_DEFAULT_DSN = "postgresql://dost:dost@localhost:5433/dost_reviews"
_LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")


def _test_dsn() -> str:
    """The database the suite runs against: the throwaway local one, or TEST_DATABASE_URL
    for a second local database (two runs at once must not share one).

    Every test DELETEs the contents of the service's tables afterwards. A DSN that is not
    on this machine is therefore refused outright, whatever it claims to be: pointing the
    suite at a shared or real database by accident must fail before the first query. The
    service's own DATABASE_URL is deliberately not read.
    """
    dsn = os.environ.get("TEST_DATABASE_URL") or _DEFAULT_DSN
    host = urlsplit(dsn).hostname
    if host not in _LOCAL_HOSTS:
        raise pytest.UsageError(
            f"TEST_DATABASE_URL points at host {host!r}; the suite deletes table contents "
            "and only runs against a database on localhost")
    return dsn


DSN = _test_dsn()


@pytest_asyncio.fixture(scope="session", loop_scope="session")
async def pool():
    p = await create_pool(DSN)
    await run_migrations(p)
    yield p
    await close_pool()


@pytest_asyncio.fixture(autouse=True, loop_scope="session")
async def cleanup(pool):
    yield
    await pool.execute("DELETE FROM review")
    await pool.execute("DELETE FROM profile_reputation")
    await pool.execute("DELETE FROM batch_run")
    for table in ("signal_event", "conversation_risk", "profile_risk",
                  "outcome_event", "review_queue", "linkage_key", "user_report",
                  "profile_activity", "linkage_confirmed"):
        await pool.execute(f"DELETE FROM {table}")


@pytest_asyncio.fixture(loop_scope="session")
async def onboard(pool):
    """Opt-in: stands up a stand-in for Onboard's `profile` table and points the
    onboard pool at it, enabling profile validation for the tests that request it.

    Deliberately NOT autouse — the rest of the suite must keep running with
    _onboard_pool as None, which is the validation-disabled production path.

    The DDL is copied from Onboard's real migration
    (onboard/prisma/migrations/20260709020000_add_profile_service/migration.sql):
    `id` and `status` are TEXT, because Prisma maps `String @id` to TEXT. Using
    UUID here would make these tests pass against a query that cannot run against
    the actual Onboard database — which is exactly how the uuid[] cast shipped.
    """
    await pool.execute(
        'CREATE TABLE IF NOT EXISTS profile ('
        '"id" TEXT NOT NULL PRIMARY KEY, '
        '"status" TEXT NOT NULL DEFAULT \'ACTIVE\')'
    )
    await pool.execute("DELETE FROM profile")
    p = await create_onboard_pool(DSN)
    yield p
    await close_onboard_pool()
    await pool.execute("DROP TABLE IF EXISTS profile")


@pytest.fixture
def seed_profile(pool):
    """Insert a profile row the way Onboard stores it: id as canonical text."""

    async def _seed(profile_id, status="ACTIVE"):
        await pool.execute(
            "INSERT INTO profile (id, status) VALUES ($1, $2) "
            "ON CONFLICT (id) DO UPDATE SET status = EXCLUDED.status",
            str(profile_id), status,
        )

    return _seed


# -- risk service (fraud layer wave 1) -----------------------------------------------


@pytest.fixture(autouse=True)
def fresh_risk_metrics():
    """The risk counters are process-global; every test starts from zero."""
    metrics.reset()


@pytest.fixture
def fake_store(monkeypatch):
    fs = FakeStore()
    monkeypatch.setattr(service, "get_store", lambda: fs)
    return fs


@pytest.fixture
async def client():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t",
                           headers={"x-access-key": "test"}) as c:
        yield c


@pytest.fixture(scope="session", autouse=True)
def vendored_engine():
    """Every test runs against vendor/engine.py, the copy that ships (finding F2)."""
    engine = batch_engine.load_engine_module()
    loaded = Path(engine.__file__).resolve()
    if loaded != VENDORED_ENGINE:
        pytest.fail(f"the suite loaded the engine from {loaded}, not {VENDORED_ENGINE}: "
                    "ENGINE_PATH must not decide which engine the tests exercise")
    return engine


@pytest.fixture
def wave1_engine():
    """The loaded engine, for a test that needs behaviour only the wave 1 engine has.

    Such a test FAILS against an older vendored copy (pytest_runtest_call below). Wave 1
    has landed, so a copy that does not publish CONSUMED_SIGNALS is a defect, not an
    environment condition: as a skip it turned every contract test green in exactly the
    situation they exist to catch (finding F2).
    """
    return batch_engine.load_engine_module()


def wave2_engine_gaps(engine) -> list[str]:
    """The fraud layer wave 2 names (contract W2 section 1) the engine does not have."""
    gaps = [f"signal {name!r} (not in CONSUMED_SIGNALS)"
            for name in mapping.WAVE2_SYNTHESISED_SIGNALS
            if name not in getattr(engine, "CONSUMED_SIGNALS", ())]
    gaps += [f"derived tag {tag!r} (not in DERIVED_TAGS)"
             for tag in mapping.WAVE2_DERIVED_TAGS.values()
             if tag not in getattr(engine, "DERIVED_TAGS", ())]
    if "activity" not in inspect.signature(engine.process_signals).parameters:
        gaps.append("process_signals keyword 'activity'")
    return gaps


@pytest.fixture
def wave2_engine(wave1_engine):
    """The loaded engine, for a test that needs a wave 2 engine name.

    The engine is vendored last (contract W2 section 1), so until it is, every such test
    FAILS with the missing names in its message (pytest_runtest_call below) - never a
    skip: the integrator must see these go green when the engine lands, and red if it
    lands short.
    """
    return wave1_engine


def _probe(engine, signals, now):
    out, _ = engine.process_signals({"profileId": "probe.account", "state": None,
                                     "now": now.isoformat(), "signals": signals,
                                     "outcomes": []})
    return out


def _probe_report(n, now, weight=None):
    detail = {"reporter": f"probe.reporter.{n}"}
    if weight is not None:
        detail["reporterWeight"] = weight
    return {"tag": "user_report", "conversationId": f"pair:probe{n}",
            "counterpartyId": f"probe.reporter.{n}", "createdAt": now.isoformat(),
            "detail": detail}


def wave3_engine_gaps(engine) -> list[str]:
    """The fraud layer wave 3 behaviour (contract W3 sections 1 and 2) the engine lacks.

    Probed by running the engine, not by looking names up: wave 3 adds no signal or tag
    name, it changes what known names DO, so a wave 2 engine publishes everything a
    name check could ask for and still lets three throwaway reports reach "high".
    """
    if not hasattr(engine, "CONSUMED_SIGNALS") or wave2_engine_gaps(engine):
        return ["the wave 2 engine names (see the wave 2 tests)"]
    now = datetime.now(UTC)
    gaps = []
    try:
        full = _probe(engine, [_probe_report(1, now, 1.0)], now)["riskScore"]
        light = _probe(engine, [_probe_report(1, now, 0.34)], now)["riskScore"]
        if not light < full:
            gaps.append("user_report detail.reporterWeight scaling the report "
                        f"(0.34 scored {light}, 1.0 scored {full})")
        flood = _probe(engine, [_probe_report(n, now, 1.0) for n in range(3)], now)
        if flood["riskTier"] in ("high", "critical"):
            gaps.append("uncorroborated reports capped below 'high' (three reports from "
                        f"three reporters scored {flood['riskTier']!r})")
        ring = {"tag": "shared_linkage", "conversationId": "link:1:vpa:probehash",
                "createdAt": now.isoformat(),
                "detail": {"hashKind": "vpa", "hash": "probehash", "accounts": 5}}
        clear = {"tag": "review_cleared", "conversationId": "linkage:probehash",
                 "createdAt": (now + timedelta(seconds=1)).isoformat()}
        cleared = _probe(engine, [ring, clear], now + timedelta(seconds=1))
        if "linked_identifier_ring" in (cleared.get("riskTags") or {}):
            gaps.append("review_cleared on conversationId 'linkage:<hash>' (no detail) "
                        "clearing that ring")
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        # An engine whose output the probe cannot read is a gap, said as one.
        gaps.append(f"the wave 3 probes ({type(exc).__name__}: {exc})")
    return gaps


@pytest.fixture
def wave3_engine(wave2_engine):
    """The loaded engine, for a test that needs what the wave 3 engine does (contract W3
    sections 1 and 2): reporterWeight, the ceiling on uncorroborated reports, a ring
    cleared through its "linkage:<hash>" conversation. Like wave2_engine, it FAILS
    (never skips) with what is missing until the wave 3 engine is vendored."""
    return wave2_engine


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_call(item):
    """Fail, in the test's own call phase, a test whose engine fixture cannot be met.

    Done here and not inside the fixtures: a fixture that fails is reported as an ERROR
    during setup, which reads as "the suite is broken", not as "this test fails until
    the engine is vendored".
    """
    wanted = getattr(item, "fixturenames", ())
    if "wave1_engine" not in wanted and "wave2_engine" not in wanted:
        return
    engine = batch_engine.load_engine_module()
    if not hasattr(engine, "CONSUMED_SIGNALS"):
        pytest.fail("vendor/engine.py predates fraud layer wave 1: it does not publish "
                    "CONSUMED_SIGNALS", pytrace=False)
    if "wave2_engine" in wanted:
        gaps = wave2_engine_gaps(engine)
        if gaps:
            pytest.fail("vendor/engine.py predates fraud layer wave 2; missing engine "
                        "names: " + "; ".join(gaps), pytrace=False)
    if "wave3_engine" in wanted:
        gaps = wave3_engine_gaps(engine)
        if gaps:
            pytest.fail("vendor/engine.py predates fraud layer wave 3; missing engine "
                        "behaviour: " + "; ".join(gaps), pytrace=False)


class _AnyDatetime(type(datetime)):
    def __instancecheck__(cls, obj):
        return isinstance(obj, datetime)


class _Clock(datetime, metaclass=_AnyDatetime):
    """datetime, with a now() the test moves. Everything else is datetime's."""

    offset = timedelta(0)

    @classmethod
    def now(cls, tz=None):
        return datetime.now(tz) + cls.offset


@pytest.fixture
def clock(monkeypatch):
    # Shared by every risk test module that moves time (here, not imported into each,
    # so a test's `clock` argument is the fixture and nothing it shadows).
    """Move "now" for the service, the stores and the engine alike: clock(-100) is a
    hundred days ago. Records sent while it is moved carry `day=` to match."""
    for module in (service, store, risk_fakes, service.load_engine_module()):
        monkeypatch.setattr(module, "datetime", _Clock)

    def move(days):
        _Clock.offset = timedelta(days=days)

    yield move
    _Clock.offset = timedelta(0)
