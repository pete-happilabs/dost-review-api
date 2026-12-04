"""Migrations run on EVERY startup (run_migrations re-executes all files),
so every file must be idempotent. The bare ADD CONSTRAINT statements in 002
crashed the second boot with DuplicateObjectError before being wrapped in
guarded DO blocks."""
import re
from pathlib import Path

import asyncpg
import pytest

from app.database import run_migrations
from app.risk import mapping, store


@pytest.mark.asyncio
async def test_migrations_are_idempotent(pool):
    # The session fixture already ran migrations once; running them again
    # simulates an app restart. Twice more for good measure.
    await run_migrations(pool)
    await run_migrations(pool)


RISK_TABLES = {"signal_event", "conversation_risk", "profile_risk", "outcome_event", "review_queue"}
WAVE2_TABLES = {"linkage_key", "user_report", "profile_activity"}


@pytest.mark.asyncio
async def test_004_creates_risk_tables(pool):
    rows = await pool.fetch(
        "SELECT table_name FROM information_schema.tables "
        "WHERE table_schema = 'public' AND table_name = ANY($1::text[])",
        list(RISK_TABLES),
    )
    assert {r["table_name"] for r in rows} == RISK_TABLES


@pytest.mark.asyncio
async def test_signal_event_dedupes_on_session_and_event(pool):
    # Ingest is at-least-once (dost-talk retries); a replayed record must not
    # accumulate twice, so the (session_id, event_id) pair is UNIQUE.
    # Since 006 this is the dedupe key only for a record WITHOUT a record_id (a sender
    # that predates the contract, and every older row) - which is what this inserts.
    insert = (
        "INSERT INTO signal_event (session_id, event_id, sender_profile_id, "
        "model_version, verdict, record) VALUES ('s1', 'e1', 'hum.a', 'v1', 'suspicious', '{}')"
    )
    try:
        await pool.execute(insert)
        with pytest.raises(asyncpg.UniqueViolationError):
            await pool.execute(insert)
    finally:
        await pool.execute("DELETE FROM signal_event WHERE session_id = 's1'")


@pytest.mark.asyncio
async def test_an_item_without_a_conversation_is_still_one_open_per_profile(pool):
    # What 005 guaranteed, and 008 keeps for an item that names no conversation (an
    # outcome posted without one): a persistently high-risk account does not pile up OPEN
    # rows. store.open_review_item's ON CONFLICT is what keeps the insert from raising.
    insert = (
        "INSERT INTO review_queue (profile_id, session_id, reason, risk_score, status) "
        "VALUES ('hum.mig.1', $1, 'score', 72.0, $2)"
    )
    try:
        await pool.execute(insert, "S1", "OPEN")
        with pytest.raises(asyncpg.UniqueViolationError):
            await pool.execute(insert, "S2", "OPEN")
        # The index is partial: a decided row does not block a fresh OPEN one, and any
        # number of non-OPEN rows may coexist.
        await pool.execute(insert, "S3", "EXPIRED")
        await pool.execute(insert, "S4", "EXPIRED")
        assert await pool.fetchval(
            "SELECT count(*) FROM review_queue WHERE profile_id='hum.mig.1'") == 3
    finally:
        await pool.execute("DELETE FROM review_queue WHERE profile_id = 'hum.mig.1'")


# -- 006: record identity (fraud layer wave 1) ----------------------------------------

MIGRATIONS = Path(__file__).resolve().parent.parent / "migrations"

SIGNAL_INSERT = (
    "INSERT INTO signal_event (session_id, event_id, sender_profile_id, model_version, "
    "verdict, record, record_id) VALUES ($1, $2, 'hum.mig.6', 'v1', 'accept', '{}', $3)"
)


async def _unique_constraints(conn, table="signal_event"):
    rows = await conn.fetch(
        "SELECT conname FROM pg_constraint WHERE conrelid = $1::regclass AND contype = 'u'",
        table)
    return {r["conname"] for r in rows}


@pytest.mark.asyncio
async def test_006_adds_the_record_identity_columns(pool):
    rows = await pool.fetch(
        "SELECT column_name, is_nullable FROM information_schema.columns "
        "WHERE table_schema = 'public' AND table_name = 'signal_event'")
    columns = {r["column_name"]: r["is_nullable"] for r in rows}
    # All nullable: rows written before 006 have none of them, and a sender that predates
    # the contract still sends none of them.
    for name in ("record_id", "conversation_key", "counterparty_profile_id", "event_ts",
                 "derived_tags"):
        assert columns.get(name) == "YES", name
    # The legacy routing column is still there, untouched.
    assert "receiver_profile_id" in columns
    # The UNIQUE (session_id, event_id) that 004 created is gone: with it, a reused eventId
    # under a new record_id could not be stored at all.
    async with pool.acquire() as conn:
        assert await _unique_constraints(conn) == set()


@pytest.mark.asyncio
async def test_006_dedupe_keys(pool):
    try:
        # With a record_id: unique on it alone. The client-chosen (session, event) pair may
        # repeat - that is the attack 006 closes - and may even differ on a redelivery.
        await pool.execute(SIGNAL_INSERT, "s6", "e1", "rec-1")
        await pool.execute(SIGNAL_INSERT, "s6", "e1", "rec-2")
        with pytest.raises(asyncpg.UniqueViolationError):
            await pool.execute(SIGNAL_INSERT, "s6-other", "e9", "rec-1")
        # Without one: the old pair, and it does not collide with rows that have an id.
        await pool.execute(SIGNAL_INSERT, "s6", "e1", None)
        with pytest.raises(asyncpg.UniqueViolationError):
            await pool.execute(SIGNAL_INSERT, "s6", "e1", None)
        assert await pool.fetchval(
            "SELECT count(*) FROM signal_event WHERE sender_profile_id='hum.mig.6'") == 3
    finally:
        await pool.execute("DELETE FROM signal_event WHERE sender_profile_id = 'hum.mig.6'")


@pytest.mark.asyncio
async def test_006_upgrades_a_database_that_already_has_rows(pool):
    """The path production takes: the 004 schema with rows in it, then 006 on the next boot.

    Run in a scratch schema on one connection, so the shared tables are never touched.
    The old constraint is renamed first: 006 finds it by its columns, not by the name
    Postgres happened to give it.
    """
    old_schema = (MIGRATIONS / "004_risk.sql").read_text(encoding="utf-8")
    upgrade = (MIGRATIONS / "006_signal_record_identity.sql").read_text(encoding="utf-8")
    legacy_insert = (
        "INSERT INTO signal_event (session_id, event_id, sender_profile_id, "
        "receiver_profile_id, model_version, verdict, record) "
        "VALUES ($1, $2, 'hum.old.1', 'agent.dpa.dost', 'gate-old', 'accept', $3::jsonb)"
    )
    async with pool.acquire() as conn:
        await conn.execute("DROP SCHEMA IF EXISTS mig006 CASCADE")
        await conn.execute("CREATE SCHEMA mig006")
        try:
            await conn.execute("SET search_path TO mig006")
            await conn.execute(old_schema)
            await conn.execute(legacy_insert, "S-old", "E1", '{"ts": "not a timestamp"}')
            await conn.execute(legacy_insert, "S-old", "E2", '{"ts": "2026-09-01T10:00:00Z"}')
            await conn.execute("INSERT INTO conversation_risk (session_id, state) "
                               "VALUES ('S-old', '{\"turns\": 2}')")
            assert await _unique_constraints(conn) == {"signal_event_session_id_event_id_key"}
            await conn.execute("ALTER TABLE signal_event RENAME CONSTRAINT "
                               "signal_event_session_id_event_id_key TO renamed_by_a_dba")

            await conn.execute(upgrade)
            await conn.execute(upgrade)          # every boot re-runs it

            rows = await conn.fetch(
                "SELECT event_id, record_id, conversation_key, counterparty_profile_id, "
                "receiver_profile_id, event_ts, derived_tags FROM signal_event ORDER BY event_id")
            assert [r["event_id"] for r in rows] == ["E1", "E2"]       # nothing lost
            for r in rows:
                # Old rows keep the key they were folded under, and keep saying what they
                # always said about the receiver. The unknowns stay NULL: no guess, and no
                # cast of a legacy ts that might not parse (the one on E1 does not).
                assert r["conversation_key"] == "S-old"
                assert r["receiver_profile_id"] == "agent.dpa.dost"
                assert r["record_id"] is None and r["counterparty_profile_id"] is None
                assert r["event_ts"] is None and r["derived_tags"] is None
            assert await conn.fetchval(
                "SELECT state FROM conversation_risk WHERE session_id='S-old'") is not None
            assert await _unique_constraints(conn) == set()

            # Old rows still dedupe on the old pair; new records dedupe on record_id.
            with pytest.raises(asyncpg.UniqueViolationError):
                await conn.execute(legacy_insert, "S-old", "E1", "{}")
            new_insert = (
                "INSERT INTO signal_event (session_id, event_id, sender_profile_id, "
                "model_version, verdict, record, record_id, conversation_key) "
                "VALUES ('S-old', 'E1', 'hum.old.1', 'gate-new', 'accept', '{}', $1, 'pair:abc')")
            await conn.execute(new_insert, "rec-1")
            with pytest.raises(asyncpg.UniqueViolationError):
                await conn.execute(new_insert, "rec-1")
            assert await conn.fetchval("SELECT count(*) FROM signal_event") == 3
        finally:
            await conn.execute("RESET search_path")
            await conn.execute("DROP SCHEMA IF EXISTS mig006 CASCADE")


@pytest.mark.asyncio
async def test_006_backfill_is_idempotent_and_leaves_keyed_rows_alone(pool):
    try:
        await pool.execute(SIGNAL_INSERT, "s6-a", "e1", None)            # as an old row: no key
        await pool.execute(
            "INSERT INTO signal_event (session_id, event_id, sender_profile_id, model_version, "
            "verdict, record, record_id, conversation_key) "
            "VALUES ('s6-b', 'e1', 'hum.mig.6', 'v1', 'accept', '{}', 'rec-b', 'pair:kept')")
        await run_migrations(pool)
        await run_migrations(pool)
        keys = {r["session_id"]: r["conversation_key"] for r in await pool.fetch(
            "SELECT session_id, conversation_key FROM signal_event "
            "WHERE sender_profile_id='hum.mig.6'")}
        assert keys == {"s6-a": "s6-a", "s6-b": "pair:kept"}
    finally:
        await pool.execute("DELETE FROM signal_event WHERE sender_profile_id = 'hum.mig.6'")



# -- 007 / 008: linkage, reports, the review item (fraud layer wave 2) -----------------

ITEM_INSERT = (
    "INSERT INTO review_queue (profile_id, session_id, conversation_key, reason, risk_score, "
    "status) VALUES ('hum.mig.8', 'S', $1, 'report', 72.0, $2)"
)


async def _indexes(conn, table):
    rows = await conn.fetch(
        "SELECT indexname FROM pg_indexes WHERE schemaname = current_schema() "
        "AND tablename = $1", table)
    return {r["indexname"] for r in rows}


@pytest.mark.asyncio
async def test_007_and_008_create_the_wave2_tables_and_columns(pool):
    rows = await pool.fetch(
        "SELECT table_name, column_name FROM information_schema.columns "
        "WHERE table_schema = 'public' AND table_name = ANY($1::text[])",
        [*WAVE2_TABLES, "signal_event", "review_queue", "conversation_risk"])
    columns = {}
    for r in rows:
        columns.setdefault(r["table_name"], set()).add(r["column_name"])
    # The salt version is part of the key: hashes made with different salts never join.
    # scored_at..peers are 009's (when a ring was last scored, a reviewer's clear, and
    # what a "mentioned" identifier is promoted by); held_at and held_as are 011's.
    assert columns["linkage_key"] == {"salt_version", "hash_kind", "hash", "profile_id", "role",
                                      "first_seen", "last_seen", "scored_accounts",
                                      "scored_at", "cleared_at", "promoted", "peers",
                                      "held_at", "held_as"}
    assert columns["profile_activity"] == {"profile_id", "conversation_key",
                                           "counterparty_profile_id", "last_message_at",
                                           "first_message_at"}    # 010
    assert "history_purged_at" in columns["conversation_risk"]
    key = await pool.fetch(
        "SELECT a.attname FROM pg_index i JOIN pg_attribute a ON a.attrelid = i.indrelid "
        "AND a.attnum = ANY(i.indkey) WHERE i.indrelid = 'linkage_key'::regclass "
        "AND i.indisprimary")
    assert {r["attname"] for r in key} == {"salt_version", "hash_kind", "hash", "profile_id"}
    assert {"report_id", "reporter_profile_id", "reported_profile_id", "conversation_key",
            "reason", "note", "scored", "not_scored_reason", "review_item_id",
            "reported_at"} <= columns["user_report"]
    assert "kind" in columns["signal_event"]
    assert {"conversation_key", "triggers", "label", "label_note"} <= columns["review_queue"]


@pytest.mark.asyncio
async def test_008_allows_one_open_item_per_profile_and_conversation(pool):
    try:
        await pool.execute(ITEM_INSERT, "pair:a", "OPEN")
        # A second victim's conversation gets an item of its own: under 005 it could not.
        await pool.execute(ITEM_INSERT, "pair:b", "OPEN")
        with pytest.raises(asyncpg.UniqueViolationError):
            await pool.execute(ITEM_INSERT, "pair:a", "OPEN")
        # Two items with no conversation are the same "no conversation" item, not two.
        await pool.execute(ITEM_INSERT, None, "OPEN")
        with pytest.raises(asyncpg.UniqueViolationError):
            await pool.execute(ITEM_INSERT, None, "OPEN")
        # Closed items never block: any number may share a conversation.
        await pool.execute(ITEM_INSERT, "pair:a", "DECIDED")
        await pool.execute(ITEM_INSERT, "pair:a", "EXPIRED")
        assert await pool.fetchval(
            "SELECT count(*) FROM review_queue WHERE profile_id='hum.mig.8'") == 5
        # A label is one of three words or absent.
        with pytest.raises(asyncpg.CheckViolationError):
            await pool.execute("UPDATE review_queue SET label = 'guilty' "
                               "WHERE profile_id = 'hum.mig.8'")
    finally:
        await pool.execute("DELETE FROM review_queue WHERE profile_id = 'hum.mig.8'")


@pytest.mark.asyncio
async def test_005_does_nothing_once_008_has_run(pool):
    # Every migration file runs again on every boot. Unguarded, 005 would on each restart
    # expire all but the newest OPEN item of a profile and put the per-profile index
    # back, undoing 008 until 008 ran again a moment later - with the items already gone.
    try:
        await pool.execute(ITEM_INSERT, "pair:a", "OPEN")
        await pool.execute(ITEM_INSERT, "pair:b", "OPEN")
        await run_migrations(pool)
        await run_migrations(pool)
        assert await pool.fetchval("SELECT count(*) FROM review_queue "
                                   "WHERE profile_id='hum.mig.8' AND status='OPEN'") == 2
        async with pool.acquire() as conn:
            indexes = await _indexes(conn, "review_queue")
        assert "uq_review_queue_open_conversation" in indexes
        assert "uq_review_queue_open" not in indexes
    finally:
        await pool.execute("DELETE FROM review_queue WHERE profile_id = 'hum.mig.8'")


@pytest.mark.asyncio
async def test_008_counts_one_scored_report_per_reporter_and_reported(pool):
    insert = (
        "INSERT INTO user_report (report_id, reporter_profile_id, reported_profile_id, "
        "conversation_key, reason, scored, reported_at) "
        "VALUES ($1, 'hum.mig.r', $2, 'pair:a', $3, $4, now())")
    try:
        await pool.execute(insert, "r1", "hum.mig.8", "scam", True)
        with pytest.raises(asyncpg.UniqueViolationError):
            await pool.execute(insert, "r2", "hum.mig.8", "spam", True)
        await pool.execute(insert, "r3", "hum.mig.8", "spam", False)     # recorded, not counted
        await pool.execute(insert, "r4", "hum.mig.9", "scam", True)      # another account
        with pytest.raises(asyncpg.UniqueViolationError):
            await pool.execute(insert, "r1", "hum.mig.7", "scam", False)  # the reportId itself
        with pytest.raises(asyncpg.CheckViolationError):
            await pool.execute(insert, "r5", "hum.mig.6", "annoying", False)
    finally:
        await pool.execute("DELETE FROM user_report WHERE reporter_profile_id = 'hum.mig.r'")


@pytest.mark.asyncio
async def test_007_and_008_upgrade_a_wave1_database_that_already_has_rows(pool):
    """The path production takes: the wave 1 schema (004 to 006) with rows in it, then
    every file again, 007 and 008 included, on the next boot and the one after.

    Run in a scratch schema on one connection, so the shared tables are never touched.
    """
    files = {name: (MIGRATIONS / name).read_text(encoding="utf-8") for name in (
        "004_risk.sql", "005_review_queue_single_open.sql", "006_signal_record_identity.sql",
        "007_linkage.sql", "008_reports_review.sql", "009_linkage_holders_activity.sql")}
    wave1 = list(files)[:3]
    signal = ("INSERT INTO signal_event (session_id, event_id, sender_profile_id, "
              "model_version, verdict, record, record_id) "
              "VALUES ('S-old', $1, 'hum.old.1', 'gate-old', 'accept', $2::jsonb, $1)")
    queue = ("INSERT INTO review_queue (profile_id, session_id, reason, risk_score, status) "
             "VALUES ($1, 'S-old', 'score', 70.0, $2)")
    async with pool.acquire() as conn:
        await conn.execute("DROP SCHEMA IF EXISTS mig008 CASCADE")
        await conn.execute("CREATE SCHEMA mig008")
        try:
            await conn.execute("SET search_path TO mig008")
            for name in wave1:
                await conn.execute(files[name])
            await conn.execute(signal, "E1", '{"ts": "2026-09-01T10:00:00Z"}')
            await conn.execute(signal, "E2", '{"kind": "mode_change"}')
            await conn.execute(signal, "E3", '{"kind": ""}')
            await conn.execute(queue, "hum.old.1", "OPEN")
            await conn.execute(queue, "hum.old.1", "EXPIRED")
            await conn.execute(queue, "hum.old.2", "OPEN")
            assert "uq_review_queue_open" in await _indexes(conn, "review_queue")

            for _ in range(2):                       # this boot, and the next one
                for sql in files.values():
                    await conn.execute(sql)

            # Old records know their kind: their own, else "message".
            kinds = {r["event_id"]: r["kind"] for r in await conn.fetch(
                "SELECT event_id, kind FROM signal_event")}
            assert kinds == {"E1": "message", "E2": "mode_change", "E3": "message"}
            # Old review rows are untouched: still OPEN, no conversation, no triggers yet.
            rows = await conn.fetch("SELECT profile_id, status, conversation_key, triggers, "
                                    "label FROM review_queue ORDER BY profile_id, status")
            assert [(r["profile_id"], r["status"]) for r in rows] == [
                ("hum.old.1", "EXPIRED"), ("hum.old.1", "OPEN"), ("hum.old.2", "OPEN")]
            assert all(r["conversation_key"] is None and r["label"] is None
                       and r["triggers"] == "[]" for r in rows)
            # The per-profile index is replaced by the per-conversation one, for good.
            indexes = await _indexes(conn, "review_queue")
            assert "uq_review_queue_open_conversation" in indexes
            assert "uq_review_queue_open" not in indexes
            # ...so an open old item and a new one for a conversation coexist.
            await conn.execute(
                "INSERT INTO review_queue (profile_id, session_id, conversation_key, reason, "
                "risk_score) VALUES ('hum.old.1', 'S-new', 'pair:new', 'report', 10.0)")
            assert await conn.fetchval("SELECT count(*) FROM review_queue "
                                       "WHERE profile_id='hum.old.1' AND status='OPEN'") == 2
            # The label constraint was added once, not once per boot.
            assert await conn.fetchval(
                "SELECT count(*) FROM pg_constraint WHERE conrelid = 'review_queue'::regclass "
                "AND conname = 'review_queue_label_check'") == 1
            assert await conn.fetchval("SELECT count(*) FROM linkage_key") == 0
            assert await conn.fetchval("SELECT count(*) FROM user_report") == 0
        finally:
            await conn.execute("RESET search_path")
            await conn.execute("DROP SCHEMA IF EXISTS mig008 CASCADE")


# -- 009: ring kinds, holders, the purge watermark, activity (wave 2 fix round) --------


@pytest.mark.asyncio
async def test_009_ring_index_covers_exactly_the_kinds_that_can_ring(pool):
    """The partial index's kind list is written out in SQL; the store's read names the
    same kinds. Were one to gain a kind the other lacks, the per-request linkage read
    would silently fall back to walking every link a profile ever pasted (RV2-RISK-01)."""
    definition = await pool.fetchval(
        "SELECT indexdef FROM pg_indexes WHERE schemaname = current_schema() "
        "AND indexname = 'idx_linkage_key_profile_ring'")
    listed = set(re.findall(r"'([a-z0-9_]+)'", definition.split("WHERE", 1)[1]))
    assert listed == set(mapping.LINKAGE_RING_KINDS)
    assert set(re.findall(r"'([a-z0-9_]+)'", store.PostgresRiskStore._RING_KINDS)) == listed
    assert {"idx_linkage_key_owners", "idx_linkage_key_profile_ring"} <= await _indexes(
        pool, "linkage_key")
    assert "idx_review_queue_profile_conversation" in await _indexes(pool, "review_queue")


@pytest.mark.asyncio
async def test_009_backfills_activity_once_from_the_messages_of_the_window(pool):
    """A database that already has messages: the engine's 30-day activity must not read
    zero for every sender on the day 009 lands, and a later boot must not aggregate
    signal_event again (RV2-RISK-08)."""
    files = [(MIGRATIONS / name).read_text(encoding="utf-8") for name in sorted(
        p.name for p in MIGRATIONS.glob("00[4-9]_*.sql"))]
    signal = ("INSERT INTO signal_event (session_id, event_id, sender_profile_id, "
              "model_version, verdict, record, record_id, conversation_key, "
              "counterparty_profile_id, kind, created_at) VALUES ('S', $1, $2, 'v', 'accept', "
              "'{}', $1, $3, $4, $5, now() - make_interval(days => $6))")
    async with pool.acquire() as conn:
        await conn.execute("DROP SCHEMA IF EXISTS mig009 CASCADE")
        await conn.execute("CREATE SCHEMA mig009")
        try:
            await conn.execute("SET search_path TO mig009")
            for sql in files[:-1]:
                await conn.execute(sql)
            await conn.execute(signal, "E1", "hum.a", "pair:a:b", "hum.b", "message", 20)
            await conn.execute(signal, "E2", "hum.a", "pair:a:b", "hum.b", "message", 2)
            await conn.execute(signal, "E3", "hum.a", "pair:a:c", "hum.c", "message", 1)
            await conn.execute(signal, "E4", "hum.a", "pair:a:d", "hum.d", "message", 31)
            await conn.execute(signal, "E5", "hum.a", "pair:a:e", "hum.e", "mode_change", 1)
            for _ in range(2):
                await conn.execute(files[-1])
            rows = await conn.fetch(
                "SELECT conversation_key, counterparty_profile_id, "
                "last_message_at > now() - interval '3 days' AS recent "
                "FROM profile_activity WHERE profile_id = 'hum.a' ORDER BY 1")
            # One row per conversation, at its latest message; nothing for the message
            # older than the window or for the record that is not a message.
            assert [tuple(r) for r in rows] == [("pair:a:b", "hum.b", True),
                                                ("pair:a:c", "hum.c", True)]
            # From here on the service keeps the table; a boot does not refill it.
            await conn.execute(signal, "E6", "hum.a", "pair:a:f", "hum.f", "message", 0)
            await conn.execute(files[-1])
            assert await conn.fetchval("SELECT count(*) FROM profile_activity") == 2
        finally:
            await conn.execute("RESET search_path")
            await conn.execute("DROP SCHEMA IF EXISTS mig009 CASCADE")


# -- 010: abuse hardening (fraud layer wave 3) -----------------------------------------


@pytest.mark.asyncio
async def test_010_adds_the_wave3_columns_and_indexes(pool):
    columns = {(r["table_name"], r["column_name"]) for r in await pool.fetch(
        "SELECT table_name, column_name FROM information_schema.columns "
        "WHERE table_schema = current_schema() AND table_name IN "
        "('profile_activity', 'profile_risk', 'user_report', 'review_queue')")}
    assert {("profile_activity", "first_message_at"), ("profile_risk", "risk_tags"),
            ("user_report", "reporter_weight"), ("review_queue", "last_trigger_at")} <= columns
    assert "idx_user_report_reporter" in await _indexes(pool, "user_report")
    assert {"idx_review_queue_open_created", "idx_review_queue_open_profile",
            "idx_review_queue_open_last_trigger"} <= await _indexes(pool, "review_queue")
    assert "idx_profile_activity_human_first" in await _indexes(pool, "profile_activity")
    # Superseded by first_message_at before release.
    assert not await pool.fetchval("SELECT to_regclass('profile_seen') IS NOT NULL")


@pytest.mark.asyncio
async def test_010_backfills_first_messages_once_from_the_messages_on_file(pool):
    """A database that already has senders: a reporter or a ring member seen for months
    must not read as brand new on the day 010 lands - including in conversations older
    than 009's 30-day backfill - and a later boot must not aggregate signal_event again."""
    names = sorted(p.name for p in MIGRATIONS.glob("0[01][0-9]_*.sql")
                   if "004" <= p.name < "011")
    assert names[-2].startswith("009_") and names[-1].startswith("010_")
    files = [(MIGRATIONS / name).read_text(encoding="utf-8") for name in names]
    signal = ("INSERT INTO signal_event (session_id, event_id, sender_profile_id, "
              "model_version, verdict, record, record_id, conversation_key, "
              "counterparty_profile_id, kind, created_at) VALUES ('S', $1, $2, 'v', 'accept', "
              "'{}', $1, $5, $6, $3, now() - make_interval(days => $4))")
    async with pool.acquire() as conn:
        await conn.execute("DROP SCHEMA IF EXISTS mig010 CASCADE")
        await conn.execute("CREATE SCHEMA mig010")
        try:
            await conn.execute("SET search_path TO mig010")
            for sql in files[:-2]:
                await conn.execute(sql)
            await conn.execute(signal, "E1", "hum.a", "message", 40, "pair:x", "hum.b")
            await conn.execute(signal, "E2", "hum.a", "message", 3, "pair:x", "hum.b")
            await conn.execute(signal, "E3", "hum.b", "message", 5, "pair:x", "hum.a")
            await conn.execute(signal, "E4", "hum.c", "user_report", 9, "pair:y", "hum.a")
            await conn.execute(signal, "E6", "hum.e", "message", 50, "pair:z", "hum.a")
            await conn.execute(files[-2])   # 009 backfills the last 30 days only
            for _ in range(2):
                await conn.execute(files[-1])
            rows = await conn.fetch(
                "SELECT profile_id, conversation_key, counterparty_profile_id, "
                "round(extract(epoch FROM now() - first_message_at) / 86400) AS days "
                "FROM profile_activity ORDER BY 1")
            # The earliest message of each sender in each conversation; a report filed
            # about someone is not that someone sending anything.
            assert [tuple(r) for r in rows] == [("hum.a", "pair:x", "hum.b", 40),
                                                ("hum.b", "pair:x", "hum.a", 5),
                                                ("hum.e", "pair:z", "hum.a", 50)]
            # From here on the service keeps the column; a boot neither refills nor moves it.
            await conn.execute(signal, "E5", "hum.d", "message", 1, "pair:w", "hum.a")
            await conn.execute("UPDATE profile_activity SET first_message_at = now() "
                               "WHERE profile_id = 'hum.b'")
            await conn.execute(files[-1])
            assert await conn.fetchval("SELECT count(*) FROM profile_activity") == 3
            assert await conn.fetchval(
                "SELECT first_message_at > now() - interval '1 minute' FROM profile_activity "
                "WHERE profile_id = 'hum.b'")
            # The default for the rows the service writes.
            await conn.execute("INSERT INTO profile_activity (profile_id, conversation_key, "
                               "last_message_at) VALUES ('hum.f', 'session:s', now())")
            assert await conn.fetchval("SELECT first_message_at IS NOT NULL FROM "
                                       "profile_activity WHERE profile_id = 'hum.f'")
        finally:
            await conn.execute("RESET search_path")
            await conn.execute("DROP SCHEMA IF EXISTS mig010 CASCADE")
