-- 006_signal_record_identity.sql - who a signal record is about, and what makes it unique.
--
-- Three things the 004 schema got from the client or from routing, and now gets from
-- dost-talk's server side (fraud layer wave 1, contract sections 1 and 2):
--
--   record_id               the dedupe key. 004 deduped on (session_id, event_id), and
--                           eventId is copied from the client frame: a modified client
--                           that reused ONE eventId turned every later record of the
--                           session into a "duplicate" and switched accumulation off.
--   conversation_key        the stage machine's key. A client-minted sessionId let a con
--                           restart the machine by opening a new session with the same
--                           person; the key is now stable for the pair of people.
--   counterparty_profile_id the HUMAN on the other side. receiver_profile_id holds the
--                           record's dstProfileId, which in production is the AI agent,
--                           so it never named a victim. It is kept as it was (legacy).
--
-- Plus two columns the ingest needs to survive at-least-once, unordered delivery:
--
--   event_ts      the record's own ts, parsed by the service. Arrival order is not event
--                 order (dost-talk retries with backoff), so "is this record late?" is
--                 asked of this column. NULL on rows written before 006 and on a record
--                 whose ts does not parse; deliberately NOT backfilled with a cast, since
--                 one malformed legacy ts would fail the migration on every boot.
--   derived_tags  the tags this record's ingest folded into profiles ([{tag, profileId,
--                 ts}]). A duplicate delivery answers from it, a replay uses it to fold
--                 each tag once, and a reviewer can see which record tripped which rule.
--                 NULL only on rows written before 006 ("unknown"), never on new rows.
--
-- Backward compatible with rows already there: every column is nullable and additive, old
-- rows keep deduping on (session_id, event_id), and their conversation_key is their
-- session_id, which is the key they were folded under.
--
-- NOT compatible with pre-006 CODE: the old INSERT names ON CONFLICT (session_id,
-- event_id), and the constraint it needs is replaced below. Roll the code forward, not back.

ALTER TABLE signal_event ADD COLUMN IF NOT EXISTS record_id TEXT;
ALTER TABLE signal_event ADD COLUMN IF NOT EXISTS conversation_key TEXT;
ALTER TABLE signal_event ADD COLUMN IF NOT EXISTS counterparty_profile_id TEXT;
ALTER TABLE signal_event ADD COLUMN IF NOT EXISTS event_ts TIMESTAMPTZ;
ALTER TABLE signal_event ADD COLUMN IF NOT EXISTS derived_tags JSONB;

-- Rows from before 006 were folded under their session id. Naturally idempotent: a second
-- run finds no NULLs (new rows always carry a key), and the index below answers that.
UPDATE signal_event SET conversation_key = session_id WHERE conversation_key IS NULL;

-- UNIQUE (session_id, event_id) from 004 must go: with it, a reused eventId under a NEW
-- record_id still could not be stored, which is the hole this migration closes. Found by
-- its columns rather than by name, so a database where the constraint was ever renamed is
-- handled too. Guarded and idempotent like the DO blocks in 002: the loop finds nothing
-- on the second run.
DO $$
DECLARE
    c RECORD;
BEGIN
    FOR c IN
        SELECT con.conname
          FROM pg_constraint con
         WHERE con.conrelid = 'signal_event'::regclass
           AND con.contype = 'u'
           AND (SELECT array_agg(att.attname::text ORDER BY att.attname::text)
                  FROM pg_attribute att
                 WHERE att.attrelid = con.conrelid
                   AND att.attnum = ANY (con.conkey)) = ARRAY['event_id', 'session_id']
    LOOP
        EXECUTE format('ALTER TABLE signal_event DROP CONSTRAINT %I', c.conname);
    END LOOP;
END $$;

-- The two dedupe keys, one per kind of sender. A record WITH a record_id is unique on it
-- alone (a reused eventId under a different record_id is a new record); a record WITHOUT
-- one (an un-upgraded dost-talk, and every pre-006 row) keeps the old pair.
CREATE UNIQUE INDEX IF NOT EXISTS uq_signal_event_record_id
    ON signal_event (record_id) WHERE record_id IS NOT NULL;
CREATE UNIQUE INDEX IF NOT EXISTS uq_signal_event_session_event_legacy
    ON signal_event (session_id, event_id) WHERE record_id IS NULL;

-- "Latest event of this conversation" on every ingest, and the replay read when a record
-- arrives late.
CREATE INDEX IF NOT EXISTS idx_signal_event_conversation
    ON signal_event (conversation_key, event_ts);
-- "Who did this account talk to" / "who talked to this person": the victim-side join that
-- receiver_profile_id could never serve.
CREATE INDEX IF NOT EXISTS idx_signal_event_counterparty
    ON signal_event (counterparty_profile_id, created_at DESC)
    WHERE counterparty_profile_id IS NOT NULL;

-- conversation_risk keeps its column name (renaming a primary key under running code is
-- not worth it) but the value is now the conversation key: "pair:<hash>" for two people,
-- "session:<sessionId>" for a chat with no other human, and a bare sessionId for a sender
-- that has not been upgraded (the only form a client still chooses, and it ends when
-- dost-talk is upgraded: every record then carries a server-built key).
COMMENT ON COLUMN conversation_risk.session_id IS
    'conversation key: record.conversationKey when present, else record.sessionId';
