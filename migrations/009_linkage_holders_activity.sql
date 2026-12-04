-- 009_linkage_holders_activity.sql - what the wave 2 review found in 007 / 008 (fraud
-- layer wave 2 fix round: RV2-RISK-01, -02, -03, -06, -07, -08).
--
-- Additive and idempotent like every file here: it runs again on each boot.

-- linkage_key ------------------------------------------------------------------------
--   scored_at    when this profile was last scored for this hash. scored_accounts alone
--                is a high-water mark: a ring whose members aged out and were replaced
--                never grew past it again, and a ring that stayed the same size was fed
--                to the engine once and then left to decay. With the time on file a live
--                ring is fed again on a later UTC day (the engine's own grain for it).
--   cleared_at   a reviewer said this identifier is this profile's own business (a
--                benign label on an item that showed the ring). From then on the hash
--                neither scores nor links THIS profile; the other accounts on it are
--                not affected. The mark lives as long as the row.
--   promoted     why a row the gate read as 'mentioned' counts as 'own' all the same:
--                'asked' (the sender asked the same person for money) or 'repeated' (it
--                gave the identifier to several people). NULL for the gate's own reading.
--   peers        the people a 'mentioned' identifier was given to, a handful at most:
--                what the two rules above are decided from.
ALTER TABLE linkage_key ADD COLUMN IF NOT EXISTS scored_at  TIMESTAMPTZ;
ALTER TABLE linkage_key ADD COLUMN IF NOT EXISTS cleared_at TIMESTAMPTZ;
ALTER TABLE linkage_key ADD COLUMN IF NOT EXISTS promoted   TEXT;
ALTER TABLE linkage_key ADD COLUMN IF NOT EXISTS peers      TEXT[] NOT NULL DEFAULT '{}';

-- "Which identifiers of the kinds that can ring has this profile used lately": asked on
-- every ingest and every tier read. 007's index on profile_id alone also walks every
-- link the profile ever pasted (kinds domain and url, which never ring). The kinds are
-- mapping.LINKAGE_RING_KINDS; tests/test_migrations.py fails when the two drift apart.
CREATE INDEX IF NOT EXISTS idx_linkage_key_profile_ring
    ON linkage_key (profile_id, last_seen DESC)
    WHERE hash_kind IN ('vpa', 'phone', 'email', 'handle');
-- "Who else uses this hash as their own, most recent first": the ring count reads at
-- most a fixed number of entries from here, however many accounts share the hash and
-- however many only asked about it.
CREATE INDEX IF NOT EXISTS idx_linkage_key_owners
    ON linkage_key (salt_version, hash_kind, hash, last_seen DESC)
    WHERE role = 'own';

-- conversation_risk --------------------------------------------------------------------
--   history_purged_at  set by the retention purge when it deletes raw records of this
--                conversation. A late record is folded by re-folding the conversation
--                from its records; once some are gone that would rebuild the state from
--                what is left and lose every stage reached in the purged ones, so such
--                a conversation folds late records in arrival order instead.
ALTER TABLE conversation_risk ADD COLUMN IF NOT EXISTS history_purged_at TIMESTAMPTZ;

-- profile_activity ---------------------------------------------------------------------
-- One row per (sender, conversation): when the sender last sent a message in it and to
-- whom. The engine is told how busy an account has been over 30 days on every ingest
-- and every tier read; counted from signal_event that was two DISTINCT sorts over every
-- message the sender wrote in the window, and the busiest senders paid the most.
CREATE TABLE IF NOT EXISTS profile_activity (
    profile_id              TEXT        NOT NULL,
    conversation_key        TEXT        NOT NULL,
    counterparty_profile_id TEXT,                    -- the human written to, when known
    last_message_at         TIMESTAMPTZ NOT NULL,    -- arrival time, as signal_event.created_at
    PRIMARY KEY (profile_id, conversation_key)
);
-- The retention purge walks rows by age.
CREATE INDEX IF NOT EXISTS idx_profile_activity_last ON profile_activity (last_message_at);

-- Rows from before this table: the window the engine is given, once. Guarded by "the
-- table is empty" so that a later boot does not aggregate signal_event again.
INSERT INTO profile_activity (profile_id, conversation_key, counterparty_profile_id,
                              last_message_at)
SELECT e.sender_profile_id, COALESCE(e.conversation_key, e.session_id),
       max(e.counterparty_profile_id), max(e.created_at)
  FROM signal_event e
 WHERE e.created_at >= now() - interval '30 days'
   AND COALESCE(e.kind, 'message') = 'message'
   AND NOT EXISTS (SELECT 1 FROM profile_activity)
 GROUP BY 1, 2
ON CONFLICT DO NOTHING;

-- review_queue -------------------------------------------------------------------------
-- "Is there an item for this profile and conversation, open or closed": asked before an
-- item about a linkage hash is opened, so that a hash a human has already answered for
-- is not put back in the queue by the next account that uses it.
CREATE INDEX IF NOT EXISTS idx_review_queue_profile_conversation
    ON review_queue (profile_id, conversation_key);
