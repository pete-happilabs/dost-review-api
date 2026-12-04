-- 007_linkage.sql - entity joins on the gate's linkage hashes (fraud layer wave 2,
-- contract W2 section 2; audit S5 / ADV-09).
--
-- The gate hashes every phone number, UPI id, email, link and messenger handle in a
-- sender's text and puts the hashes on the record (signals[].entities). They were stored
-- inside signal_event.record and never joined: twenty accounts collecting on one UPI id
-- were twenty unrelated accounts. linkage_key is the join table: one row per
-- (salt version, kind, hash, profile).
--
--   salt_version   which CLASSIFIER_HASH_SALT made the hash. The same identifier hashed
--                  with two salts is two different strings, so a rotation changes every
--                  hash. It is part of the key so old and new hashes are never joined,
--                  and never mistaken for one another; rows of a retired version simply
--                  age out with the retention purge. The value comes from the record's
--                  saltVersion when the gate sends one, else RISK_LINKAGE_SALT_VERSION.
--   role           'own': the sender offered the identifier as theirs. 'mentioned': the
--                  sender only asked about it or reported what someone else said (the
--                  gate's reading). Only 'own' rows make or join a ring: a victim asking
--                  "is x@ybl genuine?" must not be linked to the mule who owns x@ybl.
--                  Once 'own', a row stays 'own'.
--   scored_accounts  the ring size (accounts using this hash as their own, this one
--                  included) this profile was last scored at; 0 = never. A ring that has
--                  grown since is scored again on the profile's next ingest or tier read.
--
-- No raw identifier is ever stored: only the gate holds the salt.

CREATE TABLE IF NOT EXISTS linkage_key (
    salt_version    TEXT        NOT NULL,
    hash_kind       TEXT        NOT NULL,   -- vpa | phone | email | handle | url | domain
    hash            TEXT        NOT NULL,
    profile_id      TEXT        NOT NULL,
    role            TEXT        NOT NULL DEFAULT 'own' CHECK (role IN ('own', 'mentioned')),
    first_seen      TIMESTAMPTZ NOT NULL,
    last_seen       TIMESTAMPTZ NOT NULL,
    scored_accounts INTEGER     NOT NULL DEFAULT 0,
    PRIMARY KEY (salt_version, hash_kind, hash, profile_id)
);
-- "Which keys has this profile used": every ingest and every tier read asks.
CREATE INDEX IF NOT EXISTS idx_linkage_key_profile ON linkage_key (profile_id);
-- The retention purge walks rows by age.
CREATE INDEX IF NOT EXISTS idx_linkage_key_last_seen ON linkage_key (last_seen);

-- The record's kind as a column. The activity count (messages only), the purge and the
-- status route filter on it; parsing record->>'kind' per row for each would not use an
-- index. Rows from before 007 are backfilled from their own record; naturally
-- idempotent, since every new row is written with its kind.
ALTER TABLE signal_event ADD COLUMN IF NOT EXISTS kind TEXT;
UPDATE signal_event
   SET kind = COALESCE(NULLIF(record->>'kind', ''), 'message')
 WHERE kind IS NULL;

-- The retention purge deletes raw records by arrival time.
CREATE INDEX IF NOT EXISTS idx_signal_event_created ON signal_event (created_at);
