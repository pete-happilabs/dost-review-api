-- 011_ring_holds.sql - who a ring holds for a human, and which rings a human confirmed
-- (fraud layer wave 4, contract W4 section 2; findings W3-I2 and W3-I5).
--
-- Additive and idempotent like every file here: it runs again on each boot.

-- linkage_key.held_at, held_as ------------------------------------------------------------
-- When this profile was last HELD on the identifier instead of scored, and as what:
-- 'holder' (the other accounts joined its identifier) or 'no_holder' (no account on it
-- could be shown to be the holder, so every account not suspect for its own behaviour
-- is held). Both NULL once it is scored. A reviewer reads held_as on the item: "this is
-- her identifier" and "nobody here can be told apart" are different questions.
--
-- 009 told a hold by "a size on file and no scored_at", which only fits an account that
-- was never scored. W4 can hold an account the ring scored before (its ring lost the
-- holder it had), and that account's row has a scored_at; read the old way it looked
-- scored, was put back in front of the engine every day, and attached a trigger to its
-- review item every day, so the item never went quiet enough to expire. Rows from
-- before this file keep 009's reading (service._held).
ALTER TABLE linkage_key ADD COLUMN IF NOT EXISTS held_at TIMESTAMPTZ;
ALTER TABLE linkage_key ADD COLUMN IF NOT EXISTS held_as TEXT
    CHECK (held_as IN ('holder', 'no_holder'));

-- linkage_confirmed -----------------------------------------------------------------------
-- A reviewer labelled a linkage_ring item about this identifier "scam": the ring is
-- confirmed. From then on the ring is scored for every account on it except its holder
-- (held accounts included), and an account the ring scores may be shown to the people it
-- talks to as linked to other accounts (linkedFlagged, contract W4 section 2 (a)). One
-- row per identifier; the first confirmation is kept, a later one changes nothing.
-- Purged with the other linkage rows once older than the retention period.
CREATE TABLE IF NOT EXISTS linkage_confirmed (
    salt_version   TEXT        NOT NULL,
    hash_kind      TEXT        NOT NULL,
    hash           TEXT        NOT NULL,
    confirmed_at   TIMESTAMPTZ NOT NULL,
    review_item_id UUID,                     -- the item whose label confirmed it
    PRIMARY KEY (salt_version, hash_kind, hash)
);
-- The retention purge walks rows by age.
CREATE INDEX IF NOT EXISTS idx_linkage_confirmed_at ON linkage_confirmed (confirmed_at);
