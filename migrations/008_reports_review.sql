-- 008_reports_review.sql - reports, the review queue as something a human can work, and
-- labels (fraud layer wave 2, contract W2 section 3; audit OPS-06 / S16 / ML-04).
--
-- Before this, review_queue was write-only: one OPEN row per profile, frozen at the first
-- crossing, with no reader, no decision and no way to say "this was a scam" or "this
-- seller is fine". No message text is stored anywhere below; a report's optional note is
-- the reporter's own words about why, capped at 500 characters by the route.

-- A member's report of the other human in a conversation, filed by dost-talk.
--   scored            did this report count against the reported profile. False (with
--                     not_scored_reason) when the reporter was themselves at tier "high"
--                     or above when they reported (retaliation), or had already been
--                     counted for this profile. The report is kept either way.
--   review_item_id    the review item it was attached to. Not a foreign key: the purge
--                     deletes a closed item first and its reports after it.
CREATE TABLE IF NOT EXISTS user_report (
    report_id           TEXT PRIMARY KEY,           -- minted by dost-talk; the dedupe key
    reporter_profile_id TEXT        NOT NULL,
    reported_profile_id TEXT        NOT NULL,
    conversation_key    TEXT        NOT NULL,
    session_id          TEXT,
    reason              TEXT        NOT NULL
                        CHECK (reason IN ('scam', 'harassment', 'spam', 'other')),
    note                TEXT,
    scored              BOOLEAN     NOT NULL,
    not_scored_reason   TEXT,
    review_item_id      UUID,
    reported_at         TIMESTAMPTZ NOT NULL,       -- the report's own ts
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);
-- One person counts once per account they report, in however many sessions: without
-- this, two burner sessions and two reports took any seller to "high" (audit MISS-20).
CREATE UNIQUE INDEX IF NOT EXISTS uq_user_report_scored
    ON user_report (reporter_profile_id, reported_profile_id) WHERE scored;
CREATE INDEX IF NOT EXISTS idx_user_report_item ON user_report (review_item_id);
CREATE INDEX IF NOT EXISTS idx_user_report_created ON user_report (created_at);

-- review_queue becomes the review item.
--   conversation_key  the conversation the item is about; NULL for an item opened by
--                     something with no conversation (an outcome posted without one).
--   triggers          [{reason, at}]: everything that opened or was attached to the item.
--   label, label_note the reviewer's ground truth. decided_by holds the reviewer and
--                     decided_at when; a labelled item has status 'DECIDED' (closed).
--                     The 004 `decision` column is left alone and unused.
ALTER TABLE review_queue ADD COLUMN IF NOT EXISTS conversation_key TEXT;
ALTER TABLE review_queue ADD COLUMN IF NOT EXISTS triggers JSONB NOT NULL DEFAULT '[]'::jsonb;
ALTER TABLE review_queue ADD COLUMN IF NOT EXISTS label TEXT;
ALTER TABLE review_queue ADD COLUMN IF NOT EXISTS label_note TEXT;

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint
                    WHERE conrelid = 'review_queue'::regclass
                      AND conname = 'review_queue_label_check') THEN
        ALTER TABLE review_queue ADD CONSTRAINT review_queue_label_check
            CHECK (label IN ('scam', 'benign', 'unsure'));
    END IF;
END $$;

-- One OPEN item per (profile, conversation), not per profile: an account under review for
-- one conversation must still get an item when a second victim reports it. The 005 index
-- (one OPEN row per profile) goes; 005 itself checks for the conversation_key column and
-- does nothing once this migration has run, so it cannot put the index back on the next
-- boot. COALESCE: two NULL keys are the same "no conversation" item, not two.
DROP INDEX IF EXISTS uq_review_queue_open;
CREATE UNIQUE INDEX IF NOT EXISTS uq_review_queue_open_conversation
    ON review_queue (profile_id, (COALESCE(conversation_key, ''))) WHERE status = 'OPEN';

-- The label export (GET /api/v1/labels?since=) and the purge of closed items.
CREATE INDEX IF NOT EXISTS idx_review_queue_decided
    ON review_queue (decided_at) WHERE status <> 'OPEN';
-- "Is there an open item for this conversation": asked by the purge for every old row.
CREATE INDEX IF NOT EXISTS idx_review_queue_open_conversation
    ON review_queue (conversation_key) WHERE status = 'OPEN';
