-- 010_abuse_hardening.sql - what the wave 2 integration showed cheap attackers could do
-- to honest accounts (fraud layer wave 3, contract W3 sections 1, 2 and 5; findings
-- W2-I1, W2-I2, W2-I3, W2-I6, W2-I7).
--
-- Additive and idempotent like every file here: it runs again on each boot.

-- profile_activity.first_message_at ---------------------------------------------------
-- When the profile first wrote in each conversation. A report weighs by how long its
-- reporter has been talking to OTHER people here (W3 section 1), and the first account on
-- an identifier is its holder when the accounts that joined it are younger (section 2):
-- both need an age, Onboard's tenure read does not exist, and the age must be measured
-- per conversation. One first sighting per profile (an earlier wave 3 build kept that in
-- profile_seen) counted the very chat a throwaway account later reports, and a chat
-- with the DOST agent alone, as standing (finding RV3-RISK-02). Account state, written
-- once per row by note_activity and never moved.
--
-- Added, backfilled and constrained in one guarded block, so a later boot neither scans
-- signal_event again nor rewrites the column. The backfill also files the conversations
-- older than 009's 30-day backfill: a profile's age must not restart the day this lands.
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM information_schema.columns
                    WHERE table_schema = current_schema() AND table_name = 'profile_activity'
                      AND column_name = 'first_message_at') THEN
        ALTER TABLE profile_activity ADD COLUMN first_message_at TIMESTAMPTZ;
        INSERT INTO profile_activity (profile_id, conversation_key, counterparty_profile_id,
                                      last_message_at)
        SELECT e.sender_profile_id, COALESCE(e.conversation_key, e.session_id),
               max(e.counterparty_profile_id), max(e.created_at)
          FROM signal_event e
         WHERE COALESCE(e.kind, 'message') = 'message'
         GROUP BY 1, 2
        ON CONFLICT DO NOTHING;
        UPDATE profile_activity a SET first_message_at = COALESCE(
            (SELECT min(e.created_at) FROM signal_event e
              WHERE e.sender_profile_id = a.profile_id
                AND COALESCE(e.conversation_key, e.session_id) = a.conversation_key
                AND COALESCE(e.kind, 'message') = 'message'),
            a.last_message_at);
        ALTER TABLE profile_activity ALTER COLUMN first_message_at SET DEFAULT now();
        ALTER TABLE profile_activity ALTER COLUMN first_message_at SET NOT NULL;
    END IF;
END $$;
-- "Its earliest conversation with another human": read in first-sighting order, so the
-- answer is the first row that passes the exclusions, not an aggregate over every chat.
CREATE INDEX IF NOT EXISTS idx_profile_activity_human_first
    ON profile_activity (profile_id, first_message_at)
    WHERE counterparty_profile_id IS NOT NULL;
-- Superseded by first_message_at before release; nothing reads or writes it.
DROP TABLE IF EXISTS profile_seen;

-- profile_risk -------------------------------------------------------------------------
--   risk_tags  the engine's riskTags ({tag: weight}) at the last write. "Elevated from
--              its OWN behaviour" (a tier with a tag the account earned itself, not only
--              reports about it or a ring around its identifier) is read from here for
--              every other account on an identifier when an ingest answers
--              linkedFlagged, without one engine call per account. NULL for a row
--              written before this column; the service then scores the row.
ALTER TABLE profile_risk ADD COLUMN IF NOT EXISTS risk_tags JSONB;

-- user_report --------------------------------------------------------------------------
--   reporter_weight  what the report counted for (0..1), from the reporter's standing
--                    when it reported: age on the service, earlier conversations, and
--                    how many of its earlier reports a reviewer found benign. NULL for
--                    a report filed before this column (it counted in full).
ALTER TABLE user_report ADD COLUMN IF NOT EXISTS reporter_weight NUMERIC;
-- "How did this reporter's earlier reports turn out": read on every report.
CREATE INDEX IF NOT EXISTS idx_user_report_reporter ON user_report (reporter_profile_id);

-- review_queue -------------------------------------------------------------------------
-- Open items by age: the daily expiry closes the ones older than
-- RISK_REVIEW_MAX_AGE_DAYS, and the status route shows the age of the oldest.
CREATE INDEX IF NOT EXISTS idx_review_queue_open_created
    ON review_queue (created_at) WHERE status = 'OPEN';
--   last_trigger_at  when the item last took a trigger (opened, or a report or flag
--                    attached to it). Expiry counts from here, not from created_at: a
--                    victim's report attached on day 59 to an item opened on day 0 was
--                    closed unread the next day (finding RV3-RISK-09). NULL = the item
--                    has taken nothing since it opened.
ALTER TABLE review_queue ADD COLUMN IF NOT EXISTS last_trigger_at TIMESTAMPTZ;
CREATE INDEX IF NOT EXISTS idx_review_queue_open_last_trigger
    ON review_queue ((COALESCE(last_trigger_at, created_at))) WHERE status = 'OPEN';
-- "This account's open items": their stored score is refreshed whenever the account's
-- score is written, so the queue orders by the score the reviewer is shown.
CREATE INDEX IF NOT EXISTS idx_review_queue_open_profile
    ON review_queue (profile_id) WHERE status = 'OPEN';
