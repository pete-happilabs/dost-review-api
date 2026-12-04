-- 012_ring_hold_not_suspect.sql - one more answer for linkage_key.held_as (fraud layer
-- wave 5, contract W5 section 1; finding W4-I1).
--
-- Since wave 5 an account that is not suspect of its own behaviour is never ring-scored,
-- unless a reviewer labelled its own linkage_ring item scam, whether or not the
-- identifier has a holder. On a ring WITH a holder such an account is held as
-- 'not_suspect': "the others joined her identifier" ('holder') and "nobody here can be
-- told apart" ('no_holder') do not describe it, and a reviewer reads held_as on the item.
--
-- Idempotent like every file here (it runs again on each boot): the CHECK 011 created is
-- replaced only while it still lacks the new value, so a later boot neither rewrites
-- the constraint nor rescans the table.
DO $$
DECLARE
    check_name TEXT;
    check_def  TEXT;
BEGIN
    SELECT c.conname, pg_get_constraintdef(c.oid) INTO check_name, check_def
      FROM pg_constraint c
     WHERE c.conrelid = 'linkage_key'::regclass AND c.contype = 'c'
       AND pg_get_constraintdef(c.oid) LIKE '%held_as%'
     LIMIT 1;
    IF check_name IS NOT NULL AND check_def NOT LIKE '%not_suspect%' THEN
        EXECUTE format('ALTER TABLE linkage_key DROP CONSTRAINT %I', check_name);
        check_name := NULL;
    END IF;
    IF check_name IS NULL THEN
        ALTER TABLE linkage_key ADD CONSTRAINT linkage_key_held_as_check
            CHECK (held_as IN ('holder', 'no_holder', 'not_suspect'));
    END IF;
END $$;
