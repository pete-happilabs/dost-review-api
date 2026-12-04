# DOST Review API & Batch Engine

Accepts reviews as `dostEvent` envelopes, stores them in PostgreSQL, and processes them through a 4-step batch pipeline using the [Reputation Engine](https://github.com/HappiDost/reputation-engine).

## Quick Start

```bash
cp .env.example .env    # Edit with your ANTHROPIC_API_KEY
docker compose up -d
```

API available at `http://localhost:8013`.

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/v1/reviews` | Submit a review (raw or dostEvent envelope) |
| GET | `/api/v1/reputation/{profileId}` | Get computed reputation |
| POST | `/api/v1/batch/trigger` | Manually trigger batch processing |
| GET | `/api/v1/batch/status/{batchId}` | Check batch run status |
| GET | `/health` | Health check |
| GET | `/ready` | Readiness probe (DB) |

## Pipeline

1. **Gate** — Validate at ingestion (self-review, profile validation, dedup, rate limit)
2. **Prepare** — Pull GATED reviews, load stored state, build engine input
3. **Process** — Call `process_reputation()` from the Reputation Engine
4. **Commit** — Upsert profile_reputation, mark reviews COMMITTED

## Development

```bash
pip install -e ".[dev]"
docker compose up -d postgres
pytest tests/ -v    # 346 tests
```

The suite needs a Postgres it may empty: every test deletes the contents of the service's
tables afterwards. It connects to `postgresql://dost:dost@localhost:5433/dost_reviews` (the
`docker compose` database), or to `TEST_DATABASE_URL` when that is set, and refuses any
DSN whose host is not `localhost` / `127.0.0.1` / `::1`. The service's own `DATABASE_URL`
is never read by the tests. Two runs at once need two databases
(`createdb dost_reviews_2`, then `TEST_DATABASE_URL=.../dost_reviews_2`).

The tests always exercise `vendor/engine.py`, whatever `ENGINE_PATH` says (see "Which
engine runs").

## Profile validation (optional)

If `ONBOARD_DATABASE_URL` is set, the gate checks that both `targetProfileId` and
`raterProfileId` exist and are `ACTIVE` in Onboard's `profile` table, rejecting
otherwise with 422. Leave it empty to skip validation entirely.

Notes for deployers:

- Point it at a role with `SELECT` on `profile` only — **not** Onboard's application
  role, which owns tables holding plaintext PII. The pool also sets
  `default_transaction_read_only`, so writes are refused by the connection itself.
- Onboard's `profile.id` is `TEXT` (Prisma maps `String @id` to TEXT), not `uuid`.
  Ids are compared as text; a `uuid[]` comparison cannot even be planned.
- The dependency is optional in both directions: an unreachable Onboard DB at
  startup or at query time logs and disables validation rather than blocking
  reviews or the service. Lookups are bounded by `ONBOARD_QUERY_TIMEOUT` (2s).

## Risk service

The same app also ingests the intent gate's signal records, folds them through the
Reputation Engine's fraud family (`process_conversation`, `process_signals`) and serves a
per-profile risk tier. Tables come from `migrations/004_risk.sql` (plus `006_*` for record
identity, `007_*` for linkage keys, `008_*` for reports and the review queue, `009_*` and
`010_*` for the wave 2 fixes and wave 3, `011_*` for wave 4's ring holds); code
lives in `app/risk/` (`ids.py`, `mapping.py`, `store.py`, `service.py`, `metrics.py`) and
`app/routes/{signals,risk,outcomes,reports}.py`.

| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/v1/signals` | Ingest one record. 202, or 200 when the record was already ingested; both carry the same body (below). 422 on a malformed record or an engine rejection |
| GET | `/api/v1/risk/profile/{profileId}` | `riskTier` / `riskScore` / `repeatedAcross` / `linkedAccounts` / `linkedFlagged` as of now (decay-on-read, below); an unknown profile answers `riskTier: "none"` |
| GET | `/api/v1/risk/status` | Counters for the risk path and the `ops` numbers (below). Behind the access key like every other route here |
| POST | `/api/v1/outcomes` | Report an outcome (`paid_not_delivered`, `confirmed_fraud`, ...). 202 after the fold; a review item is opened when the outcome takes the profile to tier `high` |
| POST | `/api/v1/reports` | One member reports the other human in a conversation (wave 2, below). 202, or 200 for a `reportId` already on file |
| GET | `/api/v1/review-queue?status=open&limit=50` | Review items, open (highest CURRENT score first) or `closed` |
| POST | `/api/v1/review-queue/{id}/label` | A reviewer's label: `scam`, `benign` or `unsure`. Closes the item. 404 unknown id, 409 already labelled |
| GET | `/api/v1/labels?since=<iso>` | Labelled items, oldest first, for evaluation export |

### The record and the answer (fraud layer wave 1)

dost-talk forwards the gate's record with five fields of its own, and writes two kinds of
record itself. All five are optional here, so a dost-talk that predates them is still
accepted; `/api/v1/risk/status` counts how many records arrive without each.

| Field | What this service does with it |
|---|---|
| `recordId` | The dedupe key, minted by dost-talk's server. Without it the key is `(sessionId, eventId)` as before; a reused `eventId` under a different `recordId` is a NEW record. `eventId` is copied from the client frame, so deduping on it let a modified client turn accumulation off by reusing one id |
| `conversationKey` | The key of the conversation's stage state (`conversation_risk`) and the `conversationId` the account layer counts by. `pair:<hash>` for two people, whichever session they talk in; without it, the `sessionId` |
| `counterpartyProfileId` | The human on the other side: stored in `signal_event.counterparty_profile_id` and sent to the engine as each tag's `counterpartyId`, which is what the cross-victim rule (`repeatedAcross`) counts. `dstProfileId` is never used for this: on a gated message it is the AI agent. A value naming an agent, a company or the sender is refused |
| `gateMode` (or the gate's `mode`) | A reject from a gate in `shadow` (or with `enforced: false`) is recorded and never scored |
| `kind` | `message` when absent. `mode_change` with `detail.to == "INCOGNITO"`, and `agent_removed`, become the signal `went_dark`; any other non-message record is stored and not folded |

The answer, on a 202 and on a 200 duplicate alike:

```json
{"duplicate": false, "riskTier": "none|elevated|high|critical", "riskScore": 0.0,
 "repeatedAcross": [], "derivedTags": ["money_ask_no_milestone"]}
```

`riskTier` is the sender's tier after this record; dost-talk refreshes its tier cache from
it. `derivedTags` are the sender's tags this record's ingest derived (a duplicate answers
with what the first delivery derived).

### Mapping: every name goes somewhere

`app/risk/mapping.py` turns a record into an engine event, and the mapping is total:

- gate signals pass through under their own names, subject to the confidence floors;
- a reject in `payment_manipulation` / `otp_request` / `phishing` becomes `categorical_block`;
  a reject in ANY other category becomes `hard_reject_<category>` (a category that is not a
  usable name becomes `hard_reject_unspecified`);
- the same reject from a gate in shadow mode gets the suffix `_shadow`, which the engine
  ignores; a reject at tier `fallback` (the gate could not look) maps to nothing;
- a name the gate emits and nothing here acts on is listed, with its reason, in
  `IGNORED_WITH_REASON`.

`tests/test_risk_contract.py` holds all three repos to this: every signal and category in
`tests/fixtures/gate_contract.json` (a copy of dost-classifier's `contract/gate_contract.json`)
must be consumed or ignored with a reason, and the engine's `CONSUMED_SIGNALS` must cover
every name the mapper sends. After the gate adds a name:
`cp ../dost-classifier/contract/gate_contract.json tests/fixtures/gate_contract.json`, then
make the test pass. The file's `reviewVerdicts` are held to the same rule (a verdict is a
flag or is ignored with a reason); its `degradedReasons` are the gate's and dost-talk's
business and are not read here. Tests that need the wave 1 engine take the `wave1_engine`
fixture and tests that need a wave 2 engine name take `wave2_engine`; both FAIL (they do
not skip) against a `vendor/engine.py` that lacks the names, with the missing names in the
message.

### Delivery: duplicates and late records

Delivery is at-least-once and unordered (dost-talk retries with backoff). A duplicate is
folded once and answered in full. A record whose `ts` is earlier than one already on file
for its conversation is not folded where it arrived: the conversation's stored records are
re-folded in `ts` order, so a sequence rule ("an ask after a claim") does not depend on
which record the network delivered first. Each tag is still folded into an account once
(`signal_event.derived_tags` records what every ingest derived), and a late record folds
only what its own arrival completes: the tags the re-fold derives with it and does not
derive without it. A replay can add a mark that arrival order missed; it never removes one
that arrival order produced, and it never re-scores history. Today's mapper and engine may
derive more from old rows than was folded when they arrived (rows from before migration
006, whose `derived_tags` is NULL, or rows older than a rule change); none of that is
folded because some record happened to arrive late. Re-scoring history is a deliberate
backfill over every conversation and is not built.

The re-fold is bounded and kept off the hot path. Conversations past `REPLAY_MAX_EVENTS`
(2000) records fold late records in arrival order and count it; that is decided from a row
count, without reading the records. The re-fold itself runs in a worker thread. "Late" is
measured against the latest `ts` on file, except a record stamped more than
`STAMPED_AHEAD_TOLERANCE` (5 minutes) ahead of its own arrival: one such stamp would
otherwise make every later record of its conversation late, and each a full re-fold, until
real time caught up with it. Those records are counted (`recordsStampedAhead`); many of
them means a clock is wrong, the stamper's or this service's.

Two kinds of conversation are never re-folded, and fold a late record in arrival order
instead. One whose raw records the retention purge has cut into
(`conversation_risk.history_purged_at`, counted as `replaysSkippedPurged`): the stored
state outlives the records it was built from, and re-folded from what is left a deal lost
every milestone it had reached in the deleted ones. And a linkage hash's own conversation
(`link:...`, `replaysSkippedReservedKey`): its state is built from ring events that are not
stored as records.

### Status route

`GET /api/v1/risk/status` answers this process's counters since it started (per worker, not
persisted): records ingested / duplicate / failed / engine-rejected, records per `kind`,
records missing `recordId` / `conversationKey` / `counterpartyProfileId`, gate modes seen,
reject signals by name (shadow ones included), signals dropped by the confidence floor,
signal names that are neither consumed nor ignored, late records and replays (run, failed,
skipped as too large, as purged or as a reserved key), records stamped ahead of their
arrival, tier changes, linkage (`linkageRingsScored`, `linkageRingsHeld`,
`linkageRingsCleared`, `linkageRingsConfirmed`, `linkageHashesPastCeiling`, `linkageKeysOverCap`,
`names.linkageRingsHeldAs` (`holder`, `no_holder`, `not_suspect`),
`names.linkageMentionsCounted`, `names.linkageKeysNotJoined`),
and whether the loaded engine reads every name the mapper sends (`engine.publishesContract`,
`engine.mapperNamesNotConsumed`). Counts and names only: no profile ids, no record contents.
`/health` and `/ready` stay public and say nothing about any of this.

Since wave 2 the body also has `ops`, the numbers an operator asks for by name:

| Field | What it is |
|---|---|
| `ingestByKind` | Records received per `kind`, this process |
| `dedupeHits` | Records and reports answered as duplicates, this process |
| `tierDistribution` | Profiles per STORED tier, read from the database (all workers) |
| `openReviewItems`, `closedReviewItems`, `linkageKeys`, `reports` | Row counts, read from the database |
| `engineErrors` | Times the engine refused an input or failed (ingest, report, label, outcome, read, linkage), this process; `names.engineErrorsBy` says where |
| `purge` | `retentionDays`, `runs`, `failed`, `lastRunAt` and rows `deleted` per table, this process, under the names the purge itself returns and logs (`signalEvents`, `conversations`, `linkageKeys`, `linkageConfirmations`, `reviewItems`, `reports`, `activity`) |
| `reviewMaxAgeDays`, `reviewItemsExpired` | The configured `RISK_REVIEW_MAX_AGE_DAYS`, and open items closed by it, this process |
| `oldestOpenReviewItemOpenedAt`, `oldestOpenReviewItemAgeDays` | When the oldest OPEN review item was opened and how many days ago (null when none), read from the database: how long a human has left it unanswered |
| `oldestOpenReviewItemIdleDays` | Days the most idle OPEN review item has gone without a trigger (counted from its opening when it never had one), read from the database (null when none): the item nearest expiry, not the time since any queue activity. This is the clock the expiry reads: an item closes unread once it has been idle for `reviewMaxAgeDays`, so an item that keeps being triggered can be older than that and still open |
| `linkageSaltVersion` | The configured `RISK_LINKAGE_SALT_VERSION` |

Re-scoring is counted by who asked for it: `tierReadsRescored` (a share of `tierReads`)
and `decaySweepRescored` (the daily sweep). Undeclared record fields left out for size
are counted as `recordFieldsDropped` (Body limits, below).

If the database cannot be read the route still answers, with `ops.storeError` instead of
the row counts.

### Migration 006

`migrations/006_signal_record_identity.sql` adds `record_id`, `conversation_key`,
`counterparty_profile_id`, `event_ts` and `derived_tags` to `signal_event` and replaces
`UNIQUE (session_id, event_id)` with two partial unique indexes: `record_id` where there is
one, `(session_id, event_id)` where there is not. Existing rows are kept as they are (their
`conversation_key` becomes their `session_id`, the key they were folded under) and conversation
state already on file stays under its session id; state for a `pair:` key starts fresh. The
migration is forward-only: code from before it names the dropped constraint in its
`ON CONFLICT` and cannot run against the migrated table.

Behaviour that goes beyond the plan text (Plan 3, Task 6) and is kept on purpose:

- **One transaction per ingest, serialized per key.** dost-talk forwards records
  asynchronously, so two records for one conversation (or one sender) are routinely in flight
  together, and each ingest is a read-modify-write on `conversation_risk` and `profile_risk`.
  `RiskStore.transaction(lock_key)` runs the whole fold in one Postgres transaction under
  `pg_advisory_xact_lock(hashtext(key))` (`conversation:<key>` around the conversation state,
  `profile:<id>` around the account state), so the second writer never discards the first
  one's fold. Every store call inside the block rides the same connection (a ContextVar);
  the base-class version is a no-op so test fakes inherit the interface.
- **Nothing is on file unless it was folded.** An engine input error, or any failure after
  the `signal_event` insert, rolls the insert back too. A retry therefore re-processes the
  record instead of being answered `duplicate: true` for an event that was never folded.
  The route contract is unchanged: error -> 422, duplicate -> 200, otherwise 202.
- **Typed signal payload.** `signals[]` is validated as
  `{name, confidence: float, tier, detail, entities}` — exactly the shape the gate emits — so
  a missing, null or non-numeric `confidence` is a 422 before any row is written. Nothing is
  stripped from the record stored in `signal_event.record`: both models set
  `extra="allow"`, so a field a DES bump adds — at the top level or inside a signal — is
  stored verbatim even though this service does not read it yet, while the declared fields
  keep their types. `confidence` has no default on
  purpose: a default would compose with the mapper's confidence floor into a silent no-op
  (202, no tag, a fabricated `0.0` on the stored record), so a DES bump that renamed or
  dropped the field would turn the fraud path off with a green health check. The names the
  floor does drop are logged (`app.risk.mapping`, INFO, with the `recordId`, or the `eventId`
  of a record that has none).

### Fraud layer wave 2

**Record kinds.** `/api/v1/signals` now also takes `conversation_review` (the gate's
whole-conversation reviewer, forwarded by dost-talk: `detail.verdict` `scam` or `suspicious`
becomes the signal `conversation_review_flag` at the lower of the two confidences on the
record; `clean` is stored and derives nothing) and `agent_output` (the DOST agent's own
text as screened by the gate: stored, and never an engine event, a linkage key or
activity, whoever it is filed under). Reports and labels are stored as records too (kinds
`user_report` and `review_label`), so the conversation's replay folds them where their
`ts` puts them; those two kinds are written by this service only and are a 422 on
`/api/v1/signals`. So is a `conversationKey` that starts with `link:`.

**Linked accounts.** The gate puts salted hashes of the phone numbers, UPI ids, emails and
messenger handles in a message on the record (`signals[].entities`: `{kind, hash, role}`).
Each is upserted into `linkage_key` as (salt version, kind, hash, profile, first seen, last
seen). When a hash has been used as their OWN by at least two OTHER profiles in the last
90 days, the sender gets the signal `shared_linkage` with
`detail: {hashKind, hash, accounts}` (`accounts` counts the sender), folded in a
conversation of the hash's own (`link:<saltVersion>:<kind>:<hash>`) so that a benign label
on a chat cannot clear a ring and a replay cannot lose it. The account whose message
completes the ring is scored in that ingest; the accounts that used the hash earlier are
scored on their next record or tier read. A member is scored again whenever the ring is
larger than it was when the member was last scored, and once per UTC day for as long as the
ring is there (`linkage_key.scored_accounts`, `scored_at`): the engine's ring tag fades,
and a ring whose accounts are all still inside the 90 days is still a ring. The size on
file is the size last scored at, not a high-water mark, so an account whose ring-mates
aged out and were replaced is scored with the new ones. No raw identifier is ever stored.

Every ingest answer and tier read carries `linkedAccounts`: the number of distinct other
profiles the profile shares a ringing hash with (0 when none), rings it holds (below)
included. It is a count of joins, not a score, and it stops at 50
(`service.LINKAGE_PUBLIC_ACCOUNTS`). Whether anybody should be warned is
`linkedFlagged` (contract W4 section 2, W5 section 1). It is true only when the profile
is ring-SCORED on an identifier (never as its holder, never while held) and either

- (a) a reviewer labelled THIS profile's own `linkage_ring` item about the identifier
  `scam`. A label on another account's item flags nobody else: the ring-wide reading let
  a correct label on a fake-officer burner flag the new seller whose id it had posted
  (finding W4-I1); or
- (b) the sender is `elevated` or above from its OWN behaviour (an ordinary ask to be paid
  is not enough), AND it asked to be paid in its own words in THIS conversation
  (`money_ask` or `payee_asked_to_act`, in the message or earlier in the conversation),
  AND at least 3 OTHER accounts on the identifier are in the ring (ring-scored under the
  per-account rule below, or ring-scored by their own row since a scam label on their own
  item), AND at least one of them is `elevated` or above from its OWN behaviour.

"From its own behaviour" means a corroborating tag - not a ring or a report
(`mapping.THIRD_PARTY_TAGS`) and not ordinary commerce (`mapping.COMMERCE_TAGS`, the
engine's `FRAUD_COMMERCE_TAGS`: an ask to be paid, a shared number) - that still weighs
more than 0.05. Two throwaway accounts can never reach (b), whatever they say; a genuine
ring of four or more accounts each running its own persona and asks reaches it with no
reviewer. (b) needs a conversation, so it is judged on ingest only (for at most 8 rings
with 4 or more accounts, `service.FLAG_RINGS_MAX`); a tier read answers (a). Which 8: the
rings with another account on them suspect for its own behaviour, most such accounts first
(`RiskStore.suspect_mates`, one bounded read), so decoy ids posted by throwaway socks
cannot push a genuine ring out (finding W4R-05). The other
accounts' standing is read from their stored `profile_risk.risk_tier` and `risk_tags`, one
read per ring; a row from before 010 with no `risk_tags` is scored with the engine, at most
`service.FLAG_UNSCORED_MAX` of them per ring. dost-talk shows its linked-accounts notice
only when `linkedFlagged` is true.

*Whose identifier it is.* `role` on the entity is the gate's reading of the sentence
(`own`: "my UPI is x@ybl"; `mentioned`: a question, or somebody else's words), and the
sender chooses the sentence. A `mentioned` identifier therefore counts as the sender's own
when the sender asks the same person for money (`money_ask` or `payee_asked_to_act` at
confidence 0.5 or more) in that message, earlier in the conversation or later, or when the
sender has given it to 3 different people (`service.LINKAGE_MENTION_PEERS`). Neither rule
applies to a sender that gives an identifier of the same kind as its own ("x@ybl is not
mine, pay only to mine@ybl"), and someone who asks once whether a number is safe is never
linked. `linkage_key.promoted` says why a mention counts (`asked`, `repeated`).

*Holders.* Anyone who has seen a seller's UPI id can type it into two throwaway accounts
as their own. So the account that used an identifier STRICTLY first is its holder when it
has history of its own (it has talked to more than one other person who had written to
somebody here before the identifier was first seen) and either did so at
least 7 days (`service.LINKAGE_HOLDER_LEAD`) before any other account in the ring, or,
whatever its lead, every later account on it is a newcomer: younger on this service or has
talked to no more than one person. A lead alone is not enough: a burner that posts a
seller's public id once and waits a week is as new as she is (finding W4R-03). No account
that was NOT first is ever the holder: socks make any burner "established", and one that
posted after a new seller took her identifier from her (finding W4R-02). An id that is
public (a shop's QR code) and pasted by burners before its owner first shares it here
leaves her held for want of a holder (*Per account*, below), not scored. Age and history are measured in
other people (`profile_activity.first_message_at` and counterparties), the ring's own
accounts left out: lines to the DOST agent alone are no history, and neither are people
who never wrote or first wrote after the identifier was first seen here: two silent socks
made a burner the holder of a new seller's public UPI id (finding W4-I1). Socks with any
activity before the identifier was first seen still count, however little (one line, even
to the DOST agent, half an hour earlier is enough); what keeps the seller safe then is the
per-account rule below. An account suspect at SCAM level from its
OWN behaviour is never a holder, lead or not: a scam account must not shield itself with
an identifier it was first on. Scam level (`service._scam_suspect`) is `high` or above
from its own tags, a gate reject (`hard_reject_*`, `categorical_block`), a reviewer's scam
label on its own item (`reviewer_confirmed_scam`), or a scam-class tag
(`mapping.SCAM_CLASS_TAGS`: `authority_with_money`, `remote_access_attempt`,
`secrecy_with_ask`, `hard_reject_other`, `categorical_block`, the engine's
`SCAM_CLASS_TAGS`). One pattern tag honest sellers write (`rail_switch`,
`payment_method_switch`, `money_ask_no_milestone`, an identity claim) does not bar an
account: it did, and three fake-officer burners got an established shopkeeper with one
bank-transfer offer ring-scored on her own id (finding W4-I2). The holder is never
ring-scored for that identifier; a review item (reason `linkage_ring`, filed under the
hash's `link:` key) asks a human instead, once per ring size. Every account the ring holds
or scores gets a `linkage_ring` item too (one per profile and identifier), so a human can
clear it.
`benign` on such an item takes the profile out of the ring for good
(`linkage_key.cleared_at`); `scam` is folded like any other scam label. An account that
the ring was already scored against is never made a holder later, and two accounts that
started on an identifier in the same instant are neither holder nor joiner. A deliberate
limit: an account that is first on an identifier the others, older on the service and
busier, then join is held for a human with them, not scored (*Per account*, below).

*Per account* (contract W5 section 1). Holder or no holder, an account that is not suspect
of its OWN behaviour is never ring-scored and never flagged unless a reviewer labelled ITS
OWN `linkage_ring` item `scam`: it is held, and its item asks a human instead. "Suspect"
is the scam level that bars a holder, on every ring, so an account barred from holding is
exactly one the ring may score; `rings[].heldAs` is `"not_suspect"` when another account
holds the identifier and `"no_holder"` when none does (all accounts newcomers, or the
earliest with no lead and no history). Wave 5 first kept `elevated` as the bar on a ring
with a holder, which made the holder slot worth taking: a burner whose socks wrote to it
half an hour before it posted a new seller's id held the id, one bank-transfer offer
(which a fake buyer can ask for) made her `elevated`, and three fake officers got her
ring-scored and her buyers warned (finding RW5-01). The cost: a ring of pattern-only
accounts behind a quiet mule waits for a label on each member's own item, like the
starved ring below. Scam level includes `high` from own tags, so it inherits the engine's
costs: bank-transfer offers in three chats, which three fake buyers can ask for, take an
honest seller to `high` of her own (finding RW5-04, an engine matter). Until wave 5 every account but the holder was scored on a ring that
had one: a burner with two sock chats held a new seller's public UPI id, three fresh
burners joined, and she was ring-scored and her buyers warned on her first ordinary ask
(finding W4-I1). The first scam label on any item of the identifier confirms the ring
(`rings[].confirmed`), but it ends nobody else's hold and flags nobody else, and an account
that joins later is held too: the burner whose item sorts first in the queue is a scammer
by its own words, and a correct label on it used to score the new seller whose id it had
posted (finding W4R-01). The holder of a confirmed ring stays held. An account suspect of
its own shields nobody by being held: the ring adds to a tier it has already earned with
its own words, and an account held earlier is scored on its next message or tier read
once it reaches the bar that would end its hold (scam level, whatever it is held as;
findings W4R-04, RW5-01). A hold asks for a human once per ring
size and once more when the ring is first confirmed, never daily (`linkage_key.held_at`,
`held_as`); the label takes the identifier's link lock, so no hold races the
confirmation. By design a ring of quiet newcomers whose members are not suspect of their
own is not warned about before a reviewer labels each member's own item (finding W4-I4);
a genuine ring of four or more each running its own persona and asks warns by (b). Each
`shared_linkage` signal carries `detail.newestJoinedAt`, when the newest account joined
the identifier, so that a ring whose burners were replaced can be told from one that has
not changed (an engine that does not read it ignores it).

*What it costs.* One bounded read per ingest and per tier read (`RiskStore.linkage_of`):
the profile's 256 most recently used identifiers of the kinds that can ring, and for each
at most 51 of the accounts on it. Kinds that never ring are stored and never read back. A
message with more than 32 identifiers keeps the kinds that can ring first (UPI id, phone,
email, handle; among those the ones the sender already has on file), then links; what is
dropped is counted (`linkageKeysOverCap`, `linkageRecordsOverCap`,
`names.linkageKeysDroppedByKind`) and logged with the sender.

A hash does not ring when (each case is counted under `names.linkageKeysNotJoined`):

| Case | Why |
|---|---|
| kind `domain` or `url` | Public by nature: everyone pastes `t.me`, a bank's site, a YouTube link. The messenger account behind a link is the `handle` key, which does ring |
| kind `sha256` | The hash of a screened image, not a person's identifier. Not stored as a key at all |
| a kind this service has no rule for | A new gate kind is a decision, not a default. Stored, not joined |
| listed in `RISK_LINKAGE_IGNORE` (`kind:hash,kind:hash`) | Shared by design: a marketplace's own collect handle, a courier's support line |
| `role: "mentioned"`, and neither rule above made it the sender's own | The sender asked about the identifier or reported what someone else said |

How many accounts use a hash is not on that list. A hash with more than 50 accounts on it
keeps ringing for every one of them, and ONE review item (reason `linkage_public_ceiling`)
asks a human whether it is an institution's that nobody has listed yet. The item is about
the hash, not an account: its `profileId` and `conversationKey` are both the hash's
`link:` key, its label is recorded and scores nobody, and its evidence carries the
`ignoreEntry` to add to `RISK_LINKAGE_IGNORE` if the answer is yes. Only that entry
silences a hash. It stops new scoring and linking from then on; what an account was already
scored for the ring fades at the engine's rate, it is not taken back.

**Salt rotation.** A linkage hash is only comparable with hashes made with the same
`CLASSIFIER_HASH_SALT`. `linkage_key.salt_version` is part of the key, so rows are joined
only within one version. To rotate: change the gate's salt and, in the same deploy, set
`RISK_LINKAGE_SALT_VERSION` here to a new value (any short token; a record that carries
its own `saltVersion` overrides it). Rings start again from zero under the new version;
old rows stop growing and leave with the retention purge. Never reuse a version name for a
different salt. First-seen times start again with the rows, so for a week after a rotation
no account has the lead that makes it a holder (above), and an owner whose identifier is
copied in that week is held for a reviewer with the copiers, not scored, unless she is
suspect at scam level of her own (*Per account*, above).

**Activity.** Every score is computed with
`activity = {conversations30d, counterparties30d}`: the distinct conversations the profile
sent a message in and the distinct people it sent one to in the last 30 days (messages
only). It is passed as `process_signals(..., activity=...)` and on the payload. The two
numbers are read from `profile_activity`, one row per (profile, conversation) holding when
the profile last wrote there and to whom; a row is rewritten at most once an hour, so the
window's edge is that coarse. They are not counted from `signal_event`: that was a scan of
every message the sender wrote in the window, on every ingest and every tier read.

**Decay-on-read.** A tier read re-runs `process_signals` on the stored state with no
signals at the current time, so the answer is the tier now and not the tier at the
profile's last record. It is a pure read unless the tier is no longer the stored one, or a
ring the profile is in is waiting to be scored for it (it has grown, or the profile was
last scored for it on an earlier UTC day); then the profile is re-scored under its locks
and written. Ingest answers carry the same current tier. The daily maintenance job also
re-scores profiles whose stored tier is above `none`, so `tierDistribution` does not keep
accounts nobody reads.

**Reports.** `POST /api/v1/reports` with
`{reportId, ts, reporterProfileId, reportedProfileId, conversationKey, sessionId, reason, note}`
(`reason`: `scam`, `harassment`, `spam` or `other`; `note` optional, at most 500
characters) answers `{"duplicate": false, "riskTier": "<the reported account's>",
"reviewItemId": "..."}`. A `reportId` already on file is a duplicate (200, same body). A
report becomes the signal `user_report` for the reported profile unless the same reporter
has already been counted for that profile (in any session; `already_counted`), or it is
retaliation (wave 3): the reporter is `elevated` or above from its OWN behaviour
(`reporter_elevated`; a tier that comes only from reports or a ring never switches an
account's reports off, and neither does ordinary commerce), or the reporter has a
corroborating tag of its own in the reported conversation
(`reporter_tagged_in_conversation`; being reported there by the other side, a reviewer's
clearing, and ordinary commerce - the seller who asked a fake buyer to pay - do not count
as one). Either way it is stored (`user_report.scored`,
`not_scored_reason`) and reaches a reviewer. The answer does not say whether it counted.

A counted report counts for its `reporterWeight` (0..1, `user_report.reporter_weight`,
also on the stored record and in the queue's `reports`), which the engine scales the
report by. From the reporter's standing when it reports (`service.reporter_weight`):

    history = (min(1, age / 30 days) + min(1, conversations / 5)) / 2
    weight  = (1/3 + 2/3 * history) * (1 - benign / (labelled + 1))

`age` is how long ago the reporter first wrote to another person here (0 when never);
`conversations` the distinct other people it wrote to in conversations still on file.
Both leave out the reported account and the reported conversation, and a session with
the DOST agent alone counts for nothing; `labelled` its earlier reports a reviewer labelled `scam` or `benign`
(an expired item counts as neither), `benign` how many of those were benign. A reporter
with no history weighs 1/3, so three throwaway accounts count as one established
reporter.
A `conversationKey` that starts with `link:` or `linkage:` (keys only this service files
under) is a 422 here as on `/api/v1/signals`. A label's `reviewer` may not be `expired`
(422): that name is the expiry's.

**Review items.** One is opened when an account reaches tier `high` (reason `high_tier`,
or `outcome:<tag>`), on every report (`report`) and on every conversation review with
confidence >= 0.85 (`conversation_review`). Linkage opens two more: `linkage_ring` for every
held account and every ring-scored one (above), and `linkage_public_ceiling` for a hash
with more than 50 accounts. A
reviewer's own label never opens one: a `scam` label takes the account to `high` or above,
and that used to put the conversation just closed straight back in the queue. There is
one OPEN item per (profile, conversation key); later triggers are appended to its
`triggers`. Open items are listed by the account's CURRENT score: every write of an
account's score is carried onto its open items, and since an account that only decayed
has not been written, the page is read in stored order and scored now until no unread
item can beat it (at most 200 items past the page), then sorted by the score it presents. An item carries `{id, openedAt, reason, triggers, profileId, conversationKey,
riskTier, riskScore, derivedTags, linkedAccounts, rings, reports}`, with the tier, score
and links as of the read. `rings` explains `linkedAccounts`: one entry per ring the account
is in, held ones included, as `{conversationKey, saltVersion, hashKind, hash, accounts,
countedUpTo, firstSeen, othersFirstSeen, firstToUseIt, held, promoted}` (the salted hash,
never the identifier).

**Labels.** `POST /api/v1/review-queue/{id}/label` with `{label, reviewer, note}` stores
the label, closes the item and tells the engine: `scam` -> `review_confirmed`, `benign` ->
`review_cleared` (which takes that conversation's inferred tags and its report back out
of the account), `unsure` -> nothing. An item is labelled once: the same label from the
same reviewer again is answered as the success it was, anything else is a 409.

`benign` also takes the account out of the rings that were on the item: the one a
`linkage_ring` item was opened for, or, for any other item, every ring the account is in
at that moment. A ring is hard evidence that `review_cleared` on a chat leaves alone, so
without this a seller whose id throwaway accounts had copied stayed scored after being
cleared. Her rows are marked (`linkage_key.cleared_at`: the identifier neither scores nor
links her again, the other accounts on it are untouched), and the engine is told with a
`review_cleared` on the conversation `linkage:<hash>` (with the hash in `detail` too);
if the loaded engine does not act on that, the
ring's record is taken out of the stored account state here
(`linkageClearsEngineIgnored`).

**Retention.** `RISK_RETENTION_DAYS` (default 180). The daily job (`RISK_PURGE_CRON`,
default `30 3 * * *` UTC) deletes raw records (`signal_event`), conversation state,
linkage rows, reports and CLOSED review items older than that. It never deletes an OPEN
review item or its evidence, which is only what the item is ABOUT (wave 3): the records and
state of the item's conversation, or, for an item about an identifier (`linkage_ring`,
`linkage_public_ceiling`), the linkage rows of that hash the item can show - its own
profile's, and those seen within 90 days of its last trigger (its opening when it had
none), not older ones that burners re-triggering their items would otherwise keep for
ever (finding W4R-10); and the reports attached to an item still on file. Nothing else the
account sent is held back for it.

Before the purge, the same daily job closes every OPEN item that has taken no trigger
for `RISK_REVIEW_MAX_AGE_DAYS` (default 60; counted from the last trigger attached, so a
report on an old item is not closed unread) as `unsure`, by reviewer `expired` (status
`EXPIRED`), with no engine signal: nobody looked. From then on it is a closed item like any
other, and a later trigger for the same conversation opens a new one. Without this every
report opened an item that held its evidence for as long as nobody worked the queue. A
value below 1 expires nothing. Once an item is labelled, its evidence is ordinary old
data again; the label itself and its reports are kept for the full period after the
label. `profile_activity` rows go by age. Account state (`profile_risk`) and
`outcome_event` are not purged. A value below 1 turns the purge off (and logs it) instead
of deleting everything. A conversation that loses raw records while its state is kept is
marked, and its late records are no longer re-folded (Delivery, above).

**Locks.** Wave 2 adds two lock classes to the two above, always taken in this order:
`conversation:<key>`, then one lock per linkage hash (sorted), then `profile:<id>`
(sorted). A report and a label take their conversation's lock like a message. Opening a
review item takes a shared advisory lock that the purge takes exclusively for each batch,
so a purge cannot delete, as unprotected, the evidence of an item whose transaction has
not committed yet.

**Migrations.** `007_linkage.sql` adds `linkage_key` and `signal_event.kind` (backfilled
from each record). `008_reports_review.sql` adds `user_report`, gives `review_queue` a
`conversation_key`, `triggers`, `label` and `label_note`, and replaces the 005 index (one
OPEN row per profile) with one OPEN row per (profile, conversation). Every migration file
runs on every boot, so `005_*` now does nothing once `review_queue.conversation_key`
exists. Both are forward-only. `009_linkage_holders_activity.sql` adds
`linkage_key.scored_at`, `cleared_at`, `promoted` and `peers`, two partial indexes the
bounded linkage read uses (one lists the kinds that can ring;
`tests/test_migrations.py` fails if it and `mapping.LINKAGE_RING_KINDS` drift apart),
`conversation_risk.history_purged_at`, and the `profile_activity` table, filled once from
the last 30 days of `signal_event`. Additive; code from before it runs against the
migrated tables. `010_abuse_hardening.sql` (wave 3) adds
`profile_activity.first_message_at` (when the profile first wrote in each conversation;
filled once from the earliest message on file, including conversations older than 009's
30 days), `profile_risk.risk_tags`, `user_report.reporter_weight`,
`review_queue.last_trigger_at` and the indexes the reporter record, the holder rule, the
expiry and the score refresh read. It drops `profile_seen`, which an earlier wave 3 build
kept and nothing reads. Otherwise additive. `011_ring_holds.sql` (wave 4) adds
`linkage_key.held_at` and `held_as` (when and as what - `holder` or `no_holder` - a
profile was last held on an identifier instead of scored; both NULL once it is scored)
and the `linkage_confirmed` table (one row per identifier a reviewer confirmed, purged
unless an open item sits on its `link:` key). Additive. `012_ring_hold_not_suspect.sql`
(wave 5) lets `held_as` also be `not_suspect`, replacing 011's CHECK only while it lacks
that value.

| Variable | Default | Meaning |
|---|---|---|
| `RISK_RETENTION_DAYS` | `180` | Retention of raw risk data, in days; below 1 disables the purge |
| `RISK_PURGE_CRON` | `30 3 * * *` | When the review-item expiry, the purge and the decay sweep run (scheduler timezone) |
| `RISK_REVIEW_MAX_AGE_DAYS` | `60` | Open review items with no trigger for this long are closed as `unsure` by `expired`; below 1 disables it |
| `RISK_LINKAGE_SALT_VERSION` | `1` | Which gate salt made the linkage hashes on records that do not say |
| `RISK_LINKAGE_IGNORE` | empty | `kind:hash,kind:hash` that never ring |

**Body limits.** Every POST (and PUT/PATCH) body is capped at 64 KB before anything
parses it (`app.main.BodyLimit`): 413, decided from `Content-Length` when the client sends
it and by counting the bytes otherwise. `/api/v1/reviews` is capped at what its model can
legally carry (`main.REVIEW_BODY_LIMIT_BYTES`, about 160 KB: 100 KB of multimedia plus
5000 characters of text at 12 bytes each when escaped, plus the envelope). Within the cap,
an undeclared field of a record is stored only up to 2 KB serialised, and all of a
record's undeclared fields together up to 8 KB: the top level, each signal, and every key
inside the declared free-form objects (`context`, `detail`, a signal's `detail`); the keys
this service reads there are capped per field but never pushed out by the shared budget.
The names of the ones left out are stored in `droppedUnknownFields` (a sender's own
`droppedUnknownFields` is never stored).

### Which engine runs

`app/batch_engine.load_engine_module()` loads `$ENGINE_PATH/engine.py` when `ENGINE_PATH` is
set, else `vendor/engine.py`, and logs the resolved file at first use
(`Reputation engine loaded from ...`). The Docker image copies `vendor/engine.py` to `/engine`
and pins `ENGINE_PATH=/engine`, and CI runs without a `.env`, so the vendored copy is what runs
in a container and in CI. Set `ENGINE_PATH` only to develop against a checkout of
`dost-reputation`; leave it empty wherever the vendored, reviewed copy is meant to be
authoritative. Refresh it with `cp ../dost-reputation/engine.py vendor/engine.py` — byte for
byte, never edited here.

The engine is imported during startup, not by the first record: the import takes seconds,
longer than dost-talk waits for an ingest. If it cannot be loaded the service still boots
(reviews and reads do not need it), logs the failure, and reports it on
`/api/v1/risk/status`.

The test suite ignores `ENGINE_PATH` and always loads `vendor/engine.py`, and
`tests/test_risk_contract.py` fails when a `../dost-reputation/engine.py` checkout exists
and differs from the vendored copy.

## Auth

All endpoints except `/health`, `/ready`, `/docs`, `/redoc`, and `/openapi.json` — the risk
routes above included — require an `X-Access-Key` header matching `GUARD_ACCESS_KEY`.

**The check fails open.** With `GUARD_ACCESS_KEY` empty or unset the middleware skips auth
entirely and the service logs `GUARD_ACCESS_KEY is not set — API authentication is DISABLED`
at startup. That is a local-development convenience only: set it in every environment this
service is deployed to. `docker compose` reads it from `.env`, and `.env.example` ships it
empty, so a copied example file runs unauthenticated until you fill it in.

## Status

- 346 tests (4 rounds of code review complete; risk service reviewed once more; fraud layer
  waves 1 and 2 added). The tests that need wave 2 engine names fail, by design, against
  a `vendor/engine.py` that does not carry them yet
- CI via GitHub Actions (Postgres service + pytest on push/PR)
