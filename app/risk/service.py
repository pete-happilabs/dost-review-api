"""One gate record in -> conversation stage machine -> sender's account state -> tier."""
from __future__ import annotations

import asyncio
import copy
import inspect
import logging
from datetime import UTC, datetime, timedelta
from typing import Any

from app.batch_engine import load_engine_module  # already loads vendor/engine.py
from app.config import settings
from app.risk import mapping, metrics
from app.risk import store as store_module
from app.risk.store import PostgresRiskStore, RiskStore

logger = logging.getLogger(__name__)

_store: RiskStore | None = None
# The risk score at which a human looks: the engine's floor for tier "high". A review
# item is opened when an account REACHES that tier (see _fold), so this number is no
# longer compared with anything here; it stays because callers read it to know the band.
QUEUE_AT = 60.0
_HIGH_TIERS = ("high", "critical")
_NO_STANDING = {"riskTier": "none", "riskScore": 0.0, "repeatedAcross": []}

# A late record re-folds its whole conversation in ts order (see _replay). That is a read
# of every stored record for the key, so it is bounded: past this many, the record is
# folded in arrival order instead and the skip is counted. Late arrivals are retries a few
# seconds behind, in conversations far shorter than this.
REPLAY_MAX_EVENTS = 2000

# "Late" is judged against the latest ts on file, and a ts is another machine's clock. A
# record stamped hours ahead (one bad stamp is enough) stayed "the latest" until real
# time caught up with it, and every record of its conversation until then was a late
# record and a full replay. A record cannot have been sent after it arrived, so one
# stamped further ahead of its own arrival than this is not what lateness is measured
# against. Wide enough that this service's own clock running a little behind the gate's
# does not switch late-record handling off; a stamp inside it costs replays for at most
# this long.
STAMPED_AHEAD_TOLERANCE = timedelta(minutes=5)

# -- fraud layer wave 2 (contract W2 sections 2 and 3) --------------------------------

# A linkage hash rings when at least this many OTHER accounts used it as their own inside
# the window (contract W2 section 2: N >= 2, within 90 days).
LINKAGE_MIN_OTHERS = 2
# The store keeps the same window when it decides which rows an open item pins (purge).
LINKAGE_WINDOW = store_module.LINKAGE_WINDOW
# More accounts than this on one hash is the size at which a human is asked whether the
# identifier is an institution's (a marketplace's collect handle, a courier's support
# line) that nobody has listed in RISK_LINKAGE_IGNORE yet: the audit's largest ring is 40
# burner profiles, and the salted hash cannot be looked up. It is a question, not an
# answer: the hash keeps ringing for its accounts until ops lists it. It is also how far
# a ring is counted (_count_cap) and the most linkedAccounts ever says.
LINKAGE_PUBLIC_ACCOUNTS = 50
# How many of a profile's own identifiers one request looks at, most recently used
# first. An account that pastes a new phone number into every message must not make
# each later message of its own cost more; the identifier it actually collects on is
# the one it keeps using, so it stays inside this.
LINKAGE_PROFILE_KEYS = 256
# A profile that used an identifier this long before any other account in the ring is
# its holder, and is not scored by accounts that start using it later (_holder_of).
# With less lead the earliest account is still the holder when it has history of its
# own and the accounts that joined are newcomers (contract W3 and W4 section 2); this
# covers the rest: a week after first sharing her id a seller is its holder whoever
# joins it.
LINKAGE_HOLDER_LEAD = timedelta(days=7)
# An identifier the sender only "mentioned" counts as its own once it has given it to
# this many different people (_roles). One is a buyer asking a seller about a number;
# two is that buyer also asking a friend; three is a payment line.
LINKAGE_MENTION_PEERS = 3
# What "busy" is measured over when the engine normalises ordinary-commerce tags by rate
# (contract W2 section 1: conversations30d / counterparties30d).
ACTIVITY_WINDOW = timedelta(days=30)
# A conversation reviewer's flag this confident puts the conversation in front of a human
# whatever the account's tier (contract W2 section 3).
REVIEW_FLAG_ITEM_AT = mapping.REVIEW_HARD_CONFIDENCE
RETENTION_DAYS_DEFAULT = 180
PURGE_BATCH = 5000
DECAY_SWEEP_LIMIT = 1000

# -- fraud layer wave 3 (contract W3): what other accounts do may open a review item and
# add up to "elevated", but never switches off an account's own protections -----------

# The tiers at which an account's OWN behaviour makes it a suspect: its reports are not
# scored (retaliation), and it makes the other accounts on its identifiers "flagged".
_AT_RISK_TIERS = ("elevated", "high", "critical")
# A tag counts as the account's own behaviour while the engine still weighs it above
# this (riskTags are recency weights, 1.0 when fresh): a tag faded to almost nothing is
# no longer where the tier comes from.
OWN_TAG_MIN_WEIGHT = 0.05
REVIEW_MAX_AGE_DAYS_DEFAULT = 60
# The open review page (_open_page) is read from the store REVIEW_PAGE_BATCH_EXTRA items
# past the page at a time, and at most REVIEW_PAGE_SCAN_EXTRA items past it in all.
REVIEW_PAGE_BATCH_EXTRA = 10
REVIEW_PAGE_SCAN_EXTRA = 200
# How many ring-mates with no stored riskTags (rows written before migration 010) one
# ring judgement scores with the engine (_suspects_among): a migration leftover that
# every later write replaces.
FLAG_UNSCORED_MAX = 4

# -- fraud layer wave 4 (contract W4 section 2): an account's tier comes from ITS OWN
# behaviour, applied to the two places a ring still leaked (findings W3-I2, W3-I5) ----

# The review item every account a ring holds or scores gets, one per identifier; a scam
# label on one confirms the ring (label_review_item).
RING_ITEM_REASON = "linkage_ring"
# What a held profile is held as (linkage_key.held_as, migration 011; _ring_detail).
HELD_AS_HOLDER = "holder"
HELD_NO_HOLDER = "no_holder"
# Since wave 5 (contract W5 section 1): held on a ring that HAS a holder, because the
# account is not suspect of its own and no reviewer labelled its own item scam.
HELD_NOT_SUSPECT = "not_suspect"
# linkedFlagged (b): how many OTHER accounts on an identifier must be in the ring (scored
# by it, or confirmed by a reviewer) before an account that asks to be paid is shown to
# its counterparty as linked. Three: two throwaway accounts pasting a seller's id can
# never reach it, and a genuine ring of four accounts working one mule id does.
LINKAGE_FLAG_OTHERS = 3
# How many of a sender's rings one ingest answer judges for linkedFlagged (b), most
# recently used first. Each costs _judge_ring's three reads, and the rule is only asked
# once the sender asked to be paid in the conversation and is scored on a ring of four.
FLAG_RINGS_MAX = 8

# reporterWeight (contract W3 section 1): what one report counts for, 0..1, from the
# reporter's standing when it reports.
#
#   history  = (min(1, age / REPORTER_AGE_FULL)
#               + min(1, conversations / REPORTER_CONVERSATIONS_FULL)) / 2
#   weight   = (REPORTER_WEIGHT_FLOOR + (1 - REPORTER_WEIGHT_FLOOR) * history)
#              * (1 - benign / (labelled + 1))
#
#   age            since the reporter first wrote to another person here, the reported
#                  account and the reported conversation left out; 0 when it never has
#   conversations  distinct OTHER people it has written to in conversations still on
#                  file, the reported account left out
#   Both are measured in other humans (RiskStore.service_history): the reported chat is
#   the one thing a throwaway account has, and a line to the DOST agent costs nothing.
#   Counted from the age of that chat, or from agent-only sessions, a burner waiting a
#   month weighed 1.0 (finding RV3-RISK-02).
#   labelled       its earlier reports whose item a reviewer labelled scam or benign
#   benign         how many of those were benign. The +1 is a one-report prior: one
#                  report found wrong halves the next, it does not zero it
#
# A reporter with no history weighs REPORTER_WEIGHT_FLOOR = 1/3 (the contract's "at most
# 0.34"): three throwaway accounts count as one established reporter, the floor at which
# the false-report flood of finding W2-I1 stops being cheap. A reporter a month on the
# service with five other conversations and no wrong reports weighs 1.0.
REPORTER_WEIGHT_FLOOR = 1.0 / 3.0
REPORTER_AGE_FULL = timedelta(days=30)
REPORTER_CONVERSATIONS_FULL = 5


def get_store() -> RiskStore:
    global _store
    if _store is None:
        _store = PostgresRiskStore()
    return _store


class _ReplayFailed(Exception):
    """A stored record could not be re-folded; the message says which and why."""


class _EngineRejected(Exception):
    """Raised inside a store transaction so an engine input error rolls the whole ingest
    back: the event must not stay on file as "seen" when it was never folded.

    Deliberately beyond the plan text, which returned {"error": ...} after the insert had
    committed - a retry then answered duplicate:true and the record was never folded. The
    route contract is unchanged: error -> 422, duplicate -> 200, else 202.
    """

    def __init__(self, error: dict[str, Any]):
        super().__init__(error.get("message"))
        self.error = error


async def ingest_record(record: dict[str, Any]) -> dict[str, Any]:
    """One gate record -> conversation stage machine -> sender's account state -> tier.

    Delivery is at-least-once and unordered: dost-talk retries with backoff, and records
    for one conversation overlap. So the whole fold runs in one transaction under a
    per-conversation lock (and a per-profile lock inside _fold) - two records never read
    the same state and each overwrite the other's turn; a failure after the insert leaves
    no row behind, so the retry re-processes instead of answering "duplicate"; a duplicate
    is answered with the sender's current standing; and a record that arrives after a later
    one is folded where its ts puts it, not where the network did (_replay), adding to
    accounts only the tags its own arrival completes.

    Returns {"duplicate", "riskTier", "riskScore", "repeatedAcross", "derivedTags",
    "linkedAccounts"} - dost-talk refreshes its tier cache from riskTier on every answer,
    duplicate or not - or {"error": {...}} when the engine refuses the input.
    """
    kind = mapping.record_kind(record)
    if mapping.reserved_conversation_key(mapping.conversation_key(record)):
        # The key spaces this service folds linkage hashes and ring clearings under. A
        # record filed there would be a turn in, and overwrite the state of, some hash's
        # ring, or (labelled) a clearing of it.
        metrics.incr("recordsReservedKeyRefused")
        return {"error": {"message": "conversationKey prefix is reserved",
                          "willRetry": False}}
    if kind in mapping.INTERNAL_KINDS:
        # A report or a reviewer's label reaches the engine as a record of its own kind,
        # written by ingest_report / label_review_item after their own checks. Accepted
        # from outside, anyone holding the access key could file a "scored" report or a
        # "scam" label by posting the record directly.
        metrics.incr("recordsInternalKindRefused")
        return {"error": {"message": f"kind {kind!r} is written by this service only",
                          "willRetry": False}}
    try:
        out = await _ingest_record(record)
    except Exception as exc:
        # Counted before it becomes a 500: an ingest that raises folds nothing, and a
        # status read has to be able to tell "quiet" from "broken".
        metrics.incr("recordsFailed")
        metrics.mark("lastError", type(exc).__name__)
        raise
    if "error" in out:
        metrics.incr("recordsEngineRejected")
        _engine_error("ingest")
    elif out["duplicate"]:
        metrics.incr("recordsDuplicate")
    else:
        metrics.incr("recordsIngested")
        metrics.mark("lastIngest")
    return out


async def _ingest_record(record: dict[str, Any]) -> dict[str, Any]:
    engine = load_engine_module()
    store = get_store()

    sender = record["srcProfileId"]
    kind = mapping.record_kind(record)
    key = mapping.conversation_key(record)
    counterparty = mapping.counterparty_of(record)
    event_ts = mapping.parse_ts(record["ts"])
    # Shape the engine event before touching the store: a record the mapper cannot read
    # must fail before any row exists for it.
    event = mapping.to_conversation_event(record)
    _observe_shape(record, counterparty, event_ts)

    try:
        async with store.transaction(f"conversation:{key}"):
            # Asked BEFORE the insert, so the answer is about the records already on file.
            latest = await store.latest_event_ts(key, max_ahead=STAMPED_AHEAD_TOLERANCE)
            inserted = await store.insert_signal_event(
                record, conversation_key=key, counterparty=counterparty, event_ts=event_ts)
            if not inserted:
                # The first delivery was folded; say what it derived and where the sender
                # stands NOW. A retry whose first answer was lost must not come back
                # empty-handed - the tier in this body is what refreshes dost-talk's cache.
                derived = await store.derived_tags_of(record)
                return {"duplicate": True, **await _peek(sender),
                        "derivedTags": _tag_names(derived, sender),
                        **await _linkage_answer(store, sender, record=record)}

            if kind not in mapping.FOLDED_KINDS:
                # On file and nothing else (agent_output, a kind nobody here knows): no
                # engine event, no linkage keys, no activity, no fold. The answer still
                # carries the standing of the profile the record was filed under.
                return {"duplicate": False, **await _peek(sender), "derivedTags": [],
                        **await _linkage_answer(store, sender)}

            # `fresh` pairs each tag this record's arrival caused with the record whose
            # event fired it: that record names the two people the tag is between.
            fresh: list[tuple[dict[str, Any], dict[str, Any]]] = []
            if event is not None:
                replayed = None
                if latest is not None and event_ts is not None and event_ts < latest:
                    # Even a late record with no signals is replayed: it is a turn, and
                    # the engine's "within N turns" windows count turns. The invariant is
                    # simple and worth the read: the stored state is what folding the
                    # stored records in ts order gives.
                    metrics.incr("recordsLate")
                    replayed = await _replay(engine, store, key, record)
                if replayed is not None:
                    state, fresh = replayed
                else:
                    conv_out, _ = engine.process_conversation({
                        "conversationId": key,
                        "state": await store.get_conversation_state(key),
                        "events": [event],
                    })
                    if "error" in conv_out:
                        raise _EngineRejected(conv_out["error"])
                    state = conv_out["state"]
                    fresh = [(d, record) for d in conv_out["derivedTags"]]
                await store.put_conversation_state(key, state)

            # Each tag goes into the account it belongs to, and only there. One in-order
            # record yields tags for its own sender; a replay can also surface a tag for the
            # other person in the conversation (a late milestone completes THEIR sequence).
            derived: list[dict[str, Any]] = []
            by_profile: dict[str, list[dict[str, Any]]] = {}
            for d, source in fresh:
                d = _with_reporter_weight(d, source)
                derived.append(dict(d))
                by_profile.setdefault(d["profileId"], []).extend(mapping.derived_to_signals(
                    [d], conversation_id=key, sender=source["srcProfileId"],
                    counterparty=mapping.counterparty_of(source)))
            # A signal that changes the account without deriving a tag (review_cleared)
            # goes to the account layer as itself, unless the engine already emitted it.
            emitted = {(d["tag"], d["profileId"]) for d in derived}
            for directive in mapping.account_directives(event, conversation_id=key):
                if (directive["tag"], directive["profileId"]) not in emitted:
                    derived.append(directive)
                    by_profile.setdefault(directive["profileId"], []).append(
                        _account_item(directive))

            if kind in mapping.SENDER_KINDS:
                if kind == mapping.KIND_MESSAGE:
                    await store.note_activity(profile_id=sender, conversation_key=key,
                                              counterparty=counterparty)
                # Link locks are taken here: after the conversation's, before any
                # profile's. Every path that takes more than one kind keeps that order.
                ring_tags, answer, ring_items = await _linkage(
                    engine, store, sender, keys=mapping.linkage_keys(record),
                    version=mapping.salt_version(
                        record, getattr(settings, "risk_linkage_salt_version", None)),
                    seen_at=event_ts, counterparty=counterparty, conversation_key=key,
                    asks=mapping.asks_for_money(record), own=by_profile.get(sender))
                for d in ring_tags:
                    derived.append(d)
                    by_profile.setdefault(sender, []).append(_account_item(d))
            else:
                answer, ring_items = await _linkage_answer(store, sender), []

            if derived:
                await store.set_derived_tags(record, derived)
                for d in derived:
                    metrics.note("accountDirectives" if d["tag"] in mapping.ACCOUNT_DIRECTIVES
                                 else "derivedTags", d["tag"])

            # Sorted: every ingest takes its profile locks in the same order, so two
            # conversations that touch the same two accounts cannot deadlock. The sender
            # is in the pass whether or not it has a tag: the tier in the answer is the
            # sender's standing NOW (decay, this month's activity), not the stored one.
            standing: dict[str, dict[str, Any]] = {}
            for profile_id in sorted({*by_profile, sender}):
                if profile_id in by_profile:
                    # A reviewer's label never opens an item: the tier it moves the
                    # account to is the reviewer's own decision about a conversation
                    # they have just closed. Opened, a "scam" label put the same
                    # conversation straight back in the queue, and labelling that one
                    # wrote the conversation into the label export twice.
                    standing[profile_id] = await _fold(
                        profile_id, signals=by_profile[profile_id], outcomes=[],
                        session_id=record["sessionId"], conversation_key=key,
                        open_item=kind != mapping.KIND_REVIEW_LABEL)
                else:
                    standing[profile_id] = await _settled(profile_id)
            # After the profile locks, as every item is opened: an item row is never
            # held while a profile lock is waited for.
            await _open_ring_items(store, ring_items, standing[sender]["riskScore"])

            flag = mapping.review_flag_signal(record)
            if flag is not None and flag["confidence"] >= REVIEW_FLAG_ITEM_AT:
                await _open_item(
                    store, profile_id=sender, conversation_key=key,
                    session_id=record["sessionId"], reason="conversation_review",
                    risk_score=standing[sender]["riskScore"],
                    evidence={"conversationReview": {**flag["detail"],
                                                     "confidence": flag["confidence"]}})
            return {"duplicate": False, "riskTier": standing[sender]["riskTier"],
                    "riskScore": standing[sender]["riskScore"],
                    "repeatedAcross": standing[sender]["repeatedAcross"],
                    "derivedTags": _tag_names(derived, sender), **answer}
    except _EngineRejected as rejected:
        return {"error": rejected.error}


def _with_reporter_weight(tag: dict[str, Any], source: dict[str, Any]) -> dict[str, Any]:
    """A reported_by_counterparty tag fired by a report record, carrying that report's
    reporterWeight in its detail (contract W3 section 1).

    The weight is decided when the report arrives and stored on the record, and the
    signal the stage machine reads carries it. The account layer scales by the TAG's
    detail, and a stage machine that does not copy the field onto the tag it derives
    must not turn a third of a report into a whole one on the way there."""
    if (tag.get("tag") != mapping.WAVE2_DERIVED_TAGS[mapping.USER_REPORT]
            or mapping.record_kind(source) != mapping.KIND_USER_REPORT):
        return tag
    weight = mapping.reporter_weight_of(source.get("detail"))
    detail = tag.get("detail") if isinstance(tag.get("detail"), dict) else {}
    if weight is None or "reporterWeight" in detail:
        return tag
    return {**tag, "detail": {**detail, "reporterWeight": weight}}


def _account_item(tag: dict[str, Any]) -> dict[str, Any]:
    """A tag-shaped item that already names its conversation (a ring tag, a directive)
    -> a process_signals item. It is between its profile and nobody: no counterparty."""
    return {**{k: v for k, v in tag.items() if k not in ("profileId", "ts")},
            "counterpartyId": None, "createdAt": tag["ts"]}


async def _replay(engine: Any, store: RiskStore, key: str, record: dict[str, Any],
                  ) -> tuple[dict[str, Any], list[tuple[dict, dict]]] | None:
    """Re-fold a conversation's stored records in ts order. None = could not; fold in
    arrival order instead.

    The stage machine records FIRST occurrences and fires on sequences ("an ask after a
    claim"), so it assumes events arrive in order. They do not: a retried record lands
    behind the ones sent after it, and a claim folded after the ask it preceded derived
    nothing. Patching the stored state cannot fix that - the state does not remember what
    it would have done - so the conversation is re-folded from its records
    (signal_event), the late one (`record`) included.

    That is only right while the records on file ARE the conversation. Two cases where
    they are not, and the record is folded in arrival order instead:
      - the retention purge has deleted some of them (history_purged). The stored state
        outlives the records it was built from; re-folded from what is left, a deal
        that reached its milestones a year ago lost them to one late record, and the
        seller's next ordinary ask was scored as an ask with no deal behind it;
      - the key is a linkage hash's own conversation. Its state is built from ring
        events that are never stored as records, so there is nothing to rebuild it from.

    Returns the rebuilt state and the tags to fold into accounts now (see _refold).
    """
    if key.startswith(mapping.LINKAGE_CONVERSATION_PREFIX):
        metrics.incr("replaysSkippedReservedKey")
        return None
    if await store.history_purged(key):
        metrics.incr("replaysSkippedPurged")
        return None
    # Counted first, without reading a record: a conversation past the cap is past it for
    # good (a pair key never expires), and every late record it ever receives lands here.
    count = await store.count_conversation_events(key, REPLAY_MAX_EVENTS + 1)
    if count > REPLAY_MAX_EVENTS:
        metrics.incr("replaysSkippedTooLarge")
        logger.warning("risk replay %s: more than %d records; folding in arrival order",
                       key, REPLAY_MAX_EVENTS)
        return None
    rows = await store.conversation_events(key, REPLAY_MAX_EVENTS)
    try:
        # In a thread, as batch_engine does for process_reputation: up to REPLAY_MAX_EVENTS
        # synchronous engine calls would otherwise hold the event loop, and with it every
        # other request of this worker, for the length of the re-fold.
        state, fresh = await asyncio.to_thread(_refold, engine, key, rows, record)
    except _ReplayFailed as failed:
        # Not the new record's fault and not retryable into success: keep the stored
        # state and let the caller fold the new record the ordinary way.
        metrics.incr("replaysFailed")
        logger.error("risk replay %s: %s", key, failed)
        return None
    if state is None:
        return None       # nothing datable on file: nothing to rebuild from
    metrics.incr("replays")
    return state, fresh


def _refold(engine: Any, key: str, rows: list[dict[str, Any]], record: dict[str, Any],
            ) -> tuple[dict[str, Any] | None, list[tuple[dict, dict]]]:
    """The rebuilt state of a conversation, and the tags `record`'s arrival is the cause of.

    Pure and synchronous (it runs in a worker thread): no store, no counters.

    A tag is folded into an account by the ingest of the record that caused it, once. For
    an in-order record that is whatever the engine derives from it. For a late one it is
    what re-folding the conversation WITH the record derives that re-folding it WITHOUT
    the record does not, less anything an earlier ingest already folded (derived_tags).

    The "without" half is the point. The re-fold runs today's mapper and engine over every
    row, so it also derives tags no ingest ever folded: from rows written before 006
    (derived_tags NULL: what was folded is not on record) and from rows older than a
    rule that now fires on them. Folded here, those re-scored an account's whole history
    on the arrival of one unrelated late record - a plain message took a sender from
    elevated to critical - and only for the accounts that happened to have a late record.
    A replay therefore never re-scores history; doing that is a deliberate backfill over
    every conversation, not a side effect of delivery order.
    """
    folded = {mapping.tag_identity(t) for row in rows for t in (row.get("derived") or [])
              if isinstance(t, dict)}
    dated = [(mapping.parse_ts(row["record"].get("ts")), row["record"]) for row in rows
             if isinstance(row.get("record"), dict)]
    # sorted() is stable, so records with equal ts keep their arrival order. A record
    # whose ts does not parse has no place in the order; the engine skips such events too.
    ordered = [stored for _, stored in
               sorted((pair for pair in dated if pair[0] is not None), key=lambda p: p[0])]

    state, derived = _fold_in_order(engine, key, ordered)
    candidates: list[tuple[dict, dict]] = []
    for d, source in derived:
        identity = mapping.tag_identity(d)
        if identity not in folded:
            folded.add(identity)
            candidates.append((d, source))
    if not candidates:
        # The usual late record: nothing new, so nothing to attribute and no second fold.
        return state, []

    mine = mapping.dedupe_key(record)
    _, baseline = _fold_in_order(
        engine, key, [stored for stored in ordered if mapping.dedupe_key(stored) != mine])
    without = {mapping.tag_identity(d) for d, _ in baseline}
    return state, [(d, source) for d, source in candidates
                   if mapping.tag_identity(d) not in without]


def _fold_in_order(engine: Any, key: str, records: list[dict[str, Any]],
                   ) -> tuple[dict[str, Any] | None, list[tuple[dict, dict]]]:
    """Fold stored records, already in order, from an empty state. Returns the state (None
    when no record was an engine event) and each derived tag paired with the record whose
    event fired it: that record names the two people the tag is between.

    One engine call per record, not one for the list: the engine's output does not say
    which event fired which tag.
    """
    state: dict[str, Any] | None = None
    derived: list[tuple[dict, dict]] = []
    for stored in records:
        try:
            event = mapping.to_conversation_event(stored, observe=False)
        except Exception as exc:
            # Any exception, not a list of the ones seen so far: a stored record the
            # mapper cannot read (a row written under older validation, or not through
            # the route at all) must not make every later late record of its conversation
            # a 500 that dost-talk retries three times and then drops.
            raise _ReplayFailed(f"stored record {mapping.record_ref(stored)} is unreadable "
                                f"({type(exc).__name__})") from exc
        if event is None:
            continue
        out, _ = engine.process_conversation(
            {"conversationId": key, "state": state, "events": [event]})
        if "error" in out:
            raise _ReplayFailed(f"engine refused stored record {mapping.record_ref(stored)}: "
                                f"{out['error'].get('message')}")
        state = out["state"]
        derived.extend((d, stored) for d in out["derivedTags"])
    return state, derived


def _observe_shape(record: dict[str, Any], counterparty: str | None, event_ts: Any) -> None:
    """Count what the record says about its SENDER's software, once per delivery.

    Each of these is a way the layer degrades without failing: a dost-talk that predates
    the contract (no recordId: dedupe is back on the client's eventId; no conversationKey:
    state is back on the client's sessionId; no counterparty: the cross-victim rule is
    blind), or a gate left in shadow (rejects recorded, nothing scored).
    """
    kind = mapping.record_kind(record)
    metrics.note("recordKinds", kind)
    if kind not in mapping.KNOWN_KINDS:
        logger.warning("risk ingest %s: unknown record kind %r; stored, not folded",
                       mapping.record_ref(record), kind)
    if not record.get("recordId"):
        metrics.incr("recordsWithoutRecordId")
    if not record.get("conversationKey"):
        metrics.incr("recordsWithoutConversationKey")
    if "counterpartyProfileId" not in record:
        metrics.incr("recordsWithoutCounterpartyField")
    elif record["counterpartyProfileId"] and counterparty is None:
        metrics.incr("counterpartyRefused")
        logger.warning("risk ingest %s: counterpartyProfileId %r is not another human; "
                       "ignored", mapping.record_ref(record), record["counterpartyProfileId"])
    if event_ts is None:
        # Stored, but the engine skips an event it cannot date, so nothing is derived.
        metrics.incr("recordsUnparseableTs")
        logger.warning("risk ingest %s: unparseable ts %r", mapping.record_ref(record),
                       record.get("ts"))
    elif event_ts > datetime.now(UTC) + STAMPED_AHEAD_TOLERANCE:
        # Folded like any other record, but never what "late" is measured against. Many
        # of these means a clock is wrong: the stamper's ahead, or this service's behind.
        metrics.incr("recordsStampedAhead")
        logger.warning("risk ingest %s: ts %r is ahead of its own arrival",
                       mapping.record_ref(record), record.get("ts"))
    mode = mapping.gate_mode(record)
    if mode is not None:
        metrics.note("gateModes", mode)


def _tag_names(derived: list[dict[str, Any]], profile_id: str) -> list[str]:
    """The names of `profile_id`'s tags, first occurrence order, no repeats. A directive
    stored beside the tags (review_cleared) is not a tag and is not named."""
    names: list[str] = []
    for d in derived:
        if (isinstance(d, dict) and d.get("profileId") == profile_id
                and d.get("tag") not in names and d.get("tag") not in mapping.ACCOUNT_DIRECTIVES):
            names.append(d["tag"])
    return names


async def ingest_outcome(*, profile_id: str, tag: str, reporter_id: str | None,
                         session_id: str | None, evidence: dict) -> dict[str, Any]:
    store = get_store()
    try:
        async with store.transaction(f"profile:{profile_id}"):
            await store.insert_outcome(profile_id=profile_id, reporter_id=reporter_id,
                                       session_id=session_id, tag=tag, evidence=evidence)
            return await _fold(profile_id, signals=[],
                               outcomes=[{"tag": tag,
                                          "conversationId": session_id or f"outcome:{tag}",
                                          "counterpartyId": reporter_id}],
                               session_id=session_id, reason=f"outcome:{tag}", evidence=evidence)
    except _EngineRejected as rejected:
        _engine_error("outcome")
        return {"error": rejected.error}


async def _fold(profile_id: str, *, signals, outcomes, session_id, conversation_key=None,
                reason=None, evidence=None, open_item=True):
    """Fold into the profile under its lock. Nested inside a conversation transaction when
    called from ingest_record (same connection, one more advisory lock); standalone
    otherwise.

    With nothing to fold this is the decay-on-read: the stored state is scored at the
    current time and with the current activity, and written back. A profile with no row
    and nothing to fold is left without a row.
    """
    engine = load_engine_module()
    store = get_store()
    async with store.transaction(f"profile:{profile_id}"):
        prev = await store.get_profile(profile_id) or {}
        if not prev and not signals and not outcomes:
            return {"duplicate": False, **_NO_STANDING}
        out = await _score(engine, store, profile_id, prev, signals, outcomes)
        if "error" in out:
            raise _EngineRejected(out["error"])
        before = prev.get("risk_tier") or "none"
        await _write_profile(store, profile_id, prev, out)
        if out["riskTier"] != before:
            metrics.note("tierChanges", f"{before}->{out['riskTier']}")
        if open_item and out["riskTier"] in _HIGH_TIERS and (signals or outcomes):
            # "First reaches high": the tier it had a moment ago, before these items, was
            # lower. The STORED tier is not that - it is as old as the last write - so an
            # account stored as "high" that has since faded and is pushed back up is
            # scored once more without the items to see where it really stood.
            if before in _HIGH_TIERS and prev:
                faded = await _score(engine, store, profile_id, prev, [], [])
                before = faded.get("riskTier", before)
            if before not in _HIGH_TIERS:
                await _open_item(store, profile_id=profile_id,
                                 conversation_key=conversation_key, session_id=session_id,
                                 reason=reason or "high_tier", risk_score=out["riskScore"],
                                 evidence={"riskTags": out["riskTags"],
                                           "repeatedAcross": out["repeatedAcross"],
                                           **(evidence or {})})
    return {"duplicate": False, "riskTier": out["riskTier"], "riskScore": out["riskScore"],
            "repeatedAcross": out["repeatedAcross"]}


async def _write_profile(store: RiskStore, profile_id: str, prev: dict[str, Any],
                         out: dict[str, Any]) -> None:
    """Write a profile's new standing, and carry its score onto its OPEN review items.

    The queue is read highest score first, and the score it shows is the account's now
    (contract W3 section 5). Left at the score the item was opened at, an account that
    went from "high" to "critical" afterwards sorted below accounts that are now lower,
    and past the page size it fell off the queue (finding W2-I7)."""
    await store.put_profile(profile_id, account_id=prev.get("account_id"),
                            state=out["state"], risk_score=out["riskScore"],
                            risk_tier=out["riskTier"], repeated_across=out["repeatedAcross"],
                            risk_tags=out.get("riskTags") or {})
    await store.refresh_review_scores(profile_id, out["riskScore"])


async def _score(engine: Any, store: RiskStore, profile_id: str, prev: dict[str, Any],
                 signals: list, outcomes: list) -> dict[str, Any]:
    """One process_signals call for a profile's stored row, at the current time."""
    payload = {
        "profileId": profile_id, "state": prev.get("state"),
        "signals": signals, "outcomes": outcomes,
    }
    # Tenure is unknown until Onboard's read exists, and unknown is NOT zero. The engine
    # reads an absent/None tenureDays as "unknown" and applies NO young-account discount
    # (it falls back to RISK_TENURE_PRIOR_DAYS); an explicit 0 means a 0-day-old account
    # and DOES discount, roughly halving every velocity-derived score and so doubling the
    # QUEUE_AT threshold in practice. Pass the key only when a real value exists.
    tenure_days = prev.get("tenure_days")
    if tenure_days is not None:
        payload["tenureDays"] = tenure_days
    activity = await store.activity_of(profile_id,
                                       since=datetime.now(UTC) - ACTIVITY_WINDOW)
    return _process_signals(engine, payload, activity)


def _process_signals(engine: Any, payload: dict[str, Any],
                     activity: dict[str, int] | None) -> dict[str, Any]:
    """engine.process_signals with the account's activity (contract W2 section 1).

    A busy honest seller and a one-victim con both make money asks; what separates them
    is how many conversations the asks are spread over, and only this service can count
    those. The contract makes `activity` an optional keyword of process_signals. It is
    passed that way when the loaded engine's signature takes it, and it is also on the
    payload, which costs nothing and is where every other input already is; an engine
    that predates it ignores the key. None (a store that cannot count) is not sent at
    all: the engine then scores as it did before.
    """
    fn = engine.process_signals
    if activity is None:
        return fn(payload)[0]
    payload["activity"] = activity
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        params = {}
    if "activity" in params or any(p.kind is p.VAR_KEYWORD for p in params.values()):
        return fn(payload, activity=activity)[0]
    return fn(payload)[0]


def _engine_error(where: str, detail: str = "engine rejected input") -> None:
    """Every way the engine refuses or fails, in one counter the status route reports."""
    metrics.incr("engineErrors")
    metrics.note("engineErrorsBy", where)
    metrics.mark("lastError", detail)


async def _peek(profile_id: str) -> dict[str, Any]:
    """Where the profile stands NOW, without writing (see _peek_row)."""
    return (await _peek_row(profile_id))[0]


def _own_elevated(tier: Any, risk_tags: Any) -> bool:
    """Is an account "elevated" or above from its OWN behaviour (contract W3)?

    Its tier is elevated or above and at least one CORROBORATING tag of its own still
    weighs in it: not one in mapping.THIRD_PARTY_TAGS (a report about it, a ring around
    its identifier) and not ordinary commerce (mapping.COMMERCE_TAGS). A tier that comes
    only from what others did or said about the account is not: three throwaway
    reporters, or two accounts pasting its UPI id, must not be able to switch off its
    reports or make it a reason to warn somebody else. Nor is one that comes from
    commerce: the engine caps a busy honest seller's asks at "elevated" by design, and
    that must not silence her reports of the fake buyer who scammed her, or put a notice
    in front of the buyers of everyone sharing her shop's UPI id (RV3-RISK-01)."""
    return tier in _AT_RISK_TIERS and any(
        isinstance(weight, (int, float)) and weight > OWN_TAG_MIN_WEIGHT
        for tag, weight in (risk_tags or {}).items()
        if tag not in mapping.NOT_OWN_SUSPECT_TAGS)


def _scam_suspect(tier: Any, risk_tags: Any) -> bool:
    """Is an account suspect at SCAM level from its own behaviour (contract W5 section 1):
    "high" or above with a corroborating tag of its own (_own_elevated), or a tag of
    mapping.SCAM_LEVEL_TAGS still weighing in it - the scam class, a gate reject, a
    reviewer's scam label on its own item?

    The bar for holding an identifier, and for being ring-scored on a ring with no
    holder. _own_elevated is too low a bar there: one rail_switch ("UPI is down, a bank
    transfer is fine") made an established shopkeeper own-elevated, so she lost her own
    UPI id to three fake-officer burners and her buyers were warned (finding W4-I2)."""
    tags = risk_tags or {}
    if any(isinstance(tags.get(tag), (int, float)) and tags[tag] > OWN_TAG_MIN_WEIGHT
           for tag in mapping.SCAM_LEVEL_TAGS):
        return True
    return tier in _HIGH_TIERS and _own_elevated(tier, tags)


async def _peek_tags(profile_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """(where the profile stands NOW, the engine's riskTags for it now), no writing."""
    standing, _, tags = await _peek_scored(profile_id)
    return standing, tags


async def _settled(profile_id: str) -> dict[str, Any]:
    """Where the profile stands NOW, written back only when the tier is no longer the
    stored one - so the queue, the status counts and the next reader agree with the
    answer, and a record that changes nothing costs no write."""
    standing, row = await _peek_row(profile_id)
    if row is not None and standing["riskTier"] != row["risk_tier"]:
        out = await _fold(profile_id, signals=[], outcomes=[], session_id=None)
        standing = {k: out[k] for k in _NO_STANDING}
    return standing


async def _peek_row(profile_id: str) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """(where the profile stands NOW, its stored row), without writing (_peek_scored)."""
    standing, row, _ = await _peek_scored(profile_id)
    return standing, row


async def _peek_scored(profile_id: str,
                       ) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any]]:
    """(where the profile stands NOW, its stored row, its riskTags now), without
    writing: the stored state scored at the current time; 'none', no row and no tags for
    a profile never folded.

    The stored tier is as old as the profile's last fold. Read as it is, a seller who
    tripped four tags in a busy week stayed "critical" for good once the tags stopped,
    and a tier pushed into dost-talk's cache from an ingest answer was whatever it had
    been then (audit OPS-05 / S17).
    """
    store = get_store()
    row = await store.get_profile(profile_id)
    if not row:
        return dict(_NO_STANDING), None, {}
    try:
        out = await _score(load_engine_module(), store, profile_id, row, [], [])
    except Exception:
        logger.exception("risk read %s: engine failed; answering the stored tier", profile_id)
        out = {"error": {}}
    if "error" in out:
        # State the engine will not read cannot be decayed. The stored answer is the
        # last thing known; failing the read would turn the tier into "none" upstream.
        _engine_error("read", "engine could not score a stored profile")
        return ({"riskTier": row["risk_tier"], "riskScore": float(row["risk_score"]),
                 "repeatedAcross": row.get("repeated_across") or []}, row,
                row.get("risk_tags") or {})
    return ({"riskTier": out["riskTier"], "riskScore": float(out["riskScore"]),
             "repeatedAcross": out["repeatedAcross"]}, row, out.get("riskTags") or {})


def _days_since(at: Any) -> float | None:
    """Days from `at` to now, to two places; None when there is no such time."""
    if not isinstance(at, datetime):
        return None
    return round((datetime.now(UTC) - at).total_seconds() / 86400.0, 2)


async def read_tier(profile_id: str) -> dict[str, Any]:
    """GET /risk/profile/{id}: the tier at the current time (decay-on-read).

    Almost always a pure read. It becomes a write in two cases: the tier is no longer the
    stored one (so the queue, the status counts and the next reader see the same thing),
    or a linkage ring this profile belongs to has grown since the profile was last scored
    for it - the accounts that used a hash BEFORE it became a ring are scored here, or on
    their next record, whichever comes first (contract W2 section 2).
    """
    store = get_store()
    metrics.incr("tierReads")
    now = datetime.now(UTC)
    standing, row, tags_now = await _peek_scored(profile_id)
    # The one linkage read of a tier read. It used to be made twice, and each was a
    # count over every account on every key the profile had ever used.
    rings = _ringing(await _linkage_rows(store, profile_id, now))
    stale = row is not None and standing["riskTier"] != row["risk_tier"]
    scam = _scam_suspect(standing["riskTier"], tags_now)
    if stale or any(_pending(r, now) or _released(r, scam) for r in rings):
        standing, answer = await _rescore(profile_id, counter="tierReadsRescored")
    else:
        answer = await _answer(store, profile_id, rings, now)
    return {"profileId": profile_id, **standing, **answer}


async def _rescore(profile_id: str, *, counter: str,
                   ) -> tuple[dict[str, Any], dict[str, Any]]:
    """Bring one profile forward to now and write it: pending rings, then decay.
    Returns (standing, {linkedAccounts, linkedFlagged}).

    `counter` says who asked: a tier read ("tierReadsRescored", a share of tierReads) or
    the daily sweep ("decaySweepRescored"). One counter for both made the first larger
    than the reads it is a share of (finding W2-I10)."""
    engine = load_engine_module()
    store = get_store()
    metrics.incr(counter)
    try:
        # Its own lock class, taken first and only here, so two reads of one profile do
        # not both score the same ring; then link locks, then the profile's (the order
        # ingest uses).
        async with store.transaction(f"rescore:{profile_id}"):
            ring_tags, answer, ring_items = await _linkage(engine, store, profile_id, keys=[],
                                                           version="", seen_at=None)
            out = await _fold(profile_id, signals=[_account_item(d) for d in ring_tags],
                              outcomes=[], session_id=None)
            await _open_ring_items(store, ring_items, out["riskScore"])
    except _EngineRejected:
        _engine_error("read", "engine could not score a stored profile")
        return await _peek(profile_id), await _linkage_answer(store, profile_id)
    return {k: out[k] for k in ("riskTier", "riskScore", "repeatedAcross")}, answer


# -- linkage: accounts joined by an identifier they share (contract W2 section 2) -----


def _ident(ring: dict[str, Any]) -> tuple[str, str, str]:
    return ring["saltVersion"], ring["hashKind"], ring["hash"]


def _count_cap() -> int:
    """How far a ring is counted: one past the size a human is asked about, so "past
    it" can be told from "at it". Nothing reads a larger number: the engine's weight
    stops growing long before, and linkedAccounts is a notice, not a census."""
    return LINKAGE_PUBLIC_ACCOUNTS + 1


async def _linkage_rows(store: RiskStore, profile_id: str, now: datetime) -> list[dict[str, Any]]:
    """The one linkage read of a request (RiskStore.linkage_of)."""
    return await store.linkage_of(profile_id, since=now - LINKAGE_WINDOW, cap=_count_cap(),
                                  limit=LINKAGE_PROFILE_KEYS) or []


def _ringing(rows: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """The rows among `rows` that link their profile to other accounts: used as its own,
    by enough OTHER accounts too, not cleared for this profile by a reviewer, and not
    ignored (mapping.linkage_ignored).

    How MANY accounts share the hash is no longer a reason to stop: a hash past
    LINKAGE_PUBLIC_ACCOUNTS used to un-ring for everyone, so the largest rings were
    exempt and the 51st burner switched linkage off for the other fifty. Size past the
    ceiling now puts the hash in front of a human (_flag_public); only an entry in
    RISK_LINKAGE_IGNORE silences it.
    """
    configured = mapping.parse_linkage_ignore(getattr(settings, "risk_linkage_ignore", None))
    return [r for r in rows or []
            if r["role"] == "own" and r.get("clearedAt") is None
            and r["accounts"] >= LINKAGE_MIN_OTHERS + 1
            and mapping.linkage_ignored(r["hashKind"], r["hash"], configured) is None]


def _held(ring: dict[str, Any]) -> bool:
    """Is this profile HELD on the identifier - put in front of a human instead of being
    scored - as its holder or because nobody on it could be shown to be the holder
    (_judge_ring)? heldAt (migration 011) says so. A row from before 011 is held when it
    has a size on file and no scoring time (009's reading): until wave 4 only a holder
    that was never scored was ever held."""
    if ring.get("heldAt") is not None:
        return True
    return ring.get("scoredAt") is None and (ring.get("scoredAccounts") or 0) > 0


def _ring_scored(ring: dict[str, Any]) -> bool:
    """Is this profile ring-SCORED on the identifier as its row stands: the engine was
    told it is in the ring, and it is not held there now."""
    return ring.get("scoredAt") is not None and not _held(ring)


async def _judge_ring(store: RiskStore, ring: dict[str, Any], now: datetime, *,
                      sender: str, sender_elevated: bool,
                      sender_scam: bool = False) -> dict[str, Any]:
    """Who is who on the identifier `ring` (a row of `sender`'s) formed around:

      members    the accounts using it as their own (RiskStore.ring_members)
      elevated   those "elevated" or above from their OWN behaviour (_own_elevated):
                 the others from their stored standing, `sender` from
                 `sender_elevated` (its standing with the message being folded)
      scam       those suspect at SCAM level from their own behaviour (_scam_suspect),
                 `sender` from `sender_scam`
      holder     the account whose identifier the others joined (_holder_of), or None
                 when none can be shown
    A reviewer's confirmation of the ring is not here: it scores only the account whose
    own item was labelled (_held_without_holder, finding W4R-01).

    Three reads (members, standings, history), the last skipped when no account could
    be the holder at all. Both the scoring decision (_linkage) and linkedFlagged (b)
    (_flagged) read it; the caller caches it per identifier for one request."""
    members = await store.ring_members(_ident(ring), since=now - LINKAGE_WINDOW,
                                       cap=_count_cap())
    ids = [m["profileId"] for m in members]
    elevated, scam = await _suspects_among(store, [p for p in ids if p != sender])
    if sender_elevated:
        elevated.add(sender)
    if sender_scam:
        scam.add(sender)
    # Never a holder: an account suspect at SCAM level for its own behaviour (contract
    # W5 section 1: a scam account must not shield itself, but one pattern tag honest
    # sellers write is no reason to take a seller's id from her, finding W4-I2), nor one
    # the engine has already been told is in a ring on this identifier (scoredAt): from
    # the rows alone a mule whose burners aged out and were replaced looks exactly like
    # a seller whose id was taken - it too is older on the identifier than everyone now
    # on it. What tells them apart is that the mule was scored with its first ring.
    candidates = {m["profileId"] for m in members
                  if m["profileId"] not in scam and m.get("scoredAt") is None}
    holder = None
    if candidates:
        # "Newcomer" and "established" are measured in other PEOPLE, the ring's own
        # accounts left out (RiskStore.service_history): a line to the DOST agent, or to
        # each other, makes no burner older on the service (finding RV3-RISK-02). And
        # only people who were on the service before the identifier was first seen
        # here: two socks a burner wrote to bought it the holder slot of a new seller's
        # public UPI id (finding W4-I1).
        first_sighting = min(m["firstSeen"] for m in members)
        history = await store.service_history(ids, exclude_profiles=ids,
                                               counterparties_before=first_sighting, cap=2)
        holder = _holder_of(members, candidates, history)
    return {"members": members, "elevated": elevated, "scam": scam, "holder": holder}


async def _suspects_among(store: RiskStore, profile_ids: list[str],
                          ) -> tuple[set[str], set[str]]:
    """(which of `profile_ids` are "elevated" or above from their own behaviour, which
    are suspect at scam level, _scam_suspect), by their STORED tier and tags (one read).
    A row written before risk_tags existed (migration 010) is scored with the engine, at
    most FLAG_UNSCORED_MAX of them per call: a migration leftover that every later write
    replaces."""
    if not profile_ids:
        return set(), set()
    rows = await store.standings(profile_ids)
    out: set[str] = set()
    scam: set[str] = set()
    engine, unscored = None, 0
    for pid in profile_ids:
        row = rows.get(pid)
        if not row:
            continue
        tier, tags = row.get("risk_tier"), row.get("risk_tags")
        if tags is None:
            if tier not in _AT_RISK_TIERS or unscored >= FLAG_UNSCORED_MAX:
                continue
            unscored += 1
            engine = engine or load_engine_module()
            try:
                scored = await _score(engine, store, pid, row, [], [])
            except Exception:
                logger.exception("risk linkage: engine failed scoring %s", pid)
                continue
            if "error" in scored:
                continue
            tier, tags = scored["riskTier"], scored.get("riskTags")
        if _own_elevated(tier, tags):
            out.add(pid)
        if _scam_suspect(tier, tags):
            scam.add(pid)
    return out, scam


def _holder_of(members: list[dict[str, Any]], candidates: set[str],
               history: dict[str, dict[str, Any]]) -> str | None:
    """The HOLDER of an identifier: the account whose identifier the others joined, which
    the ring does not score. None when no account can be shown to be one.

    Anyone who has seen a seller's UPI id can paste it into two throwaway accounts as
    their own. Scored like a ring member, she was "elevated" and her buyers were shown a
    linked-accounts notice (finding W2-I2). Only `candidates` can hold (_judge_ring: not
    suspect at scam level for their own behaviour, never scored on this ring), and one
    does only when it was strictly the FIRST on the identifier and has history of its
    own (it has talked to more than one other person who was on the service before the
    identifier was first seen, `history`), and either
      - it used the identifier LINKAGE_HOLDER_LEAD before anyone else did; or
      - every other account on it is a newcomer next to it: younger on this service, or
        with no more than one other person it has talked to.
    Contract W4 section 2: when all the accounts are newcomers, or the earliest has no
    lead and no history, nobody is the holder and the caller holds them all
    (_held_without_holder). Two wave-3 rules broke that and are gone:
      - a lead alone made the first account the holder. A burner that posts a seller's
        public UPI id once, to one sock, and waits eight days was the holder when she
        joined, and she was ring-scored on its say (finding W4R-03). With one other
        person behind it the burner is as much a newcomer as she is.
      - a LATER account established before the identifier was in play, with every
        account a newcomer next to it, was the holder (finding RV3-RISK-03: burners
        that post an established seller's id before she does). Socks are free: a silent
        burner that wrote to three socks forty days earlier took the slot from a new
        seller who had posted her id FIRST, and she was ring-scored and flagged (finding
        W4R-02). The established seller of RV3-RISK-03 is as safe held for want of a
        holder: held, she is not scored, and only a scam label on her OWN item ends
        that (_held_without_holder).
    """
    order = sorted(members, key=lambda m: m["firstSeen"])
    if len(order) < 2:
        return None
    # Strictly first: two accounts that started on the identifier in the same instant
    # are no holder and joiner, and neither may hold the other off.
    if order[0]["firstSeen"] >= order[1]["firstSeen"]:
        return None
    first = order[0]
    pid = first["profileId"]

    def seen(who: str) -> dict[str, Any]:
        return history.get(who) or {}

    def newcomer(other: str) -> bool:
        theirs = seen(other)
        joined, mine = theirs.get("firstSeenAt"), seen(pid).get("firstSeenAt")
        # Never seen talking to anyone outside the ring is no history at all.
        return (joined is None or (theirs.get("conversations") or 0) <= 1
                or (mine is not None and joined > mine))

    if pid not in candidates or (seen(pid).get("conversations") or 0) <= 1:
        return None
    if first["firstSeen"] + LINKAGE_HOLDER_LEAD <= order[1]["firstSeen"]:
        return pid
    if all(newcomer(m["profileId"]) for m in members if m["profileId"] != pid):
        return pid
    return None


async def _is_holder(store: RiskStore, profile_id: str, ring: dict[str, Any],
                     now: datetime, judged: dict[str, Any]) -> bool:
    """Is `profile_id` the HOLDER of the identifier `ring` formed around (_holder_of)? A
    holder is never ring-scored for it; a human is asked instead (_hold). `judged` is
    _judge_ring's answer for the ring."""
    return judged["holder"] == profile_id


async def _held_without_holder(store: RiskStore, profile_id: str, ring: dict[str, Any],
                               now: datetime, judged: dict[str, Any]) -> bool:
    """Is `profile_id`, not the holder, held on the ring instead of scored (contract W5
    section 1: one per-account rule, holder or no holder)?

    An account that is not suspect of its own is never ring-scored, unless a reviewer
    labelled ITS OWN linkage_ring item scam: it gets a linkage_ring item instead. "Suspect
    of its own" is suspect at scam level (_scam_suspect), with a holder or without one -
    the bar that also keeps an account from holding (_judge_ring), so that an account
    barred from holding is exactly an account the ring may score. Such an account shields
    nobody by being held, and the ring adds to a tier it has already earned with its own
    words: without that, a genuine ring of fresh accounts each running an official
    persona and a courier fee was never scored at all and never warned a victim
    (finding W3-I5).

    Until wave 5 every account but the holder was ring-scored on a ring that had one.
    A burner with two sock chats held a new seller's public UPI id, three fresh burners
    joined, and she - asking for an advance, nothing else - was ring-scored and her
    buyers were shown the linked-accounts notice (finding W4-I1).

    Wave 5 first kept "elevated" as the bar on a ring that has a holder. That made the
    holder slot worth taking: a burner whose socks wrote to it half an hour before it
    posted a new seller's id held the id, and one bank-transfer offer ("UPI is down"),
    which a fake buyer can ask for, left her own-elevated and ring-scored, and three
    fake officers flagged her by (b) (finding RW5-01). Whether somebody else holds the
    identifier says nothing about her own behaviour, so it no longer moves her bar. The
    cost: a ring of pattern-only accounts behind a quiet mule waits for a scam label on
    each member's own item, as a ring of quiet newcomers does (finding W4-I4).

    A scam label on ANOTHER account's item ends nobody else's hold. It used to (the
    ring "confirmed" for everyone): the burner whose item sorts first in the queue IS a
    scammer by its own words, so the reviewer who labels it scam is right - and the
    label scored, and flagged, the new seller whose public UPI id that burner had
    posted, although nobody had looked at her (finding W4R-01). The same goes for an
    account that joins after the label. The label lookup is the last of the reads and
    is made only for an account about to be held."""
    if profile_id == judged["holder"]:
        return False
    if _suspect_on(judged, profile_id):
        return False
    return not await store.ring_labelled_scam(
        profile_id, mapping.linkage_conversation(*_ident(ring)))


def _suspect_on(judged: dict[str, Any], profile_id: str) -> bool:
    """Is `profile_id` suspect enough of its own for the ring _judge_ring judged to
    score it without a reviewer naming it (_held_without_holder): at scam level, holder
    or no holder (finding RW5-01)."""
    return profile_id in judged["scam"]


def _pending(ring: dict[str, Any], now: datetime) -> bool:
    """Is there something to do about this ring for its profile?

    Yes when it has grown past the size the profile was last scored (or held) at; and,
    for a profile the ring is scored against, when that scoring was on an earlier UTC
    day: the engine's ring tag fades, and a ring whose accounts are all still inside the
    window is still a ring (the engine takes a re-report once per identifier per day).
    scored_accounts alone was a high-water mark: five accounts that kept using one id
    read "none" after three months, and an account whose ring-mates were replaced by new
    ones was never scored again.

    A held profile asks for a human once per size, not daily - and once more when a
    reviewer first confirms the ring after it was held: if the label was on this
    profile's own item its hold ends there (_held_without_holder), and otherwise its
    item is brought up to date with the confirmation. label_review_item takes the
    identifier's link lock to confirm, so a profile is held either before the
    confirmation (and comes back here) or after it, seeing it.
    """
    if ring["accounts"] > ring["scoredAccounts"]:
        return True
    if _held(ring):
        confirmed, held_at = ring.get("confirmedAt"), ring.get("heldAt")
        return confirmed is not None and (held_at is None or confirmed > held_at)
    scored_at = ring.get("scoredAt")
    return scored_at is None or scored_at.astimezone(UTC).date() < now.date()


def _released(ring: dict[str, Any], scam: bool) -> bool:
    """Is a ring held on its profile due again because the profile has since become
    suspect enough of its own to be scored on it: at scam level (`scam`, _scam_suspect),
    whatever it is held as (_suspect_on, finding RW5-01)?

    Such an account is ring-scored even with no holder (_held_without_holder) and is
    never a holder (_judge_ring), but a hold asks for a human once per size (_pending):
      - the accounts of a ring that shared the identifier first and ran their persona
        and their asks afterwards were held at the start and never looked at again
        until the ring grew, so the slow form of a genuine ring never warned anybody
        (finding W3-I5);
      - a mule that posted the id first and stayed quiet held it, and once its
        accomplices were scored, ran an official persona on its own victim from behind
        the holder's shield, never scored and never flagged (finding W4R-04).
    Any hold, then: as holder, for want of one, or one from before migration 011. The
    bar is the one that would end the hold (_suspect_on): asked again at the lower one,
    an own-elevated holder - the shopkeeper with one rail_switch - was judged again and
    held again, and a trigger put on its item, on every message it wrote."""
    if not _held(ring):
        return False
    return scam


async def _linked(store: RiskStore, profile_id: str, rings: list[dict[str, Any]],
                  now: datetime) -> int:
    """How many OTHER accounts `profile_id` is linked to through `rings`; 0 for none.
    One ring answers from the count already read; several need the distinct union.

    The raw count (contract W3 section 2), rings the profile holds included: what
    decides whether anybody is warned is linkedFlagged (_flagged), not this number.
    """
    if not rings:
        return 0
    if len(rings) == 1:
        return min(rings[0]["accounts"] - 1, LINKAGE_PUBLIC_ACCOUNTS)
    # Capped per ring by the store and once more here: the answer saturates at the same
    # number whether the accounts are on one identifier or spread over several.
    return min(LINKAGE_PUBLIC_ACCOUNTS,
               await store.linked_profiles(profile_id, [_ident(r) for r in rings],
                                           since=now - LINKAGE_WINDOW,
                                           cap=LINKAGE_PUBLIC_ACCOUNTS))


class _Judge:
    """What one request knows about the sender for linkedFlagged and the scoring
    decision, each read at most once and only when asked:

      elevated()  is the sender "elevated" or above from its own behaviour, with the
                  tags of the message being folded (_suspicion_now)
      scam()      is it suspect at scam level, the same way (_scam_suspect)
      asks()      has the sender asked to be paid in THIS conversation (the message
                  itself, or an earlier one on file); False with no conversation
      ring(r)     _judge_ring for one of its rings, cached per identifier
    """

    def __init__(self, store: RiskStore, profile_id: str, now: datetime, *,
                 own: list[dict[str, Any]] | None = None, asks: bool = False,
                 conversation_key: str | None = None) -> None:
        self.store, self.profile_id, self.now = store, profile_id, now
        self._own, self._asks, self._conversation = own, asks, conversation_key
        self._suspicion: tuple[bool, bool] | None = None
        self._asked: bool | None = None
        self._rings: dict[tuple[str, str, str], dict[str, Any]] = {}

    async def _suspected(self) -> tuple[bool, bool]:
        if self._suspicion is None:
            self._suspicion = await _suspicion_now(self.store, self.profile_id,
                                                   self._own or [])
        return self._suspicion

    async def elevated(self) -> bool:
        return (await self._suspected())[0]

    async def scam(self) -> bool:
        return (await self._suspected())[1]

    async def asks(self) -> bool:
        if self._asked is None:
            self._asked = self._asks or (
                self._conversation is not None and await self.store.sender_asked(
                    self._conversation, self.profile_id, since=self.now - LINKAGE_WINDOW))
        return self._asked

    async def ring(self, ring: dict[str, Any]) -> dict[str, Any]:
        ident = _ident(ring)
        if ident not in self._rings:
            self._rings[ident] = await _judge_ring(self.store, ring, self.now,
                                                   sender=self.profile_id,
                                                   sender_elevated=await self.elevated(),
                                                   sender_scam=await self.scam())
        return self._rings[ident]


async def _suspicion_now(store: RiskStore, profile_id: str,
                         signals: list[dict[str, Any]]) -> tuple[bool, bool]:
    """(is `profile_id` "elevated" or above from its own behaviour NOW, is it suspect at
    scam level now, _scam_suspect), the account items of the message being folded
    (`signals`) included. Scored, never written.

    A message's linkage is judged before its sender's fold (the lock order is
    conversation, then link, then profile), so the stored row is one message behind: a
    con who claims to be an army officer and then, in the message that carries the UPI
    id, asks for the courier fee is suspect for exactly that message's tag."""
    row = await store.get_profile(profile_id)
    if not row and not signals:
        return False, False
    try:
        out = await _score(load_engine_module(), store, profile_id, row or {},
                           [dict(s) for s in signals], [])
    except Exception:
        logger.exception("risk linkage %s: engine failed scoring the sender", profile_id)
        out = {"error": {}}
    if "error" in out:
        if not row:
            return False, False
        tier, tags = row.get("risk_tier"), row.get("risk_tags")
    else:
        tier, tags = out["riskTier"], out.get("riskTags")
    return _own_elevated(tier, tags), _scam_suspect(tier, tags)


async def _flagged(store: RiskStore, profile_id: str, rings: list[dict[str, Any]],
                   now: datetime, *, scored: frozenset[tuple[str, str, str]] = frozenset(),
                   held: frozenset[tuple[str, str, str]] = frozenset(),
                   judge: _Judge | None = None) -> bool:
    """linkedFlagged (contract W4 section 2): is the link worth a notice to the person
    this profile is talking to? dost-talk shows the notice only when this is true;
    `linkedAccounts` stays the raw count.

    Never for a ring the profile is not ring-SCORED on (scored by this very request,
    `scored`, or on file and not `held` by it): a holder, and an account held because
    it is not suspect of its own, are what a poisoned identifier looks like from the
    victim's side. On a ring it is scored on, true when (contract W5 section 1)
      (a) a reviewer labelled THIS profile's own linkage_ring item on the identifier
          scam; or
      (b) the profile is "elevated" from its own behaviour (_own_elevated: an ordinary
          ask to be paid is not enough), AND it asked to be paid in this conversation,
          AND at least LINKAGE_FLAG_OTHERS other accounts on the identifier are in the
          ring (scored by it under the per-account rule, _mates_flag), AND at least one
          of those is "elevated" from its own behaviour.
    Two throwaway accounts can never reach (b); a genuine ring of four or more that
    each ask in their own words does (finding W3-I5).

    (a) used to be ring-wide: one scam label on any account's item flagged every
    account the ring scored. A burner with sock-made history held a new seller's UPI id,
    she was ring-scored, and the reviewer's correct label on a fake-officer burner's
    item flagged her on every message that carried her id (finding W4-I1). A label now
    speaks for the account it is about, as it does for holds (finding W4R-01). The label
    lookup is made only for rings a reviewer confirmed at all (confirmedAt), and only
    reviewers make those.

    (b) needs the conversation (`judge`); a tier read has none and answers (a) only. It
    is judged for at most FLAG_RINGS_MAX rings, each costing _judge_ring's reads, and
    only once the cheaper conditions hold. Which rings: those with an other account on
    them that is suspect of its own (RiskStore.suspect_mates, one bounded read), most
    such accounts first. A ring with none can never pass (b), and the most recently
    used rings first let a scammer bury its genuine ring under eight decoy UPI ids,
    each also posted by three throwaway socks (finding W4R-05). A ring with three
    suspect others always passes, so it is judged before any ring that might not.
    """
    mine = [r for r in rings if _ident(r) in scored
            or (_ident(r) not in held and _ring_scored(r))]
    for r in mine:
        if r.get("confirmedAt") is not None and await store.ring_labelled_scam(
                profile_id, mapping.linkage_conversation(*_ident(r))):
            return True
    big = [r for r in mine if r["accounts"] >= LINKAGE_FLAG_OTHERS + 1]
    if (not big or judge is None or not await judge.asks()
            or not await judge.elevated()):
        return False
    suspects = await store.suspect_mates(
        profile_id, [_ident(r) for r in big], since=now - LINKAGE_WINDOW, cap=_count_cap(),
        tiers=_AT_RISK_TIERS, ignore=mapping.NOT_OWN_SUSPECT_TAGS,
        min_weight=OWN_TAG_MIN_WEIGHT)
    # sorted() is stable: equal counts keep linkage_of's order (most recent first).
    big = sorted((r for r in big if suspects.get(_ident(r), 0) > 0),
                 key=lambda r: -suspects[_ident(r)])[:FLAG_RINGS_MAX]
    for r in big:
        if _mates_flag(profile_id, await judge.ring(r)):
            return True
    return False


def _mates_flag(profile_id: str, judged: dict[str, Any]) -> bool:
    """linkedFlagged (b) for `profile_id` from _judge_ring's answer: the OTHER accounts
    the ring scores, cleared ones and the holder left out, are at least
    LINKAGE_FLAG_OTHERS and one of them is suspect for its own behaviour.

    The ring scores an account under the per-account rule (contract W5 section 1): one
    suspect enough of its own (_suspect_on), or one whose row says the ring scores it
    (_ring_scored_member: a scam label on its own item did). Counting every account but
    the holder made three fresh burners, two of them silent, count as a ring against
    the new seller whose id they had posted (finding W4-I1); a confirmed ring no longer
    counts everybody either (finding W4R-01)."""
    holder, elevated = judged["holder"], judged["elevated"]
    counted = [m["profileId"] for m in judged["members"]
               if m["profileId"] not in (profile_id, holder) and m.get("clearedAt") is None
               and (_suspect_on(judged, m["profileId"]) or _ring_scored_member(m))]
    return (len(counted) >= LINKAGE_FLAG_OTHERS
            and any(pid in elevated for pid in counted))


def _ring_scored_member(member: dict[str, Any]) -> bool:
    """Is a ring member (RiskStore.ring_members) ring-scored by its own row: scored, and
    not held since."""
    return member.get("scoredAt") is not None and member.get("heldAt") is None


async def _answer(store: RiskStore, profile_id: str, rings: list[dict[str, Any]],
                  now: datetime, *, scored: frozenset[tuple[str, str, str]] = frozenset(),
                  held: frozenset[tuple[str, str, str]] = frozenset(),
                  judge: _Judge | None = None) -> dict[str, Any]:
    """The linkage half of an ingest answer or tier read: linkedAccounts (raw) and
    linkedFlagged."""
    return {"linkedAccounts": await _linked(store, profile_id, rings, now),
            "linkedFlagged": await _flagged(store, profile_id, rings, now, scored=scored,
                                            held=held, judge=judge)}


async def _linkage_answer(store: RiskStore, profile_id: str, *,
                          record: dict[str, Any] | None = None) -> dict[str, Any]:
    """_answer for a request that does nothing else with linkage. With the `record` the
    answer is for (a duplicate delivery), linkedFlagged (b) is judged in its
    conversation as the first delivery's was."""
    now = datetime.now(UTC)
    judge = None
    if record is not None and mapping.record_kind(record) == mapping.KIND_MESSAGE:
        judge = _Judge(store, profile_id, now, asks=mapping.asks_for_money(record),
                       conversation_key=mapping.conversation_key(record))
    return await _answer(store, profile_id,
                         _ringing(await _linkage_rows(store, profile_id, now)), now,
                         judge=judge)


def _kept_keys(keys: list[dict[str, str]], known: list[dict[str, Any]], sender: str,
               ) -> list[dict[str, str]]:
    """The record's keys that are stored: all of them, or the first
    LINKAGE_MAX_KEYS_PER_RECORD in mapping.order_linkage_keys order. What is dropped is
    counted by kind and logged with the sender: a message that needs the cap is one a
    human may want to look at, not a silent truncation."""
    cap = mapping.LINKAGE_MAX_KEYS_PER_RECORD
    if len(keys) <= cap:
        return keys
    ordered = mapping.order_linkage_keys(keys, {(r["hashKind"], r["hash"]) for r in known})
    kept, dropped = ordered[:cap], ordered[cap:]
    metrics.incr("linkageKeysOverCap", len(dropped))
    metrics.incr("linkageRecordsOverCap")
    for k in dropped:
        metrics.note("linkageKeysDroppedByKind", k["hashKind"])
    ring_kinds = sum(1 for k in dropped if k["hashKind"] in mapping.LINKAGE_RING_KINDS)
    logger.warning("risk linkage %s: message carries %d identifiers; %d not stored "
                   "(%d of them of a kind that can ring)", sender, len(keys), len(dropped),
                   ring_kinds)
    return kept


async def _linkage(engine: Any, store: RiskStore, profile_id: str, *,
                   keys: list[dict[str, str]], version: str, seen_at: datetime | None,
                   counterparty: str | None = None, conversation_key: str | None = None,
                   asks: bool = False, own: list[dict[str, Any]] | None = None,
                   ) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """Record the linkage keys on a message, and score the rings `profile_id` is in.

    Returns the ring tags the engine derived for the profile (tag-shaped, each naming its
    own link conversation), the linkage answer ({linkedAccounts, linkedFlagged}) and the
    linkage_ring review items to open for it. The caller opens those AFTER folding the
    profile (_open_ring_items): an item row is never held while a profile lock is
    waited for, the order every other item is opened in.

    `counterparty`, `conversation_key` and `asks` describe the message the keys came
    from: who it was written to, in which conversation, and whether the sender asks to
    be paid in it (mapping.asks_for_money). They decide when an identifier the gate read
    as only "mentioned" is counted as the sender's own (see _roles), and whether the
    sender asked in this conversation (linkedFlagged (b), _flagged). `own` is the
    account items this message gives the sender: whether it is suspect for its own
    behaviour is judged with them (_suspicion_now).

    A ring is scored for a profile when it is pending (_pending): the first time the
    third account appears, again as more join, since the engine weighs a ring by its
    size, and again on a later day while the ring is live. That covers both directions
    with one rule: the account whose message completes the ring is scored now, and the
    accounts already in it are scored the next time they are seen (their next record, or
    a tier read), with no fan-out write across other accounts' profiles inside this
    ingest. The identifier's holder is not scored at all, and neither is any other
    account on it that is not suspect of its own, until a reviewer labels that
    account's own item scam; a review item is opened for each held account instead
    (_is_holder, _held_without_holder, _hold).

    Under one lock per hash: two accounts posting the same number in the same instant
    would otherwise each count the ring without the other.

    The usual sender - no identifier on the message, none of its own on file in a ring
    that is waiting - costs the one bounded read and nothing else: no lock, no write
    (and a ring-scored profile one read of its ring-mates' standing, for linkedFlagged).
    """
    now = datetime.now(UTC)
    configured = mapping.parse_linkage_ignore(getattr(settings, "risk_linkage_ignore", None))
    known = await _linkage_rows(store, profile_id, now)
    keys = _kept_keys(keys, known, profile_id)
    judge = _Judge(store, profile_id, now, own=own, asks=asks,
                   conversation_key=conversation_key)

    # Whether the sender is suspect of its own is asked only when a ring of its is held
    # (as holder or for want of one, _released): an engine pass the usual sender never
    # pays for.
    suspected = any(_held(r) for r in _ringing(known))
    scam = suspected and await judge.scam()
    waiting = [r for r in _ringing(known)
               if _pending(r, now) or _released(r, scam)]
    plan, promote = await _roles(store, profile_id, keys, known, version=version,
                                 counterparty=counterparty, conversation_key=conversation_key,
                                 asks=asks, configured=configured, now=now)
    if not keys and not waiting and not promote:
        return [], await _answer(store, profile_id, _ringing(known), now, judge=judge), []

    # Decide what to lock BEFORE locking anything, and lock in one sorted pass: every
    # key on this record that can ring (whichever role it ends up with), the mentions
    # being promoted, and the rings already waiting to be scored for this profile.
    lockable = ({(version, k["hashKind"], k["hash"]) for k, joinable, *_ in plan if joinable}
                | set(promote) | {_ident(r) for r in waiting})
    for ident in sorted(lockable):
        await store.lock("conversation:" + mapping.linkage_conversation(*ident))

    # Never later than now: a wrong clock must not hold a row inside the window, or
    # past the purge, for longer than the record itself is real.
    at = min(seen_at or now, now)
    for k, joinable, role, promote_at, why in plan:
        stored = await store.observe_linkage(
            salt_version=version, hash_kind=k["hashKind"], hash=k["hash"],
            profile_id=profile_id, role=role, at=at,
            peer=counterparty if joinable and k["role"] != "own" else None,
            promote_at=promote_at, promoted=why)
        if not joinable:
            continue
        if k["role"] != "own" and stored == "own":
            metrics.note("linkageMentionsCounted", why or "repeated")
        elif stored != "own":
            # Stored all the same (a later rule may want it), never joined; counted by
            # reason so "why did this ring not fire" has an answer.
            metrics.note("linkageKeysNotJoined", "mentioned")
    if promote:
        for _ in range(await store.promote_linkage(profile_id, sorted(promote), why="asked")):
            metrics.note("linkageMentionsCounted", "asked")

    current = await _linkage_rows(store, profile_id, now)
    rings = _ringing(current)
    tags: list[dict[str, Any]] = []
    items: list[dict[str, Any]] = []
    scored: set[tuple[str, str, str]] = set()
    held: set[tuple[str, str, str]] = set()
    for r in sorted(rings, key=_ident):
        # A ring that showed up between the first read and the locks is not locked; it
        # is still pending and is scored the next time this profile is seen.
        if _ident(r) not in lockable or not (_pending(r, now)
                                             or _released(r, scam)):
            continue
        if r["accounts"] > LINKAGE_PUBLIC_ACCOUNTS >= r["scoredAccounts"]:
            await _flag_public(store, r)
        judged = await judge.ring(r)
        if await _is_holder(store, profile_id, r, now, judged):
            items.append(await _hold(store, profile_id, r, now, held_as=HELD_AS_HOLDER))
            held.add(_ident(r))
            continue
        if await _held_without_holder(store, profile_id, r, now, judged):
            held_as = HELD_NO_HOLDER if judged["holder"] is None else HELD_NOT_SUSPECT
            items.append(await _hold(store, profile_id, r, now, held_as=held_as))
            held.add(_ident(r))
            continue
        if mapping.SHARED_LINKAGE not in getattr(engine, "CONSUMED_SIGNALS", ()):
            # An engine that does not read the name would take the event as a turn and
            # derive nothing. Left unscored, the ring is fed to the first engine that does.
            metrics.incr("linkageRingsEngineCannotScore")
            continue
        ring_tags = await _score_ring(engine, store, profile_id, r, now)
        if ring_tags is None:
            continue
        tags.extend(ring_tags)
        scored.add(_ident(r))
        if r["accounts"] > r["scoredAccounts"]:
            # Every account the ring DOES score is put in front of a human too, once per
            # profile and identifier (and again only when the ring grows): a ring is what
            # other accounts did, and a reviewer must be able to clear it (contract W3
            # section 2). A ring re-fed to the engine on a later day is no news.
            items.append(_ring_item(profile_id, r, held=None))
    return tags, await _answer(store, profile_id, rings, now, scored=frozenset(scored),
                               held=frozenset(held), judge=judge), items


def _ring_item(profile_id: str, ring: dict[str, Any], *, held: str | None) -> dict[str, Any]:
    """A linkage_ring review item for `profile_id`, about one identifier: filed under the
    identifier's own conversation key, so it is one per profile and identifier. `held`
    is what it is held as (HELD_AS_HOLDER, HELD_NO_HOLDER, HELD_NOT_SUSPECT), or None:
    scored."""
    return {"profile_id": profile_id,
            "conversation_key": mapping.linkage_conversation(*_ident(ring)),
            "evidence": {"ring": _ring_detail(ring, held=held is not None, held_as=held)}}


async def _open_ring_items(store: RiskStore, items: list[dict[str, Any]],
                           risk_score: float) -> None:
    """Open (or attach to) the linkage_ring items _linkage asked for, at the profile's
    score after its fold."""
    for item in items:
        await _open_item(store, profile_id=item["profile_id"],
                         conversation_key=item["conversation_key"], session_id=None,
                         reason=RING_ITEM_REASON, risk_score=risk_score,
                         evidence=item["evidence"])


async def _roles(store: RiskStore, profile_id: str, keys: list[dict[str, str]],
                 known: list[dict[str, Any]], *, version: str, counterparty: str | None,
                 conversation_key: str | None, asks: bool,
                 configured: frozenset[tuple[str, str]], now: datetime,
                 ) -> tuple[list[tuple[dict[str, str], bool, str, int | None, str | None]],
                            set[tuple[str, str, str]]]:
    """Decide the role each key on a message is stored with.

    Returns (plan, promote). `plan` has one (key, joinable, role, promote_at, why) per
    key: `joinable` is False for a key that never rings (ignored kind or hash); `role` is
    what observe_linkage is given; `promote_at` lets the store promote a mention that
    has reached that many people; `why` is the reason a mention is stored as own.
    `promote` is the identifiers this profile mentioned EARLIER to the person it is now
    asking for money, which become its own with this message.

    The gate's role is a reading of sentence shape, and the sender chooses the sentence:
    a ring that words its payment line as a question ("is x@ybl trusted? send the
    advance there") was invisible, because every such key was dropped from the join. So
    a mentioned identifier counts as the sender's own when the sender
      - asks the same person for money: in the same message, earlier in the
        conversation, or later (`promote`); or
      - gives it to LINKAGE_MENTION_PEERS different people.
    Neither applies to a sender that gives an identifier of the same kind as its own (as
    the gate read it): a seller who writes "x@ybl is not mine, pay only to mine@ybl" is
    talking about somebody else's. And the plain asker - a buyer who asks once whether a
    number is safe, and asks nobody for money - stays out, as before.
    """
    own_kinds = ({k["hashKind"] for k in keys if k["role"] == "own"}
                 | {r["hashKind"] for r in known if r["role"] == "own" and not r["promoted"]})
    plan: list[tuple[dict[str, str], bool, str, int | None, str | None]] = []
    asked_before: bool | None = None
    for k in keys:
        ignored = mapping.linkage_ignored(k["hashKind"], k["hash"], configured)
        if ignored is not None:
            metrics.note("linkageKeysNotJoined", ignored)
            plan.append((k, False, k["role"], None, None))
            continue
        if k["role"] == "own" or k["hashKind"] in own_kinds:
            plan.append((k, True, k["role"], None, None))
            continue
        if not asks and asked_before is None and counterparty and conversation_key:
            asked_before = await store.sender_asked(conversation_key, profile_id,
                                                    since=now - LINKAGE_WINDOW)
        if asks or asked_before:
            plan.append((k, True, "own", None, "asked"))
        else:
            plan.append((k, True, "mentioned", LINKAGE_MENTION_PEERS, None))

    promote: set[tuple[str, str, str]] = set()
    if asks and counterparty:
        for r in known:
            if (r["role"] == "mentioned" and counterparty in r["peers"]
                    and r["hashKind"] not in own_kinds
                    and mapping.linkage_ignored(r["hashKind"], r["hash"], configured) is None):
                promote.add(_ident(r))
    return plan, promote


def _ring_detail(ring: dict[str, Any], *, held: bool | None = None,
                 held_as: str | None = None) -> dict[str, Any]:
    """What a reviewer needs to judge a ring from the queue: which identifier (kind and
    salted hash, never the value), how many accounts, who was there first, whether this
    profile is held instead of scored (`held`; default: as on file, _held) and as what
    (`heldAs`: HELD_AS_HOLDER, the others joined its identifier; HELD_NO_HOLDER, nobody
    on it could be shown to be the holder; HELD_NOT_SUSPECT, the ring has a holder and
    this account is not suspect of its own at scam level; None for a hold from before
    migration 011),
    and whether a reviewer has confirmed the ring."""
    earliest = ring.get("earliestOther")
    held = _held(ring) if held is None else held
    return {
        "conversationKey": mapping.linkage_conversation(*_ident(ring)),
        "saltVersion": ring["saltVersion"], "hashKind": ring["hashKind"], "hash": ring["hash"],
        "accounts": ring["accounts"], "countedUpTo": _count_cap(),
        "firstSeen": _iso(ring["firstSeen"]), "othersFirstSeen": _iso(earliest),
        "firstToUseIt": earliest is None or ring["firstSeen"] <= earliest,
        "held": held, "heldAs": (held_as or ring.get("heldAs")) if held else None,
        "confirmed": ring.get("confirmedAt") is not None, "promoted": ring.get("promoted"),
    }


async def _hold(store: RiskStore, profile_id: str, ring: dict[str, Any],
                now: datetime, *, held_as: str) -> dict[str, Any]:
    """Put `profile_id` in front of a human instead of scoring it for this ring: it is
    the identifier's holder (_is_holder), or not suspect of its own (_held_without_holder).
    Once per size, and once more if a reviewer confirms the ring (_pending). Returns the
    item to open."""
    # The size and the hold (held_at, held_as); scored_at stays what it was, which is
    # what keeps a never-scored profile a holder candidate the next time the ring grows
    # (_judge_ring).
    await store.mark_linkage_scored(salt_version=ring["saltVersion"],
                                    hash_kind=ring["hashKind"], hash=ring["hash"],
                                    profile_id=profile_id, accounts=ring["accounts"], at=now,
                                    held=held_as)
    metrics.incr("linkageRingsHeld")
    metrics.note("linkageRingsHeldAs", held_as)
    return _ring_item(profile_id, ring, held=held_as)


async def _flag_public(store: RiskStore, ring: dict[str, Any]) -> None:
    """A hash has more accounts on it than LINKAGE_PUBLIC_ACCOUNTS: ask a human once
    whether it is an institution's (then ops lists it in RISK_LINKAGE_IGNORE, and the
    entry to add is on the item) or a ring that size. Until someone decides, its members
    are scored like any other ring's.

    ONE item per hash, however many accounts cross the line after it, and none after a
    human has answered: the item is about the hash, so it is filed under the hash's own
    conversation key as its `profileId` too, and is only opened while no item for the
    hash, open or closed, is on file.
    """
    conversation = mapping.linkage_conversation(*_ident(ring))
    if await store.has_review_item(conversation, conversation):
        return
    await _open_item(store, profile_id=conversation, conversation_key=conversation,
                     session_id=None, reason="linkage_public_ceiling", risk_score=0.0,
                     evidence={"ring": {**_ring_detail(ring), "firstSeen": None,
                                        "othersFirstSeen": None, "firstToUseIt": None,
                                        "held": None, "heldAs": None, "promoted": None},
                               "ignoreEntry": f"{ring['hashKind']}:{ring['hash']}"})
    metrics.incr("linkageHashesPastCeiling")


async def _score_ring(engine: Any, store: RiskStore, profile_id: str, ring: dict[str, Any],
                      now: datetime) -> list[dict[str, Any]] | None:
    """Hand one shared_linkage signal to the engine, in the hash's own conversation.
    None when the engine refused it (the ring stays pending)."""
    conversation = mapping.linkage_conversation(*_ident(ring))
    signal = mapping.shared_linkage_signal(ring["hashKind"], ring["hash"], ring["accounts"],
                                           newest_joined=ring.get("newestJoined"))
    out, _ = engine.process_conversation({
        "conversationId": conversation,
        "state": await store.get_conversation_state(conversation),
        "events": [{"ts": now.isoformat(), "senderId": profile_id, "signals": [signal],
                    "milestones": []}],
    })
    if "error" in out:
        # Not the message's fault: the message is folded, the ring stays pending.
        _engine_error("linkage", "engine refused a shared_linkage event")
        logger.error("risk linkage %s: engine refused the ring event: %s", conversation,
                     out["error"].get("message"))
        return None
    await store.put_conversation_state(conversation, out["state"])
    await store.mark_linkage_scored(salt_version=ring["saltVersion"],
                                    hash_kind=ring["hashKind"], hash=ring["hash"],
                                    profile_id=profile_id, accounts=ring["accounts"], at=now)
    metrics.incr("linkageRingsScored")
    # The ring's size rides on the tag: the account layer weighs by it, and the stage
    # machine's tag need not repeat what the signal said.
    return [{"detail": signal["detail"], **d, "conversationId": conversation}
            for d in out["derivedTags"] if d.get("profileId") == profile_id]


def _is_hash_item(item: dict[str, Any]) -> bool:
    """A review item about a linkage hash itself (_flag_public), not about an account."""
    return str(item.get("profile_id") or "").startswith(mapping.LINKAGE_CONVERSATION_PREFIX)


def _ring_records(state: Any) -> dict[str, Any]:
    """The engine's per-identifier ring records in an account state (state["linkage"],
    keyed by the identifier's hash), or {} for a state that has none."""
    linkage = state.get("linkage") if isinstance(state, dict) else None
    return linkage if isinstance(linkage, dict) else {}


def _without_ignored_clears(before: Any, after: Any, hashes: set[str]) -> dict[str, Any] | None:
    """`after` with the ring records the engine left exactly as they were in `before`
    removed, or None when there is none: the fallback for an engine that does not take
    a ring clear as an input.

    The clear is OFFERED to the engine first (_forget_rings: a review_cleared item that
    names the identifier). An engine that reads it marks the record and that is the end
    of it. One that predates the input changes nothing, and a reviewer's "benign" then
    left a seller "elevated" on a ring three throwaway accounts made around her UPI id:
    review_cleared on a conversation deliberately leaves hard evidence alone. The engine
    keeps one record per identifier and recomputes the ring tag's weight from the
    records on every call, so a record that is gone is a ring the account is no longer
    scored for; removing it here is the one place this service edits state the engine
    wrote, and only when the engine was asked and did not answer.
    """
    was, now = _ring_records(before), _ring_records(after)
    ignored = {h for h in hashes if h in now and now[h] == was.get(h)}
    if not ignored:
        return None
    return {**after, "linkage": {k: v for k, v in now.items() if k not in ignored}}


async def _clearable_rings(store: RiskStore, item: dict[str, Any],
                           ) -> list[tuple[str, str, str]]:
    """The identifiers a benign label on `item` takes its profile out of the rings of:
    the one the item is about when it was opened for a ring (whether or not it still
    rings today), else every ring the queue showed on the item - the profile's ringing
    identifiers now. The reviewer judged the item with those rings on it; without this a
    seller whose UPI id three throwaway accounts had pasted stayed "elevated" after
    being cleared, because a ring is hard evidence the engine's review_cleared leaves
    alone."""
    held = mapping.linkage_ident(item.get("conversation_key"))
    if held is not None:
        return [held]
    rings = _ringing(await _linkage_rows(store, item["profile_id"], datetime.now(UTC)))
    return sorted(_ident(r) for r in rings)


async def _forget_rings(profile_id: str, idents: list[tuple[str, str, str]],
                        ) -> dict[str, Any] | None:
    """Take the cleared rings' weight out of the account and write the profile at what
    it scores now. Returns the new standing, or None for a profile with no row.

    The engine is told with a review_cleared item per identifier under conversationId
    "linkage:<hash>" (contract W3 section 2), also naming the hash in its detail as the
    wave 2 engine reads it; an engine that does not act on either is covered by
    _without_ignored_clears."""
    engine = load_engine_module()
    store = get_store()
    at = datetime.now(UTC).isoformat()
    clears = [{"tag": mapping.REVIEW_CLEARED, "name": mapping.REVIEW_CLEARED,
               "conversationId": mapping.linkage_clear_conversation(ident[2]),
               "counterpartyId": None, "createdAt": at,
               "detail": {"hashKind": ident[1], "hash": ident[2]}}
              for ident in idents]
    async with store.transaction(f"profile:{profile_id}"):
        prev = await store.get_profile(profile_id)
        if not prev:
            return None
        # Copied before the engine sees the state: "did the engine change the record"
        # must not depend on whether it builds a new state or edits the one it is given.
        before = {"linkage": copy.deepcopy(_ring_records(prev.get("state")))}
        out = await _score(engine, store, profile_id, prev, clears, [])
        if "error" in out:
            raise _EngineRejected(out["error"])
        state = _without_ignored_clears(before, out["state"], {ident[2] for ident in idents})
        if state is not None:
            metrics.incr("linkageClearsEngineIgnored")
            out = await _score(engine, store, profile_id, {**prev, "state": state}, [], [])
            if "error" in out:
                raise _EngineRejected(out["error"])
        if out["riskTier"] != (prev.get("risk_tier") or "none"):
            metrics.note("tierChanges", f"{prev.get('risk_tier') or 'none'}->{out['riskTier']}")
        await _write_profile(store, profile_id, prev, out)
    return {"riskTier": out["riskTier"], "riskScore": out["riskScore"],
            "repeatedAcross": out["repeatedAcross"]}


# -- review items, reports, labels (contract W2 section 3) ----------------------------


async def _open_item(store: RiskStore, *, profile_id: str, conversation_key: str | None,
                     session_id: str | None, reason: str, risk_score: float,
                     evidence: dict[str, Any]) -> str | None:
    """Open a review item for (profile, conversation), or attach this trigger to the
    open one. Three things do: an account reaching tier "high", every report, and every
    conversation-review flag at REVIEW_FLAG_ITEM_AT or above."""
    item_id = await store.open_review_item(
        profile_id=profile_id, conversation_key=conversation_key, session_id=session_id,
        reason=reason, risk_score=float(risk_score), evidence=evidence)
    metrics.note("reviewItemTriggers", reason.split(":", 1)[0])
    return item_id


def _internal_record(kind: str, record_id: str, *, ts: str, profile_id: str,
                     conversation_key: str, session_id: str | None,
                     counterparty: str | None, detail: dict[str, Any]) -> dict[str, Any]:
    """A record this service writes itself, in the shape of the ones it receives
    (contract section 1, non-message records), so it is stored, deduped, ordered and
    replayed by the same code. `profile_id` is who the fact is ABOUT."""
    return {"kind": kind, "recordId": record_id, "eventId": record_id, "ts": ts,
            "sessionId": session_id or record_id, "srcProfileId": profile_id,
            "counterpartyProfileId": counterparty, "conversationKey": conversation_key,
            "detail": detail, "modelVersion": "dost-review-api", "verdict": "accept",
            "category": "safe", "signals": []}


async def ingest_report(report: dict[str, Any]) -> dict[str, Any]:
    """POST /api/v1/reports: one member reporting the other human in a conversation.

    Returns {"duplicate", "riskTier" (the REPORTED account's), "reviewItemId", "scored"},
    or {"error": {...}} for a report that cannot be one.

    These rules decide whether the report counts against the reported account; it is
    recorded, and a review item is opened or attached to, either way:
      - a reportId seen before is the same report (dost-talk retries);
      - one reporter counts once per reported account, whatever the session (audit
        MISS-20: reports stacked per session took a seller to "high" with two burners);
      - retaliation (contract W3 section 1, finding W2-I3) is not counted: a reporter
        that is "elevated" or above from its OWN behaviour (_own_elevated), or that has
        a corroborating tag of its own in the very conversation it reports. Three
        accounts elevated for an identity claim and an ask used to report their victim
        to "high", and from then on HER reports were the ones not counted. A tier that
        comes only from reports, a ring or ordinary commerce never switches its reports
        off (finding RV3-RISK-01).
    A counted report counts for its reporterWeight (_reporter_weight), which the engine
    scales the report by: three throwaway accounts are worth one established reporter.
    """
    try:
        out = await _ingest_report(report)
    except Exception as exc:
        metrics.incr("reportsFailed")
        metrics.mark("lastError", type(exc).__name__)
        raise
    if "error" in out:
        metrics.incr("reportsRefused")
    elif out["duplicate"]:
        metrics.incr("reportsDuplicate")
    else:
        metrics.incr("reportsIngested")
        metrics.note("reportsScored", "scored" if out["scored"] else "not_scored")
    return out


async def _ingest_report(report: dict[str, Any]) -> dict[str, Any]:
    store = get_store()
    report_id = report["reportId"]
    reporter, reported = report["reporterProfileId"], report["reportedProfileId"]
    key = report["conversationKey"]
    if mapping.reserved_conversation_key(key):
        # The same guard /signals has (ingest_record), before anything is stored: a
        # report filed under a hash's own conversation would be a turn in that ring's
        # state and a record a later report could "replay" it from; one under a ring
        # clearing's key would, once labelled, clear that ring.
        metrics.incr("recordsReservedKeyRefused")
        return {"error": {"message": "conversationKey prefix is reserved", "willRetry": False}}
    reported_at = mapping.parse_ts(report["ts"])
    if reported_at is None:
        return {"error": {"message": "ts is not an ISO-8601 timestamp", "willRetry": False}}
    # The same test a record's counterparty gets: a report is between two people.
    if mapping.counterparty_of({"counterpartyProfileId": reporter,
                                "srcProfileId": reported}) is None \
            or mapping.counterparty_of({"counterpartyProfileId": reported,
                                        "srcProfileId": reporter}) is None:
        return {"error": {"message": "reporter and reported must be two different humans",
                          "willRetry": False}}

    try:
        # The conversation's lock: a report and a message for the same conversation fold
        # one after the other, like two messages.
        async with store.transaction(f"conversation:{key}"):
            why = await _retaliation(store, reporter, key)
            scored = why is None
            weight = await _reporter_weight(store, reporter, reported, key)
            stored = await store.insert_report(
                report_id=report_id, reporter_profile_id=reporter,
                reported_profile_id=reported, conversation_key=key,
                session_id=report.get("sessionId"), reason=report["reason"],
                note=report.get("note"), scored=scored, not_scored_reason=why,
                reported_at=reported_at, reporter_weight=weight)
            if stored["duplicate"]:
                return {"duplicate": True, "riskTier": (await _peek(reported))["riskTier"],
                        "reviewItemId": stored.get("review_item_id"),
                        "scored": bool(stored["scored"])}
            scored, why = bool(stored["scored"]), stored.get("not_scored_reason")
            # On the record, so a replay of the conversation reaches the same weight
            # without asking what the reporter's standing was back then.
            detail = {"reportId": report_id, "reason": report["reason"], "scored": scored,
                      "reporterWeight": weight}
            if why:
                detail["notScoredReason"] = why
            out = await _ingest_record(_internal_record(
                mapping.KIND_USER_REPORT, f"report:{report_id}", ts=report["ts"],
                profile_id=reported, conversation_key=key,
                session_id=report.get("sessionId"), counterparty=reporter, detail=detail))
            if "error" in out:
                raise _EngineRejected(out["error"])    # roll the report back with it
            item_id = await _open_item(
                store, profile_id=reported, conversation_key=key,
                session_id=report.get("sessionId"), reason="report",
                risk_score=out["riskScore"],
                evidence={"lastReport": {"reportId": report_id, "reason": report["reason"]}})
            await store.set_report_item(report_id, item_id)
            return {"duplicate": False, "riskTier": out["riskTier"], "reviewItemId": item_id,
                    "scored": scored}
    except _EngineRejected as rejected:
        _engine_error("report")
        return {"error": rejected.error}


async def _retaliation(store: RiskStore, reporter: str, conversation_key: str) -> str | None:
    """Why a report by `reporter` in `conversation_key` is not counted, or None when it
    is (see ingest_report): "reporter_elevated" or "reporter_tagged_in_conversation"."""
    standing, tags = await _peek_tags(reporter)
    if _own_elevated(standing["riskTier"], tags):
        return "reporter_elevated"
    # Its own corroborating tags in THIS conversation, whatever its tier: an account
    # that made an identity claim with its ask, or was rejected by the gate, reporting
    # the person it worked on is no witness to that chat. Ordinary commerce is not such
    # a tag (mapping.COMMERCE_TAGS): the seller who asked to be paid, or shared her
    # number, is the very person a fake buyer's collect-request script is run on.
    # Nor is a conversation reviewer's flag (mapping.BACKED_ONLY_TAGS): one with no act
    # of the reporter's own beside it is somebody's reading of the chat, and one with
    # such an act is found by that act (finding W4R-06).
    if await store.own_tag_in(conversation_key, reporter,
                              ignore=(*mapping.NOT_OWN_SUSPECT_TAGS,
                                      *mapping.ACCOUNT_DIRECTIVES,
                                      *mapping.BACKED_ONLY_TAGS)):
        return "reporter_tagged_in_conversation"
    return None


def reporter_weight(*, age: timedelta | None, conversations: int, labelled: int,
                    benign: int) -> float:
    """reporterWeight from a reporter's standing (the formula is beside
    REPORTER_WEIGHT_FLOOR above). Rounded to 4 places: it is stored and compared."""
    age_part = 0.0 if age is None else min(1.0, max(0.0, age / REPORTER_AGE_FULL))
    conversation_part = min(1.0, max(0, conversations) / REPORTER_CONVERSATIONS_FULL)
    history = (age_part + conversation_part) / 2
    weight = REPORTER_WEIGHT_FLOOR + (1.0 - REPORTER_WEIGHT_FLOOR) * history
    weight *= 1.0 - max(0, benign) / (max(0, labelled) + 1)
    return round(max(0.0, min(1.0, weight)), 4)


async def _reporter_weight(store: RiskStore, reporter: str, reported: str,
                           conversation_key: str) -> float:
    """What a report by `reporter` about `reported` from `conversation_key` counts for,
    now: its standing with everyone but the account it reports."""
    seen = (await store.service_history([reporter], exclude_profiles=[reported],
                                        exclude_conversation=conversation_key,
                                        cap=REPORTER_CONVERSATIONS_FULL)).get(reporter) or {}
    first = seen.get("firstSeenAt")
    record = await store.reporter_record(reporter)
    return reporter_weight(age=None if first is None else datetime.now(UTC) - first,
                           conversations=seen.get("conversations") or 0,
                           labelled=record["labelled"], benign=record["benign"])


async def review_queue(*, status: str = "open", limit: int = 50) -> list[dict[str, Any]]:
    """GET /api/v1/review-queue: the items, each with what a reviewer needs to decide,
    read at the current time (the tier and tags are the account's NOW, not the ones
    frozen when the item opened).

    Open items come highest CURRENT score first (contract W3 section 5), oldest first
    among equals (_open_page)."""
    store = get_store()
    if status != "open":
        return [await _present(store, item)
                for item in await store.list_review_items(status=status, limit=limit)]
    return [await _present(store, item, standing)
            for item, standing in await _open_page(store, limit)]


async def _open_page(store: RiskStore, limit: int,
                     ) -> list[tuple[dict[str, Any], dict[str, Any] | None]]:
    """The `limit` open items whose accounts score highest NOW, with that standing.

    The store orders by the score last WRITTEN for the account (_write_profile carries it
    onto its open items). A score only rises through a write, so the stored score is an
    upper bound of the current one; but an account that decays is not written until it
    is next read or swept, and cut at `limit` by the stale score, a fading account kept
    a currently higher one off the page (finding RV3-RISK-08). So items are read in
    stored order, a batch at a time, and scored now; reading stops once the page is full
    and the next unread item's stored score - the most it can be worth - cannot beat the
    lowest current score on the page, or after REVIEW_PAGE_SCAN_EXTRA items past the
    page, a bound on the engine reads one GET may cost.
    """
    batch = limit + REVIEW_PAGE_BATCH_EXTRA
    scan_max = limit + REVIEW_PAGE_SCAN_EXTRA
    now: list[tuple[float, str, dict[str, Any], dict[str, Any] | None]] = []
    offset = 0
    while offset < scan_max:
        items = await store.list_review_items(status="open", offset=offset,
                                              limit=min(batch, scan_max - offset))
        for item in items:
            standing = None if _is_hash_item(item) else await _peek(item["profile_id"])
            score = 0.0 if standing is None else float(standing["riskScore"])
            now.append((score, _iso(item["opened_at"]) or "", item, standing))
        offset += len(items)
        if len(items) < batch:
            break
        now.sort(key=lambda entry: (-entry[0], entry[1]))
        if len(now) >= limit and now[limit - 1][0] >= float(items[-1]["risk_score"] or 0.0):
            break
    now.sort(key=lambda entry: (-entry[0], entry[1]))
    return [(item, standing) for _, _, item, standing in now[:limit]]


async def _present(store: RiskStore, item: dict[str, Any],
                   standing: dict[str, Any] | None = None) -> dict[str, Any]:
    """One review item as the queue shows it; `standing` is the account's, when the
    caller has just read it (_open_page)."""
    profile_id, key = item["profile_id"], item["conversation_key"]
    now = datetime.now(UTC)
    if _is_hash_item(item):
        # About an identifier, not an account: there is no tier, and the ring is the
        # one the item was opened for.
        standing, rings = dict(_NO_STANDING), []
        detail = [item["evidence"]["ring"]] if item["evidence"].get("ring") else []
    else:
        standing = standing or await _peek(profile_id)
        rings = _ringing(await _linkage_rows(store, profile_id, now))
        detail = [_ring_detail(r) for r in rings]
        opened_for = item["evidence"].get("ring")
        if opened_for and all(d["conversationKey"] != opened_for.get("conversationKey")
                              for d in detail):
            # The ring this item was opened for is not one today (accounts on it aged
            # out of the window). It is still what the reviewer is asked about, so it
            # is shown as it was when the item last triggered, not dropped.
            detail.append(opened_for)
    tags: list[str] = []
    if key and mapping.linkage_ident(key) is not None:
        # A ring's own conversation holds ring events, not records: the tag is the ring.
        tags = [mapping.WAVE2_DERIVED_TAGS[mapping.SHARED_LINKAGE]] if detail else []
    elif key:
        # What THIS conversation derived for the profile: what the reviewer is judging.
        for row in await store.conversation_events(key, REPLAY_MAX_EVENTS):
            for name in _tag_names(row.get("derived") or [], profile_id):
                if name not in tags:
                    tags.append(name)
    else:
        tags = sorted(item["evidence"].get("riskTags") or {})
    out = {
        "id": item["id"], "status": item["status"], "openedAt": _iso(item["opened_at"]),
        "reason": item["reason"], "triggers": item["triggers"],
        "profileId": profile_id, "conversationKey": key, "sessionId": item["session_id"],
        "riskTier": standing["riskTier"], "riskScore": standing["riskScore"],
        "derivedTags": tags,
        "linkedAccounts": await _linked(store, profile_id, rings, now),
        # Why linkedAccounts is what it is: each ring the account is in, by identifier
        # kind and salted hash, with its size and who used the identifier first. Without
        # it a reviewer saw a score and a count and nothing that explained either.
        "rings": detail,
        "reports": [{"reportId": r["report_id"], "reporterProfileId": r["reporter_profile_id"],
                     "reason": r["reason"], "note": r.get("note"),
                     "ts": _iso(r["reported_at"]), "scored": bool(r["scored"]),
                     "notScoredReason": r.get("not_scored_reason"),
                     "reporterWeight": r.get("reporter_weight")}
                    for r in await store.reports_of_item(item["id"])],
    }
    if item["status"] != "open":
        out.update(_label_fields(item))
    return out


def _label_fields(item: dict[str, Any]) -> dict[str, Any]:
    return {"label": item["label"], "reviewer": item["reviewer"], "note": item["note"],
            "labelledAt": _iso(item["closed_at"])}


def _iso(when: Any) -> str | None:
    return when.isoformat() if isinstance(when, datetime) else None


async def label_review_item(item_id: str, *, label: str, reviewer: str,
                            note: str | None = None) -> dict[str, Any]:
    """POST /api/v1/review-queue/{id}/label: store the reviewer's ground truth, close the
    item, and tell the engine (scam -> review_confirmed, benign -> review_cleared;
    "unsure" is recorded and changes no score).

    Returns the closed item's fields plus the account's tier after the label;
    {"notFound": True} for an unknown id; {"conflict": True, ...} when the item was
    already closed (with `label`, so a retried request can tell it was its own).
    """
    store = get_store()
    item = await store.get_review_item(item_id)
    if item is None:
        return {"notFound": True}
    profile_id = item["profile_id"]
    # An item about a linkage hash (_flag_public) names no account: its label is ground
    # truth about the identifier and is folded into nobody.
    about_account = not _is_hash_item(item)
    # An item without a conversation still needs a key the label can be folded under.
    # So does one opened for a ring: a hash's own conversation holds ring events only.
    key = item["conversation_key"]
    if not key or mapping.reserved_conversation_key(key):
        key = f"review:{item['id']}"
    try:
        async with store.transaction(f"conversation:{key}"):
            closed = await store.close_review_item(item["id"], label=label,
                                                   reviewer=reviewer, note=note)
            if closed is None:
                current = await store.get_review_item(item["id"]) or item
                return {"conflict": True, "id": current["id"], **_label_fields(current)}
            standing = await _peek(profile_id) if about_account else dict(_NO_STANDING)
            ring = mapping.linkage_ident(item["conversation_key"])
            # A scam label on a ring item confirms the ring (linkage_confirmed). It
            # ends the hold of the labelled account only (_held_without_holder) and
            # flags only that account (linkedFlagged (a), contract W5 section 1): the
            # others stay as they were until a reviewer labels THEIR items (findings
            # W4R-01, W4-I1). Each held account is brought forward on its next record
            # or tier read (_pending).
            if label == "scam" and item["reason"] == RING_ITEM_REASON and ring is not None:
                # The identifier's link lock, which every ingest that holds or scores an
                # account on it takes: one that read the ring unconfirmed while this
                # label was still uncommitted held its account with a held_at later
                # than the confirmation, and was never brought forward (finding W4R-07).
                await store.lock("conversation:" + mapping.linkage_conversation(*ring))
                if await store.confirm_linkage(ring, review_item_id=item["id"]):
                    metrics.incr("linkageRingsConfirmed")
            cleared: list[tuple[str, str, str]] = []
            if label == "benign" and about_account:
                # Link locks before the fold below takes the profile's: the order every
                # path keeps (conversation, link, profile).
                cleared = await _clearable_rings(store, item)
                for ident in cleared:
                    await store.lock("conversation:" + mapping.linkage_conversation(*ident))
                metrics.incr("linkageRingsCleared",
                             await store.clear_linkage(profile_id, cleared))
            if label in ("scam", "benign") and about_account:
                detail: dict[str, Any] = {"label": label, "itemId": item["id"]}
                if cleared:
                    detail["clearedRings"] = [
                        {"saltVersion": v, "hashKind": k, "hash": h} for v, k, h in cleared]
                out = await _ingest_record(_internal_record(
                    mapping.KIND_REVIEW_LABEL, f"label:{item['id']}",
                    ts=datetime.now(UTC).isoformat(), profile_id=profile_id,
                    conversation_key=key, session_id=item["session_id"], counterparty=None,
                    detail=detail))
                if "error" in out:
                    raise _EngineRejected(out["error"])    # the item stays open
                standing = out
                if cleared:
                    standing = await _forget_rings(profile_id, cleared) or standing
    except _EngineRejected as rejected:
        _engine_error("label")
        return {"error": rejected.error}
    metrics.note("labels", label)
    return {"id": closed["id"], "status": "closed", "profileId": profile_id,
            "conversationKey": item["conversation_key"], **_label_fields(closed),
            "riskTier": standing["riskTier"], "riskScore": standing["riskScore"]}


async def labels_since(since: datetime | None = None, *, limit: int = 1000,
                       ) -> list[dict[str, Any]]:
    """GET /api/v1/labels: every labelled item since `since`, oldest first - the ground
    truth an evaluation run joins its predictions against."""
    return [{"id": i["id"], "profileId": i["profile_id"],
             "conversationKey": i["conversation_key"], "sessionId": i["session_id"],
             "openedAt": _iso(i["opened_at"]), "reason": i["reason"],
             "triggers": i["triggers"], **_label_fields(i)}
            for i in await get_store().list_labels(since=since, limit=limit)]


# -- retention (contract W2 section 2; audit OPS-19) ----------------------------------


# Purge counts are counted as "purged" + the table's name in the purge result with its
# first letter raised (purgedSignalEvents), and reported on the status route under the
# purge result's own names again (_purge_name).
_PURGED = "purged"


def _purge_name(counter: str) -> str:
    """purgedSignalEvents -> signalEvents: the key purge_expired returns and logs."""
    table = counter[len(_PURGED):]
    return table[:1].lower() + table[1:]


def retention_days() -> int:
    """RISK_RETENTION_DAYS, defaulting to 180 when unset or unreadable."""
    raw = getattr(settings, "risk_retention_days", None)
    try:
        return RETENTION_DAYS_DEFAULT if raw is None else int(raw)
    except (TypeError, ValueError):
        return RETENTION_DAYS_DEFAULT


async def purge_expired() -> dict[str, Any]:
    """Delete raw records, conversation state, linkage rows, reports and closed review
    items older than the retention period. Never an open review item, and never anything
    one is evidence for (RiskStore.purge).

    A retention below one day is refused, not obeyed: 0 in an env file is far more often
    a mistake than a wish to delete everything this service knows on the next run.
    """
    days = retention_days()
    if days < 1:
        metrics.incr("purgeSkippedDisabled")
        logger.warning("risk purge: RISK_RETENTION_DAYS=%s is below 1; nothing purged", days)
        return {"skipped": "RISK_RETENTION_DAYS is below 1", "deleted": {}}
    cutoff = datetime.now(UTC) - timedelta(days=days)
    try:
        deleted = await get_store().purge(cutoff=cutoff, batch=PURGE_BATCH)
    except Exception as exc:
        metrics.incr("purgeFailed")
        metrics.mark("lastError", type(exc).__name__)
        raise
    metrics.incr("purgeRuns")
    metrics.mark("lastPurge")
    for table, n in deleted.items():
        metrics.incr(_PURGED + table[:1].upper() + table[1:], n)
    logger.info("risk purge: cutoff %s deleted %s", cutoff.isoformat(), deleted)
    return {"cutoff": cutoff.isoformat(), "deleted": deleted}


def review_max_age_days() -> int:
    """RISK_REVIEW_MAX_AGE_DAYS, defaulting to 60 when unset or unreadable."""
    raw = getattr(settings, "risk_review_max_age_days", None)
    try:
        return REVIEW_MAX_AGE_DAYS_DEFAULT if raw is None else int(raw)
    except (TypeError, ValueError):
        return REVIEW_MAX_AGE_DAYS_DEFAULT


async def expire_review_items() -> dict[str, Any]:
    """Close every OPEN review item that has taken no trigger for RISK_REVIEW_MAX_AGE_DAYS
    as "unsure", by reviewer "expired" (contract W3 section 5, finding W2-I6; counted
    from the last trigger, finding RV3-RISK-09).

    Every report opens an item, items never closed by themselves, and an open item held
    its evidence back from the purge: an unworked queue made the retention period apply
    to nobody who had ever been reported, a retaliation report's victim included. An
    expired item tells the engine nothing (no review_confirmed, no review_cleared: nobody
    looked) and from then on is a closed item like any other, purged on the normal
    schedule; a later trigger for the same conversation opens a new one.

    Below 1 nothing expires, as a retention below 1 purges nothing.
    """
    days = review_max_age_days()
    if days < 1:
        metrics.incr("reviewExpirySkippedDisabled")
        return {"skipped": "RISK_REVIEW_MAX_AGE_DAYS is below 1", "expired": 0}
    cutoff = datetime.now(UTC) - timedelta(days=days)
    expired = await get_store().expire_review_items(quiet_since=cutoff)
    metrics.incr("reviewItemsExpired", expired)
    if expired:
        logger.warning("risk review queue: %d open item(s) older than %d days expired unworked",
                       expired, days)
    return {"cutoff": cutoff.isoformat(), "expired": expired}


async def decay_sweep(limit: int = DECAY_SWEEP_LIMIT) -> int:
    """Bring forward profiles whose STORED tier is above "none" and that nobody reads.

    A tier read decays the profile it reads; a profile whose owner has gone quiet is
    never read, so its stored tier (what the status route's distribution counts) would
    say "critical" for ever. Returns how many profiles were looked at.
    """
    profiles = await get_store().profiles_above_none(limit)
    for profile_id in profiles:
        try:
            # Always a write, so the profile moves to the back of the least-recently-
            # updated order the next sweep reads from.
            await _rescore(profile_id, counter="decaySweepRescored")
        except Exception:      # one unreadable profile must not stop the sweep
            metrics.incr("decaySweepFailed")
            logger.exception("risk decay sweep: %s failed", profile_id)
    metrics.incr("decaySweepProfiles", len(profiles))
    return len(profiles)


async def maintenance() -> None:
    """The daily job (app/scheduler.py): expire unworked review items, purge, then the
    decay sweep. Expiry first, so the evidence of an item that expires today is not
    held back by it from today's purge. Each survives the others failing."""
    for job in (expire_review_items, purge_expired, decay_sweep):
        try:
            await job()
        except Exception:
            logger.exception("risk maintenance: %s failed", job.__name__)


def status() -> dict[str, Any]:
    """What GET /api/v1/risk/status answers: this process's counters, and whether the
    engine it loaded reads the names the mapper sends.

    The second half is the failure that cannot be seen from traffic: a vendored engine that
    predates the contract accepts every event and silently derives nothing from the new
    names. `publishesContract: false` (or a non-empty `mapperNamesNotConsumed`) says so.
    """
    engine: dict[str, Any] = {"loaded": False}
    try:
        mod = load_engine_module()
    except ImportError as exc:      # what load_engine_module raises for a missing engine
        engine["error"] = str(exc)
    else:
        consumed = getattr(mod, "CONSUMED_SIGNALS", None)
        engine = {
            "loaded": True,
            "file": str(getattr(mod, "__file__", "")),
            "publishesContract": consumed is not None,
        }
        if consumed is not None:
            names = (*mapping.GATE_SIGNALS_CONSUMED, *mapping.SYNTHESISED_SIGNALS)
            engine["mapperNamesNotConsumed"] = sorted(set(names) - set(consumed))
    return {**metrics.snapshot(), "engine": engine,
            "ignoredWithReason": {kind: sorted(names) for kind, names
                                  in mapping.IGNORED_WITH_REASON.items()}}


async def ops_status() -> dict[str, Any]:
    """status() plus the numbers an operator asks for by name (contract W2 section 2):
    ingest counts by kind, dedupe hits, the tier distribution, open review items, engine
    errors and purge counts. The first, second and last two are this process's counters
    under plainer names; the tier distribution and the queue are read from the store, so
    they are the whole deployment's, not one worker's. Counts only, as before."""
    body = status()
    counts, names, last = body["counts"], body["names"], body["last"]
    ops: dict[str, Any] = {
        "ingestByKind": names.get("recordKinds", {}),
        "dedupeHits": counts.get("recordsDuplicate", 0) + counts.get("reportsDuplicate", 0),
        "engineErrors": counts.get("engineErrors", 0),
        "purge": {
            "retentionDays": retention_days(),
            "runs": counts.get("purgeRuns", 0), "failed": counts.get("purgeFailed", 0),
            "lastRunAt": last.get("lastPurgeAt"),
            # Under the names purge_expired returns and logs (signalEvents, ...): a
            # dashboard written against one must match the other (finding W2-I10).
            "deleted": {_purge_name(name): n for name, n in counts.items()
                        if name.startswith(_PURGED) and name != _PURGED},
        },
        "reviewMaxAgeDays": review_max_age_days(),
        "reviewItemsExpired": counts.get("reviewItemsExpired", 0),
        "linkageSaltVersion": mapping.salt_version(
            {}, getattr(settings, "risk_linkage_salt_version", None)),
    }
    try:
        ops.update(await get_store().ops_counts())
        # An unworked queue has to be visible (finding W2-I6): how many items are open
        # (openReviewItems, from the store) and how long the oldest has waited - two
        # ways, since they answer different questions (finding W3-I8). AgeDays counts
        # from the opening: how long a human has left the oldest item unanswered.
        # IdleDays is how long the MOST idle open item has gone without a trigger (from
        # its opening when it never had one): the item nearest expiry, on the clock
        # expire_review_items reads - an item expires unread when it passes
        # reviewMaxAgeDays. It is not the time since any queue activity (finding W4R-09). An item that keeps being triggered can be far
        # older than reviewMaxAgeDays and never expire; read alone, AgeDays made that
        # look like a broken expiry.
        oldest = ops.pop("oldestOpenReviewItemAt", None)
        quiet = ops.pop("oldestOpenReviewItemQuietSince", None)
        ops["oldestOpenReviewItemOpenedAt"] = _iso(oldest)
        ops["oldestOpenReviewItemAgeDays"] = _days_since(oldest)
        ops["oldestOpenReviewItemIdleDays"] = _days_since(quiet)
    except Exception as exc:
        # The status route is what an operator opens when something is wrong; it has to
        # answer when the database is the thing that is wrong.
        logger.exception("risk status: the store could not be counted")
        ops["storeError"] = type(exc).__name__
    return {**body, "ops": ops}

