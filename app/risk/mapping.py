"""Shape adapters between the gate's signal record and the engine's inputs.

The mapping is TOTAL: every signal name and every reject category the gate can put on a
record is either handed to the engine under a name the engine reads, or listed in
IGNORED_WITH_REASON with the reason it is not. tests/test_risk_contract.py holds both
ends to that (the gate's exported contract on one side, the engine's CONSUMED_SIGNALS on
the other), so a name added in either repo cannot fall silently on the floor here.
"""
from __future__ import annotations

import logging
import math
import re
from datetime import UTC, datetime
from typing import Any

from app.risk import ids, metrics

logger = logging.getLogger(__name__)

# Gate categories that are blocked on one message and therefore count as an
# account-level velocity tag on their own (engine.FRAUD_VELOCITY_TAGS).
_CATEGORICAL = {"payment_manipulation", "otp_request", "phishing"}

# The engine reads signal NAMES only - vendor/engine.py builds
# `names = [s.get("name") for s in raw_sigs ...]` and never looks at confidence - so a
# 0.05-confidence money_ask would fire money_ask_no_milestone at exactly the weight of a
# 0.95 one. The gate does not filter either (it only clamps to [0,1]). This mapper is the
# only place on the risk path that still sees confidence, so the floor has to live here.
# 0.5 matches the gate's own "low confidence" band; dost-talk's soft warning path uses a
# stricter 0.8.
_MIN_CONFIDENCE = 0.5

# ...but a floor that DROPS a name also drops the conversation STATE the engine seeds from
# it, and that disables detections on much later, high-confidence messages:
# money_ask seeds moneyAskers (read by fee_escalation, weight 6.0) and identity_claim seeds
# identityClaimants (read by identity_then_money, 3.0). The advance-fee sequence
# fee_escalation exists to catch - soft opening ask, deposit, bigger ask - opens with
# exactly the ask a model scores low. So the names the engine keeps state for clear a noise
# floor only: 0.2, the band the gate itself uses for its contextual downgrades
# (dost-classifier/app/classifier.py worked examples). The deal-stage awareness the gate
# encodes as low confidence is handled properly by the milestone ladder below instead.
_NOISE_FLOOR = 0.2

# The seven stage names the engine recorded before fraud layer wave 1
# (engine._CONV_SIGNAL_STAGES at that time).
_LEGACY_STAGE_SIGNALS = ("channel_shift_request", "identity_claim", "money_ask",
                         "payee_asked_to_act", "payment_claim", "contact_share",
                         "refusal_to_meet")

# Wave 1 adds combination tags whose FIRST half is, again, the soft message: the persona
# before the ask (authority_with_money), "tell nobody" before the ask (secrecy_with_ask),
# the pitch before the link (offplatform_investment), "I sent you Rs 10" before the
# reversal ask (refund_reversal). None of these four fires a tag on its own, so letting
# them through at the noise floor cannot create a tag from one weak signal; it only keeps
# the seed a later, stronger message needs. Names that DO fire alone
# (remote_access_request, payment_method_switch, overpay_or_return_request) stay at 0.5.
_WAVE1_SEED_SIGNALS = ("law_enforcement_persona", "secrecy_request", "investment_pitch",
                       "small_credit_mention")

_STATE_SEEDING = set(_LEGACY_STAGE_SIGNALS) | set(_WAVE1_SEED_SIGNALS)

# Every gate-emitted name the engine reads (contract section 3). Kept as a hand copy for
# the same reason _MILESTONE_STAGES is: a pure mapper should not import the engine. The
# contract test compares it with engine.CONSUMED_SIGNALS once the engine publishes that.
GATE_SIGNALS_CONSUMED = (
    *_LEGACY_STAGE_SIGNALS,
    "law_enforcement_persona", "remote_access_request", "investment_pitch",
    "parcel_customs_vocab", "payment_method_switch", "overpay_or_return_request",
    "small_credit_mention", "secrecy_request", "off_app_pay_request",
    "pre_screenshot_harvest", "urgency", "external_url", "upi_vpa_share",
)

# Names only THIS module may put on an engine event. They are verdicts and chat-server
# facts, not model observations, so a record whose `signals` list carries one is dropped
# (and counted): nothing upstream of the mapper may forge a block mark.
CATEGORICAL_BLOCK = "categorical_block"
WENT_DARK = "went_dark"
HARD_REJECT_PREFIX = "hard_reject_"
SHADOW_SUFFIX = "_shadow"
WAVE1_SYNTHESISED_SIGNALS = (CATEGORICAL_BLOCK, WENT_DARK)

# Wave 2 (contract W2 section 1): facts this service establishes itself. None of them is a
# model's reading of one message, so none may arrive in a record's `signals` list:
#   shared_linkage            a linkage hash this sender used is also used by other accounts
#   user_report               the other person in the conversation reported this profile
#   review_confirmed/_cleared a human reviewer labelled the conversation scam / benign
#   conversation_review_flag  the gate's whole-conversation reviewer flagged the subject
SHARED_LINKAGE = "shared_linkage"
USER_REPORT = "user_report"
REVIEW_CONFIRMED = "review_confirmed"
REVIEW_CLEARED = "review_cleared"
CONVERSATION_REVIEW_FLAG = "conversation_review_flag"
WAVE2_SYNTHESISED_SIGNALS = (SHARED_LINKAGE, USER_REPORT, REVIEW_CONFIRMED, REVIEW_CLEARED,
                             CONVERSATION_REVIEW_FLAG)
SYNTHESISED_SIGNALS = WAVE1_SYNTHESISED_SIGNALS + WAVE2_SYNTHESISED_SIGNALS

# What each wave 2 signal becomes at the account (contract W2 section 1). review_cleared
# derives no tag: it takes scored weight away.
WAVE2_DERIVED_TAGS = {
    SHARED_LINKAGE: "linked_identifier_ring",
    USER_REPORT: "reported_by_counterparty",
    REVIEW_CONFIRMED: "reviewer_confirmed_scam",
    CONVERSATION_REVIEW_FLAG: "conversation_review_scam",
}

# Tags that are what OTHER accounts did or said about an account, not its own behaviour
# (contract W3, design principle): a report, an identifier other accounts also use as
# their own. Such tags may put an account in front of a reviewer, but an account whose
# standing comes only from them keeps its own protections: its reports still count
# (service._ingest_report) and it does not make the accounts on its identifiers
# "flagged" (linkedFlagged). The engine keeps the same list for its own caps
# (engine.THIRD_PARTY_TAGS; tests/test_risk_wave4_fixes.py pins the two together).
#
# The engine publishes the hearsay part of a tag that can be either (a conversation
# reviewer's flag with no act of the account's own in that chat, a went_dark_after_ask
# that only the counterparty's "paid" completed) under a second name, *_unbacked. Read as
# the account's own, one uncorroborated review flag made a busy honest seller "own
# elevated": her reports of the fake buyer were thrown away as retaliation and she could
# no longer hold her own UPI id (finding W4R-06).
THIRD_PARTY_TAGS = ("linked_identifier_ring", "reported_by_counterparty",
                    "counterparty_reported", "conversation_review_scam_unbacked",
                    "went_dark_after_ask_unbacked")
# Tags a record carries that are the account's own only when another tag of its own in
# the same conversation backs them (the engine's rule for the review flag): the stored
# records name them without the split riskTags makes, so a check of "its own tags in
# THIS conversation" (service._retaliation) skips them - a backing tag is found anyway.
BACKED_ONLY_TAGS = ("conversation_review_scam",)

# Ordinary commerce (the engine's FRAUD_COMMERCE_TAGS; tests/test_risk_contract.py pins
# the two lists together): asking to be paid, sharing a number, suggesting WhatsApp, a
# regular paying three times running. Every honest seller does these all day, which is
# why the engine never lets them corroborate a report and caps them at "elevated". They
# are no more "the account's own suspect behaviour" here: counted as such, a seller who
# asked a fake buyer to pay could not report him, and a busy seller elevated by commerce
# alone had every report switched off (finding RV3-RISK-01). What switches an account's
# protections off is a CORROBORATING tag: neither commerce nor THIRD_PARTY_TAGS.
COMMERCE_TAGS = ("money_ask_no_milestone", "contact_share_pre_milestone",
                 "channel_shift_early", "paid_ask_ladder")
NOT_OWN_SUSPECT_TAGS = THIRD_PARTY_TAGS + COMMERCE_TAGS

# The engine's scam class (engine.SCAM_CLASS_TAGS; tests/test_risk_wave5.py pins the two
# together): acts no honest seller writes. A single pattern tag honest sellers DO write
# (rail_switch when the UPI app is down, an identity_claim from a landlord) makes an
# account "own elevated" but not a scam suspect: barred from holding its own identifier
# for it, an established shopkeeper with one bank-transfer offer was ring-scored on her
# own UPI id by three fake-officer burners and her buyers were warned (finding W4-I2).
SCAM_CLASS_TAGS = ("authority_with_money", "remote_access_attempt", "secrecy_with_ask",
                   "hard_reject_other", "categorical_block")
# What makes an account suspect at SCAM level by its tags (service._scam_suspect, contract
# W5 section 1): the scam class, any gate reject the engine scores, and a reviewer's scam
# label on its own item (review_confirmed -> reviewer_confirmed_scam). A tier of "high"
# or above from its own tags does too; that is read from the tier, not from this list.
SCAM_LEVEL_TAGS = SCAM_CLASS_TAGS + ("hard_reject_threat", "hard_reject_malware",
                                     "reviewer_confirmed_scam")

# Record kinds (contract section 1, W2 sections 4 and 5).
#   from dost-talk:  message (the default), mode_change, agent_removed, conversation_review,
#                    agent_output
#   written HERE:    user_report (POST /reports) and review_label (a reviewer's label). They
#                    are stored beside the conversation's other records so that a replay
#                    folds them where their ts puts them, and never accepted from outside.
KIND_MESSAGE = "message"
KIND_CONVERSATION_REVIEW = "conversation_review"
KIND_AGENT_OUTPUT = "agent_output"
KIND_USER_REPORT = "user_report"
KIND_REVIEW_LABEL = "review_label"
INTERNAL_KINDS = (KIND_USER_REPORT, KIND_REVIEW_LABEL)
# Kinds whose srcProfileId is a person ACTING in the chat. Only these count as that
# person's activity, carry their linkage keys, and are what "their next ingest" means.
SENDER_KINDS = (KIND_MESSAGE, "mode_change", "agent_removed")
# Kinds that can become an engine event at all. Anything else is stored and never folded.
FOLDED_KINDS = (*SENDER_KINDS, KIND_CONVERSATION_REVIEW, *INTERNAL_KINDS)
# Stored, never scored, and the reason is part of the contract: what the DOST agent wrote
# is the agent's doing. srcProfileId on such a record is whoever dost-talk filed it under,
# and a reject of the agent's text must not land on a human's account (W2 section 5).
STORED_ONLY_KINDS = (KIND_AGENT_OUTPUT,)
KNOWN_KINDS = (*FOLDED_KINDS, *STORED_ONLY_KINDS)

# The conversation reviewer's verdicts that are a flag; "clean" is in IGNORED_WITH_REASON.
REVIEW_FLAG_VERDICTS = ("scam", "suspicious")
# The confidence from which a review flag is hard evidence (contract W2 section 1), and
# from which it opens a review item (section 3).
REVIEW_HARD_CONFIDENCE = 0.85

# What the gate emits and this service deliberately does not act on. A name is added here
# with its reason, never silently skipped. Keyed by kind because a signal and a category
# could one day share a name and need different answers.
IGNORED_WITH_REASON: dict[str, dict[str, str]] = {
    "signals": {
        "topic_drift": (
            "Conversation drifting off the listing is ordinary chat on its own; the engine "
            "has no rule that reads it yet (contract section 3 does not consume it). Stored "
            "on the record for a later rapport-then-investment rule."),
        "rating_pressure": (
            "Review coercion, not money movement: it belongs to the review/reputation "
            "family, and no fraud rule reads it. Stored on the record."),
        "unscreened_attachment": (
            "Gate bookkeeping (an attachment no detector examined), not an observation "
            "about the sender. Scoring it would penalise sending a voice note."),
        "screened_image": (
            "Gate bookkeeping: the sha256 of an image the gate did screen, so a consumer "
            "can compare it with what it fetched. Says nothing about intent."),
    },
    "categories": {
        "safe": (
            "The category of an accepted message. An accept derives nothing from its "
            "category; a REJECT that claims 'safe' is contradictory and is recorded as "
            "hard_reject_unspecified rather than trusted."),
    },
    # contract/gate_contract.json "reviewVerdicts" (W2 section 6).
    "reviewVerdicts": {
        "clean": (
            "The conversation reviewer found nothing, or failed and said so (degraded). "
            "dost-talk does not forward it; one that arrives anyway is stored and derives "
            "nothing: a clean verdict is not evidence of innocence and removes no mark."),
    },
    # Entity kinds on a signal that are never joined across accounts (W2 section 2).
    "linkageKinds": {
        "domain": (
            "The host of a link. t.me, wa.me, instagram.com, a bank's site and every "
            "shortener are pasted by thousands of unrelated accounts, and the hash is "
            "salted, so a public host cannot be told from a scam one here. The messenger "
            "account behind a link is the `handle` key, which is joined."),
        "url": (
            "Host plus path with the query removed: every YouTube watch link is one key "
            "and a product page is shared by everyone discussing the product. Until the "
            "gate marks which links are public, joining on it would ring honest users."),
        "sha256": (
            "The unsalted hash of image bytes the gate screened (signal screened_image). "
            "It identifies a file for integrity checks, not a person: the same meme or "
            "product photo is sent by anyone. Not a linkage key and not stored as one."),
    },
}

# The entity kinds that DO ring: identifiers a person is paid on or reached at. Three
# accounts collecting on one UPI id or giving out one number is not a coincidence.
LINKAGE_RING_KINDS = ("vpa", "phone", "email", "handle")
# A linkage hash is the first 16 hex characters of a salted sha256 (dost-classifier
# API.md); anything else in the field is not one and is not stored.
_LINKAGE_HASH = re.compile(r"^[0-9a-f]{8,64}$")
_TOKEN = re.compile(r"^[A-Za-z0-9_.-]{1,32}$")
# One message cannot make this service write an unbounded number of rows.
LINKAGE_MAX_KEYS_PER_RECORD = 32
# The sender's own asks to be paid. An identifier the gate read as only "mentioned" is
# counted as the sender's own when the sender asks the same person for money
# (linkage_roles in the service): the role is the gate's reading of sentence shape, and
# "is x@ybl trusted? send the advance there" is a question only in shape.
LINKAGE_ASK_SIGNALS = ("money_ask", "payee_asked_to_act")
# ...at the confidence a gate signal needs to count at all. Not the noise floor those
# two names are let through at to seed the stage machine: a weak "maybe an ask" must not
# turn a buyer's question into ownership.
LINKAGE_ASK_MIN_CONFIDENCE = _MIN_CONFIDENCE

# engine._CONV_MILESTONES: the stage names process_conversation records as milestones.
# The record's context.dealStage vocabulary is this set minus ledger_credit_small.
_MILESTONE_STAGES = {"price_agreed", "meet_scheduled", "ledger_credit",
                     "ledger_credit_small", "handover_confirmed"}

# context.dealStage is an ORDINAL ladder (plan line 106: none | price_agreed |
# meet_scheduled | ledger_credit | handover_confirmed). ledger_credit_small is not on the
# wire and is deliberately not on this tuple.
_MILESTONE_LADDER = ("price_agreed", "meet_scheduled", "ledger_credit", "handover_confirmed")

# A category becomes part of a signal name, so it has to look like one.
_CATEGORY_TOKEN = re.compile(r"^[a-z][a-z0-9_]{0,39}$")


def _keeps(name: str, confidence: float) -> bool:
    return confidence >= (_NOISE_FLOOR if name in _STATE_SEEDING else _MIN_CONFIDENCE)


def is_reserved(name: str) -> bool:
    """A name the mapper synthesises (or tells the engine to ignore by its suffix)."""
    return (name in SYNTHESISED_SIGNALS or name.startswith(HARD_REJECT_PREFIX)
            or name.endswith(SHADOW_SUFFIX))


def is_known_signal(name: str) -> bool:
    return name in GATE_SIGNALS_CONSUMED or name in IGNORED_WITH_REASON["signals"]


# -- who and what a record is about (contract section 1) -----------------------------


def record_kind(record: dict[str, Any]) -> str:
    """Absent means "message": every record from before `kind` existed is one."""
    kind = record.get("kind")
    return kind if isinstance(kind, str) and kind else "message"


def record_ref(record: dict[str, Any]) -> str:
    """What a log line calls this record: its server id, else the client's event id."""
    return str(record.get("recordId") or record.get("eventId"))


def dedupe_key(record: dict[str, Any]) -> tuple[Any, ...]:
    """What makes two deliveries the same record (contract section 2): the server's
    recordId when there is one, else the legacy (sessionId, eventId) pair.

    The same rule the store's unique indexes apply (migration 006). A replay uses it to
    find the record being ingested among the rows it re-reads.
    """
    if record.get("recordId"):
        return ("record", record["recordId"])
    return ("legacy", record.get("sessionId"), record.get("eventId"))


def conversation_key(record: dict[str, Any]) -> str:
    """The stage machine's key: the server-built conversationKey, else the sessionId.

    A sessionId is minted by the client, so state keyed on it restarts whenever the sender
    opens a new session with the same person. dost-talk now sends a key that is stable for
    the pair; the sessionId is the fallback only for a sender that does not send one yet.
    """
    key = record.get("conversationKey")
    return key if isinstance(key, str) and key else record["sessionId"]


def counterparty_of(record: dict[str, Any]) -> str | None:
    """The HUMAN on the other side, or None. Never dstProfileId.

    dstProfileId is a routing field: on every gated message in production it names the AI
    agent, so every victim collapsed into one id and the engine's distinct-counterparties
    rule could not fire. Only counterpartyProfileId - read by dost-talk from the session's
    own membership - is believed, and even that is refused when it names an agent, a
    company or the sender: none of those is a person this sender could have defrauded.
    """
    cp = record.get("counterpartyProfileId")
    if not isinstance(cp, str) or not cp:
        return None
    if (ids.is_wire_id(cp) and not cp.startswith("hum.")) or cp == record.get("srcProfileId"):
        return None
    return cp


def gate_mode(record: dict[str, Any]) -> str | None:
    """dost-talk's gateMode, else the gate's own `mode` (the same value, one hop earlier)."""
    mode = record.get("gateMode") or record.get("mode")
    return mode if isinstance(mode, str) else None


def is_unenforced(record: dict[str, Any]) -> bool:
    """True when a reject on this record was the gate's opinion, not a block.

    In shadow mode the message was delivered. A model that is explicitly not trusted to
    block must not block through the back door either: folded as real marks, its rejects
    raised tiers, stripped PAY actions and tightened rate limits. `enforced: false` is the
    gate saying the same thing directly, and "off" cannot have blocked anything.
    """
    return gate_mode(record) in ("shadow", "off") or record.get("enforced") is False


def parse_ts(value: Any) -> datetime | None:
    """ISO-8601 -> aware UTC datetime, or None. Never raises: ts is another service's data."""
    if not isinstance(value, str) or not value:
        return None
    try:
        when = datetime.fromisoformat(value.strip())    # 3.11+ reads the gate's "Z" form
        return when.replace(tzinfo=UTC) if when.tzinfo is None else when.astimezone(UTC)
    except (ValueError, OverflowError):
        # OverflowError: an offset stamp at the edge of the year range parses, and then
        # has no UTC equivalent ("0001-01-01T00:00:00+05:30" is before year 1 in UTC).
        return None


# -- record -> engine event ----------------------------------------------------------


def reject_signal(record: dict[str, Any]) -> str | None:
    """The one signal a reject verdict becomes, or None (contract section 2).

    Before wave 1 only three categories left a mark, so a sender rejected a dozen times for
    threats, remote-access lures or injection stayed at tier 'none' and probing was free.
    Every reject category now maps to a name; the engine decides what each one weighs.

    Pure (no counters): the same stored record is mapped again whenever its conversation is
    replayed, and must be counted once.
    """
    if record.get("verdict") != "reject":
        return None
    if record.get("tier") == "fallback":
        # The gate could not look (image fetch failed, oversize, an error) and refused to
        # be safe. That is evidence about the gate's reach, not about the sender.
        return None
    category = record.get("category")
    if category in _CATEGORICAL:
        name = CATEGORICAL_BLOCK
    else:
        usable = (isinstance(category, str) and _CATEGORY_TOKEN.match(category)
                  and category not in IGNORED_WITH_REASON["categories"])
        name = f"{HARD_REJECT_PREFIX}{category if usable else 'unspecified'}"
    # A shadow reject keeps its name and gains the suffix: it stays on the event (and in
    # the stored record) so "what would have been blocked" is answerable, and the engine
    # ignores every name that ends in it.
    return name + SHADOW_SUFFIX if is_unenforced(record) else name


def _went_dark(record: dict[str, Any], kind: str) -> bool:
    """Did the sender just take the conversation out of DOST's sight?

    Flipping a chat to INCOGNITO, or removing the invited agent, right after an ask is how a
    con moves the payment step somewhere unscreened. On its own it is an ordinary privacy
    choice, which is why this is only a signal: the engine pairs it with a preceding ask.
    """
    if kind == "agent_removed":
        return True
    if kind == "mode_change":
        detail = record.get("detail")
        return isinstance(detail, dict) and detail.get("to") == "INCOGNITO"
    return False


def _went_dark_detail(record: dict[str, Any], kind: str) -> dict[str, Any]:
    """Which way the sender went dark. The engine reads a went_dark with no detail as a
    switch to INCOGNITO, which since wave 3 needs a second fact after a single ask; an
    agent removal keeps the one-ask rule, so dropping the kind here silently lost it."""
    if kind == "agent_removed":
        detail = record.get("detail")
        agent_id = detail.get("agentId") if isinstance(detail, dict) else None
        out: dict[str, Any] = {"kind": "agent_removed"}
        if isinstance(agent_id, str) and agent_id:
            out["agentId"] = agent_id
        return out
    return {"kind": "mode_change", "to": "INCOGNITO"}


def to_conversation_event(record: dict[str, Any], *, observe: bool = True,
                          ) -> dict[str, Any] | None:
    """One record -> one engine event, or None when there is nothing for the engine.

    None is returned for a non-message record that maps to no signal (a mode change that
    is not "went dark", a report that is recorded but not scored, an "unsure" label), for
    a kind this service does not know, and ALWAYS for kind agent_output: such a record is
    kept on file, but the engine counts every event as a turn and scores its sender, and
    neither a settings change nor the agent's own text is a turn by a person.

    `observe=False` maps without logging or counting, for a replay: those records were
    logged and counted when they were first ingested.
    """
    kind = record_kind(record)
    ref = record_ref(record)
    if kind not in FOLDED_KINDS:
        # Decided by kind before anything on the record is read: an agent_output record
        # carries the gate's signals and verdict about the AGENT's text, and an unknown
        # kind's srcProfileId means whatever its writer decided it means.
        return None
    if kind == KIND_CONVERSATION_REVIEW:
        return _synthetic_event(record, review_flag_signal(record))
    if kind == KIND_USER_REPORT:
        return _synthetic_event(record, _report_signal(record))
    if kind == KIND_REVIEW_LABEL:
        return _synthetic_event(record, _label_signal(record))
    # A name that is not a string is no signal, as in the engine. The route has always
    # typed it, but a replay re-reads rows however they came to be stored, and one null
    # name must not make its whole conversation unreadable.
    raw_signals = record.get("signals")
    named = [s for s in (raw_signals if isinstance(raw_signals, list) else [])
             if isinstance(s, dict) and isinstance(s.get("name"), str)]
    signals: list[dict[str, Any]] = []
    dropped: list[str] = []
    for s in named:
        name, confidence = s["name"], float(s.get("confidence", 0.0))
        if is_reserved(name):
            if observe:
                metrics.note("signalsReservedDropped", name)
                logger.warning("risk mapping %s: signal %r is a name only the mapper may "
                               "emit; dropped", ref, name)
            continue
        if observe and not is_known_signal(name):
            # Passed through all the same (the engine ignores names it does not read), but
            # counted: a name neither consumed nor explicitly ignored means the gate and
            # this service have drifted apart.
            metrics.note("signalsUnmapped", name)
        if _keeps(name, confidence):
            signals.append({"name": name, "confidence": confidence})
        else:
            dropped.append(name)
    # The floor is the only place a named signal disappears from the risk path, so the
    # names it drops have to be recoverable from production logs: without this, "why did
    # this scam not fire?" is unanswerable, and a gate-side contract break (a renamed or
    # dropped confidence field in a DES bump) looks identical to a quiet conversation.
    if dropped and observe:
        metrics.incr("signalsBelowFloor", len(dropped))
        logger.info("risk mapping %s: dropped low-confidence signals %s", ref, dropped)

    verdict_signal = reject_signal(record)
    if verdict_signal:
        signals.append({"name": verdict_signal, "confidence": 1.0})
        if observe:
            metrics.note("rejectSignals", verdict_signal)
    elif observe and record.get("verdict") == "reject":
        metrics.incr("rejectsFallbackIgnored")
    if _went_dark(record, kind):
        signals.append({"name": WENT_DARK, "confidence": 1.0,
                        "detail": _went_dark_detail(record, kind)})

    if kind != "message" and not signals:
        return None

    ctx = record.get("context")
    if not isinstance(ctx, dict):
        ctx = {}
    # dost-talk sends dealStage="none" until a milestone source exists (plan, ruled out);
    # this maps it the moment it does. "none"/unknown still yields [].
    stage = ctx.get("dealStage")
    milestones: list[str] = []
    if stage in _MILESTONE_STAGES:
        # The ladder is ordinal: any rung past price_agreed means the price WAS agreed.
        # Without the implied rung, engine.stage_ts("price_agreed") stays None at every
        # later stage and contact_share_pre_milestone (1.0) fires on a perfectly normal
        # post-price number exchange - the false positive decision D4 rules out.
        # ledger_credit / ledger_credit_small are never synthesised: fee_escalation and
        # jumped_deposit read their RECORDED ts, so inventing one invents a credit time.
        if stage in _MILESTONE_LADDER and stage != "price_agreed":
            milestones.append("price_agreed")
        milestones.append(stage)
    ev: dict[str, Any] = {
        "ts": record["ts"],
        "senderId": record["srcProfileId"],
        "signals": signals,
        "milestones": milestones,
    }
    if record.get("textHash"):
        ev["textHash"] = record["textHash"]
    if isinstance(ctx.get("turnIndex"), int):
        ev["turnIndex"] = ctx["turnIndex"]
    return ev


# -- records that carry one fact, not a message (contract W2 sections 3 and 4) --------


def _number(value: Any) -> float | None:
    """A finite number, or None. bool is not a number here: True is not confidence 1."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _synthetic_event(record: dict[str, Any], signal: dict[str, Any] | None,
                     ) -> dict[str, Any] | None:
    """The engine event for a record that is ONE fact about its srcProfileId. Nothing
    else on such a record is read: no gate signals, no verdict, no milestones."""
    if signal is None:
        return None
    return {"ts": record["ts"], "senderId": record["srcProfileId"], "signals": [signal],
            "milestones": []}


def review_flag_signal(record: dict[str, Any]) -> dict[str, Any] | None:
    """kind conversation_review -> the conversation_review_flag signal, or None.

    The gate's reviewer read the whole conversation and dost-talk forwards its answer
    about srcProfileId, the subject (W2 section 4). The confidence is on the record twice
    (detail.confidence and the flag in `signals`); when both are there the LOWER one is
    used, so neither field alone can raise the mark. The engine decides what a confidence
    is worth and ignores one below 0.7; this only refuses what is not a flag at all.
    """
    if record_kind(record) != KIND_CONVERSATION_REVIEW:
        return None
    detail = record.get("detail")
    if not isinstance(detail, dict) or detail.get("verdict") not in REVIEW_FLAG_VERDICTS:
        return None
    seen = [_number(detail.get("confidence"))]
    raw = record.get("signals")
    for s in raw if isinstance(raw, list) else []:
        if isinstance(s, dict) and s.get("name") == CONVERSATION_REVIEW_FLAG:
            seen.append(_number(s.get("confidence")))
    known = [c for c in seen if c is not None]
    if not known:
        return None
    out = {"verdict": detail["verdict"]}
    if isinstance(detail.get("playbook"), str) and detail["playbook"]:
        out["playbook"] = detail["playbook"][:64]
    return {"name": CONVERSATION_REVIEW_FLAG, "confidence": max(0.0, min(1.0, min(known))),
            "detail": out}


def _report_signal(record: dict[str, Any]) -> dict[str, Any] | None:
    """kind user_report (written by service.ingest_report) -> user_report, or None.

    Whether a report counts was decided when it arrived, against the reporter's standing
    and earlier reports at that moment, and is stored on the record as detail.scored. A
    replay must reach the same answer from the record alone, so nothing is re-decided here.
    """
    detail = record.get("detail")
    if not isinstance(detail, dict) or detail.get("scored") is not True:
        return None
    out: dict[str, Any] = {}
    reporter = counterparty_of(record)
    if reporter:
        out["reporter"] = reporter
    if isinstance(detail.get("reason"), str):
        out["reason"] = detail["reason"]
    weight = reporter_weight_of(detail)
    if weight is not None:
        out["reporterWeight"] = weight
    return {"name": USER_REPORT, "confidence": 1.0, "detail": out}


def reporter_weight_of(detail: Any) -> float | None:
    """detail.reporterWeight (contract W3 section 1) as a number in 0..1, or None when it
    is absent or not a number: a report filed before the weight existed counts in full,
    which is what the engine does with no weight."""
    weight = _number(detail.get("reporterWeight")) if isinstance(detail, dict) else None
    return None if weight is None else max(0.0, min(1.0, weight))


def _label_signal(record: dict[str, Any]) -> dict[str, Any] | None:
    """kind review_label -> review_confirmed (scam) / review_cleared (benign); "unsure"
    is ground truth for evaluation and says nothing to the engine."""
    detail = record.get("detail")
    label = detail.get("label") if isinstance(detail, dict) else None
    name = {"scam": REVIEW_CONFIRMED, "benign": REVIEW_CLEARED}.get(label)
    return {"name": name, "confidence": 1.0, "detail": {"label": label}} if name else None


# Signals whose effect is on the ACCOUNT's stored weight and that derive no tag
# (contract W2 section 1: review_cleared, derived tag "none"). The stage machine only
# emits tags, so such a signal is also handed to process_signals directly.
ACCOUNT_DIRECTIVES = (REVIEW_CLEARED,)


def account_directives(event: dict[str, Any] | None, *, conversation_id: str,
                       ) -> list[dict[str, Any]]:
    """The account-level items an event's directive signals become, for its sender.

    Shaped like a derived tag ({tag, profileId, ts}) so the rest of the ingest treats it
    as one: recorded on the record that caused it, folded once, never twice on a replay.
    """
    out = []
    for s in (event or {}).get("signals", []):
        if s.get("name") in ACCOUNT_DIRECTIVES:
            out.append({"tag": s["name"], "name": s["name"], "profileId": event["senderId"],
                        "ts": event["ts"], "conversationId": conversation_id,
                        "detail": s.get("detail") or {}})
    return out


# -- linkage keys (contract W2 section 2) ---------------------------------------------


def linkage_keys(record: dict[str, Any]) -> list[dict[str, str]]:
    """The linkage hashes on a message record: [{hashKind, hash, role}], one per key.

    They are the `entities` of the gate's signals: salted hashes of the phone numbers, UPI
    ids, emails, links and messenger handles in the sender's text, never the raw value.
    `role` is the gate's reading of the sentence: "mentioned" when the sender only asked
    about the identifier or reported what someone else said ("is x@ybl genuine?"), else
    "own". A key seen both ways in one record is "own".

    Only a MESSAGE has a sender who wrote those identifiers. In particular an agent_output
    record's entities are in the agent's text and are never attributed to anyone.
    """
    if record_kind(record) != KIND_MESSAGE:
        return []
    roles: dict[tuple[str, str], str] = {}
    raw = record.get("signals")
    for s in raw if isinstance(raw, list) else []:
        entities = s.get("entities") if isinstance(s, dict) else None
        for e in entities if isinstance(entities, list) else []:
            if not isinstance(e, dict):
                continue
            kind, value = e.get("kind"), e.get("hash")
            if not (isinstance(kind, str) and _TOKEN.match(kind) and isinstance(value, str)
                    and _LINKAGE_HASH.match(value)) or kind == "sha256":
                continue
            key = (kind, value)
            if e.get("role") == "mentioned" and roles.get(key) != "own":
                roles[key] = "mentioned"
            else:
                roles[key] = "own"
    return [{"hashKind": kind, "hash": value, "role": role}
            for (kind, value), role in sorted(roles.items())]


def order_linkage_keys(keys: list[dict[str, str]], on_file: Any = ()) -> list[dict[str, str]]:
    """`keys` in the order they are kept when a message carries more than the cap.

    The kinds that can ring come first, in LINKAGE_RING_KINDS order (what a person is
    paid on before where they are reached), and among those the ones this sender already
    has on file. Sorted by (kind, hash) alone, sixteen pasted links were 32 `domain` and
    `url` keys, which sort before `vpa`, and the one identifier that mattered was the key
    the cap dropped: padding a message switched linkage off for it.
    """
    known = set(on_file)

    def rank(key: dict[str, str]) -> tuple[int, bool, str, str]:
        kind, value = key["hashKind"], key["hash"]
        order = (LINKAGE_RING_KINDS.index(kind) if kind in LINKAGE_RING_KINDS
                 else len(LINKAGE_RING_KINDS))
        return (order, (kind, value) not in known, kind, value)

    return sorted(keys, key=rank)


def asks_for_money(record: Any) -> bool:
    """Does this message carry its sender's own ask to be paid (LINKAGE_ASK_SIGNALS at
    LINKAGE_ASK_MIN_CONFIDENCE)? Read off the stored record, so the Postgres store can ask
    the same question in SQL (PostgresRiskStore.sender_asked)."""
    if not isinstance(record, dict) or record_kind(record) != KIND_MESSAGE:
        return False
    raw = record.get("signals")
    for s in raw if isinstance(raw, list) else []:
        if not isinstance(s, dict) or s.get("name") not in LINKAGE_ASK_SIGNALS:
            continue
        confidence = _number(s.get("confidence"))
        if confidence is not None and confidence >= LINKAGE_ASK_MIN_CONFIDENCE:
            return True
    return False


def salt_version(record: dict[str, Any], default: Any) -> str:
    """Which salt made this record's hashes: its own saltVersion when the gate (or
    dost-talk) sends one, else the configured version. Hashes made with different salts
    are different strings for the same identifier, so rows are only ever joined inside
    one version; without the column a rotation would silently split every ring."""
    for value in (record.get("saltVersion"), default):
        if isinstance(value, int) and not isinstance(value, bool):
            value = str(value)
        if isinstance(value, str) and _TOKEN.match(value):
            return value
    return "1"


def parse_linkage_ignore(value: Any) -> frozenset[tuple[str, str]]:
    """RISK_LINKAGE_IGNORE ("kind:hash,kind:hash") -> {(kind, hash)}. Malformed entries
    are dropped: a typo in an ignore list must not take the service down."""
    out = set()
    for item in value.split(",") if isinstance(value, str) else []:
        kind, _, key = item.strip().partition(":")
        if _TOKEN.match(kind) and _LINKAGE_HASH.match(key):
            out.add((kind, key))
    return frozenset(out)


def linkage_ignored(kind: str, value: str, configured: frozenset[tuple[str, str]],
                    ) -> str | None:
    """Why this key never rings, or None when it may.

    Sharing an identifier is only evidence when the identifier is somebody's own. Three
    ways it is not: the kind is public by nature (IGNORED_WITH_REASON["linkageKinds"]),
    the kind is one this service has no rule for (a new gate kind is a decision, not a
    default), or ops listed the hash as shared by design (the marketplace's own collect
    handle, a courier's support number).
    """
    if kind in IGNORED_WITH_REASON["linkageKinds"]:
        return f"kind:{kind}"
    if kind not in LINKAGE_RING_KINDS:
        return "kind:unknown"
    if (kind, value) in configured:
        return "configured"
    return None


def shared_linkage_signal(kind: str, value: str, accounts: int,
                          newest_joined: Any = None) -> dict[str, Any]:
    """The contract's signal (W2 section 2). `accounts` counts this sender too.

    `newest_joined` (detail.newestJoinedAt, ISO-8601) is when the newest account on the
    identifier first used it. The engine refreshes a ring only when its SIZE grows, so a
    mule whose aged-out burners were replaced by two new ones, a ring of 3 again, faded
    to nothing while the new burners were elevated (finding RV3-RISK-06). A newer join
    is the growth that says so; until the engine reads it (contract change request), it
    is an unread detail field."""
    detail: dict[str, Any] = {"hashKind": kind, "hash": value, "accounts": accounts}
    if isinstance(newest_joined, datetime):
        detail["newestJoinedAt"] = newest_joined.astimezone(UTC).isoformat()
    return {"name": SHARED_LINKAGE, "confidence": 1.0, "detail": detail}


LINKAGE_CONVERSATION_PREFIX = "link:"
# The conversationId a reviewer's clearing of one identifier's ring reaches the engine
# under (contract W3 section 2): "linkage:<hash>". Not a key anything is filed under.
LINKAGE_CLEAR_PREFIX = "linkage:"


# Conversation keys that only this service may file anything under: a ring's own
# conversation, and the key a reviewer's clearing of a ring reaches the engine under. A
# record or report filed under "linkage:<hash>" from outside would be read by the engine
# as that ring being cleared once a reviewer labelled its item (finding RV3-RISK-12).
RESERVED_CONVERSATION_PREFIXES = (LINKAGE_CONVERSATION_PREFIX, LINKAGE_CLEAR_PREFIX)


def reserved_conversation_key(conversation_key: Any) -> bool:
    """Is `conversation_key` in a key space only this service files under?"""
    return (isinstance(conversation_key, str)
            and conversation_key.startswith(RESERVED_CONVERSATION_PREFIXES))


def linkage_clear_conversation(value: str) -> str:
    """The conversationId of a review_cleared item that takes one identifier's ring out
    of an account (contract W3 section 2)."""
    return f"{LINKAGE_CLEAR_PREFIX}{value}"


def linkage_conversation(version: str, kind: str, value: str) -> str:
    """The engine "conversation" a linkage hash is folded in: one per hash.

    A ring is not a fact about any chat. Folded into the message's own conversation it
    would add turns to that thread, vanish on a replay (the signal is computed from other
    accounts' rows, not stored on the record) and be cleared by a benign label on a chat
    it has nothing to do with. Keyed by the hash, the engine's own grain - a tag once per
    conversation per sender - is exactly "once per sender per linkage hash".
    """
    return f"{LINKAGE_CONVERSATION_PREFIX}{version}:{kind}:{value}"


def linkage_ident(conversation_key: Any) -> tuple[str, str, str] | None:
    """linkage_conversation backwards: (salt version, kind, hash) for a hash's own
    conversation key, None for any other key. None of the three parts can hold a colon
    (_TOKEN, _LINKAGE_HASH), so the split is exact."""
    if not isinstance(conversation_key, str) \
            or not conversation_key.startswith(LINKAGE_CONVERSATION_PREFIX):
        return None
    parts = conversation_key[len(LINKAGE_CONVERSATION_PREFIX):].split(":")
    if len(parts) != 3 or not (_TOKEN.match(parts[0]) and _TOKEN.match(parts[1])
                               and _LINKAGE_HASH.match(parts[2])):
        return None
    return parts[0], parts[1], parts[2]


# -- engine derived tags -> per-profile account signals ------------------------------


def derived_to_signals(derived: list[dict[str, Any]], *, conversation_id: str,
                       sender: str, counterparty: str | None,
                       profile_id: str | None = None) -> list[dict[str, Any]]:
    """engine.process_conversation output -> engine.process_signals input.

    `sender` and `counterparty` are the two people on the record that produced the tags
    (counterparty from counterparty_of, so a human or None - never the AI agent). A tag's
    counterpartyId is the OTHER one of the two: that id is what the engine's cross-victim
    rule counts distinct values of, so it has to be the person the tagged account was
    talking to. A tag owned by neither gets None rather than a guess.

    The caller folds the returned list into ONE profile's account state, so every item in
    it must belong to that profile: pass `profile_id` to keep only that profile's tags.
    Omitted = unfiltered, for a caller that groups by profileId itself.
    """
    out = []
    for d in derived:
        owner = d["profileId"]
        if profile_id is not None and owner != profile_id:
            continue
        if owner == sender:
            other = counterparty
        elif owner == counterparty:
            other = sender
        else:
            other = None
        # Everything else the engine put on the tag (a `detail`, a weight class) rides
        # along untouched: the account layer reads what the stage machine wrote, and this
        # adapter must not be the place a field is lost.
        out.append({
            **{k: v for k, v in d.items() if k not in ("profileId", "ts")},
            "tag": d["tag"],
            "conversationId": conversation_id,
            "counterpartyId": other,
            "createdAt": d["ts"],
        })
    return out


def is_daily_tag(name: Any) -> bool:
    """A tag the engine may fire once per UTC DAY per conversation and sender, not once per
    conversation: the hard rejects (contract section 3; engine.FRAUD_DAILY_TAGS, which the
    contract test compares with this prefix rule)."""
    return isinstance(name, str) and name.startswith(HARD_REJECT_PREFIX)


def tag_identity(tag: dict[str, Any]) -> tuple[str, str, str, str]:
    """What "the same derived tag" means across a replay: (tag, profileId) for a tag that
    fires once per conversation, plus the UTC day for one that fires once per day, plus
    the reporter for a tag that fires once per reporter (reported_by_counterparty: two
    people reporting one account under one conversation key are two marks).

    The grain has to be the engine's own. A replay moves a firing to whichever record now
    completes the pattern first, so its ts changes: with the ts (or its day) in the
    identity, a once-per-conversation tag that moved to an earlier day looked new and was
    reported, and stored, a second time against the late record. And without the day, a
    reject on a second day would be taken for the first day's and never folded.
    """
    name = tag.get("tag")
    when = parse_ts(tag.get("ts")) if is_daily_tag(name) else None
    detail = tag.get("detail")
    unit = detail.get("reporter") if isinstance(detail, dict) else None
    if name == WAVE2_DERIVED_TAGS[CONVERSATION_REVIEW_FLAG]:
        # Fired once per conversation and once more when a later review reaches the hard
        # grade: the second firing is a different mark, not a repeat of the first.
        confidence = _number(detail.get("confidence")) if isinstance(detail, dict) else None
        unit = "hard" if confidence is not None and confidence >= REVIEW_HARD_CONFIDENCE else ""
    return (str(name), str(tag.get("profileId")), when.date().isoformat() if when else "",
            unit if isinstance(unit, str) else "")
