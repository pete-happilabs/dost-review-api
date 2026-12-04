"""Fraud layer wave 1: the risk service's side of the cross-repo contract (section 2).

Each test names the audit finding it closes. Records are built in the shape an upgraded
dost-talk forwards (tests/risk_fakes.py): dstProfileId is the AI agent, the human is in
counterpartyProfileId, and every record has a server-minted recordId and a conversationKey.

Tests that need behaviour only the wave 1 engine has take the `wave1_engine` fixture and
fail against an older vendor/engine.py; everything else runs against either engine.
"""
import asyncio
import copy
import json
import logging
import threading
from datetime import UTC, datetime, timedelta

import pytest

from app.config import settings
from app.risk import mapping, metrics, service, store
from tests.risk_fakes import (
    AGENT,
    gate_record,
    pair_key,
    protection_record,
    scored_row,
    stamp,
)

SCAM = "hum.scam.1"
VICTIM = "hum.victim.1"
PAIR = pair_key(SCAM, VICTIM)


def _tags(fake_store, profile=SCAM):
    return set(fake_store.prof.get(profile, {}).get("state", {}).get("fraudTagStates", {}))


def _count(fake_store, tag, profile=SCAM):
    return fake_store.prof[profile]["state"]["fraudTagStates"][tag]["count"]


def _names(event):
    return [s["name"] for s in event["signals"]]


async def _post(client, record, expect=202):
    r = await client.post("/api/v1/signals", json=record)
    assert r.status_code == expect, r.text
    return r.json()


def _iso(when):
    return when.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _legacy(n, **over):
    """A record as a dost-talk from before the contract sends it: none of its fields, so
    the conversation is keyed by the bare sessionId and deduped on (sessionId, eventId)."""
    record = gate_record(n, session="S-legacy", **over)
    for field in ("kind", "recordId", "counterpartyProfileId", "conversationKey", "gateMode"):
        del record[field]
    return record


@pytest.fixture
def engine_events(monkeypatch):
    """Every event handed to process_conversation, whichever engine is loaded."""
    real = service.load_engine_module()
    seen = []

    class Spy:
        process_signals = staticmethod(real.process_signals)

        @staticmethod
        def process_conversation(data):
            seen.extend(data["events"])
            return real.process_conversation(data)

    monkeypatch.setattr(service, "load_engine_module", lambda: Spy)
    return seen


# -- mapping: every reject leaves a mark (ML-09, ADV-03) ------------------------------


def test_every_reject_category_maps_to_a_signal():
    # Before: only payment_manipulation / otp_request / phishing mapped to anything, so a
    # sender rejected for threats, remote-access lures, injection or a model refusal stayed
    # invisible to the risk path however often it happened.
    for category in ("payment_manipulation", "otp_request", "phishing"):
        ev = mapping.to_conversation_event(gate_record(1, verdict="reject", category=category))
        assert _names(ev) == ["categorical_block"], category
    for category in ("threat", "malware", "fraud", "injection", "doxxing", "unspecified", "csam"):
        ev = mapping.to_conversation_event(gate_record(1, verdict="reject", category=category))
        assert _names(ev) == [f"hard_reject_{category}"], category
    # An accept derives nothing from its category, whatever it says.
    ev = mapping.to_conversation_event(gate_record(1, verdict="accept", category="threat"))
    assert _names(ev) == []


def test_a_reject_with_an_unusable_category_is_still_a_reject():
    # The category becomes part of a signal name, so it has to look like one; and a reject
    # that claims "safe" contradicts itself. Neither may make the reject disappear.
    for category in ("safe", "", None, "Not A Token", "x" * 80, 7):
        record = gate_record(1, verdict="reject", category="threat")
        record["category"] = category
        assert mapping.reject_signal(record) == "hard_reject_unspecified", category


def test_a_fallback_reject_maps_to_nothing():
    # tier "fallback" is the gate refusing because it could NOT look (image fetch failed,
    # oversize, an error). That says nothing about the sender.
    record = gate_record(1, verdict="reject", category="unspecified", tier="fallback")
    assert mapping.reject_signal(record) is None
    assert _names(mapping.to_conversation_event(record)) == []
    assert metrics.snapshot()["counts"]["rejectsFallbackIgnored"] == 1


# -- mapping: shadow rejects are recorded, never scored (MISS-3) ----------------------


def test_a_shadow_reject_gets_the_shadow_suffix():
    # A gate in shadow mode delivered the message; its "reject" is an opinion. Mapped to
    # the real names it raised tiers exactly as an enforced block would.
    for category, name in (("payment_manipulation", "categorical_block_shadow"),
                           ("threat", "hard_reject_threat_shadow")):
        record = gate_record(1, verdict="reject", category=category, mode="shadow")
        assert _names(mapping.to_conversation_event(record)) == [name]
        # A record says "not enforced" in three places, and each is enough ALONE (the
        # other two are removed, so no assertion here passes on the strength of another).
        # dost-talk's gateMode...
        only_gate_mode = {k: v for k, v in record.items() if k not in ("mode", "enforced")}
        assert mapping.reject_signal(only_gate_mode) == name
        # ...the gate's own `mode`, which gateMode is a copy of (one hop earlier)...
        only_mode = {k: v for k, v in record.items() if k not in ("gateMode", "enforced")}
        assert mapping.reject_signal(only_mode) == name
        # ...and the gate's explicit "this was not enforced".
        only_enforced = {k: v for k, v in record.items() if k not in ("gateMode", "mode")}
        assert only_enforced["enforced"] is False
        assert mapping.reject_signal(only_enforced) == name
    enforced = gate_record(1, verdict="reject", category="threat", mode="enforce")
    assert mapping.reject_signal(enforced) == "hard_reject_threat"
    # A record that says nothing about its mode (a gate older than the field) is scored.
    for key in ("gateMode", "mode", "enforced"):
        del enforced[key]
    assert mapping.reject_signal(enforced) == "hard_reject_threat"


def test_a_reject_from_a_gate_that_is_off_is_not_scored_either():
    # Beyond the contract's letter (it names shadow only): a gate that is off blocked
    # nothing, so a "reject" on such a record is as unenforced as a shadow one.
    for field in ("gateMode", "mode"):
        record = gate_record(1, verdict="reject", category="threat", mode="off")
        record = {k: v for k, v in record.items()
                  if k not in ({"gateMode", "mode", "enforced"} - {field})}
        assert record[field] == "off"
        assert mapping.reject_signal(record) == "hard_reject_threat_shadow", field


# -- mapping: records dost-talk writes itself (contract section 2) --------------------


def test_going_incognito_or_removing_the_agent_is_went_dark():
    ev = mapping.to_conversation_event(protection_record(1, "mode_change"))
    assert _names(ev) == ["went_dark"] and ev["senderId"] == SCAM and ev["milestones"] == []
    ev = mapping.to_conversation_event(
        protection_record(1, "agent_removed", detail={"agentId": AGENT}))
    assert _names(ev) == ["went_dark"]


def test_other_non_message_records_are_not_engine_events():
    # Coming OUT of incognito is not going dark, and a kind this service does not know is
    # not a message. The engine counts every event as a turn, so these must not reach it.
    back = protection_record(1, "mode_change", detail={"from": "INCOGNITO", "to": "DOST_LISTEN"})
    assert mapping.to_conversation_event(back) is None
    unknown = protection_record(1, "mode_change")
    unknown["kind"] = "typing_started"
    assert mapping.to_conversation_event(unknown) is None
    # A mode change whose detail is not an object is not a crash either.
    broken = protection_record(1, "mode_change")
    broken["detail"] = "INCOGNITO"
    assert mapping.to_conversation_event(broken) is None


def test_a_record_cannot_carry_a_name_only_the_mapper_may_emit(caplog):
    # categorical_block / hard_reject_* / went_dark are verdicts and chat-server facts. A
    # `signals` entry with one of those names would forge a block mark at full weight.
    record = gate_record(1, signals=("money_ask",))
    for name in ("categorical_block", "went_dark", "hard_reject_threat", "money_ask_shadow"):
        record["signals"].append({"name": name, "confidence": 1.0})
    with caplog.at_level(logging.WARNING, logger="app.risk.mapping"):
        ev = mapping.to_conversation_event(record)
    assert _names(ev) == ["money_ask"]
    assert set(metrics.snapshot()["names"]["signalsReservedDropped"]) == {
        "categorical_block", "went_dark", "hard_reject_threat", "money_ask_shadow"}
    assert "hard_reject_threat" in caplog.text


def test_an_unmapped_signal_name_is_counted_not_hidden():
    # A name that is neither consumed nor listed in IGNORED_WITH_REASON means the gate and
    # this service have drifted apart. It still reaches the engine (which skips names it
    # does not read); what changes is that the drift shows up on the status route.
    record = gate_record(1, signals=("money_ask", "brand_new_signal", "topic_drift"))
    ev = mapping.to_conversation_event(record)
    assert _names(ev) == ["money_ask", "brand_new_signal", "topic_drift"]
    assert metrics.snapshot()["names"]["signalsUnmapped"] == {"brand_new_signal": 1}
    # A replay maps the same stored record again: it must not count twice.
    mapping.to_conversation_event(record, observe=False)
    assert metrics.snapshot()["names"]["signalsUnmapped"] == {"brand_new_signal": 1}


def test_a_signal_whose_name_is_not_a_string_is_no_signal():
    # The route types the name, but a replay re-reads rows however they were stored. A
    # null name used to raise AttributeError out of the mapper (name.startswith) and turn
    # every late record of that conversation into a 500. The engine skips such names too.
    record = gate_record(1, signals=("money_ask",))
    for name in (None, 7, ["money_ask"], {"name": "money_ask"}):
        record["signals"].append({"name": name, "confidence": 1.0})
    assert _names(mapping.to_conversation_event(record)) == ["money_ask"]
    # Same for the two containers the mapper walks: a wrong shape is "nothing there".
    record["context"] = ["dealStage", "ledger_credit"]
    for not_a_list in (7, "money_ask", {"name": "money_ask"}):
        record["signals"] = not_a_list
        event = mapping.to_conversation_event(record)
        assert event["signals"] == [] and event["milestones"] == []


def test_wave1_seed_signals_clear_the_noise_floor_only():
    # The soft first half of a combination (the persona, "tell nobody", the pitch, "I sent
    # you Rs 10") is what a model scores low, and dropping it loses the seed a later,
    # confident message needs. A name that fires a tag ALONE keeps the 0.5 floor.
    record = gate_record(1)
    record["signals"] = [{"name": n, "confidence": 0.3} for n in (
        "law_enforcement_persona", "secrecy_request", "investment_pitch",
        "small_credit_mention", "remote_access_request", "payment_method_switch",
        "overpay_or_return_request", "urgency")]
    assert _names(mapping.to_conversation_event(record)) == [
        "law_enforcement_persona", "secrecy_request", "investment_pitch", "small_credit_mention"]


# -- mapping: who the record is about (MISS-1, S2, MISS-7, MISS-2) --------------------


def test_the_counterparty_is_the_human_never_the_routing_destination():
    record = gate_record(1)
    assert record["dstProfileId"] == AGENT
    assert mapping.counterparty_of(record) == VICTIM
    # No counterpartyProfileId (a chat with no other human, or a sender that predates the
    # field): there is no counterparty. dstProfileId is NOT a fallback - it names the agent.
    record["counterpartyProfileId"] = None
    assert mapping.counterparty_of(record) is None
    del record["counterpartyProfileId"]
    assert mapping.counterparty_of(record) is None
    # An agent or a company is nobody's victim, and neither is the sender their own.
    assert mapping.counterparty_of(gate_record(1, counterpartyProfileId=AGENT)) is None
    assert mapping.counterparty_of(gate_record(1, counterpartyProfileId="com.swiggy.in")) is None
    assert mapping.counterparty_of(gate_record(1, counterpartyProfileId=SCAM)) is None


def test_the_conversation_key_falls_back_to_the_session_id():
    assert mapping.conversation_key(gate_record(1)) == PAIR
    assert mapping.conversation_key(gate_record(1, victim=None)) == "session:S1"
    legacy = gate_record(1)
    del legacy["conversationKey"]
    assert mapping.conversation_key(legacy) == "S1"


def test_ts_parsing_never_raises():
    assert (mapping.parse_ts("2026-12-01T10:00:00.000Z")
            == mapping.parse_ts("2026-12-01T15:30:00+05:30"))
    assert mapping.parse_ts("2026-12-01T10:00:00").tzinfo is not None      # naive reads as UTC
    for bad in (None, "", "yesterday", 1764583200, {"ts": 1}):
        assert mapping.parse_ts(bad) is None
    # These two PARSE, and then have no UTC equivalent inside the year range: converting
    # raised OverflowError, before any guard, on the ingest path.
    for edge in ("0001-01-01T00:00:00+05:30", "9999-12-31T23:59:59-01:00"):
        assert mapping.parse_ts(edge) is None
    assert mapping.parse_ts("9999-12-31T23:59:59+00:00").year == 9999


def test_tag_identity_has_the_engines_own_grain():
    # Once per conversation: the ts is not part of what the tag is. A replay moves the
    # firing to whichever record now completes the pattern first.
    ask = {"tag": "money_ask_no_milestone", "profileId": SCAM, "ts": stamp(1)}
    assert mapping.tag_identity(ask) == mapping.tag_identity({**ask, "ts": stamp(1, day=1)})
    assert mapping.tag_identity(ask) != mapping.tag_identity({**ask, "profileId": VICTIM})
    # Once per day (the hard rejects): the day is, and nothing finer than the day.
    reject = {"tag": "hard_reject_threat", "profileId": SCAM, "ts": stamp(1)}
    assert mapping.is_daily_tag("hard_reject_threat") and mapping.is_daily_tag("hard_reject_other")
    assert not mapping.is_daily_tag("categorical_block") and not mapping.is_daily_tag(None)
    assert mapping.tag_identity(reject) == mapping.tag_identity({**reject, "ts": stamp(9)})
    assert mapping.tag_identity(reject) != mapping.tag_identity({**reject, "ts": stamp(1, day=1)})


def test_the_dedupe_key_is_the_record_id_else_the_legacy_pair():
    keyed, legacy = gate_record(1), _legacy(1)
    assert mapping.dedupe_key(keyed) == mapping.dedupe_key({**keyed, "eventId": "other"})
    assert mapping.dedupe_key(keyed) != mapping.dedupe_key({**keyed, "recordId": "other"})
    assert mapping.dedupe_key(legacy) == mapping.dedupe_key(dict(legacy))
    assert mapping.dedupe_key(legacy) != mapping.dedupe_key({**legacy, "eventId": "other"})
    # The same (sessionId, eventId) with and without a recordId are two records.
    assert mapping.dedupe_key(legacy) != mapping.dedupe_key({**legacy, "recordId": "r"})


# -- ingest: dedupe on the server's recordId (MISS-12) --------------------------------


async def test_a_reused_client_event_id_does_not_switch_accumulation_off(client, fake_store):
    # The attack: a modified client sends every message of a session with ONE eventId.
    # Deduped on (sessionId, eventId), everything after the first harmless record was a
    # "duplicate" and the stage machine never ran again.
    hello = gate_record(1)
    claim = gate_record(2, signals=("identity_claim",), eventId=hello["eventId"])
    ask = gate_record(3, signals=("money_ask",), eventId=hello["eventId"])
    for record in (hello, claim, ask):
        body = await _post(client, record)
        assert body["duplicate"] is False
    assert len(fake_store.events) == 3
    assert {"money_ask_no_milestone", "identity_then_money"} <= _tags(fake_store)


async def test_a_redelivered_record_is_folded_once_and_answered_in_full(client, fake_store):
    record = gate_record(1, signals=("money_ask",))
    first = await _post(client, record)
    # The recordId alone decides: nothing else on the record is compared, least of all the
    # client's eventId.
    again = await _post(client, {**record, "eventId": "something-else"}, expect=200)
    assert again == {**first, "duplicate": True}
    assert first["derivedTags"] == ["money_ask_no_milestone"]
    assert len(fake_store.events) == 1 and _count(fake_store, "money_ask_no_milestone") == 1
    counts = metrics.snapshot()["counts"]
    assert (counts["recordsIngested"], counts["recordsDuplicate"]) == (1, 1)


async def test_an_empty_record_id_or_conversation_key_is_rejected(client, fake_store):
    # "" must never become a dedupe key or a state key: every such record would collide.
    for field in ("recordId", "conversationKey"):
        r = await client.post("/api/v1/signals", json=gate_record(1, **{field: ""}))
        assert r.status_code == 422, (field, r.text)
    assert fake_store.events == [] and fake_store.conv == {}


# -- ingest: state per pair of people, not per client session (MISS-2, S11) -----------


async def test_a_con_split_across_sessions_keeps_its_stage_state(client, fake_store):
    # "I am Major Sharma" in one session, the fee in a fresh one two messages later. Keyed
    # by the client-minted sessionId the second session started from nothing.
    await _post(client, gate_record(1, session="S-monday", signals=("identity_claim",)))
    body = await _post(client, gate_record(2, session="S-wednesday", signals=("money_ask",)))
    assert "identity_then_money" in body["derivedTags"]
    assert "identity_then_money" in _tags(fake_store)
    assert set(fake_store.conv) == {PAIR}           # one state row for the pair
    # The account layer counts once per conversation, and the conversation is the pair.
    assert set(fake_store.prof[SCAM]["state"]["convSeen"]) == {PAIR}


async def test_a_sender_without_a_conversation_key_is_still_keyed_by_session(client, fake_store):
    # An un-upgraded dost-talk sends no conversationKey: the old behaviour, and counted so
    # that "the layer is running on client session ids" is visible.
    for n, session, sigs in ((1, "SA", ("identity_claim",)), (2, "SB", ("money_ask",))):
        record = gate_record(n, session=session, signals=sigs)
        del record["conversationKey"]
        await _post(client, record)
    assert set(fake_store.conv) == {"SA", "SB"}
    assert "identity_then_money" not in _tags(fake_store)
    assert metrics.snapshot()["counts"]["recordsWithoutConversationKey"] == 2


# -- ingest: the counterparty is the human (MISS-1, S2, MISS-7) -----------------------


async def test_the_cross_victim_rule_counts_people_not_the_agent(client, fake_store):
    # One account, the same ask, three victims in a week. Every record's dstProfileId is
    # the same AI agent; counted as the counterparty it made three victims look like one,
    # and the engine's only cross-victim rule (>= 3 distinct counterparties) never fired.
    body = None
    for n, victim in enumerate(("hum.v.1", "hum.v.2", "hum.v.3"), start=1):
        body = await _post(client, gate_record(n, victim=victim, session=f"S{n}",
                                               signals=("money_ask",)))
    assert body["repeatedAcross"] == ["money_ask_no_milestone"]
    assert fake_store.prof[SCAM]["repeated_across"] == ["money_ask_no_milestone"]
    counterparties = {e["cp"] for e in
                      fake_store.prof[SCAM]["state"]["recent"]["money_ask_no_milestone"]}
    assert counterparties == {"hum.v.1", "hum.v.2", "hum.v.3"}


async def test_without_a_named_human_nobody_is_counted_as_a_victim(client, fake_store):
    # Three conversations that name only the routing destination. The agent must not be
    # counted three times as "a counterparty", and must not be counted once either.
    for n in (1, 2, 3):
        record = gate_record(n, session=f"S{n}", signals=("money_ask",))
        del record["counterpartyProfileId"]
        del record["conversationKey"]
        await _post(client, record)
    assert fake_store.prof[SCAM]["repeated_across"] == []
    assert "money_ask_no_milestone" not in fake_store.prof[SCAM]["state"].get("recent", {})
    assert metrics.snapshot()["counts"]["recordsWithoutCounterpartyField"] == 3


# -- ingest: shadow rejects never feed a tier (MISS-3) --------------------------------


async def test_a_shadow_reject_is_stored_but_not_scored(client, fake_store, engine_events):
    # CLASSIFIER_MODE=shadow is how a new prompt is measured before it is trusted. Its
    # rejects used to become categorical_block (weight 4.0): the model that was explicitly
    # not allowed to block raised tiers, stripped PAY and tightened rate limits anyway.
    for n, category in enumerate(("payment_manipulation", "threat"), start=1):
        body = await _post(client, gate_record(n, verdict="reject", category=category,
                                               mode="shadow"))
        assert body["riskTier"] == "none" and body["derivedTags"] == []
    assert SCAM not in fake_store.prof                       # nothing folded
    assert len(fake_store.events) == 2                       # both on file
    assert [_names(e) for e in engine_events] == [["categorical_block_shadow"],
                                                  ["hard_reject_threat_shadow"]]
    assert metrics.snapshot()["names"]["gateModes"] == {"shadow": 2}

    # The same record from an enforcing gate does leave its mark.
    body = await _post(client, gate_record(3, verdict="reject", category="payment_manipulation"))
    assert body["derivedTags"] == ["categorical_block"]
    assert _tags(fake_store) == {"categorical_block"}


# -- ingest: the answer carries the tier and the tags (OPS-03, MISS-17) ---------------


async def test_every_answer_carries_the_senders_current_tier(client, fake_store):
    # One outcome (high by itself, and slow to fade) and the same pattern with three people.
    # Not a bare ask: the engine scores ordinary-commerce tags by rate once it is told the
    # account's activity, so a row seeded without that would read back lower.
    row = scored_row(service.load_engine_module(), SCAM, signals=[
        ("identity_then_money", f"hum.earlier.{i}") for i in range(3)])
    assert row["risk_tier"] in ("high", "critical")
    assert row["repeated_across"] == ["identity_then_money"]
    fake_store.prof[SCAM] = row
    plain = gate_record(1)
    expected = {"riskTier": row["risk_tier"], "riskScore": row["risk_score"],
                "repeatedAcross": ["identity_then_money"], "derivedTags": [],
                "linkedAccounts": 0, "linkedFlagged": False}
    assert await _post(client, plain) == {"duplicate": False, **expected}
    # dost-talk refreshes its tier cache from this body, so a duplicate must not answer a
    # bare {"duplicate": true}: a retry is exactly when the first answer was lost.
    assert await _post(client, plain, expect=200) == {"duplicate": True, **expected}
    # A record this service keeps but does not fold answers the same way.
    back = protection_record(2, "mode_change", detail={"to": "DOST_LISTEN"})
    assert await _post(client, back) == {"duplicate": False, **expected}


# -- ingest: out-of-order delivery (OPS-12, S18) --------------------------------------


async def test_a_late_record_is_folded_where_its_ts_puts_it(client, fake_store):
    # The claim was SENT first and ARRIVED second (a retry with backoff lands behind the
    # records sent after it). identity_then_money fires on the ask, and only if the claim
    # is already known: folded in arrival order the sequence was silently missed.
    ask = gate_record(2, signals=("money_ask",))
    claim = gate_record(1, signals=("identity_claim",))
    first = await _post(client, ask)
    assert "identity_then_money" not in first["derivedTags"]
    late = await _post(client, claim)
    assert "identity_then_money" in late["derivedTags"]
    assert "identity_then_money" in _tags(fake_store)
    # The ask was folded once, not once on arrival and once more on the replay.
    assert _count(fake_store, "money_ask_no_milestone") == 1
    assert _count(fake_store, "identity_then_money") == 1
    assert fake_store.conv[PAIR]["turns"] == 2
    counts = metrics.snapshot()["counts"]
    assert (counts["recordsLate"], counts["replays"]) == (1, 1)

    # Redelivering either record afterwards changes nothing.
    again = await _post(client, claim, expect=200)
    assert again == {**late, "duplicate": True}
    assert _count(fake_store, "identity_then_money") == 1


async def test_the_same_records_in_order_and_out_of_order_end_in_the_same_place(client, fake_store,
                                                                               monkeypatch):
    def records():
        return [gate_record(1, signals=("identity_claim",)),
                gate_record(2),
                gate_record(3, signals=("money_ask",)),
                gate_record(4, signals=("contact_share",))]

    for record in records():
        await _post(client, record)
    in_order = (_tags(fake_store), fake_store.conv[PAIR])

    shuffled = type(fake_store)()
    monkeypatch.setattr(service, "get_store", lambda: shuffled)
    for i in (2, 3, 0, 1):
        await _post(client, records()[i])
    assert _tags(shuffled) == in_order[0]
    # Not just the same tags: the stage machine's whole state, turn counts included. The
    # empty record 2 arrived last and is still the second turn, which is why even a late
    # record with nothing on it is replayed.
    assert shuffled.conv[PAIR] == in_order[1]
    assert metrics.snapshot()["counts"]["replays"] == 2


async def test_a_replay_is_bounded(client, fake_store, monkeypatch):
    # Past the cap the late record is folded in arrival order: the ingest still succeeds,
    # nothing is lost from the record, and the skipped replay is counted.
    monkeypatch.setattr(service, "REPLAY_MAX_EVENTS", 1)
    await _post(client, gate_record(2, signals=("money_ask",)))

    # ...and the skip is cheap: the rows are counted, never read. A pair key does not
    # expire, so a conversation past the cap takes this path on every late record it
    # ever gets; it used to fetch and decode cap + 1 whole records to find that out.
    async def not_read(key, limit):
        raise AssertionError("a conversation past the cap must not have its records read")

    monkeypatch.setattr(fake_store, "conversation_events", not_read)
    body = await _post(client, gate_record(1, signals=("identity_claim",)))
    assert body["duplicate"] is False
    assert len(fake_store.events) == 2 and fake_store.conv[PAIR]["turns"] == 2
    assert "identity_then_money" not in _tags(fake_store)
    assert metrics.snapshot()["counts"]["replaysSkippedTooLarge"] == 1


@pytest.mark.parametrize("confidence", [None, "high", 10 ** 400],
                         ids=["TypeError", "ValueError", "OverflowError"])
async def test_an_unreadable_stored_record_does_not_block_its_conversation(client, fake_store,
                                                                           confidence):
    # A replay re-reads rows written under older validation. One the mapper cannot read
    # must not turn every later late record of that conversation into a 500 - whatever
    # the mapper raises on it. The guard used to list three exception types, and a stored
    # value outside the list (10**400 is valid JSON and float() overflows on it) escaped.
    await _post(client, gate_record(2, signals=("money_ask",)))
    fake_store.rows[0]["record"]["signals"][0]["confidence"] = confidence
    body = await _post(client, gate_record(1, signals=("identity_claim",)))
    assert body["duplicate"] is False and len(fake_store.events) == 2
    assert fake_store.conv[PAIR]["turns"] == 2              # folded, in arrival order
    counts = metrics.snapshot()["counts"]
    assert counts["replaysFailed"] == 1 and "replays" not in counts


async def test_a_stored_signal_without_a_usable_name_does_not_stop_the_replay(client, fake_store):
    # The reviewer's row: a stored signal whose name is JSON null. That is not an
    # unreadable record, only a signal that is not one; the replay goes ahead without it.
    await _post(client, gate_record(3, signals=("money_ask",)))
    await _post(client, gate_record(4))
    fake_store.rows[1]["record"]["signals"] = [{"name": None, "confidence": 0.9}]
    late = gate_record(1, signals=("identity_claim",))
    await _post(client, late)          # dost-talk's three attempts all used to be 500s...
    await _post(client, late, expect=200)                   # ...so no retry was a duplicate
    assert "identity_then_money" in _tags(fake_store)
    counts = metrics.snapshot()["counts"]
    assert counts["replays"] == 1 and "replaysFailed" not in counts
    assert "recordsFailed" not in counts


async def test_an_engine_refusal_during_a_replay_falls_back_to_arrival_order(client, fake_store,
                                                                            monkeypatch):
    # The other way a re-fold can stop: the engine refuses a STORED record. That is not
    # the new record's fault, so the new record is still folded (on the stored state).
    real = service.load_engine_module()
    refuse = []

    class Refusing:
        process_signals = staticmethod(real.process_signals)

        @staticmethod
        def process_conversation(data):
            if refuse and any(e.get("textHash") == "h2" for e in data["events"]):
                return ({"conversationId": data["conversationId"],
                         "error": {"message": "state must be an object", "willRetry": False}},
                        {"models": []})
            return real.process_conversation(data)

    monkeypatch.setattr(service, "load_engine_module", lambda: Refusing)
    await _post(client, gate_record(2, signals=("money_ask",)))
    refuse.append(True)
    body = await _post(client, gate_record(1, signals=("identity_claim",)))
    assert body["duplicate"] is False and len(fake_store.events) == 2
    assert fake_store.conv[PAIR]["turns"] == 2              # folded, in arrival order
    counts = metrics.snapshot()["counts"]
    assert counts["replaysFailed"] == 1 and "replays" not in counts
    assert counts["recordsIngested"] == 2


async def test_a_replay_does_not_count_or_log_the_stored_records_again(client, fake_store,
                                                                      caplog):
    # Every stored record is mapped again by a replay. The counters and the log lines are
    # about deliveries, so they must not move: one late record in a long conversation
    # would otherwise read as hundreds of unmapped names and dropped signals.
    ask = gate_record(2, signals=("money_ask", "brand_new_signal"), verdict="reject",
                      category="phishing")
    ask["signals"].append({"name": "urgency", "confidence": 0.1})
    await _post(client, ask)
    assert "dropped low-confidence" in caplog.text          # logged on its own delivery
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="app.risk.mapping"):
        await _post(client, gate_record(1))
    snap = metrics.snapshot()
    assert snap["counts"]["replays"] == 1
    assert snap["names"]["signalsUnmapped"] == {"brand_new_signal": 1}
    assert snap["names"]["rejectSignals"] == {"categorical_block": 1}
    assert snap["counts"]["signalsBelowFloor"] == 1
    assert "dropped low-confidence" not in caplog.text


async def test_a_replay_folds_off_the_event_loop(client, fake_store, monkeypatch):
    # A re-fold is one synchronous engine call per stored record, up to REPLAY_MAX_EVENTS
    # of them. On the event loop that held up every other request of the worker.
    real = service.load_engine_module()
    loop_thread = threading.get_ident()
    on_loop = []

    class Spy:
        process_signals = staticmethod(real.process_signals)

        @staticmethod
        def process_conversation(data):
            on_loop.append(threading.get_ident() == loop_thread)
            return real.process_conversation(data)

    monkeypatch.setattr(service, "load_engine_module", lambda: Spy)
    await _post(client, gate_record(2, signals=("money_ask",)))
    del on_loop[:]                      # the in-order record's single call is not the point
    late = await _post(client, gate_record(1, signals=("identity_claim",)))
    assert "identity_then_money" in late["derivedTags"]
    assert on_loop and not any(on_loop)


# -- ingest: a clock that is ahead (RISK-R3) ------------------------------------------


async def test_a_record_stamped_ahead_does_not_make_every_later_record_late(client, fake_store):
    # "Late" is judged against the latest ts on file. One record stamped six hours ahead
    # (a bad stamp, a stamper whose clock is off) was that latest until real time caught
    # up with it: every record of the conversation for six hours was late, and each one
    # re-folded the whole conversation.
    await _post(client, gate_record(1, ts=_iso(datetime.now(UTC) + timedelta(hours=6))))
    for n in (3, 4, 5):
        await _post(client, gate_record(n))
    counts = metrics.snapshot()["counts"]
    assert "recordsLate" not in counts and "replays" not in counts
    assert counts["recordsStampedAhead"] == 1
    # A record that really is behind the ordinary ones is still late, and still replayed.
    await _post(client, gate_record(2))
    counts = metrics.snapshot()["counts"]
    assert (counts["recordsLate"], counts["replays"]) == (1, 1)
    assert fake_store.conv[PAIR]["turns"] == 5


async def test_a_stamp_a_little_ahead_is_still_what_late_is_measured_against(client, fake_store):
    # Clocks differ by seconds, and this service's may be the one that is behind. A stamp
    # inside the tolerance must keep counting, or late-record handling would switch itself
    # off for every record whenever the gate's clock ran slightly ahead of ours.
    now = datetime.now(UTC)
    assert timedelta(minutes=1) < service.STAMPED_AHEAD_TOLERANCE < timedelta(hours=1)
    await _post(client, gate_record(2, signals=("money_ask",), ts=_iso(now + timedelta(minutes=1))))
    late = await _post(client, gate_record(1, signals=("identity_claim",), ts=_iso(now)))
    assert "identity_then_money" in late["derivedTags"]
    counts = metrics.snapshot()["counts"]
    assert counts["recordsLate"] == 1 and "recordsStampedAhead" not in counts


# -- ingest: a replay folds what the late record caused, and nothing else (RISK-R1) ---


async def test_a_late_record_does_not_rescore_rows_from_before_006(client, fake_store,
                                                                   wave1_engine):
    # NEEDS THE WAVE 1 ENGINE (it is the wave 1 rules that derive more from old rows).
    # A legacy session written before migration 006: its rows have derived_tags NULL, and
    # the rules of the time folded three tags for it. A replay re-maps EVERY row with
    # today's rules, and took every tag those derive (hard_reject_threat,
    # authority_with_money, secrecy_with_ask) for new: one plain, signal-less message that
    # happened to arrive out of order moved its sender from elevated to critical, and the
    # six tags were stored against that message as "what it tripped".
    for old in (_legacy(1, signals=("identity_claim",)),
                _legacy(3, signals=("money_ask",)),
                _legacy(4, verdict="reject", category="threat"),
                _legacy(5, verdict="reject", category="phishing"),
                _legacy(6, signals=("law_enforcement_persona", "secrecy_request"))):
        fake_store.add_pre_006_row(old)
    standing, _ = wave1_engine.process_signals({
        "profileId": SCAM, "state": None,
        "signals": [{"tag": tag, "conversationId": "S-legacy", "counterpartyId": None,
                     "createdAt": stamp(6)}
                    for tag in ("money_ask_no_milestone", "identity_then_money",
                                "categorical_block")]})
    fake_store.prof[SCAM] = {"state": standing["state"], "risk_score": standing["riskScore"],
                             "risk_tier": standing["riskTier"], "repeated_across": [],
                             "account_id": None}
    before = copy.deepcopy(fake_store.prof[SCAM])

    in_order = await _post(client, _legacy(7))
    late = await _post(client, _legacy(2))              # ts between records 1 and 3
    assert metrics.snapshot()["counts"]["replays"] == 1
    for body in (in_order, late):
        assert body["derivedTags"] == []
        assert (body["riskTier"], body["riskScore"]) == (before["risk_tier"], before["risk_score"])
    assert fake_store.prof[SCAM] == before               # not one mark added
    assert fake_store.queue == []
    assert fake_store.rows[-1]["derived"] == []          # nothing pinned on the late record
    assert "tierChanges" not in metrics.snapshot()["names"]
    assert "derivedTags" not in metrics.snapshot()["names"]


async def test_a_late_record_does_not_fold_what_the_stored_records_already_implied(client,
                                                                                  fake_store):
    # The same defect after ANY later change of rules, with no pre-006 row in sight: rows
    # on file from which today's mapper and engine derive a tag that was not derived when
    # they were ingested. A late record is not the occasion to re-score them - only the
    # accounts that happened to have one would be, and on an unrelated message.
    await _post(client, gate_record(1, signals=("identity_claim",)))
    await _post(client, gate_record(3, signals=("money_ask",)))
    # As if the rules that fire on these two records did not exist when they arrived.
    for row in fake_store.rows:
        row["derived"] = []
    fake_store.prof.clear()
    body = await _post(client, gate_record(2))
    assert metrics.snapshot()["counts"]["replays"] == 1
    assert body["derivedTags"] == [] and body["riskTier"] == "none"
    assert fake_store.prof == {} and fake_store.rows[-1]["derived"] == []


async def test_a_late_record_still_folds_what_its_own_arrival_completes(client, fake_store):
    # The other half: what the late record CAUSES is folded, even when the record that
    # fires it is a row from before 006. The ask was folded by the old code; the claim
    # that preceded it arrives now, and identity_then_money exists only because it did.
    fake_store.add_pre_006_row(_legacy(3, signals=("money_ask",)))
    await _post(client, _legacy(7))
    late = await _post(client, _legacy(1, signals=("identity_claim",)))
    assert "identity_then_money" in late["derivedTags"]
    assert "identity_then_money" in _tags(fake_store)
    # The ask's own tag was there without the claim: history, not this record's doing.
    assert "money_ask_no_milestone" not in late["derivedTags"]
    assert "money_ask_no_milestone" not in _tags(fake_store)
    assert {t["tag"] for t in fake_store.rows[-1]["derived"]} == set(late["derivedTags"])


async def test_a_tag_already_folded_is_not_folded_for_a_second_cause(client, fake_store):
    # "Already folded" is read from what earlier ingests stored, not only from the re-fold
    # without the late record. Here the two disagree: the first claim is stamped far ahead,
    # so the ask was folded after it in arrival order and identity_then_money went on file
    # against the ask. A second claim, stamped before the ask, then arrives late: re-folded
    # by ts the tag exists only because of it, and it is still the tag already on file.
    await _post(client, gate_record(9, signals=("identity_claim",),
                                    ts=_iso(datetime.now(UTC) + timedelta(hours=6))))
    ask = await _post(client, gate_record(2, signals=("money_ask",)))
    assert "identity_then_money" in ask["derivedTags"]
    await _post(client, gate_record(3))
    late = await _post(client, gate_record(1, signals=("identity_claim",)))
    assert metrics.snapshot()["counts"]["replays"] == 1
    assert late["derivedTags"] == [] and fake_store.rows[-1]["derived"] == []
    assert _count(fake_store, "identity_then_money") == 1


async def test_a_tag_that_moves_to_an_earlier_record_is_not_reported_again(client, fake_store):
    # An ask stamped tomorrow arrives, then an ask stamped today arrives late. Re-folded,
    # money_ask_no_milestone fires on today's ask instead: the same once-per-conversation
    # tag, already folded and already on file against the first record. It used to be
    # listed again in the late record's answer and stored against it a second time.
    first = await _post(client, gate_record(2, day=1, signals=("money_ask",)))
    assert first["derivedTags"] == ["money_ask_no_milestone"]
    late = await _post(client, gate_record(1, day=0, signals=("money_ask",)))
    assert metrics.snapshot()["counts"]["replays"] == 1
    assert late["derivedTags"] == [] and fake_store.rows[1]["derived"] == []
    assert _count(fake_store, "money_ask_no_milestone") == 1
    assert metrics.snapshot()["names"]["derivedTags"] == {"money_ask_no_milestone": 1}


async def test_a_late_reject_on_a_day_already_marked_is_that_days_mark(client, fake_store,
                                                                       wave1_engine):
    # NEEDS THE WAVE 1 ENGINE. A daily tag is one mark per UTC day. A second reject the
    # same day, arriving late, moves the day's firing to its own (earlier) ts; it is still
    # the mark already folded, not a new one to report.
    await _post(client, gate_record(5, verdict="reject", category="threat"))
    late = await _post(client, gate_record(1, verdict="reject", category="threat"))
    assert metrics.snapshot()["counts"]["replays"] == 1
    assert late["derivedTags"] == [] and fake_store.rows[1]["derived"] == []
    assert _count(fake_store, "hard_reject_threat") == 1


async def test_a_refused_counterparty_is_counted(client, fake_store):
    # dost-talk reads the counterparty from the session's own membership; if it ever names
    # the agent, that is a contract break worth seeing, and still not a victim.
    body = await _post(client, gate_record(1, signals=("money_ask",), counterpartyProfileId=AGENT))
    assert body["derivedTags"] == ["money_ask_no_milestone"]
    assert "money_ask_no_milestone" not in fake_store.prof[SCAM]["state"].get("recent", {})
    assert fake_store.rows[0]["counterparty"] is None
    assert metrics.snapshot()["counts"]["counterpartyRefused"] == 1


async def test_a_replay_folds_the_other_persons_tag_into_their_account(client, fake_store):
    # A late record can complete the OTHER person's sequence. The seller asks twice; the
    # buyer's record carrying the ledger credit that happened in between arrives last.
    # Re-folded in ts order the seller's second ask follows a credit: fee_escalation, for
    # the SELLER, derived while ingesting the BUYER's record.
    seller, buyer = SCAM, VICTIM
    await _post(client, gate_record(1, sender=seller, victim=buyer, signals=("money_ask",)))
    await _post(client, gate_record(3, sender=seller, victim=buyer, signals=("money_ask",)))
    assert "fee_escalation" not in _tags(fake_store, seller)
    credit = gate_record(2, sender=buyer, victim=seller)
    credit["context"]["dealStage"] = "ledger_credit"
    body = await _post(client, credit)
    assert "fee_escalation" in _tags(fake_store, seller)
    # The answer is about the record's own sender, who derived nothing.
    assert body["derivedTags"] == [] and body["riskTier"] == "none"
    assert buyer not in fake_store.prof
    # ...and the tag is on file against the record whose arrival surfaced it.
    late_row = next(r for r in fake_store.rows if r["record"]["recordId"] == credit["recordId"])
    assert [(t["tag"], t["profileId"]) for t in late_row["derived"]] == [("fee_escalation", seller)]
    # The person it was done TO is the buyer: that id is what the cross-victim rule counts.
    assert [e["cp"] for e in fake_store.prof[seller]["state"]["recent"]["fee_escalation"]] == [buyer]


async def test_a_replayed_tag_names_the_people_on_the_record_that_fired_it(client, fake_store):
    # Same sequence, but the late record says nothing usable about who is in the chat (its
    # counterpartyProfileId names the agent, which is refused). The tag is fired by the
    # seller's own second ask, and THAT record names the buyer. Attributed from the late
    # record instead, the seller's mark had no counterparty and the cross-victim rule
    # could not count it.
    seller, buyer = SCAM, VICTIM
    await _post(client, gate_record(1, sender=seller, victim=buyer, signals=("money_ask",)))
    await _post(client, gate_record(3, sender=seller, victim=buyer, signals=("money_ask",)))
    credit = gate_record(2, sender=buyer, victim=seller, counterpartyProfileId=AGENT)
    credit["context"]["dealStage"] = "ledger_credit"
    assert mapping.counterparty_of(credit) is None
    await _post(client, credit)
    assert "fee_escalation" in _tags(fake_store, seller)
    assert [e["cp"] for e in fake_store.prof[seller]["state"]["recent"]["fee_escalation"]] == [buyer]


# -- ingest: non-message records (contract section 2) ---------------------------------


async def test_went_dark_reaches_the_engine_and_other_kinds_do_not(client, fake_store,
                                                                   engine_events):
    await _post(client, gate_record(1, signals=("money_ask",)))
    await _post(client, protection_record(2, "mode_change"))
    await _post(client, protection_record(3, "agent_removed", detail={"agentId": AGENT}))
    await _post(client, protection_record(4, "mode_change", detail={"to": "DOST_LISTEN"}))
    unknown = protection_record(5, "mode_change")
    unknown["kind"] = "typing_started"
    await _post(client, unknown)
    assert [_names(e) for e in engine_events] == [["money_ask"], ["went_dark"], ["went_dark"]]
    assert len(fake_store.events) == 5                      # all five are on file
    assert metrics.snapshot()["names"]["recordKinds"] == {
        "message": 1, "mode_change": 2, "agent_removed": 1, "typing_started": 1}


async def test_going_dark_right_after_an_ask_is_tagged(client, fake_store, wave1_engine):
    # NEEDS THE WAVE 1 ENGINE (went_dark_after_ask). Since wave 3 (contract W3 section 4)
    # one ask and a switch to INCOGNITO are not enough on their own: the same sender
    # needs a second fact in the window, here pressure to pay now.
    await _post(client, gate_record(1, signals=("money_ask",)))
    await _post(client, gate_record(2, signals=("urgency",)))
    body = await _post(client, protection_record(3, "mode_change"))
    assert body["derivedTags"] == ["went_dark_after_ask"]
    assert "went_dark_after_ask" in _tags(fake_store)
    assert "went_dark_after_ask" in wave1_engine.DERIVED_TAGS


async def test_going_dark_after_one_bare_ask_is_nothing(client, fake_store, wave3_engine):
    # NEEDS THE WAVE 3 ENGINE (contract W3 section 4, finding W2-I8a): a buyer asked for
    # an advance once and then chose INCOGNITO, the default mode.
    await _post(client, gate_record(1, signals=("money_ask",)))
    body = await _post(client, protection_record(2, "mode_change"))
    assert body["derivedTags"] == []
    assert "went_dark_after_ask" not in _tags(fake_store)


async def test_going_dark_with_no_ask_before_it_is_nothing(client, fake_store, wave1_engine):
    # NEEDS THE WAVE 1 ENGINE. INCOGNITO is the default mode; choosing it is not a tell.
    await _post(client, gate_record(1))
    body = await _post(client, protection_record(2, "mode_change"))
    assert body["derivedTags"] == [] and SCAM not in fake_store.prof


# -- ingest: rejects accumulate (ML-09, ADV-03) ---------------------------------------


async def test_hard_rejects_reach_the_engine_under_their_category(client, fake_store,
                                                                  engine_events):
    for n, category in enumerate(("threat", "malware", "unspecified"), start=1):
        await _post(client, gate_record(n, verdict="reject", category=category,
                                        tier="text_model"))
    await _post(client, gate_record(4, verdict="reject", category="unspecified", tier="fallback"))
    assert [_names(e) for e in engine_events] == [
        ["hard_reject_threat"], ["hard_reject_malware"], ["hard_reject_unspecified"], []]


async def test_a_digital_arrest_reject_leaves_a_mark_on_the_account(client, fake_store,
                                                                    wave1_engine):
    # NEEDS THE WAVE 1 ENGINE (hard_reject_* tags). The audit's scenario: "CBI se bol raha
    # hoon ... digital arrest" is rejected as `threat`, and the sender's tier stays none.
    body = await _post(client, gate_record(
        1, verdict="reject", category="threat", tier="text_model",
        signals=("law_enforcement_persona",)))
    assert body["derivedTags"] == ["hard_reject_threat"]
    assert _count(fake_store, "hard_reject_threat") == 1
    # Rephrasing the same attempt the same day is still one attempt...
    await _post(client, gate_record(2, verdict="reject", category="threat", tier="text_model"))
    assert _count(fake_store, "hard_reject_threat") == 1
    # ...and coming back the next day is a second one, in the same conversation.
    body = await _post(client, gate_record(3, day=1, verdict="reject", category="threat",
                                           tier="text_model"))
    assert body["derivedTags"] == ["hard_reject_threat"]
    assert _count(fake_store, "hard_reject_threat") == 2
    # Other categories are marks too: malware by name, the rest as hard_reject_other.
    await _post(client, gate_record(4, day=1, verdict="reject", category="malware"))
    await _post(client, gate_record(5, day=1, verdict="reject", category="injection"))
    assert {"hard_reject_malware", "hard_reject_other"} <= _tags(fake_store)
    assert body["riskTier"] != "none"


async def test_shadow_rejects_derive_nothing_in_the_wave1_engine(client, fake_store, wave1_engine):
    # NEEDS THE WAVE 1 ENGINE: the suffix is only worth anything if the engine honours it.
    for n, category in enumerate(("threat", "malware", "otp_request", "unspecified"), start=1):
        await _post(client, gate_record(n, verdict="reject", category=category, mode="shadow"))
    assert SCAM not in fake_store.prof


async def test_a_late_reject_for_an_earlier_day_is_counted_once(client, fake_store, wave1_engine):
    # NEEDS THE WAVE 1 ENGINE. Daily tags are where "the same tag again" is legitimate, so
    # they are where a replay could double count: day 1 arrives, then day 0 arrives late.
    await _post(client, gate_record(2, day=1, verdict="reject", category="threat"))
    await _post(client, gate_record(1, day=0, verdict="reject", category="threat"))
    assert _count(fake_store, "hard_reject_threat") == 2
    # Redelivery of both, and one more late record that changes nothing about the rejects.
    await _post(client, gate_record(2, day=1, verdict="reject", category="threat"), expect=200)
    await _post(client, gate_record(0, day=0, minute=0, signals=("urgency",)))
    assert _count(fake_store, "hard_reject_threat") == 2


# -- the stored record is what was sent -----------------------------------------------


async def test_contract_fields_are_stored_as_sent_and_never_fabricated(client, fake_store):
    # "counterpartyProfileId": null (a chat with no other human) and no such field at all
    # (a sender that predates it) are different facts; the stored record keeps them apart.
    legacy = {k: v for k, v in gate_record(1).items()
              if k not in ("kind", "recordId", "counterpartyProfileId", "conversationKey",
                           "gateMode")}
    alone = gate_record(2, victim=None)
    await _post(client, legacy)
    await _post(client, alone)
    stored_legacy, stored_alone = fake_store.events
    for field in ("kind", "recordId", "counterpartyProfileId", "conversationKey", "gateMode"):
        assert field not in stored_legacy, field
    assert stored_alone["counterpartyProfileId"] is None
    assert stored_alone["conversationKey"] == "session:S1"
    assert stored_alone["recordId"] == alone["recordId"]
    # A record dost-talk wrote itself keeps its `detail` (an undeclared field).
    await _post(client, protection_record(3, "mode_change"))
    assert fake_store.events[2]["detail"] == {"from": "DOST_LISTEN", "to": "INCOGNITO"}


# -- status: failure is visible (OPS-11) ----------------------------------------------


async def test_status_reports_what_the_risk_path_is_doing(client, fake_store):
    record = gate_record(1, signals=("money_ask", "brand_new_signal"))
    await _post(client, record)
    await _post(client, record, expect=200)
    legacy = gate_record(2)
    for field in ("recordId", "conversationKey", "counterpartyProfileId"):
        del legacy[field]
    await _post(client, legacy)
    await _post(client, gate_record(3, verdict="reject", category="phishing", mode="shadow"))

    r = await client.get("/api/v1/risk/status")
    assert r.status_code == 200, r.text
    body = r.json()
    counts = body["counts"]
    assert counts["recordsIngested"] == 3 and counts["recordsDuplicate"] == 1
    assert counts["recordsWithoutRecordId"] == 1
    assert counts["recordsWithoutConversationKey"] == 1
    assert counts["recordsWithoutCounterpartyField"] == 1
    assert body["names"]["signalsUnmapped"] == {"brand_new_signal": 2}   # both deliveries
    assert body["names"]["rejectSignals"] == {"categorical_block_shadow": 1}
    assert body["names"]["derivedTags"]["money_ask_no_milestone"] == 1
    assert body["names"]["gateModes"] == {"enforce": 3, "shadow": 1}
    assert "lastIngestAt" in body["last"] and body["startedAt"]
    assert body["engine"]["loaded"] is True
    assert set(body["ignoredWithReason"]) == {"signals", "categories", "reviewVerdicts",
                                              "linkageKinds"}
    # Counts only: no profile id and no record content leaves through this route.
    assert SCAM not in r.text and VICTIM not in r.text and record["recordId"] not in r.text


def test_the_names_the_counters_keep_are_bounded():
    # A name is caller data (a signal name, a record kind) and the counters live for as
    # long as the process does. These two caps are the only bound on what a sender who
    # invents names can make this process hold.
    for i in range(60):
        metrics.note("signalsUnmapped", f"invented_{i}")
    names = metrics.snapshot()["names"]["signalsUnmapped"]
    assert len(names) == 51 and names["(other)"] == 10
    assert all(names[f"invented_{i}"] == 1 for i in range(50))
    metrics.note("signalsUnmapped", "invented_0")        # a name already kept still counts
    assert metrics.snapshot()["names"]["signalsUnmapped"]["invented_0"] == 2
    # One long name is cut, not kept whole.
    metrics.note("recordKinds", "k" * 5000)
    assert list(metrics.snapshot()["names"]["recordKinds"]) == ["k" * 64]


async def test_invented_signal_names_do_not_grow_the_status_answer(client, fake_store):
    # The same bound from the outside: 80 records, each with its own made-up signal name.
    for n in range(80):
        await _post(client, gate_record(n + 1, signals=(f"made_up_{n}_" + "x" * 200,)))
    names = (await client.get("/api/v1/risk/status")).json()["names"]["signalsUnmapped"]
    assert len(names) == 51 and names["(other)"] == 30
    assert max(len(name) for name in names) == 64


async def test_status_counts_an_ingest_that_raises(client, fake_store, monkeypatch):
    # A database error used to be a 500 in a log and nothing else: no counter moved, so
    # "quiet" and "broken" looked the same from outside.
    async def broken(key, state):
        raise RuntimeError("db went away")

    monkeypatch.setattr(fake_store, "put_conversation_state", broken)
    with pytest.raises(RuntimeError):
        await client.post("/api/v1/signals", json=gate_record(1, signals=("money_ask",)))
    body = (await client.get("/api/v1/risk/status")).json()
    assert body["counts"]["recordsFailed"] == 1 and "recordsIngested" not in body["counts"]
    assert body["last"]["lastError"] == "RuntimeError"


async def test_status_says_whether_the_engine_reads_the_mappers_names(client, monkeypatch):
    # The failure no traffic shows: an engine that predates the contract accepts every
    # event and derives nothing from the new names.
    class Old:
        __file__ = "old-engine.py"

    monkeypatch.setattr(service, "load_engine_module", lambda: Old)
    engine = (await client.get("/api/v1/risk/status")).json()["engine"]
    assert engine == {"loaded": True, "file": "old-engine.py", "publishesContract": False}

    class Partial:
        __file__ = "partial-engine.py"
        CONSUMED_SIGNALS = tuple(n for n in (*mapping.GATE_SIGNALS_CONSUMED,
                                             *mapping.SYNTHESISED_SIGNALS) if n != "went_dark")

    monkeypatch.setattr(service, "load_engine_module", lambda: Partial)
    engine = (await client.get("/api/v1/risk/status")).json()["engine"]
    assert engine["publishesContract"] is True
    assert engine["mapperNamesNotConsumed"] == ["went_dark"]


async def test_status_is_behind_the_access_key(client, monkeypatch):
    monkeypatch.setattr(settings, "guard_access_key", "test-secret-key")
    r = await client.get("/api/v1/risk/status", headers={"x-access-key": "wrong"})
    assert r.status_code == 401
    r = await client.get("/api/v1/risk/status", headers={"x-access-key": "test-secret-key"})
    assert r.status_code == 200


# -- the same contract through Postgres (migrations/006) ------------------------------


async def test_pg_dedupes_on_record_id_and_stores_who_the_record_is_about(client, pool):
    hello = gate_record(1)
    ask = gate_record(2, signals=("money_ask",), eventId=hello["eventId"])   # reused eventId
    await _post(client, hello)
    first = await _post(client, ask)
    again = await _post(client, ask, expect=200)
    assert again == {**first, "duplicate": True}
    assert first["derivedTags"] == ["money_ask_no_milestone"]

    rows = await pool.fetch(
        "SELECT record_id, event_id, conversation_key, counterparty_profile_id, "
        "receiver_profile_id, event_ts, derived_tags FROM signal_event ORDER BY event_ts")
    assert [r["record_id"] for r in rows] == [hello["recordId"], ask["recordId"]]
    assert {r["event_id"] for r in rows} == {hello["eventId"]}
    for r in rows:
        assert r["conversation_key"] == PAIR
        assert r["counterparty_profile_id"] == VICTIM       # the human...
        assert r["receiver_profile_id"] == AGENT            # ...not the routing destination
        assert r["event_ts"] is not None
    assert store._jsonb(rows[0]["derived_tags"]) == []
    assert [t["tag"] for t in store._jsonb(rows[1]["derived_tags"])] == ["money_ask_no_milestone"]
    # State is on file under the pair, not under the client's session id.
    assert await pool.fetchval("SELECT count(*) FROM conversation_risk") == 1
    assert await store.PostgresRiskStore().get_conversation_state(PAIR) is not None


async def test_pg_records_without_a_record_id_keep_the_old_dedupe_key(client, pool):
    legacy = gate_record(1, signals=("money_ask",))
    del legacy["recordId"]
    await _post(client, legacy)
    again = await _post(client, legacy, expect=200)
    assert again["duplicate"] is True and again["derivedTags"] == ["money_ask_no_milestone"]
    # The same (sessionId, eventId) under a recordId is a NEW record (contract section 2).
    await _post(client, {**legacy, "recordId": "rec-new"})
    assert await pool.fetchval("SELECT count(*) FROM signal_event") == 2


async def test_pg_a_late_record_is_replayed_from_the_stored_records(client, pool):
    await _post(client, gate_record(2, signals=("money_ask",)))
    late = await _post(client, gate_record(1, signals=("identity_claim",)))
    assert "identity_then_money" in late["derivedTags"]
    prof = await store.PostgresRiskStore().get_profile(SCAM)
    states = prof["state"]["fraudTagStates"]
    assert states["identity_then_money"]["count"] == 1
    assert states["money_ask_no_milestone"]["count"] == 1
    state = await store.PostgresRiskStore().get_conversation_state(PAIR)
    assert state["turns"] == 2 and f"identity_then_money|{SCAM}" in state["fired"]


async def test_pg_concurrent_deliveries_of_one_record_fold_once(pool):
    # dost-talk's retry can overlap the attempt it is retrying.
    record = gate_record(1, signals=("money_ask",))
    outs = await asyncio.gather(*(service.ingest_record(dict(record)) for _ in range(4)))
    assert sorted(o["duplicate"] for o in outs) == [False, True, True, True]
    assert {o["riskTier"] for o in outs} == {outs[0]["riskTier"]}
    assert all(o["derivedTags"] == ["money_ask_no_milestone"] for o in outs)
    assert await pool.fetchval("SELECT count(*) FROM signal_event") == 1
    prof = await store.PostgresRiskStore().get_profile(SCAM)
    assert prof["state"]["fraudTagStates"]["money_ask_no_milestone"]["count"] == 1


async def test_pg_two_victims_in_flight_together_are_both_counted(pool):
    # Different conversations (different locks), one sender: the profile lock is what keeps
    # the second fold from overwriting the first.
    a = gate_record(1, victim="hum.v.1", session="SA", signals=("money_ask",))
    b = gate_record(1, victim="hum.v.2", session="SB", signals=("money_ask",))
    await asyncio.gather(service.ingest_record(a), service.ingest_record(b))
    prof = await store.PostgresRiskStore().get_profile(SCAM)
    assert prof["state"]["fraudTagStates"]["money_ask_no_milestone"]["count"] == 2
    assert await pool.fetchval(
        "SELECT count(DISTINCT counterparty_profile_id) FROM signal_event "
        "WHERE sender_profile_id=$1", SCAM) == 2


async def test_pg_a_legacy_row_and_a_record_id_row_keep_their_own_tags(client, pool):
    # The same (sessionId, eventId) under a recordId and without one are two records and
    # two rows (contract section 2). Each row's derived_tags must stay its own: found by
    # (session_id, event_id) alone, the legacy record's write landed on both rows.
    keyed = gate_record(1, signals=("contact_share",))
    legacy = gate_record(2, signals=("money_ask",), eventId=keyed["eventId"])
    del legacy["recordId"]
    assert (await _post(client, keyed))["derivedTags"] == ["contact_share_pre_milestone"]
    assert (await _post(client, legacy))["derivedTags"] == ["money_ask_no_milestone"]
    rows = await pool.fetch("SELECT record_id, derived_tags FROM signal_event "
                            "WHERE session_id=$1 AND event_id=$2", "S1", keyed["eventId"])
    assert {r["record_id"]: [t["tag"] for t in store._jsonb(r["derived_tags"])] for r in rows} == {
        keyed["recordId"]: ["contact_share_pre_milestone"], None: ["money_ask_no_milestone"]}
    # ...and a redelivery of either is answered with its own tags, not the other row's.
    again = await _post(client, keyed, expect=200)
    assert again["derivedTags"] == ["contact_share_pre_milestone"]
    again = await _post(client, legacy, expect=200)
    assert again["derivedTags"] == ["money_ask_no_milestone"]


async def _insert_pre_006_row(pool, record):
    """A signal_event row exactly as migration 006 leaves one written before it."""
    await pool.execute(
        "INSERT INTO signal_event (session_id, event_id, sender_profile_id, "
        "receiver_profile_id, model_version, verdict, record, conversation_key, created_at) "
        "VALUES ($1,$2,$3,$4,$5,$6,$7::jsonb,$1, now() - interval '3 days')",
        record["sessionId"], record["eventId"], record["srcProfileId"],
        record.get("dstProfileId"), record["modelVersion"], record["verdict"],
        json.dumps(record))


async def test_pg_a_late_record_does_not_rescore_rows_from_before_006(client, pool):
    # RISK-R1 through the real store: the pre-006 rows are found by conversation_key,
    # their derived_tags come back NULL, and a late plain record folds nothing from them.
    for old in (_legacy(1, signals=("identity_claim",)), _legacy(3, signals=("money_ask",)),
                _legacy(4, verdict="reject", category="phishing")):
        await _insert_pre_006_row(pool, old)
    assert await pool.fetchval(
        "SELECT count(*) FROM signal_event WHERE derived_tags IS NULL AND event_ts IS NULL") == 3
    in_order = await _post(client, _legacy(7))
    late = await _post(client, _legacy(2))
    assert metrics.snapshot()["counts"]["replays"] == 1
    assert in_order["derivedTags"] == [] and late["derivedTags"] == []
    assert late["riskTier"] == "none" and late["riskScore"] == 0.0
    assert await store.PostgresRiskStore().get_profile(SCAM) is None
    assert await pool.fetchval("SELECT count(*) FROM review_queue") == 0
    assert store._jsonb(await pool.fetchval(
        "SELECT derived_tags FROM signal_event WHERE event_id='E2'")) == []
    # The state IS rebuilt from every row, old ones included: only the folding is held back.
    state = await store.PostgresRiskStore().get_conversation_state("S-legacy")
    assert state["turns"] == 5 and f"identity_then_money|{SCAM}" in state["fired"]


async def test_pg_the_replay_decision_reads_counts_and_arrival_times(pool):
    # The two store reads RISK-R3 added, against the real SQL.
    pg = store.PostgresRiskStore()

    async def insert(record):
        assert await pg.insert_signal_event(record, conversation_key=PAIR, counterparty=VICTIM,
                                            event_ts=mapping.parse_ts(record["ts"]))

    for n in (1, 2, 3):
        await insert(gate_record(n))
    assert await pg.count_conversation_events(PAIR, 10) == 3
    assert await pg.count_conversation_events(PAIR, 2) == 2          # stops at the limit
    assert await pg.count_conversation_events("pair:nobody", 2) == 0
    ahead = gate_record(4, ts=_iso(datetime.now(UTC) + timedelta(hours=6)))
    await insert(ahead)
    # Unfiltered, the mis-stamped record is the latest; measured against its own arrival
    # it is not, and the latest is the last ordinary record.
    assert await pg.latest_event_ts(PAIR) == mapping.parse_ts(ahead["ts"])
    assert (await pg.latest_event_ts(PAIR, max_ahead=timedelta(minutes=5))
            == mapping.parse_ts(gate_record(3)["ts"]))
    assert (await pg.latest_event_ts(PAIR, max_ahead=timedelta(hours=7))
            == mapping.parse_ts(ahead["ts"]))


async def test_pg_a_record_stamped_ahead_does_not_make_every_later_record_late(client, pool):
    await _post(client, gate_record(1, ts=_iso(datetime.now(UTC) + timedelta(hours=6))))
    for n in (3, 4):
        await _post(client, gate_record(n))
    counts = metrics.snapshot()["counts"]
    assert "recordsLate" not in counts and "replays" not in counts
    await _post(client, gate_record(2))
    counts = metrics.snapshot()["counts"]
    assert (counts["recordsLate"], counts["replays"]) == (1, 1)
