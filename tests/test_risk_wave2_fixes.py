"""Fraud layer wave 2, fix round: one regression test (or more) per review finding
RV2-RISK-01 .. RV2-RISK-11. Each fails against the code the finding was written about.

Same two kinds of test as tests/test_risk_wave2.py: what this service decides runs
against whichever engine is vendored and asserts no exact score; a test that needs a
wave 2 engine name takes the `wave2_engine` fixture. The `test_pg_*` tests run the same
rules through the SQL.
"""
import json
import logging
import types
from datetime import UTC, datetime, timedelta

import pytest

from app.config import settings
from app.risk import mapping, metrics, service, store
from tests import risk_fakes
from tests.risk_fakes import gate_record, pair_key, protection_record, scored_row
from tests.test_risk_wave2 import (
    HIGH,
    MULES,
    PAIR,
    RING,
    SCAM,
    SHARED_VPA,
    VICTIM,
    _age,
    _label,
    _post,
    _queue,
    _report,
    _tier,
    confirmed,
    entity,
    report_body,
    sharing,
    suspects,
)

SELLER = "hum.seller.1"
LINK = mapping.linkage_conversation("1", "vpa", SHARED_VPA["hash"])
VPA_KEY = ("1", "vpa", SHARED_VPA["hash"])


def _counts():
    return metrics.snapshot()["counts"]


def _names(family):
    return metrics.snapshot()["names"].get(family, {})


def _ring_weight(fake_store, profile):
    states = fake_store.prof.get(profile, {}).get("state", {}).get("fraudTagStates", {})
    return states.get(RING, {}).get("w", 0.0)


def _row(fake_store, profile, key=VPA_KEY):
    return fake_store._mem.linkage[(*key, profile)]


def _now_ts(seconds=0):
    """A gate ts `seconds` from the real clock's now (negative = in the past)."""
    when = datetime.now(UTC) + timedelta(seconds=seconds)
    return when.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def mention(n, sender, ident, *, ask=False, **over):
    """A message that names `ident` the way the gate reads a question or somebody
    else's words ("is x@ybl trusted?"): role "mentioned". With `ask`, the same message
    also asks to be paid."""
    over.setdefault("signals", ("money_ask",) if ask else ())
    return sharing(n, sender, {**ident, "role": "mentioned"}, **over)


def asking(n, sender, **over):
    """A message that asks to be paid and names no identifier, in the sender's usual
    conversation (the one `sharing` and `mention` use)."""
    over.setdefault("victim", f"hum.buyer.of.{sender}")
    over.setdefault("session", f"S-{sender}")
    return gate_record(n, sender=sender, signals=("money_ask",), **over)


def _spy(monkeypatch, target, *names):
    """Count the calls of `target`'s async methods `names`; returns the live dict."""
    calls = {}
    for name in names:
        real = getattr(target, name)

        async def counted(*args, _real=real, _name=name, **kwargs):
            calls[_name] = calls.get(_name, 0) + 1
            return await _real(*args, **kwargs)

        monkeypatch.setattr(target, name, counted)
    return calls


def _engine_double(monkeypatch, process_signals):
    """The vendored engine with process_signals replaced by `process_signals(real)`."""
    real = service.load_engine_module()
    double = types.SimpleNamespace(**{k: v for k, v in vars(real).items()
                                      if not k.startswith("__")})
    double.process_signals = process_signals(real)
    monkeypatch.setattr(service, "load_engine_module", lambda: double)
    return double


@pytest.fixture
def retention(monkeypatch):
    monkeypatch.setattr(settings, "risk_retention_days", 180)


# -- RV2-RISK-01: the linkage read is bounded ------------------------------------------


async def test_only_the_kinds_that_can_ring_are_read_back(client, fake_store):
    # Every key on a message is stored (the contract says so). The join used to read
    # them all back on every ingest and tier read, t.me and youtube.com included, and
    # count every account on each.
    link = entity("domain", "t.me")
    for mule in MULES[:4]:
        await _post(client, sharing(1, mule, link, SHARED_VPA))
    assert sum(1 for key in fake_store._mem.linkage if key[1] == "domain") == 4
    rows = await fake_store.linkage_of(MULES[0], since=datetime.now(UTC) - timedelta(days=90),
                                       cap=51)
    assert [(r["hashKind"], r["accounts"]) for r in rows] == [("vpa", 4)]


async def test_a_hash_is_counted_up_to_the_cap_and_no_further(fake_store):
    at = datetime.now(UTC)
    for i in range(40):
        await fake_store.observe_linkage(salt_version="1", hash_kind="vpa", hash="ab" * 8,
                                         profile_id=f"hum.many.{i}", role="own", at=at)
    [row] = await fake_store.linkage_of("hum.many.0", since=at - timedelta(days=1), cap=6)
    assert row["accounts"] == 6
    assert await fake_store.linked_profiles("hum.many.0", [("1", "vpa", "ab" * 8)],
                                            since=at - timedelta(days=1), cap=5) == 5


async def test_a_plain_message_costs_one_linkage_read_and_no_lock(client, fake_store,
                                                                  monkeypatch):
    calls = _spy(monkeypatch, fake_store, "linkage_of", "linked_profiles", "lock",
                 "observe_linkage", "mark_linkage_scored")
    await _post(client, gate_record(1))
    assert calls == {"linkage_of": 1}


async def test_a_tier_read_reads_linkage_once(client, fake_store, monkeypatch):
    for mule in MULES[:3]:
        await _post(client, sharing(1, mule, SHARED_VPA))
    await _tier(client, MULES[0])                    # scored for the ring here
    calls = _spy(monkeypatch, fake_store, "linkage_of", "linked_profiles", "lock")
    assert (await _tier(client, MULES[0]))["linkedAccounts"] == 2
    assert (await _tier(client, "hum.nobody.1"))["linkedAccounts"] == 0
    # One bounded read each. It was two, each a count over every account on every key.
    assert calls == {"linkage_of": 2}


# -- RV2-RISK-02: a ring made around somebody else's identifier ------------------------


async def _seller_history(client, aged, partners=2):
    """The seller has chatted with `partners` buyers before: history of her own, which
    a lead needs to make her the holder of her id (finding W4R-03). The buyers write
    too, and `aged` (FakeStore.age, or _age on the pool) puts all of it three days back,
    before her id is first seen: only people already on the service then count
    (contract W5 section 1, finding W4-I1)."""
    for k in range(partners):
        await _post(client, gate_record(1, sender=f"hum.regular.{k}", victim=SELLER,
                                        session=f"R-{k}"))
        await _post(client, gate_record(2, sender=SELLER, victim=f"hum.regular.{k}",
                                        session=f"R-{k}"))
    await aged(3)


def _aged(fake_store):
    async def aged(days):
        fake_store.age(days)
    return aged


async def test_accounts_that_join_a_holders_identifier_do_not_score_the_holder(
        client, fake_store, wave2_engine):
    # A seller has used her UPI id for ten days, with buyers of her own. Three
    # throwaway accounts paste it as their own. That used to take HER to "elevated" or
    # worse: anyone who has seen an honest account's id could do it.
    await _seller_history(client, _aged(fake_store))
    await _post(client, sharing(1, SELLER, SHARED_VPA))
    fake_store.age(10)
    for burner in MULES[:3]:
        await _post(client, sharing(1, burner, SHARED_VPA))
    body = await _post(client, gate_record(2, sender=SELLER, victim="hum.buyer.x",
                                           session="S-later"))
    assert RING not in body["derivedTags"] and body["riskTier"] == "none"
    assert _ring_weight(fake_store, SELLER) == 0.0
    # Nor is the link "flagged" in what dost-talk reads: that is what puts the
    # linked-accounts notice in front of her buyers (contract W3 section 2). The count
    # itself is the raw one.
    assert (body["linkedAccounts"], body["linkedFlagged"]) == (3, False)
    assert (await _tier(client, SELLER))["linkedFlagged"] is False
    # The accounts that joined are linked to each other and to her. Since contract W5
    # section 1 they are held too, not scored: none of them is suspect of its own.
    assert RING not in _tags(fake_store, MULES[2])
    joined = await _tier(client, MULES[0])
    assert (joined["riskTier"], joined["linkedAccounts"]) == ("none", 3)
    assert _row(fake_store, MULES[0])["held_as"] == service.HELD_NOT_SUSPECT
    # A human is asked about her, with what explains the ring on the item.
    [item] = [i for i in await _queue(client)
              if i["reason"] == "linkage_ring" and i["profileId"] == SELLER]
    assert (item["profileId"], item["conversationKey"]) == (SELLER, LINK)
    [ring] = item["rings"]
    assert (ring["hashKind"], ring["hash"], ring["accounts"]) == ("vpa", SHARED_VPA["hash"], 4)
    assert ring["held"] is True and ring["firstToUseIt"] is True
    assert ring["firstSeen"] < ring["othersFirstSeen"]
    assert item["derivedTags"] == [RING] and item["linkedAccounts"] == 3
    # Once per size: her next message and her next read ask nobody again.
    await _post(client, gate_record(3, sender=SELLER, victim="hum.buyer.x", session="S-later"))
    assert (await _tier(client, SELLER))["riskTier"] == "none"
    assert _names("linkageRingsHeldAs")["holder"] == 1
    # One more account on it is news: the same open item gets the trigger.
    await _post(client, sharing(1, MULES[3], SHARED_VPA))
    assert (await _tier(client, SELLER))["riskTier"] == "none"
    assert _names("linkageRingsHeldAs")["holder"] == 2
    assert len([i for i in await _queue(client)
                if i["reason"] == "linkage_ring" and i["profileId"] == SELLER]) == 1
    assert _row(fake_store, SELLER)["scored_at"] is None


def _tags(fake_store, profile):
    return set(fake_store.prof.get(profile, {}).get("state", {}).get("fraudTagStates", {}))


async def test_a_first_account_under_suspicion_for_something_else_is_not_linked(
        client, fake_store):
    # dost-talk shows the other person a linked-accounts notice when linkedAccounts is 2
    # or more and the tier is not "none". Held but still counted, a seller who was
    # "elevated" for any reason of her own got that notice from three throwaway
    # accounts; the reason here is one her own messages earned.
    await _post(client, sharing(1, SELLER, SHARED_VPA))
    fake_store.age(10)
    fake_store.prof[SELLER] = scored_row(
        service.load_engine_module(), SELLER, outcomes=(),
        signals=(("money_ask_no_milestone", "hum.buyer.a"),
                 ("identity_then_money", "hum.buyer.b")))
    assert (await _tier(client, SELLER))["riskTier"] != "none"
    for burner in MULES[:3]:
        await _post(client, sharing(1, burner, SHARED_VPA))
    read = await _tier(client, SELLER)
    assert read["riskTier"] != "none" and read["linkedFlagged"] is False
    body = await _post(client, sharing(2, SELLER, SHARED_VPA, victim="hum.buyer.x",
                                       session="S-later"))
    # She has no history, so nobody holds the id. Since contract W5 section 1 a ring
    # with no holder scores an account only when it is suspect of its own at scam level
    # (finding W4-I2): an identity claim then an ask is a pattern honest landlords
    # write, so she is held, not scored. Three throwaway accounts that are suspect for
    # nothing of their own make no notice either way (linkedFlagged (b)).
    assert body["linkedFlagged"] is False
    [item] = [i for i in await _queue(client)
              if i["reason"] == "linkage_ring" and i["profileId"] == SELLER]
    assert item["linkedAccounts"] == 3 and item["rings"][0]["held"] is True
    assert item["rings"][0]["heldAs"] == service.HELD_NO_HOLDER
    assert RING not in _tags(fake_store, SELLER)
    # A ring she is in like anybody else (no lead on the others) still links her.
    phone = entity("phone", "9000000007")
    for who in (SELLER, *MULES[3:5]):
        linked = (await _post(client, sharing(4, who, phone, session=f"S4-{who}")))[
            "linkedAccounts"]
    assert linked == 2
    # linkedAccounts is the raw count over both identifiers. Nobody on the phone is
    # suspect of its own at scam level: no notice is due (linkedFlagged, contract W3
    # section 2).
    read = await _tier(client, SELLER)
    assert (read["linkedAccounts"], read["linkedFlagged"]) == (5, False)


ESTABLISHED = "hum.established.1"


async def _poisoned_seller(client, aged):
    """The seller and two throwaway accounts on her id, a minute after an account with
    history of its own (people who were on the service before, `aged`) posted it, and
    the buyer's report that puts her in front of a reviewer. Returns the report's
    review item id.

    That account was first and the others are newcomers next to it: it is the holder.
    Since contract W5 section 1 the ring scores no other account that is not suspect of
    its own at scam level, holder or no holder (finding RW5-01: one bank-transfer offer
    is not enough). In the chat she is reported from she says she is posted at the army
    canteen and asks for the advance in the same breath (authority_with_money, the scam
    class), so the ring scores her. A reviewer who reads the chat may still find her an
    honest landlord who happens to be an officer: that is what "benign" on her own item
    has to undo. Until wave 4 the poisoning was a scam label on a throwaway account's
    item (W4R-01), until wave 5 sock-made history (W4-I1)."""
    for k in range(3):
        await _post(client, gate_record(1, sender=f"hum.pal.{k}", victim=ESTABLISHED,
                                        session=f"E-{k}"))
        await _post(client, gate_record(2, sender=ESTABLISHED, victim=f"hum.pal.{k}",
                                        session=f"E-{k}"))
    await aged(3)
    await _post(client, sharing(1, ESTABLISHED, SHARED_VPA, minute=0))
    await _post(client, gate_record(1, sender=SELLER, victim=VICTIM, session="S1",
                                    signals=("identity_claim",)))
    await _post(client, sharing(2, SELLER, SHARED_VPA, victim=VICTIM, session="S1",
                                signals=("money_ask",)))
    for burner in MULES[:2]:
        await _post(client, sharing(1, burner, SHARED_VPA))
    await _tier(client, SELLER)
    return (await _report(client, report_body(1, reported=SELLER)))["reviewItemId"]


async def test_a_benign_label_takes_the_account_out_of_the_rings_on_its_item(
        client, fake_store, wave2_engine):
    # NEEDS THE WAVE 2 ENGINE. Once the ring is confirmed she IS scored (nothing tells
    # her from them), and "benign" used to leave her there: review_cleared clears a
    # conversation's marks and a ring is not one.
    item_id = await _poisoned_seller(client, _aged(fake_store))
    assert (await _tier(client, SELLER))["riskTier"] != "none"
    assert _ring_weight(fake_store, SELLER) > 0
    # The reviewer sees why: the ring, by kind and salted hash, its size, who was first.
    [item] = [i for i in await _queue(client) if i["id"] == item_id]
    assert [(r["hashKind"], r["hash"], r["accounts"], r["held"]) for r in item["rings"]] == [
        ("vpa", SHARED_VPA["hash"], 4, False)]
    assert item["rings"][0]["conversationKey"] == LINK

    done = await _label(client, item_id, "benign")
    assert done["riskTier"] == "none"
    assert _ring_weight(fake_store, SELLER) == pytest.approx(0.0, abs=0.01)
    assert await _tier(client, SELLER) == {"profileId": SELLER, "riskTier": "none",
                                           "riskScore": done["riskScore"],
                                           "repeatedAcross": [], "linkedAccounts": 0,
                                           "linkedFlagged": False}
    assert _row(fake_store, SELLER)["cleared_at"] is not None
    assert _counts()["linkageRingsCleared"] == 1
    # The label record says which rings it cleared.
    [label] = [r["record"] for r in fake_store.rows if r["record"]["kind"] == "review_label"
               and r["record"]["srcProfileId"] == SELLER]
    assert label["detail"]["clearedRings"] == [
        {"saltVersion": "1", "hashKind": "vpa", "hash": SHARED_VPA["hash"]}]
    # The clear is hers alone: the others are still on the identifier, and still linked
    # to her (held, not scored: none of them is suspect of its own, contract W5).
    burner = await _tier(client, MULES[0])
    assert burner["linkedAccounts"] == 3
    assert _row(fake_store, MULES[0])["cleared_at"] is None
    # And it holds: she uses her own id again, one more account pastes it, nothing.
    await _post(client, sharing(3, SELLER, SHARED_VPA, victim="hum.buyer.y", session="S-y"))
    await _post(client, sharing(1, MULES[3], SHARED_VPA))
    again = await _tier(client, SELLER)
    assert (again["riskTier"], again["linkedAccounts"]) == ("none", 0)
    assert _ring_weight(fake_store, SELLER) == pytest.approx(0.0, abs=0.01)


async def test_a_benign_label_on_a_ring_item_clears_that_ring_even_if_it_has_shrunk(
        client, fake_store):
    # The item was opened for one identifier. By the time it is labelled one of the
    # accounts on it has aged out and it is not a ring today; "benign" is still about
    # that identifier, and has to hold when the next throwaway account brings it back.
    await _seller_history(client, _aged(fake_store))
    await _post(client, sharing(1, SELLER, SHARED_VPA))
    fake_store.age(10)
    for burner in MULES[:2]:
        await _post(client, sharing(1, burner, SHARED_VPA))
    await _tier(client, SELLER)
    [item] = [i for i in await _queue(client)
              if i["reason"] == "linkage_ring" and i["profileId"] == SELLER]
    _row(fake_store, MULES[0])["last_seen"] -= timedelta(days=91)
    # Not a ring today, so nothing links her; the reviewer still sees what was asked.
    [shown] = [i for i in await _queue(client) if i["id"] == item["id"]]
    assert shown["linkedAccounts"] == 0
    assert [(r["conversationKey"], r["accounts"], r["held"]) for r in shown["rings"]] == [
        (LINK, 3, True)]
    assert shown["derivedTags"] == [RING]
    await _label(client, item["id"], "benign")
    assert _row(fake_store, SELLER)["cleared_at"] is not None
    assert _counts()["linkageRingsCleared"] == 1
    for burner in MULES[2:4]:
        await _post(client, sharing(1, burner, SHARED_VPA))
    assert (await _tier(client, SELLER))["riskTier"] == "none"
    assert [i for i in await _queue(client) if i["profileId"] == SELLER] == []
    assert _names("linkageRingsHeldAs")["holder"] == 1


async def test_the_ring_clear_is_offered_to_the_engine_and_done_here_if_it_is_not_taken(
        client, fake_store, wave2_engine, monkeypatch):
    # An engine with no input for "this account is cleared of this identifier" (it
    # does not look at a review_cleared item's detail): the service asks, sees the ring
    # record unchanged, and removes it itself.
    item_id = await _poisoned_seller(client, _aged(fake_store))
    offered = []

    def deaf(real):
        def process_signals(payload, activity=None):
            clears = [s for s in payload["signals"] if s.get("tag") == mapping.REVIEW_CLEARED
                      and isinstance(s.get("detail"), dict) and s["detail"].get("hash")]
            offered.extend(clears)
            kept = [s for s in payload["signals"] if s not in clears]
            return real.process_signals({**payload, "signals": kept}, activity=activity)
        return process_signals

    _engine_double(monkeypatch, deaf)
    done = await _label(client, item_id, "benign")
    # Under "linkage:<hash>" (contract W3 section 2), naming the hash in its detail too.
    assert [(s["conversationId"], s["detail"]) for s in offered] == [
        (f"linkage:{SHARED_VPA['hash']}", {"hashKind": "vpa", "hash": SHARED_VPA["hash"]})]
    assert _counts()["linkageClearsEngineIgnored"] == 1
    assert SHARED_VPA["hash"] not in fake_store.prof[SELLER]["state"].get("linkage", {})
    assert done["riskTier"] == "none" and _ring_weight(fake_store, SELLER) == 0.0


async def test_a_ring_record_the_engine_answered_for_is_left_to_the_engine(
        client, fake_store, wave2_engine, monkeypatch):
    # The other half: an engine that does take the clear marks its own record. The
    # service must then not edit state the engine wrote.
    item_id = await _poisoned_seller(client, _aged(fake_store))

    def hearing(real):
        def process_signals(payload, activity=None):
            out, meta = real.process_signals(payload, activity=activity)
            for s in payload["signals"]:
                digest = (s.get("detail") or {}).get("hash")
                if s.get("tag") == mapping.REVIEW_CLEARED and digest in out["state"].get(
                        "linkage", {}):
                    out["state"]["linkage"][digest]["clearedByDouble"] = True
            return out, meta
        return process_signals

    _engine_double(monkeypatch, hearing)
    await _label(client, item_id, "benign")
    assert _counts().get("linkageClearsEngineIgnored", 0) == 0
    assert SHARED_VPA["hash"] in fake_store.prof[SELLER]["state"]["linkage"]


async def test_a_label_other_than_benign_clears_no_ring(client, fake_store, wave2_engine):
    item_id = await _poisoned_seller(client, _aged(fake_store))
    await _label(client, item_id, "unsure")
    assert _row(fake_store, SELLER)["cleared_at"] is None
    assert (await _tier(client, SELLER))["linkedAccounts"] == 3
    assert _ring_weight(fake_store, SELLER) > 0


# -- RV2-RISK-03: the gate's "mentioned" is the sender's choice of sentence ------------


async def test_a_payment_line_worded_as_a_question_still_joins_the_ring(client, fake_store):
    # "is collect.here@ybl trusted? send the advance there": every such key used to be
    # dropped from the join, so a ring that worded it this way was invisible.
    for mule in MULES[:3]:
        body = await _post(client, mention(1, mule, SHARED_VPA, ask=True))
    assert body["linkedAccounts"] == 2
    assert {(r["role"], r["promoted"]) for r in fake_store._mem.linkage.values()} == {
        ("own", "asked")}
    assert _names("linkageMentionsCounted") == {"asked": 3}


async def test_a_mention_counts_once_the_sender_asks_that_person_for_money(client, fake_store):
    for mule in MULES[:3]:
        first = await _post(client, mention(1, mule, SHARED_VPA))
        assert first["linkedAccounts"] == 0
        assert _row(fake_store, mule)["role"] == "mentioned"
        assert _row(fake_store, mule)["peers"] == [f"hum.buyer.of.{mule}"]
        body = await _post(client, asking(2, mule))
    # The ask carries no identifier at all; it is what makes the earlier one count.
    assert body["linkedAccounts"] == 2
    assert _names("linkageMentionsCounted") == {"asked": 3}
    assert _names("linkageKeysNotJoined") == {"mentioned": 3}


async def test_a_mention_counts_when_the_sender_already_asked_that_person(client, fake_store):
    for mule in MULES[:3]:
        await _post(client, asking(1, mule))
        body = await _post(client, mention(2, mule, SHARED_VPA))
    assert body["linkedAccounts"] == 2
    assert _names("linkageMentionsCounted") == {"asked": 3}


def test_only_a_message_can_be_an_ask():
    # The SQL half (sender_asked) reads messages only; the Python half has to agree, or
    # the two stores promote different rows. A record of another kind that carries the
    # signal (a mode change, a report about the profile) is not the profile asking.
    ask = gate_record(1, signals=("money_ask",))
    assert mapping.asks_for_money(ask)
    assert not mapping.asks_for_money({**ask, "kind": "mode_change"})
    assert not mapping.asks_for_money({**ask, "kind": mapping.KIND_USER_REPORT})
    assert not mapping.asks_for_money(gate_record(1))


async def test_an_ask_to_someone_else_does_not_make_a_mention_count(client, fake_store):
    for mule in MULES[:3]:
        await _post(client, mention(1, mule, SHARED_VPA))
        body = await _post(client, asking(2, mule, victim="hum.other.buyer", session="S-o"))
    assert body["linkedAccounts"] == 0
    assert {r["role"] for r in fake_store._mem.linkage.values()} == {"mentioned"}


async def test_an_identifier_given_to_several_people_is_the_senders_own(client, fake_store):
    assert service.LINKAGE_MENTION_PEERS == 3
    for mule in MULES[:3]:
        for i in range(3):
            body = await _post(client, mention(1, mule, SHARED_VPA,
                                               victim=f"hum.buyer.{i}.of.{mule}",
                                               session=f"S{i}-{mule}"))
    assert body["linkedAccounts"] == 2
    assert _names("linkageMentionsCounted") == {"repeated": 3}
    assert {(r["role"], r["promoted"]) for r in fake_store._mem.linkage.values()} == {
        ("own", "repeated")}
    # Asked of two people is a question asked twice: the plain asker stays out.
    other = entity("phone", "9000000002")
    for mule in MULES[3:6]:
        for i in range(2):
            body = await _post(client, mention(2, mule, other, victim=f"hum.buyer.{i}.of.{mule}",
                                               session=f"S{i}-{mule}"))
    assert body["linkedAccounts"] == 0


async def test_naming_someone_elses_identifier_beside_your_own_is_not_using_it(client,
                                                                               fake_store):
    # "collect.here@ybl is not mine, pay only to mine@ybl": the sender asks for money
    # and names the other id, but gives one of the same kind as its own.
    for i, seller in enumerate(MULES[:3]):
        own = entity("vpa", f"seller.{i}@ybl")
        body = await _post(client, sharing(1, seller, own, {**SHARED_VPA, "role": "mentioned"},
                                           signals=("money_ask",)))
    assert body["linkedAccounts"] == 0
    assert {_row(fake_store, m)["role"] for m in MULES[:3]} == {"mentioned"}
    # The same holds on a later message: its own id of that kind is on file.
    body = await _post(client, mention(2, MULES[0], SHARED_VPA, ask=True))
    assert body["linkedAccounts"] == 0 and _row(fake_store, MULES[0])["role"] == "mentioned"
    assert "asked" not in _names("linkageMentionsCounted")


# -- RV2-RISK-04: which keys the cap keeps ---------------------------------------------


def test_the_cap_keeps_what_can_ring_before_what_cannot():
    links = [{"hashKind": kind, "hash": f"{i:016x}", "role": "own"}
             for i in range(20) for kind in ("domain", "url")]
    vpa = {"hashKind": "vpa", "hash": "f" * 16, "role": "own"}
    phones = [{"hashKind": "phone", "hash": f"{i:016x}", "role": "own"} for i in (1, 2)]
    ordered = mapping.order_linkage_keys([*links, phones[1], vpa, phones[0]],
                                         on_file={("phone", phones[1]["hash"])})
    # What a person is paid on, then where they are reached, then links; among equals
    # the ones this sender already has on file.
    assert ordered[:3] == [vpa, phones[1], phones[0]]
    assert {k["hashKind"] for k in ordered[3:]} == {"domain", "url"}


async def test_padding_a_message_with_links_does_not_push_the_upi_id_out(client, fake_store,
                                                                         caplog):
    # Sixteen pasted links are 32 keys of kinds domain and url, which sort before vpa:
    # the one identifier that mattered was the key the cap dropped.
    def padded(mule):
        links = [entity(kind, f"{mule}.example/{i}") for i in range(16)
                 for kind in ("domain", "url")]
        return sharing(1, mule, *links, SHARED_VPA)

    with caplog.at_level(logging.WARNING, logger="app.risk.service"):
        linked = [(await _post(client, padded(mule)))["linkedAccounts"] for mule in MULES[:3]]
    assert linked == [0, 0, 2]
    assert all((*VPA_KEY, mule) in fake_store._mem.linkage for mule in MULES[:3])
    assert len(fake_store._mem.linkage) == 3 * mapping.LINKAGE_MAX_KEYS_PER_RECORD
    # What was dropped is counted by kind, and the message is named for a human.
    assert _counts()["linkageKeysOverCap"] == 3 and _counts()["linkageRecordsOverCap"] == 3
    dropped = _names("linkageKeysDroppedByKind")
    assert sum(dropped.values()) == 3 and set(dropped) <= {"domain", "url"}
    assert any(MULES[0] in r.getMessage() and "33 identifiers" in r.getMessage()
               for r in caplog.records)


# -- RV2-RISK-06: a late record after the purge ----------------------------------------


async def test_a_late_record_after_a_purge_keeps_the_stages_already_reached(client, fake_store,
                                                                            retention):
    # A deal reached its milestone 200 days ago and the two still talk. The purge
    # deletes the old record; the stored state outlives it. A late record then used to
    # re-fold the conversation from what was left, and the milestone was gone.
    seller, buyer = "hum.regular.seller", "hum.regular.buyer"
    key = pair_key(seller, buyer)
    old = gate_record(1, sender=seller, victim=buyer, session="S-old")
    old["context"]["dealStage"] = "ledger_credit"
    await _post(client, old)
    fake_store.age(200)
    await _post(client, gate_record(2, sender=seller, victim=buyer, session="S-new",
                                    ts=_now_ts(-60)))
    assert "ledger_credit" in fake_store.conv[key]["stages"]
    assert (await service.purge_expired())["deleted"]["signalEvents"] == 1
    assert await fake_store.history_purged(key)
    await _post(client, gate_record(4, sender=seller, victim=buyer, session="S-new",
                                    ts=_now_ts(-20)))
    await _post(client, gate_record(3, sender=seller, victim=buyer, session="S-new",
                                    ts=_now_ts(-40)))                    # the late one
    assert "ledger_credit" in fake_store.conv[key]["stages"]
    assert _counts()["replaysSkippedPurged"] == 1 and "replays" not in _counts()
    # A conversation the purge did not touch is still re-folded.
    await _post(client, gate_record(2, minute=20))
    await _post(client, gate_record(1, minute=10))
    assert _counts()["replays"] == 1


# -- RV2-RISK-07: a ring that stays, a ring that changes hands -------------------------


async def test_a_ring_that_stops_growing_is_still_reported_once_a_day(
        client, fake_store, wave3_engine, clock):
    # NEEDS THE WAVE 3 ENGINE. Wave 2 (RV2-RISK-04): a ring was fed to the engine when it
    # grew and never again. It is still re-reported once per UTC day while its accounts
    # use the identifier; what the engine makes of a ring that has stopped GROWING is the
    # wave 3 rule (contract W3 section 2): it fades on the pattern clock, so two burners
    # that pasted an honest seller's id once do not weigh on her for ever.
    clock(-100)
    await confirmed(fake_store, profiles=MULES[:5])
    for mule in MULES[:3]:
        await _post(client, sharing(1, mule, SHARED_VPA, day=-100))
    await _tier(client, MULES[0])
    fresh = _ring_weight(fake_store, MULES[0])
    assert fresh > 0
    clock(-50)
    for mule in MULES[:3]:
        await _post(client, sharing(2, mule, SHARED_VPA, day=-50, session=f"S2-{mule}"))
    clock(0)
    read = await _tier(client, MULES[0])
    assert read["linkedAccounts"] == 2
    assert _ring_weight(fake_store, MULES[0]) < fresh / 2
    row = _row(fake_store, MULES[0])
    assert row["scored_accounts"] == 3
    assert row["scored_at"].date() == datetime.now(UTC).date()
    # Once per UTC day, not once per read.
    scored = _counts()["linkageRingsScored"]
    await _tier(client, MULES[0])
    await _post(client, gate_record(9, sender=MULES[0], victim="hum.buyer.x", session="S9"))
    assert _counts()["linkageRingsScored"] == scored


async def test_a_mule_whose_burners_are_replaced_is_scored_with_the_new_ones(
        client, fake_store, wave2_engine, clock):
    # NEEDS THE WAVE 2 ENGINE. scored_accounts was a high-water mark: scored at 3 a
    # hundred days ago, the mule was never scored again when two NEW accounts made it
    # a ring of 3 once more. It is also not a "holder" (it was scored with its first
    # ring), although it is older on the identifier than everyone now on it.
    clock(-100)
    await confirmed(fake_store, profiles=MULES[:5])
    for mule in MULES[:3]:
        await _post(client, sharing(1, mule, SHARED_VPA, day=-100))
    await _tier(client, MULES[0])
    fresh = _ring_weight(fake_store, MULES[0])
    assert fresh > 0 and _row(fake_store, MULES[0])["scored_accounts"] == 3
    clock(0)
    assert (await _tier(client, MULES[0]))["linkedAccounts"] == 0     # the others aged out
    await _post(client, sharing(2, MULES[0], SHARED_VPA, session="S2"))
    for burner in MULES[3:5]:
        await _post(client, sharing(1, burner, SHARED_VPA))
    out = await _post(client, gate_record(3, sender=MULES[0], victim="hum.buyer.x",
                                          session="S3"))
    assert RING in out["derivedTags"] and out["linkedAccounts"] == 2
    # Reported to the engine again, as a member: what that weighs is the engine's. The
    # wave 3 engine refreshes a ring only when its SIZE grows, and this one is 3 again
    # with two new accounts in it (reported as a contract question).
    row = _row(fake_store, MULES[0])
    assert row["scored_accounts"] == 3
    assert row["scored_at"].date() == datetime.now(UTC).date()
    assert _counts().get("linkageRingsHeld", 0) == 0
    # Its ring items are those of a SCORED account (contract W3 section 2), not a held one.
    rings = [i for i in await _queue(client) if i["reason"] == "linkage_ring"]
    assert rings and all(i["rings"][0]["held"] is False for i in rings)


# -- RV2-RISK-08: activity is kept, not counted from every message ---------------------


@pytest.fixture
def activities(monkeypatch):
    """The `activity` of every process_signals call the service makes."""
    seen = []

    def spying(real):
        def process_signals(payload, activity=None):
            seen.append(activity)
            return real.process_signals(payload, activity=activity)
        return process_signals

    _engine_double(monkeypatch, spying)
    return seen


async def test_activity_is_read_from_its_own_rows_inside_thirty_days(client, fake_store,
                                                                     wave2_engine, activities,
                                                                     monkeypatch):
    for i in range(3):
        await _post(client, gate_record(1, sender=SCAM, victim=f"hum.buyer.{i}",
                                        session=f"S{i}", signals=("money_ask",)))
    assert activities[-1] == {"conversations30d": 3, "counterparties30d": 3}
    # 31 days on, one new conversation: the three old ones are outside the window.
    fake_store.age(31)
    events = _spy(monkeypatch, fake_store, "conversation_events")
    await _post(client, gate_record(1, sender=SCAM, victim="hum.buyer.9", session="S9",
                                    signals=("money_ask",)))
    assert activities[-1] == {"conversations30d": 1, "counterparties30d": 1}
    # Counted from one row per conversation, never from the records themselves.
    assert set(fake_store._mem.activity) == {
        (SCAM, pair_key(SCAM, f"hum.buyer.{i}")) for i in (0, 1, 2, 9)}
    assert events == {}
    # A record that is not a message is not the account being busy.
    await _post(client, protection_record(3, "mode_change", sender=SCAM, victim="hum.buyer.7",
                                          session="S7"))
    assert len(fake_store._mem.activity) == 4


# -- RV2-RISK-09: a label does not open the next item ----------------------------------


async def test_a_scam_label_opens_no_second_item(client, fake_store, wave2_engine):
    # NEEDS THE WAVE 2 ENGINE. The label takes the account to "high", and reaching
    # "high" opens an item: labelling one item put a new OPEN one for the same profile
    # and conversation in the queue, and the label export doubled when it was labelled.
    item_id = (await _report(client, report_body(1)))["reviewItemId"]
    done = await _label(client, item_id, "scam")
    assert done["riskTier"] in HIGH
    assert await _queue(client) == []
    assert (await client.get("/api/v1/labels")).json()["count"] == 1
    assert len(fake_store._mem.items) == 1
    # A trigger after the label still opens one.
    second = (await _report(client, report_body(2, reporter="hum.victim.2")))["reviewItemId"]
    assert [i["id"] for i in await _queue(client)] == [second] and second != item_id


# -- RV2-RISK-10: the reserved conversation prefix -------------------------------------


async def test_a_report_cannot_be_filed_under_a_linkage_conversation(client, fake_store):
    r = await client.post("/api/v1/reports", json=report_body(1, conversationKey=LINK))
    assert r.status_code == 422, r.text
    assert fake_store.rows == [] and fake_store._mem.reports == {}
    assert fake_store._mem.items == {} and fake_store.prof == {}
    assert _counts()["recordsReservedKeyRefused"] == 1


async def test_a_linkage_conversation_is_never_rebuilt_from_records(fake_store):
    # Its state is built from ring events that are not stored as records; "replayed"
    # from the records on file it would be rebuilt from nothing.
    fake_store.conv[LINK] = {"ring": "state"}
    late = gate_record(1, conversationKey=LINK)
    assert await service._replay(service.load_engine_module(), fake_store, LINK, late) is None
    assert _counts()["replaysSkippedReservedKey"] == 1
    assert fake_store.conv[LINK] == {"ring": "state"}


# -- RV2-RISK-11: what the first suite let through (in-memory half) --------------------


async def test_a_record_stamped_in_the_future_does_not_hold_its_key_in_the_window(client,
                                                                                  fake_store):
    ahead = (datetime.now(UTC) + timedelta(days=30)).isoformat().replace("+00:00", "Z")
    await _post(client, sharing(1, MULES[0], SHARED_VPA, ts=ahead))
    row = _row(fake_store, MULES[0])
    assert row["first_seen"] <= datetime.now(UTC) and row["last_seen"] <= datetime.now(UTC)


async def test_the_activity_window_is_thirty_days(client, fake_store, wave2_engine,
                                                  activities):
    assert service.ACTIVITY_WINDOW == timedelta(days=30)
    await _post(client, gate_record(1, sender=SCAM, victim="hum.buyer.0", session="S0"))
    fake_store.age(29)
    await _post(client, gate_record(1, sender=SCAM, victim="hum.buyer.1", session="S1",
                                    signals=("money_ask",)))
    assert activities[-1] == {"conversations30d": 2, "counterparties30d": 2}
    fake_store.age(2)
    await _tier(client, SCAM)
    await _post(client, gate_record(2, sender=SCAM, victim="hum.buyer.1", session="S1",
                                    signals=("money_ask",), day=1))
    assert activities[-1] == {"conversations30d": 1, "counterparties30d": 1}


# -- the same rules through the SQL ----------------------------------------------------


async def _key_row(pool, profile, kind="vpa"):
    return await pool.fetchrow(
        "SELECT role, promoted, peers, first_seen, last_seen, scored_accounts, scored_at, "
        "held_as, cleared_at FROM linkage_key WHERE profile_id = $1 AND hash_kind = $2",
        profile, kind)


async def _bulk_keys(pool, kind, value, n, *, role="own", prefix="hum.bulk", days_ago=1):
    """`n` accounts on one hash, written straight into the table."""
    await pool.execute(
        "INSERT INTO linkage_key (salt_version, hash_kind, hash, profile_id, role, "
        "first_seen, last_seen) SELECT '1', $1, $2, $3 || '.' || g, $4, "
        "now() - make_interval(days => $5), now() - make_interval(days => $5) "
        "FROM generate_series(1, $6::int) g", kind, value, prefix, role, days_ago, n)


def _since(days=90):
    return datetime.now(UTC) - timedelta(days=days)


async def test_pg_the_linkage_read_is_bounded_and_skips_kinds_that_never_ring(client, pool):
    # RV2-RISK-01. A host half the platform pasted, an id sixty accounts use, and a
    # number forty people only asked about: one read, three bounded answers.
    pg = store.PostgresRiskStore()
    domain, phone = entity("domain", "www.youtube.com"), entity("phone", "9000000003")
    await _bulk_keys(pool, "domain", domain["hash"], 300, prefix="hum.viewer")
    await _bulk_keys(pool, "vpa", SHARED_VPA["hash"], 60, prefix="hum.member", days_ago=5)
    await _bulk_keys(pool, "phone", phone["hash"], 40, role="mentioned", prefix="hum.asker")
    await _bulk_keys(pool, "phone", phone["hash"], 2, prefix="hum.owner")
    await _post(client, sharing(1, SCAM, domain, SHARED_VPA, phone))
    rows = {r["hashKind"]: r for r in await pg.linkage_of(SCAM, since=_since(), cap=6)}
    assert set(rows) == {"vpa", "phone"}                     # the domain row is not read
    assert rows["vpa"]["accounts"] == 6                      # counted to the cap, not to 61
    assert rows["phone"]["accounts"] == 3                    # askers are not in a ring
    assert rows["vpa"]["earliestOther"] < rows["vpa"]["firstSeen"]
    assert await pg.linked_profiles(SCAM, [("1", "vpa", SHARED_VPA["hash"])],
                                    since=_since(), cap=5) == 5
    # `limit` bounds how many of the profile's own keys are read, most recent first.
    assert len(await pg.linkage_of(SCAM, since=_since(), cap=6, limit=1)) == 1
    # Through the service: linkedAccounts saturates, it is not a census.
    assert (await _tier(client, SCAM))["linkedAccounts"] == service.LINKAGE_PUBLIC_ACCOUNTS


async def test_pg_hashes_made_with_different_salts_are_never_joined(client, pool):
    # RV2-RISK-11 (pg_rings_salt_join). Two accounts under salt 1, three under salt 2,
    # one hash string: a ring among the three, and nobody under salt 1 is in it.
    for mule in MULES[:2]:
        await _post(client, sharing(1, mule, SHARED_VPA))
    linked = [(await _post(client, sharing(1, mule, SHARED_VPA, saltVersion="2")))[
        "linkedAccounts"] for mule in MULES[2:5]]
    assert linked == [0, 0, 2]
    assert (await _tier(client, MULES[0]))["linkedAccounts"] == 0
    assert (await _tier(client, MULES[2]))["linkedAccounts"] == 2
    # ...and an account in a ring under each salt is linked to both sets of people.
    await _post(client, sharing(2, MULES[0], SHARED_VPA, saltVersion="2", session="S-v2"))
    await _post(client, sharing(1, MULES[5], SHARED_VPA))
    assert (await _tier(client, MULES[0]))["linkedAccounts"] == 5


async def test_pg_the_count_over_several_rings_keeps_to_each_rings_own_salt(client, pool):
    # The same for the second query (linked_profiles, asked when a profile is in more
    # than one ring): SCAM is in a ring on a UPI id and one on a phone, both under salt
    # 1. Three other accounts use the same UPI hash string under salt 2. They are a ring
    # of their own and nobody SCAM is linked to.
    phone = entity("phone", "9000000005")
    for who in (SCAM, MULES[0], MULES[1]):
        await _post(client, sharing(1, who, SHARED_VPA))
    for who in (SCAM, MULES[1], MULES[2]):
        await _post(client, sharing(2, who, phone, session=f"S2-{who}"))
    for who in MULES[3:6]:
        await _post(client, sharing(1, who, SHARED_VPA, saltVersion="2"))
    assert (await _tier(client, SCAM))["linkedAccounts"] == 3
    assert (await _tier(client, MULES[3]))["linkedAccounts"] == 2


async def test_pg_an_asker_is_not_one_of_the_ring(client, pool):
    # RV2-RISK-11 (pg_rings_role_others). Two owners and somebody asking are a couple.
    for mule in MULES[:2]:
        await _post(client, sharing(1, mule, SHARED_VPA))
    asked = await _post(client, mention(1, VICTIM, SHARED_VPA, victim=MULES[0]))
    assert asked["linkedAccounts"] == 0
    assert (await _tier(client, MULES[0]))["linkedAccounts"] == 0
    third = await _post(client, sharing(1, MULES[2], SHARED_VPA))
    assert third["linkedAccounts"] == 2
    assert (await _tier(client, VICTIM))["linkedAccounts"] == 0
    assert (await _key_row(pool, VICTIM))["role"] == "mentioned"


async def test_pg_accounts_outside_ninety_days_are_not_in_the_ring(client, pool):
    # RV2-RISK-11 (pg_rings_window_others).
    for mule in MULES[:2]:
        await _post(client, sharing(1, mule, SHARED_VPA))
    await _age(pool, 91)
    linked = [(await _post(client, sharing(1, mule, SHARED_VPA)))["linkedAccounts"]
              for mule in MULES[2:5]]
    assert linked == [0, 0, 2]
    assert (await _tier(client, MULES[0]))["linkedAccounts"] == 0


async def test_pg_two_rings_link_each_person_once_owners_only_inside_the_window(client, pool):
    # RV2-RISK-11 (pg_linked_profiles_role, pg_linked_profiles_window). SCAM is in a
    # ring on a UPI id (with mules 1 and 2) and one on a phone (with mules 2 and 3).
    # Mule 4 used the UPI id long ago; the victim only asked about the phone.
    phone = entity("phone", "9000000004")
    await _post(client, sharing(1, MULES[3], SHARED_VPA))
    await pool.execute("UPDATE linkage_key SET first_seen = first_seen - interval '91 days', "
                       "last_seen = last_seen - interval '91 days' WHERE profile_id = $1",
                       MULES[3])
    for who in (SCAM, MULES[0], MULES[1]):
        await _post(client, sharing(1, who, SHARED_VPA))
    for who in (SCAM, MULES[1], MULES[2]):
        await _post(client, sharing(2, who, phone, session=f"S2-{who}"))
    await _post(client, mention(1, VICTIM, phone, victim=SCAM))
    assert (await _tier(client, SCAM))["linkedAccounts"] == 3


async def test_pg_a_mention_beside_an_ask_is_the_senders_own(client, pool):
    # RV2-RISK-03, same message.
    for mule in MULES[:3]:
        body = await _post(client, mention(1, mule, SHARED_VPA, ask=True))
    assert body["linkedAccounts"] == 2
    rows = await pool.fetch("SELECT role, promoted FROM linkage_key")
    assert {(r["role"], r["promoted"]) for r in rows} == {("own", "asked")}


async def test_pg_a_mention_counts_once_the_sender_asks_that_person(client, pool):
    # RV2-RISK-03, the ask comes later (promote_linkage).
    for mule in MULES[:3]:
        await _post(client, mention(1, mule, SHARED_VPA))
        before = await _key_row(pool, mule)
        assert (before["role"], list(before["peers"])) == ("mentioned", [f"hum.buyer.of.{mule}"])
        # An ask to somebody else changes nothing for this identifier.
        await _post(client, asking(2, mule, victim="hum.other.buyer", session="S-o"))
        assert (await _key_row(pool, mule))["role"] == "mentioned"
        body = await _post(client, asking(3, mule))
    assert body["linkedAccounts"] == 2
    after = await _key_row(pool, MULES[0])
    assert (after["role"], after["promoted"]) == ("own", "asked")
    assert _names("linkageMentionsCounted") == {"asked": 3}


async def test_pg_a_mention_counts_when_the_sender_already_asked_that_person(client, pool):
    # RV2-RISK-03, the ask came first (sender_asked, a jsonpath over the stored record).
    pg = store.PostgresRiskStore()
    for mule in MULES[:3]:
        await _post(client, asking(1, mule))
        body = await _post(client, mention(2, mule, SHARED_VPA))
    assert body["linkedAccounts"] == 2
    key = pair_key(MULES[0], f"hum.buyer.of.{MULES[0]}")
    assert await pg.sender_asked(key, MULES[0], since=_since())
    # Not an ask: the other person's, one the gate was not sure of, one outside the
    # window, one in another conversation.
    assert not await pg.sender_asked(key, f"hum.buyer.of.{MULES[0]}", since=_since())
    assert not await pg.sender_asked(key, MULES[0], since=datetime.now(UTC) + timedelta(days=1))
    assert not await pg.sender_asked(pair_key(MULES[0], "hum.else"), MULES[0], since=_since())
    unsure = gate_record(1, sender=MULES[3], victim="hum.buyer.z", session="S-z")
    unsure["signals"].append({"name": "money_ask", "confidence": 0.3, "tier": "text_model",
                              "detail": "", "entities": []})
    await _post(client, unsure)
    assert not mapping.asks_for_money(unsure)
    assert not await pg.sender_asked(pair_key(MULES[3], "hum.buyer.z"), MULES[3],
                                     since=_since())
    body = await _post(client, mention(2, MULES[3], SHARED_VPA, victim="hum.buyer.z",
                                       session="S-z"))
    assert (await _key_row(pool, MULES[3]))["role"] == "mentioned"


async def test_pg_an_identifier_given_to_several_people_is_the_senders_own(client, pool):
    # RV2-RISK-03, repetition (the upsert keeps the peers and promotes at the third).
    for mule in MULES[:3]:
        for i in range(3):
            body = await _post(client, mention(1, mule, SHARED_VPA,
                                               victim=f"hum.buyer.{i}.of.{mule}",
                                               session=f"S{i}-{mule}"))
            row = await _key_row(pool, mule)
            assert len(row["peers"]) == i + 1
            assert (row["role"], row["promoted"]) == (
                ("own", "repeated") if i == 2 else ("mentioned", None))
        # The same person again is not one more person.
        await _post(client, mention(2, mule, SHARED_VPA, victim=f"hum.buyer.0.of.{mule}",
                                    session=f"S0-{mule}"))
        assert len((await _key_row(pool, mule))["peers"]) == 3
    assert body["linkedAccounts"] == 2
    # The gate's own reading replaces the reason: an identifier offered as one's own.
    await _post(client, sharing(3, MULES[0], SHARED_VPA))
    row = await _key_row(pool, MULES[0])
    assert (row["role"], row["promoted"]) == ("own", None)


async def _peers_and_promotion(a_store):
    """A row keeps MAX_LINKAGE_PEERS people and no more (the rules need "this person"
    and "how many", not a history a sender can grow without limit), and promote_linkage
    turns a mention into the sender's own once: a row that is already its own keeps the
    reason it has. Returns the row's peers."""
    key = {"salt_version": "1", "hash_kind": "vpa", "hash": SHARED_VPA["hash"],
           "profile_id": SCAM}
    for i in range(store.MAX_LINKAGE_PEERS + 3):
        role = await a_store.observe_linkage(**key, role="mentioned", at=datetime.now(UTC),
                                             peer=f"hum.peer.{i}")
    assert role == "mentioned"
    assert await a_store.promote_linkage(SCAM, [VPA_KEY], why="asked") == 1
    assert await a_store.promote_linkage(SCAM, [VPA_KEY], why="again") == 0
    [row] = await a_store.linkage_of(SCAM, since=_since(), cap=5)
    assert (row["role"], row["promoted"]) == ("own", "asked")
    return row["peers"]


async def test_a_linkage_row_keeps_a_handful_of_peers_and_promotes_only_mentions():
    peers = await _peers_and_promotion(risk_fakes.FakeStore())
    assert peers == [f"hum.peer.{i}" for i in range(store.MAX_LINKAGE_PEERS)]


async def test_pg_a_linkage_row_keeps_a_handful_of_peers_and_promotes_only_mentions(pool):
    peers = await _peers_and_promotion(store.PostgresRiskStore())
    assert peers == [f"hum.peer.{i}" for i in range(store.MAX_LINKAGE_PEERS)]


async def test_pg_a_holder_is_held_and_a_benign_label_clears_a_ring(client, pool,
                                                                     wave2_engine):
    # RV2-RISK-02, both halves. NEEDS THE WAVE 2 ENGINE.
    async def aged(days):
        await _age(pool, days)
    await _seller_history(client, aged)
    await _post(client, sharing(1, SELLER, SHARED_VPA, victim=VICTIM, session="S1"))
    await _age(pool, 10)
    for burner in MULES[:3]:
        await _post(client, sharing(1, burner, SHARED_VPA))
    held = await _tier(client, SELLER)
    assert (held["riskTier"], held["linkedAccounts"], held["linkedFlagged"]) == (
        "none", 3, False)
    row = await _key_row(pool, SELLER)
    assert row["scored_accounts"] == 4 and row["scored_at"] is None
    [item] = [i for i in await _queue(client)
              if i["reason"] == "linkage_ring" and i["profileId"] == SELLER]
    assert (item["profileId"], item["conversationKey"]) == (SELLER, LINK)
    assert item["rings"][0]["held"] is True and item["rings"][0]["accounts"] == 4
    assert item["linkedAccounts"] == 3                       # the queue shows the ring
    # The accounts that joined are held too (contract W5 section 1: none is suspect of
    # its own), as what the holder's ring makes them.
    assert (await _tier(client, MULES[0]))["riskTier"] == "none"
    joined = await _key_row(pool, MULES[0])
    assert joined["scored_accounts"] == 4 and joined["scored_at"] is None
    assert row["held_as"] == service.HELD_AS_HOLDER
    assert joined["held_as"] == service.HELD_NOT_SUSPECT

    # "benign" on the item that was opened for the ring takes her out of it for good.
    done = await _label(client, item["id"], "benign")
    assert done["riskTier"] == "none" and done["conversationKey"] == LINK
    assert (await _key_row(pool, SELLER))["cleared_at"] is not None
    assert (await _tier(client, SELLER))["linkedAccounts"] == 0
    await _post(client, sharing(1, MULES[3], SHARED_VPA))
    assert (await _tier(client, SELLER)) == {**held, "linkedAccounts": 0}
    assert await _queue(client) == [] or all(
        i["profileId"] != SELLER for i in await _queue(client))
    # The label is a record of its own, under the item's key, never in the ring's state.
    label = await pool.fetchrow("SELECT conversation_key, record FROM signal_event "
                                "WHERE kind = 'review_label'")
    assert label["conversation_key"] == f"review:{item['id']}"
    # The other accounts are still a ring, and she is still one of the people on the id.
    assert (await _tier(client, MULES[0]))["linkedAccounts"] == 4


async def test_pg_a_scored_account_is_cleared_of_its_ring_by_a_benign_label(client, pool,
                                                                            wave2_engine):
    # RV2-RISK-02: no lead on the others and the ring confirmed, so she was scored.
    # NEEDS THE WAVE 2 ENGINE.
    async def aged(days):
        await _age(pool, days)
    item_id = await _poisoned_seller(client, aged)
    assert (await _tier(client, SELLER))["riskTier"] != "none"
    done = await _label(client, item_id, "benign")
    assert done["riskTier"] == "none"
    again = await _tier(client, SELLER)
    assert (again["riskTier"], again["linkedAccounts"]) == ("none", 0)
    assert (await _tier(client, MULES[0]))["linkedAccounts"] == 3
    assert _counts()["linkageRingsCleared"] == 1


async def test_pg_a_hash_past_the_ceiling_still_rings_and_is_asked_about_once(client, pool,
                                                                               monkeypatch):
    # RV2-RISK-05.
    monkeypatch.setattr(service, "LINKAGE_PUBLIC_ACCOUNTS", 3)
    linked = [(await _post(client, sharing(1, mule, SHARED_VPA)))["linkedAccounts"]
              for mule in MULES[:5]]
    assert linked == [0, 0, 2, 3, 3]
    rows = await pool.fetch("SELECT id::text AS id, profile_id, conversation_key, reason, "
                            "evidence FROM review_queue WHERE reason = 'linkage_public_ceiling'")
    assert [(r["profile_id"], r["conversation_key"]) for r in rows] == [(LINK, LINK)]
    pg = store.PostgresRiskStore()
    assert await pg.has_review_item(LINK, LINK)
    assert not await pg.has_review_item(LINK, None) and not await pg.has_review_item(SCAM, LINK)
    # A human answers for the hash: nobody's score moves, nothing is folded.
    done = await _label(client, rows[0]["id"], "scam")
    assert done["riskTier"] == "none" and done["profileId"] == LINK
    assert await pool.fetchval(
        "SELECT count(*) FROM signal_event WHERE kind = 'review_label'") == 0
    assert await pool.fetchval("SELECT count(*) FROM profile_risk WHERE profile_id = $1",
                               LINK) == 0
    # The next account past the line does not reopen the question, and still rings.
    assert (await _post(client, sharing(1, MULES[5], SHARED_VPA)))["linkedAccounts"] == 3
    assert await pool.fetchval("SELECT count(*) FROM review_queue "
                               "WHERE reason = 'linkage_public_ceiling'") == 1
    assert _counts()["linkageHashesPastCeiling"] == 1


async def test_pg_a_late_record_after_a_purge_keeps_the_stages_already_reached(client, pool,
                                                                               retention):
    # RV2-RISK-06.
    seller, buyer = "hum.regular.seller", "hum.regular.buyer"
    key = pair_key(seller, buyer)

    async def stages():
        return json.loads(await pool.fetchval(
            "SELECT state FROM conversation_risk WHERE session_id = $1", key))["stages"]

    old = gate_record(1, sender=seller, victim=buyer, session="S-old")
    old["context"]["dealStage"] = "ledger_credit"
    await _post(client, old)
    await _age(pool, 200)
    await _post(client, gate_record(2, sender=seller, victim=buyer, session="S-new",
                                    ts=_now_ts(-60)))
    assert "ledger_credit" in await stages()
    pg = store.PostgresRiskStore()
    assert not await pg.history_purged(key)
    assert (await service.purge_expired())["deleted"]["signalEvents"] == 1
    assert await pg.history_purged(key) and not await pg.history_purged("pair:unknown")
    marked = await pool.fetchval(
        "SELECT history_purged_at FROM conversation_risk WHERE session_id = $1", key)
    await _post(client, gate_record(4, sender=seller, victim=buyer, session="S-new",
                                    ts=_now_ts(-20)))
    await _post(client, gate_record(3, sender=seller, victim=buyer, session="S-new",
                                    ts=_now_ts(-40)))                    # the late one
    assert "ledger_credit" in await stages()
    assert _counts()["replaysSkippedPurged"] == 1 and "replays" not in _counts()
    # The mark is the time of the FIRST purge that cut the conversation, and it stays.
    await _age(pool, 200)
    await _post(client, gate_record(5, sender=seller, victim=buyer, session="S-new",
                                    ts=_now_ts(-5)))
    assert (await service.purge_expired())["deleted"]["signalEvents"] == 3
    assert await pool.fetchval("SELECT history_purged_at FROM conversation_risk "
                               "WHERE session_id = $1", key) == marked


async def test_pg_a_live_ring_is_scored_again_on_a_later_day_at_the_size_it_has(client, pool,
                                                                                wave2_engine):
    # RV2-RISK-07. NEEDS THE WAVE 2 ENGINE.
    await suspects(pool, *MULES[:4])
    for mule in MULES[:4]:
        await _post(client, sharing(1, mule, SHARED_VPA))
    first = await _key_row(pool, MULES[3])
    assert first["scored_accounts"] == 4 and first["scored_at"] is not None
    scored = _counts()["linkageRingsScored"]
    # The same day: nothing to do, however often the account is seen.
    await _tier(client, MULES[3])
    assert _counts()["linkageRingsScored"] == scored
    # A day later one member has not been seen for 90 days: scored again, at 3.
    await _age(pool, 1)
    await pool.execute("UPDATE linkage_key SET last_seen = last_seen - interval '91 days' "
                       "WHERE profile_id = $1", MULES[0])
    read = await _tier(client, MULES[3])
    assert read["linkedAccounts"] == 2 and read["riskTier"] != "none"
    assert _counts()["linkageRingsScored"] == scored + 1
    row = await _key_row(pool, MULES[3])
    assert row["scored_accounts"] == 3 and row["scored_at"] > first["scored_at"]
    await _tier(client, MULES[3])
    assert _counts()["linkageRingsScored"] == scored + 1


async def test_pg_activity_is_one_row_per_conversation_written_at_most_hourly(client, pool):
    # RV2-RISK-08: the row says "wrote here within the window"; a chatty conversation
    # must not rewrite it, and the index on it, with every message.
    pg = store.PostgresRiskStore()
    await _post(client, gate_record(1, sender=SCAM, victim=None, session="S-a"))
    key = "session:S-a"
    first = await pool.fetchrow("SELECT xmin::text AS version, counterparty_profile_id, "
                                "last_message_at FROM profile_activity")
    assert first["counterparty_profile_id"] is None
    await pg.note_activity(profile_id=SCAM, conversation_key=key, counterparty=None)
    assert await pool.fetchval("SELECT xmin::text FROM profile_activity") == first["version"]
    # Learning who the other person is does write.
    await pg.note_activity(profile_id=SCAM, conversation_key=key, counterparty=VICTIM)
    assert await pool.fetchval("SELECT counterparty_profile_id FROM profile_activity") == VICTIM
    # So does a message after the grain: the row moves forward.
    await pool.execute("UPDATE profile_activity SET last_message_at = last_message_at "
                       "- interval '2 hours'")
    await pg.note_activity(profile_id=SCAM, conversation_key=key, counterparty=None)
    row = await pool.fetchrow("SELECT counterparty_profile_id, last_message_at "
                              "FROM profile_activity")
    assert row["last_message_at"] >= first["last_message_at"]
    assert row["counterparty_profile_id"] == VICTIM          # a NULL never erases a name
    assert await pool.fetchval("SELECT count(*) FROM profile_activity") == 1
    assert await pg.activity_of(SCAM, since=_since(30)) == {
        "conversations30d": 1, "counterparties30d": 1}


async def test_pg_a_report_cannot_be_filed_under_a_linkage_conversation(client, pool):
    # RV2-RISK-10.
    r = await client.post("/api/v1/reports", json=report_body(1, conversationKey=LINK))
    assert r.status_code == 422, r.text
    for table in ("user_report", "review_queue", "signal_event", "conversation_risk",
                  "profile_risk"):
        assert await pool.fetchval(f"SELECT count(*) FROM {table}") == 0, table


async def test_pg_the_purge_keeps_the_other_persons_records_of_a_reviewed_conversation(
        client, pool, retention):
    # RV2-RISK-11 (pg_purge_events_conversation). The item is about SCAM; the victim's
    # own messages in that conversation are half of what the reviewer reads.
    await _post(client, gate_record(1))
    await _post(client, gate_record(2, sender=VICTIM, victim=SCAM))
    await _post(client, gate_record(1, sender=VICTIM, victim="hum.friend.1", session="S-f"))
    await _report(client, report_body(1))
    await _age(pool, 400)
    assert (await service.purge_expired())["deleted"]["signalEvents"] == 1
    left = await pool.fetch("SELECT sender_profile_id, conversation_key, kind FROM signal_event")
    assert sorted((r["sender_profile_id"], r["kind"]) for r in left) == [
        (SCAM, "message"), (SCAM, "user_report"), (VICTIM, "message")]
    assert {r["conversation_key"] for r in left} == {PAIR}


async def test_pg_an_item_about_a_conversation_keeps_no_linkage_rows(client, pool, retention):
    # RV2-RISK-01 kept the reviewed account's rows and its ring-mates'; contract W3
    # section 5 narrows an open item to ITS conversation (or identifier, for a linkage
    # item). A report's item is about a chat: no linkage row is held back for it.
    link = entity("domain", "www.youtube.com")
    await _post(client, sharing(1, SCAM, SHARED_VPA, link, victim=VICTIM, session="S1"))
    await _post(client, sharing(1, MULES[0], SHARED_VPA))
    await _post(client, sharing(1, MULES[1], link))
    await _report(client, report_body(1))
    await _age(pool, 400)
    assert (await service.purge_expired())["deleted"]["linkageKeys"] == 4
    assert await pool.fetchval("SELECT count(*) FROM linkage_key") == 0


async def test_pg_the_purge_keeps_every_row_of_a_hash_a_human_is_being_asked_about(
        client, pool, retention, monkeypatch):
    # RV2-RISK-05: the open item is about the hash, so the hash's rows are its evidence.
    monkeypatch.setattr(service, "LINKAGE_PUBLIC_ACCOUNTS", 3)
    for mule in MULES[:4]:
        await _post(client, sharing(1, mule, SHARED_VPA))
    await _post(client, sharing(1, "hum.unrelated.1", entity("phone", "9111111111")))
    item_id = await pool.fetchval("SELECT id::text FROM review_queue "
                                  "WHERE reason = 'linkage_public_ceiling'")
    await _age(pool, 400)
    assert (await service.purge_expired())["deleted"]["linkageKeys"] == 1
    assert await pool.fetchval("SELECT count(*) FROM linkage_key WHERE hash_kind='vpa'") == 4
    await _label(client, item_id, "benign")
    # The accounts the ring scored have linkage_ring items about the same identifier
    # (contract W3 section 2): each holds the hash's rows as well, until it is closed.
    await _age(pool, 181)
    first = (await service.purge_expired())["deleted"]
    assert (first["linkageKeys"], first["reviewItems"]) == (0, 1)
    rest = [r["id"] for r in await pool.fetch(
        "SELECT id::text AS id FROM review_queue WHERE status = 'OPEN'")]
    assert rest and all(r["reason"] == "linkage_ring" for r in await pool.fetch(
        "SELECT reason FROM review_queue WHERE status = 'OPEN'"))
    for open_id in rest:
        await _label(client, open_id, "unsure")
    await _age(pool, 181)
    out = (await service.purge_expired())["deleted"]
    assert (out["linkageKeys"], out["reviewItems"]) == (4, len(rest))


async def test_pg_labels_since_is_a_lower_bound(client, pool):
    # RV2-RISK-11 (pg_labels_since).
    first = (await _report(client, report_body(1)))["reviewItemId"]
    await _label(client, first, "unsure")
    await _age(pool, 2)
    second = (await _report(client, report_body(2, reporter="hum.victim.2")))["reviewItemId"]
    await _label(client, second, "unsure")
    since = (datetime.now(UTC) - timedelta(days=1)).isoformat()
    r = await client.get("/api/v1/labels", params={"since": since})
    assert [lb["id"] for lb in r.json()["labels"]] == [second]
    everything = (await client.get("/api/v1/labels")).json()["labels"]
    assert [lb["id"] for lb in everything] == [first, second]            # oldest first


async def test_pg_open_items_are_listed_highest_score_first(client, pool):
    # RV2-RISK-11 (pg_queue_order): the mild account is reported first, the worse one
    # after it, and the queue lists by score, not by age.
    await store.PostgresRiskStore().put_profile(
        "hum.worse.1", **scored_row(service.load_engine_module(), "hum.worse.1"))
    await _report(client, report_body(1, reported="hum.mild.1"))
    await _report(client, report_body(2, reported="hum.worse.1"))
    assert [i["profileId"] for i in await _queue(client)] == ["hum.worse.1", "hum.mild.1"]
    r = await client.get("/api/v1/review-queue", params={"limit": 1})
    assert [i["profileId"] for i in r.json()["items"]] == ["hum.worse.1"]


async def test_pg_an_open_item_keeps_a_bounded_number_of_triggers(pool):
    # RV2-RISK-11 (pg_triggers_cap): an account that keeps tripping the same item must
    # not grow one row without limit.
    pg = store.PostgresRiskStore()
    ids = {await pg.open_review_item(profile_id=SCAM, conversation_key=PAIR, session_id="S1",
                                     reason=f"trigger-{i}", risk_score=float(i), evidence={})
           for i in range(store.MAX_TRIGGERS + 7)}
    assert len(ids) == 1
    item = await pg.get_review_item(ids.pop())
    assert len(item["triggers"]) == store.MAX_TRIGGERS
    assert item["triggers"][0]["reason"] == "trigger-0"
    assert item["risk_score"] == float(store.MAX_TRIGGERS + 6)          # the score is current


async def test_pg_a_label_the_engine_refuses_leaves_the_item_open(client, pool, monkeypatch):
    # RV2-RISK-11 (svc_label_rollback): closing the item and folding the label are one
    # transaction. An item closed with a label no score ever saw would be ground truth
    # in the export that the engine was never told.
    item_id = (await _report(client, report_body(1)))["reviewItemId"]
    real = service._ingest_record

    async def refusing(record):
        if record.get("kind") == mapping.KIND_REVIEW_LABEL:
            return {"error": {"message": "engine rejected input", "willRetry": False}}
        return await real(record)

    monkeypatch.setattr(service, "_ingest_record", refusing)
    await _label(client, item_id, "scam", expect=422)
    row = await pool.fetchrow("SELECT status, label, decided_at FROM review_queue")
    assert (row["status"], row["label"], row["decided_at"]) == ("OPEN", None, None)
    assert (await client.get("/api/v1/labels")).json()["count"] == 0
    assert _names("engineErrorsBy") == {"label": 1}
    # Nothing is stuck: the same label goes through once the engine takes it.
    monkeypatch.setattr(service, "_ingest_record", real)
    assert (await _label(client, item_id, "scam"))["label"] == "scam"
