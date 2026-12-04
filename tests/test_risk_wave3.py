"""Fraud layer wave 3: the risk service's side of CONTRACT-W3 (sections 1, 2, 3 and 5).

The wave 2 integration showed cheap attacks on honest accounts. Each one is reproduced
here first, as the attacker ran it, and then held to the rule that stops it:
  - W2-I1  three throwaway accounts report an honest seller to "high";
  - W2-I3  accounts "elevated" by their own scam report their victim, and from then on
           HER reports were the ones not counted;
  - W2-I2  two burners paste a seller's UPI id and she is scored as a ring, with a
           linked-accounts notice shown to her buyers;
  - W2-I6  an unworked review queue held every record of every reported account past
           the retention period, for ever.
Then the rest of section 5: queue order by current score, body caps, status keys.

Same two kinds of test as the earlier waves: what this service decides (weights, who is
scored, who is held, what is kept) runs against whichever engine is vendored and asserts
no exact score; what the wave 3 ENGINE makes of it takes the `wave3_engine` fixture,
which FAILS with the missing behaviour in its message until vendor/engine.py is the
wave 3 engine. Never a skip.
"""
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from app import main
from app.config import settings
from app.risk import mapping, metrics, service, store
from app.routes import signals as signals_route
from tests.risk_fakes import gate_record, pair_key, scored_row
from tests.test_risk_wave2 import (
    HIGH,
    MULES,
    REPORTED,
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
    suspect_row,
)
from tests.test_risk_wave2_fixes import _engine_double, _ring_weight

SELLER = "hum.seller.1"
LINK = mapping.linkage_conversation("1", "vpa", SHARED_VPA["hash"])
BURNERS = [f"hum.burner.{i}" for i in range(1, 7)]
GANG = [f"hum.gang.{i}" for i in range(1, 4)]
FLOOR = round(service.REPORTER_WEIGHT_FLOOR, 4)


def _counts():
    return metrics.snapshot()["counts"]


def _tags(fake_store, profile):
    return set(fake_store.prof.get(profile, {}).get("state", {}).get("fraudTagStates", {}))


def own_elevated_row(profile):
    """A profile_risk row "elevated" by the account's OWN behaviour, as the wave 2 tests
    seed it (suspect_row): an official persona with an ask, and an ask with no deal
    behind it, to two buyers. Scam level since contract W5 section 1, so that a ring
    with no holder scores it."""
    return suspect_row(profile)


def reports_only_row(profile, n=3):
    """A row whose tier comes from reports alone: `n` counterparties reported it."""
    return scored_row(service.load_engine_module(), profile, outcomes=(),
                      signals=tuple((REPORTED, f"hum.reporter.of.{profile}.{i}")
                                    for i in range(n)))


async def _chat(client, sender, n_conversations, *, n=1):
    """`sender` writes one plain message in each of `n_conversations` conversations."""
    for i in range(n_conversations):
        await _post(client, gate_record(n, sender=sender, victim=f"hum.friend.{sender}.{i}",
                                        session=f"S-{sender}-{i}"))


def _spy_engine(monkeypatch):
    """Every payload the service hands process_signals, in order."""
    payloads = []

    def wrap(real):
        def process_signals(data, *args, **kwargs):
            payloads.append(data)
            return real.process_signals(data, *args, **kwargs)
        return process_signals

    _engine_double(monkeypatch, wrap)
    return payloads


def _scored(fake_store, body):
    """Was the report counted? Kept out of the route's answer on purpose (an account
    under suspicion must not learn its reports do not count), so read from the store."""
    return next(r["scored"] for r in fake_store._mem.reports.values()
                if r["review_item_id"] == body["reviewItemId"]
                and r["report_id"] == body["_id"])


async def _report_as(client, body):
    """_report, with the reportId kept on the answer for _scored."""
    return {**await _report(client, body), "_id": body["reportId"]}


def _items(queue, *, reason=None, profile=None):
    return [i for i in queue if (reason is None or i["reason"] == reason)
            and (profile is None or i["profileId"] == profile)]


# -- section 1: reporterWeight (finding W2-I1) -----------------------------------------


@pytest.mark.parametrize(("age_days", "conversations", "labelled", "benign", "weight"), [
    (None, 0, 0, 0, FLOOR),           # never seen sending anything: the floor
    (0, 0, 0, 0, FLOOR),              # a zero-day account with no other conversation
    (30, 5, 0, 0, 1.0),               # a month on the service and five other chats
    (300, 50, 0, 0, 1.0),             # capped at 1
    (15, 0, 0, 0, 0.5),               # half the age, no conversations: history 1/4
    (30, 5, 1, 1, 0.5),               # one report found benign halves the next
    (30, 5, 3, 3, 0.25),
    (30, 5, 4, 0, 1.0),               # reports found right cost nothing
    (None, 0, 1, 1, 0.1667),          # a throwaway account found wrong once
])
def test_the_reporter_weight_formula(age_days, conversations, labelled, benign, weight):
    age = None if age_days is None else timedelta(days=age_days)
    assert service.reporter_weight(age=age, conversations=conversations, labelled=labelled,
                                   benign=benign) == weight


def test_a_zero_history_reporter_weighs_at_most_a_third():
    # Contract W3 section 1: "at most 0.34", so that three of them count as one
    # established reporter.
    floor = service.reporter_weight(age=None, conversations=0, labelled=0, benign=0)
    assert floor <= 0.34
    assert 3 * floor == pytest.approx(
        service.reporter_weight(age=timedelta(days=30), conversations=5, labelled=0,
                                benign=0), abs=0.001)


async def test_attack_w2_i1_three_throwaway_reporters_each_weigh_a_third(
        client, fake_store, monkeypatch):
    # The attack: three accounts made for the purpose, each reporting an honest seller
    # once from a chat of its own. Each report used to count in full.
    payloads = _spy_engine(monkeypatch)
    await _chat(client, SELLER, 2)
    for burner in BURNERS[:3]:
        body = await _report_as(client, report_body(1, reporter=burner, reported=SELLER))
        assert _scored(fake_store, body) is True       # counted, for what it is worth
    stored = [r for r in fake_store._mem.reports.values()
              if r["reported_profile_id"] == SELLER]
    assert len(stored) == 3 and {r["reporter_weight"] for r in stored} == {FLOOR}
    # On the internal record the report is replayed from, and on what the engine got.
    records = [r for r in fake_store.events if r.get("kind") == mapping.KIND_USER_REPORT]
    assert {r["detail"]["reporterWeight"] for r in records} == {FLOOR}
    sent = [item for p in payloads for item in p["signals"]
            if (item.get("tag") or item.get("name")) in ("user_report", REPORTED)]
    assert len(sent) == 3
    assert {item["detail"]["reporterWeight"] for item in sent} == {FLOOR}
    # And a reviewer sees it: what each report counted for.
    for item in _items(await _queue(client), reason="report", profile=SELLER):
        assert [r["reporterWeight"] for r in item["reports"]] == [FLOOR]


async def test_the_chat_a_throwaway_account_reports_from_is_not_its_history(
        client, fake_store):
    # A burner that writes a few messages in the chat it then reports from has one
    # conversation: the one it reports. That is the one thing any throwaway account has.
    for n in range(1, 4):
        await _post(client, gate_record(n, sender=BURNERS[0], victim=SELLER, session="S-b"))
    await _report(client, report_body(1, reporter=BURNERS[0], reported=SELLER))
    [stored] = fake_store._mem.reports.values()
    assert stored["reporter_weight"] == FLOOR


async def test_an_established_reporter_counts_in_full(client, fake_store):
    await _chat(client, VICTIM, 5)
    fake_store.age(31)
    await _report(client, report_body(1))
    [stored] = fake_store._mem.reports.values()
    assert stored["reporter_weight"] == 1.0


async def test_reports_a_reviewer_found_benign_weigh_the_next_one_down(client, fake_store):
    await _chat(client, VICTIM, 5)
    fake_store.age(31)
    first = await _report(client, report_body(1, reported="hum.honest.1"))
    await _label(client, first["reviewItemId"], "benign")
    await _report(client, report_body(2, reported="hum.honest.2"))
    weights = {r["reported_profile_id"]: r["reporter_weight"]
               for r in fake_store._mem.reports.values()}
    assert weights == {"hum.honest.1": 1.0, "hum.honest.2": 0.5}


async def test_an_expired_item_says_nothing_about_its_reporter(client, fake_store):
    # Nobody looked at an item that expired: it is not a report found benign.
    await _chat(client, VICTIM, 5)
    fake_store.age(31)
    await _report(client, report_body(1, reported="hum.honest.1"))
    fake_store.age(61)
    assert (await service.expire_review_items())["expired"] == 1
    await _report(client, report_body(2, reported="hum.honest.2"))
    weights = [r["reporter_weight"] for r in fake_store._mem.reports.values()]
    assert weights == [1.0, 1.0]


async def test_attack_w2_i1_the_report_flood_stays_below_high(client, fake_store,
                                                              wave3_engine):
    # NEEDS THE WAVE 3 ENGINE. The flood that took an honest seller to "high" in
    # wave 2: three zero-history accounts, one report each.
    await _chat(client, SELLER, 2)
    for burner in BURNERS[:3]:
        body = await _report(client, report_body(1, reporter=burner, reported=SELLER))
        assert body["riskTier"] not in HIGH
    assert (await _tier(client, SELLER))["riskTier"] not in HIGH
    # Even three established reporters only add up to "elevated" without anything of
    # her own behind them (contract W3: reports never reach "high" on their own).
    for i, reporter in enumerate(("hum.est.1", "hum.est.2", "hum.est.3")):
        await _chat(client, reporter, 5, n=10 + i)
    fake_store.age(31)
    for reporter in ("hum.est.1", "hum.est.2", "hum.est.3"):
        await _report(client, report_body(2, reporter=reporter, reported=SELLER))
    assert (await _tier(client, SELLER))["riskTier"] not in HIGH
    # A human is asked about every one of them.
    assert len(_items(await _queue(client), reason="report", profile=SELLER)) == 6


async def test_three_throwaway_reports_weigh_no_more_than_one_established_one(
        client, fake_store, wave3_engine):
    # NEEDS THE WAVE 3 ENGINE (it scales a report by its reporterWeight).
    await _chat(client, "hum.est.1", 5)
    fake_store.age(31)
    await _report(client, report_body(1, reporter="hum.est.1", reported="hum.target.a"))
    for burner in BURNERS[:3]:
        await _report(client, report_body(1, reporter=burner, reported="hum.target.b"))
    one = (await _tier(client, "hum.target.a"))["riskScore"]
    three = (await _tier(client, "hum.target.b"))["riskScore"]
    assert 0 < three <= one
    # And one throwaway report weighs less than one established report.
    await _report(client, report_body(1, reporter=BURNERS[3], reported="hum.target.c"))
    assert (await _tier(client, "hum.target.c"))["riskScore"] < one


async def test_attack_a_cleared_account_reflooded_by_new_reporters_stays_below_high(
        client, fake_store, wave3_engine):
    # NEEDS THE WAVE 3 ENGINE. A reviewer cleared her; the attackers come back with
    # fresh accounts. Reports before the clearing are void, and new ones inside 30 days
    # count only when her own behaviour backs them (contract W3 section 1).
    await _chat(client, SELLER, 2)
    items = [(await _report(client, report_body(1, reporter=b, reported=SELLER)))[
        "reviewItemId"] for b in BURNERS[:3]]
    for item_id in items:
        await _label(client, item_id, "benign")
    assert (await _tier(client, SELLER))["riskTier"] == "none"
    for burner in BURNERS[3:6]:
        body = await _report(client, report_body(1, reporter=burner, reported=SELLER))
        assert body["riskTier"] not in HIGH
    assert (await _tier(client, SELLER))["riskTier"] not in HIGH


# -- section 1: retaliation (finding W2-I3) --------------------------------------------


async def test_attack_w2_i3_a_gang_elevated_by_its_own_scam_reports_its_victim(
        client, fake_store):
    # The attack: three accounts "elevated" for an identity claim and an ask report the
    # buyer who would not pay. Wave 2 counted those reports (only "high" reporters were
    # retaliating), took her to "high", and from then on HER reports were not counted.
    for member in GANG:
        fake_store.prof[member] = own_elevated_row(member)
        assert (await _tier(client, member))["riskTier"] != "none"
    for member in GANG:
        body = await _report_as(client, report_body(1, reporter=member, reported=VICTIM))
        assert _scored(fake_store, body) is False and body["riskTier"] == "none"
    stored = {r["reporter_profile_id"]: r["not_scored_reason"]
              for r in fake_store._mem.reports.values()}
    assert stored == {member: "reporter_elevated" for member in GANG}
    assert REPORTED not in _tags(fake_store, VICTIM)
    # Recorded and in front of a human all the same.
    items = _items(await _queue(client), reason="report", profile=VICTIM)
    assert len(items) == 3
    assert {r["notScoredReason"] for i in items for r in i["reports"]} == {"reporter_elevated"}
    # Her own report against one of them counts.
    mine = await _report_as(client, report_body(2, reporter=VICTIM, reported=GANG[0]))
    assert _scored(fake_store, mine) is True


async def test_a_tier_from_reports_alone_never_switches_off_the_accounts_own_reports(
        client, fake_store):
    # Reports about her put her above "none". That is what other people say about her,
    # not anything she did: her own reports still count.
    fake_store.prof[VICTIM] = reports_only_row(VICTIM)
    assert (await _tier(client, VICTIM))["riskTier"] != "none"
    body = await _report_as(client, report_body(1))
    assert _scored(fake_store, body) is True
    [stored] = [r for r in fake_store._mem.reports.values()
                if r["reporter_profile_id"] == VICTIM]
    assert stored["not_scored_reason"] is None


async def test_a_ring_alone_never_switches_off_the_accounts_own_reports(
        client, fake_store, wave2_engine):
    # Same for a ring: three accounts on one identifier at the same instant, each
    # labelled scam on its ring item by a reviewer (contract W4 section 2), are all
    # ring-scored, none of them for anything it did.
    await confirmed(fake_store, profiles=(VICTIM, *MULES[:2]))
    for who in (VICTIM, *MULES[:2]):
        await _post(client, sharing(1, who, SHARED_VPA))
    standing = await _tier(client, VICTIM)
    assert standing["riskTier"] != "none" and RING in _tags(fake_store, VICTIM)
    body = await _report_as(client, report_body(1))
    assert _scored(fake_store, body) is True


async def test_a_reporter_with_a_tag_of_its_own_in_the_conversation_is_not_scored(
        client, fake_store, clock):
    # A month ago it claimed to be somebody it is not and asked for money in this chat.
    # Its tier has faded since; the chat has not: it is no witness to that chat.
    clock(-30)
    asked = await _post(client, gate_record(1, sender=SCAM, victim=VICTIM, day=-30,
                                            signals=("identity_claim", "money_ask")))
    assert "authority_with_money" in asked["derivedTags"]
    clock(0)
    assert (await _tier(client, SCAM))["riskTier"] == "none"
    body = await _report_as(client, report_body(1, reporter=SCAM, reported=VICTIM))
    assert _scored(fake_store, body) is False
    [stored] = fake_store._mem.reports.values()
    assert stored["not_scored_reason"] == "reporter_tagged_in_conversation"
    # Its report from a chat where it did nothing of the kind counts.
    other = await _report_as(client, report_body(2, reporter=SCAM, reported="hum.other.1"))
    assert _scored(fake_store, other) is True


async def test_being_reported_first_is_not_a_tag_of_the_reporters_own(client, fake_store):
    # The retaliation the other way round: the scammer reports first, so the victim
    # carries reported_by_counterparty in the very chat she then reports from. What
    # someone else said about her there is not something she did.
    await _report(client, report_body(1, reporter=SCAM, reported=VICTIM))
    assert REPORTED in _tags(fake_store, VICTIM)
    body = await _report_as(client, report_body(2, reporter=VICTIM, reported=SCAM))
    assert _scored(fake_store, body) is True


# -- section 2: ring poisoning (finding W2-I2) -----------------------------------------


async def _poison(client, holder=SELLER, burners=BURNERS[:2]):
    """The attack: the seller shares her UPI id with a buyer; minutes later, the same
    day, throwaway accounts paste it as their own. No lead time at all."""
    await _post(client, sharing(1, holder, SHARED_VPA, victim=VICTIM, session="S1"))
    for minute, burner in enumerate(burners, start=5):
        await _post(client, sharing(1, burner, SHARED_VPA, minute=minute))


async def test_attack_w2_i2_a_zero_day_holder_is_not_ring_scored(client, fake_store,
                                                                 wave2_engine):
    # Wave 2 held a holder only with a 7-day lead: two burners pasting a new seller's
    # id scored her "elevated" and showed her buyers a linked-accounts notice.
    await _poison(client)
    read = await _tier(client, SELLER)
    assert read["riskTier"] == "none" and RING not in _tags(fake_store, SELLER)
    # The raw count stays (contract W3 section 2); what warns anyone is linkedFlagged.
    assert (read["linkedAccounts"], read["linkedFlagged"]) == (2, False)
    body = await _post(client, gate_record(2, sender=SELLER, victim=VICTIM))
    assert RING not in body["derivedTags"]
    assert (body["linkedAccounts"], body["linkedFlagged"]) == (2, False)
    # A human is asked about her instead.
    [item] = _items(await _queue(client), reason="linkage_ring", profile=SELLER)
    assert item["conversationKey"] == LINK and item["rings"][0]["held"] is True


async def test_the_burners_are_held_too_and_each_has_an_item(client, fake_store,
                                                             wave2_engine):
    # A zero-day seller with one conversation cannot be shown to be the holder, so
    # since contract W4 section 2 nobody on the identifier is ring-scored: the burners,
    # suspect for nothing of their own, are held like her until a reviewer confirms the
    # ring. Wave 3 scored them, which made the scheme pay as soon as one burner was a
    # scam account of its own (finding W3-I2).
    await _poison(client)
    await _tier(client, SELLER)
    for burner in BURNERS[:2]:
        read = await _tier(client, burner)
        assert RING not in _tags(fake_store, burner) and read["riskTier"] == "none"
        assert (read["linkedAccounts"], read["linkedFlagged"]) == (2, False)
    queue = await _queue(client)
    for burner in BURNERS[:2]:
        [item] = _items(queue, reason="linkage_ring", profile=burner)
        assert item["conversationKey"] == LINK
        assert (item["rings"][0]["held"], item["rings"][0]["heldAs"]) == (
            True, service.HELD_NO_HOLDER)
    # One item per profile and identifier: more messages and reads open no more.
    await _post(client, sharing(2, BURNERS[0], SHARED_VPA, minute=20))
    await _tier(client, BURNERS[1])
    assert len(_items(await _queue(client), reason="linkage_ring")) == 3


async def test_an_earliest_account_that_the_others_outrank_on_the_service_is_held(
        client, fake_store, wave2_engine):
    # The other side of the rule: the later accounts are OLDER on the service than the
    # first one on the identifier and have conversations of their own. Wave 3 made the
    # oldest of them the holder and scored the first one. That is finding W3-I2 (c)
    # and W4R-02: socks give a burner that history for free, and the first one is a new
    # seller whose id they took. The earliest has no lead and no history, so nobody is
    # the holder and nobody suspect of nothing is scored (contract W4 section 2).
    for mule in MULES[:2]:
        await _chat(client, mule, 3)
    fake_store.age(20)
    await _post(client, sharing(1, SELLER, SHARED_VPA, victim=VICTIM, session="S1"))
    for minute, mule in enumerate(MULES[:2], start=5):
        await _post(client, sharing(1, mule, SHARED_VPA, minute=minute))
    await _tier(client, SELLER)
    assert RING not in _tags(fake_store, SELLER)
    [item] = _items(await _queue(client), reason="linkage_ring", profile=SELLER)
    assert (item["rings"][0]["held"], item["rings"][0]["heldAs"]) == (
        True, service.HELD_NO_HOLDER)


async def test_one_scam_account_and_two_others_never_flag_anyone(
        client, fake_store, wave2_engine):
    # Three accounts on one identifier at the same instant (no holder); one of them is
    # "elevated" for an identity claim and an ask of its own. Wave 3 showed the other
    # two's buyers the notice - which is what let one scam burner poison a seller. Since
    # contract W4 section 2 the notice takes a reviewer's confirmation or three OTHER
    # ring-scored accounts and an ask of the sender's own: two others never reach it,
    # and the two unsuspect accounts are held, not scored.
    fake_store.prof[SCAM] = own_elevated_row(SCAM)
    for who in (SCAM, *MULES[:2]):
        await _post(client, sharing(1, who, SHARED_VPA))
    read = await _tier(client, MULES[0])
    assert (read["linkedAccounts"], read["linkedFlagged"]) == (2, False)
    body = await _post(client, sharing(2, MULES[1], SHARED_VPA, signals=("money_ask",)))
    assert body["linkedFlagged"] is False and RING not in body["derivedTags"]
    assert (await _tier(client, SCAM))["linkedFlagged"] is False
    assert RING in _tags(fake_store, SCAM)


async def test_a_holder_is_never_flagged_whoever_joins_its_identifier(client, fake_store,
                                                                      wave2_engine):
    await _post(client, sharing(1, SELLER, SHARED_VPA, victim=VICTIM, session="S1"))
    for minute, burner in enumerate(BURNERS[:2], start=5):
        fake_store.prof[burner] = own_elevated_row(burner)
        await _post(client, sharing(1, burner, SHARED_VPA, minute=minute))
    read = await _tier(client, SELLER)
    assert read["linkedFlagged"] is False and RING not in _tags(fake_store, SELLER)
    # The burners are suspect for their own behaviour and ring-scored, but two of them
    # never flag each other (contract W4 section 2 (b): three OTHER accounts).
    body = await _post(client, sharing(2, BURNERS[0], SHARED_VPA, minute=30,
                                       signals=("money_ask",)))
    assert RING in _tags(fake_store, BURNERS[0]) and body["linkedFlagged"] is False


async def test_a_benign_label_on_a_ring_item_is_passed_as_the_linkage_conversation(
        client, fake_store, monkeypatch, wave2_engine):
    payloads = _spy_engine(monkeypatch)
    await _poison(client)
    await _tier(client, BURNERS[0])
    [item] = _items(await _queue(client), reason="linkage_ring", profile=BURNERS[0])
    await _label(client, item["id"], "benign")
    clears = [i for p in payloads for i in p["signals"] if i.get("tag") == "review_cleared"
              and i.get("conversationId", "").startswith("linkage:")]
    assert clears and {c["conversationId"] for c in clears} == {
        "linkage:" + SHARED_VPA["hash"]}
    assert _ring_weight(fake_store, BURNERS[0]) == 0.0
    assert (await _tier(client, BURNERS[0]))["riskTier"] == "none"


# -- section 3: the gate's new degraded reason ------------------------------------------


def test_the_gate_fixture_has_the_wave3_degraded_reason():
    fixture = json.loads((Path(__file__).parent / "fixtures" / "gate_contract.json")
                         .read_text(encoding="utf-8"))
    assert "review_injection_suspected" in fixture["degradedReasons"]


# -- section 5: expiry and what an open item keeps (finding W2-I6) ----------------------


@pytest.fixture
def retention(monkeypatch):
    monkeypatch.setattr(settings, "risk_retention_days", 180)
    monkeypatch.setattr(settings, "risk_review_max_age_days", 60)


async def test_attack_w2_i6_an_unworked_queue_no_longer_keeps_records_for_ever(
        client, fake_store, retention):
    # The attack, such as it was: report someone once and never look. The open item
    # held every record of the account past the retention period, for as long as
    # nobody worked the queue.
    await _post(client, gate_record(1))
    item_id = (await _report(client, report_body(1)))["reviewItemId"]
    fake_store.age(400)
    await service.maintenance()
    item = fake_store._mem.items[item_id]
    assert (item["status"], item["label"], item["reviewer"]) == (
        "closed", "unsure", store.EXPIRED_REVIEWER)
    assert fake_store.rows == []
    # The closed item, and the report on it, are then kept like any closed item: for
    # the retention period after the close, and no longer.
    assert list(fake_store._mem.reports) == [f"rep-{VICTIM}-{SCAM}-1"]
    fake_store.age(181)
    await service.maintenance()
    assert fake_store._mem.items == {} and fake_store._mem.reports == {}


async def test_an_expired_item_is_closed_unsure_and_tells_the_engine_nothing(
        client, fake_store, retention, monkeypatch):
    await _post(client, gate_record(1))
    item_id = (await _report(client, report_body(1)))["reviewItemId"]
    before = json.dumps(fake_store.prof[SCAM]["state"], sort_keys=True)
    payloads = _spy_engine(monkeypatch)
    fake_store.age(59)
    assert (await service.expire_review_items())["expired"] == 0
    fake_store.age(2)
    assert (await service.expire_review_items())["expired"] == 1
    assert _counts()["reviewItemsExpired"] == 1
    # No engine call and no record: nobody looked, so there is nothing to tell it.
    assert payloads == []
    assert [r for r in fake_store.events if r.get("kind") == mapping.KIND_REVIEW_LABEL] == []
    assert json.dumps(fake_store.prof[SCAM]["state"], sort_keys=True) == before
    assert await _queue(client) == []
    [closed] = await _queue(client, status="closed")
    assert (closed["id"], closed["label"], closed["reviewer"]) == (
        item_id, "unsure", store.EXPIRED_REVIEWER)
    # Closed is closed: a late label is a conflict, and the next report opens a new item.
    await _label(client, item_id, "scam", expect=409)
    again = await _report(client, report_body(2, reporter="hum.victim.2"))
    assert again["reviewItemId"] != item_id


async def test_expiry_below_one_day_is_refused(client, fake_store, monkeypatch):
    monkeypatch.setattr(settings, "risk_review_max_age_days", 0)
    await _report(client, report_body(1))
    fake_store.age(400)
    assert (await service.expire_review_items())["expired"] == 0
    assert _counts()["reviewExpirySkippedDisabled"] == 1
    assert len(await _queue(client)) == 1


async def test_an_open_item_keeps_only_the_records_of_its_own_conversation(
        client, fake_store, retention):
    # Wave 2 kept every record the account had ever sent while any item about it was
    # open; the item is about ONE chat.
    await _post(client, gate_record(1))
    await _post(client, gate_record(2, sender=VICTIM, victim=SCAM))
    await _post(client, gate_record(1, victim="hum.other.1", session="S-o"))
    await _report(client, report_body(1))
    fake_store.age(181)
    deleted = (await service.purge_expired())["deleted"]
    assert deleted["signalEvents"] == 1
    assert {r["key"] for r in fake_store.rows} == {pair_key(SCAM, VICTIM)}


async def test_a_ring_item_keeps_the_identifiers_rows_and_nothing_else(
        client, fake_store, retention, wave2_engine):
    await _poison(client)
    await _post(client, sharing(2, SELLER, entity("phone", "9000000001"), victim="hum.b.2",
                                session="S2"))
    await _tier(client, SELLER)
    assert _items(await _queue(client), reason="linkage_ring", profile=SELLER)
    fake_store.age(181)
    await service.purge_expired()
    kept = {(kind, who) for (_, kind, _, who) in fake_store._mem.linkage}
    assert kept == {("vpa", SELLER), *(("vpa", b) for b in BURNERS[:2])}
    assert fake_store.rows == []


async def test_pg_an_expired_item_is_closed_unsure_and_then_purged(client, pool, retention):
    await _post(client, gate_record(1))
    await _post(client, gate_record(1, victim="hum.other.1", session="S-o"))
    item_id = (await _report(client, report_body(1)))["reviewItemId"]
    await _age(pool, 30)
    assert (await service.expire_review_items())["expired"] == 0
    await _age(pool, 31)
    assert (await service.expire_review_items())["expired"] == 1
    row = await pool.fetchrow("SELECT status, label, decided_by, decided_at IS NOT NULL AS d "
                              "FROM review_queue WHERE id = $1::uuid", item_id)
    assert tuple(row) == ("EXPIRED", "unsure", store.EXPIRED_REVIEWER, True)
    assert await pool.fetchval("SELECT count(*) FROM signal_event "
                               "WHERE kind = 'review_label'") == 0
    assert await _queue(client) == []
    [closed] = await _queue(client, status="closed")
    assert (closed["label"], closed["reviewer"]) == ("unsure", store.EXPIRED_REVIEWER)
    await _label(client, item_id, "benign", expect=409)
    await _age(pool, 181)
    deleted = (await service.purge_expired())["deleted"]
    assert (deleted["reviewItems"], deleted["reports"]) == (1, 1)
    assert await pool.fetchval("SELECT count(*) FROM signal_event") == 0


async def test_pg_an_open_item_keeps_only_the_records_of_its_own_conversation(
        client, pool, retention):
    await _post(client, gate_record(1))
    await _post(client, gate_record(1, victim="hum.other.1", session="S-o"))
    await _post(client, gate_record(2, victim="hum.other.2", session="S-o2"))
    await _report(client, report_body(1))
    await _age(pool, 181)
    assert (await service.purge_expired())["deleted"]["signalEvents"] == 2
    keys = {r["conversation_key"] for r in await pool.fetch(
        "SELECT conversation_key FROM signal_event")}
    assert keys == {pair_key(SCAM, VICTIM)}


async def test_pg_the_reporter_record_leaves_out_expired_items(client, pool, retention):
    for i in range(5):
        await _post(client, gate_record(1, sender=VICTIM, victim=f"hum.f.{i}",
                                        session=f"S-f{i}"))
    await _age(pool, 31)
    first = (await _report(client, report_body(1, reported="hum.honest.1")))["reviewItemId"]
    await _label(client, first, "benign")
    await _report(client, report_body(2, reported="hum.honest.2"))
    await _age(pool, 61)
    await service.expire_review_items()
    await _report(client, report_body(3, reported="hum.honest.3"))
    weights = [float(r["reporter_weight"]) for r in await pool.fetch(
        "SELECT reporter_weight FROM user_report ORDER BY reported_at")]
    # 1.0; then one benign of one labelled halves it; the expired item adds nothing.
    assert weights == [1.0, 0.5, 0.5]


# -- section 5: status (findings W2-I6, W2-I10) -----------------------------------------


async def test_status_shows_the_open_items_and_how_long_the_oldest_has_waited(
        client, fake_store, retention):
    empty = (await client.get("/api/v1/risk/status")).json()["ops"]
    assert (empty["openReviewItems"], empty["oldestOpenReviewItemAgeDays"]) == (0, None)
    assert empty["reviewMaxAgeDays"] == 60
    await _report(client, report_body(1))
    fake_store.age(10)
    await _report(client, report_body(2, reporter="hum.victim.2", reported="hum.other.1"))
    ops = (await client.get("/api/v1/risk/status")).json()["ops"]
    assert ops["openReviewItems"] == 2
    assert ops["oldestOpenReviewItemAgeDays"] == pytest.approx(10, abs=0.01)
    opened = datetime.fromisoformat(ops["oldestOpenReviewItemOpenedAt"])
    assert datetime.now(UTC) - opened > timedelta(days=9)
    fake_store.age(55)
    await service.expire_review_items()
    ops = (await client.get("/api/v1/risk/status")).json()["ops"]
    assert (ops["openReviewItems"], ops["reviewItemsExpired"]) == (1, 1)
    assert ops["oldestOpenReviewItemAgeDays"] == pytest.approx(55, abs=0.01)


async def test_pg_status_shows_the_oldest_open_item(client, pool, retention):
    await _report(client, report_body(1))
    await _age(pool, 12)
    await _report(client, report_body(2, reporter="hum.victim.2", reported="hum.other.1"))
    ops = (await client.get("/api/v1/risk/status")).json()["ops"]
    assert ops["openReviewItems"] == 2
    assert ops["oldestOpenReviewItemAgeDays"] == pytest.approx(12, abs=0.01)


async def test_status_purge_keys_are_the_purge_results_names(client, fake_store, retention):
    await _post(client, gate_record(1))
    await _post(client, sharing(1, MULES[0], SHARED_VPA))
    fake_store.age(181)
    deleted = (await service.purge_expired())["deleted"]
    shown = (await client.get("/api/v1/risk/status")).json()["ops"]["purge"]["deleted"]
    assert set(shown) == set(deleted)
    assert shown == deleted


async def test_the_decay_sweep_counts_its_rescoring_under_its_own_counter(client, fake_store):
    fake_store.prof[SCAM] = own_elevated_row(SCAM)
    assert await service.decay_sweep() == 1
    counts = _counts()
    assert counts["decaySweepRescored"] == 1 and "tierReadsRescored" not in counts
    # A read that rescores is a share of tierReads, never more than them.
    fake_store.prof[SCAM]["risk_tier"] = "critical"
    await _tier(client, SCAM)
    counts = _counts()
    assert counts["tierReadsRescored"] == 1 <= counts["tierReads"]
    assert counts["decaySweepRescored"] == 1


# -- section 5: the queue follows the account's current score (finding W2-I7) -----------


async def _rising(client):
    """MILD is reported (item A); WORSE, already "elevated" for its own behaviour, is
    reported after it; then MILD's own messages take it well past WORSE. Returns A."""
    item_a = (await _report(client, report_body(1, reported="hum.mild.1")))["reviewItemId"]
    await _report(client, report_body(2, reported="hum.worse.1"))
    assert [i["profileId"] for i in await _queue(client)] == ["hum.worse.1", "hum.mild.1"]
    for n in range(1, 4):
        await _post(client, gate_record(n, sender="hum.mild.1", victim=f"hum.buyer.m{n}",
                                        session=f"S-m{n}", verdict="reject",
                                        category="payment_manipulation"))
    return item_a


async def test_the_queue_follows_an_account_that_rises_after_its_item_opened(
        client, fake_store):
    fake_store.prof["hum.worse.1"] = own_elevated_row("hum.worse.1")
    item_a = await _rising(client)
    mild = await _tier(client, "hum.mild.1")
    assert mild["riskScore"] > (await _tier(client, "hum.worse.1"))["riskScore"]
    # The item opened at MILD's old score carries its new one.
    assert fake_store._mem.items[item_a]["risk_score"] == mild["riskScore"]
    queue = await _queue(client)
    assert queue.index(next(i for i in queue if i["id"] == item_a)) < queue.index(
        next(i for i in queue if i["profileId"] == "hum.worse.1"))
    # Ordered in the store too, not only on the page: the first page of one is A, the
    # oldest of MILD's items at its current score.
    r = await client.get("/api/v1/review-queue", params={"limit": 1})
    assert [i["id"] for i in r.json()["items"]] == [item_a]


async def test_pg_the_queue_follows_an_account_that_rises_after_its_item_opened(
        client, pool):
    await store.PostgresRiskStore().put_profile("hum.worse.1",
                                                **own_elevated_row("hum.worse.1"))
    item_a = await _rising(client)
    mild = await _tier(client, "hum.mild.1")
    stored = await pool.fetchval("SELECT risk_score FROM review_queue WHERE id = $1::uuid",
                                 item_a)
    assert float(stored) == pytest.approx(mild["riskScore"])
    r = await client.get("/api/v1/review-queue", params={"limit": 1})
    assert [i["id"] for i in r.json()["items"]] == [item_a]


# -- section 5: body caps and unknown fields (finding W2-I9) ----------------------------


POST_ROUTES = ("/api/v1/signals", "/api/v1/reports", "/api/v1/outcomes",
               "/api/v1/review-queue/00000000-0000-0000-0000-000000000000/label")


def _oversized(size=main.BODY_LIMIT_BYTES + 1):
    pad = "x" * size
    return json.dumps({"pad": pad}).encode()


@pytest.fixture
def no_ingest(monkeypatch):
    """Fail loudly if a refused body reaches the service at all."""
    async def never(*args, **kwargs):
        raise AssertionError("a body over the cap reached the service")

    for name in ("ingest_record", "ingest_report", "ingest_outcome", "label_review_item"):
        monkeypatch.setattr(service, name, never)


@pytest.mark.parametrize("path", POST_ROUTES)
async def test_a_body_over_64_kb_is_refused_before_parsing(client, no_ingest, path):
    r = await client.post(path, content=_oversized(),
                          headers={"content-type": "application/json"})
    assert r.status_code == 413, r.text


@pytest.mark.parametrize("path", POST_ROUTES)
async def test_a_chunked_body_over_64_kb_is_refused(client, no_ingest, path):
    body = _oversized()

    async def chunks():
        for i in range(0, len(body), 8192):
            yield body[i:i + 8192]

    r = await client.post(path, content=chunks(), headers={"content-type": "application/json"})
    assert r.status_code == 413, r.text


async def test_a_body_under_the_cap_is_parsed_as_before(client, no_ingest):
    # Just under the cap: the route's own validation answers (a record without its
    # required fields is a 422), not the cap.
    r = await client.post("/api/v1/signals", content=_oversized(main.BODY_LIMIT_BYTES - 64),
                          headers={"content-type": "application/json"})
    assert r.status_code == 422


async def test_a_lying_content_length_is_still_counted(client, no_ingest):
    # A client that declares less than it sends is caught by the count, not believed.
    body = _oversized()

    async def chunks():
        yield body

    r = await client.post("/api/v1/signals", content=chunks(),
                          headers={"content-type": "application/json",
                                   "content-length": "10"})
    assert r.status_code in (400, 413)


async def test_a_review_keeps_the_room_its_model_already_allows(client):
    # A review's model accepts 100 KB of multimedia plus 5000 characters of text: the
    # cap there is sized from both (test_risk_wave3_fixes has the largest valid review).
    assert main.body_limit("/api/v1/reviews") == main.REVIEW_BODY_LIMIT_BYTES > 64 * 1024
    r = await client.post("/api/v1/reviews", content=_oversized(128 * 1024),
                          headers={"content-type": "application/json"})
    assert r.status_code != 413
    r = await client.post("/api/v1/reviews",
                          content=_oversized(main.REVIEW_BODY_LIMIT_BYTES + 1),
                          headers={"content-type": "application/json"})
    assert r.status_code == 413


async def test_a_get_is_not_capped(client):
    r = await client.get("/api/v1/risk/status")
    assert r.status_code == 200


async def test_an_oversized_unknown_field_is_not_stored(client, fake_store):
    record = gate_record(1)
    record["futureField"] = {"small": "kept"}
    record["junk"] = "j" * (signals_route.UNKNOWN_FIELD_MAX_BYTES + 1)
    record[signals_route.DROPPED_FIELDS_KEY] = ["forged"]
    record["signals"] = [{"name": "money_ask", "confidence": 0.9, "tier": "text_model",
                          "detail": "", "entities": [],
                          "blob": "b" * (signals_route.UNKNOWN_FIELD_MAX_BYTES + 1)}]
    await _post(client, record)
    [stored] = fake_store.events
    assert stored["futureField"] == {"small": "kept"}
    assert "junk" not in stored and "blob" not in stored["signals"][0]
    assert stored[signals_route.DROPPED_FIELDS_KEY] == ["junk", "signals[0].blob"]
    assert _counts()["recordFieldsDropped"] == 2


async def test_unknown_fields_share_one_budget_per_record(client, fake_store):
    record = gate_record(1)
    each = signals_route.UNKNOWN_FIELD_MAX_BYTES - 100
    n = signals_route.UNKNOWN_FIELDS_MAX_BYTES // each + 1
    for i in range(n):
        record[f"extra{i}"] = "e" * (each - 2)
    await _post(client, record)
    [stored] = fake_store.events
    kept = [f"extra{i}" for i in range(n) if f"extra{i}" in stored]
    assert len(kept) == n - 1
    assert stored[signals_route.DROPPED_FIELDS_KEY] == [f"extra{n - 1}"]


async def test_a_record_with_only_small_unknown_fields_is_stored_as_sent(client, fake_store):
    record = gate_record(1)
    record["futureField"] = "v2"
    await _post(client, record)
    [stored] = fake_store.events
    assert stored["futureField"] == "v2" and signals_route.DROPPED_FIELDS_KEY not in stored


# -- the same rules through the SQL ---------------------------------------------------


async def test_pg_attack_w2_i2_a_zero_day_holder_and_the_burners_are_all_held(
        client, pool, wave2_engine):
    await _poison(client)
    read = await _tier(client, SELLER)
    assert (read["riskTier"], read["linkedAccounts"], read["linkedFlagged"]) == (
        "none", 2, False)
    held = await pool.fetchrow(
        "SELECT scored_at, scored_accounts, held_as FROM linkage_key WHERE profile_id = $1",
        SELLER)
    assert (held["scored_at"], held["scored_accounts"], held["held_as"]) == (
        None, 3, service.HELD_NO_HOLDER)
    for burner in BURNERS[:2]:
        read = await _tier(client, burner)
        assert (read["riskTier"], read["linkedFlagged"]) == ("none", False)
    rows = await pool.fetch("SELECT profile_id, conversation_key FROM review_queue "
                            "WHERE reason = 'linkage_ring' AND status = 'OPEN' ORDER BY 1")
    assert [(r["profile_id"], r["conversation_key"]) for r in rows] == [
        (BURNERS[0], LINK), (BURNERS[1], LINK), (SELLER, LINK)]
    assert not await pool.fetchval("SELECT bool_or(scored_at IS NOT NULL) FROM linkage_key")


async def test_pg_linked_flagged_reads_the_other_accounts_stored_tags(client, pool,
                                                                      wave2_engine):
    # Four accounts each suspect for its own behaviour (stored risk_tags): a ring that
    # scores all four, and the one that asks to be paid now has three others on it.
    crew = (SCAM, *MULES[:3])
    for who in crew:
        await store.PostgresRiskStore().put_profile(who, **own_elevated_row(who))
    for who in crew:
        await _post(client, sharing(1, who, SHARED_VPA))
    body = await _post(client, sharing(2, MULES[0], SHARED_VPA, signals=("money_ask",)))
    assert body["linkedFlagged"] is True
    # Without an ask of its own in the conversation it is not (W4 section 2 (b)).
    plain = await _post(client, sharing(2, MULES[1], SHARED_VPA))
    assert plain["linkedFlagged"] is False


async def test_pg_retaliation_by_an_elevated_reporter_and_by_one_tagged_in_the_chat(
        client, pool):
    pg = store.PostgresRiskStore()
    await pg.put_profile(GANG[0], **own_elevated_row(GANG[0]))
    await _report(client, report_body(1, reporter=GANG[0], reported=VICTIM))
    await _post(client, gate_record(1, sender=SCAM, victim="hum.victim.9",
                                    signals=("identity_claim", "money_ask")))
    # Its tier faded (stored as a fresh "none" state); the tag in the chat is on file.
    await pg.put_profile(SCAM, **scored_row(service.load_engine_module(), SCAM, outcomes=()))
    await _report(client, report_body(2, reporter=SCAM, reported="hum.victim.9"))
    await _report(client, report_body(3, reporter=SCAM, reported="hum.other.1"))
    reasons = {r["reporter_profile_id"] + ">" + r["reported_profile_id"]: r["not_scored_reason"]
               for r in await pool.fetch("SELECT reporter_profile_id, reported_profile_id, "
                                         "not_scored_reason FROM user_report")}
    assert reasons == {f"{GANG[0]}>{VICTIM}": "reporter_elevated",
                       f"{SCAM}>hum.victim.9": "reporter_tagged_in_conversation",
                       f"{SCAM}>hum.other.1": None}


async def test_pg_reports_carry_the_reporters_weight(client, pool):
    for i in range(5):
        await _post(client, gate_record(1, sender=VICTIM, victim=f"hum.f.{i}",
                                        session=f"S-f{i}"))
    await _age(pool, 31)
    await _report(client, report_body(1))
    await _report(client, report_body(1, reporter=BURNERS[0]))
    weights = {r["reporter_profile_id"]: float(r["reporter_weight"]) for r in await pool.fetch(
        "SELECT reporter_profile_id, reporter_weight FROM user_report")}
    assert weights == {VICTIM: 1.0, BURNERS[0]: FLOOR}
    detail = await pool.fetch("SELECT record FROM signal_event WHERE kind = 'user_report'")
    assert sorted(store._jsonb(r["record"])["detail"]["reporterWeight"]
                  for r in detail) == [FLOOR, 1.0]
