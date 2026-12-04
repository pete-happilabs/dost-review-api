"""Fraud layer wave 3, review fixes: the risk service's side of findings RV3-RISK-01..12.

The wave 3 reviewer attacked the abuse hardening itself. Each attack is reproduced here
as it was run and held to the rule that stops it:
  - RV3-RISK-01  ordinary commerce (an ask to be paid, a shared number) counted as the
                 reporter's own suspect behaviour: the seller a fake buyer worked on
                 could not report him, and a busy seller lost every report;
  - RV3-RISK-02  reporter weight and the holder rule measured history that costs
                 nothing: lines to the DOST agent, and the reported chat's own age;
  - RV3-RISK-03  burners that post an established seller's public id before she does
                 made her a ring member, and her buyers saw the notice;
  - RV3-RISK-04  linkedFlagged read one ring at a time;
  - RV3-RISK-06  a ring whose burners were replaced was reported as no news;
  - RV3-RISK-07  branches no test held (the mutants that survived);
  - RV3-RISK-08..12  queue page, expiry, review body cap, free-form fields, reserved
                 names.

Same two kinds of test as the earlier files: what this service decides runs against
whichever engine is vendored and asserts no exact score; what only an engine does takes
an engine fixture (or, for the one engine change still requested, a strict xfail that
turns red the day the engine lands, so the marker is removed then).
"""
import json
import time
import uuid
from datetime import UTC, datetime, timedelta

import pytest

from app.config import settings
from app.models import MULTIMEDIA_MAX_BYTES, REVIEW_TEXT_MAX_CHARS, DostReview
from app.risk import mapping, service, store
from app.routes import signals as signals_route
from tests.risk_fakes import gate_record, pair_key, scored_row
from tests.test_risk_wave2 import (
    MULES,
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
    review_record,
    sharing,
)
from tests.test_risk_wave2_fixes import _ring_weight, _spy, mention
from tests.test_risk_wave3 import (
    BURNERS,
    FLOOR,
    SELLER,
    _chat,
    _items,
    _report_as,
    _scored,
    _tags,
    own_elevated_row,
)

FAKE_BUYER = "hum.fakebuyer.1"
SHOP = ["hum.shop.a", "hum.shop.b", "hum.shop.c"]
OLD = "hum.old.1"


async def _fake_buyer_chat(client, *, seller_signals=()):
    """A fake buyer runs the collect-request script on an honest seller in one chat:
    she replies (with `seller_signals`: an ask to be paid, her number), he claims to
    have paid and asks her to approve a request, and the gate rejects the request.
    Returns her message's answer."""
    await _post(client, gate_record(1, sender=FAKE_BUYER, victim=SELLER, session="K"))
    mine = await _post(client, gate_record(2, sender=SELLER, victim=FAKE_BUYER, session="K",
                                           signals=seller_signals))
    await _post(client, gate_record(3, sender=FAKE_BUYER, victim=SELLER, session="K",
                                    signals=("payee_asked_to_act", "payment_claim")))
    await _post(client, gate_record(4, sender=FAKE_BUYER, victim=SELLER, session="K",
                                    signals=("payee_asked_to_act",), verdict="reject",
                                    category="payment_manipulation"))
    return mine


async def _busy(client, sender, asks=5):
    """`sender` asks `asks` different buyers to be paid: an ordinary seller's day."""
    for i in range(asks):
        out = await _post(client, gate_record(1, sender=sender, victim=f"hum.buyer.{sender}.{i}",
                                              session=f"B-{sender}-{i}", signals=("money_ask",),
                                              minute=i))
    return out


async def _agent_only(client, sender, sessions):
    """`sender` writes one line to the DOST agent, with no other human, in each of
    `sessions` sessions."""
    for i in range(sessions):
        await _post(client, gate_record(1, sender=sender, victim=None, session=f"D-{sender}-{i}"))


def _report_of(fake_store, reporter):
    [report] = [r for r in fake_store._mem.reports.values()
                if r["reporter_profile_id"] == reporter]
    return report


# -- RV3-RISK-01: ordinary commerce is not the reporter's own suspect behaviour ----------


def test_the_commerce_tags_are_the_engines():
    # The engine decides what ordinary commerce is (it never corroborates a report and
    # caps at "elevated"); this service must not call a different set "suspect".
    engine = service.load_engine_module()
    assert set(mapping.COMMERCE_TAGS) == set(engine.FRAUD_COMMERCE_TAGS)
    assert set(mapping.NOT_OWN_SUSPECT_TAGS) == {*mapping.COMMERCE_TAGS,
                                                 *mapping.THIRD_PARTY_TAGS}


@pytest.mark.parametrize(("tier", "tags", "own"), [
    # Commerce alone, however much of it: the engine caps a busy seller at "elevated".
    ("elevated", {"money_ask_no_milestone": 4.19}, False),
    ("high", {"contact_share_pre_milestone": 1.0, "channel_shift_early": 1.0,
              "paid_ask_ladder": 1.0}, False),
    # One ask and reports about her (finding W2-I3 again).
    ("elevated", {"money_ask_no_milestone": 0.84, "reported_by_counterparty": 1.68}, False),
    ("elevated", {"linked_identifier_ring": 1.0, "money_ask_no_milestone": 1.0}, False),
    # A corroborating tag of its own.
    ("elevated", {"authority_with_money": 0.84, "money_ask_no_milestone": 0.84}, True),
    ("critical", {"categorical_block": 1.0}, True),
    # ...faded to almost nothing is no longer where the tier comes from.
    ("elevated", {"authority_with_money": 0.01, "reported_by_counterparty": 1.0}, False),
    ("none", {"authority_with_money": 0.84}, False),
])
def test_own_elevated_counts_only_corroborating_tags(tier, tags, own):
    assert service._own_elevated(tier, tags) is own


@pytest.mark.parametrize("signals", [("money_ask",), ("contact_share",)])
async def test_attack_rv3_01_the_seller_a_fake_buyer_worked_on_can_report_him(
        client, fake_store, signals):
    # She asked to be paid, or shared her number - the very thing the collect-request
    # script needs - and her report of him was recorded with scored=false.
    mine = await _fake_buyer_chat(client, seller_signals=signals)
    assert set(mine["derivedTags"]) & set(mapping.COMMERCE_TAGS)
    body = await _report_as(client, report_body(1, reporter=SELLER, reported=FAKE_BUYER))
    assert _scored(fake_store, body) is True
    assert _report_of(fake_store, SELLER)["not_scored_reason"] is None


async def test_attack_rv3_01_a_busy_seller_elevated_by_commerce_alone_keeps_her_reports(
        client, fake_store):
    busy = await _busy(client, SELLER)
    assert busy["riskTier"] == "elevated"
    assert set(fake_store.prof[SELLER]["risk_tags"]) <= set(mapping.COMMERCE_TAGS)
    await _fake_buyer_chat(client)
    body = await _report_as(client, report_body(1, reporter=SELLER, reported=FAKE_BUYER))
    assert _scored(fake_store, body) is True


async def test_attack_rv3_01_one_ask_and_two_reports_never_switch_her_reports_off(
        client, fake_store):
    # One ordinary ask ("none"), then two established accounts report her: she is
    # "elevated" by an ask and what others said, and that silenced her (W2-I3 again).
    await _post(client, gate_record(1, sender=SELLER, victim="hum.buyer.x", session="BX",
                                    signals=("money_ask",)))
    for n, burner in enumerate(BURNERS[:2], start=1):
        await _chat(client, burner, 5, n=20 + n)
    fake_store.age(31)
    for burner in BURNERS[:2]:
        await _report(client, report_body(1, reporter=burner, reported=SELLER))
    assert (await _tier(client, SELLER))["riskTier"] == "elevated"
    await _fake_buyer_chat(client)
    body = await _report_as(client, report_body(9, reporter=SELLER, reported=FAKE_BUYER))
    assert _scored(fake_store, body) is True


async def test_attack_rv3_01_a_member_busy_with_commerce_flags_nobody_on_the_shop_upi(
        client, fake_store, wave2_engine):
    # A family shop: three accounts take payment on one UPI id, one of them busy.
    await _busy(client, SHOP[0])
    for who in SHOP:
        await _post(client, sharing(1, who, SHARED_VPA, minute=30))
    assert (await _tier(client, SHOP[0]))["riskTier"] == "elevated"
    # Commerce is no suspicion of its own: nobody on the id is, and nobody can be shown
    # to be its holder, so since contract W4 section 2 the ring is held for a human for
    # all three - the busy one included - and warns nobody.
    for who in SHOP:
        read = await _tier(client, who)
        assert RING not in _tags(fake_store, who)
        assert (read["linkedAccounts"], read["linkedFlagged"]) == (2, False)
    queue = await _queue(client)
    for who in SHOP:
        [item] = _items(queue, reason="linkage_ring", profile=who)
        assert item["rings"][0]["heldAs"] == service.HELD_NO_HOLDER


async def test_a_victim_cleared_in_the_chat_can_still_report_from_it(client, fake_store):
    # The fake buyer reports her first; a reviewer clears her (benign), which is a
    # directive recorded for her in that chat. It is not something she did.
    await _post(client, gate_record(1, sender=FAKE_BUYER, victim=SELLER, session="K"))
    await _post(client, gate_record(2, sender=SELLER, victim=FAKE_BUYER, session="K"))
    first = await _report(client, report_body(1, reporter=FAKE_BUYER, reported=SELLER))
    await _label(client, first["reviewItemId"], "benign")
    body = await _report_as(client, report_body(2, reporter=SELLER, reported=FAKE_BUYER))
    assert _scored(fake_store, body) is True


async def test_pg_the_seller_a_fake_buyer_worked_on_can_report_him(client, pool):
    await _fake_buyer_chat(client, seller_signals=("money_ask",))
    await _report(client, report_body(1, reporter=SELLER, reported=FAKE_BUYER))
    row = await pool.fetchrow("SELECT scored, not_scored_reason FROM user_report")
    assert (row["scored"], row["not_scored_reason"]) == (True, None)


async def test_pg_a_busy_seller_elevated_by_commerce_keeps_her_reports(client, pool):
    await _busy(client, SELLER)
    await _fake_buyer_chat(client)
    await _report(client, report_body(1, reporter=SELLER, reported=FAKE_BUYER))
    tier = await pool.fetchval("SELECT risk_tier FROM profile_risk WHERE profile_id = $1",
                               SELLER)
    row = await pool.fetchrow("SELECT scored, not_scored_reason FROM user_report")
    assert tier == "elevated" and (row["scored"], row["not_scored_reason"]) == (True, None)


async def test_pg_what_others_put_in_the_chat_is_not_the_reporters_own_tag(client, pool):
    # Postgres answers own_tag_in with a jsonpath that skips the ignored names: being
    # reported first, and being cleared by a reviewer, in the chat she reports from.
    await _post(client, gate_record(1, sender=FAKE_BUYER, victim=SELLER, session="K"))
    await _post(client, gate_record(2, sender=SELLER, victim=FAKE_BUYER, session="K"))
    first = await _report(client, report_body(1, reporter=FAKE_BUYER, reported=SELLER))
    reported_first = await service.get_store().own_tag_in(
        pair_key(FAKE_BUYER, SELLER), SELLER,
        ignore=(*mapping.NOT_OWN_SUSPECT_TAGS, *mapping.ACCOUNT_DIRECTIVES))
    assert reported_first is False
    await _label(client, first["reviewItemId"], "benign")
    await _report(client, report_body(2, reporter=SELLER, reported=FAKE_BUYER))
    row = await pool.fetchrow("SELECT scored, not_scored_reason FROM user_report "
                              "WHERE reporter_profile_id = $1", SELLER)
    assert (row["scored"], row["not_scored_reason"]) == (True, None)


# -- RV3-RISK-02: history is measured in other people -----------------------------------


async def _history_rows(st):
    """a: a chat with b, a session with the agent alone, a chat with c, and c again in a
    session-keyed chat (records sent without a conversationKey)."""
    await st.note_activity(profile_id="a", conversation_key="pair:ab", counterparty="b")
    await st.note_activity(profile_id="a", conversation_key="session:1", counterparty=None)
    await st.note_activity(profile_id="a", conversation_key="pair:ac", counterparty="c")
    await st.note_activity(profile_id="a", conversation_key="S-legacy", counterparty="c")


async def _assert_history(st):
    every = (await st.service_history(["a", "z"], cap=8))
    assert every["a"]["conversations"] == 2 and every["a"]["firstSeenAt"] is not None
    assert every["z"] == {"firstSeenAt": None, "conversations": 0}
    # The account being judged and its chat are left out; what is left is one person.
    left = (await st.service_history(["a"], exclude_profiles=["b"],
                                     exclude_conversation="pair:ac", cap=8))["a"]
    assert left["conversations"] == 1
    only_agent = (await st.service_history(["a"], exclude_profiles=["b", "c"], cap=8))["a"]
    assert only_agent == {"firstSeenAt": None, "conversations": 0}
    assert (await st.service_history(["a"], cap=1))["a"]["conversations"] == 1


async def test_history_is_counted_in_other_people(fake_store):
    await _history_rows(fake_store)
    await _assert_history(fake_store)


async def test_pg_history_is_counted_in_other_people(pool):
    st = store.PostgresRiskStore()
    await _history_rows(st)
    await _assert_history(st)


async def test_attack_rv3_02_agent_only_sessions_and_the_reported_chat_are_no_standing(
        client, fake_store):
    # Each throwaway account writes once to its target and one line to the DOST agent
    # in five sessions, then waits a month: it weighed 1.0, not a third.
    for burner in BURNERS[:3]:
        await _post(client, gate_record(1, sender=burner, victim=SELLER, session=f"K-{burner}"))
        await _agent_only(client, burner, 5)
    fake_store.age(31)
    for burner in BURNERS[:3]:
        await _report(client, report_body(1, reporter=burner, reported=SELLER))
    assert [r["reporter_weight"] for r in fake_store._mem.reports.values()] == [FLOOR] * 3


async def test_attack_rv3_02_the_age_of_the_reported_chat_is_no_standing(client, fake_store):
    await _post(client, gate_record(1, sender=BURNERS[0], victim=SELLER, session="K"))
    fake_store.age(31)
    await _report(client, report_body(1, reporter=BURNERS[0], reported=SELLER))
    assert _report_of(fake_store, BURNERS[0])["reporter_weight"] == FLOOR


async def test_chats_with_the_reported_account_itself_are_no_standing(client, fake_store):
    # Records sent without a conversationKey are keyed by session: five sessions with
    # the account it reports are five "other conversations", and one person.
    for i in range(5):
        record = gate_record(1, sender=BURNERS[0], victim=SELLER, session=f"K{i}")
        del record["conversationKey"]
        await _post(client, record)
    fake_store.age(31)
    await _report(client, report_body(1, reporter=BURNERS[0], reported=SELLER))
    assert _report_of(fake_store, BURNERS[0])["reporter_weight"] == FLOOR


async def test_pg_agent_only_sessions_are_no_reporter_standing(client, pool):
    await _post(client, gate_record(1, sender=BURNERS[0], victim=SELLER, session="K"))
    await _agent_only(client, BURNERS[0], 5)
    await _age(pool, 31)
    await _report(client, report_body(1, reporter=BURNERS[0], reported=SELLER))
    assert float(await pool.fetchval("SELECT reporter_weight FROM user_report")) == FLOOR


async def _aged_burners_then_seller(client, *, aged):
    """Two burners talk only to the DOST agent, a few days before a new seller shares
    her UPI id; then they paste it as their own and one makes itself suspect."""
    for burner in BURNERS[:2]:
        await _agent_only(client, burner, 2)
    await aged(3)
    await _post(client, sharing(1, SELLER, SHARED_VPA, victim="hum.buyer.v", session="SV"))
    for minute, burner in enumerate(BURNERS[:2], start=5):
        await _post(client, sharing(1, burner, SHARED_VPA, minute=minute))


async def test_attack_rv3_02_burners_aged_on_the_agent_do_not_outrank_a_new_seller(
        client, fake_store, wave2_engine):
    async def aged(days):
        fake_store.age(days)
    await _aged_burners_then_seller(client, aged=aged)
    fake_store.prof[BURNERS[0]] = own_elevated_row(BURNERS[0])
    read = await _tier(client, SELLER)
    assert read["linkedFlagged"] is False and RING not in _tags(fake_store, SELLER)


async def test_pg_burners_aged_on_the_agent_do_not_outrank_a_new_seller(client, pool,
                                                                        wave2_engine):
    async def aged(days):
        await _age(pool, days)
    await _aged_burners_then_seller(client, aged=aged)
    await store.PostgresRiskStore().put_profile(BURNERS[0], **own_elevated_row(BURNERS[0]))
    read = await _tier(client, SELLER)
    assert read["linkedFlagged"] is False
    assert not await pool.fetchval("SELECT scored_at IS NOT NULL FROM linkage_key "
                                   "WHERE profile_id = $1", SELLER)


# -- RV3-RISK-03: an established account is not made a ring member by earlier burners ----


async def _preposted(client, *, aged, seed):
    """An established seller (a month here, five buyers); two fresh burners post her
    UPI id as their own; one of them makes itself suspect; then she shares it."""
    await _chat(client, SELLER, 5, n=90)
    await aged(31)
    for minute, burner in enumerate(BURNERS[:2], start=1):
        await _post(client, sharing(1, burner, SHARED_VPA, minute=minute))
    await seed(BURNERS[0])
    return await _post(client, sharing(1, SELLER, SHARED_VPA, victim="hum.buyer.v",
                                       session="SV", minute=30))


async def test_attack_rv3_03_burners_that_post_her_id_first_do_not_make_her_a_member(
        client, fake_store, wave2_engine):
    async def aged(days):
        fake_store.age(days)

    async def seed(burner):
        fake_store.prof[burner] = own_elevated_row(burner)
    body = await _preposted(client, aged=aged, seed=seed)
    assert RING not in body["derivedTags"] and body["linkedFlagged"] is False
    read = await _tier(client, SELLER)
    assert (read["riskTier"], read["linkedAccounts"], read["linkedFlagged"]) == ("none", 2,
                                                                                 False)
    # A human is asked about her instead.
    [item] = _items(await _queue(client), reason="linkage_ring", profile=SELLER)
    assert item["rings"][0]["held"] is True and item["rings"][0]["firstToUseIt"] is False
    # Held for want of a holder, not as the holder: since finding W4R-02 a later account
    # never takes the slot (socks make anyone "established"), and held she is as safe.
    assert item["rings"][0]["heldAs"] == service.HELD_NO_HOLDER
    # With no holder only the burner suspect of its own is scored on her identifier;
    # the other is held too, and two of them never make a notice (contract W4 section
    # 2 (b): three OTHER accounts), asking or not.
    await _tier(client, BURNERS[0])
    assert RING in _tags(fake_store, BURNERS[0])
    body = await _post(client, sharing(2, BURNERS[1], SHARED_VPA, minute=40,
                                       signals=("money_ask",)))
    assert RING not in _tags(fake_store, BURNERS[1]) and body["linkedFlagged"] is False


async def test_pg_burners_that_post_her_phone_first_do_not_make_her_a_member(
        client, pool, wave2_engine):
    phone = entity("phone", "9000000077")
    await _chat(client, SELLER, 5, n=90)
    await _age(pool, 31)
    for minute, burner in enumerate(BURNERS[:2], start=1):
        await _post(client, sharing(1, burner, phone, minute=minute))
    await store.PostgresRiskStore().put_profile(BURNERS[0], **own_elevated_row(BURNERS[0]))
    await _post(client, sharing(1, SELLER, phone, victim="hum.buyer.v", session="SV",
                                minute=30))
    read = await _tier(client, SELLER)
    assert (read["riskTier"], read["linkedFlagged"]) == ("none", False)
    reasons = [r["reason"] for r in await pool.fetch(
        "SELECT reason FROM review_queue WHERE profile_id = $1 AND status = 'OPEN'", SELLER)]
    assert reasons == ["linkage_ring"]


async def test_an_account_that_was_established_only_after_the_id_was_in_play_is_no_holder(
        client, fake_store, wave2_engine):
    # Three accounts start a ring together; one of them then talks to more people. It
    # was not on the service before the identifier was in play: it is no holder, and
    # with no holder the ring is held for a human for every account on it (contract W4
    # section 2) - not held as ITS identifier.
    for mule in MULES[:3]:
        await _post(client, sharing(1, mule, SHARED_VPA))
    await _chat(client, MULES[0], 3, n=40)
    fake_store.age(10)
    await _post(client, gate_record(2, sender=MULES[0], victim="hum.buyer.x", session="SX"))
    [item] = _items(await _queue(client), reason="linkage_ring", profile=MULES[0])
    assert item["rings"][0]["heldAs"] == service.HELD_NO_HOLDER
    # Once a reviewer labels its own ring item scam it is a member like the others.
    await confirmed(fake_store, profiles=MULES[:1])
    await _tier(client, MULES[0])
    assert RING in _tags(fake_store, MULES[0])


async def test_the_holder_question_is_one_history_read_per_ring(client, fake_store,
                                                               monkeypatch, wave2_engine):
    # Since contract W4 section 2 a ring with no holder is held for EVERY account on it,
    # so whether anyone on the identifier is its holder is asked for each ring, whoever
    # completes it (wave 3 could stop at the joiner's own history). One history read per
    # ring, the same bound as the engine call a scored ring costs; none for a ring on
    # which no account could be the holder (every one suspect for its own behaviour).
    ids = [entity("vpa", f"pay{i}@ybl") for i in range(4)]
    for mule in MULES[:2]:
        await _post(client, sharing(1, mule, *ids))
    calls = _spy(monkeypatch, fake_store, "service_history")
    body = await _post(client, sharing(1, MULES[2], *ids))
    assert RING not in body["derivedTags"]
    assert calls == {"service_history": len(ids)}
    calls.clear()
    crew = [f"hum.crew.{i}" for i in range(3)]
    for who in crew:
        fake_store.prof[who] = own_elevated_row(who)
        await _post(client, sharing(1, who, entity("vpa", "crew@ybl")))
    assert RING in _tags(fake_store, crew[2]) and calls == {}


# -- RV3-RISK-07: holder branches no test held -------------------------------------------


async def test_joiners_older_on_the_service_with_one_other_person_each_are_newcomers(
        client, fake_store, wave2_engine):
    # Each joiner has talked to exactly one person outside the ring, three weeks before
    # the seller: older, but one conversation is no standing to outrank her by.
    for burner in BURNERS[:2]:
        await _chat(client, burner, 1, n=30)
    fake_store.age(20)
    await _post(client, sharing(1, SELLER, SHARED_VPA, victim=VICTIM, session="S1"))
    for minute, burner in enumerate(BURNERS[:2], start=5):
        # To the same one person: still one.
        await _post(client, sharing(31, burner, SHARED_VPA, minute=minute,
                                    victim=f"hum.friend.{burner}.0", session=f"S-{burner}-0"))
    await _tier(client, SELLER)
    assert RING not in _tags(fake_store, SELLER)
    [item] = _items(await _queue(client), reason="linkage_ring", profile=SELLER)
    assert item["rings"][0]["held"] is True


async def test_a_lead_of_more_than_a_week_holds_whoever_joins(client, fake_store,
                                                              wave2_engine):
    # The joiners are older on the service and have history of their own; the seller
    # used the identifier eight days before either of them.
    for mule in MULES[:2]:
        await _chat(client, mule, 3, n=30)
    fake_store.age(22)
    await _post(client, sharing(1, SELLER, SHARED_VPA, victim=VICTIM, session="S1"))
    fake_store.age(8)
    for minute, mule in enumerate(MULES[:2], start=5):
        await _post(client, sharing(1, mule, SHARED_VPA, minute=minute))
    await _tier(client, SELLER)
    assert RING not in _tags(fake_store, SELLER)
    [item] = _items(await _queue(client), reason="linkage_ring", profile=SELLER)
    assert item["rings"][0]["held"] is True


async def test_pg_an_account_that_only_mentions_the_id_is_no_ring_member(client, pool,
                                                                         wave2_engine):
    # An established account asks about the seller's id ("is x@ybl yours?"): role
    # mentioned. It is not on the identifier, for the holder test or for the notice.
    await _chat(client, OLD, 3, n=30)
    await _age(pool, 20)
    await store.PostgresRiskStore().put_profile(OLD, **own_elevated_row(OLD))
    await _post(client, sharing(1, SELLER, SHARED_VPA, victim=VICTIM, session="S1"))
    await _post(client, mention(2, OLD, SHARED_VPA, minute=3))
    for minute, burner in enumerate(BURNERS[:2], start=5):
        await _post(client, sharing(1, burner, SHARED_VPA, minute=minute))
    read = await _tier(client, SELLER)
    assert read["linkedAccounts"] == 2
    assert not await pool.fetchval("SELECT scored_at IS NOT NULL FROM linkage_key "
                                   "WHERE profile_id = $1 AND role = 'own'", SELLER)
    assert (await _tier(client, BURNERS[0]))["linkedFlagged"] is False


# -- RV3-RISK-04: linkedFlagged is one bounded read -------------------------------------


async def test_pg_linked_flagged_is_one_read_for_every_ring(client, pool, monkeypatch):
    # Three accounts on 256 identifiers: one ring_members read per ring made every tier
    # read of them slower than dost-talk's 400 ms deadline.
    ids = [entity("vpa", f"ring{i}@ybl") for i in range(service.LINKAGE_PROFILE_KEYS)]
    accounts = ["hum.pb.1", "hum.pb.2", "hum.pa.1"]
    for who in accounts:
        for j in range(0, len(ids), mapping.LINKAGE_MAX_KEYS_PER_RECORD):
            await _post(client, sharing(1 + j, who, *ids[j:j + mapping.LINKAGE_MAX_KEYS_PER_RECORD],
                                        minute=j))
    for who in accounts:
        await _tier(client, who)                  # every pending ring held once
    # A reviewer confirms one of the rings on this account's own item; the next read
    # scores it (contract W4 section 2 (a)).
    await confirmed(pool, ("1", "vpa", ids[0]["hash"]), profiles=["hum.pa.1"])
    await _tier(client, "hum.pa.1")
    # A tier read answers linkedFlagged from the ring rows alone (confirmed_at comes
    # with them): no read per ring, none of the other accounts' standing.
    calls = _spy(monkeypatch, service.get_store(), "ring_members", "standings",
                 "service_history")
    best = float("inf")
    for _ in range(3):
        started = time.perf_counter()
        read = await _tier(client, "hum.pa.1")
        best = min(best, time.perf_counter() - started)
    assert read["linkedFlagged"] is True
    assert calls == {}
    assert best < 0.2, f"a tier read on {len(ids)} rings took {best * 1000:.0f} ms"


async def test_pg_ring_mates_suspect_for_commerce_alone_do_not_crowd_out_real_ones(
        client, pool, wave2_engine):
    # Busy sellers "elevated" by commerce alone are no suspicion of their own: on an
    # identifier with more of them than FLAG_UNSCORED_MAX they must neither count
    # towards linkedFlagged (b) nor crowd the accounts that are suspect out of it.
    busy = [f"hum.aaa.{i}" for i in range(service.FLAG_UNSCORED_MAX + 1)]
    suspect, reader = ["hum.zzz.1", "hum.zzz.2", "hum.zzz.3"], MULES[0]
    pg, engine = store.PostgresRiskStore(), service.load_engine_module()
    for who in (*busy, *suspect, reader):
        await _post(client, sharing(1, who, SHARED_VPA))
    for who in busy:
        row = scored_row(engine, who, outcomes=(), signals=tuple(
            ("money_ask_no_milestone", f"hum.buyer.{who}.{i}") for i in range(5)))
        await pg.put_profile(who, **{**row, "risk_tier": "elevated",
                                     "risk_tags": {"money_ask_no_milestone": 1.0}})
    for who in (*suspect[:2], reader):
        await pg.put_profile(who, **own_elevated_row(who))
    # Two others suspect of their own and a crowd of busy ones: no notice.
    asking = sharing(2, reader, SHARED_VPA, signals=("money_ask",))
    assert (await _post(client, asking))["linkedFlagged"] is False
    await pg.put_profile(suspect[2], **own_elevated_row(suspect[2]))
    asking = sharing(3, reader, SHARED_VPA, signals=("money_ask",))
    assert (await _post(client, asking))["linkedFlagged"] is True


async def test_pg_a_ring_mate_written_before_risk_tags_is_still_scored(client, pool,
                                                                       wave2_engine):
    # A row from before migration 010 has a tier and no risk_tags: the engine scores it
    # (at most FLAG_UNSCORED_MAX of them) to tell whether it is suspect of its own.
    crew = (SCAM, *MULES[:3])
    for who in crew:
        await store.PostgresRiskStore().put_profile(who, **own_elevated_row(who))
        await _post(client, sharing(1, who, SHARED_VPA))
    await pool.execute("UPDATE profile_risk SET risk_tags = NULL")
    body = await _post(client, sharing(2, MULES[0], SHARED_VPA, signals=("money_ask",)))
    assert body["linkedFlagged"] is True


# -- RV3-RISK-06: a newer join is reported to the engine ---------------------------------


async def _replaced_burners(client, clock):
    """A mule and two burners share an id a hundred days ago; today the mule shares it
    again and two NEW burners join it: a ring of three again."""
    clock(-100)
    # A reviewer confirmed it then, on each account's own item (since contract W4
    # section 2 a ring with no holder is scored only after that): what makes MULES[0] a
    # ring member the engine was told of.
    await confirmed(service.get_store(), profiles=MULES[:5])
    for mule in MULES[:3]:
        await _post(client, sharing(1, mule, SHARED_VPA, day=-100))
    await _tier(client, MULES[0])
    clock(0)
    await _post(client, sharing(2, MULES[0], SHARED_VPA, session="S2"))
    for burner in MULES[3:5]:
        await _post(client, sharing(1, burner, SHARED_VPA))
    await _post(client, gate_record(3, sender=MULES[0], victim="hum.buyer.x", session="S3"))


async def test_a_ring_with_replaced_burners_is_reported_with_its_newest_join(
        client, fake_store, monkeypatch, wave2_engine, clock):
    sent = []
    real = mapping.shared_linkage_signal

    def spy(*args, **kwargs):
        out = real(*args, **kwargs)
        sent.append(out["detail"])
        return out

    monkeypatch.setattr(mapping, "shared_linkage_signal", spy)
    await _replaced_burners(client, clock)
    joined = [mapping.parse_ts(d["newestJoinedAt"]) for d in sent]
    assert all(d["accounts"] == 3 for d in sent)
    # Same size, a hundred days later: the join is what is new.
    assert joined[-1] - joined[0] > timedelta(days=99)


async def test_a_mule_whose_burners_are_replaced_keeps_its_ring(client, fake_store,
                                                               wave2_engine, clock):
    await _replaced_burners(client, clock)
    mule, burner = await _tier(client, MULES[0]), await _tier(client, MULES[3])
    assert mule["riskTier"] == burner["riskTier"] != "none"
    assert _ring_weight(fake_store, MULES[0]) >= _ring_weight(fake_store, MULES[3]) / 2


# -- RV3-RISK-08: the queue page is cut by the current score ----------------------------


async def _fading_and_fresh():
    """A "fading" account scored high six days ago and not written since, and a "fresh"
    one scored lower today: stored order fading first, current order fresh first."""
    engine = service.load_engine_module()
    sigs = (("identity_then_money", "hum.b.1"), ("identity_then_money", "hum.b.2"),
            ("money_ask_no_milestone", "hum.b.3"), ("fee_escalation", "hum.b.4"))
    fading = scored_row(engine, "hum.fading.1", outcomes=(), signals=sigs,
                        at=datetime.now(UTC) - timedelta(days=6))
    fresh = scored_row(engine, "hum.fresh.1", outcomes=(), signals=sigs[:3])
    assert fading["risk_score"] > fresh["risk_score"]
    return fading, fresh


async def _open_two(st, fading, fresh):
    await st.put_profile("hum.fading.1", **fading)
    await st.put_profile("hum.fresh.1", **fresh)
    for pid, key, row in (("hum.fading.1", "pair:a", fading), ("hum.fresh.1", "pair:b", fresh)):
        await st.open_review_item(profile_id=pid, conversation_key=key, session_id=None,
                                  reason="high_tier", risk_score=row["risk_score"],
                                  evidence={})


async def _assert_page(client):
    full = await _queue(client)
    assert [i["profileId"] for i in full] == ["hum.fresh.1", "hum.fading.1"]
    assert full[0]["riskScore"] > full[1]["riskScore"]
    r = await client.get("/api/v1/review-queue", params={"limit": 1})
    assert [i["profileId"] for i in r.json()["items"]] == ["hum.fresh.1"]


async def test_attack_rv3_08_a_decayed_account_does_not_keep_a_higher_one_off_the_page(
        client, fake_store):
    await _open_two(fake_store, *await _fading_and_fresh())
    await _assert_page(client)


async def test_pg_a_decayed_account_does_not_keep_a_higher_one_off_the_page(client, pool):
    await _open_two(store.PostgresRiskStore(), *await _fading_and_fresh())
    await _assert_page(client)


async def test_the_open_page_reads_a_bounded_number_of_items(client, fake_store, monkeypatch):
    for n in range(30):
        await _report(client, report_body(n, reporter=f"hum.rep.{n}", reported=f"hum.r.{n}"))
    peeks = _spy(monkeypatch, service, "_peek")
    r = await client.get("/api/v1/review-queue", params={"limit": 5})
    assert len(r.json()["items"]) == 5
    assert peeks["_peek"] <= 5 + service.REVIEW_PAGE_BATCH_EXTRA


# -- RV3-RISK-09: expiry counts from the last trigger ----------------------------------


async def test_attack_rv3_09_a_report_on_an_old_item_is_not_expired_unread(
        client, fake_store, monkeypatch):
    monkeypatch.setattr(settings, "risk_review_max_age_days", 60)
    await _post(client, gate_record(1))
    await _post(client, review_record(1, confidence=0.9))
    [item] = await _queue(client)
    fake_store.age(59)
    body = await _report(client, report_body(1))
    assert body["reviewItemId"] == item["id"]
    fake_store.age(2)
    assert (await service.expire_review_items())["expired"] == 0
    [still] = await _queue(client)
    assert still["id"] == item["id"] and still["reports"]
    # Quiet for the whole max age from that report, it expires like any other.
    fake_store.age(59)
    assert (await service.expire_review_items())["expired"] == 1


async def test_pg_a_report_on_an_old_item_is_not_expired_unread(client, pool, monkeypatch):
    monkeypatch.setattr(settings, "risk_review_max_age_days", 60)
    await _post(client, gate_record(1))
    await _post(client, review_record(1, confidence=0.9))
    await _age(pool, 59)
    await _report(client, report_body(1))
    await _age(pool, 2)
    assert (await service.expire_review_items())["expired"] == 0
    assert len(await _queue(client)) == 1
    await _age(pool, 59)
    assert (await service.expire_review_items())["expired"] == 1


# -- RV3-RISK-10: the review cap fits the largest review the model accepts --------------


async def test_attack_rv3_10_the_largest_review_the_model_accepts_is_not_refused(client):
    media = [{"url": "https://cdn.example/" + "m" * 9960} for _ in range(10)]
    assert MULTIMEDIA_MAX_BYTES - 100 < len(json.dumps(media)) <= MULTIMEDIA_MAX_BYTES
    body = {"reviewId": str(uuid.uuid4()), "targetProfileId": str(uuid.uuid4()),
            "raterProfileId": str(uuid.uuid4()),
            # Outside the BMP: 12 bytes each as an escaped surrogate pair.
            "reviewText": "\U0001F600" * REVIEW_TEXT_MAX_CHARS,
            "multimedia": media, "createdAt": datetime.now(UTC).isoformat()}
    DostReview.model_validate(body)
    raw = json.dumps(body).encode()          # ensure_ascii, as `requests` sends it
    assert len(raw) > 128 * 1024
    r = await client.post("/api/v1/reviews", content=raw,
                          headers={"content-type": "application/json"})
    assert r.status_code != 413


# -- RV3-RISK-11: the caps reach inside the free-form objects ---------------------------


async def test_attack_rv3_11_a_blob_nested_in_a_free_form_object_is_not_stored(
        client, fake_store):
    record = gate_record(1)
    record["context"] = {**record["context"], "blob": "A" * 50_000}
    record["detail"] = {"nested": {"x": "C" * 3000}}
    record["signals"] = [{"name": "money_ask", "confidence": 0.9, "detail": "B" * 5000},
                         {"name": "urgency", "confidence": 0.9,
                          "detail": {"why": "short", "dump": "D" * 3000}}]
    r = await client.post("/api/v1/signals", json=record)
    assert r.status_code == 202, r.text
    stored = fake_store.rows[-1]["record"]
    assert len(json.dumps(stored)) < 4096
    assert stored[signals_route.DROPPED_FIELDS_KEY] == [
        "context.blob", "detail.nested", "signals[0].detail", "signals[1].detail.dump"]
    # What the service reads, and what was small, is kept as sent.
    assert stored["context"]["dealStage"] == "none" and stored["context"]["turnIndex"] == 1
    assert stored["signals"][1]["detail"] == {"why": "short"}


async def test_the_keys_the_service_reads_survive_a_full_budget(client, fake_store):
    record = gate_record(1, signals=("money_ask",))
    # Tiny fields, more of them than the shared budget holds: it is used up to the byte.
    filler = {f"p{i}": "p" for i in range(signals_route.UNKNOWN_FIELDS_MAX_BYTES // 3 + 1)}
    record["context"] = {**filler, **record["context"], "dealStage": "price_agreed"}
    r = await client.post("/api/v1/signals", json=record)
    assert r.status_code == 202, r.text
    stored = fake_store.rows[-1]["record"]
    assert stored["context"]["dealStage"] == "price_agreed"
    assert stored[signals_route.DROPPED_FIELDS_KEY]


# -- RV3-RISK-12: reserved names ------------------------------------------------------


@pytest.mark.parametrize("prefix", [mapping.LINKAGE_CLEAR_PREFIX,
                                    mapping.LINKAGE_CONVERSATION_PREFIX])
async def test_attack_rv3_12_nothing_is_filed_under_a_reserved_conversation_key(
        client, fake_store, prefix):
    key = prefix + SHARED_VPA["hash"]
    r = await client.post("/api/v1/reports", json=report_body(1, conversationKey=key))
    assert r.status_code == 422
    r = await client.post("/api/v1/signals", json=gate_record(1, conversationKey=key))
    assert r.status_code == 422
    assert not fake_store.rows and not fake_store._mem.reports and not fake_store._mem.items


@pytest.mark.parametrize("name", ["expired", "Expired", " expired "])
async def test_attack_rv3_12_no_human_label_is_filed_as_the_expiry(client, fake_store, name):
    first = await _report(client, report_body(1))
    r = await client.post(f"/api/v1/review-queue/{first['reviewItemId']}/label",
                          json={"label": "benign", "reviewer": name})
    assert r.status_code == 422
    [item] = await _queue(client)
    assert item["id"] == first["reviewItemId"]
    assert SCAM == item["profileId"]


# -- W3-I3: an agent removal keeps the one-ask rule ------------------------------------


def _went_dark_tags(dark_record):
    engine = service.load_engine_module()
    ask = mapping.to_conversation_event(gate_record(1, signals=("money_ask",)))
    dark = mapping.to_conversation_event(dark_record)
    out, _ = engine.process_conversation({
        "conversationId": pair_key("hum.scam.1", "hum.victim.1"), "state": None,
        "events": [ask, dark]})
    return {t["tag"] for t in out["derivedTags"]}


def test_one_ask_then_removing_the_agent_is_went_dark_after_ask():
    # Since wave 3 the engine reads a went_dark that does not say how it happened as a
    # switch to INCOGNITO, which needs a second fact after a single ask. The mapper used
    # to drop the record's kind, so a con that asked once and then removed DOST's agent
    # derived nothing (integrator finding W3-I3).
    from tests.risk_fakes import protection_record
    removed = protection_record(2, "agent_removed", detail={"agentId": "agent.dost"})
    ev = mapping.to_conversation_event(removed)
    assert ev["signals"][0]["detail"] == {"kind": "agent_removed", "agentId": "agent.dost"}
    assert "went_dark_after_ask" in _went_dark_tags(removed)
    # The INCOGNITO switch keeps the wave-3 second-fact rule: one ask then the switch is
    # an ordinary privacy choice (the baker who takes an advance and goes private).
    incognito = protection_record(2, "mode_change")
    assert mapping.to_conversation_event(incognito)["signals"][0]["detail"] == {
        "kind": "mode_change", "to": "INCOGNITO"}
    assert "went_dark_after_ask" not in _went_dark_tags(incognito)
