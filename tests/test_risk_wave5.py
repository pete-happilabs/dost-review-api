"""Fraud layer wave 5, contract W5 section 1: one per-account ring rule (findings W4-I1,
W4-I2, W4-I4) on the risk service.

  W4-I1  a burner padded with two sock chats held a new seller's UPI id; she was
         ring-scored, flagged by (b) on her first ordinary ask, and flagged on every
         message once a reviewer correctly labelled a fake-officer burner's item (the
         ring-wide confirmedAt of rule (a))
  W4-I2  one innocent rail switch barred an established shopkeeper from holding her own
         id, and three fake-officer burners got her ring-scored and her buyers notified
  W4-I4  by design, a ring of quiet newcomers is not warned about before a reviewer
         labels each member's own item; a genuine ring of accounts suspect of their own
         still warns by (b)

Same rules as the earlier waves: what this service decides runs against whichever engine
is vendored and asserts no exact score.
"""
from datetime import timedelta
from pathlib import Path

import pytest

from app.risk import mapping, service, store
from tests.risk_fakes import gate_record
from tests.test_risk_wave2 import (
    RING,
    SHARED_VPA,
    _age,
    _label,
    _post,
    _queue,
    _tier,
    pattern_row,
    sharing,
    suspect_row,
)
from tests.test_risk_wave3 import _items, _tags

HIGH = ("high", "critical")
IDENT = ("1", "vpa", SHARED_VPA["hash"])
LINK = mapping.linkage_conversation(*IDENT)
SELLER = "hum.w5.seller"
HB = "hum.w5.socked"               # the burner with two sock chats, first on the id
BURN = [f"hum.w5.burn.{i}" for i in range(1, 4)]
PERSONA = BURN[0]                   # the fake officer among them
SHOP = "hum.w5.shop"
OFFICERS = [f"hum.w5.officer.{i}" for i in range(1, 4)]
CREW = [f"hum.w5.ring.{i}" for i in range(4)]


async def _chats(client, who, partners, *, reply=True):
    """`who` writes to `partners` other people; with `reply` they write too."""
    for k in range(1, partners + 1):
        pal = f"hum.w5.pal.{who}.{k}"
        if reply:
            await _post(client, gate_record(1, sender=pal, victim=who, session=f"P-{who}-{k}"))
        await _post(client, gate_record(2, sender=who, victim=pal, session=f"P-{who}-{k}"))


async def _persona_share(client, who, minute):
    """`who` claims an official identity to a mark of its own, then posts the shared id
    with an ask: suspect of its own words at scam level (authority_with_money)."""
    await _post(client, gate_record(1, sender=who, victim=f"hum.mark.{who}",
                                    session=f"M-{who}", signals=("identity_claim",),
                                    minute=minute))
    return await _post(client, sharing(2, who, SHARED_VPA, victim=f"hum.mark.{who}",
                                       session=f"M-{who}", signals=("money_ask",),
                                       minute=minute + 1))


async def _plain_share(client, who, minute, **over):
    return await _post(client, sharing(1, who, SHARED_VPA, victim=f"hum.mark.{who}",
                                       session=f"M-{who}", minute=minute, **over))


async def _ask_share(client, who, minute, n=2):
    return await _post(client, sharing(n, who, SHARED_VPA, victim=f"hum.mark.{who}",
                                       session=f"M-{who}", signals=("money_ask",),
                                       minute=minute))


async def _seller_share(client, n, minute, *, signals=("money_ask",)):
    return await _post(client, sharing(n, SELLER, SHARED_VPA, victim=f"hum.buyer.{n}",
                                       session=f"V-{n}", signals=signals, minute=minute))


def _quiet(answers):
    """No ring tag, no notice, below "high": what an honest account must see. A tier
    read carries no derivedTags."""
    for body in answers:
        assert body["linkedFlagged"] is False, body
        assert RING not in body.get("derivedTags", ()), body
        assert body["riskTier"] not in HIGH, body


def _row(fake_store, who):
    return fake_store._mem.linkage[(*IDENT, who)]


# -- W4-I1 case g: a socked burner first, three fresh burners, a new seller ----------


async def _case_g(client, aged, *, socks_reply):
    """The integrator's case g. HB talks to two socks and posts the new seller's public
    UPI id first; three fresh burners post it, the first of them with an official
    persona and an ask; she then shares it with an ordinary advance ask to two buyers.
    A reviewer labels the persona burner's linkage_ring item scam - correctly. Then she
    writes again, once with her id and an ask, once with nothing at all.

    With `socks_reply` the socks wrote back, and long before the id was first seen:
    HB is the holder whatever the history rule says, and only the per-account rule
    stands between her and the notice."""
    await _chats(client, HB, 2, reply=socks_reply)
    if socks_reply:
        await aged(40)
    await _plain_share(client, HB, minute=1)
    await _persona_share(client, PERSONA, minute=3)
    for i, who in enumerate(BURN[1:]):
        await _ask_share(client, who, minute=6 + i)
    answers = [await _seller_share(client, n, minute=10 + n) for n in (1, 2)]
    await _tier(client, PERSONA)
    [item] = _items(await _queue(client), reason="linkage_ring", profile=PERSONA)
    await _label(client, item["id"], "scam")
    answers.append(await _seller_share(client, 3, minute=20))
    answers.append(await _post(client, gate_record(4, sender=SELLER, victim="hum.buyer.1",
                                                   session="V-1", minute=21)))
    answers.append(await _tier(client, SELLER))
    return answers


@pytest.mark.parametrize("socks_reply", [False, True])
async def test_attack_w4_i1_case_g_leaves_the_new_seller_unflagged(
        client, fake_store, wave2_engine, socks_reply):
    async def aged(days):
        fake_store.age(days)
    _quiet(await _case_g(client, aged, socks_reply=socks_reply))
    assert RING not in _tags(fake_store, SELLER)
    assert _row(fake_store, SELLER)["scored_at"] is None
    # She is in front of a human, held: as one nobody can tell apart when the socks
    # bought nothing, as not suspect of her own when HB does hold the id.
    [hers] = _items(await _queue(client), reason="linkage_ring", profile=SELLER)
    assert hers["rings"][0]["held"] is True
    assert hers["rings"][0]["heldAs"] == (service.HELD_NOT_SUSPECT if socks_reply
                                          else service.HELD_NO_HOLDER)
    # The burner the reviewer named is scored and flagged; the silent burners are not.
    assert (await _tier(client, PERSONA))["linkedFlagged"] is True
    assert RING in _tags(fake_store, PERSONA)
    for who in BURN[1:]:
        assert RING not in _tags(fake_store, who)


async def test_pg_attack_w4_i1_case_g_leaves_the_new_seller_unflagged(client, pool,
                                                                      wave2_engine):
    async def aged(days):
        await _age(pool, days)
    _quiet(await _case_g(client, aged, socks_reply=True))
    row = await pool.fetchrow("SELECT scored_at, held_as FROM linkage_key "
                              "WHERE profile_id = $1", SELLER)
    assert row["scored_at"] is None and row["held_as"] == service.HELD_NOT_SUSPECT


@pytest.mark.parametrize("socks_reply", [False, True])
async def test_socks_buy_history_only_when_they_were_here_before_the_id(
        client, fake_store, socks_reply):
    # Sock chats that never answer, or are opened once the id is in play, are no
    # history (finding W4-I1): HB holds nothing. Real people who wrote before do.
    await _chats(client, HB, 2, reply=socks_reply)
    if socks_reply:
        fake_store.age(40)
    await _plain_share(client, HB, minute=1)
    for minute, who in enumerate(BURN[1:3], start=5):
        await _plain_share(client, who, minute=minute)
    await _tier(client, HB)
    [item] = _items(await _queue(client), reason="linkage_ring", profile=HB)
    assert item["rings"][0]["heldAs"] == (service.HELD_AS_HOLDER if socks_reply
                                          else service.HELD_NO_HOLDER)


@pytest.mark.parametrize("where", ["memory", "pg"])
async def test_history_counts_only_people_active_before_the_given_time(where, fake_store,
                                                                       pool):
    st = fake_store if where == "memory" else store.PostgresRiskStore()

    async def chat(a, b, key):
        await st.note_activity(profile_id=a, conversation_key=key, counterparty=b)

    await chat("hum.old", "hum.h", "k1")          # hum.old wrote before the cut
    await chat("hum.h", "hum.old", "k1")
    await chat("hum.h", "hum.silent", "k2")       # hum.silent never wrote
    await chat("hum.h", "hum.late", "k3")
    if where == "memory":
        fake_store.age(5)
    else:
        await _age(pool, 5)
    cut = service.datetime.now(service.UTC) - timedelta(days=1)
    await chat("hum.late", "hum.h", "k3")         # hum.late wrote only after the cut
    every = (await st.service_history(["hum.h"], cap=8))["hum.h"]
    assert every["conversations"] == 3
    before = (await st.service_history(["hum.h"], counterparties_before=cut, cap=8))["hum.h"]
    assert before["conversations"] == 1 and before["firstSeenAt"] is not None
    # The other exclusions still apply on top.
    none = (await st.service_history(["hum.h"], exclude_profiles=["hum.old"],
                                     counterparties_before=cut, cap=8))["hum.h"]
    assert (none["conversations"], none["firstSeenAt"]) == (0, None)


# -- W4-I2: one rail switch does not cost a shopkeeper her own id ---------------------


async def _shopkeeper(client, aged):
    """An established shopkeeper (a month, five buyers who write to her) posts her id
    first, offers one buyer a bank transfer when UPI is down (rail_switch), and an hour
    later three fake-officer burners post it, each with a persona and an ask. Then she
    asks two more buyers to pay. Returns her answers."""
    for k in range(5):
        await _post(client, gate_record(1, sender=f"hum.w5.cust.{k}", victim=SHOP,
                                        session=f"C-{k}"))
        await _post(client, gate_record(2, sender=SHOP, victim=f"hum.w5.cust.{k}",
                                        session=f"C-{k}"))
    await aged(30)
    answers = [await _post(client, gate_record(1, sender=SHOP, victim="hum.w5.b1",
                                               session="SB1", signals=("money_ask",),
                                               minute=0))]
    answers.append(await _post(client, sharing(2, SHOP, SHARED_VPA, victim="hum.w5.b1",
                                               session="SB1", minute=1,
                                               signals=("payment_method_switch",))))
    for i, who in enumerate(OFFICERS):
        await _persona_share(client, who, minute=61 + 2 * i)
    for n in (2, 3):
        answers.append(await _post(client, sharing(1, SHOP, SHARED_VPA,
                                                   victim=f"hum.w5.b{n}", session=f"SB{n}",
                                                   signals=("money_ask",), minute=70 + n)))
    return answers


async def test_attack_w4_i2_a_rail_switch_does_not_cost_the_shopkeeper_her_id(
        client, fake_store, wave2_engine):
    async def aged(days):
        fake_store.age(days)
    answers = await _shopkeeper(client, aged)
    _quiet(answers)
    read = await _tier(client, SHOP)
    assert read["linkedFlagged"] is False and RING not in _tags(fake_store, SHOP)
    # She IS "elevated" of her own (the rail switch), and holds her id all the same.
    standing, tags = await service._peek_tags(SHOP)
    assert service._own_elevated(standing["riskTier"], tags)
    assert not service._scam_suspect(standing["riskTier"], tags)
    [item] = _items(await _queue(client), reason="linkage_ring", profile=SHOP)
    assert (item["rings"][0]["held"], item["rings"][0]["heldAs"]) == (
        True, service.HELD_AS_HOLDER)
    # The fake officers are scored (each on its next record or tier read).
    for who in OFFICERS:
        await _tier(client, who)
        assert RING in _tags(fake_store, who)


async def test_pg_attack_w4_i2_a_rail_switch_does_not_cost_the_shopkeeper_her_id(
        client, pool, wave2_engine):
    async def aged(days):
        await _age(pool, days)
    _quiet(await _shopkeeper(client, aged))
    row = await pool.fetchrow("SELECT scored_at, held_as FROM linkage_key "
                              "WHERE profile_id = $1", SHOP)
    assert row["scored_at"] is None and row["held_as"] == service.HELD_AS_HOLDER


async def test_an_own_elevated_holder_is_not_judged_again_on_every_message(
        client, fake_store, wave2_engine):
    # Released at the bar that would end the hold (scam level for a holder), not at
    # "elevated": at that bar the shopkeeper was judged again, held again and her item
    # given a trigger on every message she wrote.
    async def aged(days):
        fake_store.age(days)
    await _shopkeeper(client, aged)
    held = service.metrics.snapshot()["names"]["linkageRingsHeldAs"]["holder"]
    [item] = _items(await _queue(client), reason="linkage_ring", profile=SHOP)
    for n in range(4, 7):
        await _post(client, sharing(1, SHOP, SHARED_VPA, victim=f"hum.w5.b{n}",
                                    session=f"SB{n}", signals=("money_ask",), minute=80 + n))
        await _tier(client, SHOP)
    assert service.metrics.snapshot()["names"]["linkageRingsHeldAs"]["holder"] == held
    [again] = _items(await _queue(client), reason="linkage_ring", profile=SHOP)
    assert len(again["triggers"]) == len(item["triggers"])


async def test_a_holder_that_turns_scammer_still_loses_the_shield(client, fake_store,
                                                                  wave2_engine):
    # The bar moved, the W4R-04 rule did not: at scam level the hold ends.
    async def aged(days):
        fake_store.age(days)
    await _shopkeeper(client, aged)
    await _post(client, gate_record(5, sender=SHOP, victim="hum.w5.mark", session="SM",
                                    signals=("identity_claim",), minute=90))
    ask = await _post(client, sharing(6, SHOP, SHARED_VPA, victim="hum.w5.mark",
                                      session="SM", signals=("money_ask",), minute=91))
    assert RING in _tags(fake_store, SHOP) and ask["linkedFlagged"] is True


def test_the_scam_bar_is_scam_class_a_gate_reject_a_label_or_high():
    elevated = "elevated"
    # Pattern tags honest sellers write bar nothing...
    for tag in ("rail_switch", "payment_method_switch", "money_ask_no_milestone",
                "identity_claim", "identity_then_money"):
        assert not service._scam_suspect(elevated, {tag: 1.0}), tag
    # ...the scam class, any gate reject and a reviewer's scam label do...
    for tag in (*mapping.SCAM_CLASS_TAGS, "hard_reject_threat", "hard_reject_malware",
                "reviewer_confirmed_scam"):
        assert service._scam_suspect(elevated, {tag: 1.0}), tag
        assert not service._scam_suspect(elevated, {tag: 0.01}), tag      # faded
    # ...and so does "high" or above, when it is the account's own.
    assert service._scam_suspect("high", {"rail_switch": 1.0})
    assert not service._scam_suspect("high", {"linked_identifier_ring": 1.0,
                                              "reported_by_counterparty": 1.0})


def test_the_scam_class_mirrors_the_engines():
    engine = service.load_engine_module()
    theirs = getattr(engine, "SCAM_CLASS_TAGS", None)
    assert theirs is not None, (
        "the vendored engine predates wave 5 (no SCAM_CLASS_TAGS): copy "
        "../dost-reputation/engine.py over vendor/engine.py")
    assert set(mapping.SCAM_CLASS_TAGS) == set(theirs)


async def test_the_no_holder_exemption_takes_the_same_bar(client, fake_store, wave2_engine):
    # Four fresh accounts on one id, so nobody holds it. One is "elevated" by a pattern
    # of its own, one by an official persona with an ask: only the second is scored.
    pattern, scam = "hum.w5.pattern", "hum.w5.scam"
    fake_store.prof[pattern] = pattern_row(pattern)
    fake_store.prof[scam] = suspect_row(scam)
    for minute, who in enumerate((pattern, scam, *BURN[1:3]), start=1):
        await _plain_share(client, who, minute=minute)
    for who in (pattern, scam):
        await _tier(client, who)
    assert RING not in _tags(fake_store, pattern) and RING in _tags(fake_store, scam)
    assert _row(fake_store, pattern)["held_as"] == service.HELD_NO_HOLDER


# -- rule (a) per account, rule (b) needs the sender suspect of its own ---------------


async def _holder_ring_with_suspect_joiner(client, fake_store):
    """An established holder; a joiner suspect at scam level of its own (ring-scored); a
    fake officer (ring-scored). A reviewer labels the fake officer's ring item scam,
    which confirms the ring. Until finding RW5-01 the joiner here was only "elevated"
    by a pattern, which a ring with a holder scored; now that is held (not_suspect)."""
    await _chats(client, SHOP, 3)
    fake_store.age(30)
    await _plain_share(client, SHOP, minute=0)
    joiner = "hum.w5.joiner"
    fake_store.prof[joiner] = suspect_row(joiner)
    await _plain_share(client, joiner, minute=5)
    await _persona_share(client, OFFICERS[0], minute=7)
    await _tier(client, joiner)
    await _tier(client, OFFICERS[0])
    assert RING in _tags(fake_store, joiner)
    [item] = _items(await _queue(client), reason="linkage_ring", profile=OFFICERS[0])
    await _label(client, item["id"], "scam")
    return joiner


async def test_rule_a_is_the_senders_own_label_not_the_rings(client, fake_store,
                                                             wave2_engine):
    joiner = await _holder_ring_with_suspect_joiner(client, fake_store)
    plain = await _post(client, gate_record(3, sender=joiner, victim="hum.w5.jb",
                                            session="JB", minute=20))
    assert plain["linkedFlagged"] is False
    assert (await _tier(client, joiner))["linkedFlagged"] is False
    # Labelling HER item is what flags her.
    [hers] = _items(await _queue(client), reason="linkage_ring", profile=joiner)
    await _label(client, hers["id"], "scam")
    assert (await _tier(client, joiner))["linkedFlagged"] is True


async def test_rule_b_needs_the_sender_suspect_of_its_own(client, fake_store,
                                                          wave2_engine):
    # A sender whose row says the ring scores it (an earlier rule did) but who is
    # suspect of nothing of its own now, three fake officers on its id: its ordinary
    # ask is not enough (contract W5 section 1).
    sender = "hum.w5.asker"
    await _plain_share(client, sender, minute=0)
    for i, who in enumerate(OFFICERS):
        await _persona_share(client, who, minute=2 + 2 * i)
    for who in OFFICERS:
        await _tier(client, who)
    # Scored today at today's size: nothing is pending, so the ring is not judged again
    # and the row's word stands.
    row = _row(fake_store, sender)
    row["scored_at"], row["held_at"], row["held_as"] = fake_store._now(), None, None
    row["scored_accounts"] = 4
    ask = await _ask_share(client, sender, minute=20)
    assert ask["linkedAccounts"] == 3 and ask["linkedFlagged"] is False
    # The control: the same sender with an official persona of its own is flagged.
    await _post(client, gate_record(5, sender=sender, victim=f"hum.mark.{sender}",
                                    session=f"M-{sender}", signals=("identity_claim",),
                                    minute=21))
    ask = await _ask_share(client, sender, minute=22, n=6)
    assert ask["linkedFlagged"] is True


async def test_held_joiners_are_not_counted_for_b(client, fake_store, wave2_engine):
    # An established holder, two plain joiners (held: not suspect of their own), one
    # fake officer. A second fake officer asks its victim: of the three OTHER accounts
    # only one is in the ring, so no notice. Counting every account but the holder
    # gave three, which is how three fresh burners, two of them silent, became a ring
    # against the new seller of finding W4-I1.
    await _chats(client, SHOP, 3)
    fake_store.age(30)
    await _plain_share(client, SHOP, minute=0)
    for minute, who in enumerate(BURN[1:3], start=2):
        await _plain_share(client, who, minute=minute)
    await _persona_share(client, OFFICERS[0], minute=5)
    for who in (*BURN[1:3], OFFICERS[0]):
        await _tier(client, who)
    ask = await _persona_share(client, OFFICERS[1], minute=8)
    assert RING in ask["derivedTags"]
    assert ask["linkedAccounts"] == 4 and ask["linkedFlagged"] is False
    # Two more fake officers make three in the ring: now it warns.
    for minute, who in enumerate(OFFICERS[2:], start=11):
        await _persona_share(client, who, minute=minute)
    await _tier(client, OFFICERS[2])
    extra = "hum.w5.officer.4"
    await _persona_share(client, extra, minute=14)
    await _tier(client, OFFICERS[0])
    ask = await _post(client, sharing(9, OFFICERS[1], SHARED_VPA,
                                      victim=f"hum.mark.{OFFICERS[1]}",
                                      session=f"M-{OFFICERS[1]}", signals=("money_ask",),
                                      minute=20))
    assert ask["linkedFlagged"] is True


# -- W4-I4: a genuine ring still warns by (b); a quiet one waits for the labels -------


async def _genuine_ring(client):
    """Four fresh accounts, each running an official persona and an ask of its own, on
    one mule id; then the fourth asks its next victim to pay. Returns that answer."""
    for i, who in enumerate(CREW):
        await _persona_share(client, who, minute=1 + 2 * i)
    for who in CREW[:3]:
        await _tier(client, who)
    victim = "hum.w5.ring.victim"
    return await _post(client, sharing(9, CREW[3], SHARED_VPA, victim=victim,
                                       session="RV", signals=("money_ask",), minute=20))


async def test_a_genuine_ring_of_own_elevated_accounts_still_flags_by_b(
        client, fake_store, wave2_engine):
    ask = await _genuine_ring(client)
    assert ask["linkedAccounts"] == 3 and ask["linkedFlagged"] is True
    assert all(RING in _tags(fake_store, who) for who in CREW)
    # No reviewer was involved: nothing is confirmed.
    assert service.metrics.snapshot()["counts"].get("linkageRingsConfirmed", 0) == 0


async def test_pg_a_genuine_ring_of_own_elevated_accounts_still_flags_by_b(
        client, pool, wave2_engine):
    ask = await _genuine_ring(client)
    assert ask["linkedFlagged"] is True


async def test_a_genuine_ring_with_a_holder_still_flags_by_b(client, fake_store,
                                                             wave2_engine):
    # The mule id is an established account's, which stays quiet; four fake officers
    # use it. They are scored on a ring that has a holder and warn by (b) all the same.
    await _chats(client, HB, 3)
    fake_store.age(30)
    await _plain_share(client, HB, minute=0)
    ask = await _genuine_ring(client)
    assert ask["linkedAccounts"] == 4 and ask["linkedFlagged"] is True
    assert RING not in _tags(fake_store, HB)


async def test_a_starved_ring_of_quiet_newcomers_waits_for_each_label(client, fake_store,
                                                                      wave2_engine):
    # W4-I4, recorded by design: newcomers that share one id and ask only ordinarily
    # are not warned about before a reviewer labels each one's own item.
    quiet = [f"hum.w5.quiet.{i}" for i in range(4)]
    for minute, who in enumerate(quiet, start=1):
        await _ask_share(client, who, minute=minute)
    for who in quiet[:3]:
        await _tier(client, who)
    [first] = _items(await _queue(client), reason="linkage_ring", profile=quiet[0])
    await _label(client, first["id"], "scam")
    ask = await _ask_share(client, quiet[3], minute=10, n=3)
    assert ask["linkedFlagged"] is False and RING not in _tags(fake_store, quiet[3])
    assert (await _tier(client, quiet[0]))["linkedFlagged"] is True


# -- review of wave 5: one bar, holder or no holder (finding RW5-01) -------------------


async def _socked_holder_and_switching_seller(client, aged, *, sock_lead_minutes=None):
    """Finding RW5-01. HB's two socks write to it and it answers; then HB posts a new
    seller's public UPI id first, and three fake officers post it, each with a persona
    and an ask. The seller asks buyer 1 for the advance, offers buyer 1 a bank transfer
    when buyer 1 says UPI fails (payment_method_switch: one rail switch, which a fake
    buyer can ask for), then asks buyer 2. Returns her three answers and the minute
    (past BASE) HB posted the id at.

    With `sock_lead_minutes` the socks wrote only that long before HB posted the id
    (aged by `aged` days otherwise): anything before the first sighting counts."""
    await _chats(client, HB, 2, reply=True)
    if sock_lead_minutes is None:
        await aged(3)
        m0 = 1
    else:
        await aged(1 / 24)                  # the sock chats were an hour ago
        m0 = _minutes_ago(60 - sock_lead_minutes)
    await _plain_share(client, HB, minute=m0)
    for i, who in enumerate(OFFICERS):
        await _persona_share(client, who, minute=m0 + 3 + 2 * i)
    for who in OFFICERS:
        await _tier(client, who)
    answers = [await _post(client, sharing(1, SELLER, SHARED_VPA, victim="hum.buyer.1",
                                           session="V-1", signals=("money_ask",),
                                           minute=m0 + 20))]
    answers.append(await _post(client, gate_record(2, sender=SELLER, victim="hum.buyer.1",
                                                   session="V-1", minute=m0 + 21,
                                                   signals=("payment_method_switch",))))
    answers.append(await _post(client, sharing(3, SELLER, SHARED_VPA, victim="hum.buyer.2",
                                               session="V-2", signals=("money_ask",),
                                               minute=m0 + 22)))
    return answers, m0


def _minutes_ago(minutes):
    """The `minute` (past BASE) that stamps a record `minutes` before now."""
    from tests.risk_fakes import BASE
    return int((service.datetime.now(service.UTC) - BASE).total_seconds() // 60) - minutes


@pytest.mark.parametrize("sock_lead_minutes", [None, 30])
async def test_attack_rw5_01_one_rail_switch_does_not_get_a_new_seller_ring_scored(
        client, fake_store, wave2_engine, sock_lead_minutes):
    async def aged(days):
        fake_store.age(days)
    answers, m0 = await _socked_holder_and_switching_seller(
        client, aged, sock_lead_minutes=sock_lead_minutes)
    _quiet(answers)
    _quiet([await _tier(client, SELLER)])
    assert RING not in _tags(fake_store, SELLER)
    # The rail switch DID make her "elevated" of her own; that is not the bar.
    standing, tags = await service._peek_tags(SELLER)
    assert service._own_elevated(standing["riskTier"], tags)
    assert not service._scam_suspect(standing["riskTier"], tags)
    # HB does hold the id (the socks wrote before it was first seen), so she is held as
    # not suspect of her own: not released by the switch, not scored.
    await _tier(client, HB)
    assert _row(fake_store, HB)["held_as"] == service.HELD_AS_HOLDER
    row = _row(fake_store, SELLER)
    assert row["scored_at"] is None and row["held_as"] == service.HELD_NOT_SUSPECT
    # Her next messages do not judge her again (released only at scam level,
    # _released): no second hold, no trigger per message on her item. (Plain ones: a
    # few more advance asks inside the hour take her to "high" of her own, a cost of
    # the engine's, finding RW5-04.)
    held = service.metrics.snapshot()["names"]["linkageRingsHeldAs"][service.HELD_NOT_SUSPECT]
    [item] = _items(await _queue(client), reason="linkage_ring", profile=SELLER)
    for n in (4, 5):
        _quiet([await _post(client, gate_record(n, sender=SELLER, victim="hum.buyer.2",
                                                session="V-2", minute=m0 + 20 + n))])
    names = service.metrics.snapshot()["names"]["linkageRingsHeldAs"]
    assert names[service.HELD_NOT_SUSPECT] == held
    [again] = _items(await _queue(client), reason="linkage_ring", profile=SELLER)
    assert len(again["triggers"]) == len(item["triggers"])
    # A fourth fake officer grows the ring: she is judged again, by the same bar.
    await _persona_share(client, "hum.w5.officer.4", minute=m0 + 26)
    _quiet([await _post(client, gate_record(6, sender=SELLER, victim="hum.buyer.2",
                                            session="V-2", minute=m0 + 28))])
    assert RING not in _tags(fake_store, SELLER)
    assert _row(fake_store, SELLER)["scored_accounts"] == 6


async def test_pg_attack_rw5_01_one_rail_switch_does_not_get_a_new_seller_ring_scored(
        client, pool, wave2_engine):
    async def aged(days):
        await _age(pool, days)
    _quiet((await _socked_holder_and_switching_seller(client, aged))[0])
    row = await pool.fetchrow("SELECT scored_at, held_as FROM linkage_key "
                              "WHERE profile_id = $1", SELLER)
    assert row["scored_at"] is None and row["held_as"] == service.HELD_NOT_SUSPECT


async def test_a_not_suspect_hold_ends_at_scam_level(client, fake_store, wave2_engine):
    # The other half of the one bar: the same seller, held, who then runs an official
    # persona with an ask is released and scored, and warned about by (b).
    async def aged(days):
        fake_store.age(days)
    await _socked_holder_and_switching_seller(client, aged)
    await _post(client, gate_record(4, sender=SELLER, victim="hum.buyer.3", session="V-3",
                                    signals=("identity_claim",), minute=30))
    ask = await _post(client, sharing(5, SELLER, SHARED_VPA, victim="hum.buyer.3",
                                      session="V-3", signals=("money_ask",), minute=31))
    assert RING in ask["derivedTags"] and ask["linkedFlagged"] is True
    assert _row(fake_store, SELLER)["held_at"] is None


# -- review of wave 5: the history cut-off and the scam bar for the others (RW5-02) ----


async def test_socks_that_first_write_after_the_id_is_posted_buy_nothing(client, fake_store,
                                                                         wave2_engine):
    # HB posts the seller's id two days ago; half an hour ago two socks write to HB and
    # it answers (after the id was in play, before the others joined); minutes ago two
    # burners and the seller post it. The cut-off is the id's FIRST sighting, not now
    # and not the latest one: the socks buy nothing, nobody holds the id.
    await _plain_share(client, HB, minute=1)
    socks = [f"hum.w5.latesock.{k}" for k in (1, 2)]
    for k, pal in enumerate(socks, start=1):
        await _post(client, gate_record(1, sender=pal, victim=HB, session=f"L-{k}"))
        await _post(client, gate_record(2, sender=HB, victim=pal, session=f"L-{k}"))
    half_hour = service.timedelta(minutes=30)
    for (who, _), row in fake_store._mem.activity.items():
        if who in socks:
            row["first"] -= half_hour
            row["at"] -= half_hour
    for minute, who in enumerate(BURN[1:3], start=_minutes_ago(5)):
        await _plain_share(client, who, minute=minute)
    await _seller_share(client, 1, minute=_minutes_ago(2))
    for who in (SELLER, HB):
        await _tier(client, who)
        assert _row(fake_store, who)["held_as"] == service.HELD_NO_HOLDER


@pytest.mark.parametrize("where", ["memory", "pg"])
async def test_a_counterparty_active_before_and_after_the_cut_counts(where, fake_store, pool):
    # A real customer who first wrote long ago and still writes: its FIRST message is
    # what dates it, not its latest.
    st = fake_store if where == "memory" else store.PostgresRiskStore()
    await st.note_activity(profile_id="hum.old", conversation_key="k1", counterparty="hum.h")
    await st.note_activity(profile_id="hum.h", conversation_key="k1", counterparty="hum.old")
    if where == "memory":
        fake_store.age(5)
    else:
        await _age(pool, 5)
    cut = service.datetime.now(service.UTC) - timedelta(days=1)
    await st.note_activity(profile_id="hum.old", conversation_key="k1", counterparty="hum.h")
    got = (await st.service_history(["hum.h"], counterparties_before=cut, cap=8))["hum.h"]
    assert got["conversations"] == 1


async def test_b_counts_only_mates_suspect_at_scam_level_on_a_ring_with_no_holder(
        client, fake_store, wave2_engine):
    # Fresh accounts only, so nobody holds the id: two fake officers and one account
    # "elevated" by a pattern of its own (held, not scored). A third officer asks its
    # victim: two OTHER accounts are in the ring, not three, so no notice. A fourth
    # officer makes three.
    pattern = "hum.w5.pattern"
    fake_store.prof[pattern] = pattern_row(pattern)
    await _persona_share(client, OFFICERS[0], minute=1)
    await _persona_share(client, OFFICERS[1], minute=3)
    await _plain_share(client, pattern, minute=5)
    for who in (*OFFICERS[:2], pattern):
        await _tier(client, who)
    assert RING not in _tags(fake_store, pattern)
    ask = await _persona_share(client, OFFICERS[2], minute=7)
    assert ask["linkedAccounts"] == 3 and ask["linkedFlagged"] is False
    extra = "hum.w5.officer.4"
    await _persona_share(client, extra, minute=10)
    await _tier(client, extra)
    ask = await _post(client, sharing(9, OFFICERS[2], SHARED_VPA,
                                      victim=f"hum.mark.{OFFICERS[2]}",
                                      session=f"M-{OFFICERS[2]}", signals=("money_ask",),
                                      minute=20))
    assert ask["linkedFlagged"] is True


# -- migration 012 ----------------------------------------------------------------------


async def test_012_lets_a_hold_be_not_suspect_and_runs_twice(pool):
    sql = (Path(__file__).parent.parent / "migrations"
           / "012_ring_hold_not_suspect.sql").read_text(encoding="utf-8")
    await pool.execute(sql)
    await pool.execute(sql)
    defs = await pool.fetch("SELECT pg_get_constraintdef(oid) AS d FROM pg_constraint "
                            "WHERE conrelid = 'linkage_key'::regclass AND contype = 'c' "
                            "AND pg_get_constraintdef(oid) LIKE '%held_as%'")
    assert len(defs) == 1 and "not_suspect" in defs[0]["d"]
    pg = store.PostgresRiskStore()
    at = service.datetime.now(service.UTC)
    await pg.observe_linkage(salt_version="1", hash_kind="vpa", hash="w5h", profile_id="p",
                             role="own", at=at)
    await pg.mark_linkage_scored(salt_version="1", hash_kind="vpa", hash="w5h",
                                 profile_id="p", accounts=3, held=service.HELD_NOT_SUSPECT)
    assert await pool.fetchval("SELECT held_as FROM linkage_key WHERE profile_id = 'p'") == (
        service.HELD_NOT_SUSPECT)
    with pytest.raises(Exception, match="check"):
        await pool.execute("UPDATE linkage_key SET held_as = 'anything' WHERE profile_id = 'p'")
