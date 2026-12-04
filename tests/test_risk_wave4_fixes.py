"""Fraud layer wave 4, the reviewer's findings W4R-01..W4R-10 on the risk service.

Each attack is reproduced as the reviewer ran it, against the fake store and, where the
finding names it, Postgres. Same rules as the earlier waves: what this service decides
runs against whichever engine is vendored and asserts no exact score.

  W4R-01  a correct scam label on a burner's ring item convicted the held new seller
  W4R-02  a later "established" burner took the holder slot from a seller who was first
  W4R-03  a planted lead made a silent no-history burner the holder of her id
  W4R-04  a holder that turned scammer kept its shield
  W4R-05  decoy rings pushed a genuine ring out of linkedFlagged (b)
  W4R-06  an uncorroborated conversation_review_scam counted as the account's own
  W4R-07  a ring member held while a scam label commits was never brought forward
  W4R-08  wave-4 rules no test held (the reviewer's surviving mutants)
  W4R-09  oldestOpenReviewItemIdleDays is the most idle item's idle time
  W4R-10  burners kept an honest seller's linkage row past retention
"""
import asyncio

import pytest

from app.config import settings
from app.risk import mapping, service, store
from tests.risk_fakes import gate_record, scored_row
from tests.test_risk_wave2 import (
    RING,
    SHARED_VPA,
    _age,
    _label,
    _post,
    _queue,
    _report,
    _tier,
    entity,
    pattern_row,
    report_body,
    review_record,
    sharing,
    suspect_row,
)
from tests.test_risk_wave3 import _items, _tags

HIGH = ("high", "critical")
IDENT = ("1", "vpa", SHARED_VPA["hash"])
LINK = mapping.linkage_conversation(*IDENT)
SELLER = "hum.newseller.1"
SILENT = "hum.silent.1"            # the burner that would take the holder slot
BURN = [f"hum.burn.{i}" for i in range(1, 6)]
CREW = [f"hum.ring.{i}" for i in range(4)]


async def _history(client, who, partners=3):
    """`who` chats with `partners` other people, who write too: history of its own, once
    aged past the identifier's first sighting (contract W5 section 1)."""
    for k in range(1, partners + 1):
        await _post(client, gate_record(1, sender=f"hum.sock.{who}.{k}", victim=who,
                                        session=f"P-{who}-{k}"))
        await _post(client, gate_record(2, sender=who, victim=f"hum.sock.{who}.{k}",
                                        session=f"P-{who}-{k}"))


async def _scammy_share(client, who, minute):
    """`who` claims an official identity to a mark of its own, then posts the shared id
    as its own with an ask: suspect for its own words."""
    await _post(client, gate_record(1, sender=who, victim=f"hum.mark.{who}",
                                    session=f"M-{who}", signals=("identity_claim",),
                                    minute=minute))
    return await _post(client, sharing(2, who, SHARED_VPA, victim=f"hum.mark.{who}",
                                       session=f"M-{who}", signals=("money_ask",),
                                       minute=minute + 1))


async def _plain_share(client, who, minute):
    return await _post(client, sharing(1, who, SHARED_VPA, victim=f"hum.mark.{who}",
                                       session=f"M-{who}", minute=minute))


async def _seller_share(client, n, minute):
    return await _post(client, sharing(n, SELLER, SHARED_VPA, victim=f"hum.buyer.{n}",
                                       session=f"V-{n}", signals=("money_ask",),
                                       minute=minute))


def _unpoisoned(answers):
    for body in answers:
        assert body["linkedFlagged"] is False, body
        assert RING not in body["derivedTags"], body
        assert body["riskTier"] not in HIGH, body


async def _seller_row(pool):
    return await pool.fetchrow("SELECT scored_at, held_at, held_as FROM linkage_key "
                               "WHERE profile_id = $1", SELLER)


# -- W4R-01: a scam label ends the hold of the account it is about, nobody else's --------


async def _burners_first_then_seller(client):
    """W3-I2 (d): burner 1 (a scammer by its own words) and burner 2 post the new
    seller's id first; she shares it; the reviewer works the top ring item - burner 1's
    - and labels it scam, which is right about burner 1."""
    await _scammy_share(client, BURN[0], minute=1)
    await _plain_share(client, BURN[1], minute=3)
    held = await _seller_share(client, 1, minute=10)
    await _tier(client, BURN[0])
    queue = await _queue(client)
    # The queue puts the burner first: the natural order to work it in.
    rings = [i["profileId"] for i in _items(queue, reason="linkage_ring")]
    assert rings.index(BURN[0]) < rings.index(SELLER)
    [item] = _items(queue, reason="linkage_ring", profile=BURN[0])
    await _label(client, item["id"], "scam")
    return held, await _seller_share(client, 2, minute=20)


async def test_attack_w4r_01_a_true_label_on_a_burner_does_not_convict_the_seller(
        client, fake_store, wave2_engine):
    held, after = await _burners_first_then_seller(client)
    read = await _tier(client, SELLER)
    _unpoisoned([held, after])
    assert read["linkedFlagged"] is False and RING not in _tags(fake_store, SELLER)
    # She is still in front of a human, held, the confirmation shown on her item.
    [hers] = _items(await _queue(client), reason="linkage_ring", profile=SELLER)
    assert (hers["rings"][0]["held"], hers["rings"][0]["heldAs"],
            hers["rings"][0]["confirmed"]) == (True, service.HELD_NO_HOLDER, True)
    # The burner the reviewer named is scored and flagged.
    burner = await _tier(client, BURN[0])
    assert burner["linkedFlagged"] is True and RING in _tags(fake_store, BURN[0])
    # Labelling HER item scam is what ends her hold.
    await _label(client, hers["id"], "scam")
    assert (await _tier(client, SELLER))["linkedFlagged"] is True


async def test_pg_attack_w4r_01_a_true_label_on_a_burner_does_not_convict_the_seller(
        client, pool, wave2_engine):
    held, after = await _burners_first_then_seller(client)
    _unpoisoned([held, after])
    assert (await _tier(client, SELLER))["linkedFlagged"] is False
    row = await _seller_row(pool)
    assert row["scored_at"] is None and row["held_as"] == service.HELD_NO_HOLDER


async def test_an_account_that_joins_after_the_label_is_held_too(client, fake_store,
                                                                wave2_engine):
    # The same attack with the label first: burners post her public id, a reviewer
    # rightly labels one scam, and only then does she join and share it.
    await _scammy_share(client, BURN[0], minute=1)
    await _plain_share(client, BURN[1], minute=3)
    await _plain_share(client, BURN[2], minute=4)
    await _tier(client, BURN[0])
    [item] = _items(await _queue(client), reason="linkage_ring", profile=BURN[0])
    await _label(client, item["id"], "scam")
    answers = [await _seller_share(client, n, minute=10 + n) for n in (1, 2)]
    _unpoisoned(answers)
    assert RING not in _tags(fake_store, SELLER)


# -- W4R-02: no later account is the holder -------------------------------------------


async def _victim_first(client, aged, *, more=False):
    """The new seller shares her id FIRST. A silent burner that wrote to three socks 40
    days earlier posts it next, then a scam burner (and, with `more`, two fresh ones)."""
    await _history(client, SILENT)
    await aged(40)
    answers = [await _seller_share(client, 0, minute=1)]
    await _plain_share(client, SILENT, minute=2)
    await _scammy_share(client, BURN[0], minute=3)
    if more:
        await _plain_share(client, BURN[1], minute=5)
        await _plain_share(client, BURN[2], minute=6)
    answers += [await _seller_share(client, n, minute=10 + n) for n in (1, 2)]
    return answers


@pytest.mark.parametrize("more", [False, True])
async def test_attack_w4r_02_an_aged_silent_burner_after_her_takes_no_holder_slot(
        client, fake_store, wave2_engine, more):
    async def aged(days):
        fake_store.age(days)
    answers = await _victim_first(client, aged, more=more)
    _unpoisoned(answers)
    read = await _tier(client, SELLER)
    assert read["linkedFlagged"] is False and RING not in _tags(fake_store, SELLER)
    await _tier(client, SILENT)
    queue = await _queue(client)
    for who in (SELLER, SILENT):
        [item] = _items(queue, reason="linkage_ring", profile=who)
        assert item["rings"][0]["heldAs"] == service.HELD_NO_HOLDER


async def test_pg_attack_w4r_02_an_aged_silent_burner_after_her_takes_no_holder_slot(
        client, pool, wave2_engine):
    async def aged(days):
        await _age(pool, days)
    _unpoisoned(await _victim_first(client, aged, more=True))
    row = await _seller_row(pool)
    assert row["scored_at"] is None and row["held_as"] == service.HELD_NO_HOLDER


# -- W4R-03: a lead makes a holder only with history behind it -----------------------


async def _planted_lead(client, aged):
    """A burner posts the seller's public id once, to one sock, and waits 8 days. She
    shares it; three fresh burners, one suspect of its own words, post it."""
    await _plain_share(client, SILENT, minute=1)
    await aged(8)
    answers = [await _seller_share(client, 0, minute=1)]
    await _scammy_share(client, BURN[0], minute=3)
    await _plain_share(client, BURN[1], minute=5)
    await _plain_share(client, BURN[2], minute=6)
    return answers + [await _seller_share(client, n, minute=10 + n) for n in (1, 2)]


async def test_attack_w4r_03_a_planted_lead_makes_no_holder(client, fake_store,
                                                            wave2_engine):
    async def aged(days):
        fake_store.age(days)
    _unpoisoned(await _planted_lead(client, aged))
    assert RING not in _tags(fake_store, SELLER)
    await _tier(client, SILENT)
    [item] = _items(await _queue(client), reason="linkage_ring", profile=SILENT)
    assert item["rings"][0]["heldAs"] == service.HELD_NO_HOLDER


async def test_pg_attack_w4r_03_a_planted_lead_makes_no_holder(client, pool, wave2_engine):
    async def aged(days):
        await _age(pool, days)
    _unpoisoned(await _planted_lead(client, aged))
    row = await _seller_row(pool)
    assert row["scored_at"] is None and row["held_at"] is not None


async def test_a_lead_with_history_behind_it_still_makes_the_holder(client, fake_store,
                                                                    wave2_engine):
    # The seller W2-I2 is about: she has buyers of her own, and used her id a week
    # before the burners came. She holds it. Since contract W5 section 1 they are held
    # too (not suspect of their own), as not_suspect.
    await _history(client, SELLER)
    fake_store.age(3)            # the history predates the id
    await _seller_share(client, 0, minute=1)
    fake_store.age(8)
    for minute, who in enumerate(BURN[:2], start=3):
        await _plain_share(client, who, minute=minute)
    await _tier(client, SELLER)
    [item] = _items(await _queue(client), reason="linkage_ring", profile=SELLER)
    assert item["rings"][0]["heldAs"] == service.HELD_AS_HOLDER
    assert RING not in _tags(fake_store, BURN[1])
    assert fake_store._mem.linkage[(*IDENT, BURN[1])]["held_as"] == service.HELD_NOT_SUSPECT


# -- W4R-04: a holder that turns scammer loses the shield -----------------------------


async def test_attack_w4r_04_a_holder_turned_scammer_is_scored_and_flagged(
        client, fake_store, wave2_engine):
    # A mule with history of its own posts the id first and stays quiet: by the rows it
    # is the holder. Three accomplices, each suspect of its own words, join and are
    # scored. Then the mule runs an official persona on its own victim and asks to be
    # paid to the id.
    await _history(client, SILENT)
    fake_store.age(3)            # the history predates the id
    await _plain_share(client, SILENT, minute=1)
    fake_store.age(8)
    for i, who in enumerate(BURN[:3]):
        await _scammy_share(client, who, minute=3 + 2 * i)
    for who in BURN[:3]:
        await _tier(client, who)
    await _post(client, gate_record(5, sender=SILENT, victim="hum.victim.of.mule",
                                    session="MV", signals=("identity_claim",), minute=30))
    [item] = _items(await _queue(client), reason="linkage_ring", profile=SILENT)
    assert item["rings"][0]["heldAs"] == service.HELD_AS_HOLDER
    ask = await _post(client, sharing(6, SILENT, SHARED_VPA, victim="hum.victim.of.mule",
                                      session="MV", signals=("money_ask",), minute=31))
    assert RING in _tags(fake_store, SILENT)
    assert ask["linkedFlagged"] is True


async def test_a_holder_turned_scammer_is_released_on_a_tier_read(client, fake_store,
                                                                  wave2_engine):
    await _history(client, SILENT)
    fake_store.age(3)            # the history predates the id
    await _plain_share(client, SILENT, minute=1)
    fake_store.age(8)
    for minute, who in enumerate(BURN[:2], start=3):
        await _plain_share(client, who, minute=minute)
    await _tier(client, SILENT)
    assert RING not in _tags(fake_store, SILENT)
    fake_store.prof[SILENT] = suspect_row(SILENT)
    await _tier(client, SILENT)
    assert RING in _tags(fake_store, SILENT)


# -- W4R-05: decoy rings do not crowd the genuine ring out of (b) ---------------------


DECOYS = [f"decoy{i}@ybl" for i in range(service.FLAG_RINGS_MAX)]


async def _genuine_ring_sender(client, *, decoys):
    """A genuine ring of four, each suspect of its own words, on the mule id. The
    sender shares the id with its victim, (with `decoys`) posts eight decoy ids that
    three socks each also posted, then asks its victim to pay."""
    for i, who in enumerate(CREW):
        await _scammy_share(client, who, minute=1 + 2 * i)
    for who in CREW:
        await _tier(client, who)
    sender, victim = CREW[0], "hum.ring.victim"
    await _post(client, sharing(10, sender, SHARED_VPA, victim=victim, session="RV",
                                minute=20))
    if decoys:
        for d, value in enumerate(DECOYS):
            for s in range(3):
                await _post(client, sharing(1, f"hum.sock.{d}.{s}", entity("vpa", value),
                                            minute=21))
        await _post(client, sharing(11, sender, *[entity("vpa", v) for v in DECOYS],
                                    victim="hum.sock.0.0", session="RS", minute=30))
    return await _post(client, gate_record(12, sender=sender, victim=victim, session="RV",
                                           signals=("money_ask",), minute=40))


@pytest.mark.parametrize("decoys", [False, True])
async def test_attack_w4r_05_decoy_rings_do_not_hide_the_genuine_ring(
        client, fake_store, wave2_engine, decoys):
    ask = await _genuine_ring_sender(client, decoys=decoys)
    assert ask["linkedAccounts"] == (27 if decoys else 3)
    assert ask["linkedFlagged"] is True


async def test_pg_attack_w4r_05_decoy_rings_do_not_hide_the_genuine_ring(client, pool,
                                                                         wave2_engine):
    ask = await _genuine_ring_sender(client, decoys=True)
    assert ask["linkedFlagged"] is True


@pytest.mark.parametrize("where", ["memory", "pg"])
async def test_suspect_mates_counts_other_uncleared_accounts_suspect_of_their_own(
        where, fake_store, pool):
    st = fake_store if where == "memory" else store.PostgresRiskStore()
    now = service.datetime.now(service.UTC)
    for who in ("hum.a", "hum.b", "hum.c", "hum.d"):
        await st.observe_linkage(salt_version="1", hash_kind="vpa", hash="h1",
                                 profile_id=who, role="own", at=now)
    for who in ("hum.a", "hum.b", "hum.c"):
        await st.put_profile(who, **suspect_row(who))
    await st.clear_linkage("hum.c", [("1", "vpa", "h1")])
    args = {"since": now - service.LINKAGE_WINDOW, "cap": 51,
            "tiers": service._AT_RISK_TIERS, "ignore": mapping.NOT_OWN_SUSPECT_TAGS,
            "min_weight": service.OWN_TAG_MIN_WEIGHT}
    # hum.a is the sender, hum.c cleared, hum.d suspect of nothing: hum.b alone.
    assert await st.suspect_mates("hum.a", [("1", "vpa", "h1"), ("1", "vpa", "h2")],
                                  **args) == {("1", "vpa", "h1"): 1}
    # Commerce alone is no suspicion of its own.
    await st.put_profile("hum.b", **{**suspect_row("hum.b"),
                                     "risk_tags": {"money_ask_no_milestone": 4.0}})
    assert await st.suspect_mates("hum.a", [("1", "vpa", "h1")], **args) == {}


# -- W4R-06: hearsay review flags are not the account's own ----------------------------


def test_third_party_tags_mirror_the_engines():
    engine = service.load_engine_module()
    assert set(mapping.THIRD_PARTY_TAGS) == set(engine.THIRD_PARTY_TAGS)


async def _busy_seller(client, *, flag):
    """A busy honest seller: ordinary asks to four buyers, a chat with a fake buyer
    and (with `flag`) a conversation reviewer's flag on that chat with no act of hers
    in it."""
    for k in range(4):
        await _post(client, gate_record(1, sender=SELLER, victim=f"hum.b.{k}",
                                        session=f"B-{k}", signals=("money_ask",)))
    fake = "hum.fakebuyer.1"
    await _post(client, gate_record(1, sender=SELLER, victim=fake, session="FB"))
    if flag:
        await _post(client, review_record(1, subject=SELLER, victim=fake, confidence=0.9))
    return fake


@pytest.mark.parametrize("flag", [False, True])
async def test_attack_w4r_06_a_review_flag_alone_does_not_switch_off_her_reports(
        client, fake_store, wave2_engine, flag):
    fake = await _busy_seller(client, flag=flag)
    standing, tags = await service._peek_tags(SELLER)
    assert service._own_elevated(standing["riskTier"], tags) is False
    await _report(client, report_body(1, reporter=SELLER, reported=fake))
    [row] = fake_store._mem.reports.values()
    assert (row["scored"], row.get("not_scored_reason")) == (True, None)


async def test_a_review_flag_beside_an_act_of_her_own_still_counts_as_hers(
        client, fake_store, wave2_engine):
    # The same flag, with an identity claim of hers in that chat: hers, and her report
    # of the person she worked on is no witness.
    fake = await _busy_seller(client, flag=False)
    await _post(client, gate_record(2, sender=SELLER, victim=fake, session="FB",
                                    signals=("identity_claim", "money_ask")))
    await _post(client, review_record(1, subject=SELLER, victim=fake, confidence=0.9))
    await _report(client, report_body(1, reporter=SELLER, reported=fake))
    [row] = fake_store._mem.reports.values()
    assert row["scored"] is False


@pytest.mark.parametrize("flag", [False, True])
async def test_attack_w4r_06b_a_review_flag_alone_does_not_strip_the_holder(
        client, fake_store, wave2_engine, flag):
    # An established holder with three suspect ring-mates; one uncorroborated flag on a
    # fake buyer's chat; a fourth burner joins. She stays the holder.
    for k in range(5):
        await _post(client, gate_record(90, sender=SELLER, victim=f"hum.b.{k}",
                                        session=f"B-{k}"))
    fake_store.age(31)
    await _seller_share(client, 0, minute=1)
    for i, who in enumerate(BURN[:3]):
        await _scammy_share(client, who, minute=3 + 2 * i)
    for who in (*BURN[:3], SELLER):
        await _tier(client, who)
    if flag:
        fake = "hum.fakebuyer.2"
        await _post(client, gate_record(30, sender=SELLER, victim=fake, session="FB2"))
        await _post(client, review_record(2, subject=SELLER, victim=fake, confidence=0.9))
    await _plain_share(client, BURN[3], minute=40)
    after = await _seller_share(client, 2, minute=50)
    assert after["linkedFlagged"] is False and RING not in _tags(fake_store, SELLER)


# -- W4R-07: the label takes the identifier's link lock --------------------------------


async def test_pg_a_joiner_during_a_label_waits_for_it_and_sees_the_confirmation(
        client, pool, wave2_engine, monkeypatch):
    pre = [f"hum.race.{i}" for i in range(1, 5)]
    for who in pre[:3]:
        await _post(client, sharing(1, who, SHARED_VPA))
    for who in pre[:2]:
        await _tier(client, who)
    [item] = _items(await _queue(client), reason="linkage_ring", profile=pre[0])

    inserted, release = asyncio.Event(), asyncio.Event()
    original = store.PostgresRiskStore.confirm_linkage

    async def slow_confirm(self, ident, **kw):
        out = await original(self, ident, **kw)
        inserted.set()
        await release.wait()          # the rest of the label's transaction
        return out
    monkeypatch.setattr(store.PostgresRiskStore, "confirm_linkage", slow_confirm)

    label = asyncio.create_task(_label(client, item["id"], "scam"))
    joiner = None
    try:
        await asyncio.wait_for(inserted.wait(), 10)
        joiner = asyncio.create_task(_post(client, sharing(1, pre[3], SHARED_VPA)))
        await asyncio.sleep(0.3)
        # Its ring is on the identifier being confirmed: it waits for the label to
        # commit.
        waited = not joiner.done()
    finally:
        # Never leave the label's transaction open: it holds locks the cleanup needs.
        release.set()
        await asyncio.wait_for(asyncio.gather(label, *([joiner] if joiner else [])), 10)
    assert waited
    row = await pool.fetchrow("SELECT held_at FROM linkage_key WHERE profile_id = $1",
                              pre[3])
    confirmed_at = await pool.fetchval("SELECT confirmed_at FROM linkage_confirmed")
    assert row["held_at"] > confirmed_at
    [joined] = _items(await _queue(client), reason="linkage_ring", profile=pre[3])
    assert joined["rings"][0]["confirmed"] is True


# -- W4R-08: the rules the surviving mutants changed -----------------------------------


async def test_a_holder_and_four_accounts_suspect_of_nothing_flag_nobody(
        client, fake_store, wave2_engine):
    # (b) needs one counted account suspect of its own: a family shop's phones on an
    # established seller's id, one of them asking its buyer, warn nobody. (M07)
    for k in range(5):
        await _post(client, gate_record(90, sender=SELLER, victim=f"hum.b.{k}",
                                        session=f"B-{k}"))
    fake_store.age(31)
    await _post(client, sharing(1, SELLER, SHARED_VPA, victim="hum.v", session="SV"))
    kids = [f"hum.kid.{i}" for i in range(4)]
    for who in kids:
        await _post(client, sharing(1, who, SHARED_VPA, minute=10))
    for who in kids:
        await _tier(client, who)
    ask = await _post(client, sharing(2, kids[0], SHARED_VPA, signals=("money_ask",),
                                      minute=20))
    assert ask["linkedAccounts"] == 4 and ask["linkedFlagged"] is False


async def test_a_ring_mate_that_only_looked_suspect_on_file_does_not_flag(
        client, fake_store, wave2_engine):
    # A row from before migration 010 says "elevated" with no tags: the cheap read that
    # picks the rings to judge counts it, the judge scores it and finds nothing of its
    # own. (b) still needs one counted account suspect of its own. (M07)
    # The holder's id; three joiners whose rows say the ring scored them (as an earlier
    # rule did), none suspect of its own; the sender suspect of its own.
    await _history(client, SELLER, partners=5)
    fake_store.age(31)
    await _post(client, sharing(1, SELLER, SHARED_VPA, victim="hum.v", session="SV"))
    kids = [f"hum.kid.{i}" for i in range(4)]
    fake_store.prof[kids[0]] = suspect_row(kids[0])
    for who in kids:
        await _post(client, sharing(1, who, SHARED_VPA, minute=10))
    for who in kids[1:]:
        row = fake_store._mem.linkage[(*IDENT, who)]
        row["scored_at"], row["held_at"], row["held_as"] = row["first_seen"], None, None
    quiet = scored_row(service.load_engine_module(), kids[1], outcomes=())
    fake_store.prof[kids[1]] = {**quiet, "risk_tier": "elevated", "risk_tags": None}
    ask = await _post(client, sharing(2, kids[0], SHARED_VPA, signals=("money_ask",),
                                      minute=20))
    assert ask["linkedAccounts"] == 4 and ask["linkedFlagged"] is False
    # The same with one of them suspect of its own on file: it flags. (The control.)
    fake_store.prof[kids[2]] = suspect_row(kids[2])
    ask = await _post(client, sharing(3, kids[0], SHARED_VPA, signals=("money_ask",),
                                      minute=21))
    assert ask["linkedFlagged"] is True


async def test_ring_scored_mates_count_for_b_after_the_holder_has_gone(
        client, fake_store, wave2_engine):
    # Four accounts the ring scored as joiners of an established holder's id (each
    # suspect at scam level of its own, the one bar holder or no holder: contract W5
    # section 1, finding RW5-01); the holder leaves the window and their scam-class
    # tags fade, leaving each "elevated" by a pattern of its own. Judged today none of
    # them would be scored, but their rows still say ring-scored, and a fourth one's
    # ask is warned about: three OTHER ring-scored accounts, suspect of their own.
    await _history(client, SILENT)
    fake_store.age(3)            # the history predates the id
    await _plain_share(client, SILENT, minute=0)
    kids = [f"hum.kid.{i}" for i in range(4)]
    for who in kids:
        fake_store.prof[who] = suspect_row(who)
        await _post(client, sharing(1, who, SHARED_VPA, minute=10))
    for who in kids:
        await _tier(client, who)
    assert all(RING in _tags(fake_store, who) for who in kids)
    fake_store._mem.linkage[(*IDENT, SILENT)]["last_seen"] -= (
        service.LINKAGE_WINDOW + service.timedelta(days=1))
    for who in kids:
        fake_store.prof[who] = pattern_row(who)
    ask = await _post(client, gate_record(2, sender=kids[0], victim=f"hum.buyer.of.{kids[0]}",
                                          session=f"S-{kids[0]}", signals=("money_ask",),
                                          minute=20))
    assert ask["linkedAccounts"] == 3 and ask["linkedFlagged"] is True


async def test_an_ask_earlier_in_the_conversation_counts_for_b(client, fake_store,
                                                              wave2_engine):
    # (M20)
    for i, who in enumerate(CREW):
        await _scammy_share(client, who, minute=1 + 2 * i)
    for who in CREW:
        await _tier(client, who)
    victim = "hum.ring.victim"
    await _post(client, gate_record(10, sender=CREW[0], victim=victim, session="RV",
                                    signals=("money_ask",), minute=20))
    later = await _post(client, sharing(11, CREW[0], SHARED_VPA, victim=victim,
                                        session="RV", minute=21))
    assert later["linkedFlagged"] is True


async def test_a_ring_mate_cleared_by_a_reviewer_is_not_counted_for_b(client, fake_store,
                                                                     wave2_engine):
    # (M09)
    for i, who in enumerate(CREW):
        await _scammy_share(client, who, minute=1 + 2 * i)
    for who in CREW:
        await _tier(client, who)
    [item] = _items(await _queue(client), reason="linkage_ring", profile=CREW[1])
    await _label(client, item["id"], "benign")
    ask = await _post(client, gate_record(20, sender=CREW[0], victim="hum.mark." + CREW[0],
                                          session=f"M-{CREW[0]}", signals=("money_ask",),
                                          minute=40))
    assert ask["linkedFlagged"] is False


async def test_the_holder_is_not_counted_for_b(client, fake_store, wave2_engine):
    # An established holder and three suspect accounts: the third one's buyer sees two
    # counted others, not three. (M11)
    await _history(client, SILENT)
    fake_store.age(3)            # the history predates the id
    await _plain_share(client, SILENT, minute=0)
    answers = [await _scammy_share(client, who, minute=3 + 2 * i)
               for i, who in enumerate(BURN[:3])]
    await _tier(client, SILENT)
    [held] = _items(await _queue(client), reason="linkage_ring", profile=SILENT)
    assert held["rings"][0]["heldAs"] == service.HELD_AS_HOLDER
    assert answers[-1]["linkedAccounts"] == 3 and answers[-1]["linkedFlagged"] is False


async def test_only_a_ring_item_label_confirms_the_ring(client, fake_store, monkeypatch):
    # The item about a hash past the public ceiling is filed under the same key; a scam
    # label on it is ground truth about the identifier, not a ring confirmation. (M15)
    monkeypatch.setattr(service, "LINKAGE_PUBLIC_ACCOUNTS", 3)
    for who in BURN[:5]:
        await _post(client, sharing(1, who, SHARED_VPA))
    [ceiling] = _items(await _queue(client), reason="linkage_public_ceiling")
    await _label(client, ceiling["id"], "scam")
    assert fake_store._mem.confirmed == {}


async def test_a_held_account_suspect_of_its_own_is_released_on_a_tier_read(
        client, fake_store, wave2_engine):
    # (M16)
    for who in CREW[:3]:
        await _post(client, sharing(1, who, SHARED_VPA))
    await _tier(client, CREW[0])
    assert RING not in _tags(fake_store, CREW[0])
    fake_store.prof[CREW[0]] = suspect_row(CREW[0])
    await _tier(client, CREW[0])
    assert RING in _tags(fake_store, CREW[0])


def test_a_row_from_before_migration_011_reads_as_held_until_scored():
    # 009's reading: a size on file and no scoring time was a hold. (M17)
    assert service._held({"heldAt": None, "scoredAt": None, "scoredAccounts": 3}) is True
    assert service._held({"heldAt": None, "scoredAt": None, "scoredAccounts": 0}) is False
    scored = {"heldAt": None, "scoredAt": service.datetime.now(service.UTC),
              "scoredAccounts": 3}
    assert service._held(scored) is False and service._ring_scored(scored) is True


async def test_an_account_with_one_other_person_is_a_newcomer_however_old(
        client, fake_store, wave2_engine):
    # The joiner is older on the service than the holder, but has only ever talked to
    # one person: a newcomer next to it, so the first account still holds. (M28)
    joiner = "hum.oldjoiner.1"
    await _post(client, gate_record(1, sender=joiner, victim=f"hum.buyer.of.{joiner}",
                                    session=f"S-{joiner}"))
    fake_store.age(40)
    await _history(client, SELLER)
    fake_store.age(3)            # the history predates the id
    await _post(client, sharing(1, SELLER, SHARED_VPA, victim="hum.v", session="SV",
                                minute=0))
    await _post(client, sharing(2, joiner, SHARED_VPA, minute=5))
    await _post(client, sharing(1, BURN[0], SHARED_VPA, minute=6))
    await _tier(client, SELLER)
    [item] = _items(await _queue(client), reason="linkage_ring", profile=SELLER)
    assert item["rings"][0]["heldAs"] == service.HELD_AS_HOLDER


async def test_pg_a_hold_records_when_and_as_what_and_asks_once(client, pool,
                                                                wave2_engine):
    # The Postgres twin of the daily-trigger test: held_at and held_as are written, and
    # a held account is not put in front of the engine or the queue every day. (S03)
    for who in CREW[:3]:
        await _post(client, sharing(1, who, SHARED_VPA))
    await _tier(client, CREW[0])
    row = await pool.fetchrow("SELECT held_at, held_as, scored_at FROM linkage_key "
                              "WHERE profile_id = $1", CREW[0])
    assert row["held_at"] is not None and row["held_as"] == service.HELD_NO_HOLDER
    assert row["scored_at"] is None
    [item] = _items(await _queue(client), reason="linkage_ring", profile=CREW[0])
    triggers = len(item["triggers"])
    for _ in range(2):
        await _age(pool, 1)
        await _tier(client, CREW[0])
    [item] = _items(await _queue(client), reason="linkage_ring", profile=CREW[0])
    assert len(item["triggers"]) == triggers


@pytest.fixture
def retention(monkeypatch):
    monkeypatch.setattr(settings, "risk_retention_days", 180)


async def test_a_confirmation_under_an_open_item_is_kept_in_memory(client, fake_store,
                                                                   retention):
    # (S02; the Postgres twin is in test_risk_wave4.)
    for who in CREW[:3]:
        await _post(client, sharing(1, who, SHARED_VPA))
    await _tier(client, CREW[0])
    [item] = _items(await _queue(client), reason="linkage_ring", profile=CREW[0])
    await _label(client, item["id"], "scam")
    fake_store.age(181)
    out = await service.purge_expired()
    assert out["deleted"]["linkageConfirmations"] == 0 and IDENT in fake_store._mem.confirmed


# -- W4R-09: what IdleDays measures ---------------------------------------------------


async def test_idle_days_is_the_most_idle_open_item(client, fake_store):
    # Item A opened 30 days ago and triggered again a day ago; item B opened 20 days ago
    # and never again. AgeDays is A's; IdleDays is B's, the item nearest expiry.
    await _post(client, gate_record(1))
    await _post(client, review_record(1, confidence=0.9))
    fake_store.age(10)
    await _post(client, gate_record(1, sender="hum.scam.2", victim="hum.v.2", session="S2"))
    await _post(client, review_record(2, subject="hum.scam.2", victim="hum.v.2",
                                      confidence=0.9))
    fake_store.age(19)
    await _report(client, report_body(1))
    fake_store.age(1)
    ops = (await client.get("/api/v1/risk/status")).json()["ops"]
    assert ops["oldestOpenReviewItemAgeDays"] == pytest.approx(30, abs=0.01)
    assert ops["oldestOpenReviewItemIdleDays"] == pytest.approx(20, abs=0.01)


# -- W4R-10: an open ring item pins only the rows it can show ---------------------------


async def _burners_keep_re_posting(client, aged):
    """The seller shares her id once; two burners post it; then five times 45 days
    apart a new burner joins and both re-post it. She never comes back."""
    await _post(client, sharing(1, SELLER, SHARED_VPA, victim="hum.ret.buyer", session="R0"))
    crew = ["hum.ret.b0", "hum.ret.b1"]
    for who in crew:
        await _post(client, sharing(1, who, SHARED_VPA))
    for cycle in range(5):
        await aged(45)
        await _post(client, sharing(1, f"hum.ret.new{cycle}", SHARED_VPA))
        for who in crew:
            await _post(client, sharing(10 + cycle, who, SHARED_VPA, session=f"C{cycle}"))
        await service.expire_review_items()
    return await service.purge_expired()


async def test_attack_w4r_10_burners_do_not_keep_her_row_past_retention(
        client, fake_store, retention):
    async def aged(days):
        fake_store.age(days)
    out = await _burners_keep_re_posting(client, aged)
    assert out["deleted"]["linkageKeys"] >= 1
    assert not [k for k in fake_store._mem.linkage if k[3] == SELLER]
    # The ring the open items are about is still on file.
    assert [k for k in fake_store._mem.linkage if k[3] == "hum.ret.b0"]


async def test_pg_attack_w4r_10_burners_do_not_keep_her_row_past_retention(
        client, pool, retention):
    async def aged(days):
        await _age(pool, days)
    await _burners_keep_re_posting(client, aged)
    assert await _seller_row(pool) is None
    assert await pool.fetchval("SELECT count(*) FROM linkage_key WHERE profile_id = $1",
                               "hum.ret.b0") == 1


async def test_an_open_ring_item_still_pins_its_own_profiles_row(client, fake_store,
                                                                 retention):
    # The row of the account the item is about stays while the item is open, however
    # old: it is what the reviewer is shown.
    for who in CREW[:3]:
        await _post(client, sharing(1, who, SHARED_VPA))
    await _tier(client, CREW[0])
    fake_store.age(181)
    for item in fake_store._mem.items.values():
        item["last_trigger_at"] = service.datetime.now(service.UTC)
    await service.purge_expired()
    assert [k for k in fake_store._mem.linkage if k[3] == CREW[0]]
