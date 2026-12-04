"""Fraud layer wave 4: the risk service's side of CONTRACT-W4 section 2.

The wave 3 integrator poisoned a ring twice more (finding W3-I2) and showed that the
wave 3 fix had cost the warning a genuine ring used to give (W3-I5). Each attack is
reproduced here first, as the integrator ran it, and then held to the rule that stops
it:
  - W3-I2 (d)  two fresh burners post a NEW seller's UPI id before she does, and one of
               them is a scam account by its own words: it became the protected holder
               and she was ring-scored, with the notice shown to her buyers;
  - W3-I2 (c)  the new seller posts first, but the burners are older and have talked to
               other people: she was no holder, was ring-scored, and was flagged;
  - W3-I5      a genuine ring of four or more accounts, each asking to be paid in its
               own words, warns the victim again - and two burners never can.
Then W3-I8 (the status route's two open-item ages) and W3-I9 (the collapsed line
continuations).

Same two kinds of test as the earlier waves: what this service decides runs against
whichever engine is vendored and asserts no exact score.
"""
import ast
import re
from pathlib import Path

import pytest

from app.config import settings
from app.risk import mapping, service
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
    report_body,
    review_record,
    sharing,
)
from tests.test_risk_wave3 import _items, _tags

LINK = mapping.linkage_conversation("1", "vpa", SHARED_VPA["hash"])
NEW_SELLER = "hum.preempted.1"
PRE = [f"hum.preburn.{i}" for i in range(1, 7)]
CREW = [f"hum.crew.{i}" for i in range(1, 7)]
HIGH = ("high", "critical")


async def _history(client, profiles, *, partners=3):
    """Each of `profiles` chats with `partners` other people, who write too: what the
    integrator's _history gave a burner before it was aged. People who never write are
    no history since contract W5 section 1 (finding W4-I1)."""
    for who in profiles:
        for k in range(1, partners + 1):
            await _post(client, gate_record(1, sender=f"hum.pal.{who}.{k}", victim=who,
                                            session=f"P-{who}-{k}"))
            await _post(client, gate_record(2, sender=who, victim=f"hum.pal.{who}.{k}",
                                            session=f"P-{who}-{k}"))


async def _self_elevated(client, who, n=1):
    """`who` claims an official identity to a buyer of its own: the first half of what
    makes the integrator's burner "elevated" by its own words. The second half is the
    ask that comes with the UPI id (_burner_share)."""
    await _post(client, gate_record(n, sender=who, victim=f"hum.mark.{who}",
                                    session=f"M-{who}", signals=("identity_claim",)))


async def _burner_share(client, who, n=2, *, minute=None):
    """`who` posts the shared UPI id as its own, with an ask, in its own conversation."""
    return await _post(client, sharing(n, who, SHARED_VPA, signal="upi_vpa_share",
                                       victim=f"hum.mark.{who}", session=f"M-{who}",
                                       signals=("money_ask",), minute=minute))


async def _seller_share(client, n, buyer, *, minute=None):
    """The new seller shares her own UPI id with a buyer and asks to be paid (at
    minute 20 + n unless told)."""
    return await _post(client, sharing(n, NEW_SELLER, SHARED_VPA, victim=buyer,
                                       session=f"V-{buyer}", signals=("money_ask",),
                                       minute=20 + n if minute is None else minute))


def _assert_unpoisoned(answers, read, fake_tags=None):
    """The seller was never ring-scored and never flagged, and stayed below high."""
    for body in answers:
        assert body["linkedFlagged"] is False, body
        assert RING not in body["derivedTags"], body
        assert body["riskTier"] not in HIGH, body
    assert read["linkedFlagged"] is False and read["riskTier"] not in HIGH
    if fake_tags is not None:
        assert RING not in fake_tags


async def _case_d(client):
    """W3-I2 (d): fresh burners post her id first, burner 1 elevated by its own words,
    then the new seller (her first messages on DOST) shares it with two buyers."""
    await _self_elevated(client, PRE[0])
    await _burner_share(client, PRE[0])
    await _burner_share(client, PRE[1])
    return [await _seller_share(client, n, f"hum.prebuyer.{n}") for n in (1, 2)]


async def _case_c(client, aged):
    """W3-I2 (c): the burners have talked to three people each and are 40 days older;
    the new seller shares her id FIRST (minute 1: before either burner, which the wave-4
    builder's version did not do, finding W4R-02), then they post it, burner 1 elevated
    by its own words, then she shares it with two more buyers."""
    await _history(client, PRE[:2])
    await aged(40)
    await _self_elevated(client, PRE[0])
    first = await _seller_share(client, 0, "hum.prebuyer.0", minute=1)
    await _burner_share(client, PRE[0], minute=10)
    await _burner_share(client, PRE[1], minute=11)
    return [first, *[await _seller_share(client, n, f"hum.prebuyer.{n}") for n in (1, 2)]]


async def test_attack_w3_i2_d_burners_first_on_a_new_seller(client, fake_store,
                                                            wave2_engine):
    answers = await _case_d(client)
    read = await _tier(client, NEW_SELLER)
    _assert_unpoisoned(answers, read, _tags(fake_store, NEW_SELLER))
    # The scam burner is not the identifier's protected holder: nobody is. Suspect for
    # its own words, it is the one account the ring scores; the other two are held.
    for who in PRE[:2]:
        await _tier(client, who)
    assert RING in _tags(fake_store, PRE[0]) and RING not in _tags(fake_store, PRE[1])
    # A human is asked about her instead, and about each burner.
    queue = await _queue(client)
    held = {}
    for who in (NEW_SELLER, *PRE[:2]):
        [item] = _items(queue, reason="linkage_ring", profile=who)
        assert item["conversationKey"] == LINK
        held[who] = (item["rings"][0]["held"], item["rings"][0]["heldAs"])
    assert held == {NEW_SELLER: (True, service.HELD_NO_HOLDER),
                    PRE[0]: (False, None), PRE[1]: (True, service.HELD_NO_HOLDER)}


async def test_attack_w3_i2_c_aged_burners_after_a_new_seller(client, fake_store,
                                                              wave2_engine):
    async def aged(days):
        fake_store.age(days)
    answers = await _case_c(client, aged)
    # The integrator's order: she is first on the identifier.
    ident = ("1", "vpa", SHARED_VPA["hash"])
    seen = {who: row["first_seen"] for (*key, who), row in fake_store._mem.linkage.items()
            if tuple(key) == ident}
    assert min(seen, key=seen.get) == NEW_SELLER
    read = await _tier(client, NEW_SELLER)
    _assert_unpoisoned(answers, read, _tags(fake_store, NEW_SELLER))
    [item] = _items(await _queue(client), reason="linkage_ring", profile=NEW_SELLER)
    assert item["rings"][0]["held"] is True


async def test_pg_attack_w3_i2_d_burners_first_on_a_new_seller(client, pool, wave2_engine):
    answers = await _case_d(client)
    _assert_unpoisoned(answers, await _tier(client, NEW_SELLER))
    assert not await pool.fetchval("SELECT scored_at IS NOT NULL FROM linkage_key "
                                   "WHERE profile_id = $1", NEW_SELLER)


async def test_pg_attack_w3_i2_c_aged_burners_after_a_new_seller(client, pool,
                                                                 wave2_engine):
    async def aged(days):
        await _age(pool, days)
    answers = await _case_c(client, aged)
    _assert_unpoisoned(answers, await _tier(client, NEW_SELLER))
    assert not await pool.fetchval("SELECT scored_at IS NOT NULL FROM linkage_key "
                                   "WHERE profile_id = $1", NEW_SELLER)


# -- W3-I5: a genuine ring warns its victims again --------------------------------------


async def _crew_ring(client, crew=CREW[:4]):
    """A genuine ring: each account claims an official identity to a buyer of its own,
    then posts the shared UPI id as its own with an ask (_self_elevated, _burner_share).
    Returns each account's answer to the message that carried the id."""
    out = []
    for who in crew:
        await _self_elevated(client, who)
        out.append(await _burner_share(client, who))
    return out


async def test_a_genuine_ring_of_four_asking_accounts_warns_the_victim(client, fake_store,
                                                                       wave2_engine):
    answers = await _crew_ring(client)
    # Every account is suspect for its own words, so the ring scores each of them with
    # no holder and no reviewer. The fourth one's buyer is warned: three OTHER accounts
    # on the id, each scored and suspect of its own, and an ask of the sender's own.
    assert [a["linkedFlagged"] for a in answers] == [False, False, False, True]
    # The first two are scored on their next read (no fan-out write inside an ingest).
    for who in CREW[:2]:
        await _tier(client, who)
    assert all(RING in _tags(fake_store, who) for who in CREW[:4])
    # Three accounts are two others for each: no notice (contract W4 section 2 (b)).
    assert answers[2]["linkedAccounts"] == 2
    # Without an ask of its own in the conversation, no notice either: the id alone is
    # not what the buyer must be warned about.
    plain = await _post(client, sharing(3, CREW[0], SHARED_VPA, victim="hum.new.buyer",
                                        session="N-1"))
    assert plain["linkedAccounts"] == 3 and plain["linkedFlagged"] is False


async def test_pg_a_genuine_ring_of_four_asking_accounts_warns_the_victim(client, pool,
                                                                          wave2_engine):
    answers = await _crew_ring(client)
    assert [a["linkedFlagged"] for a in answers] == [False, False, False, True]
    for who in CREW[:2]:
        await _tier(client, who)
    scored = await pool.fetchval("SELECT count(*) FROM linkage_key WHERE scored_at IS NOT "
                                 "NULL AND held_at IS NULL")
    assert scored == 4


async def test_a_slow_ring_that_asks_after_sharing_warns_the_victim(client, fake_store,
                                                                    wave2_engine):
    # The same ring the other way round: the id goes round first, the persona and the
    # asks come later. Nobody is suspect when the ring forms, so everyone is held; an
    # account that then becomes suspect of its own is scored on its next message
    # (service._released) and, with three others suspect too, warns its buyer.
    for who in CREW[:4]:
        await _post(client, sharing(1, who, SHARED_VPA, victim=f"hum.mark.{who}",
                                    session=f"M-{who}"))
    for who in CREW[:2]:
        await _tier(client, who)
    queue = await _queue(client)
    assert all(_items(queue, reason="linkage_ring", profile=who)[0]["rings"][0]["held"]
               for who in CREW[:3])
    answers = []
    for who in CREW[:4]:
        await _post(client, gate_record(2, sender=who, victim=f"hum.mark.{who}",
                                        session=f"M-{who}", signals=("identity_claim",)))
        answers.append(await _post(client, gate_record(
            3, sender=who, victim=f"hum.mark.{who}", session=f"M-{who}",
            signals=("money_ask",))))
    assert answers[-1]["linkedFlagged"] is True
    assert RING in _tags(fake_store, CREW[3])


async def test_two_burners_never_flag_whatever_they_say(client, fake_store, wave2_engine):
    # Three accounts, all suspect of their own, all asking, the ring scored for each:
    # still never a notice. Two other accounts are what a seller's poisoners can always
    # muster; the rule wants three, one of them suspect.
    answers = await _crew_ring(client, CREW[:3])
    for who in CREW[:3]:
        again = await _post(client, gate_record(5, sender=who, victim=f"hum.mark.{who}",
                                                session=f"M-{who}", signals=("money_ask",)))
        answers.append(again)
    assert all(a["linkedFlagged"] is False for a in answers)
    assert all(RING in _tags(fake_store, who) for who in CREW[:3])


# -- contract W4 section 2: holders, holds and a reviewer's confirmation ---------------


async def test_an_account_suspect_of_its_own_is_never_the_holder_even_with_a_lead(
        client, fake_store, wave2_engine):
    # Eight days ahead of the others on the id: a lead that makes an account its holder.
    # Suspect for its own words, it cannot shield itself with it; and the two joiners,
    # newcomers suspect for nothing, cannot be shown to be the holder either: held.
    await _self_elevated(client, PRE[0])
    await _burner_share(client, PRE[0])
    fake_store.age(8)
    for who in PRE[1:3]:
        await _post(client, sharing(1, who, SHARED_VPA))
    for who in PRE[:2]:
        await _tier(client, who)
    assert RING in _tags(fake_store, PRE[0])
    queue = await _queue(client)
    held = {who: _items(queue, reason="linkage_ring", profile=who)[0]["rings"][0]["heldAs"]
            for who in PRE[:3]}
    assert held == {PRE[0]: None, PRE[1]: service.HELD_NO_HOLDER,
                    PRE[2]: service.HELD_NO_HOLDER}


async def _three_held(client):
    """Three fresh accounts post one id, nobody suspect: all three held (each read
    once, so each has its item)."""
    for who in PRE[:3]:
        await _post(client, sharing(1, who, SHARED_VPA))
    for who in PRE[:2]:
        await _tier(client, who)


async def test_a_scam_label_confirms_the_ring_for_the_labelled_account_only(
        client, fake_store, wave2_engine):
    await _three_held(client)
    [item] = _items(await _queue(client), reason="linkage_ring", profile=PRE[0])
    assert item["rings"][0]["held"] is True and item["rings"][0]["confirmed"] is False
    await _label(client, item["id"], "scam")
    assert service.metrics.snapshot()["counts"]["linkageRingsConfirmed"] == 1
    # The labelled account's hold ends: it is scored, and a confirmed ring is reason
    # enough to warn (contract W4 section 2 (a)).
    read = await _tier(client, PRE[0])
    assert RING in _tags(fake_store, PRE[0]) and read["linkedFlagged"] is True
    # The others stay held: nobody looked at them (finding W4R-01). Their items are
    # brought up to date with the confirmation, once.
    for who in PRE[1:3]:
        read = await _tier(client, who)
        assert RING not in _tags(fake_store, who) and read["linkedFlagged"] is False
    [other] = _items(await _queue(client), reason="linkage_ring", profile=PRE[1])
    assert (other["rings"][0]["held"], other["rings"][0]["confirmed"]) == (True, True)
    # A second scam label on the same id confirms nothing new, and scores its account.
    await _label(client, other["id"], "scam")
    assert service.metrics.snapshot()["counts"]["linkageRingsConfirmed"] == 1
    read = await _tier(client, PRE[1])
    assert RING in _tags(fake_store, PRE[1]) and read["linkedFlagged"] is True
    assert RING not in _tags(fake_store, PRE[2])


async def test_a_confirmed_ring_still_holds_its_holder(client, fake_store, wave2_engine):
    # An established seller (a month, five buyers) whose id two fresh burners took: she
    # is its holder. A reviewer confirms the ring through a burner's item: the burners
    # are what was confirmed, not her.
    for k in range(5):
        await _post(client, gate_record(89, sender=f"hum.b.{k}", victim=NEW_SELLER,
                                        session=f"B-{k}"))
        await _post(client, gate_record(90, sender=NEW_SELLER, victim=f"hum.b.{k}",
                                        session=f"B-{k}"))
    fake_store.age(31)
    await _post(client, sharing(1, NEW_SELLER, SHARED_VPA, victim="hum.v", session="SV"))
    for who in PRE[:2]:
        await _post(client, sharing(1, who, SHARED_VPA, minute=40))
    await _tier(client, PRE[0])
    [item] = _items(await _queue(client), reason="linkage_ring", profile=PRE[0])
    await _label(client, item["id"], "scam")
    read = await _tier(client, NEW_SELLER)
    assert read["linkedFlagged"] is False and RING not in _tags(fake_store, NEW_SELLER)
    [hers] = _items(await _queue(client), reason="linkage_ring", profile=NEW_SELLER)
    assert (hers["rings"][0]["heldAs"], hers["rings"][0]["confirmed"]) == (
        service.HELD_AS_HOLDER, True)
    # The label speaks for the burner it is about (contract W5 section 1 (a)): that one
    # is flagged, the other burner nobody looked at is not.
    assert (await _tier(client, PRE[0]))["linkedFlagged"] is True
    assert (await _tier(client, PRE[1]))["linkedFlagged"] is False


async def test_pg_a_scam_label_confirms_the_ring(client, pool, wave2_engine):
    await _three_held(client)
    [item] = _items(await _queue(client), reason="linkage_ring", profile=PRE[0])
    await _label(client, item["id"], "scam")
    row = await pool.fetchrow("SELECT hash, review_item_id::text AS item FROM "
                              "linkage_confirmed")
    assert (row["hash"], row["item"]) == (SHARED_VPA["hash"], item["id"])
    read = await _tier(client, PRE[0])
    assert read["linkedFlagged"] is True
    assert await pool.fetchval("SELECT scored_at IS NOT NULL AND held_at IS NULL FROM "
                               "linkage_key WHERE profile_id = $1", PRE[0])
    # Nobody else's hold ends (finding W4R-01).
    assert (await _tier(client, PRE[1]))["linkedFlagged"] is False
    assert await pool.fetchval("SELECT scored_at IS NULL AND held_as = $2 FROM "
                               "linkage_key WHERE profile_id = $1", PRE[1],
                               service.HELD_NO_HOLDER)


async def test_an_account_held_after_it_was_scored_is_not_asked_about_daily(
        client, fake_store, wave2_engine):
    # Scored with the ring while suspect of its own; its suspicion gone, the ring holds
    # it (no holder). Read the 009 way - "held" meant "never scored" - its row still
    # looked scored: in front of the engine and a new trigger on its item every day,
    # so the item never went quiet enough to expire (migration 011, held_at).
    await _self_elevated(client, PRE[0])
    await _burner_share(client, PRE[0])
    for who in PRE[1:3]:
        await _post(client, sharing(1, who, SHARED_VPA))
    await _tier(client, PRE[0])
    assert RING in _tags(fake_store, PRE[0])
    fake_store.prof[PRE[0]] = scored_row(service.load_engine_module(), PRE[0], outcomes=())
    fake_store.age(1)
    await _tier(client, PRE[0])
    [item] = _items(await _queue(client), reason="linkage_ring", profile=PRE[0])
    assert item["rings"][0]["heldAs"] == service.HELD_NO_HOLDER
    triggers = len(item["triggers"])
    for _ in range(2):
        fake_store.age(1)
        await _tier(client, PRE[0])
    [item] = _items(await _queue(client), reason="linkage_ring", profile=PRE[0])
    assert len(item["triggers"]) == triggers


@pytest.fixture
def retention(monkeypatch):
    monkeypatch.setattr(settings, "risk_retention_days", 180)


async def test_a_confirmation_is_purged_with_the_ring(client, fake_store, retention):
    await fake_store.confirm_linkage(("1", "vpa", SHARED_VPA["hash"]))
    fake_store.age(181)
    out = await service.purge_expired()
    assert out["deleted"]["linkageConfirmations"] == 1 and fake_store._mem.confirmed == {}


async def test_pg_a_confirmation_under_an_open_item_is_kept(client, pool, retention):
    await _three_held(client)
    [item] = _items(await _queue(client), reason="linkage_ring", profile=PRE[0])
    await _label(client, item["id"], "scam")
    await _age(pool, 181)
    out = await service.purge_expired()
    # The other two accounts' items are still open: the confirmation they need stays.
    assert out["deleted"]["linkageConfirmations"] == 0
    assert await pool.fetchval("SELECT count(*) FROM linkage_confirmed") == 1
    await pool.execute("UPDATE review_queue SET status = 'EXPIRED'")
    out = await service.purge_expired()
    assert out["deleted"]["linkageConfirmations"] == 1


# -- W3-I8: the status route's two ages ------------------------------------------------


async def _open_then_trigger(client, aged):
    """An item opened by a conversation review; ten days later a report attaches to
    it; three days after that, status is read."""
    await _post(client, gate_record(1))
    await _post(client, review_record(1, confidence=0.9))
    [item] = await _queue(client)
    await aged(10)
    assert (await _report(client, report_body(1)))["reviewItemId"] == item["id"]
    await aged(3)
    return (await client.get("/api/v1/risk/status")).json()["ops"]


async def test_status_tells_the_age_of_the_oldest_item_from_how_long_it_has_been_idle(
        client, fake_store):
    async def aged(days):
        fake_store.age(days)
    ops = await _open_then_trigger(client, aged)
    assert ops["oldestOpenReviewItemAgeDays"] == pytest.approx(13, abs=0.01)
    assert ops["oldestOpenReviewItemIdleDays"] == pytest.approx(3, abs=0.01)


async def test_pg_status_tells_the_age_of_the_oldest_item_from_its_idle_time(client, pool):
    async def aged(days):
        await _age(pool, days)
    ops = await _open_then_trigger(client, aged)
    assert ops["oldestOpenReviewItemAgeDays"] == pytest.approx(13, abs=0.01)
    assert ops["oldestOpenReviewItemIdleDays"] == pytest.approx(3, abs=0.01)


async def test_status_idle_days_is_none_with_no_open_item(client, fake_store):
    ops = (await client.get("/api/v1/risk/status")).json()["ops"]
    assert (ops["oldestOpenReviewItemAgeDays"], ops["oldestOpenReviewItemIdleDays"]) == (
        None, None)


def test_the_status_fields_are_documented():
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    assert "`oldestOpenReviewItemAgeDays`" in readme
    assert "`oldestOpenReviewItemIdleDays`" in readme


# -- W3-I9: no line continuation collapsed into a run of spaces ---------------------------


def test_no_expression_is_collapsed_onto_one_line_with_a_run_of_spaces():
    # The integrator's own check: a run of spaces before "and"/"or" inside a line is a
    # continuation whose line break was lost while editing.
    collapsed = re.compile(r"\S {6,}(and|or) ")
    root = Path(__file__).resolve().parents[1] / "app"
    found = [f"{path.relative_to(root)}:{n}"
             for path in sorted(root.rglob("*.py"))
             for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
             if collapsed.search(line) and not line.lstrip().startswith("#")]
    assert found == []
    # And both restored lines still parse to the same conditions.
    ast.parse((root / "risk" / "mapping.py").read_text(encoding="utf-8"))
