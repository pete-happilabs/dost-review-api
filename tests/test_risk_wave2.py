"""Fraud layer wave 2: the risk service's side of CONTRACT-W2 (sections 0, 2, 3, 4, 5).

Entity joins on the gate's linkage hashes, the account's activity handed to the engine,
decay-on-read, retention, reports, the review queue and labels, the conversation
reviewer's record and the agent-output record.

Two kinds of test, as in wave 1:
  - what THIS service decides (what is stored, joined, counted, opened, purged, locked)
    runs against whichever engine is vendored;
  - what the engine makes of a wave 2 name takes the `wave2_engine` fixture, which FAILS
    with the missing engine names in its message until vendor/engine.py is the wave 2
    engine. Never a skip: these are the tests that must go green when it lands.
"""
import asyncio
import hashlib
import inspect
from datetime import UTC, datetime, timedelta

import pytest

from app import batch_engine, main, scheduler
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
RING = "linked_identifier_ring"
REPORTED = "reported_by_counterparty"
HIGH = ("high", "critical")


def H(value):
    """A linkage hash in the gate's shape: 16 hex characters of a salted sha256."""
    return hashlib.sha256(b"test-salt\x00" + value.encode()).hexdigest()[:16]


def entity(kind, value, role="own"):
    out = {"kind": kind, "hash": H(value)}
    if kind != "sha256":
        out["role"] = role
    return out


def sharing(n, sender, *entities, signal="upi_vpa_share", **over):
    """A message whose artifact signal carries linkage entities, each sender in a
    conversation of its own with a buyer of its own."""
    over.setdefault("victim", f"hum.buyer.of.{sender}")
    over.setdefault("session", f"S-{sender}")
    record = gate_record(n, sender=sender, **over)
    record["signals"].append({"name": signal, "confidence": 1.0, "tier": "artifact",
                              "detail": "", "entities": list(entities)})
    return record


def review_record(n, *, subject=SCAM, victim=VICTIM, verdict="scam", confidence=0.9, **over):
    """The record dost-talk forwards after the gate reviewed a whole conversation
    (contract W2 section 4)."""
    record_id = f"rev-{subject}-{n}"
    return {"kind": "conversation_review", "recordId": record_id, "ts": stamp(40 + n),
            "sessionId": "S1", "srcProfileId": subject, "counterpartyProfileId": victim,
            "conversationKey": pair_key(subject, victim),
            "detail": {"verdict": verdict, "playbook": "advance_fee", "confidence": confidence},
            "signals": [{"name": "conversation_review_flag", "confidence": confidence}],
            "modelVersion": "review-2026-12-02", "eventId": record_id, "verdict": "accept",
            "category": "safe", **over}


def report_body(n, reporter=VICTIM, reported=SCAM, **over):
    """POST /api/v1/reports as dost-talk fills it (contract W2 section 3)."""
    return {"reportId": f"rep-{reporter}-{reported}-{n}", "ts": stamp(50 + n),
            "reporterProfileId": reporter, "reportedProfileId": reported,
            "conversationKey": pair_key(reporter, reported), "sessionId": f"S-{reporter}",
            "reason": "scam", **over}


async def _post(client, record, expect=202):
    r = await client.post("/api/v1/signals", json=record)
    assert r.status_code == expect, r.text
    return r.json()


async def _report(client, body, expect=202):
    r = await client.post("/api/v1/reports", json=body)
    assert r.status_code == expect, r.text
    return r.json()


async def _tier(client, profile_id):
    r = await client.get(f"/api/v1/risk/profile/{profile_id}")
    assert r.status_code == 200, r.text
    return r.json()


async def _queue(client, status="open"):
    r = await client.get("/api/v1/review-queue", params={"status": status})
    assert r.status_code == 200, r.text
    return r.json()["items"]


async def _label(client, item_id, label, expect=200, reviewer="rev.asha", note=None):
    r = await client.post(f"/api/v1/review-queue/{item_id}/label",
                          json={"label": label, "reviewer": reviewer, "note": note})
    assert r.status_code == expect, r.text
    return r.json()


def _tags(fake_store, profile=SCAM):
    return set(fake_store.prof.get(profile, {}).get("state", {}).get("fraudTagStates", {}))


def _weight(fake_store, tag, profile=SCAM):
    return fake_store.prof[profile]["state"]["fraudTagStates"].get(tag, {}).get("w", 0.0)


def _pattern_weight(fake_store, profile=SCAM):
    """Everything the account carries except reports. Summed, because the engine holds
    the weight of several tags fired by one act on the heaviest of them."""
    states = fake_store.prof[profile]["state"]["fraudTagStates"]
    return sum(s.get("w", 0.0) for tag, s in states.items() if tag != REPORTED)


def _counts():
    return metrics.snapshot()["counts"]


def _names(family):
    return metrics.snapshot()["names"].get(family, {})


# -- section 0: F1, the engine is loaded at boot ---------------------------------------


@pytest.fixture
def boot(monkeypatch):
    """app.main's lifespan with everything that touches a database or a clock stubbed
    out: only what the lifespan itself decides is left. The service's DATABASE_URL is
    never dialled."""
    async def nothing(*args, **kwargs):
        return None

    for name in ("create_pool", "run_migrations", "sweep_stale_batches", "close_pool",
                 "create_onboard_pool"):
        monkeypatch.setattr(main, name, nothing)
    monkeypatch.setattr(main, "start_scheduler", lambda: None)
    monkeypatch.setattr(main, "stop_scheduler", lambda: None)
    monkeypatch.setattr(settings, "onboard_database_url", "")
    return main.lifespan


async def test_the_engine_is_loaded_at_startup_not_by_the_first_record(boot, monkeypatch):
    # Finding F1: the first record after every restart paid for the import inside its
    # request (seconds), past dost-talk's forward timeout, and was delivered three times.
    monkeypatch.setattr(batch_engine, "_engine_mod", None)
    async with boot(main.app):
        assert batch_engine._engine_mod is not None
        loaded = batch_engine._engine_mod
        # ...and an ingest then uses that module: nothing is imported inside a request.
        monkeypatch.setattr(batch_engine.importlib.util, "spec_from_file_location",
                            lambda *a, **k: pytest.fail("engine imported inside a request"))
        assert service.load_engine_module() is loaded


async def test_a_missing_engine_does_not_stop_the_boot(boot, monkeypatch, caplog):
    # Reviews and reputation reads do not need the engine, and the status route is where
    # the failure is then reported; a crash loop would hide it behind a dead port.
    def missing():
        raise ImportError("engine.py not found at /nowhere/engine.py")

    monkeypatch.setattr(main, "load_engine_module", missing)
    async with boot(main.app):
        assert main.preload_engine() is False
    assert "Engine could not be loaded at startup" in caplog.text


def test_the_daily_risk_maintenance_job_is_scheduled(monkeypatch):
    monkeypatch.setattr(scheduler.scheduler, "start", lambda: None)
    try:
        scheduler.start_scheduler()
        jobs = {job.id: job for job in scheduler.scheduler.get_jobs()}
        assert set(jobs) == {"daily_batch", "risk_maintenance"}
        assert jobs["risk_maintenance"].func is scheduler._scheduled_risk_maintenance
    finally:
        scheduler.scheduler.remove_all_jobs()


# -- section 2: linkage keys (mapping) ------------------------------------------------


def test_linkage_keys_are_the_entities_of_a_messages_signals():
    record = sharing(1, SCAM, entity("vpa", "mule@ybl"), entity("phone", "9876543210"),
                     entity("domain", "t.me"), entity("sha256", "image-bytes"),
                     {"kind": "vpa", "hash": "NOT-HEX"}, {"kind": "", "hash": H("x")},
                     "not an entity")
    record["signals"].append({"name": "contact_share", "confidence": 1.0,
                              "entities": [entity("phone", "9876543210", "mentioned"),
                                           entity("email", "a@b.in", "mentioned")]})
    keys = {(k["hashKind"], k["hash"]): k["role"] for k in mapping.linkage_keys(record)}
    assert keys == {
        ("vpa", H("mule@ybl")): "own",
        # Seen once as the sender's own and once as mentioned: own wins.
        ("phone", H("9876543210")): "own",
        ("email", H("a@b.in")): "mentioned",
        ("domain", H("t.me")): "own",         # kept as a key; whether it RINGS is a rule
    }
    # Only a message has a sender who wrote the identifiers.
    for kind in ("mode_change", "agent_removed", "conversation_review", "agent_output"):
        assert mapping.linkage_keys({**record, "kind": kind}) == []
    assert mapping.linkage_keys({"kind": "message", "signals": None}) == []


def test_the_salt_version_is_the_records_own_or_the_configured_one():
    assert mapping.salt_version({"saltVersion": "2026-12"}, "1") == "2026-12"
    assert mapping.salt_version({"saltVersion": 3}, "1") == "3"
    assert mapping.salt_version({}, "7") == "7"
    # Unusable values fall through, and nothing usable at all is version "1".
    assert mapping.salt_version({"saltVersion": "has spaces"}, "7") == "7"
    assert mapping.salt_version({"saltVersion": True}, None) == "1"


def test_the_ignore_list_is_parsed_without_trusting_it():
    good = f"vpa:{H('market@collect')}"
    parsed = mapping.parse_linkage_ignore(f" {good} , nonsense, vpa:NOTHEX,:{H('x')},, ")
    assert parsed == frozenset({("vpa", H("market@collect"))})
    assert mapping.parse_linkage_ignore(None) == frozenset()
    assert mapping.linkage_ignored("vpa", H("market@collect"), parsed) == "configured"
    assert mapping.linkage_ignored("vpa", H("mule@ybl"), parsed) is None


# -- section 2: entity joins -----------------------------------------------------------

MULES = [f"hum.mule.{i}" for i in range(1, 7)]
SHARED_VPA = entity("vpa", "collect.here@ybl")


def suspect_row(profile):
    """A profile_risk row "elevated" by the account's OWN behaviour, at scam level: an
    official persona with an ask, and an ask with no deal behind it, to two buyers of
    its own. Since contract W5 section 1 a ring with no holder scores an account only
    at scam level (service._scam_suspect); a pattern tag alone is pattern_row."""
    return scored_row(service.load_engine_module(), profile, outcomes=(),
                      signals=(("money_ask_no_milestone", f"hum.buyer.a.{profile}"),
                               ("authority_with_money", f"hum.buyer.b.{profile}")))


def pattern_row(profile):
    """A profile_risk row "elevated" by the account's own behaviour BELOW scam level: an
    identity claim then an ask, a pattern honest landlords and sellers also write."""
    return scored_row(service.load_engine_module(), profile, outcomes=(),
                      signals=(("money_ask_no_milestone", f"hum.buyer.a.{profile}"),
                               ("identity_then_money", f"hum.buyer.b.{profile}")))


async def suspects(where, *profiles):
    """Seed `profiles` as accounts suspect for their own behaviour, in the fake store
    (`where`) or, given the pool, in Postgres.

    Since contract W4 section 2 a ring of fresh accounts has no holder that can be
    shown, and such a ring scores only the accounts suspect for their own behaviour
    until a reviewer confirms it. The tests that are about how a SCORED ring behaves
    (growth, decay, clearing, the purge) seed their mules as what a ring's accounts
    are when it scores them."""
    for who in profiles:
        if isinstance(where, store.RiskStore):
            where.prof[who] = suspect_row(who)
        else:
            await store.PostgresRiskStore().put_profile(who, **suspect_row(who))


async def confirmed(where, ident=None, profiles=()):
    """A reviewer has confirmed the ring on `ident` (default SHARED_VPA under salt "1"),
    as a scam label on any of its linkage_ring items does (service.label_review_item),
    and labelled scam the linkage_ring item of each of `profiles` on it, in the fake
    store (`where`) or, given the pool, in Postgres. From then on the ring is scored for
    those accounts (contract W4 section 2): what the tests about a scored ring that
    lives for months use, where seeded suspicion would have faded. Since finding
    W4R-01 a confirmation alone scores nobody it did not name.

    The labels are written to the store only, never folded into the accounts: the
    tests that use this are about the ring, not about reviewer_confirmed_scam."""
    ident = ident or ("1", "vpa", SHARED_VPA["hash"])
    target = where if isinstance(where, store.RiskStore) else store.PostgresRiskStore()
    await target.confirm_linkage(ident)
    for who in profiles:
        item_id = await target.open_review_item(
            profile_id=who, conversation_key=mapping.linkage_conversation(*ident),
            session_id=None, reason=service.RING_ITEM_REASON, risk_score=0.0, evidence={})
        await target.close_review_item(item_id, label="scam", reviewer="test", note=None)


async def test_linked_accounts_counts_the_other_accounts_on_a_hash(client, fake_store):
    # Audit S5 / ADV-09: twenty accounts collecting on one UPI id were twenty unrelated
    # accounts. Two accounts on one id are a couple; the third makes it a ring.
    first = await _post(client, sharing(1, MULES[0], SHARED_VPA))
    second = await _post(client, sharing(1, MULES[1], SHARED_VPA))
    assert first["linkedAccounts"] == 0 and second["linkedAccounts"] == 0
    third = await _post(client, sharing(1, MULES[2], SHARED_VPA))
    assert third["linkedAccounts"] == 2
    # Every answer about a member says so from now on: a later plain message, a
    # duplicate, a tier read.
    assert (await _post(client, gate_record(2, sender=MULES[0], victim="hum.buyer.x",
                                            session="S-later")))["linkedAccounts"] == 2
    assert (await _post(client, sharing(1, MULES[2], SHARED_VPA),
                        expect=200))["linkedAccounts"] == 2
    assert (await _tier(client, MULES[1]))["linkedAccounts"] == 2
    # ...and nobody else is linked to anything.
    assert (await _tier(client, "hum.buyer.x"))["linkedAccounts"] == 0
    # What is on file is the hash, its kind, the profile and the salt version. Nothing raw.
    assert set(fake_store._mem.linkage) == {
        ("1", "vpa", SHARED_VPA["hash"], mule) for mule in MULES[:3]}


async def test_a_ring_is_scored_through_shared_linkage(client, fake_store, wave2_engine):
    # NEEDS THE WAVE 2 ENGINE (signal shared_linkage -> tag linked_identifier_ring).
    await suspects(fake_store, *MULES[:3])
    for mule in MULES[:2]:
        body = await _post(client, sharing(1, mule, SHARED_VPA))
        assert RING not in body["derivedTags"]
    # The account whose message completes the ring is scored in that same ingest...
    third = await _post(client, sharing(1, MULES[2], SHARED_VPA))
    assert RING in third["derivedTags"] and RING in _tags(fake_store, MULES[2])
    assert third["riskTier"] != "none"
    # ...and the accounts that used the hash BEFORE it rang are not touched by it: no
    # write to another account's profile inside this ingest.
    assert RING not in _tags(fake_store, MULES[0]) and RING not in _tags(fake_store, MULES[1])
    # One of them is scored on its next record,
    later = await _post(client, gate_record(2, sender=MULES[0], victim="hum.buyer.x",
                                            session="S-later"))
    assert RING in later["derivedTags"] and RING in _tags(fake_store, MULES[0])
    # the other on its next tier read (decay-on-read), once.
    read = await _tier(client, MULES[1])
    assert RING in _tags(fake_store, MULES[1]) and read["riskTier"] != "none"
    assert _counts()["tierReadsRescored"] == 1
    await _tier(client, MULES[1])
    assert _counts()["tierReadsRescored"] == 1
    assert _counts()["linkageRingsScored"] == 3
    # The tag says how big the ring is; the engine weighs by that.
    stored = [t for row in fake_store.rows for t in row["derived"] if t["tag"] == RING]
    assert stored and all(t["detail"]["accounts"] == 3
                          and t["detail"]["hash"] == SHARED_VPA["hash"] for t in stored)


async def test_a_ring_that_grows_is_scored_again(client, fake_store, wave2_engine):
    # NEEDS THE WAVE 2 ENGINE: the weight grows with the number of accounts (2 others =
    # pattern weight, 4 or more = hard evidence), so a member scored at 3 is scored
    # again when the ring reaches 5.
    await suspects(fake_store, *MULES[:5])
    for mule in MULES[:3]:
        await _post(client, sharing(1, mule, SHARED_VPA))
    at_three = fake_store.prof[MULES[2]]["risk_score"]
    for mule in MULES[3:5]:
        body = await _post(client, sharing(1, mule, SHARED_VPA))
    assert body["linkedAccounts"] == 4
    again = await _post(client, gate_record(2, sender=MULES[2], victim="hum.buyer.x",
                                            session="S-later"))
    assert RING in again["derivedTags"] and again["riskScore"] >= at_three
    # The engine was told the ring's new size (its own record of the ring says so): the
    # mule's other tags already hold its score at the uncorroborated ceiling, so the
    # size is what shows the growth.
    [ring] = fake_store.prof[MULES[2]]["state"]["linkage"].values()
    assert ring["accounts"] == 5
    assert fake_store._mem.linkage[("1", "vpa", SHARED_VPA["hash"], MULES[2])][
        "scored_accounts"] == 5
    # Scored once per size: the same message again, or another plain one, adds nothing.
    before = fake_store.prof[MULES[2]]["risk_score"]
    await _post(client, gate_record(3, sender=MULES[2], victim="hum.buyer.x", session="S-later"))
    assert fake_store.prof[MULES[2]]["risk_score"] == pytest.approx(before, abs=0.2)


async def test_an_engine_that_cannot_read_shared_linkage_leaves_the_ring_pending(
        client, fake_store, monkeypatch):
    # The vendored engine is refreshed last. Until it reads the name, a ring is counted
    # (linkedAccounts) and left unscored, so the first engine that does read it gets it.
    real = service.load_engine_module()

    class Older:
        CONSUMED_SIGNALS = tuple(n for n in real.CONSUMED_SIGNALS
                                 if n != mapping.SHARED_LINKAGE)
        process_conversation = staticmethod(real.process_conversation)
        process_signals = staticmethod(real.process_signals)

    monkeypatch.setattr(service, "load_engine_module", lambda: Older)
    await suspects(fake_store, *MULES[:3])
    for mule in MULES[:3]:
        body = await _post(client, sharing(1, mule, SHARED_VPA))
    assert body["linkedAccounts"] == 2 and RING not in body["derivedTags"]
    assert _counts()["linkageRingsEngineCannotScore"] == 1
    assert fake_store._mem.linkage[("1", "vpa", SHARED_VPA["hash"], MULES[2])][
        "scored_accounts"] == 0


@pytest.mark.parametrize("kind", ["domain", "url"])
async def test_a_public_kind_never_rings(client, fake_store, kind):
    # The ignore rule (contract W2 section 2): everyone pastes t.me and youtube links.
    for mule in MULES[:4]:
        body = await _post(client, sharing(1, mule, entity(kind, "t.me/somechannel"),
                                           signal="external_url"))
        assert body["linkedAccounts"] == 0 and RING not in body["derivedTags"]
    assert _names("linkageKeysNotJoined") == {f"kind:{kind}": 4}
    assert mapping.IGNORED_WITH_REASON["linkageKinds"][kind]
    # Stored all the same: the rule can change without the evidence having been dropped.
    assert len(fake_store._mem.linkage) == 4


async def test_an_image_hash_is_not_a_linkage_key(client, fake_store):
    for mule in MULES[:3]:
        body = await _post(client, sharing(1, mule, entity("sha256", "same-meme"),
                                           signal="screened_image"))
        assert body["linkedAccounts"] == 0
    assert fake_store._mem.linkage == {}


async def test_a_kind_this_service_has_no_rule_for_does_not_ring(client, fake_store):
    for mule in MULES[:3]:
        body = await _post(client, sharing(1, mule, entity("iban", "IN00XXXX")))
    assert body["linkedAccounts"] == 0
    assert _names("linkageKeysNotJoined") == {"kind:unknown": 3}


async def test_a_hash_ops_listed_as_shared_by_design_does_not_ring(client, fake_store,
                                                                    monkeypatch):
    # A marketplace's own collect handle is used by every honest seller on it.
    collect = entity("vpa", "marketplace@collect")
    monkeypatch.setattr(settings, "risk_linkage_ignore", f"vpa:{collect['hash']}")
    for mule in MULES[:4]:
        body = await _post(client, sharing(1, mule, collect, SHARED_VPA))
    # The listed hash links nobody; the other hash on the same messages still rings.
    assert body["linkedAccounts"] == 3
    monkeypatch.setattr(settings, "risk_linkage_ignore",
                        f"vpa:{collect['hash']},vpa:{SHARED_VPA['hash']}")
    assert (await _tier(client, MULES[0]))["linkedAccounts"] == 0
    assert _names("linkageKeysNotJoined")["configured"] == 4


async def test_a_hash_shared_by_too_many_accounts_is_put_to_a_human(client, fake_store,
                                                                    monkeypatch):
    # The hash is salted, so a courier's support number cannot be looked up; that far
    # more accounts share it than any mule ring has is the only tell. It is a reason to
    # ASK, not to stop: past the ceiling the hash used to un-ring for everybody, so the
    # largest rings were exempt and one more burner switched linkage off (RV2-RISK-05).
    monkeypatch.setattr(service, "LINKAGE_PUBLIC_ACCOUNTS", 4)
    linked = [(await _post(client, sharing(1, mule, SHARED_VPA)))["linkedAccounts"]
              for mule in MULES]
    # Counted up to the ceiling and no further; nobody drops back to 0.
    assert linked == [0, 0, 2, 3, 4, 4]
    assert (await _tier(client, MULES[0]))["linkedAccounts"] == 4
    assert "public_by_count" not in _names("linkageKeysNotJoined")
    # One review item for the HASH, however many accounts cross the line after it. It
    # names the entry ops would add to RISK_LINKAGE_IGNORE, and no account.
    link = mapping.linkage_conversation("1", "vpa", SHARED_VPA["hash"])
    items = [i for i in await _queue(client) if i["reason"] == "linkage_public_ceiling"]
    assert [(i["profileId"], i["conversationKey"]) for i in items] == [(link, link)]
    assert items[0]["riskTier"] == "none" and items[0]["rings"][0]["accounts"] == 5
    stored = fake_store._mem.items[items[0]["id"]]
    assert stored["evidence"]["ignoreEntry"] == f"vpa:{SHARED_VPA['hash']}"
    assert _counts()["linkageHashesPastCeiling"] == 1
    # Only that entry silences it.
    monkeypatch.setattr(settings, "risk_linkage_ignore", stored["evidence"]["ignoreEntry"])
    assert (await _tier(client, MULES[0]))["linkedAccounts"] == 0


async def test_a_hash_a_human_has_answered_for_is_not_asked_about_again(client, fake_store,
                                                                         monkeypatch):
    # The label on a hash item is ground truth about the identifier: it is folded into
    # no account, and the next account past the ceiling does not reopen the question.
    monkeypatch.setattr(service, "LINKAGE_PUBLIC_ACCOUNTS", 3)
    for mule in MULES[:4]:
        await _post(client, sharing(1, mule, SHARED_VPA))
    item = next(i for i in await _queue(client) if i["reason"] == "linkage_public_ceiling")
    profiles = set(fake_store.prof)
    labelled = await _label(client, item["id"], "scam")
    assert labelled["riskTier"] == "none" and set(fake_store.prof) == profiles
    assert not any(row["record"].get("kind") == "review_label" for row in fake_store.rows)
    await _post(client, sharing(1, MULES[4], SHARED_VPA))
    await _tier(client, MULES[0])
    assert [i for i in await _queue(client) if i["reason"] == "linkage_public_ceiling"] == []
    assert _counts()["linkageHashesPastCeiling"] == 1


async def test_asking_about_an_identifier_is_not_using_it(client, fake_store):
    # A victim asking "is collect.here@ybl genuine?" must not be linked to its owners.
    asked = entity("vpa", "collect.here@ybl", "mentioned")
    for mule in MULES[:3]:
        await _post(client, sharing(1, mule, SHARED_VPA))
    body = await _post(client, sharing(1, VICTIM, asked, victim=MULES[0]))
    assert body["linkedAccounts"] == 0 and RING not in body["derivedTags"]
    assert _names("linkageKeysNotJoined") == {"mentioned": 1}
    # Nor does the question make the ring bigger for its real members.
    assert (await _tier(client, MULES[0]))["linkedAccounts"] == 2
    # Two owners and one asker are not a ring either.
    other = entity("phone", "9000000001")
    await _post(client, sharing(2, MULES[3], other))
    await _post(client, sharing(2, MULES[4], other))
    await _post(client, sharing(2, VICTIM, {**other, "role": "mentioned"}, victim=MULES[3]))
    assert (await _tier(client, MULES[3]))["linkedAccounts"] == 0


async def test_a_ring_needs_its_accounts_inside_ninety_days(client, fake_store):
    await _post(client, sharing(1, MULES[0], SHARED_VPA))
    await _post(client, sharing(1, MULES[1], SHARED_VPA))
    fake_store.age(91)
    body = await _post(client, sharing(1, MULES[2], SHARED_VPA))
    assert body["linkedAccounts"] == 0
    # Two more inside the window, and it rings among those three only.
    await _post(client, sharing(1, MULES[3], SHARED_VPA))
    body = await _post(client, sharing(1, MULES[4], SHARED_VPA))
    assert body["linkedAccounts"] == 2
    assert (await _tier(client, MULES[0]))["linkedAccounts"] == 0


async def test_hashes_made_with_different_salts_are_never_joined(client, fake_store,
                                                                 monkeypatch):
    # Rotating the gate's salt changes every hash. Old and new rows of one identifier are
    # different strings, and equal strings across versions are not one identifier.
    await _post(client, sharing(1, MULES[0], SHARED_VPA))
    await _post(client, sharing(1, MULES[1], SHARED_VPA))
    body = await _post(client, sharing(1, MULES[2], SHARED_VPA, saltVersion="2"))
    assert body["linkedAccounts"] == 0
    # The configured version is what a record without one is filed under.
    monkeypatch.setattr(settings, "risk_linkage_salt_version", "2")
    await _post(client, sharing(1, MULES[3], SHARED_VPA))
    body = await _post(client, sharing(1, MULES[4], SHARED_VPA))
    assert body["linkedAccounts"] == 2
    versions = {key[3]: key[0] for key in fake_store._mem.linkage}
    assert versions == {MULES[0]: "1", MULES[1]: "1", MULES[2]: "2", MULES[3]: "2",
                        MULES[4]: "2"}


async def test_one_message_cannot_write_an_unbounded_number_of_keys(client, fake_store):
    many = [entity("phone", f"90000{i:05d}") for i in range(40)]
    await _post(client, sharing(1, MULES[0], *many))
    assert len(fake_store._mem.linkage) == mapping.LINKAGE_MAX_KEYS_PER_RECORD == 32
    assert _counts()["linkageKeysOverCap"] == 8


async def test_a_record_cannot_be_filed_under_a_linkage_conversation(client, fake_store):
    forged = gate_record(1, conversationKey=mapping.linkage_conversation(
        "1", "vpa", SHARED_VPA["hash"]))
    r = await client.post("/api/v1/signals", json=forged)
    assert r.status_code == 422 and fake_store.rows == []
    assert _counts()["recordsReservedKeyRefused"] == 1


# -- section 2: activity ---------------------------------------------------------------


@pytest.fixture
def scoring_calls(monkeypatch):
    """Every process_signals call the service makes: (payload, keyword arguments)."""
    real = service.load_engine_module()
    takes_activity = "activity" in inspect.signature(real.process_signals).parameters
    calls = []

    class Spy:
        CONSUMED_SIGNALS = getattr(real, "CONSUMED_SIGNALS", ())
        process_conversation = staticmethod(real.process_conversation)

        @staticmethod
        def process_signals(payload, activity=None):
            calls.append((dict(payload), activity))
            if takes_activity:
                return real.process_signals(payload, activity=activity)
            return real.process_signals(payload)

    monkeypatch.setattr(service, "load_engine_module", lambda: Spy)
    return calls


async def test_the_accounts_activity_is_passed_to_the_engine(client, fake_store,
                                                             scoring_calls):
    # Audit ADV-06: the engine cannot tell three asks in three conversations from three
    # asks in forty unless someone counts the forty. Only this service can.
    for i in range(3):
        await _post(client, gate_record(1, sender=SCAM, victim=f"hum.buyer.{i}",
                                        session=f"S{i}", signals=("money_ask",)))
    # A chat with DOST alone is a conversation with no counterparty.
    await _post(client, gate_record(1, sender=SCAM, victim=None, session="S-dost",
                                    signals=("money_ask",)))
    payload, keyword = scoring_calls[-1]
    assert keyword == {"conversations30d": 4, "counterparties30d": 3}
    # As the contract's keyword AND on the payload: an engine without the keyword still
    # finds it where every other input is.
    assert payload["activity"] == keyword
    # Messages only: a mode change is not the account being busy.
    await _post(client, protection_record(2, "mode_change", sender=SCAM,
                                          victim="hum.buyer.9", session="S9"))
    await _tier(client, SCAM)
    assert scoring_calls[-1][1] == {"conversations30d": 4, "counterparties30d": 3}


async def test_activity_reaches_an_engine_that_has_no_keyword_for_it(client, fake_store,
                                                                     monkeypatch):
    real = service.load_engine_module()
    seen = []

    class NoKeyword:
        CONSUMED_SIGNALS = getattr(real, "CONSUMED_SIGNALS", ())
        process_conversation = staticmethod(real.process_conversation)

        @staticmethod
        def process_signals(payload):
            seen.append(payload.get("activity"))
            return real.process_signals(payload)

    monkeypatch.setattr(service, "load_engine_module", lambda: NoKeyword)
    await _post(client, gate_record(1, signals=("money_ask",)))
    assert seen[-1] == {"conversations30d": 1, "counterparties30d": 1}


async def test_a_store_that_cannot_count_sends_no_activity(client, fake_store, monkeypatch,
                                                           scoring_calls):
    # None is "today's behaviour" to the engine (contract W2 section 1); a made-up zero
    # would be a claim that the account has had no conversations at all.
    async def unknown(profile_id, *, since):
        return None

    monkeypatch.setattr(fake_store, "activity_of", unknown)
    await _post(client, gate_record(1, signals=("money_ask",)))
    payload, keyword = scoring_calls[-1]
    assert keyword is None and "activity" not in payload


async def test_a_busy_sellers_asks_are_scored_by_rate(client, fake_store, wave2_engine):
    # NEEDS THE WAVE 2 ENGINE (volume normalisation). The honest seller of audit ADV-06:
    # a bare ask to several buyers in a week used to add up to "high" on its own.
    for i in range(12):
        await _post(client, gate_record(1, sender=SCAM, victim=f"hum.buyer.{i}",
                                        session=f"S{i}"))
    for i in range(6):
        body = await _post(client, gate_record(2, sender=SCAM, victim=f"hum.buyer.{i}",
                                               session=f"S{i}", signals=("money_ask",)))
    assert body["derivedTags"] == ["money_ask_no_milestone"]
    assert body["riskTier"] not in HIGH and fake_store.queue == []
    # The same six asks with no activity on record are the old, additive answer.
    summed, _ = wave2_engine.process_signals({
        "profileId": SCAM, "state": None,
        "signals": [{"tag": "money_ask_no_milestone", "conversationId": f"c{i}",
                     "counterpartyId": f"hum.buyer.{i}",
                     "createdAt": datetime.now(UTC).isoformat()} for i in range(6)]})
    assert summed["riskTier"] in HIGH


# -- section 2: decay-on-read ----------------------------------------------------------

FADED = [("identity_then_money", f"hum.then.{i}") for i in range(3)]


def _old_row(engine, profile_id, days=70):
    row = scored_row(engine, profile_id, outcomes=(), signals=FADED,
                     at=datetime.now(UTC) - timedelta(days=days))
    assert row["risk_tier"] in ("elevated", "high"), row["risk_tier"]
    return row


async def test_a_tier_read_is_the_tier_now_not_the_tier_stored(client, fake_store):
    # Audit OPS-05 / S17: the stored tier was as old as the account's last record. A
    # seller who tripped three tags in one week and then behaved stayed flagged for good.
    fake_store.prof[SCAM] = _old_row(service.load_engine_module(), SCAM)
    stored = fake_store.prof[SCAM]["risk_tier"]
    body = await _tier(client, SCAM)
    assert body["riskTier"] == "none" and body["riskScore"] < 30.0
    # The stored row follows, so the status counts and the next reader agree.
    assert fake_store.prof[SCAM]["risk_tier"] == "none"
    assert _names("tierChanges") == {f"{stored}->none": 1}
    assert _counts()["tierReads"] == 1 and _counts()["tierReadsRescored"] == 1


async def test_a_tier_read_that_changes_nothing_writes_nothing(client, fake_store,
                                                               monkeypatch):
    fake_store.prof[SCAM] = scored_row(service.load_engine_module(), SCAM)
    writes = []
    real_put = fake_store.put_profile

    async def put(pid, **row):
        writes.append(pid)
        await real_put(pid, **row)

    monkeypatch.setattr(fake_store, "put_profile", put)
    for _ in range(3):
        assert (await _tier(client, SCAM))["riskTier"] == "high"
    assert writes == [] and "tierReadsRescored" not in _counts()


async def test_an_ingest_answers_with_the_decayed_tier(client, fake_store):
    # dost-talk refreshes its tier cache from every ingest answer.
    fake_store.prof[SCAM] = _old_row(service.load_engine_module(), SCAM)
    plain = gate_record(1)
    assert (await _post(client, plain))["riskTier"] == "none"
    assert fake_store.prof[SCAM]["risk_tier"] == "none"
    assert (await _post(client, plain, expect=200))["riskTier"] == "none"


async def test_a_read_of_state_the_engine_refuses_answers_the_stored_tier(client, fake_store,
                                                                          monkeypatch):
    # Failing the read would become "no tier" in dost-talk: the last known answer stands.
    fake_store.prof[SCAM] = scored_row(service.load_engine_module(), SCAM)

    class Refusing:
        @staticmethod
        def process_signals(payload, activity=None):
            return {"profileId": payload["profileId"],
                    "error": {"message": "state must be an object", "willRetry": False}}, {}

    monkeypatch.setattr(service, "load_engine_module", lambda: Refusing)
    body = await _tier(client, SCAM)
    assert body["riskTier"] == "high" and body["riskScore"] == fake_store.prof[SCAM]["risk_score"]
    assert _counts()["engineErrors"] == 1 and _names("engineErrorsBy") == {"read": 1}


async def test_the_decay_sweep_brings_forward_profiles_nobody_reads(client, fake_store):
    engine = service.load_engine_module()
    fake_store.prof["hum.quiet.1"] = _old_row(engine, "hum.quiet.1")
    fake_store.prof["hum.quiet.2"] = scored_row(engine, "hum.quiet.2")
    assert await service.decay_sweep() == 2
    assert fake_store.prof["hum.quiet.1"]["risk_tier"] == "none"
    assert fake_store.prof["hum.quiet.2"]["risk_tier"] == "high"
    assert _counts()["decaySweepProfiles"] == 2


# -- sections 4 and 5: conversation_review and agent_output ---------------------------


def test_a_conversation_review_maps_to_the_flag_signal():
    event = mapping.to_conversation_event(review_record(1, confidence=0.9), observe=False)
    assert event == {"ts": stamp(41), "senderId": SCAM, "milestones": [], "signals": [{
        "name": "conversation_review_flag", "confidence": 0.9,
        "detail": {"verdict": "scam", "playbook": "advance_fee"}}]}
    # The confidence is on the record twice; neither field alone can raise the mark.
    low_detail = review_record(1, confidence=0.9)
    low_detail["detail"]["confidence"] = 0.72
    assert mapping.review_flag_signal(low_detail)["confidence"] == 0.72
    low_signal = review_record(1, confidence=0.9)
    low_signal["signals"][0]["confidence"] = 0.71
    assert mapping.review_flag_signal(low_signal)["confidence"] == 0.71
    # No verdict, an unknown verdict, "clean" or no number at all is not a flag.
    for broken in ({"detail": None}, {"detail": {"verdict": "clean", "confidence": 0.99}},
                   {"detail": {"verdict": "guilty", "confidence": 0.99}},
                   {"detail": {"verdict": "scam"}, "signals": []}):
        assert mapping.to_conversation_event(review_record(1, **broken), observe=False) is None
    # The gate's other signals on such a record are not read: it carries ONE fact.
    noisy = review_record(1)
    noisy["signals"].append({"name": "money_ask", "confidence": 1.0})
    assert [s["name"] for s in mapping.to_conversation_event(noisy, observe=False)[
        "signals"]] == ["conversation_review_flag"]


async def test_a_confident_review_opens_a_review_item(client, fake_store):
    # Contract W2 section 3: every conversation_review_flag >= 0.85 puts the conversation
    # in front of a human, whatever the account's tier.
    await _post(client, review_record(1, confidence=0.8))
    await _post(client, review_record(2, verdict="clean", confidence=0.99))
    assert await _queue(client) == []
    await _post(client, review_record(3, confidence=0.85))
    items = await _queue(client)
    assert len(items) == 1
    assert (items[0]["reason"], items[0]["profileId"], items[0]["conversationKey"]) == (
        "conversation_review", SCAM, PAIR)
    item = fake_store._mem.items[items[0]["id"]]
    assert item["evidence"]["conversationReview"] == {
        "verdict": "scam", "playbook": "advance_fee", "confidence": 0.85}
    # A later confident review of the same conversation attaches to the open item.
    await _post(client, review_record(4, confidence=0.95))
    items = await _queue(client)
    assert len(items) == 1 and [t["reason"] for t in items[0]["triggers"]] == [
        "conversation_review", "conversation_review"]
    # A review is not a message: no activity, no linkage keys, all four records on file.
    assert fake_store._mem.activity == {} and fake_store._mem.linkage == {}
    assert _names("recordKinds") == {"conversation_review": 4}


async def test_a_conversation_review_is_scored_by_its_confidence(client, fake_store,
                                                                 wave2_engine):
    # NEEDS THE WAVE 2 ENGINE (conversation_review_flag -> conversation_review_scam).
    ignored = await _post(client, review_record(1, confidence=0.6))
    assert ignored["derivedTags"] == [] and ignored["riskTier"] == "none"
    clean = await _post(client, review_record(2, verdict="clean", confidence=0.99))
    assert clean["derivedTags"] == [] and SCAM not in fake_store.prof
    pattern = await _post(client, review_record(3, confidence=0.75))
    assert pattern["derivedTags"] == ["conversation_review_scam"]
    soft = fake_store.prof[SCAM]["risk_score"]
    hard = await _post(client, review_record(4, confidence=0.9))
    assert hard["derivedTags"] == ["conversation_review_scam"] and hard["riskScore"] > soft
    # Once per conversation at each grade: another confident review adds nothing.
    again = await _post(client, review_record(5, confidence=0.95))
    assert again["derivedTags"] == []
    assert again["riskScore"] == pytest.approx(hard["riskScore"], abs=0.2)
    assert again["riskTier"] not in HIGH       # one model verdict alone is never "high"


async def test_agent_output_is_stored_and_never_scored(client, fake_store):
    # Contract W2 section 5: the agent's own text, screened by the gate. Whatever the
    # gate said about it, it is not something a person did.
    record = sharing(1, SCAM, SHARED_VPA, kind="agent_output", verdict="reject",
                     category="phishing", victim=VICTIM, session="S1")
    record["signals"].append({"name": "money_ask", "confidence": 1.0, "entities": []})
    body = await _post(client, record)
    assert body == {"duplicate": False, "riskTier": "none", "riskScore": 0.0,
                    "repeatedAcross": [], "derivedTags": [], "linkedAccounts": 0,
                    "linkedFlagged": False}
    assert [row["record"]["kind"] for row in fake_store.rows] == ["agent_output"]
    assert fake_store.prof == {} and fake_store.conv == {}
    assert fake_store._mem.linkage == {} and fake_store._mem.activity == {}
    assert fake_store.queue == [] and "derivedTags" not in metrics.snapshot()["names"]
    assert (await _post(client, record, expect=200))["riskTier"] == "none"
    # Filed under the agent's own address it is the same: stored, nothing else.
    await _post(client, {**record, "recordId": "rec-agent-2", "srcProfileId": AGENT})
    assert fake_store.prof == {} and len(fake_store.rows) == 2
    # It is no turn either: a late message is replayed over it without tripping on it.
    await _post(client, gate_record(5, signals=("identity_claim",)))
    late = await _post(client, gate_record(3, signals=("money_ask",)))
    assert _counts()["replays"] == 1 and "error" not in late


# -- section 3: reports ----------------------------------------------------------------


async def test_a_report_is_recorded_once_and_opens_a_review_item(client, fake_store):
    body = report_body(1, note="asked me to pay a customs fee first")
    first = await _report(client, body)
    assert set(first) == {"duplicate", "riskTier", "reviewItemId"}
    assert first["duplicate"] is False and first["reviewItemId"]
    # dost-talk retries: the same reportId is the same report, answered the same way.
    again = await _report(client, body, expect=200)
    assert again == {**first, "duplicate": True}
    assert len(fake_store._mem.reports) == 1 and len(fake_store._mem.items) == 1
    stored = fake_store._mem.reports[body["reportId"]]
    assert stored["scored"] is True and stored["review_item_id"] == first["reviewItemId"]
    # The report reaches the engine as a record of its own, ABOUT the reported account,
    # stored beside the conversation's other records.
    [row] = fake_store.rows
    record = row["record"]
    assert (record["kind"], record["recordId"], record["srcProfileId"]) == (
        "user_report", f"report:{body['reportId']}", SCAM)
    assert row["key"] == PAIR and row["counterparty"] == VICTIM
    # The reporter has never written anything here: a third of a report (contract W3
    # section 1, reporterWeight).
    assert mapping.to_conversation_event(record, observe=False)["signals"] == [{
        "name": "user_report", "confidence": 1.0,
        "detail": {"reporter": VICTIM, "reason": "scam", "reporterWeight": 0.3333}}]
    # No message text anywhere: the note is on the report row only, never on the record.
    assert "customs" not in str(record) and stored["note"].startswith("asked me")
    assert _counts()["reportsIngested"] == 1 and _counts()["reportsDuplicate"] == 1


async def test_a_report_counts_against_the_reported_account(client, fake_store, wave2_engine):
    # NEEDS THE WAVE 2 ENGINE (user_report -> reported_by_counterparty).
    one = await _report(client, report_body(1))
    assert REPORTED in _tags(fake_store) and VICTIM not in fake_store.prof
    # One report alone stays below "high": anyone can press the button once.
    assert one["riskTier"] not in HIGH
    two = await _report(client, report_body(2, reporter="hum.victim.2"))
    assert two["riskTier"] not in HIGH
    # Three distinct reporters inside 30 days reached "high" in wave 2. Since wave 3
    # (contract W3 section 1) reports nothing of the account's own backs stay below it,
    # however many: three accounts can be made for the purpose (finding W2-I1).
    three = await _report(client, report_body(3, reporter="hum.victim.3"))
    assert three["riskTier"] not in HIGH
    assert fake_store.prof[SCAM]["state"]["fraudTagStates"][REPORTED]["count"] == 3
    # A review item per reporter's conversation, each with its report attached.
    items = await _queue(client)
    assert len(items) == 3 and all(len(i["reports"]) == 1 for i in items)
    assert all(i["riskTier"] == three["riskTier"] for i in items)


async def test_one_reporter_counts_once_per_reported_account(client, fake_store):
    # Audit MISS-20: reports stacked per session took a seller to "high" with two
    # burner sessions. One person, one count, in however many sessions.
    await _report(client, report_body(1, sessionId="S-first"))
    second = await _report(client, report_body(2, sessionId="S-second", reason="spam",
                                               conversationKey="session:S-second"))
    reports = fake_store._mem.reports
    assert reports[report_body(1)["reportId"]]["scored"] is True
    assert reports[report_body(2)["reportId"]]["scored"] is False
    assert reports[report_body(2)["reportId"]]["not_scored_reason"] == "already_counted"
    # Recorded, in front of a reviewer, and worth nothing to the engine.
    assert second["reviewItemId"] and len(fake_store._mem.items) == 2
    assert mapping.to_conversation_event(fake_store.rows[-1]["record"], observe=False) is None
    assert _names("reportsScored") == {"scored": 1, "not_scored": 1}
    # The answer does not say which: "your report did not count" is not dost-talk's to tell.
    assert set(second) == {"duplicate", "riskTier", "reviewItemId"}


async def test_the_second_report_of_one_reporter_adds_no_score(client, fake_store,
                                                               wave2_engine):
    # NEEDS THE WAVE 2 ENGINE: the same rule, seen in the account's state.
    await _report(client, report_body(1))
    score = fake_store.prof[SCAM]["risk_score"]
    await _report(client, report_body(2, sessionId="S-second",
                                      conversationKey="session:S-second"))
    assert fake_store.prof[SCAM]["state"]["fraudTagStates"][REPORTED]["count"] == 1
    assert fake_store.prof[SCAM]["risk_score"] == pytest.approx(score, abs=0.2)


async def test_a_report_by_an_account_under_suspicion_is_recorded_not_scored(client,
                                                                              fake_store):
    # Retaliation: the scammer reports the victim who reported him. (Contract W3
    # section 1 widened the rule to "elevated" from the account's own behaviour; see
    # tests/test_risk_wave3.py.)
    fake_store.prof[SCAM] = scored_row(service.load_engine_module(), SCAM)
    assert fake_store.prof[SCAM]["risk_tier"] == "high"
    body = await _report(client, report_body(1, reporter=SCAM, reported=VICTIM))
    stored = fake_store._mem.reports[report_body(1, reporter=SCAM, reported=VICTIM)["reportId"]]
    assert stored["scored"] is False and stored["not_scored_reason"] == "reporter_elevated"
    assert body["riskTier"] == "none" and _tags(fake_store, VICTIM) == set()
    # Still recorded and still in front of a human, who can see who reported whom.
    [item] = await _queue(client)
    assert item["profileId"] == VICTIM and item["reports"][0]["scored"] is False
    assert item["reports"][0]["notScoredReason"] == "reporter_elevated"


@pytest.mark.parametrize("change", [
    {"reportedProfileId": VICTIM},                  # reporting yourself
    {"reportedProfileId": AGENT},                   # the agent is not the other human
    {"reporterProfileId": AGENT},
    {"reason": "annoying"},
    {"note": "x" * 501},
    {"reportId": ""},
    {"conversationKey": ""},
    {"ts": "yesterday"},
])
async def test_a_report_that_cannot_be_one_is_refused(client, fake_store, change):
    r = await client.post("/api/v1/reports", json=report_body(1, **change))
    assert r.status_code == 422, r.text
    assert fake_store._mem.reports == {} and fake_store.rows == []
    assert fake_store._mem.items == {}


@pytest.mark.parametrize("kind", ["user_report", "review_label"])
async def test_the_records_this_service_writes_are_not_accepted_from_outside(client,
                                                                              fake_store, kind):
    # Otherwise anyone holding the access key files a "scored" report or a "scam" label
    # by posting the record, past every rule the reports and label routes apply.
    forged = protection_record(1, kind, detail={"scored": True, "label": "scam"})
    r = await client.post("/api/v1/signals", json=forged)
    assert r.status_code == 422 and fake_store.rows == []
    assert _counts()["recordsInternalKindRefused"] == 1


async def test_a_report_that_arrives_late_is_folded_once(client, fake_store, wave2_engine):
    # NEEDS THE WAVE 2 ENGINE. A report stamped before the conversation's latest record
    # goes through the same replay as a late message.
    await _post(client, gate_record(1, signals=("identity_claim",)))
    await _post(client, gate_record(70, signals=("money_ask",)))
    body = report_body(1)                               # stamped at minute 51
    await _report(client, body)
    assert _counts()["replays"] == 1
    assert fake_store.prof[SCAM]["state"]["fraudTagStates"][REPORTED]["count"] == 1
    await _report(client, body, expect=200)
    assert fake_store.prof[SCAM]["state"]["fraudTagStates"][REPORTED]["count"] == 1


# -- section 3: review items -----------------------------------------------------------


class Scripted:
    """An engine whose tier is the number of tags folded: 1 = elevated, 2 or more = high.
    With `faded` set, a score taken with nothing to fold reads two lower, as real state
    does once its tags have decayed."""

    CONSUMED_SIGNALS = ()
    faded = False

    @staticmethod
    def process_conversation(data):
        event = data["events"][0]
        tags = [{"tag": "money_ask_no_milestone", "profileId": event["senderId"],
                 "ts": event["ts"]}] if event["signals"] else []
        return {"conversationId": data["conversationId"], "derivedTags": tags,
                "state": {"turns": 1}}, {"models": []}

    @staticmethod
    def process_signals(data):
        folded = (data.get("state") or {}).get("n", 0) + len(data["signals"])
        level = folded - (2 if Scripted.faded and not data["signals"] else 0)
        tier = "high" if level >= 2 else "elevated" if level == 1 else "none"
        return {"profileId": data["profileId"], "riskTier": tier,
                "riskScore": {"none": 0.0, "elevated": 40.0, "high": 70.0}[tier],
                "riskTags": {"money_ask_no_milestone": float(folded)}, "repeatedAcross": [],
                "state": {"n": folded}}, {"models": []}


@pytest.fixture
def scripted(monkeypatch):
    monkeypatch.setattr(Scripted, "faded", False)
    monkeypatch.setattr(service, "load_engine_module", lambda: Scripted)
    return Scripted


async def test_an_item_opens_when_an_account_first_reaches_high(client, fake_store, scripted):
    ask = ("money_ask",)
    assert (await _post(client, gate_record(1, signals=ask)))["riskTier"] == "elevated"
    assert fake_store._mem.items == {}
    assert (await _post(client, gate_record(2, signals=ask)))["riskTier"] == "high"
    [item] = fake_store._mem.items.values()
    assert (item["profile_id"], item["conversation_key"], item["reason"]) == (
        SCAM, PAIR, "high_tier")
    assert item["evidence"]["riskTags"] == {"money_ask_no_milestone": 2.0}
    # Still high on the next tag: the account did not REACH high again, so no trigger.
    # (Before wave 2 every fold above the threshold wrote to the queue.)
    await _post(client, gate_record(3, signals=ask))
    await _post(client, gate_record(4))
    assert len(fake_store._mem.items) == 1 and len(item["triggers"]) == 1
    assert _names("reviewItemTriggers") == {"high_tier": 1}


async def test_an_account_that_faded_and_is_pushed_back_reaches_high_again(client, fake_store,
                                                                           scripted):
    ask = ("money_ask",)
    for n in (1, 2, 3):
        await _post(client, gate_record(n, signals=ask))
    [item] = fake_store._mem.items.values()
    # Time passes with nobody reading: the STORED tier still says "high", the state no
    # longer does. The next tag is a crossing, even though the stored tier did not move.
    scripted.faded = True
    assert fake_store.prof[SCAM]["risk_tier"] == "high"
    assert (await _post(client, gate_record(4, signals=ask)))["riskTier"] == "high"
    assert [t["reason"] for t in item["triggers"]] == ["high_tier", "high_tier"]
    assert len(fake_store._mem.items) == 1          # attached, not a second item


async def test_an_outcome_that_takes_an_account_to_high_opens_an_item(client, fake_store):
    r = await client.post("/api/v1/outcomes", json={
        "profileId": SCAM, "reporterId": VICTIM, "sessionId": "S1",
        "tag": "paid_not_delivered", "evidence": {"amount": 5000}})
    assert r.status_code == 202 and r.json()["riskTier"] == "high"
    [item] = await _queue(client)
    assert item["reason"] == "outcome:paid_not_delivered" and item["conversationKey"] is None
    assert item["derivedTags"] == ["paid_not_delivered"]
    # A second outcome while already high opens nothing and attaches nothing.
    await client.post("/api/v1/outcomes", json={
        "profileId": SCAM, "reporterId": "hum.victim.2", "sessionId": "S2",
        "tag": "paid_not_delivered", "evidence": {}})
    [item] = await _queue(client)
    assert len(item["triggers"]) == 1


async def test_the_queue_item_has_what_a_reviewer_needs(client, fake_store):
    await _post(client, gate_record(1, signals=("money_ask",)))
    await _post(client, sharing(2, SCAM, SHARED_VPA, victim=VICTIM, session="S1"))
    for mule in MULES[:2]:
        await _post(client, sharing(1, mule, SHARED_VPA))
    reported = await _report(client, report_body(1, note="wants an advance"))
    standing = await _tier(client, SCAM)
    # The ring the scam account is in is put to a reviewer as well, one linkage_ring item
    # per account it scores (contract W3 section 2); this test is about the report's.
    [item] = [i for i in await _queue(client) if i["reason"] == "report"]
    assert set(item) >= {"id", "openedAt", "reason", "profileId", "conversationKey", "riskTier",
                         "riskScore", "derivedTags", "linkedAccounts", "reports"}
    assert item["id"] == reported["reviewItemId"] and item["reason"] == "report"
    assert (item["profileId"], item["conversationKey"]) == (SCAM, PAIR)
    # The account as it stands now, not as it stood when the item opened.
    assert (item["riskTier"], item["riskScore"]) == (standing["riskTier"], standing["riskScore"])
    assert item["linkedAccounts"] == standing["linkedAccounts"] == 2
    # What THIS conversation derived for the profile.
    assert "money_ask_no_milestone" in item["derivedTags"]
    assert item["reports"] == [{
        "reportId": report_body(1)["reportId"], "reporterProfileId": VICTIM, "reason": "scam",
        "note": "wants an advance", "ts": mapping.parse_ts(stamp(51)).isoformat(),
        "scored": True, "notScoredReason": None, "reporterWeight": 0.3333}]
    assert datetime.fromisoformat(item["openedAt"]).tzinfo is not None
    # limit and status are honoured, and validated.
    assert (await client.get("/api/v1/review-queue", params={"limit": 0})).status_code == 422
    assert (await client.get("/api/v1/review-queue", params={"status": "new"})).status_code == 422
    assert await _queue(client, "closed") == []


async def test_open_items_are_listed_highest_score_first(client, fake_store):
    fake_store.prof["hum.worse.1"] = scored_row(service.load_engine_module(), "hum.worse.1")
    await _report(client, report_body(1, reported="hum.mild.1"))
    await _report(client, report_body(2, reported="hum.worse.1"))
    assert [i["profileId"] for i in await _queue(client)] == ["hum.worse.1", "hum.mild.1"]
    r = await client.get("/api/v1/review-queue", params={"limit": 1})
    assert [i["profileId"] for i in r.json()["items"]] == ["hum.worse.1"]


# -- section 3: labels -----------------------------------------------------------------


async def test_a_label_is_ground_truth_and_closes_the_item(client, fake_store):
    item_id = (await _report(client, report_body(1)))["reviewItemId"]
    before = datetime.now(UTC)
    done = await _label(client, item_id, "unsure", note="not enough to tell")
    assert (done["id"], done["status"], done["label"], done["reviewer"], done["note"]) == (
        item_id, "closed", "unsure", "rev.asha", "not enough to tell")
    assert (done["profileId"], done["conversationKey"]) == (SCAM, PAIR)
    assert await _queue(client) == []
    [closed] = await _queue(client, "closed")
    assert closed["id"] == item_id and closed["label"] == "unsure"
    # The export an evaluation run joins its predictions against.
    r = await client.get("/api/v1/labels")
    assert r.status_code == 200 and r.json()["count"] == 1
    [label] = r.json()["labels"]
    assert set(label) >= {"id", "profileId", "conversationKey", "label", "reviewer", "note",
                          "labelledAt", "openedAt", "reason"}
    assert (label["id"], label["label"], label["profileId"]) == (item_id, "unsure", SCAM)
    # since= is inclusive of the instant, and excludes what came before it.
    since = {"since": before.isoformat()}
    assert (await client.get("/api/v1/labels", params=since)).json()["count"] == 1
    later = {"since": (datetime.now(UTC) + timedelta(minutes=1)).isoformat()}
    assert (await client.get("/api/v1/labels", params=later)).json()["count"] == 0
    assert (await client.get("/api/v1/labels", params={"since": "soon"})).status_code == 422
    # "unsure" tells the engine nothing: no label record, no fold.
    assert [row["record"]["kind"] for row in fake_store.rows] == ["user_report"]
    assert _names("labels") == {"unsure": 1}


async def test_an_item_is_labelled_once(client, fake_store):
    item_id = (await _report(client, report_body(1)))["reviewItemId"]
    first = await _label(client, item_id, "scam")
    # The request that closed it, retried, is the success it was...
    again = await _label(client, item_id, "scam")
    assert (again["id"], again["label"], again["status"]) == (item_id, "scam", "closed")
    assert again["labelledAt"] == first["labelledAt"]
    # ...and a different answer, or the same one from someone else, is refused: two
    # reviewers cannot both be the ground truth.
    await _label(client, item_id, "benign", expect=409)
    await _label(client, item_id, "scam", expect=409, reviewer="rev.other")
    assert fake_store._mem.items[item_id]["label"] == "scam"
    assert [row["record"]["kind"] for row in fake_store.rows] == ["user_report", "review_label"]
    # Unknown ids, and ids that are not ids, are a 404; a label that is not one is a 422.
    await _label(client, "00000000-0000-4000-8000-000000000000", "scam", expect=404)
    await _label(client, "not-an-id", "scam", expect=404)
    await _label(client, item_id, "guilty", expect=422)


async def test_a_trigger_after_the_label_opens_a_new_item(client, fake_store):
    first = (await _report(client, report_body(1)))["reviewItemId"]
    await _label(client, first, "unsure")
    second = (await _report(client, report_body(2)))["reviewItemId"]
    assert second != first
    assert [i["id"] for i in await _queue(client)] == [second]
    assert [i["id"] for i in await _queue(client, "closed")] == [first]


async def test_a_scam_label_confirms_the_account(client, fake_store, wave2_engine):
    # NEEDS THE WAVE 2 ENGINE (review_confirmed -> reviewer_confirmed_scam, an outcome:
    # "critical" on its own, and slow to fade).
    item_id = (await _report(client, report_body(1)))["reviewItemId"]
    done = await _label(client, item_id, "scam")
    assert done["riskTier"] == "critical"
    assert "reviewer_confirmed_scam" in _tags(fake_store)
    assert (await _tier(client, SCAM))["riskTier"] == "critical"
    [label] = (await client.get("/api/v1/labels")).json()["labels"]
    assert label["label"] == "scam"


async def test_a_benign_label_takes_that_conversations_marks_back(client, fake_store,
                                                                  wave2_engine):
    # NEEDS THE WAVE 2 ENGINE (review_cleared). The pattern tags of the labelled
    # conversation stop counting; another conversation's tags are untouched.
    for n, signals in ((1, ("identity_claim",)), (2, ("money_ask",))):
        await _post(client, gate_record(n, signals=signals))
        await _post(client, gate_record(n, signals=signals, victim="hum.victim.2",
                                        session="S2"))
    item_id = (await _report(client, report_body(1)))["reviewItemId"]
    before = fake_store.prof[SCAM]["risk_score"]
    both = _pattern_weight(fake_store)
    assert "identity_then_money" in _tags(fake_store)
    assert both > 0 and _weight(fake_store, REPORTED) > 0
    done = await _label(client, item_id, "benign")
    assert done["riskScore"] < before
    # Half of the pattern weight is gone (this conversation's), half stays (the other's);
    # the report made in the cleared conversation is taken back with it.
    assert _pattern_weight(fake_store) == pytest.approx(both / 2, rel=0.05)
    assert _weight(fake_store, REPORTED) == pytest.approx(0.0, abs=0.01)
    # A directive, not a tag: nothing called review_cleared is reported as derived.
    assert "review_cleared" not in _tags(fake_store)
    assert all("review_cleared" not in i["derivedTags"] for i in await _queue(client, "closed"))
    assert _names("accountDirectives") == {"review_cleared": 1}


# -- section 2: retention --------------------------------------------------------------


@pytest.fixture
def retention(monkeypatch):
    monkeypatch.setattr(settings, "risk_retention_days", 180)


async def test_the_purge_deletes_what_is_older_than_the_retention(client, fake_store,
                                                                  retention):
    # Audit OPS-19: nothing was ever deleted. Raw records, linkage rows and closed review
    # items older than RISK_RETENTION_DAYS go; younger ones stay.
    await _post(client, sharing(1, MULES[0], SHARED_VPA))
    old_item = (await _report(client, report_body(1, reported=MULES[0])))["reviewItemId"]
    await _label(client, old_item, "unsure")
    fake_store.age(181)
    await _post(client, sharing(1, MULES[1], SHARED_VPA))
    out = await service.purge_expired()
    assert out["deleted"] == {"signalEvents": 2, "conversations": 0, "linkageKeys": 1,
                              "linkageConfirmations": 0, "reviewItems": 1, "reports": 1,
                              "activity": 1}
    assert [row["record"]["srcProfileId"] for row in fake_store.rows] == [MULES[1]]
    assert [key[3] for key in fake_store._mem.linkage] == [MULES[1]]
    assert fake_store._mem.items == {} and fake_store._mem.reports == {}
    counts = _counts()
    assert (counts["purgeRuns"], counts["purgedSignalEvents"], counts["purgedLinkageKeys"],
            counts["purgedReviewItems"], counts["purgedReports"]) == (1, 2, 1, 1, 1)
    # A second run finds nothing left to delete.
    assert set((await service.purge_expired())["deleted"].values()) == {0}


async def test_the_purge_never_deletes_an_open_items_evidence(client, fake_store, retention):
    # The conversation under review (both people's records in it) and the report. Since
    # contract W3 section 5 nothing else of the account's: not what it sent elsewhere,
    # not its linkage rows (an item about a conversation is not about an identifier).
    await _post(client, sharing(1, SCAM, SHARED_VPA, victim=VICTIM, session="S1"))
    await _post(client, gate_record(2, sender=VICTIM, victim=SCAM, session="S1"))
    await _post(client, gate_record(1, sender=SCAM, victim="hum.victim.2", session="S2"))
    await _post(client, sharing(1, MULES[0], SHARED_VPA))
    await _post(client, sharing(1, "hum.unrelated.1", entity("phone", "9111111111")))
    item_id = (await _report(client, report_body(1)))["reviewItemId"]
    fake_store.age(400)
    out = await service.purge_expired()
    assert out["deleted"] == {"signalEvents": 3, "conversations": 0, "linkageKeys": 3,
                              "linkageConfirmations": 0, "reviewItems": 0, "reports": 0,
                              "activity": 5}
    assert {row["key"] for row in fake_store.rows} == {PAIR}
    assert len(fake_store.rows) == 3 and len(fake_store._mem.reports) == 1
    assert fake_store._mem.linkage == {}
    assert [i["id"] for i in await _queue(client)] == [item_id]
    # Once a human has decided, the evidence is ordinary old data again...
    await _label(client, item_id, "unsure")
    out = await service.purge_expired()
    assert out["deleted"]["signalEvents"] == 3 and out["deleted"]["linkageKeys"] == 0
    # ...while the decision itself, and its report, are kept for the full period.
    assert out["deleted"]["reviewItems"] == 0 and out["deleted"]["reports"] == 0
    fake_store.age(181)
    out = await service.purge_expired()
    assert (out["deleted"]["reviewItems"], out["deleted"]["reports"]) == (1, 1)


@pytest.mark.parametrize("days", [0, -5])
async def test_a_retention_below_one_day_purges_nothing(client, fake_store, monkeypatch, days):
    # 0 in an env file is far more often a mistake than a wish to delete everything.
    monkeypatch.setattr(settings, "risk_retention_days", days)
    await _post(client, gate_record(1))
    fake_store.age(1000)
    out = await service.purge_expired()
    assert out["deleted"] == {} and "skipped" in out and len(fake_store.rows) == 1
    assert _counts()["purgeSkippedDisabled"] == 1 and "purgeRuns" not in _counts()


def test_the_retention_defaults_to_180_days(monkeypatch):
    assert type(settings).model_fields["risk_retention_days"].default == 180
    for unusable in (None, "soon"):
        monkeypatch.setattr(settings, "risk_retention_days", unusable)
        assert service.retention_days() == 180


async def test_maintenance_survives_a_purge_that_fails(client, fake_store, monkeypatch,
                                                       retention):
    async def broken(*, cutoff, batch):
        raise RuntimeError("db went away")

    monkeypatch.setattr(fake_store, "purge", broken)
    fake_store.prof[SCAM] = _old_row(service.load_engine_module(), SCAM)
    await service.maintenance()                      # does not raise
    assert _counts()["purgeFailed"] == 1
    assert fake_store.prof[SCAM]["risk_tier"] == "none"     # the sweep still ran


# -- section 2: ops metrics ------------------------------------------------------------


async def test_the_status_route_reports_what_an_operator_asks_for(client, fake_store,
                                                                  retention, monkeypatch):
    record = gate_record(1, signals=("money_ask",))
    await _post(client, record)
    await _post(client, record, expect=200)
    await _post(client, protection_record(2, "mode_change"))
    await _post(client, review_record(3, confidence=0.9))
    body = report_body(1)
    await _report(client, body)
    await _report(client, body, expect=200)
    fake_store.prof["hum.high.1"] = scored_row(service.load_engine_module(), "hum.high.1")
    fake_store.age(200)
    await service.purge_expired()

    r = await client.get("/api/v1/risk/status")
    assert r.status_code == 200, r.text
    ops = r.json()["ops"]
    assert ops["ingestByKind"] == {"message": 2, "mode_change": 1, "conversation_review": 1,
                                   "user_report": 1}
    assert ops["dedupeHits"] == 2                     # one record, one report
    tiers = [row["risk_tier"] for row in fake_store.prof.values()]
    assert len(tiers) == 2 and "high" in tiers
    assert ops["tierDistribution"] == {tier: tiers.count(tier) for tier in set(tiers)}
    # The report and the confident review are about one conversation: one open item, and
    # the purge did not touch it.
    assert ops["openReviewItems"] == 1 and ops["closedReviewItems"] == 0
    assert ops["engineErrors"] == 0
    assert ops["purge"]["retentionDays"] == 180 and ops["purge"]["runs"] == 1
    # Under the purge result's own key names (finding W2-I10).
    assert ops["purge"]["deleted"] == {"signalEvents": 0, "conversations": 0,
                                       "linkageKeys": 0, "linkageConfirmations": 0,
                                       "reviewItems": 0, "reports": 0, "activity": 1}
    assert ops["purge"]["lastRunAt"]
    assert ops["linkageSaltVersion"] == "1"
    # Counts only, as before: no profile id, no record or report id.
    for secret in (SCAM, VICTIM, record["recordId"], body["reportId"], PAIR):
        assert secret not in r.text
    # The wave 1 body is all still there.
    assert {"counts", "names", "last", "engine", "ignoredWithReason"} <= set(r.json())


async def test_the_status_route_counts_engine_errors(client, fake_store, monkeypatch):
    real = service.load_engine_module()

    class Refusing:
        CONSUMED_SIGNALS = real.CONSUMED_SIGNALS
        process_signals = staticmethod(real.process_signals)

        @staticmethod
        def process_conversation(data):
            return {"conversationId": data["conversationId"],
                    "error": {"message": "events must be a list", "willRetry": False}}, {}

    monkeypatch.setattr(service, "load_engine_module", lambda: Refusing)
    r = await client.post("/api/v1/signals", json=gate_record(1, signals=("money_ask",)))
    assert r.status_code == 422
    ops = (await client.get("/api/v1/risk/status")).json()["ops"]
    assert ops["engineErrors"] == 1


async def test_the_status_route_answers_when_the_store_does_not(client, fake_store,
                                                                monkeypatch):
    # It is what an operator opens when something is wrong.
    async def broken():
        raise RuntimeError("db went away")

    monkeypatch.setattr(fake_store, "ops_counts", broken)
    r = await client.get("/api/v1/risk/status")
    assert r.status_code == 200 and r.json()["ops"]["storeError"] == "RuntimeError"
    assert "ingestByKind" in r.json()["ops"]


# -- the Postgres store ---------------------------------------------------------------


def test_the_postgres_store_overrides_every_store_method():
    # The base class's wave 2 methods work in process memory, so that a fake inherits
    # real behaviour. The real store must not inherit any of them: state kept in one
    # worker's memory is lost on restart and invisible to the other workers.
    inherited = [name for name, fn in vars(store.RiskStore).items()
                 if inspect.iscoroutinefunction(fn) and not name.startswith("_")
                 and getattr(store.PostgresRiskStore, name) is fn]
    assert inherited == []


async def _age(pool, days):
    """Make every risk row `days` older, as FakeStore.age does."""
    for table, columns in (("signal_event", ("created_at",)),
                           ("conversation_risk", ("updated_at",)),
                           ("linkage_key", ("first_seen", "last_seen", "scored_at",
                                            "cleared_at", "held_at")),
                           ("linkage_confirmed", ("confirmed_at",)),
                           ("profile_activity", ("last_message_at", "first_message_at")),
                           ("user_report", ("created_at",)),
                           ("review_queue", ("created_at", "decided_at", "last_trigger_at"))):
        sets = ", ".join(f"{c} = {c} - make_interval(days => $1)" for c in columns)
        await pool.execute(f"UPDATE {table} SET {sets}", days)


async def _table_counts(pool):
    return {table: await pool.fetchval(f"SELECT count(*) FROM {table}")
            for table in ("signal_event", "conversation_risk", "linkage_key", "user_report",
                          "review_queue", "profile_activity")}


async def test_pg_linkage_rows_and_linked_accounts(client, pool):
    linked = [(await _post(client, sharing(1, mule, SHARED_VPA, entity("domain", "t.me"))))[
        "linkedAccounts"] for mule in MULES[:3]]
    assert linked == [0, 0, 2]
    rows = await pool.fetch("SELECT salt_version, hash_kind, hash, profile_id, role, "
                            "first_seen, last_seen FROM linkage_key ORDER BY hash_kind, profile_id")
    assert [(r["hash_kind"], r["profile_id"]) for r in rows] == [
        *(("domain", m) for m in MULES[:3]), *(("vpa", m) for m in MULES[:3])]
    assert {r["salt_version"] for r in rows} == {"1"} and {r["role"] for r in rows} == {"own"}
    # Seen again, later: one row per (hash, profile), last_seen moves, first_seen stays.
    await _post(client, sharing(9, MULES[0], {**SHARED_VPA, "role": "mentioned"}, day=1))
    again = await pool.fetchrow("SELECT role, first_seen, last_seen FROM linkage_key "
                                "WHERE hash_kind='vpa' AND profile_id=$1", MULES[0])
    assert again["role"] == "own"                    # once own, a later question keeps it own
    assert again["last_seen"] > again["first_seen"] == rows[3]["first_seen"]
    assert await pool.fetchval("SELECT count(*) FROM linkage_key") == 6
    assert (await _tier(client, MULES[1]))["linkedAccounts"] == 2
    # Outside the 90 days the accounts are no longer joined.
    await _age(pool, 91)
    assert (await _tier(client, MULES[1]))["linkedAccounts"] == 0


async def test_pg_a_ring_is_scored_and_marked(client, pool, wave2_engine):
    # NEEDS THE WAVE 2 ENGINE. The same flow as the in-memory test, through the SQL.
    await suspects(pool, *MULES[:3])
    for mule in MULES[:3]:
        body = await _post(client, sharing(1, mule, SHARED_VPA))
    assert RING in body["derivedTags"]
    marks = {r["profile_id"]: r["scored_accounts"] for r in await pool.fetch(
        "SELECT profile_id, scored_accounts FROM linkage_key")}
    assert marks == {MULES[0]: 0, MULES[1]: 0, MULES[2]: 3}
    assert (await _tier(client, MULES[0]))["riskTier"] != "none"
    assert await pool.fetchval("SELECT scored_accounts FROM linkage_key WHERE profile_id=$1",
                               MULES[0]) == 3
    state = await pool.fetchval("SELECT state FROM conversation_risk WHERE session_id=$1",
                                mapping.linkage_conversation("1", "vpa", SHARED_VPA["hash"]))
    assert state is not None


async def test_pg_activity_counts_messages_in_the_window(client, pool):
    pg = store.PostgresRiskStore()
    for i in range(3):
        await _post(client, gate_record(1, sender=SCAM, victim=f"hum.buyer.{i}",
                                        session=f"S{i}"))
    await _post(client, gate_record(2, sender=SCAM, victim="hum.buyer.0", session="S0"))
    await _post(client, gate_record(1, sender=SCAM, victim=None, session="S-dost"))
    await _post(client, protection_record(3, "mode_change", sender=SCAM,
                                          victim="hum.buyer.7", session="S7"))
    await _report(client, report_body(1, reporter="hum.buyer.8"))
    since = datetime.now(UTC) - timedelta(days=30)
    assert await pg.activity_of(SCAM, since=since) == {
        "conversations30d": 4, "counterparties30d": 3}
    assert await pg.activity_of("hum.buyer.0", since=since) == {
        "conversations30d": 0, "counterparties30d": 0}
    await _age(pool, 31)
    assert await pg.activity_of(SCAM, since=since) == {
        "conversations30d": 0, "counterparties30d": 0}
    # The kind is a column since 007, written with every row.
    kinds = await pool.fetch("SELECT kind, count(*) AS n FROM signal_event GROUP BY kind")
    assert {r["kind"]: r["n"] for r in kinds} == {"message": 5, "mode_change": 1,
                                                   "user_report": 1}


async def test_pg_reports_review_items_and_labels(client, pool):
    first = await _report(client, report_body(1, note="advance fee"))
    again = await _report(client, report_body(1), expect=200)
    assert again == {**first, "duplicate": True}
    # A second reporter, in another conversation: a second OPEN item for the same account
    # (before 008 the queue held one OPEN row per profile, so this one was lost).
    second = await _report(client, report_body(2, reporter="hum.victim.2"))
    assert second["reviewItemId"] != first["reviewItemId"]
    # The same reporter again: recorded, attached to the open item, not counted.
    third = await _report(client, report_body(3))
    assert third["reviewItemId"] == first["reviewItemId"]
    rows = await pool.fetch("SELECT report_id, scored, not_scored_reason, review_item_id::text "
                            "AS item FROM user_report ORDER BY created_at, report_id")
    assert [(r["scored"], r["not_scored_reason"]) for r in rows] == [
        (True, None), (True, None), (False, "already_counted")]
    assert [r["item"] for r in rows] == [first["reviewItemId"], second["reviewItemId"],
                                         first["reviewItemId"]]
    items = {i["id"]: i for i in await _queue(client)}
    assert set(items) == {first["reviewItemId"], second["reviewItemId"]}
    assert [t["reason"] for t in items[first["reviewItemId"]]["triggers"]] == ["report", "report"]
    assert [r["reportId"] for r in items[first["reviewItemId"]]["reports"]] == [
        report_body(1)["reportId"], report_body(3)["reportId"]]

    done = await _label(client, first["reviewItemId"], "benign", note="a real seller")
    assert done["label"] == "benign"
    await _label(client, first["reviewItemId"], "scam", expect=409)
    await _label(client, "00000000-0000-4000-8000-000000000000", "scam", expect=404)
    await _label(client, "not-an-id", "scam", expect=404)
    row = await pool.fetchrow("SELECT status, label, decided_by, label_note, decided_at "
                              "FROM review_queue WHERE id = $1::uuid", first["reviewItemId"])
    assert (row["status"], row["label"], row["decided_by"], row["label_note"]) == (
        "DECIDED", "benign", "rev.asha", "a real seller")
    assert [i["id"] for i in await _queue(client)] == [second["reviewItemId"]]
    assert [i["id"] for i in await _queue(client, "closed")] == [first["reviewItemId"]]
    labels = (await client.get("/api/v1/labels", params={
        "since": (row["decided_at"] - timedelta(seconds=1)).isoformat()})).json()["labels"]
    assert [(lb["id"], lb["label"]) for lb in labels] == [(first["reviewItemId"], "benign")]
    # The label is on file as a record of its own, beside the conversation's others.
    kinds = [r["kind"] for r in await pool.fetch(
        "SELECT kind FROM signal_event WHERE conversation_key = $1 ORDER BY created_at", PAIR)]
    assert kinds == ["user_report", "user_report", "review_label"]
    ops = (await client.get("/api/v1/risk/status")).json()["ops"]
    assert (ops["openReviewItems"], ops["closedReviewItems"], ops["reports"]) == (1, 1, 3)
    assert sum(ops["tierDistribution"].values()) == 1


async def test_pg_two_reports_by_one_reporter_at_once_count_once(client, pool):
    bodies = [report_body(n, sessionId=f"S{n}") for n in range(6)]
    answers = await asyncio.gather(*(_report(client, body) for body in bodies))
    assert {a["duplicate"] for a in answers} == {False}
    assert await pool.fetchval("SELECT count(*) FROM user_report") == 6
    assert await pool.fetchval("SELECT count(*) FROM user_report WHERE scored") == 1
    # One conversation, so one open item carries all six.
    assert len({a["reviewItemId"] for a in answers}) == 1
    assert await pool.fetchval("SELECT count(*) FROM review_queue WHERE status='OPEN'") == 1


async def test_pg_two_reviewers_at_once_close_an_item_once(client, pool):
    item_id = (await _report(client, report_body(1)))["reviewItemId"]

    async def label(reviewer, value):
        r = await client.post(f"/api/v1/review-queue/{item_id}/label",
                              json={"label": value, "reviewer": reviewer})
        return r.status_code

    codes = await asyncio.gather(label("rev.a", "scam"), label("rev.b", "benign"),
                                 label("rev.c", "unsure"))
    assert sorted(codes) == [200, 409, 409]
    assert await pool.fetchval("SELECT count(*) FROM review_queue WHERE label IS NOT NULL") == 1
    # At most one label record was folded: the losing reviewers' never happened.
    assert await pool.fetchval(
        "SELECT count(*) FROM signal_event WHERE kind = 'review_label'") <= 1


async def test_pg_decay_on_read_writes_the_new_tier(client, pool):
    pg = store.PostgresRiskStore()
    row = _old_row(service.load_engine_module(), SCAM)
    await pg.put_profile(SCAM, **row)
    assert (await _tier(client, SCAM))["riskTier"] == "none"
    assert await pool.fetchval("SELECT risk_tier FROM profile_risk WHERE profile_id=$1",
                               SCAM) == "none"
    assert await pg.profiles_above_none(10) == []


async def test_pg_purge_keeps_open_evidence_and_deletes_the_rest(client, pool, retention):
    await _post(client, sharing(1, SCAM, SHARED_VPA, victim=VICTIM, session="S1"))
    await _post(client, gate_record(1, sender=SCAM, victim="hum.victim.2", session="S2"))
    await _post(client, sharing(1, MULES[0], SHARED_VPA))
    await _post(client, sharing(1, "hum.unrelated.1", entity("phone", "9111111111")))
    item_id = (await _report(client, report_body(1)))["reviewItemId"]
    await store.PostgresRiskStore().put_profile(
        "hum.kept.1", **scored_row(service.load_engine_module(), "hum.kept.1"))
    before = await _table_counts(pool)
    assert before == {"signal_event": 5, "conversation_risk": 4, "linkage_key": 3,
                      "user_report": 1, "review_queue": 1, "profile_activity": 4}
    # Young data: nothing is deleted at all.
    assert set((await service.purge_expired())["deleted"].values()) == {0}
    await _age(pool, 400)
    out = await service.purge_expired()
    # Everything but the conversation under review goes (contract W3 section 5): its
    # records (the message and the report), its state, the report and the item stay.
    # The reviewed account's message in another conversation and every linkage row go.
    # Activity is a 30-day figure with no evidence in it: every row that old goes.
    assert out["deleted"] == {"signalEvents": 3, "conversations": 3, "linkageKeys": 3,
                              "linkageConfirmations": 0, "reviewItems": 0, "reports": 0,
                              "activity": 4}
    assert await pool.fetchval(
        "SELECT count(*) FROM signal_event WHERE sender_profile_id = $1", SCAM) == 2
    assert await pool.fetchval(
        "SELECT count(DISTINCT conversation_key) FROM signal_event") == 1
    assert await pool.fetchval("SELECT count(*) FROM conversation_risk WHERE session_id=$1",
                               PAIR) == 1
    assert await pool.fetchval("SELECT count(*) FROM linkage_key") == 0
    # Closed, and older than the retention: everything about it goes, in one run.
    await _label(client, item_id, "unsure")
    await _age(pool, 181)
    out = await service.purge_expired()
    assert out["deleted"] == {"signalEvents": 2, "conversations": 1, "linkageKeys": 0,
                              "linkageConfirmations": 0, "reviewItems": 1, "reports": 1,
                              "activity": 0}
    assert set((await _table_counts(pool)).values()) == {0}
    # An account's own state is not raw data and is not purged.
    assert await pool.fetchval(
        "SELECT count(*) FROM profile_risk WHERE profile_id = 'hum.kept.1'") == 1


async def test_pg_purge_in_batches_deletes_everything_it_should(client, pool, retention):
    for i in range(7):
        await _post(client, gate_record(1, sender=f"hum.old.{i}", victim=f"hum.buyer.{i}",
                                        session=f"S{i}"))
    await _age(pool, 200)
    counts = await store.PostgresRiskStore().purge(
        cutoff=datetime.now(UTC) - timedelta(days=180), batch=3)
    assert counts["signalEvents"] == 7 and counts["conversations"] == 7
    assert await pool.fetchval("SELECT count(*) FROM signal_event") == 0


async def test_pg_purge_waits_for_an_item_that_is_being_opened(pool):
    # The race the purge lock closes. An ingest is opening a review item about an old
    # conversation; its transaction has not committed, so the purge cannot SEE the item,
    # and without the lock it would delete that conversation's records as unprotected.
    pg = store.PostgresRiskStore()
    record = gate_record(1)
    await pg.insert_signal_event(record, conversation_key=PAIR, counterparty=VICTIM,
                                 event_ts=mapping.parse_ts(record["ts"]))
    await _age(pool, 400)
    opened, release = asyncio.Event(), asyncio.Event()

    async def opener():
        async with pg.transaction(f"conversation:{PAIR}"):
            await pg.open_review_item(profile_id=SCAM, conversation_key=PAIR, session_id="S1",
                                      reason="report", risk_score=10.0, evidence={})
            opened.set()
            await release.wait()

    opening = asyncio.create_task(opener())
    await opened.wait()
    purge = asyncio.create_task(pg.purge(cutoff=datetime.now(UTC) - timedelta(days=180)))
    try:
        done, _ = await asyncio.wait({purge}, timeout=0.7)
        assert not done, "the purge ran while a review item was being opened"
    finally:
        # Whatever the assertion said, let the opener commit: its open transaction
        # would otherwise hold the table against the cleanup after this test.
        release.set()
        await opening
    counts = await asyncio.wait_for(purge, 15)
    assert counts["signalEvents"] == 0
    assert await pool.fetchval("SELECT count(*) FROM signal_event") == 1
    assert await pool.fetchval("SELECT count(*) FROM review_queue WHERE status='OPEN'") == 1


# -- concurrency: one account, everything at once --------------------------------------

STORM = "hum.storm.1"


async def _storm(client, pool, messages=6, reports=4):
    """Ingest, reports and labels for ONE account, all at once, against Postgres.

    Returns what was sent. Every path below folds into the same profile row; the wave 1
    locking pattern (a conversation lock, then the profile lock, always in that order)
    is what keeps one fold from overwriting another, and what this would deadlock or
    lose state without.
    """
    early = [await _report(client, report_body(100 + i, reporter=f"hum.early.{i}",
                                               reported=STORM)) for i in range(2)]
    sent = {
        "messages": [gate_record(1, sender=STORM, victim=f"hum.buyer.{i}", session=f"S-m{i}",
                                 signals=("money_ask",)) for i in range(messages)],
        "reports": [report_body(i, reporter=f"hum.rep.{i}", reported=STORM)
                    for i in range(reports)],
        "labels": [(early[0]["reviewItemId"], "scam"), (early[1]["reviewItemId"], "benign")],
    }

    async def post(path, body):
        r = await client.post(path, json=body)
        return r.status_code

    calls = [post("/api/v1/signals", m) for m in sent["messages"]]
    calls += [post("/api/v1/reports", r) for r in sent["reports"]]
    calls += [post(f"/api/v1/review-queue/{item}/label", {"label": label, "reviewer": "rev.a"})
              for item, label in sent["labels"]]
    calls += [_tier(client, STORM) for _ in range(4)]
    results = await asyncio.wait_for(asyncio.gather(*calls), 60)
    codes = [r for r in results if isinstance(r, int)]
    assert set(codes) <= {200, 202}, codes
    return sent


async def test_ingest_reports_and_labels_for_one_account_lose_nothing(client, pool):
    sent = await _storm(client, pool)
    messages, reports = len(sent["messages"]), len(sent["reports"]) + 2
    # Every record is on file: the messages, one record per report, one per label.
    kinds = {r["kind"]: r["n"] for r in await pool.fetch(
        "SELECT kind, count(*) AS n FROM signal_event WHERE sender_profile_id = $1 "
        "GROUP BY kind", STORM)}
    assert kinds == {"message": messages, "user_report": reports, "review_label": 2}
    assert await pool.fetchval(
        "SELECT count(*) FROM user_report WHERE reported_profile_id = $1 "
        "AND review_item_id IS NOT NULL AND scored", STORM) == reports
    # Every message's tag is in the account: not one fold was overwritten by another.
    state = store._jsonb(await pool.fetchval(
        "SELECT state FROM profile_risk WHERE profile_id = $1", STORM))
    assert state["fraudTagStates"]["money_ask_no_milestone"]["count"] == messages
    # Both labels landed, each on its own item; every new report has its own open item.
    labelled = {str(r["id"]): r["label"] for r in await pool.fetch(
        "SELECT id, label FROM review_queue WHERE label IS NOT NULL")}
    assert labelled == dict(sent["labels"])
    open_keys = {r["conversation_key"] for r in await pool.fetch(
        "SELECT conversation_key FROM review_queue WHERE status = 'OPEN' AND profile_id = $1",
        STORM)}
    assert {r["conversationKey"] for r in sent["reports"]} <= open_keys
    # The stored tier is the one a fresh read computes: no fold left a stale row behind.
    stored = await pool.fetchval("SELECT risk_tier FROM profile_risk WHERE profile_id = $1",
                                 STORM)
    assert (await _tier(client, STORM))["riskTier"] == stored


async def test_the_storm_scores_every_report_and_both_labels(client, pool, wave2_engine):
    # NEEDS THE WAVE 2 ENGINE: the same storm, read through the wave 2 tags.
    sent = await _storm(client, pool)
    state = store._jsonb(await pool.fetchval(
        "SELECT state FROM profile_risk WHERE profile_id = $1", STORM))
    tags = state["fraudTagStates"]
    assert tags[REPORTED]["count"] == len(sent["reports"]) + 2
    assert tags["reviewer_confirmed_scam"]["count"] == 1
    assert tags["money_ask_no_milestone"]["count"] == len(sent["messages"])
    assert (await _tier(client, STORM))["riskTier"] == "critical"
