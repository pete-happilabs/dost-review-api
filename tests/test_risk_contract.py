"""The cross-repo contract test (fraud layer contract, section 4).

Three repos have to agree on names: the gate emits signal names and reject categories,
this service maps them, the engine reads them. Before this test nothing compared the three,
and 15 of the gate's 22 signals plus most reject categories were stored and never used -
with every suite green.

tests/fixtures/gate_contract.json is a byte copy of dost-classifier's
contract/gate_contract.json (written by its scripts/export_contract.py, and tested there
against the gate's code). When the gate adds a signal or a category, refresh the copy:

    cp ../dost-classifier/contract/gate_contract.json tests/fixtures/gate_contract.json

and this file fails until the new name is either consumed or listed, with its reason, in
app/risk/mapping.py IGNORED_WITH_REASON.
"""
import json
from pathlib import Path

import pytest

from app.risk import mapping, service
from tests.conftest import VENDORED_ENGINE

FIXTURE = Path(__file__).parent / "fixtures" / "gate_contract.json"
GATE = json.loads(FIXTURE.read_text(encoding="utf-8"))
GATE_CHECKOUT = (Path(__file__).resolve().parents[2] / "dost-classifier" / "contract"
                 / "gate_contract.json")

ENGINE_CHECKOUT = Path(__file__).resolve().parents[2] / "dost-reputation" / "engine.py"

IGNORED_SIGNALS = mapping.IGNORED_WITH_REASON["signals"]
IGNORED_CATEGORIES = mapping.IGNORED_WITH_REASON["categories"]
IGNORED_VERDICTS = mapping.IGNORED_WITH_REASON["reviewVerdicts"]
# The keys of the gate's contract file whose NAMES this service has an answer for. The
# fourth list, degradedReasons, is the gate's and dost-talk's business (why a verdict is
# a fail-open): nothing here reads it, and it may grow without touching this suite.
NAME_KEYS = ("signals", "categories", "reviewVerdicts")
REQUIRED_KEYS = {"modelVersion", *NAME_KEYS, "degradedReasons"}
# Keys the gate exports for the conversation reviewer, which dost-talk mirrors and this
# service never reads (W3-I4, contract W4 section 1): which reject categories back a
# review verdict, and which gate signals or categories support each reason the reviewer
# can give. They may appear and grow without touching this suite; what is checked is
# that a copy is not stale (below) and that each has the shape dost-talk relies on.
REVIEWER_KEYS = {"reviewBackingRejects", "reviewReasonSupport"}


def _reject(category, **over):
    return {"verdict": "reject", "category": category, "tier": "text_model", **over}


def test_the_fixture_is_a_gate_contract():
    # Every key is one this suite knows: a new kind of name from the gate is a decision
    # (consume it, ignore it with a reason, or list it as the reviewer's), not a default.
    assert REQUIRED_KEYS <= set(GATE) <= REQUIRED_KEYS | REVIEWER_KEYS
    assert isinstance(GATE["modelVersion"], str) and GATE["modelVersion"]
    for key in (*NAME_KEYS, "degradedReasons"):
        names = GATE[key]
        assert names and all(isinstance(n, str) and n for n in names), key
        assert len(names) == len(set(names)), key
    if "reviewBackingRejects" in GATE:
        backing = GATE["reviewBackingRejects"]
        assert backing and set(backing) <= set(GATE["categories"])
    if "reviewReasonSupport" in GATE:
        support = GATE["reviewReasonSupport"]
        assert support and isinstance(support, dict)
        known = set(GATE["signals"]) | set(GATE["categories"])
        for reason, names in support.items():
            assert isinstance(reason, str) and reason, reason
            assert isinstance(names, list) and names and set(names) <= known, reason


def test_the_fixture_matches_the_gate_checkout_when_there_is_one():
    # CI has no sibling checkout, so this can only run on a developer machine: there it
    # turns "someone forgot to refresh the copy" into a failure instead of a surprise.
    if not GATE_CHECKOUT.exists():
        pytest.skip("no dost-classifier checkout beside this repo")
    live = json.loads(GATE_CHECKOUT.read_text(encoding="utf-8"))
    # Names only. modelVersion moves with every prompt change in the gate; a version bump
    # that adds or removes no name is not this repo's business and must not fail its suite.
    for key in (*NAME_KEYS, *sorted(REVIEWER_KEYS)):
        assert GATE.get(key) == live.get(key), (
            f"tests/fixtures/gate_contract.json is stale ({key}): copy it again from "
            "dost-classifier")


def test_every_gate_signal_is_consumed_or_ignored_with_a_reason():
    unaccounted = [n for n in GATE["signals"]
                   if n not in mapping.GATE_SIGNALS_CONSUMED and n not in IGNORED_SIGNALS]
    assert unaccounted == [], (
        f"the gate emits {unaccounted} and nothing here reads or explains them: add each to "
        "mapping.GATE_SIGNALS_CONSUMED (and the engine) or to IGNORED_WITH_REASON")
    # One answer per name: a signal cannot be both read and ignored.
    assert not set(mapping.GATE_SIGNALS_CONSUMED) & set(IGNORED_SIGNALS)
    # Neither list may rot: a name the gate no longer emits has to leave it.
    assert set(mapping.GATE_SIGNALS_CONSUMED) <= set(GATE["signals"])
    assert set(IGNORED_SIGNALS) <= set(GATE["signals"])
    # A gate signal must never share a name with one only the mapper may emit, or the
    # mapper would drop it as a forgery.
    assert [n for n in GATE["signals"] if mapping.is_reserved(n)] == []


def test_every_review_verdict_is_a_flag_or_ignored_with_a_reason():
    # The conversation reviewer's verdicts (contract W2 sections 4 and 6): each either
    # becomes the conversation_review_flag signal or is listed with why it does not.
    flags = set(mapping.REVIEW_FLAG_VERDICTS)
    unaccounted = [v for v in GATE["reviewVerdicts"] if v not in flags and v not in IGNORED_VERDICTS]
    assert unaccounted == [], (
        f"the gate's reviewer can answer {unaccounted} and nothing here maps or explains "
        "it: add it to mapping.REVIEW_FLAG_VERDICTS or to IGNORED_WITH_REASON")
    assert not flags & set(IGNORED_VERDICTS)
    assert flags <= set(GATE["reviewVerdicts"]) and set(IGNORED_VERDICTS) <= set(GATE["reviewVerdicts"])
    # ...and the mapper does what the lists say, for every verdict the gate can send.
    for verdict in GATE["reviewVerdicts"]:
        record = {"kind": "conversation_review", "ts": "2026-12-01T10:00:00Z",
                  "srcProfileId": "hum.a", "detail": {"verdict": verdict, "confidence": 0.9},
                  "signals": [{"name": mapping.CONVERSATION_REVIEW_FLAG, "confidence": 0.9}]}
        event = mapping.to_conversation_event(record, observe=False)
        if verdict in flags:
            assert [s["name"] for s in event["signals"]] == [mapping.CONVERSATION_REVIEW_FLAG]
        else:
            assert event is None, verdict


def test_every_linkage_kind_rings_or_is_ignored_with_a_reason():
    # The entity kinds the gate documents (dost-classifier API.md, signals[].entities).
    documented = {"phone", "email", "vpa", "domain", "url", "handle", "sha256"}
    ignored = set(mapping.IGNORED_WITH_REASON["linkageKinds"])
    assert set(mapping.LINKAGE_RING_KINDS) | ignored == documented
    assert not set(mapping.LINKAGE_RING_KINDS) & ignored
    for kind in documented:
        why = mapping.linkage_ignored(kind, "0123456789abcdef", frozenset())
        assert (why is None) == (kind in mapping.LINKAGE_RING_KINDS), kind
    # A kind the gate adds later is a decision, not a default: it does not ring.
    assert mapping.linkage_ignored("iban", "0123456789abcdef", frozenset()) == "kind:unknown"


def test_no_gate_signal_shares_a_name_with_a_wave2_signal():
    # The five wave 2 names are written by this service (or mapped from a record's kind);
    # one arriving in a message's `signals` list is a forgery and is dropped.
    assert not set(mapping.WAVE2_SYNTHESISED_SIGNALS) & set(GATE["signals"])
    assert all(mapping.is_reserved(name) for name in mapping.WAVE2_SYNTHESISED_SIGNALS)
    record = {"ts": "2026-12-01T10:00:00Z", "srcProfileId": "hum.a", "eventId": "E1",
              "verdict": "accept", "category": "safe",
              "signals": [{"name": n, "confidence": 1.0, "detail": {"accounts": 9}}
                          for n in mapping.WAVE2_SYNTHESISED_SIGNALS]}
    assert mapping.to_conversation_event(record, observe=False)["signals"] == []


def test_every_reason_is_a_reason():
    for kind, names in mapping.IGNORED_WITH_REASON.items():
        for name, reason in names.items():
            assert isinstance(reason, str) and len(reason.split()) >= 6, (kind, name)


def test_every_gate_category_maps_to_a_signal_or_is_ignored_with_a_reason():
    assert set(IGNORED_CATEGORIES) <= set(GATE["categories"])
    for category in GATE["categories"]:
        name = mapping.reject_signal(_reject(category))
        if category in IGNORED_CATEGORIES:
            # Ignored as a CATEGORY (it carries no information), but a reject is never
            # dropped: it is recorded as unspecified.
            assert name == "hard_reject_unspecified", category
        elif category in mapping._CATEGORICAL:
            assert name == mapping.CATEGORICAL_BLOCK, category
        else:
            assert name == f"hard_reject_{category}", category
        # Whatever the category, a shadow reject is the same name with the suffix the
        # engine ignores, and a fallback reject is nothing.
        assert mapping.reject_signal(_reject(category, gateMode="shadow")) == f"{name}_shadow"
        assert mapping.reject_signal(_reject(category, tier="fallback")) is None


def test_gate_signals_survive_the_mapper_under_their_own_names():
    # "Consumed" has to mean the name actually reaches the engine event, not just that it
    # is on a list: at full confidence nothing but a reserved name may be dropped.
    record = {"ts": "2026-12-01T10:00:00Z", "srcProfileId": "hum.a", "eventId": "E1",
              "verdict": "accept", "category": "safe",
              "signals": [{"name": n, "confidence": 1.0} for n in GATE["signals"]]}
    event = mapping.to_conversation_event(record, observe=False)
    assert [s["name"] for s in event["signals"]] == GATE["signals"]


# -- against the engine: these need the wave 1 engine and FAIL without it -------------


def test_the_vendored_engine_is_the_engine_checkouts_copy():
    # Finding F2. vendor/engine.py is a byte copy of dost-reputation/engine.py, refreshed
    # by the engine's owner. CI has no sibling checkout; on a machine that has one, a
    # copy that has drifted is a failure here instead of a suite that passes against a
    # stale engine.
    if not ENGINE_CHECKOUT.exists():
        pytest.skip("no dost-reputation checkout beside this repo")
    assert VENDORED_ENGINE.read_bytes() == ENGINE_CHECKOUT.read_bytes(), (
        "vendor/engine.py is not a byte copy of ../dost-reputation/engine.py: "
        "copy it again (cp ../dost-reputation/engine.py vendor/engine.py)")


def _consumed_by(engine, name):
    """Listed in CONSUMED_SIGNALS, or covered by the engine's own hard-reject prefix rule."""
    prefix = getattr(engine, "HARD_REJECT_PREFIX", None)
    return name in engine.CONSUMED_SIGNALS or bool(prefix and name.startswith(prefix))


def test_the_engine_reads_every_name_the_mapper_sends(wave1_engine):
    # NEEDS THE WAVE 1 ENGINE (CONSUMED_SIGNALS).
    consumed = set(wave1_engine.CONSUMED_SIGNALS)
    # The mapper's hand copy of "what the engine reads" must be true...
    assert set(mapping.GATE_SIGNALS_CONSUMED) <= consumed
    assert set(mapping.WAVE1_SYNTHESISED_SIGNALS) <= consumed
    # ...and so every gate signal is read by the engine or explicitly ignored here.
    assert [n for n in GATE["signals"] if n not in consumed and n not in IGNORED_SIGNALS] == []
    # Ignoring a name the engine reads would be a lie in the other direction.
    assert not set(IGNORED_SIGNALS) & consumed
    # Every reject category arrives under a name the engine reads.
    for category in GATE["categories"]:
        name = mapping.reject_signal(_reject(category))
        assert _consumed_by(wave1_engine, name), (category, name)
    # The low confidence floor is only for names the engine keeps state for.
    assert mapping._STATE_SEEDING <= consumed


def test_the_engine_reads_every_wave2_name_the_service_sends(wave2_engine):
    # NEEDS THE WAVE 2 ENGINE; fails naming the missing names until it is vendored.
    consumed = set(wave2_engine.CONSUMED_SIGNALS)
    assert set(mapping.WAVE2_SYNTHESISED_SIGNALS) <= consumed
    assert set(mapping.SYNTHESISED_SIGNALS) <= consumed
    # Each wave 2 signal, sent the way this service sends it, derives the contract's tag
    # (W2 section 1) - and review_cleared, alone, derives none.
    samples = {
        mapping.SHARED_LINKAGE: mapping.shared_linkage_signal("vpa", "0123456789abcdef", 3),
        mapping.USER_REPORT: {"name": mapping.USER_REPORT, "confidence": 1.0,
                              "detail": {"reporter": "hum.b"}},
        mapping.REVIEW_CONFIRMED: {"name": mapping.REVIEW_CONFIRMED, "confidence": 1.0},
        mapping.REVIEW_CLEARED: {"name": mapping.REVIEW_CLEARED, "confidence": 1.0},
        mapping.CONVERSATION_REVIEW_FLAG: {"name": mapping.CONVERSATION_REVIEW_FLAG,
                                           "confidence": 0.9},
    }
    assert set(samples) == set(mapping.WAVE2_SYNTHESISED_SIGNALS)
    for name, signal in samples.items():
        out, _ = wave2_engine.process_conversation({
            "conversationId": "c", "state": None,
            "events": [{"ts": "2026-12-01T10:00:00Z", "senderId": "hum.a",
                        "signals": [signal], "milestones": []}]})
        tags = [d["tag"] for d in out["derivedTags"]]
        expected = mapping.WAVE2_DERIVED_TAGS.get(name)
        assert tags == ([expected] if expected else []), (name, tags)
        assert all(d["profileId"] == "hum.a" for d in out["derivedTags"])
    assert set(mapping.WAVE2_DERIVED_TAGS.values()) <= set(wave2_engine.DERIVED_TAGS)


def test_the_engine_takes_the_accounts_activity(wave2_engine):
    # NEEDS THE WAVE 2 ENGINE. service._process_signals passes `activity` as the keyword
    # the contract names; this is the signature it relies on.
    out, _ = wave2_engine.process_signals(
        {"profileId": "hum.a", "state": None, "signals": [], "outcomes": []},
        activity={"conversations30d": 12, "counterparties30d": 9})
    assert "error" not in out and out["riskTier"] == "none"


def test_every_reject_category_derives_an_account_tag(wave1_engine):
    # NEEDS THE WAVE 1 ENGINE. End to end through the real mapper and the real engine: a
    # reject in ANY gate category ends as a tag the account layer scores.
    for category in GATE["categories"]:
        record = {"ts": "2026-12-01T10:00:00Z", "srcProfileId": "hum.a", "eventId": "E1",
                  **_reject(category), "signals": []}
        out, _ = wave1_engine.process_conversation({
            "conversationId": "c", "state": None,
            "events": [mapping.to_conversation_event(record, observe=False)]})
        tags = [d["tag"] for d in out["derivedTags"]]
        assert len(tags) == 1, (category, tags)
        assert tags[0] in wave1_engine.DERIVED_TAGS and tags[0] in wave1_engine.FRAUD_TAGS
        # ...and the same reject from a gate in shadow mode derives nothing at all.
        shadow, _ = wave1_engine.process_conversation({
            "conversationId": "c", "state": None,
            "events": [mapping.to_conversation_event({**record, "gateMode": "shadow"},
                                                     observe=False)]})
        assert shadow["derivedTags"] == [], category


def test_every_derived_tag_is_one_the_account_layer_scores(wave1_engine):
    # NEEDS THE WAVE 1 ENGINE. derived_to_signals forwards tag names untouched, and
    # process_signals silently skips a tag it does not know.
    assert set(wave1_engine.DERIVED_TAGS) <= set(wave1_engine.FRAUD_TAGS)
    assert all(wave1_engine.FRAUD_WEIGHTS.get(t, 0) > 0 for t in wave1_engine.DERIVED_TAGS)


def test_the_mapper_knows_which_tags_the_engine_fires_once_per_day(wave1_engine):
    # NEEDS THE WAVE 1 ENGINE. A replay tells "the same tag again" from "a new mark" by
    # mapping.tag_identity, whose grain (per conversation, or per day) has to be the
    # engine's. The mapper decides it by the hard-reject prefix; the engine by this list.
    daily = getattr(wave1_engine, "FRAUD_DAILY_TAGS", None)
    if daily is None:
        pytest.fail("vendor/engine.py does not publish FRAUD_DAILY_TAGS (wave 1)")
    assert {t for t in wave1_engine.DERIVED_TAGS if mapping.is_daily_tag(t)} == set(daily)


def test_the_status_route_agrees_that_the_engine_reads_everything(wave2_engine):
    # NEEDS THE WAVE 2 ENGINE. What an operator sees is computed from the same two lists.
    assert service.status()["engine"]["mapperNamesNotConsumed"] == []


def test_the_status_route_names_what_an_older_engine_does_not_read(wave1_engine):
    # The other direction, against whichever engine is vendored: the names the status
    # route reports as unread are exactly the ones missing from CONSUMED_SIGNALS.
    names = {*mapping.GATE_SIGNALS_CONSUMED, *mapping.SYNTHESISED_SIGNALS}
    assert service.status()["engine"]["mapperNamesNotConsumed"] == sorted(
        names - set(wave1_engine.CONSUMED_SIGNALS))
