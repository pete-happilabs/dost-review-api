"""Persistence for the risk service. RiskStore is the seam tests substitute."""
from __future__ import annotations

import contextlib
import json
import uuid
from collections.abc import AsyncIterator
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta
from typing import Any

from app.database import get_pool  # the review API's asyncpg pool accessor
from app.risk import mapping

# The connection whose transaction the current task is inside, if any. Every store call on
# this task routes through it, so the reads, the engine's fold and the writes of one ingest
# share one transaction (and one advisory lock). Each asyncio task sees its own value.
_conn: ContextVar[Any] = ContextVar("risk_store_conn", default=None)

# hashtext folds the key to int4; a collision between two keys only serializes two ingests
# that did not need it, never lets two that did overlap. The lock releases with the commit.
_LOCK = "SELECT pg_advisory_xact_lock(hashtext($1))"


# The purge deletes old rows unless an OPEN review item needs them, and "is there an open
# item" is only a safe question while no item can be opened behind its back. Whoever opens
# an item takes this lock SHARED first; a purge batch takes it EXCLUSIVE. Two-key form: a
# separate lock space from the hashtext(key) locks above, so no conversation or profile
# key can collide with it.
_PURGE_SHARED = "SELECT pg_advisory_xact_lock_shared(7421, 1)"
_PURGE_EXCLUSIVE = "SELECT pg_advisory_xact_lock(7421, 1)"

# A review item remembers what was attached to it, up to this many triggers: an account
# under a report storm must not grow one row without bound.
MAX_TRIGGERS = 50

# A linkage row remembers the people a "mentioned" identifier was given to, up to this
# many: the promotion rules need "this person" and "how many people", not a history.
MAX_LINKAGE_PEERS = 8
# How far back a ring is built (service.LINKAGE_WINDOW is this): the accounts on an
# identifier that were seen within it of a moment are the ring a reviewer was shown then.
LINKAGE_WINDOW = timedelta(days=90)
# How far back in a conversation sender_asked looks, in records. The question is asked
# for the rare message that only mentions an identifier; it must not become a scan of a
# years-long thread.
SENDER_ASKED_SCAN = 2000

# Who closed an item nobody worked within RISK_REVIEW_MAX_AGE_DAYS (contract W3 section
# 5): it is closed "unsure" under this name, which no human reviewer can be mistaken for
# in the label export, and its note says why.
EXPIRED_REVIEWER = "expired"
EXPIRED_NOTE = "closed unworked after the review max age"


def _jsonb(value: Any) -> Any:
    """asyncpg hands JSONB back as text here (no codec on the pool) - decode it."""
    return json.loads(value) if isinstance(value, str) else value


def _item_id(value: Any) -> str | None:
    """A review item id as a canonical uuid string, or None for anything else: an id is a
    path segment a caller typed, and "not a uuid" has to be a 404, not a database error."""
    try:
        return str(uuid.UUID(str(value)))
    except (ValueError, AttributeError, TypeError):
        return None


def _suspect(row: dict[str, Any] | None, tiers: tuple[str, ...], ignore: tuple[str, ...],
             min_weight: float) -> bool:
    """Could a stored profile_risk row be suspect for its own behaviour (service
    _own_elevated): a tier in `tiers` and a tag outside `ignore` weighing more than
    `min_weight`. A row with no tags on file (before migration 010) at such a tier may
    be: the caller scores it to know (service._suspects_among)."""
    if not row or row.get("risk_tier") not in tiers:
        return False
    tags = row.get("risk_tags")
    if tags is None:
        return True
    return isinstance(tags, dict) and any(
        isinstance(weight, (int, float)) and weight > min_weight
        for tag, weight in tags.items() if tag not in ignore)


class _Memory:
    """The wave 2 tables, in process memory (see RiskStore)."""

    def __init__(self) -> None:
        self.linkage: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        # (profile, conversation key) -> {"counterparty", "at", "first"}: profile_activity
        # (last_message_at, first_message_at).
        self.activity: dict[tuple[str, str], dict[str, Any]] = {}
        self.reports: dict[str, dict[str, Any]] = {}
        self.items: dict[str, dict[str, Any]] = {}
        # Conversation keys the purge deleted raw records of: history_purged_at.
        self.purged_history: set[str] = set()
        # (salt version, kind, hash) -> {"confirmed_at", "review_item_id"}: linkage_confirmed.
        self.confirmed: dict[tuple[str, str, str], dict[str, Any]] = {}


class RiskStore:
    """Interface; PostgresRiskStore below is the real one, tests substitute a fake.

    `transaction` is deliberately beyond the plan's per-call pool.acquire(): one ingest's
    reads, engine fold and writes share a transaction serialized per key, so overlapping
    records for a conversation or sender cannot discard each other's fold (README, Risk
    service).

    "Conversation key" below is mapping.conversation_key(record): the server-built
    conversationKey when the record carries one, else its sessionId.
    """

    @contextlib.asynccontextmanager
    async def transaction(self, lock_key: str) -> AsyncIterator[None]:
        """Run the block atomically, serialized with every other block on the same key.

        The base version is a no-op so fakes inherit the interface; the Postgres one takes
        an advisory lock inside a real transaction.
        """
        yield

    async def get_conversation_state(self, conversation_key: str) -> dict | None: ...
    async def put_conversation_state(self, conversation_key: str, state: dict) -> None: ...
    async def get_profile(self, profile_id: str) -> dict | None: ...
    async def put_profile(self, profile_id: str, **row: Any) -> None: ...
    async def insert_signal_event(self, record: dict, *, conversation_key: str | None = None,
                                  counterparty: str | None = None,
                                  event_ts: datetime | None = None) -> bool: ...
    async def latest_event_ts(self, conversation_key: str, *,
                              max_ahead: timedelta | None = None) -> datetime | None: ...
    async def count_conversation_events(self, conversation_key: str, limit: int) -> int: ...
    async def conversation_events(self, conversation_key: str, limit: int) -> list[dict]: ...
    async def derived_tags_of(self, record: dict) -> list[dict]: ...
    async def set_derived_tags(self, record: dict, derived: list[dict]) -> None: ...
    async def insert_outcome(self, **row: Any) -> None: ...

    async def enqueue_review(self, **row: Any) -> None:
        """The pre-wave-2 queue hook: one call per item opened. Kept for stores written
        against it (the in-memory open_review_item below still calls it)."""

    # -- fraud layer wave 2 ----------------------------------------------------------
    # Everything below has a working IN-MEMORY default, unlike the methods above. A fake
    # written before wave 2 (this repo's tests, the evaluation harness's store) inherits
    # linkage, reports, the review queue and the purge with the semantics the SQL has,
    # instead of silently inheriting "nothing happens". PostgresRiskStore overrides every
    # one of them (tests/test_risk_wave2.py checks that none is left to process memory).

    @property
    def _mem(self) -> _Memory:
        # Created on first use: a subclass with its own __init__ need not call ours.
        mem = self.__dict__.get("_wave2_memory")
        if mem is None:
            mem = self.__dict__["_wave2_memory"] = _Memory()
        return mem

    @staticmethod
    def _now() -> datetime:
        return datetime.now(UTC)

    async def lock(self, lock_key: str) -> None:
        """Take one more lock inside the current transaction (a no-op without one)."""

    async def note_activity(self, *, profile_id: str, conversation_key: str,
                            counterparty: str | None) -> None:
        """One message by `profile_id` just arrived in `conversation_key`. Kept as one
        row per (profile, conversation): when it first and last wrote there, and to whom."""
        row = self._mem.activity.setdefault((profile_id, conversation_key),
                                            {"counterparty": None, "at": self._now(),
                                             "first": self._now()})
        row["at"] = max(row["at"], self._now())
        if counterparty:
            row["counterparty"] = counterparty

    async def activity_of(self, profile_id: str, *, since: datetime) -> dict[str, int] | None:
        """How busy the account has been since `since`: distinct conversations it sent a
        message in, and distinct people it sent one to. None = not known."""
        rows = [row for (who, _), row in self._mem.activity.items()
                if who == profile_id and row["at"] >= since]
        return {"conversations30d": len(rows),
                "counterparties30d": len({r["counterparty"] for r in rows if r["counterparty"]})}

    async def service_history(self, profile_ids: list[str], *,
                              exclude_profiles: tuple[str, ...] | list[str] = (),
                              exclude_conversation: str | None = None,
                              counterparties_before: datetime | None = None,
                              cap: int = 8) -> dict[str, dict[str, Any]]:
        """How established each profile is on this service with OTHER PEOPLE, for every
        id in `profile_ids`, from the conversations still on file in which it wrote to
        another human (a counterparty) not named in `exclude_profiles`, other than
        `exclude_conversation`:
          `firstSeenAt`    when it first wrote in one of them (None = in none), and
          `conversations`  how many distinct people it wrote to in them, COUNTED UP TO
                           `cap`: the callers only ask "none, one, a few, or plenty".
        A chat with the DOST agent alone has no counterparty and is no standing: one line
        to the agent in each of five sessions made a throwaway account look like a
        reporter with five conversations, and two such burners outranked a new seller on
        her own identifier (finding RV3-RISK-02). Nor is the chat being judged: the caller
        excludes the reported account, or the accounts on the identifier.

        With `counterparties_before`, only people who had themselves written to somebody
        before that time count (their earliest first_message_at): a holder's history must
        not be bought with socks made for the purpose, and a sock that never writes, or
        first writes once the identifier is in play, is not "another person" here
        (finding W4-I1)."""
        excluded = set(exclude_profiles)
        out = {}
        for pid in dict.fromkeys(profile_ids):
            rows = [row for (who, key), row in self._mem.activity.items()
                    if who == pid and key != exclude_conversation and row["counterparty"]
                    and row["counterparty"] not in excluded
                    and (counterparties_before is None
                         or self._active_before(row["counterparty"], counterparties_before))]
            out[pid] = {"firstSeenAt": min((r["first"] for r in rows), default=None),
                        "conversations": min(len({r["counterparty"] for r in rows}), cap)}
        return out

    def _active_before(self, profile_id: str, when: datetime) -> bool:
        """Had `profile_id` written in any conversation before `when`?"""
        return any(who == profile_id and row["first"] < when
                   for (who, _), row in self._mem.activity.items())

    async def reporter_record(self, profile_id: str) -> dict[str, int]:
        """How this profile's earlier reports turned out: `labelled`, how many of them
        a reviewer labelled scam or benign (an expired item is labelled by nobody), and
        `benign`, how many of those benign."""
        labelled = benign = 0
        for report in self._mem.reports.values():
            item = self._mem.items.get(report.get("review_item_id") or "")
            if (report["reporter_profile_id"] != profile_id or item is None
                    or item["reviewer"] == EXPIRED_REVIEWER):
                continue
            if item["label"] in ("scam", "benign"):
                labelled += 1
                benign += item["label"] == "benign"
        return {"labelled": labelled, "benign": benign}

    async def own_tag_in(self, conversation_key: str, profile_id: str, *,
                         ignore: tuple[str, ...] = ()) -> bool:
        """Has `profile_id` a derived tag of its own in this conversation: one fired by
        the stage machine on ITS turns, recorded on the record that caused it, and not
        named in `ignore`? Answered from the stored records, through the interface every
        store implements."""
        for row in await self.conversation_events(conversation_key, SENDER_ASKED_SCAN) or []:
            for tag in row.get("derived") or []:
                if (isinstance(tag, dict) and tag.get("profileId") == profile_id
                        and tag.get("tag") not in ignore):
                    return True
        return False

    async def standings(self, profile_ids: list[str]) -> dict[str, dict[str, Any]]:
        """The stored profile_risk rows of `profile_ids` that exist, by id (the shape
        get_profile returns, `risk_tags` included when the row has it)."""
        out = {}
        for pid in dict.fromkeys(profile_ids):
            row = await self.get_profile(pid)
            if row:
                out[pid] = row
        return out

    async def observe_linkage(self, *, salt_version: str, hash_kind: str, hash: str,
                              profile_id: str, role: str, at: datetime,
                              peer: str | None = None, promote_at: int | None = None,
                              promoted: str | None = None) -> str:
        """Upsert (hash, kind, profile) with first/last seen; returns the role now on file.

        "own" is never downgraded to "mentioned": having once offered an identifier as
        yours, asking about it later does not make it someone else's.

        `peer` is who a MENTIONED identifier was given to; the row keeps up to
        MAX_LINKAGE_PEERS distinct ones. With `promote_at`, a mentioned row that has
        reached that many becomes "own" (promoted "repeated"). `promoted` says why the
        caller passes "own" for an identifier the gate read as mentioned; None is the
        gate's own reading, which replaces any earlier reason.
        """
        key = (salt_version, hash_kind, hash, profile_id)
        row = self._mem.linkage.get(key)
        if row is None:
            row = self._mem.linkage[key] = {
                "role": "mentioned", "first_seen": at, "last_seen": at, "scored_accounts": 0,
                "scored_at": None, "cleared_at": None, "promoted": None, "peers": [],
                "held_at": None, "held_as": None}
        else:
            row["first_seen"] = min(row["first_seen"], at)
            row["last_seen"] = max(row["last_seen"], at)
        if peer and peer not in row["peers"] and len(row["peers"]) < MAX_LINKAGE_PEERS:
            row["peers"].append(peer)
        if role == "own":
            if promoted is None or row["role"] != "own":
                row["promoted"] = promoted
            row["role"] = "own"
        elif row["role"] != "own" and promote_at is not None and len(row["peers"]) >= promote_at:
            row["role"], row["promoted"] = "own", "repeated"
        return row["role"]

    def _owners(self, ident: tuple[str, str, str], since: datetime,
                cap: int) -> list[tuple[str, dict[str, Any]]]:
        """(profile, row) for the accounts using `ident` as their own since `since`,
        most recently seen first, at most `cap`: the ring, as far as it is counted."""
        rows = [(who, row) for (v, k, h, who), row in self._mem.linkage.items()
                if (v, k, h) == ident and row["role"] == "own" and row["last_seen"] >= since]
        rows.sort(key=lambda pair: pair[1]["last_seen"], reverse=True)
        return rows[:cap]

    async def ring_members(self, ident: tuple[str, str, str], *, since: datetime,
                           cap: int) -> list[dict[str, Any]]:
        """The accounts using `ident` as their own since `since`, most recently seen
        first, at most `cap`: [{profileId, firstSeen, scoredAt, heldAt, clearedAt}],
        firstSeen being when each first used the identifier and the rest that account's
        row's own marks (linkage_of says what each means)."""
        return [{"profileId": who, "firstSeen": row["first_seen"],
                 "scoredAt": row["scored_at"], "heldAt": row.get("held_at"),
                 "clearedAt": row["cleared_at"]}
                for who, row in self._owners(ident, since, cap)]

    async def linkage_of(self, profile_id: str, *, since: datetime, cap: int,
                         limit: int = 256) -> list[dict[str, Any]]:
        """`profile_id`'s rows of the kinds that can ring (mapping.LINKAGE_RING_KINDS),
        used since `since`, most recent first, at most `limit`. One read answers
        everything an ingest or a tier read asks about linkage:

          saltVersion, hashKind, hash   the key
          role, promoted, peers         "own" / "mentioned", and how a mention became own
          firstSeen, lastSeen           this profile's use of it
          scoredAccounts, scoredAt      the ring size it was last scored (or held) at,
                                        and when it was last scored
          heldAt, heldAs                when it was last held instead of scored, and as
                                        what ("holder" / "no_holder" / "not_suspect");
                                        None once scored
          clearedAt                     a reviewer took this profile out of the ring
          confirmedAt                   a reviewer confirmed the ring on this identifier
                                        (linkage_confirmed); None when nobody has
          accounts                      for an own, uncleared row: the accounts using the
                                        hash as their own since `since`, this one
                                        included, COUNTED UP TO `cap` and no further;
                                        0 for any other row
          earliestOther                 the earliest firstSeen among the other accounts
                                        counted; None when there are none
          newestJoined                  the latest firstSeen among ALL the accounts
                                        counted, this one included: when the newest
                                        account joined the ring; None for a row with
                                        no count

        Bounded on purpose: kinds that never ring are not read at all, and a hash that
        half the platform shares costs `cap` index entries, not a count of everybody.
        """
        mine = [(key, row) for key, row in self._mem.linkage.items()
                if key[3] == profile_id and key[1] in mapping.LINKAGE_RING_KINDS
                and row["last_seen"] >= since]
        mine.sort(key=lambda pair: pair[1]["last_seen"], reverse=True)
        out = []
        for (version, kind, value, _), row in mine[:limit]:
            accounts, earliest, newest = 0, None, None
            if row["role"] == "own" and row["cleared_at"] is None:
                owners = self._owners((version, kind, value), since, cap)
                accounts = len(owners)
                others = [other["first_seen"] for who, other in owners if who != profile_id]
                earliest = min(others) if others else None
                newest = max((other["first_seen"] for _, other in owners), default=None)
            confirmed = self._mem.confirmed.get((version, kind, value)) or {}
            out.append({"saltVersion": version, "hashKind": kind, "hash": value,
                        "role": row["role"], "promoted": row["promoted"],
                        "peers": list(row["peers"]), "firstSeen": row["first_seen"],
                        "lastSeen": row["last_seen"], "scoredAccounts": row["scored_accounts"],
                        "scoredAt": row["scored_at"], "clearedAt": row["cleared_at"],
                        "heldAt": row.get("held_at"), "heldAs": row.get("held_as"),
                        "confirmedAt": confirmed.get("confirmed_at"),
                        "accounts": accounts, "earliestOther": earliest,
                        "newestJoined": newest})
        return out

    async def linked_profiles(self, profile_id: str, keys: list[tuple[str, str, str]], *,
                              since: datetime, cap: int) -> int:
        """Distinct OTHER profiles that used any of `keys` as their own since `since`,
        counting at most `cap` per key."""
        linked: set[str] = set()
        for ident in set(keys):
            others = [who for who, _ in self._owners(ident, since, cap + 1) if who != profile_id]
            linked.update(others[:cap])
        return len(linked)

    async def suspect_mates(self, profile_id: str, keys: list[tuple[str, str, str]], *,
                            since: datetime, cap: int, tiers: tuple[str, ...],
                            ignore: tuple[str, ...], min_weight: float,
                            ) -> dict[tuple[str, str, str], int]:
        """For each of `keys`, how many OTHER accounts on it (ring_members' ring: the
        `cap` most recently seen owners since `since`), not cleared by a reviewer, could
        be suspect for their own behaviour by their stored standing (_suspect). Keys
        with none are left out. One bounded read: what linkedFlagged (b) judges first."""
        out: dict[tuple[str, str, str], int] = {}
        for ident in dict.fromkeys(keys):
            n = 0
            for who, row in self._owners(ident, since, cap):
                if (who != profile_id and row["cleared_at"] is None
                        and _suspect(await self.get_profile(who), tiers, ignore, min_weight)):
                    n += 1
            if n:
                out[ident] = n
        return out

    async def ring_labelled_scam(self, profile_id: str, conversation_key: str) -> bool:
        """Has a reviewer labelled an item of `profile_id` filed under `conversation_key`
        (an identifier's own key: its linkage_ring item) scam?"""
        return any(item["profile_id"] == profile_id
                   and item["conversation_key"] == conversation_key
                   and item["label"] == "scam" for item in self._mem.items.values())

    async def mark_linkage_scored(self, *, salt_version: str, hash_kind: str, hash: str,
                                  profile_id: str, accounts: int,
                                  at: datetime | None = None, held: str | None = None,
                                  ) -> None:
        """This profile has been scored (or, with `held`, deliberately not scored) for
        the hash at this ring size, now. The size can go DOWN: it is the size last scored
        at, not a high-water mark, so a ring that shrank and grows again is scored again.

        `held` says what the profile is held as: "holder" (the others joined its
        identifier), "no_holder" (nobody on it could be shown to be the holder) or
        "not_suspect" (another account holds it and this one is not suspect of its own
        at scam level). A hold records the size, `held_at` and `held_as`; `scored_at` stays what it was,
        so it still answers "has the engine ever been told this profile is in a ring on
        this identifier": NULL for a holder that never was. Scoring clears the hold."""
        row = self._mem.linkage.get((salt_version, hash_kind, hash, profile_id))
        if row is not None:
            row["scored_accounts"] = accounts
            if held:
                row["held_at"], row["held_as"] = at or self._now(), held
            else:
                row["scored_at"] = at or self._now()
                row["held_at"] = row["held_as"] = None

    async def confirm_linkage(self, ident: tuple[str, str, str], *, at: datetime | None = None,
                              review_item_id: str | None = None) -> bool:
        """A reviewer confirmed the ring on `ident` (a linkage_ring item labelled scam).
        Kept once per identifier: True when this call recorded it, False when it was
        already on file."""
        if ident in self._mem.confirmed:
            return False
        self._mem.confirmed[ident] = {"confirmed_at": at or self._now(),
                                      "review_item_id": review_item_id}
        return True

    async def promote_linkage(self, profile_id: str, keys: list[tuple[str, str, str]], *,
                              why: str) -> int:
        """Count `profile_id`'s MENTIONED rows for `keys` as its own from now on
        (promoted = `why`). Returns how many rows changed."""
        changed = 0
        for ident in set(keys):
            row = self._mem.linkage.get((*ident, profile_id))
            if row is not None and row["role"] == "mentioned":
                row["role"], row["promoted"] = "own", why
                changed += 1
        return changed

    async def clear_linkage(self, profile_id: str, keys: list[tuple[str, str, str]], *,
                            at: datetime | None = None) -> int:
        """A reviewer took `profile_id` out of the rings on `keys`: those rows neither
        score nor link it again. Returns how many rows were marked."""
        marked = 0
        for ident in set(keys):
            row = self._mem.linkage.get((*ident, profile_id))
            if row is not None and row["cleared_at"] is None:
                row["cleared_at"] = at or self._now()
                marked += 1
        return marked

    async def sender_asked(self, conversation_key: str, profile_id: str, *,
                           since: datetime) -> bool:
        """Has `profile_id` asked to be paid (mapping.asks_for_money) in a message of
        this conversation since `since`? Answered from the stored records, through the
        interface every store implements."""
        for row in await self.conversation_events(conversation_key, SENDER_ASKED_SCAN) or []:
            record = row.get("record")
            if (isinstance(record, dict) and record.get("srcProfileId") == profile_id
                    and mapping.asks_for_money(record)
                    and (mapping.parse_ts(record.get("ts")) or since) >= since):
                return True
        return False

    async def history_purged(self, conversation_key: str) -> bool:
        """Has the retention purge deleted raw records of this conversation? Then the
        records on file are no longer the conversation, and it must not be re-folded
        from them (service._replay)."""
        return conversation_key in self._mem.purged_history

    async def insert_report(self, **row: Any) -> dict[str, Any]:
        """Store a report once. Returns the row on file plus `duplicate`.

        The same reportId again is a duplicate and changes nothing. A NEW report whose
        `scored` is true is stored unscored (`not_scored_reason` "already_counted") when
        a scored report by the same reporter about the same profile is already on file:
        one person counts once per account, however many times or sessions they report in.
        """
        existing = self._mem.reports.get(row["report_id"])
        if existing is not None:
            return {**existing, "duplicate": True}
        stored = {"review_item_id": None, "created_at": self._now(), **row}
        if stored["scored"] and any(
                r["scored"] and r["reporter_profile_id"] == row["reporter_profile_id"]
                and r["reported_profile_id"] == row["reported_profile_id"]
                for r in self._mem.reports.values()):
            stored.update(scored=False, not_scored_reason="already_counted")
        self._mem.reports[row["report_id"]] = stored
        return {**stored, "duplicate": False}

    async def set_report_item(self, report_id: str, item_id: str | None) -> None:
        if report_id in self._mem.reports:
            self._mem.reports[report_id]["review_item_id"] = item_id

    async def reports_of_item(self, item_id: str) -> list[dict[str, Any]]:
        return [dict(r) for r in self._mem.reports.values() if r["review_item_id"] == item_id]

    async def open_review_item(self, *, profile_id: str, conversation_key: str | None,
                               session_id: str | None, reason: str, risk_score: float,
                               evidence: dict[str, Any]) -> str | None:
        """Open a review item, or attach to the open one: there is at most one OPEN item
        per (profile, conversation key), and a later trigger is appended to its
        `triggers` instead of opening a second. Returns the item's id."""
        trigger = {"reason": reason, "at": self._now().isoformat()}
        for item in self._mem.items.values():
            if (item["status"] == "open" and item["profile_id"] == profile_id
                    and item["conversation_key"] == conversation_key):
                if len(item["triggers"]) < MAX_TRIGGERS:
                    item["triggers"].append(trigger)
                item["last_trigger_at"] = self._now()
                item["risk_score"] = risk_score
                item["evidence"] = {**item["evidence"], **evidence}
                return item["id"]
        item_id = str(uuid.uuid4())
        self._mem.items[item_id] = {
            "id": item_id, "profile_id": profile_id, "conversation_key": conversation_key,
            "session_id": session_id, "reason": reason, "risk_score": risk_score,
            "evidence": dict(evidence), "triggers": [trigger], "status": "open",
            "label": None, "reviewer": None, "note": None,
            "opened_at": self._now(), "closed_at": None, "last_trigger_at": None}
        await self.enqueue_review(profile_id=profile_id, session_id=session_id, reason=reason,
                                  risk_score=risk_score, evidence=evidence)
        return item_id

    async def has_review_item(self, profile_id: str, conversation_key: str | None) -> bool:
        """Is there an item for (profile, conversation key) on file, OPEN OR CLOSED? For
        a trigger that must not ask again once a human has answered."""
        return any(item["profile_id"] == profile_id
                   and item["conversation_key"] == conversation_key
                   for item in self._mem.items.values())

    async def get_review_item(self, item_id: str) -> dict[str, Any] | None:
        item = self._mem.items.get(_item_id(item_id) or "")
        return dict(item) if item else None

    async def list_review_items(self, *, status: str, limit: int,
                                offset: int = 0) -> list[dict[str, Any]]:
        """Open items highest STORED score first (oldest first among equals); closed
        items most recently closed first. `limit` items from `offset` on."""
        items = [dict(i) for i in self._mem.items.values() if i["status"] == status]
        if status == "open":
            items.sort(key=lambda i: (-float(i["risk_score"]), i["opened_at"]))
        else:
            items.sort(key=lambda i: i["closed_at"], reverse=True)
        return items[offset:offset + limit]

    async def close_review_item(self, item_id: str, *, label: str, reviewer: str,
                                note: str | None) -> dict[str, Any] | None:
        """Label and close an OPEN item; returns it. None when it is not open (or does not
        exist): closing is the one transition, and it happens once."""
        item = self._mem.items.get(_item_id(item_id) or "")
        if item is None or item["status"] != "open":
            return None
        item.update(status="closed", label=label, reviewer=reviewer, note=note,
                    closed_at=self._now())
        return dict(item)

    async def refresh_review_scores(self, profile_id: str, risk_score: float) -> None:
        """The account's score has just been written: its OPEN items carry it from now
        on, so the queue is ordered by the score a reviewer is shown, not by the one the
        item was opened at."""
        for item in self._mem.items.values():
            if item["status"] == "open" and item["profile_id"] == profile_id:
                item["risk_score"] = float(risk_score)

    async def expire_review_items(self, *, quiet_since: datetime) -> int:
        """Close every OPEN item that has taken no trigger since `quiet_since` (opened
        before it, and nothing attached to it after) as "unsure", by reviewer
        EXPIRED_REVIEWER. Returns how many. Closed, an item no longer holds its evidence
        back from the purge, and takes no new triggers (the next one opens a new item).

        Counted from the LAST trigger, not the opening: a victim's report attached on
        day 59 to an item opened on day 0 was closed unread the next day (finding
        RV3-RISK-09). An item that keeps taking triggers is a conversation that keeps
        producing evidence, and stays in front of a human."""
        closed = 0
        for item in self._mem.items.values():
            last = item.get("last_trigger_at") or item["opened_at"]
            if item["status"] == "open" and last < quiet_since:
                item.update(status="closed", label="unsure", reviewer=EXPIRED_REVIEWER,
                            note=EXPIRED_NOTE, closed_at=self._now())
                closed += 1
        return closed

    async def list_labels(self, *, since: datetime | None, limit: int) -> list[dict[str, Any]]:
        """Labelled items, oldest label first, for the evaluation export."""
        items = [dict(i) for i in self._mem.items.values()
                 if i["label"] and (since is None or i["closed_at"] >= since)]
        return sorted(items, key=lambda i: i["closed_at"])[:limit]

    def _open_items(self) -> set[str]:
        """The conversation keys of OPEN review items: what a purge keeps."""
        return {i["conversation_key"] for i in self._mem.items.values()
                if i["status"] == "open" and i["conversation_key"]}

    def _ring_pinned(self, key: tuple[str, str, str, str], row: dict[str, Any]) -> bool:
        """Does an OPEN item about the identifier keep this linkage row (purge)? Only a
        row a reviewer of the item can be shown: the item's own profile's, or one seen
        within LINKAGE_WINDOW of the item's last trigger (its opening when it had none),
        the ring that trigger was about."""
        conversation = mapping.linkage_conversation(*key[:3])
        for item in self._mem.items.values():
            if item["status"] != "open" or item["conversation_key"] != conversation:
                continue
            quiet = item.get("last_trigger_at") or item["opened_at"]
            if item["profile_id"] == key[3] or row["last_seen"] >= quiet - LINKAGE_WINDOW:
                return True
        return False

    async def purge(self, *, cutoff: datetime, batch: int = 5000) -> dict[str, int]:
        """Delete what is older than `cutoff`, except the evidence of an OPEN review item.

        Evidence of an item in conversation K is what the reviewer judges: the raw
        records of K, K's stage state and the reports attached to the item; for an item
        about an identifier (K is the hash's own conversation: a linkage_ring item, or
        one about the hash itself) the linkage rows of that hash the item can show: the
        item's own profile's, and those seen within LINKAGE_WINDOW of its last trigger
        (_ring_pinned). Every row of the hash used to be kept: burners that re-post an
        honest seller's id and add an account every few weeks keep their own items
        triggered, and kept her row - her profile id and when she used her id - long
        after she stopped, past RISK_RETENTION_DAYS (finding W4R-10). Nothing else of the
        account's is held back (contract W3 section 5). It used to be every record the
        account ever sent and every row of every identifier it shared, and since every
        report opens an item, one report - a retaliation report included - kept all of
        a victim's data for as long as nobody worked the queue. Items no longer wait for
        ever either: they expire (expire_review_items). A CLOSED item goes once it has
        been closed for longer than the cutoff, and its reports go after it. Returns
        rows deleted per table.

        A conversation that loses raw records is marked (history_purged): what is left
        on file is no longer the whole of it.

        This default purges the in-memory tables only; raw records and conversation state
        live in the subclass.
        """
        mem = self._mem
        keys = self._open_items()
        doomed = [key for key, row in mem.linkage.items()
                  if row["last_seen"] < cutoff and not self._ring_pinned(key, row)]
        for key in doomed:
            del mem.linkage[key]
        confirmations = [ident for ident, row in mem.confirmed.items()
                         if row["confirmed_at"] < cutoff
                         and mapping.linkage_conversation(*ident) not in keys]
        for ident in confirmations:
            del mem.confirmed[ident]
        idle = [key for key, row in mem.activity.items() if row["at"] < cutoff]
        for key in idle:
            del mem.activity[key]
        closed = [i["id"] for i in mem.items.values()
                  if i["status"] != "open" and i["closed_at"] < cutoff]
        for item_id in closed:
            del mem.items[item_id]
        stale = [rid for rid, r in mem.reports.items()
                 if r["created_at"] < cutoff and r["review_item_id"] not in mem.items]
        for rid in stale:
            del mem.reports[rid]
        return {"signalEvents": 0, "conversations": 0, "linkageKeys": len(doomed),
                "linkageConfirmations": len(confirmations),
                "reviewItems": len(closed), "reports": len(stale), "activity": len(idle)}

    async def ops_counts(self) -> dict[str, Any]:
        """What the status route cannot count in process: rows, not events.
        oldestOpenReviewItemAt is the earliest opening of an open item;
        oldestOpenReviewItemQuietSince the earliest last trigger (the opening for an item
        never triggered again), the clock expire_review_items reads."""
        items = [i for i in self._mem.items.values() if i["status"] == "open"]
        opened = [i["opened_at"] for i in items]
        quiet = [i.get("last_trigger_at") or i["opened_at"] for i in items]
        return {"openReviewItems": len(opened),
                "closedReviewItems": sum(1 for i in self._mem.items.values()
                                         if i["status"] != "open"),
                "oldestOpenReviewItemAt": min(opened) if opened else None,
                "oldestOpenReviewItemQuietSince": min(quiet) if quiet else None,
                "linkageKeys": len(self._mem.linkage), "reports": len(self._mem.reports)}

    async def profiles_above_none(self, limit: int) -> list[str]:
        """Profiles whose STORED tier is not "none", least recently updated first: the
        ones a decay sweep has to look at. The default knows no profiles."""
        return []


def _row_key(record: dict) -> tuple[str, list[Any]]:
    """WHERE clause + args that find a record's own row, by the key it was deduped on."""
    if record.get("recordId"):
        return "record_id=$1", [record["recordId"]]
    return ("session_id=$1 AND event_id=$2 AND record_id IS NULL",
            [record["sessionId"], record["eventId"]])


class PostgresRiskStore(RiskStore):
    @staticmethod
    def _db() -> Any:
        """The bound transaction connection when inside `transaction`, else the pool."""
        conn = _conn.get()
        return get_pool() if conn is None else conn

    @contextlib.asynccontextmanager
    async def _tx(self) -> AsyncIterator[Any]:
        """A connection inside a transaction: the bound one, else a new one of its own.
        For the few statements that are only correct together, wherever they are called."""
        conn = _conn.get()
        if conn is not None:
            yield conn
            return
        async with get_pool().acquire() as own, own.transaction():
            yield own

    async def lock(self, lock_key):
        conn = _conn.get()
        if conn is not None:   # outside a transaction an xact lock is released at once
            await conn.execute(_LOCK, lock_key)

    @contextlib.asynccontextmanager
    async def transaction(self, lock_key: str) -> AsyncIterator[None]:
        conn = _conn.get()
        if conn is not None:
            # Nested (the profile lock inside a conversation's transaction): stay on the
            # same connection and transaction, just take the further lock. Re-locking a key
            # this transaction already holds always succeeds, so a fold can never
            # self-deadlock.
            await conn.execute(_LOCK, lock_key)
            yield
            return
        async with get_pool().acquire() as conn, conn.transaction():
            await conn.execute(_LOCK, lock_key)
            token = _conn.set(conn)
            try:
                yield
            finally:
                _conn.reset(token)

    # conversation_risk.session_id holds the conversation key (006 documents the column).
    async def get_conversation_state(self, conversation_key):
        row = await self._db().fetchrow(
            "SELECT state FROM conversation_risk WHERE session_id=$1", conversation_key)
        return _jsonb(row["state"]) if row else None

    async def put_conversation_state(self, conversation_key, state):
        await self._db().execute(
            "INSERT INTO conversation_risk (session_id, state) VALUES ($1, $2::jsonb) "
            "ON CONFLICT (session_id) DO UPDATE SET state=EXCLUDED.state, updated_at=now()",
            conversation_key, json.dumps(state))

    _PROFILE_COLUMNS = "account_id, state, risk_score, risk_tier, repeated_across, risk_tags"

    @staticmethod
    def _profile(row) -> dict:
        out = dict(row)
        out["state"] = _jsonb(out["state"])
        out["repeated_across"] = _jsonb(out["repeated_across"])
        out["risk_tags"] = _jsonb(out.get("risk_tags"))
        return out

    async def get_profile(self, profile_id):
        row = await self._db().fetchrow(
            f"SELECT {self._PROFILE_COLUMNS} FROM profile_risk WHERE profile_id=$1", profile_id)
        return self._profile(row) if row else None

    async def standings(self, profile_ids):
        if not profile_ids:
            return {}
        rows = await self._db().fetch(
            f"SELECT profile_id, {self._PROFILE_COLUMNS} FROM profile_risk "
            "WHERE profile_id = ANY($1::text[])", list(dict.fromkeys(profile_ids)))
        return {r["profile_id"]: self._profile(r) for r in rows}

    async def put_profile(self, profile_id, **row):
        # risk_tags (010) is NULL when a caller does not pass it: "not known", which a
        # reader scores for itself, never "no tags".
        tags = row.get("risk_tags")
        await self._db().execute(
            "INSERT INTO profile_risk (profile_id, account_id, state, risk_score, risk_tier, "
            "repeated_across, risk_tags) VALUES ($1,$2,$3::jsonb,$4,$5,$6::jsonb,$7::jsonb) "
            "ON CONFLICT (profile_id) DO UPDATE SET "
            "account_id=COALESCE(EXCLUDED.account_id, profile_risk.account_id), "
            "state=EXCLUDED.state, risk_score=EXCLUDED.risk_score, risk_tier=EXCLUDED.risk_tier, "
            "repeated_across=EXCLUDED.repeated_across, risk_tags=EXCLUDED.risk_tags, "
            "updated_at=now()",
            profile_id, row.get("account_id"), json.dumps(row["state"]),
            row["risk_score"], row["risk_tier"], json.dumps(row.get("repeated_across", [])),
            None if tags is None else json.dumps(tags))

    async def insert_signal_event(self, record, *, conversation_key=None, counterparty=None,
                                  event_ts=None):
        # ON CONFLICT with no target: either dedupe key may be the one that fires (006) -
        # record_id for a record that carries one, (session_id, event_id) for one that does
        # not. Which key applies is decided by the indexes' own predicates, so a reused
        # client eventId under a NEW recordId is a new row, as the contract requires.
        # derived_tags starts as '[]', not NULL: NULL is reserved for rows written before
        # 006, whose tags were never recorded.
        # `kind` (007) is the record's own, as a column: the activity count and the purge
        # filter on it, and neither should parse JSON per row to do so.
        kind = record.get("kind")
        res = await self._db().execute(
            "INSERT INTO signal_event (session_id, event_id, sender_profile_id, "
            "receiver_profile_id, model_version, verdict, record, record_id, "
            "conversation_key, counterparty_profile_id, event_ts, derived_tags, kind) "
            "VALUES ($1,$2,$3,$4,$5,$6,$7::jsonb,$8,$9,$10,$11,'[]'::jsonb,$12) "
            "ON CONFLICT DO NOTHING",
            record["sessionId"], record["eventId"], record["srcProfileId"],
            record.get("dstProfileId"), record["modelVersion"], record["verdict"],
            json.dumps(record), record.get("recordId") or None,
            conversation_key or record["sessionId"], counterparty, event_ts,
            kind if isinstance(kind, str) and kind else "message")
        return res.endswith(" 1")   # "INSERT 0 1" inserted; "INSERT 0 0" duplicate

    async def latest_event_ts(self, conversation_key, *, max_ahead=None):
        # Rows from before 006 have no event_ts and max() skips them; they are older than
        # anything arriving now, so they cannot make a new record look late.
        if max_ahead is None:
            return await self._db().fetchval(
                "SELECT max(event_ts) FROM signal_event WHERE conversation_key=$1",
                conversation_key)
        # A record stamped later than it ARRIVED (created_at) by more than `max_ahead` was
        # stamped by a wrong clock. Left in, it is "the latest" until real time catches up
        # with it, and every record of the conversation until then reads as late.
        return await self._db().fetchval(
            "SELECT max(event_ts) FROM signal_event WHERE conversation_key=$1 "
            "AND event_ts <= created_at + $2::interval", conversation_key, max_ahead)

    async def count_conversation_events(self, conversation_key, limit):
        # Counted before a replay reads anything: past the cap the replay does not run,
        # and fetching `limit` whole records only to find that out was the expensive part.
        # The inner LIMIT stops the scan at the cap; no row's `record` is touched.
        return await self._db().fetchval(
            "SELECT count(*) FROM (SELECT 1 FROM signal_event WHERE conversation_key=$1 "
            "LIMIT $2) AS capped", conversation_key, limit)

    async def conversation_events(self, conversation_key, limit):
        # Arrival order; the caller re-sorts by the records' own ts. Read inside the ingest
        # transaction, so the record being ingested is in the result.
        rows = await self._db().fetch(
            "SELECT record, derived_tags FROM signal_event WHERE conversation_key=$1 "
            "ORDER BY created_at, id LIMIT $2", conversation_key, limit)
        return [{"record": _jsonb(r["record"]), "derived": _jsonb(r["derived_tags"])}
                for r in rows]

    async def derived_tags_of(self, record):
        where, args = _row_key(record)
        value = await self._db().fetchval(
            f"SELECT derived_tags FROM signal_event WHERE {where}", *args)
        derived = _jsonb(value)
        return derived if isinstance(derived, list) else []

    async def set_derived_tags(self, record, derived):
        where, args = _row_key(record)
        await self._db().execute(
            f"UPDATE signal_event SET derived_tags=${len(args) + 1}::jsonb WHERE {where}",
            *args, json.dumps(derived))

    async def insert_outcome(self, **row):
        await self._db().execute(
            "INSERT INTO outcome_event (profile_id, reporter_id, session_id, tag, evidence) "
            "VALUES ($1,$2,$3,$4,$5::jsonb)",
            row["profile_id"], row.get("reporter_id"), row.get("session_id"), row["tag"],
            json.dumps(row.get("evidence") or {}))

    # -- fraud layer wave 2 (migrations 007, 008) ------------------------------------

    # A chatty conversation would otherwise rewrite its activity row (and the index on
    # last_message_at) on every message. The row only has to say "wrote here within the
    # window", so it is moved forward when it is this stale, or when it learns who the
    # other person is. The 30-day count can be off by this much at its edge.
    _ACTIVITY_GRAIN = timedelta(hours=1)

    async def note_activity(self, *, profile_id, conversation_key, counterparty):
        # first_message_at (010) is its column default, set when the row is first
        # written and never moved by the update below.
        await self._db().execute(
            "INSERT INTO profile_activity AS a (profile_id, conversation_key, "
            "counterparty_profile_id, last_message_at) VALUES ($1,$2,$3,now()) "
            "ON CONFLICT (profile_id, conversation_key) DO UPDATE SET "
            "last_message_at = GREATEST(a.last_message_at, EXCLUDED.last_message_at), "
            "counterparty_profile_id = COALESCE(EXCLUDED.counterparty_profile_id, "
            "  a.counterparty_profile_id) "
            "WHERE a.last_message_at < EXCLUDED.last_message_at - $4::interval "
            "OR (EXCLUDED.counterparty_profile_id IS NOT NULL AND "
            "  a.counterparty_profile_id IS DISTINCT FROM EXCLUDED.counterparty_profile_id)",
            profile_id, conversation_key, counterparty, self._ACTIVITY_GRAIN)

    async def activity_of(self, profile_id, *, since):
        # One row per conversation the profile wrote in (profile_activity, kept by
        # note_activity for messages only: a mode change, a report ABOUT the profile or
        # the agent's output filed under it is not the profile being busy). Counted from
        # signal_event this was two DISTINCT sorts over every message of the window, on
        # every ingest and every tier read, and the busiest senders paid the most.
        row = await self._db().fetchrow(
            "SELECT count(*) AS conversations, "
            "count(DISTINCT counterparty_profile_id) AS counterparties "
            "FROM profile_activity WHERE profile_id=$1 AND last_message_at >= $2",
            profile_id, since)
        return {"conversations30d": row["conversations"],
                "counterparties30d": row["counterparties"]}

    # How many of a profile's conversations with other people service_history reads to
    # count distinct people, per `cap` asked for. A pair conversation has exactly one
    # counterparty, so the rows read are distinct people unless the records came without
    # a conversationKey (keyed by session, one person over several sessions).
    _HISTORY_SCAN_PER_CAP = 4

    async def service_history(self, profile_ids, *, exclude_profiles=(),
                              exclude_conversation=None, counterparties_before=None, cap=8):
        if not profile_ids:
            return {}
        # Per profile two bounded index reads (idx_profile_activity_human_first): the
        # first row in first-sighting order that passes the exclusions, and at most
        # cap * _HISTORY_SCAN_PER_CAP rows to count people in, however busy it is. With
        # $5, each row read asks one more probe of the same index: did its counterparty
        # write anywhere before $5 (the first such row is enough).
        qualifies = ("a.profile_id = p.id AND a.counterparty_profile_id IS NOT NULL "
                     "AND NOT (a.counterparty_profile_id = ANY($2::text[])) "
                     "AND a.conversation_key IS DISTINCT FROM $3 "
                     "AND ($5::timestamptz IS NULL OR EXISTS (SELECT 1 FROM "
                     "  profile_activity w WHERE w.profile_id = a.counterparty_profile_id "
                     "  AND w.first_message_at < $5::timestamptz))")
        rows = await self._db().fetch(
            "SELECT p.id, "
            f"(SELECT a.first_message_at FROM profile_activity a WHERE {qualifies} "
            "  ORDER BY a.first_message_at LIMIT 1) AS first_seen_at, "
            "(SELECT count(DISTINCT c.counterparty_profile_id) FROM (SELECT "
            f"  a.counterparty_profile_id FROM profile_activity a WHERE {qualifies} "
            "  LIMIT $4) c) AS conversations "
            "FROM unnest($1::text[]) AS p(id)",
            list(dict.fromkeys(profile_ids)), list(dict.fromkeys(exclude_profiles)),
            exclude_conversation, cap * self._HISTORY_SCAN_PER_CAP, counterparties_before)
        return {r["id"]: {"firstSeenAt": r["first_seen_at"],
                          "conversations": min(r["conversations"], cap)} for r in rows}

    async def reporter_record(self, profile_id):
        row = await self._db().fetchrow(
            "SELECT count(*) FILTER (WHERE q.label IN ('scam', 'benign')) AS labelled, "
            "count(*) FILTER (WHERE q.label = 'benign') AS benign "
            "FROM user_report r JOIN review_queue q ON q.id = r.review_item_id "
            "WHERE r.reporter_profile_id = $1 AND q.decided_by IS DISTINCT FROM $2",
            profile_id, EXPIRED_REVIEWER)
        return {"labelled": row["labelled"], "benign": row["benign"]}

    async def own_tag_in(self, conversation_key, profile_id, *, ignore=()):
        # derived_tags is the list each record's ingest folded: [{tag, profileId, ...}].
        # Lax jsonpath: a row from before 006 (derived_tags NULL) matches nothing.
        skip = "".join(f' && @.tag != "{name}"' for name in ignore)
        return bool(await self._db().fetchval(
            "SELECT EXISTS (SELECT 1 FROM (SELECT derived_tags FROM signal_event "
            "  WHERE conversation_key = $1 ORDER BY created_at DESC LIMIT $4) recent "
            "WHERE jsonb_path_exists(recent.derived_tags, $3::jsonpath, "
            "  jsonb_build_object('p', $2::text), true))",
            conversation_key, profile_id, f"$[*] ? (@.profileId == $p{skip})",
            SENDER_ASKED_SCAN))

    # The peers a row has after this sighting: the new one appended unless it is NULL,
    # already there, or the row is full.
    _PEERS = ("CASE WHEN $7::text IS NULL OR $7::text = ANY(linkage_key.peers) "
              "OR cardinality(linkage_key.peers) >= $10 THEN linkage_key.peers "
              "ELSE array_append(linkage_key.peers, $7::text) END")

    async def observe_linkage(self, *, salt_version, hash_kind, hash, profile_id, role, at,
                              peer=None, promote_at=None, promoted=None):
        # One statement: two messages of one sender naming the same identifier to two
        # people at once must both land in `peers`, and exactly one of them finds the
        # row at the promotion threshold.
        first = ("CASE WHEN $7::text IS NULL THEN '{}'::text[] ELSE ARRAY[$7::text] END")
        repeated = f"($8::int IS NOT NULL AND cardinality({self._PEERS}) >= $8)"
        return await self._db().fetchval(
            "INSERT INTO linkage_key (salt_version, hash_kind, hash, profile_id, role, "
            "first_seen, last_seen, peers, promoted) VALUES ($1,$2,$3,$4, "
            f"CASE WHEN $5 = 'own' OR ($8::int IS NOT NULL AND cardinality({first}) >= $8) "
            "THEN 'own' ELSE 'mentioned' END, $6, $6, "
            f"{first}, CASE WHEN $5 = 'own' THEN $9::text "
            f"WHEN $8::int IS NOT NULL AND cardinality({first}) >= $8 THEN 'repeated' END) "
            "ON CONFLICT (salt_version, hash_kind, hash, profile_id) DO UPDATE SET "
            f"role = CASE WHEN linkage_key.role = 'own' OR $5 = 'own' OR {repeated} "
            "THEN 'own' ELSE 'mentioned' END, "
            "promoted = CASE WHEN $5 = 'own' AND $9::text IS NULL THEN NULL "
            "WHEN linkage_key.role = 'own' THEN linkage_key.promoted "
            f"WHEN $5 = 'own' THEN $9::text WHEN {repeated} THEN 'repeated' END, "
            f"peers = {self._PEERS}, "
            "first_seen = LEAST(linkage_key.first_seen, EXCLUDED.first_seen), "
            "last_seen = GREATEST(linkage_key.last_seen, EXCLUDED.last_seen) "
            "RETURNING role",
            salt_version, hash_kind, hash, profile_id, role, at, peer, promote_at, promoted,
            MAX_LINKAGE_PEERS)

    # Written into the statement, not passed: the planner only uses the partial index
    # idx_linkage_key_profile_ring (009) when it can see the same list in the query.
    _RING_KINDS = ", ".join(f"'{kind}'" for kind in mapping.LINKAGE_RING_KINDS)

    async def linkage_of(self, profile_id, *, since, cap, limit=256):
        # Both halves are bounded index reads. `mine`: this profile's most recent rows of
        # the ring kinds (idx_linkage_key_profile_ring). `ring`: the `cap` most recent
        # owners of each of those hashes (idx_linkage_key_owners), counted; one row per
        # profile per key (the primary key), so count(*) is distinct accounts. A hash
        # the whole platform shares, or one that thousands only asked about, costs `cap`
        # entries.
        rows = await self._db().fetch(
            "SELECT mine.salt_version, mine.hash_kind, mine.hash, mine.role, mine.promoted, "
            "mine.peers, mine.first_seen, mine.last_seen, mine.scored_accounts, "
            "mine.scored_at, mine.cleared_at, mine.held_at, mine.held_as, "
            "c.confirmed_at, COALESCE(ring.accounts, 0) AS accounts, "
            "ring.earliest_other, ring.newest_joined "
            "FROM (SELECT * FROM linkage_key WHERE profile_id = $1 AND last_seen >= $2 "
            f"      AND hash_kind IN ({self._RING_KINDS}) "
            "      ORDER BY last_seen DESC LIMIT $4) mine "
            "LEFT JOIN LATERAL (SELECT count(*) AS accounts, "
            "  min(m.first_seen) FILTER (WHERE m.profile_id <> mine.profile_id) "
            "    AS earliest_other, max(m.first_seen) AS newest_joined "
            "  FROM (SELECT o.profile_id, o.first_seen FROM linkage_key o "
            "        WHERE o.salt_version = mine.salt_version AND o.hash_kind = mine.hash_kind "
            "        AND o.hash = mine.hash AND o.role = 'own' AND o.last_seen >= $2 "
            "        ORDER BY o.last_seen DESC LIMIT $3) m) ring "
            "  ON mine.role = 'own' AND mine.cleared_at IS NULL "
            # One primary-key probe per row read: is the ring on it confirmed (011)?
            "LEFT JOIN linkage_confirmed c ON c.salt_version = mine.salt_version "
            "  AND c.hash_kind = mine.hash_kind AND c.hash = mine.hash "
            "ORDER BY mine.last_seen DESC", profile_id, since, cap, limit)
        return [{"saltVersion": r["salt_version"], "hashKind": r["hash_kind"],
                 "hash": r["hash"], "role": r["role"], "promoted": r["promoted"],
                 "peers": list(r["peers"] or []), "firstSeen": r["first_seen"],
                 "lastSeen": r["last_seen"], "scoredAccounts": r["scored_accounts"],
                 "scoredAt": r["scored_at"], "clearedAt": r["cleared_at"],
                 "heldAt": r["held_at"], "heldAs": r["held_as"],
                 "confirmedAt": r["confirmed_at"],
                 "accounts": r["accounts"], "earliestOther": r["earliest_other"],
                 "newestJoined": r["newest_joined"]}
                for r in rows]

    async def linked_profiles(self, profile_id, keys, *, since, cap):
        if not keys:
            return 0
        return await self._db().fetchval(
            "SELECT count(DISTINCT m.profile_id) "
            "FROM unnest($2::text[], $3::text[], $4::text[]) AS k(version, kind, hash) "
            "CROSS JOIN LATERAL (SELECT o.profile_id FROM linkage_key o "
            "  WHERE o.salt_version = k.version AND o.hash_kind = k.kind AND o.hash = k.hash "
            "  AND o.profile_id <> $1 AND o.role = 'own' AND o.last_seen >= $5 "
            "  ORDER BY o.last_seen DESC LIMIT $6) m",
            profile_id, [k[0] for k in keys], [k[1] for k in keys], [k[2] for k in keys],
            since, cap)

    async def suspect_mates(self, profile_id, keys, *, since, cap, tiers, ignore, min_weight):
        if not keys:
            return {}
        # Each key's `cap` most recent owners (idx_linkage_key_owners), joined to their
        # stored standing by primary key: _suspect in SQL.
        rows = await self._db().fetch(
            "SELECT k.version, k.kind, k.hash, count(*) AS n "
            "FROM unnest($2::text[], $3::text[], $4::text[]) AS k(version, kind, hash) "
            "CROSS JOIN LATERAL (SELECT o.profile_id, o.cleared_at FROM linkage_key o "
            "  WHERE o.salt_version = k.version AND o.hash_kind = k.kind AND o.hash = k.hash "
            "  AND o.role = 'own' AND o.last_seen >= $5 ORDER BY o.last_seen DESC LIMIT $6) m "
            "JOIN profile_risk p ON p.profile_id = m.profile_id "
            "WHERE m.profile_id <> $1 AND m.cleared_at IS NULL "
            "AND p.risk_tier = ANY($7::text[]) AND (p.risk_tags IS NULL OR ("
            "  jsonb_typeof(p.risk_tags) = 'object' AND EXISTS (SELECT 1 FROM "
            "  jsonb_each(p.risk_tags) t WHERE NOT (t.key = ANY($8::text[])) "
            "  AND jsonb_typeof(t.value) = 'number' AND (t.value)::text::numeric > $9))) "
            "GROUP BY k.version, k.kind, k.hash",
            profile_id, *self._columns(list(dict.fromkeys(keys))), since, cap, list(tiers),
            list(ignore), min_weight)
        return {(r["version"], r["kind"], r["hash"]): r["n"] for r in rows}

    async def ring_labelled_scam(self, profile_id, conversation_key):
        # idx_review_queue_profile_conversation (009).
        return bool(await self._db().fetchval(
            "SELECT EXISTS (SELECT 1 FROM review_queue WHERE profile_id = $1 "
            "AND conversation_key = $2 AND label = 'scam')", profile_id, conversation_key))

    async def ring_members(self, ident, *, since, cap):
        rows = await self._db().fetch(
            "SELECT o.profile_id, o.first_seen, o.scored_at, o.held_at, o.cleared_at "
            "FROM linkage_key o "
            "WHERE o.salt_version = $1 AND o.hash_kind = $2 AND o.hash = $3 "
            "AND o.role = 'own' AND o.last_seen >= $4 ORDER BY o.last_seen DESC LIMIT $5",
            *ident, since, cap)
        return [{"profileId": r["profile_id"], "firstSeen": r["first_seen"],
                 "scoredAt": r["scored_at"], "heldAt": r["held_at"],
                 "clearedAt": r["cleared_at"]} for r in rows]

    async def mark_linkage_scored(self, *, salt_version, hash_kind, hash, profile_id, accounts,
                                  at=None, held=None):
        await self._db().execute(
            "UPDATE linkage_key SET scored_accounts = $5, "
            "scored_at = CASE WHEN $7::text IS NULL THEN $6::timestamptz ELSE scored_at END, "
            "held_at = CASE WHEN $7::text IS NULL THEN NULL ELSE $6::timestamptz END, "
            "held_as = $7::text "
            "WHERE salt_version = $1 AND hash_kind = $2 AND hash = $3 AND profile_id = $4",
            salt_version, hash_kind, hash, profile_id, accounts, at or self._now(), held or None)

    async def confirm_linkage(self, ident, *, at=None, review_item_id=None):
        return bool(await self._db().fetchval(
            "INSERT INTO linkage_confirmed (salt_version, hash_kind, hash, confirmed_at, "
            "review_item_id) VALUES ($1, $2, $3, $4, $5::uuid) "
            "ON CONFLICT DO NOTHING RETURNING true",
            *ident, at or self._now(), _item_id(review_item_id)))

    _KEYS = ("FROM unnest($2::text[], $3::text[], $4::text[]) AS k(version, kind, hash) "
             "WHERE l.profile_id = $1 AND l.salt_version = k.version "
             "AND l.hash_kind = k.kind AND l.hash = k.hash")

    @staticmethod
    def _columns(keys):
        return [k[0] for k in keys], [k[1] for k in keys], [k[2] for k in keys]

    async def promote_linkage(self, profile_id, keys, *, why):
        if not keys:
            return 0
        res = await self._db().execute(
            f"UPDATE linkage_key l SET role = 'own', promoted = $5 {self._KEYS} "
            "AND l.role = 'mentioned'", profile_id, *self._columns(keys), why)
        return int(res.rsplit(" ", 1)[-1])

    async def clear_linkage(self, profile_id, keys, *, at=None):
        if not keys:
            return 0
        res = await self._db().execute(
            f"UPDATE linkage_key l SET cleared_at = $5 {self._KEYS} "
            "AND l.cleared_at IS NULL", profile_id, *self._columns(keys), at or self._now())
        return int(res.rsplit(" ", 1)[-1])

    # mapping.asks_for_money, as a jsonpath over the stored record. Lax mode: a record
    # whose signals are not a list, or a confidence that is not a number, matches nothing
    # and raises nothing.
    _ASKED = "$.signals[*] ? (({}) && @.confidence >= {})".format(
        " || ".join(f'@.name == "{name}"' for name in mapping.LINKAGE_ASK_SIGNALS),
        mapping.LINKAGE_ASK_MIN_CONFIDENCE)

    async def sender_asked(self, conversation_key, profile_id, *, since):
        # The most recent SENDER_ASKED_SCAN of the sender's messages in the conversation,
        # by arrival: bounded, and only asked for a message that mentions an identifier.
        return bool(await self._db().fetchval(
            "SELECT EXISTS (SELECT 1 FROM (SELECT record FROM signal_event "
            "  WHERE conversation_key = $1 AND sender_profile_id = $2 AND created_at >= $3 "
            "  AND COALESCE(kind, 'message') = 'message' "
            "  ORDER BY created_at DESC LIMIT $5) recent "
            "WHERE jsonb_path_exists(recent.record, $4::jsonpath, '{}'::jsonb, true))",
            conversation_key, profile_id, since, self._ASKED, SENDER_ASKED_SCAN))

    async def history_purged(self, conversation_key):
        return bool(await self._db().fetchval(
            "SELECT history_purged_at IS NOT NULL FROM conversation_risk WHERE session_id=$1",
            conversation_key))

    _REPORT_COLUMNS = ("report_id, reporter_profile_id, reported_profile_id, conversation_key, "
                       "session_id, reason, note, scored, not_scored_reason, review_item_id, "
                       "reported_at, created_at, reporter_weight")

    @staticmethod
    def _report(row) -> dict:
        out = dict(row)
        out["review_item_id"] = str(out["review_item_id"]) if out["review_item_id"] else None
        if out.get("reporter_weight") is not None:
            out["reporter_weight"] = float(out["reporter_weight"])
        return out

    async def insert_report(self, **row):
        insert = (
            "INSERT INTO user_report (report_id, reporter_profile_id, reported_profile_id, "
            "conversation_key, session_id, reason, note, scored, not_scored_reason, "
            f"reported_at, reporter_weight) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11) "
            f"ON CONFLICT DO NOTHING RETURNING {self._REPORT_COLUMNS}")
        args = [row["report_id"], row["reporter_profile_id"], row["reported_profile_id"],
                row["conversation_key"], row.get("session_id"), row["reason"], row.get("note"),
                row["scored"], row.get("not_scored_reason"), row["reported_at"],
                row.get("reporter_weight")]
        async with self._tx() as conn:
            stored = await conn.fetchrow(insert, *args)
            if stored is not None:
                return {**self._report(stored), "duplicate": False}
            # Nothing inserted: either this reportId is on file (a redelivery), or the
            # one-scored-report-per-(reporter, reported) index refused it. ON CONFLICT
            # waits for a concurrent insert to commit, so both answers are settled here.
            existing = await conn.fetchrow(
                f"SELECT {self._REPORT_COLUMNS} FROM user_report WHERE report_id = $1",
                row["report_id"])
            if existing is not None:
                return {**self._report(existing), "duplicate": True}
            args[7], args[8] = False, "already_counted"
            stored = await conn.fetchrow(insert, *args)
            if stored is None:    # the same reportId landed in between: it is a duplicate
                stored = await conn.fetchrow(
                    f"SELECT {self._REPORT_COLUMNS} FROM user_report WHERE report_id = $1",
                    row["report_id"])
                return {**self._report(stored), "duplicate": True}
            return {**self._report(stored), "duplicate": False}

    async def set_report_item(self, report_id, item_id):
        await self._db().execute(
            "UPDATE user_report SET review_item_id = $2::uuid WHERE report_id = $1",
            report_id, _item_id(item_id))

    async def reports_of_item(self, item_id):
        rows = await self._db().fetch(
            f"SELECT {self._REPORT_COLUMNS} FROM user_report WHERE review_item_id = $1::uuid "
            "ORDER BY created_at, report_id", _item_id(item_id))
        return [self._report(r) for r in rows]

    _ITEM_COLUMNS = ("id, profile_id, conversation_key, session_id, reason, risk_score, "
                     "evidence, triggers, status, label, decided_by, label_note, created_at, "
                     "decided_at")

    @staticmethod
    def _item(row) -> dict:
        # DECIDED and the pre-wave-2 EXPIRED are both "closed": neither is waiting for anyone.
        return {
            "id": str(row["id"]), "profile_id": row["profile_id"],
            "conversation_key": row["conversation_key"], "session_id": row["session_id"],
            "reason": row["reason"], "risk_score": float(row["risk_score"]),
            "evidence": _jsonb(row["evidence"]) or {}, "triggers": _jsonb(row["triggers"]) or [],
            "status": "open" if row["status"] == "OPEN" else "closed",
            "label": row["label"], "reviewer": row["decided_by"], "note": row["label_note"],
            "opened_at": row["created_at"], "closed_at": row["decided_at"]}

    async def enqueue_review(self, **row):
        # The pre-wave-2 name for the same thing, kept for callers written against it.
        await self.open_review_item(
            profile_id=row["profile_id"], conversation_key=row.get("conversation_key"),
            session_id=row.get("session_id"), reason=row["reason"],
            risk_score=row["risk_score"], evidence=row.get("evidence") or {})

    async def open_review_item(self, *, profile_id, conversation_key, session_id, reason,
                               risk_score, evidence):
        trigger = json.dumps([{"reason": reason, "at": self._now().isoformat()}])
        async with self._tx() as conn:
            await conn.execute(_PURGE_SHARED)
            # ON CONFLICT against uq_review_queue_open_conversation (008): the open item
            # for this profile and conversation takes the trigger instead of a second row.
            # Without it a persistently high-risk account raised UniqueViolation on its
            # next trigger and rolled the whole ingest back.
            item_id = await conn.fetchval(
                "INSERT INTO review_queue (profile_id, session_id, conversation_key, reason, "
                "risk_score, evidence, triggers) VALUES ($1,$2,$3,$4,$5,$6::jsonb,$7::jsonb) "
                "ON CONFLICT (profile_id, (COALESCE(conversation_key, ''))) "
                "WHERE status = 'OPEN' DO UPDATE SET "
                "triggers = CASE WHEN jsonb_array_length(review_queue.triggers) < $8 "
                "THEN review_queue.triggers || EXCLUDED.triggers ELSE review_queue.triggers END, "
                "last_trigger_at = now(), risk_score = EXCLUDED.risk_score, "
                "evidence = review_queue.evidence || EXCLUDED.evidence "
                "RETURNING id",
                profile_id, session_id, conversation_key, reason, risk_score,
                json.dumps(evidence or {}), trigger, MAX_TRIGGERS)
        return str(item_id)

    async def has_review_item(self, profile_id, conversation_key):
        return bool(await self._db().fetchval(
            "SELECT EXISTS (SELECT 1 FROM review_queue WHERE profile_id = $1 "
            "AND conversation_key IS NOT DISTINCT FROM $2)", profile_id, conversation_key))

    async def get_review_item(self, item_id):
        row = await self._db().fetchrow(
            f"SELECT {self._ITEM_COLUMNS} FROM review_queue WHERE id = $1::uuid",
            _item_id(item_id))
        return self._item(row) if row else None

    async def list_review_items(self, *, status, limit, offset=0):
        if status == "open":
            where, order = "status = 'OPEN'", "risk_score DESC, created_at, id"
        else:
            where, order = "status <> 'OPEN'", "decided_at DESC NULLS LAST, id"
        rows = await self._db().fetch(
            f"SELECT {self._ITEM_COLUMNS} FROM review_queue WHERE {where} "
            f"ORDER BY {order} LIMIT $1 OFFSET $2", limit, offset)
        return [self._item(r) for r in rows]

    async def close_review_item(self, item_id, *, label, reviewer, note):
        # One statement: of two reviewers labelling the same item at once, exactly one
        # finds it OPEN.
        row = await self._db().fetchrow(
            "UPDATE review_queue SET status = 'DECIDED', label = $2, decided_by = $3, "
            "label_note = $4, decided_at = now() WHERE id = $1::uuid AND status = 'OPEN' "
            f"RETURNING {self._ITEM_COLUMNS}", _item_id(item_id), label, reviewer, note)
        return self._item(row) if row else None

    async def refresh_review_scores(self, profile_id, risk_score):
        # SKIP LOCKED: called under the profile's lock, and an item row some other
        # ingest is opening or attaching to right now is being given a score by that
        # ingest. Waiting for it here could close a cycle with a transaction that holds
        # the row and waits for this profile's lock.
        await self._db().execute(
            "UPDATE review_queue SET risk_score = $2 WHERE id IN (SELECT id FROM review_queue "
            "  WHERE profile_id = $1 AND status = 'OPEN' AND risk_score IS DISTINCT FROM $2 "
            "  FOR UPDATE SKIP LOCKED)", profile_id, float(risk_score))

    async def expire_review_items(self, *, quiet_since):
        # COALESCE(last_trigger_at, created_at): idx_review_queue_open_last_trigger (010).
        res = await self._db().execute(
            "UPDATE review_queue SET status = 'EXPIRED', label = 'unsure', decided_by = $2, "
            "label_note = $3, decided_at = now() WHERE status = 'OPEN' "
            "AND COALESCE(last_trigger_at, created_at) < $1",
            quiet_since, EXPIRED_REVIEWER, EXPIRED_NOTE)
        return int(res.rsplit(" ", 1)[-1])

    async def list_labels(self, *, since, limit):
        rows = await self._db().fetch(
            f"SELECT {self._ITEM_COLUMNS} FROM review_queue WHERE label IS NOT NULL "
            "AND ($1::timestamptz IS NULL OR decided_at >= $1) "
            "ORDER BY decided_at, id LIMIT $2", since, limit)
        return [self._item(r) for r in rows]

    # Each statement deletes at most $2 rows older than $1 and never one an OPEN review
    # item needs (RiskStore.purge says what that is), and answers how many it deleted.
    # Rows are picked with SKIP LOCKED: a row some ingest is writing right now is simply
    # left for the next run, so a purge never waits on an ingest that may itself be
    # waiting for the purge's lock.
    _OPEN = "SELECT 1 FROM review_queue q WHERE q.status = 'OPEN'"
    _PURGE = (
        # Raw records. The conversation each picked record belongs to is marked first
        # (history_purged_at), and a record is only deleted when its conversation was
        # marked or has no state row: a conversation whose state row an ingest holds
        # right now is skipped whole, never truncated without the mark.
        ("signalEvents", (
         "WITH picked AS (SELECT e.id, e.conversation_key FROM signal_event e "
         f"  WHERE e.created_at < $1 AND NOT EXISTS ({_OPEN} AND q.conversation_key = "
         "  e.conversation_key) "
         "  LIMIT $2 FOR UPDATE OF e SKIP LOCKED), "
         "states AS (SELECT c.session_id FROM conversation_risk c "
         "  WHERE c.session_id IN (SELECT conversation_key FROM picked) "
         "  FOR UPDATE OF c SKIP LOCKED), "
         "marked AS (UPDATE conversation_risk c "
         "  SET history_purged_at = COALESCE(c.history_purged_at, now()) "
         "  FROM states s WHERE c.session_id = s.session_id RETURNING c.session_id), "
         "doomed AS (DELETE FROM signal_event e USING picked p WHERE e.id = p.id "
         "  AND (p.conversation_key IN (SELECT session_id FROM marked) OR NOT EXISTS ("
         "    SELECT 1 FROM conversation_risk c WHERE c.session_id = p.conversation_key)) "
         "  RETURNING 1) "
         "SELECT count(*) FROM doomed")),
        ("conversations", (
         "WITH doomed AS (DELETE FROM conversation_risk WHERE session_id IN ("
         "  SELECT c.session_id FROM conversation_risk c WHERE c.updated_at < $1 "
         f"  AND NOT EXISTS ({_OPEN} AND q.conversation_key = c.session_id) "
         "  LIMIT $2 FOR UPDATE OF c SKIP LOCKED) RETURNING 1) "
         "SELECT count(*) FROM doomed")),
        ("linkageKeys", (
         "WITH doomed AS (DELETE FROM linkage_key "
         "  WHERE (salt_version, hash_kind, hash, profile_id) IN ("
         "  SELECT l.salt_version, l.hash_kind, l.hash, l.profile_id FROM linkage_key l "
         f"  WHERE l.last_seen < $1 AND NOT EXISTS ({_OPEN} AND q.conversation_key = "
         "    $3 || l.salt_version || ':' || l.hash_kind || ':' || l.hash "
         # Only the rows the item can show (RiskStore._ring_pinned).
         "    AND (q.profile_id = l.profile_id "
         "      OR l.last_seen >= COALESCE(q.last_trigger_at, q.created_at) - $4::interval)) "
         "  LIMIT $2 FOR UPDATE OF l SKIP LOCKED) RETURNING 1) "
         "SELECT count(*) FROM doomed")),
        ("linkageConfirmations", (
         "WITH doomed AS (DELETE FROM linkage_confirmed "
         "  WHERE (salt_version, hash_kind, hash) IN ("
         "  SELECT c.salt_version, c.hash_kind, c.hash FROM linkage_confirmed c "
         f"  WHERE c.confirmed_at < $1 AND NOT EXISTS ({_OPEN} AND q.conversation_key = "
         "    $3 || c.salt_version || ':' || c.hash_kind || ':' || c.hash) "
         "  LIMIT $2 FOR UPDATE OF c SKIP LOCKED) RETURNING 1) "
         "SELECT count(*) FROM doomed")),
        ("reviewItems", (
         "WITH doomed AS (DELETE FROM review_queue WHERE id IN (SELECT id FROM review_queue "
         "  WHERE status <> 'OPEN' AND COALESCE(decided_at, created_at) < $1 "
         "  LIMIT $2 FOR UPDATE SKIP LOCKED) RETURNING 1) "
         "SELECT count(*) FROM doomed")),
        ("reports", (
         "WITH doomed AS (DELETE FROM user_report WHERE report_id IN ("
         "  SELECT r.report_id FROM user_report r "
         "  WHERE r.created_at < $1 AND NOT EXISTS (SELECT 1 FROM review_queue q "
         "    WHERE q.id = r.review_item_id) "
         "  LIMIT $2 FOR UPDATE OF r SKIP LOCKED) RETURNING 1) "
         "SELECT count(*) FROM doomed")),
        # Not evidence of anything: a count of where a profile was busy, 30 days deep.
        ("activity", (
         "WITH doomed AS (DELETE FROM profile_activity "
         "  WHERE (profile_id, conversation_key) IN ("
         "  SELECT a.profile_id, a.conversation_key FROM profile_activity a "
         "  WHERE a.last_message_at < $1 LIMIT $2 FOR UPDATE OF a SKIP LOCKED) RETURNING 1) "
         "SELECT count(*) FROM doomed")),
    )

    async def purge(self, *, cutoff, batch=5000):
        counts = {name: 0 for name, _ in self._PURGE}
        for name, statement in self._PURGE:
            # Only the linkage statements name $3 (the prefix of a hash's own
            # conversation key), and only linkageKeys $4 (the ring window); a parameter a
            # statement does not use cannot be passed.
            args = ((cutoff, batch, mapping.LINKAGE_CONVERSATION_PREFIX)
                    if name in ("linkageKeys", "linkageConfirmations") else (cutoff, batch))
            if name == "linkageKeys":
                args = (*args, LINKAGE_WINDOW)
            # One short transaction per batch: the exclusive lock stops review items being
            # opened while a batch decides what is unprotected, and is held for one batch,
            # not for the whole purge.
            while True:
                async with get_pool().acquire() as conn, conn.transaction():
                    await conn.execute(_PURGE_EXCLUSIVE)
                    picked = await conn.fetchval(statement, *args)
                counts[name] += picked
                if picked < batch:
                    break
        return counts

    async def ops_counts(self):
        db = self._db()
        tiers = await db.fetch("SELECT risk_tier, count(*) AS n FROM profile_risk GROUP BY risk_tier")
        queue = await db.fetchrow(
            "SELECT count(*) FILTER (WHERE status = 'OPEN') AS open, "
            "count(*) FILTER (WHERE status <> 'OPEN') AS closed, "
            "min(created_at) FILTER (WHERE status = 'OPEN') AS oldest, "
            # The expiry's clock, as expire_review_items reads it.
            "min(COALESCE(last_trigger_at, created_at)) FILTER (WHERE status = 'OPEN') "
            "AS quiet FROM review_queue")
        return {"tierDistribution": {r["risk_tier"]: r["n"] for r in tiers},
                "openReviewItems": queue["open"], "closedReviewItems": queue["closed"],
                "oldestOpenReviewItemAt": queue["oldest"],
                "oldestOpenReviewItemQuietSince": queue["quiet"],
                "linkageKeys": await db.fetchval("SELECT count(*) FROM linkage_key"),
                "reports": await db.fetchval("SELECT count(*) FROM user_report")}

    async def profiles_above_none(self, limit):
        rows = await self._db().fetch(
            "SELECT profile_id FROM profile_risk WHERE risk_tier <> 'none' "
            "ORDER BY updated_at LIMIT $1", limit)
        return [r["profile_id"] for r in rows]
