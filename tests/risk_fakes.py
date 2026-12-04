"""An in-memory RiskStore for the risk tests, and record builders in the contract's shape.

The fake mirrors what the Postgres store promises (migrations/006): a record with a
recordId is unique on it alone, one without is unique on (sessionId, eventId), and every
row remembers its conversation key, its ts and the tags its ingest derived. Tests that are
about the SQL itself use the real store against Postgres instead.
"""
import hashlib
from datetime import UTC, datetime, timedelta

from app.risk import store

AGENT = "agent.dpa.dost"

# Noon UTC two days ago. Relative to the real clock on purpose: the engine decays and
# windows against "now" (velocity half-life 7 days, the repeat rule looks back 7 days), so
# a fixed calendar date turns every assertion about a window into a time bomb. Noon, so
# that `minute` offsets never cross a UTC day (some tags count once per day), and two days
# back, so that `day=1` is still in the past.
BASE = (datetime.now(UTC) - timedelta(days=2)).replace(hour=12, minute=0, second=0, microsecond=0)


def stamp(minute, day=0):
    """ISO ts `minute` minutes past BASE on day `day` (0 or 1), in the gate's Z form."""
    when = BASE + timedelta(days=day, minutes=minute)
    return when.isoformat(timespec="milliseconds").replace("+00:00", "Z")


class FakeStore(store.RiskStore):
    def __init__(self):
        self.conv, self.prof, self.outcomes, self.queue = {}, {}, [], []
        self.rows = []

    @property
    def events(self):
        return [row["record"] for row in self.rows]

    def _find(self, record):
        record_id = record.get("recordId")
        for row in self.rows:
            other = row["record"]
            if record_id:
                if other.get("recordId") == record_id:
                    return row
            elif not other.get("recordId") and all(
                    other[k] == record[k] for k in ("sessionId", "eventId")):
                return row
        return None

    async def get_conversation_state(self, key):
        return self.conv.get(key)

    async def put_conversation_state(self, key, state):
        self.conv[key] = state

    async def get_profile(self, pid):
        return self.prof.get(pid)

    async def put_profile(self, pid, **row):
        self.prof[pid] = row

    async def insert_signal_event(self, record, *, conversation_key=None, counterparty=None,
                                  event_ts=None):
        if self._find(record):
            return False
        self.rows.append({"record": record, "key": conversation_key or record["sessionId"],
                          "counterparty": counterparty, "event_ts": event_ts, "derived": [],
                          "created_at": datetime.now(UTC)})
        return True

    def add_pre_006_row(self, record, *, created_days_ago=3):
        """A row as migration 006 leaves one written before it: keyed by its session id,
        no event_ts, and derived_tags NULL (what its ingest derived was never recorded)."""
        self.rows.append({"record": record, "key": record["sessionId"], "counterparty": None,
                          "event_ts": None, "derived": None,
                          "created_at": datetime.now(UTC) - timedelta(days=created_days_ago)})

    async def latest_event_ts(self, key, *, max_ahead=None):
        stamps = [r["event_ts"] for r in self.rows if r["key"] == key and r["event_ts"]
                  and (max_ahead is None or r["event_ts"] <= r["created_at"] + max_ahead)]
        return max(stamps) if stamps else None

    async def count_conversation_events(self, key, limit):
        return len([r for r in self.rows if r["key"] == key][:limit])

    async def conversation_events(self, key, limit):
        return [{"record": r["record"], "derived": r["derived"]}
                for r in self.rows if r["key"] == key][:limit]

    async def derived_tags_of(self, record):
        row = self._find(record)
        return list(row["derived"] or []) if row else []

    async def set_derived_tags(self, record, derived):
        self._find(record)["derived"] = derived

    async def insert_outcome(self, **row):
        self.outcomes.append(row)

    async def enqueue_review(self, **row):
        # Called once per review item OPENED (store.RiskStore.open_review_item); a later
        # trigger for the same profile and conversation attaches to the open item.
        self.queue.append(row)

    # -- wave 2: the tables this fake keeps itself. Linkage, reports and review items
    # are the base class's in-memory ones.

    async def purge(self, *, cutoff, batch=5000):
        counts = await super().purge(cutoff=cutoff, batch=batch)
        # An open item holds the records of ITS conversation only (contract W3 section
        # 5), as the SQL purge does.
        keys = self._open_items()
        doomed = [r for r in self.rows if r["created_at"] < cutoff and r["key"] not in keys]
        self.rows = [r for r in self.rows if r not in doomed]
        # A conversation that still has a state row and has just lost records is marked,
        # as the SQL purge marks conversation_risk.history_purged_at (migration 009).
        self._mem.purged_history.update(r["key"] for r in doomed if r["key"] in self.conv)
        counts["signalEvents"] = len(doomed)
        return counts

    async def ops_counts(self):
        tiers = {}
        for row in self.prof.values():
            tiers[row["risk_tier"]] = tiers.get(row["risk_tier"], 0) + 1
        return {**await super().ops_counts(), "tierDistribution": tiers}

    async def profiles_above_none(self, limit):
        return [pid for pid, row in self.prof.items() if row["risk_tier"] != "none"][:limit]

    def age(self, days):
        """Make everything on file `days` older, as if that long had passed: raw rows by
        arrival time, linkage rows, activity, reports and review items."""
        delta = timedelta(days=days)
        for row in self.rows:
            row["created_at"] -= delta
        mem = self._mem
        for row in mem.linkage.values():
            row["first_seen"] -= delta
            row["last_seen"] -= delta
            for stamp_ in ("scored_at", "cleared_at", "held_at"):
                if row.get(stamp_) is not None:
                    row[stamp_] -= delta
        for row in mem.confirmed.values():
            row["confirmed_at"] -= delta
        for row in mem.activity.values():
            row["at"] -= delta
            row["first"] -= delta
        for report in mem.reports.values():
            report["created_at"] -= delta
        for item in mem.items.values():
            item["opened_at"] -= delta
            if item.get("last_trigger_at") is not None:
                item["last_trigger_at"] -= delta
            if item["closed_at"] is not None:
                item["closed_at"] -= delta


def scored_row(engine, profile_id, *, outcomes=("paid_not_delivered",), signals=(), at=None):
    """A profile_risk row as the service stores one: the state the engine built from the
    given outcome tags (and (tag, counterparty) signals), with the tier and score it gave.

    A tier read re-scores the stored STATE at the current time, so a row seeded for a
    test has to hold a state that means its tier: {"state": {}, "risk_tier": "high"} is a
    tier with nothing behind it and reads as "none".

    `at` is when it all happened (default now): a row seeded in the past is what a tier
    read has to bring forward.
    """
    now = (at or datetime.now(UTC)).isoformat()
    out, _ = engine.process_signals({
        "profileId": profile_id, "state": None, "now": now,
        "signals": [{"tag": tag, "conversationId": f"seed-{i}", "counterpartyId": who,
                     "createdAt": now} for i, (tag, who) in enumerate(signals)],
        "outcomes": [{"tag": tag, "conversationId": f"seed-outcome-{i}", "createdAt": now}
                     for i, tag in enumerate(outcomes)]})
    return {"state": out["state"], "risk_score": out["riskScore"], "risk_tier": out["riskTier"],
            "repeated_across": out["repeatedAcross"], "account_id": None,
            "risk_tags": out.get("riskTags")}


def pair_key(a, b):
    """The contract's conversationKey for two people (section 1), as dost-talk builds it."""
    return "pair:" + hashlib.sha256("|".join(sorted([a, b])).encode()).hexdigest()[:32]


def gate_record(n, *, sender="hum.scam.1", victim="hum.victim.1", session="S1", signals=(),
                verdict="accept", category="safe", tier=None, minute=None, day=0,
                mode="enforce", **over):
    """A message record exactly as an upgraded dost-talk forwards it.

    dstProfileId is the AI agent, as on every gated message in production; the human is
    only in counterpartyProfileId. `victim=None` is a human-to-DOST chat with nobody else
    in it. `n` numbers the record (recordId, eventId, turn) and, unless `minute` says
    otherwise, its place in time.
    """
    minute = n if minute is None else minute
    record = {
        "modelVersion": "gate-2026-11-30",
        "ts": stamp(minute, day),
        "eventId": f"E{n}", "sessionId": session,
        "srcProfileId": sender, "dstProfileId": AGENT,
        "verdict": verdict, "mode": mode,
        "enforced": mode == "enforce" and verdict == "reject",
        "category": category, "tier": tier,
        "context": {"turnIndex": n, "dealStage": "none", "senderTier": "none",
                    "counterpartyTenureDays": None, "isFirstContact": n == 1},
        "textHash": f"h{n}", "textLength": 10,
        "signals": [{"name": s, "confidence": 0.9, "tier": "text_model", "detail": "",
                     "entities": []} for s in signals],
        "kind": "message",
        "recordId": f"rec-{session}-{sender}-{day}-{n}",
        "counterpartyProfileId": victim,
        "conversationKey": pair_key(sender, victim) if victim else f"session:{session}",
        "gateMode": mode,
    }
    record.update(over)
    return record


def protection_record(n, kind, *, sender="hum.scam.1", victim="hum.victim.1", session="S1",
                      detail=None, minute=None, day=0):
    """A record dost-talk writes itself (contract section 1, non-message records)."""
    minute = n if minute is None else minute
    record_id = f"rec-{session}-{sender}-{kind}-{day}-{n}"
    return {
        "kind": kind, "recordId": record_id, "ts": stamp(minute, day),
        "sessionId": session, "srcProfileId": sender, "counterpartyProfileId": victim,
        "conversationKey": pair_key(sender, victim) if victim else f"session:{session}",
        "detail": detail if detail is not None else {"from": "DOST_LISTEN", "to": "INCOGNITO"},
        "modelVersion": "dost-talk", "eventId": record_id, "verdict": "accept",
        "category": "safe", "signals": [],
    }
