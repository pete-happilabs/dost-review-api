import json
import logging
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from app.risk import metrics, service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["risk"])

# Undeclared fields are kept verbatim (see Signal and SignalRecord), and that is what let
# a 2 MB field be stored and kept for the whole retention period (finding W2-I9). The
# request body is capped at 64 KB before parsing (app/main.py); within that, one
# undeclared field may take UNKNOWN_FIELD_MAX_BYTES serialised and all of a record's
# together UNKNOWN_FIELDS_MAX_BYTES. A field past either is not stored: its name is, in
# DROPPED_FIELDS_KEY, so the row says what was left out. A DES bump that adds a field
# needs far less than this; one that needs more is a contract change, not a bigger row.
UNKNOWN_FIELD_MAX_BYTES = 2048
UNKNOWN_FIELDS_MAX_BYTES = 8192
DROPPED_FIELDS_KEY = "droppedUnknownFields"
_DROPPED_NAMES_KEPT = 20

# The same caps reach INSIDE the declared free-form objects - the record's `context` and
# `detail`, and each signal's `detail` - whose keys are typed by nobody: capped at the top
# level only, 60 KB nested under context.blob was stored verbatim and kept for the whole
# retention period (finding RV3-RISK-11). Each key of such an object is one field. The
# keys this service reads (mapping) are capped per field like the rest but not charged
# to the record's shared budget, so an oversized neighbour cannot push out the one
# value the engine needs; none of them is ever near the cap.
_READ_KEYS = {
    "context": frozenset({"dealStage", "turnIndex"}),
    "detail": frozenset({"to", "agentId", "verdict", "confidence", "playbook"}),
}


class Signal(BaseModel):
    """One gate signal as the classifier emits it. Typed so a malformed shape (a null or
    non-numeric confidence) is a 422 before any row is written, not a 500 after one is.

    Stricter than the plan's `list[dict]` on purpose. The fields are exactly what
    dost-classifier emits ({name, confidence, tier, detail, entities:[{kind, hash}]}), so
    nothing is stripped from the record stored in signal_event.record."""

    # extra="allow", not pydantic's default extra="ignore": model_dump() is what reaches
    # store.insert_signal_event, and signal_event.record is the forensic evidence a human
    # reviewer reads. With "ignore", a field a DES bump adds to a signal is silently dropped
    # on the way to the column that 004_risk.sql calls "the Plan 1 record, verbatim".
    # Declared fields keep their types, so a missing/null/non-numeric confidence is still 422.
    model_config = ConfigDict(extra="allow")

    name: str
    # No default on purpose. A default composes with the mapper's confidence floor into a
    # silent no-op: an absent field becomes 0.0, every signal is dropped below the floor,
    # and the request still answers 202 with a pydantic-fabricated 0.0 on the stored
    # record — so a DES bump that renames or drops this field would turn the fraud path
    # off with a green health check. Required, so it is a 422 before any row is written.
    confidence: float
    tier: str | None = None
    # The gate writes a short string; a signal item may also carry an object (contract
    # W2 section 1). Either is stored as sent.
    detail: str | dict = ""
    entities: list[dict] = Field(default_factory=list)


class SignalRecord(BaseModel):
    """The gate record as Plan 1 defines it, or one of the records dost-talk writes itself
    (kind mode_change / agent_removed). Undeclared top-level fields are kept for the
    same reason Signal keeps them: the whole record is stored verbatim in
    signal_event.record, so a field this service does not read yet must still survive."""

    model_config = ConfigDict(extra="allow")

    modelVersion: str
    ts: str
    eventId: str
    sessionId: str
    srcProfileId: str
    dstProfileId: str | None = None
    verdict: str
    category: str
    tier: str | None = None
    context: dict = Field(default_factory=dict)
    textHash: str | None = None
    textLength: int = 0
    signals: list[Signal] = Field(default_factory=list)

    # What dost-talk adds before forwarding (fraud layer wave 1, contract section 1). All
    # optional: a dost-talk that predates the contract sends none of them and is still
    # accepted (and counted on /api/v1/risk/status). Typed where a wrong shape would
    # otherwise surface as a 500 from the store or a silently wrong key: an empty recordId
    # or conversationKey is a 422, never a dedupe or state key of "".
    # message | mode_change | agent_removed | conversation_review | agent_output. The
    # kinds this service writes itself (user_report, review_label) are refused below.
    kind: str | None = None
    recordId: str | None = Field(default=None, min_length=1)
    counterpartyProfileId: str | None = None      # the HUMAN on the other side, or null
    conversationKey: str | None = Field(default=None, min_length=1)
    gateMode: str | None = None                   # off | shadow | enforce
    # Wave 2. `detail` is the one fact a non-message record carries (a conversation
    # review's verdict); `saltVersion` says which salt made the record's linkage hashes.
    detail: dict | None = None
    saltVersion: str | int | None = None


def _cap_unknown(model: BaseModel, dumped: dict[str, Any], budget: list[int],
                 dropped: list[str], where: str) -> None:
    """Remove from `dumped` the undeclared fields of `model` that are over the per-field
    cap or the record's remaining `budget`; their names go to `dropped`."""
    for name, value in (model.model_extra or {}).items():
        if name not in dumped:
            continue
        size = len(json.dumps(value, default=str))
        if size > UNKNOWN_FIELD_MAX_BYTES or size > budget[0]:
            del dumped[name]
            dropped.append(f"{where}{name}"[:64])
        else:
            budget[0] -= size


def _cap_free_form(dumped: dict[str, Any], field: str, budget: list[int],
                   dropped: list[str], where: str) -> None:
    """Apply the caps to the keys of the free-form object `dumped[field]` (see
    _READ_KEYS). A free-form string (a signal's `detail`) is one field."""
    value = dumped.get(field)
    if isinstance(value, str):
        size = len(json.dumps(value))
        if size > UNKNOWN_FIELD_MAX_BYTES or size > budget[0]:
            del dumped[field]
            dropped.append(f"{where}{field}"[:64])
        else:
            budget[0] -= size
        return
    if not isinstance(value, dict):
        return
    read = _READ_KEYS.get(field, frozenset())
    for name in list(value):
        size = len(json.dumps(value[name], default=str))
        over = size > UNKNOWN_FIELD_MAX_BYTES
        if not over and name not in read:
            over = size > budget[0]
            if not over:
                budget[0] -= size
        if over:
            del value[name]
            dropped.append(f"{where}{field}.{name}"[:64])


def stored_record(record: SignalRecord) -> dict[str, Any]:
    """The record as it is stored: what was sent, less undeclared fields over the caps."""
    # exclude_unset: what is stored is what was sent. A plain model_dump() would write
    # "counterpartyProfileId": null onto a record from a sender that never sent the field,
    # and "sent null" (a chat with no other human) and "not sent" (an un-upgraded sender)
    # are different facts to whoever reads the row later.
    dumped = record.model_dump(exclude_unset=True)
    budget, dropped = [UNKNOWN_FIELDS_MAX_BYTES], []
    dumped.pop(DROPPED_FIELDS_KEY, None)    # this service's to write, never the sender's
    _cap_unknown(record, dumped, budget, dropped, "")
    for field in ("context", "detail"):
        _cap_free_form(dumped, field, budget, dropped, "")
    for i, (signal, out) in enumerate(zip(record.signals, dumped.get("signals") or [])):
        _cap_unknown(signal, out, budget, dropped, f"signals[{i}].")
        _cap_free_form(out, "detail", budget, dropped, f"signals[{i}].")
    if dropped:
        metrics.incr("recordFieldsDropped", len(dropped))
        logger.warning("risk ingest %s: undeclared fields over the size cap not stored: %s",
                       record.recordId or record.eventId, dropped[:_DROPPED_NAMES_KEPT])
        dumped[DROPPED_FIELDS_KEY] = dropped[:_DROPPED_NAMES_KEPT]
    return dumped


@router.post("/signals", status_code=202)
async def post_signal(record: SignalRecord):
    out = await service.ingest_record(stored_record(record))
    if "error" in out:
        raise HTTPException(422, out["error"]["message"])
    # A duplicate is a 200, not a 202, and carries the same body: the sender's current
    # riskTier is in it either way, so a retry refreshes dost-talk's tier cache too.
    return JSONResponse(status_code=200 if out["duplicate"] else 202, content=out)
