"""Reports, the review queue and labels (fraud layer wave 2, contract W2 section 3).

Every route here is behind the same access key as the rest of the service (the auth
middleware in app/main.py). Nothing below stores message text: a report's note and a
label's note are the reporter's and the reviewer's own words about WHY, length-capped.
"""
from typing import Literal

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from app.risk import mapping, service
from app.risk.store import EXPIRED_REVIEWER

router = APIRouter(prefix="/api/v1", tags=["risk"])


class Report(BaseModel):
    """One member reporting the other human in a conversation. dost-talk mints reportId
    and fills every profile id from its own session state, never from the client."""

    reportId: str = Field(min_length=1, max_length=200)
    ts: str
    reporterProfileId: str = Field(min_length=1, max_length=200)
    reportedProfileId: str = Field(min_length=1, max_length=200)
    conversationKey: str = Field(min_length=1, max_length=200)
    sessionId: str | None = Field(default=None, max_length=200)
    reason: Literal["scam", "harassment", "spam", "other"]
    note: str | None = Field(default=None, max_length=500)


@router.post("/reports", status_code=202)
async def post_report(report: Report):
    out = await service.ingest_report(report.model_dump())
    if "error" in out:
        raise HTTPException(422, out["error"]["message"])
    # Whether the report was scored is NOT in the answer. dost-talk acknowledges the
    # reporter from this body, and "your report did not count" would tell an account
    # under suspicion exactly that it is under suspicion.
    body = {"duplicate": out["duplicate"], "riskTier": out["riskTier"],
            "reviewItemId": out["reviewItemId"]}
    # Like /signals: a duplicate is a 200 with the same body, so a retry is not an error.
    return JSONResponse(status_code=200 if out["duplicate"] else 202, content=body)


@router.get("/review-queue")
async def get_review_queue(status: Literal["open", "closed"] = "open",
                           limit: int = Query(default=50, ge=1, le=200)):
    """Open items, highest risk score first; or closed ones, most recently closed first."""
    items = await service.review_queue(status=status, limit=limit)
    return {"status": status, "count": len(items), "items": items}


class Label(BaseModel):
    label: Literal["scam", "benign", "unsure"]
    reviewer: str = Field(min_length=1, max_length=200)
    note: str | None = Field(default=None, max_length=500)

    @field_validator("reviewer")
    @classmethod
    def not_the_expiry(cls, v: str) -> str:
        # EXPIRED_REVIEWER is the name the expiry closes unworked items under. A human
        # label filed under it reads as "nobody looked": reporter_record leaves it out
        # (a benign finding stopped weighing the reporter down) and the evaluation
        # export's consumers drop it (finding RV3-RISK-12).
        if v.strip().casefold() == EXPIRED_REVIEWER:
            raise ValueError(f"reviewer {EXPIRED_REVIEWER!r} is reserved for expired items")
        return v


@router.post("/review-queue/{item_id}/label")
async def post_label(item_id: str, body: Label):
    out = await service.label_review_item(item_id, label=body.label, reviewer=body.reviewer,
                                          note=body.note)
    if out.get("notFound"):
        raise HTTPException(404, "no such review item")
    if "error" in out:
        raise HTTPException(422, out["error"]["message"])
    if out.get("conflict"):
        # The item is closed, and closing happens once. A retry of the request that
        # closed it (same label, same reviewer) is answered as the success it was; a
        # different label is refused, so two reviewers cannot both be the ground truth.
        if out["label"] == body.label and out["reviewer"] == body.reviewer:
            return {**{k: v for k, v in out.items() if k != "conflict"}, "status": "closed"}
        raise HTTPException(409, f"review item already labelled {out['label']!r}")
    return out


@router.get("/labels")
async def get_labels(since: str | None = None,
                     limit: int = Query(default=1000, ge=1, le=5000)):
    """Labelled items closed at or after `since`, oldest first: the evaluation export.
    Inclusive, so a caller that pages by the last labelledAt it saw never skips an item
    closed in the same instant; it sees that one item twice and drops it by id."""
    when = None
    if since is not None:
        when = mapping.parse_ts(since)
        if when is None:
            raise HTTPException(422, "since must be an ISO-8601 timestamp")
    labels = await service.labels_since(when, limit=limit)
    return {"count": len(labels), "labels": labels}
