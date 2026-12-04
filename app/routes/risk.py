from fastapi import APIRouter

from app.risk import service

router = APIRouter(prefix="/api/v1/risk", tags=["risk"])


@router.get("/profile/{profile_id}")
async def get_profile_risk(profile_id: str):
    return await service.read_tier(profile_id)


@router.get("/status")
async def get_risk_status():
    """Counters for the risk path, behind the same access key as every other route here.

    /health and /ready are public and say nothing about whether records are being folded;
    this is where "the layer is quietly off" shows: records failing, a sender that does not
    send the contract fields, a gate in shadow, an engine that does not read the mapper's
    names. Counts only - no profile ids, no record contents.

    `ops` (wave 2) adds what an operator asks for by name: ingest counts by kind, dedupe
    hits, the tier distribution, open review items, engine errors and purge counts.
    """
    return await service.ops_status()
