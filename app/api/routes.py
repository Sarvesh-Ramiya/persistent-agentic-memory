import math
import uuid
import logging
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from app.schemas.ingest import IngestRequest, IngestResponse
from app.schemas.query import QueryRequest, QueryResponse, EntityResult
from app.ingestion.pipeline import ingest
from app.services.retrieval import retrieve_context
from app.services.memory_store import fetch_all_by_scope, delete_entity, fetch_graph, clear_user_graph
from app.services.interaction_logger import log_turn, build_style_hints
from app.db.sqlite_client import get_session_logs, get_recent_user_logs
from app.db.neo4j_client import get_driver

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/ingest", response_model=IngestResponse)
async def ingest_endpoint(req: IngestRequest):
    result = await ingest(req.prompt, req.user_id)
    return IngestResponse(**result)


@router.post("/query", response_model=QueryResponse)
async def query_endpoint(req: QueryRequest):
    session_id = req.session_id or str(uuid.uuid4())
    context, nodes = await retrieve_context(req.query, req.user_id)
    entities_used = [
        EntityResult(
            id=n["id"],
            name=n["name"],
            entity_type=n["entity_type"],
            scope=n["scope"],
            relevance_score=float(n.get("score", 0.0)),
        )
        for n in nodes
    ]
    if req.agent_response:
        await log_turn(
            session_id=session_id,
            user_id=req.user_id,
            user_message=req.query,
            agent_response=req.agent_response,
        )
    return QueryResponse(context=context, memories_used=entities_used)


@router.get("/session/{session_id}/logs")
async def session_logs(session_id: str):
    logs = await get_session_logs(session_id)
    return {"session_id": session_id, "turns": len(logs), "logs": logs}


@router.post("/admin/deduplicate/{user_id}")
async def deduplicate(user_id: str, threshold: float = 0.90):
    def _cosine(a, b):
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(x * x for x in b))
        return dot / (na * nb) if na and nb else 0.0

    scopes = [f"user_{user_id}", "global"]
    total_deleted = 0
    for scope in scopes:
        nodes = await fetch_all_by_scope(scope)
        to_delete: set[str] = set()
        for i, a in enumerate(nodes):
            if a["id"] in to_delete:
                continue
            for b in nodes[i + 1:]:
                if b["id"] in to_delete:
                    continue
                if _cosine(a["embedding"], b["embedding"]) >= threshold:
                    keep, drop = (a, b) if a["created_at"] <= b["created_at"] else (b, a)
                    to_delete.add(drop["id"])
        for node_id in to_delete:
            await delete_entity(node_id)
        total_deleted += len(to_delete)
    return {"deleted": total_deleted}


@router.get("/graph/{user_id}")
async def get_memory_graph(user_id: str):
    return await fetch_graph(f"user_{user_id}")


@router.delete("/graph/{user_id}")
async def clear_graph(user_id: str):
    deleted = await clear_user_graph(f"user_{user_id}")
    return {"deleted": deleted}


@router.get("/insights/{user_id}")
async def get_user_insights(user_id: str):
    logs = await get_recent_user_logs(user_id, limit=20)
    hints = await build_style_hints(user_id)

    if not logs:
        return {"hints": hints, "signals": {}, "turn_count": 0}

    n = len(logs)
    response_times = [l["time_to_next_message_ms"] for l in logs if l.get("time_to_next_message_ms")]
    signals = {
        "turn_count": n,
        "avg_message_length": round(sum(l["user_message_length"] or 0 for l in logs) / n),
        "filler_rate": round(sum(l["user_used_filler"] or 0 for l in logs) / n, 2),
        "correction_rate": round(sum(l["user_corrected_agent"] or 0 for l in logs) / n, 2),
        "avg_questions_per_turn": round(sum(l["user_message_question_count"] or 0 for l in logs) / n, 2),
        "avg_response_ms": round(sum(response_times) / len(response_times)) if response_times else None,
    }
    return {"hints": hints, "signals": signals}


class EnrichPreviewRequest(BaseModel):
    name: str
    context: str = ""


class EnrichConfirmRequest(BaseModel):
    entities: list[dict]
    relations: list[dict]


@router.post("/enrich/{user_id}/preview")
async def enrich_preview(user_id: str, req: EnrichPreviewRequest):
    """Step 1: Claude searches the web and returns extracted entities for user review. Nothing stored."""
    from app.services.web_enrichment import preview_from_web
    return await preview_from_web(req.name, req.context)


@router.post("/enrich/{user_id}/confirm")
async def enrich_confirm(user_id: str, req: EnrichConfirmRequest):
    """Step 2: Store user-confirmed entities directly into the graph."""
    from app.ingestion.pipeline import ingest_entities_direct
    result = await ingest_entities_direct(req.entities, req.relations, user_id)
    return result


class ConnectRequest(BaseModel):
    username: str


@router.post("/connect/github/{user_id}")
async def connect_github(user_id: str, req: ConnectRequest):
    from app.services.profile_connector import connect_github as _fn
    return await _fn(req.username, user_id)


@router.post("/connect/reddit/{user_id}")
async def connect_reddit(user_id: str, req: ConnectRequest):
    from app.services.profile_connector import connect_reddit as _fn
    return await _fn(req.username, user_id)


@router.get("/health")
async def health():
    try:
        await get_driver().verify_connectivity()
        return {"status": "ok", "neo4j": "connected"}
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Neo4j unreachable: {e}")
