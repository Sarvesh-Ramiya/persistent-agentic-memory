import asyncio
import logging
import uuid
import anthropic
from fastapi import APIRouter
from pydantic import BaseModel

from app.core.config import settings
from app.services.retrieval import retrieve_context
from app.services.interaction_logger import log_turn, build_style_hints
from app.ingestion.pipeline import ingest

logger = logging.getLogger(__name__)

_QUESTION_STARTERS = {
    "what", "who", "where", "when", "why", "how", "is", "are", "am",
    "do", "does", "did", "can", "could", "would", "will", "should",
    "tell", "explain", "describe", "show", "help",
}


def _should_ingest(message: str) -> bool:
    stripped = message.strip()
    if len(stripped) < 20:
        return False
    if stripped.endswith("?"):
        return False
    first_word = stripped.lower().split()[0].rstrip(",")
    if first_word in _QUESTION_STARTERS:
        return False
    return True

router = APIRouter()

# In-memory conversation history — keyed by session_id
_sessions: dict[str, list[dict]] = {}

_client: anthropic.AsyncAnthropic | None = None


def _get_client() -> anthropic.AsyncAnthropic:
    global _client
    if _client is None:
        _client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)
    return _client


class ChatRequest(BaseModel):
    message: str
    user_id: str
    session_id: str | None = None


class ChatResponse(BaseModel):
    response: str
    session_id: str
    memories_used: list[dict]


@router.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    session_id = req.session_id or str(uuid.uuid4())

    context, nodes = await retrieve_context(req.message, req.user_id)
    style_hints = await build_style_hints(req.user_id)

    system_prompt = f"""You are a personalized AI assistant with access to the user's memory graph.
Use the memory context below to give personalized, relevant responses.
Be conversational. Don't explicitly mention the memory system unless asked.

MEMORY CONTEXT:
{context if context else "No memories stored yet for this user."}

BEHAVIOURAL STYLE HINTS (learned from interaction history — follow these):
{style_hints if style_hints else "No interaction history yet — use default style."}"""

    history = _sessions.get(session_id, [])
    history.append({"role": "user", "content": req.message})

    response = await _get_client().messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        system=system_prompt,
        messages=history,
    )

    assistant_response = response.content[0].text
    history.append({"role": "assistant", "content": assistant_response})
    _sessions[session_id] = history

    await log_turn(
        session_id=session_id,
        user_id=req.user_id,
        user_message=req.message,
        agent_response=assistant_response,
    )

    # TODO: Current strategy fires one Claude extraction call per qualifying turn,
    # doubling API costs at scale. Better approaches: (1) session-end batching —
    # accumulate full transcript and run one extraction call when session closes;
    # (2) periodic batching every N turns; (3) replace Claude extraction with a
    # local NLP model (SpaCy NER + dependency parsing) for zero API cost.
    if _should_ingest(req.message):
        asyncio.create_task(_background_ingest(req.message, req.user_id))

    memories = [
        {
            "content": n["name"],
            "memory_type": n["entity_type"],
            "scope": n["scope"],
        }
        for n in nodes[:5]
    ]

    return ChatResponse(
        response=assistant_response,
        session_id=session_id,
        memories_used=memories,
    )


async def _background_ingest(message: str, user_id: str) -> None:
    try:
        result = await ingest(message, user_id)
        logger.info("Auto-ingested from chat — %s", result)
    except Exception:
        logger.exception("Background ingest failed")
