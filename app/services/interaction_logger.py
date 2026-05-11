import math
import uuid
import logging
from datetime import datetime, timezone

from app.db.sqlite_client import insert_log, update_outcome, get_last_log, get_recent_user_logs
from app.services.embedding import embed

logger = logging.getLogger(__name__)

FILLER_WORDS = {
    "ok", "okay", "sure", "yeah", "yep", "yup", "got it", "makes sense",
    "i see", "alright", "fine", "cool", "right", "noted", "understood",
    "ок", "thanks", "thank you", "great", "nice", "good", "sounds good",
}

CORRECTION_PHRASES = [
    "actually,", "no,", "that's wrong", "not quite", "incorrect",
    "that's not right", "wait,", "hold on", "you're wrong", "that's incorrect",
    "i don't think", "that's not", "wrong,",
]


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb) if na and nb else 0.0


def _extract_signals(message: str, prev_agent_response: str | None) -> dict:
    lower = message.lower().strip()
    tokens = lower.split()

    is_short = len(tokens) <= 5
    used_filler = is_short and any(w in FILLER_WORDS for w in tokens)
    corrected = any(p in lower for p in CORRECTION_PHRASES)

    topic_sim = None
    if prev_agent_response:
        topic_sim = _cosine(embed(message), embed(prev_agent_response))

    return {
        "user_message_length": len(message),
        "user_message_question_count": message.count("?"),
        "user_corrected_agent": int(corrected),
        "user_used_filler": int(used_filler),
        "topic_similarity": topic_sim,
    }


async def log_turn(
    session_id: str,
    user_id: str,
    user_message: str,
    agent_response: str,
    strategy_used: str = "default",
) -> str:
    # Retrieve last turn to update its outcome signals + get prev agent response
    prev_log = await get_last_log(session_id)

    prev_agent_response = prev_log["agent_response"] if prev_log else None
    turn_number = (prev_log["turn_number"] + 1) if prev_log else 1

    # Update previous turn's time_to_next_message_ms
    if prev_log and prev_log.get("time_to_next_message_ms") is None:
        prev_time = datetime.fromisoformat(prev_log["timestamp"])
        now = datetime.now(timezone.utc)
        elapsed_ms = int((now - prev_time).total_seconds() * 1000)
        await update_outcome(prev_log["id"], elapsed_ms)

    signals = _extract_signals(user_message, prev_agent_response)

    log_id = str(uuid.uuid4())
    await insert_log({
        "id": log_id,
        "session_id": session_id,
        "user_id": user_id,
        "turn_number": turn_number,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "strategy_used": strategy_used,
        "agent_response": agent_response,
        **signals,
    })

    logger.debug(
        "Logged turn %d for session %s — filler=%s corrected=%s topic_sim=%.3f",
        turn_number, session_id,
        bool(signals["user_used_filler"]),
        bool(signals["user_corrected_agent"]),
        signals["topic_similarity"] or 0.0,
    )
    return log_id


async def build_style_hints(user_id: str) -> str:
    logs = await get_recent_user_logs(user_id, limit=20)
    if not logs:
        return ""

    n = len(logs)
    avg_length       = sum(l["user_message_length"] or 0 for l in logs) / n
    filler_rate      = sum(l["user_used_filler"] or 0 for l in logs) / n
    correction_rate  = sum(l["user_corrected_agent"] or 0 for l in logs) / n
    avg_questions    = sum(l["user_message_question_count"] or 0 for l in logs) / n
    response_times   = [l["time_to_next_message_ms"] for l in logs if l.get("time_to_next_message_ms")]
    avg_response_ms  = sum(response_times) / len(response_times) if response_times else None
    topic_sims       = [l["topic_similarity"] for l in logs if l.get("topic_similarity") is not None]
    avg_topic_sim    = sum(topic_sims) / len(topic_sims) if topic_sims else None

    hints = []

    # Verbosity
    if avg_length < 30:
        hints.append("User sends short messages — keep responses concise and direct.")
    elif avg_length > 120:
        hints.append("User writes in detail — match their depth, don't oversimplify.")

    # Engagement / satisfaction
    if filler_rate > 0.35:
        hints.append("High filler rate ('ok', 'sure') — user may be disengaged. Be punchier.")

    # Precision
    if correction_rate > 0.2:
        hints.append("User frequently corrects the agent — prioritise accuracy over speed.")

    # Curiosity
    if avg_questions > 1.5:
        hints.append("User asks many follow-up questions — anticipate them and go deeper.")
    elif avg_questions < 0.3:
        hints.append("User rarely asks follow-ups — give complete answers upfront.")

    # Response latency as engagement proxy
    if avg_response_ms is not None:
        if avg_response_ms < 6000:
            hints.append("User responds very quickly — they are engaged, match their energy.")
        elif avg_response_ms > 45000:
            hints.append("User takes long to respond — responses may be too dense, simplify.")

    # Topic continuity
    if avg_topic_sim is not None and avg_topic_sim < 0.25:
        hints.append("User frequently shifts topics — stay adaptive, don't over-anchor.")

    return "\n".join(hints)
