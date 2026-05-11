import logging
import anthropic
from app.core.config import settings
from app.services.extraction import extract_entities

logger = logging.getLogger(__name__)

_client: anthropic.AsyncAnthropic | None = None

_WEB_SEARCH_TOOL = {
    "type": "web_search_20250305",
    "name": "web_search",
    "max_uses": 5,
}


def _get_client() -> anthropic.AsyncAnthropic:
    global _client
    if _client is None:
        _client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)
    return _client


async def _claude_search(name: str, context: str) -> str:
    """Claude searches the web and returns a plain-text summary of what it found."""
    client = _get_client()

    prompt = (
        f"Search the web to find professional information about a person named '{name}'"
        f"{f' ({context})' if context else ''}. "
        "If multiple people share this name, use the context to find the right one. "
        "Report their job title, employer, location, educational background, key skills, "
        "and any notable projects or publications. Be specific and factual."
    )

    messages = [{"role": "user", "content": prompt}]

    # Web search is server-side — just handle pause_turn if the search takes long
    while True:
        response = await client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=2048,
            tools=[_WEB_SEARCH_TOOL],
            messages=messages,
        )
        if response.stop_reason != "pause_turn":
            break
        messages.append({"role": "assistant", "content": response.content})

    return " ".join(
        block.text
        for block in response.content
        if hasattr(block, "text") and block.type == "text"
    )


async def preview_from_web(name: str, context: str = "") -> dict:
    """
    Step 1 of interactive enrichment.
    Searches the web via Claude and extracts entities — does NOT write to Neo4j.
    Returns {entities, relations} for the user to review.
    """
    summary = await _claude_search(name, context)
    if not summary.strip():
        return {"entities": [], "relations": [], "summary": ""}

    extracted = await extract_entities(
        f"The following is web-sourced information about {name}:\n\n{summary}"
    )
    extracted["summary"] = summary
    return extracted
