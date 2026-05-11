import anthropic
from app.core.config import settings

_client: anthropic.AsyncAnthropic | None = None

EXTRACT_ENTITIES_TOOL = {
    "name": "extract_entities",
    "description": (
        "Extract named entities and their relationships from text. "
        "Entities are real-world things: people, organizations, locations, skills, topics, projects, events, or concepts. "
        "Use canonical names (e.g. 'Anthropic' not 'the company', 'San Francisco' not 'SF'). "
        "Mark well-known public entities (companies, cities, technologies, universities) as global=true."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "entities": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "description": "Canonical entity name, e.g. 'Anthropic', 'San Francisco', 'Python', 'Sarvesh'.",
                        },
                        "entity_type": {
                            "type": "string",
                            "enum": ["User", "Person", "Organization", "Location", "Skill", "Topic", "Project", "Event", "Concept"],
                            "description": "Use 'User' ONLY for the primary user identified in the context (the 'I'/'me' in first-person text). Use 'Person' for all other people.",
                        },
                        "is_global": {
                            "type": "boolean",
                            "description": "True if publicly well-known (Google, Paris, Python). False for personal/private entities.",
                        },
                        "properties": {
                            "type": "object",
                            "description": "Optional extra attributes, e.g. {\"role\": \"ML Engineer\", \"founded\": \"2021\"}.",
                            "additionalProperties": {"type": "string"},
                        },
                    },
                    "required": ["name", "entity_type", "is_global"],
                },
            },
            "relations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "subject_index": {
                            "type": "integer",
                            "description": "0-based index of the subject entity in the entities array.",
                        },
                        "relation": {
                            "type": "string",
                            "description": (
                                "Relation in UPPER_SNAKE_CASE. "
                                "Examples: WORKS_AT, LOCATED_IN, HAS_SKILL, KNOWS, STUDIES_AT, "
                                "FOUNDED, INTERESTED_IN, AUTHORED, PART_OF, ATTENDED, LIVES_IN, USES"
                            ),
                        },
                        "object_index": {
                            "type": "integer",
                            "description": "0-based index of the object entity in the entities array.",
                        },
                    },
                    "required": ["subject_index", "relation", "object_index"],
                },
            },
        },
        "required": ["entities", "relations"],
    },
}


def _get_client() -> anthropic.AsyncAnthropic:
    global _client
    if _client is None:
        _client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)
    return _client


async def extract_entities(prompt: str, user_id: str | None = None) -> dict:
    user_context = (
        f"The primary user of this system is identified as '{user_id}'. "
        f"When the text uses first-person ('I', 'me', 'my', 'mine'), extract that subject as entity_type='User' with name='{user_id}'.\n\n"
        if user_id else ""
    )
    response = await _get_client().messages.create(
        model="claude-sonnet-4-6",
        max_tokens=2048,
        tools=[EXTRACT_ENTITIES_TOOL],
        tool_choice={"type": "tool", "name": "extract_entities"},
        messages=[
            {
                "role": "user",
                "content": (
                    f"{user_context}"
                    "Extract all named entities and their relationships from the following text.\n\n"
                    f"{prompt}"
                ),
            }
        ],
    )
    tool_block = next(b for b in response.content if b.type == "tool_use")
    return tool_block.input
