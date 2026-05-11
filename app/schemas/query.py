from pydantic import BaseModel


class QueryRequest(BaseModel):
    query: str
    user_id: str
    session_id: str | None = None
    agent_response: str | None = None


class EntityResult(BaseModel):
    id: str
    name: str
    entity_type: str
    scope: str
    relevance_score: float


class QueryResponse(BaseModel):
    context: str
    memories_used: list[EntityResult]
