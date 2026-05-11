from pydantic import BaseModel


class IngestRequest(BaseModel):
    prompt: str
    user_id: str


class IngestResponse(BaseModel):
    memories_stored: int
    memories_skipped: int
    memories_updated: int
    relationships_merged: int
