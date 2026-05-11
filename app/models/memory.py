import uuid
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class EntityNode:
    name: str
    entity_type: str      # Person | Organization | Location | Skill | Topic | Project | Event | Concept
    scope: str            # "user_{user_id}" or "global"
    embedding: list[float]
    props: dict = field(default_factory=dict)
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
