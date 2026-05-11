VALID_TRIPLETS = frozenset({
    ("User", "WORKS_AT", "Organization"),
    ("User", "HAS_SKILL", "Skill"),
    ("User", "LOCATED_IN", "Location"),
    ("User", "LIVES_IN", "Location"),
    ("User", "INTERESTED_IN", "Topic"),
    ("User", "WORKED_ON", "Project"),
    ("User", "ATTENDED", "Organization"),
    ("User", "KNOWS", "Person"),
    ("User", "FOUNDED", "Organization"),
    ("User", "USES", "Skill"),
    ("User", "AUTHORED", "Project"),
    ("User", "PART_OF", "Organization"),
    ("Person", "WORKS_AT", "Organization"),
    ("Person", "HAS_SKILL", "Skill"),
    ("Person", "LOCATED_IN", "Location"),
    ("Person", "LIVES_IN", "Location"),
    ("Person", "INTERESTED_IN", "Topic"),
    ("Person", "WORKED_ON", "Project"),
    ("Person", "ATTENDED", "Organization"),
    ("Person", "KNOWS", "Person"),
    ("Person", "FOUNDED", "Organization"),
    ("Person", "USES", "Skill"),
    ("Person", "AUTHORED", "Project"),
    ("Person", "PART_OF", "Organization"),
    ("Organization", "LOCATED_IN", "Location"),
    ("Organization", "PART_OF", "Organization"),
    ("Organization", "USES", "Skill"),
    ("Project", "USES", "Skill"),
    ("Project", "PART_OF", "Organization"),
    ("Skill", "PART_OF", "Topic"),
    ("Skill", "RELATED_TO", "Skill"),
    ("Topic", "PART_OF", "Topic"),
    ("Event", "LOCATED_IN", "Location"),
    ("Event", "PART_OF", "Organization"),
    # Concept as catch-all for Rebel-extracted entities we couldn't type precisely
    ("User",   "INTERESTED_IN", "Concept"),
    ("User",   "HAS_SKILL",     "Concept"),
    ("User",   "USES",          "Concept"),
    ("User",   "WORKED_ON",     "Concept"),
    ("Person", "INTERESTED_IN", "Concept"),
    ("Person", "HAS_SKILL",     "Concept"),
    ("Person", "USES",          "Concept"),
    ("Person", "WORKED_ON",     "Concept"),
})

_FLEXIBLE_RELATIONS = frozenset({"RELATED_TO", "ASSOCIATED_WITH"})

REBEL_RELATION_MAP = {
    "employer": "WORKS_AT",
    "educated at": "ATTENDED",
    "member of": "PART_OF",
    "located in the administrative territorial entity": "LOCATED_IN",
    "located in": "LOCATED_IN",
    "country": "LOCATED_IN",
    "country of citizenship": "LOCATED_IN",
    "place of birth": "LOCATED_IN",
    "residence": "LIVES_IN",
    "field of work": "INTERESTED_IN",
    "occupation": "HAS_SKILL",
    "notable work": "WORKED_ON",
    "creator": "FOUNDED",
    "founded by": "FOUNDED",
    "developer": "WORKED_ON",
    "programming language": "USES",
    "platform": "USES",
    "headquarters location": "LOCATED_IN",
    "parent organization": "PART_OF",
    "author": "AUTHORED",
    "sport": "INTERESTED_IN",
    "genre": "INTERESTED_IN",
}


def canonicalize_rebel_relation(rebel_relation: str) -> str | None:
    mapped = REBEL_RELATION_MAP.get(rebel_relation.lower().strip())
    if mapped:
        return mapped
    slug = rebel_relation.upper().replace(" ", "_").replace("-", "_")
    return slug if len(slug) < 40 else None


def is_valid_triplet(from_type: str, relation: str, to_type: str) -> bool:
    if relation in _FLEXIBLE_RELATIONS:
        return True
    return (from_type, relation, to_type) in VALID_TRIPLETS


def filter_valid_relations(entities: list[dict], relations: list[dict]) -> list[dict]:
    valid = []
    n = len(entities)
    for rel in relations:
        si, oi = rel.get("subject_index"), rel.get("object_index")
        if si is None or oi is None or not (0 <= si < n) or not (0 <= oi < n):
            continue
        from_type = entities[si].get("entity_type", "")
        to_type   = entities[oi].get("entity_type", "")
        relation  = rel.get("relation", "")
        if is_valid_triplet(from_type, relation, to_type):
            valid.append(rel)
    return valid
