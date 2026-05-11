import logging
from app.services.extraction import extract_entities
from app.services.embedding import embed_batch
from app.services.memory_store import store_entity, create_entity_relation, ensure_user_hub
from app.services.ontology import filter_valid_relations
from app.services.entity_linker import enrich_with_wikidata
from app.services.graph_reasoner import run_inference, detect_contradiction
from app.models.memory import EntityNode

logger = logging.getLogger(__name__)


async def ingest_entities_direct(entities_data: list[dict], relations_data: list[dict], user_id: str) -> dict:
    """Store pre-confirmed entities directly — skips Claude extraction."""
    if not entities_data:
        return {"memories_stored": 0, "memories_skipped": 0, "memories_updated": 0, "relationships_merged": 0}

    user_scope = f"user_{user_id}"
    embed_texts = [f"{e['entity_type']}: {e['name']}" for e in entities_data]
    embeddings = embed_batch(embed_texts)

    indexed: list[tuple[str, str, str]] = []
    stored_count = 0

    for ent, embedding in zip(entities_data, embeddings):
        scope = "global" if ent.get("is_global") else user_scope
        node = EntityNode(
            name=ent["name"],
            entity_type=ent["entity_type"],
            scope=scope,
            embedding=embedding,
            props=ent.get("properties", {}),
        )
        await store_entity(node)
        indexed.append((node.name, node.entity_type, scope))
        stored_count += 1

    rel_count = 0
    n = len(indexed)
    for rel in relations_data:
        si, oi = rel.get("subject_index"), rel.get("object_index")
        if si is None or oi is None or not (0 <= si < n) or not (0 <= oi < n):
            continue
        from_name, from_type, from_scope = indexed[si]
        to_name, to_type, to_scope = indexed[oi]
        await create_entity_relation(
            from_name=from_name, from_type=from_type, from_scope=from_scope,
            to_name=to_name, to_type=to_type, to_scope=to_scope,
            relation=rel["relation"],
        )
        rel_count += 1

    return {"memories_stored": stored_count, "memories_skipped": 0, "memories_updated": 0, "relationships_merged": rel_count}


async def ingest(prompt: str, user_id: str) -> dict:
    user_scope = f"user_{user_id}"

    extracted = await extract_entities(prompt, user_id=user_id)
    logger.info("Entity extraction: %d entities, %d relations",
                len(extracted.get("entities", [])),
                len(extracted.get("relations", [])))

    entities_data = extracted.get("entities", [])
    relations_data = extracted.get("relations", [])

    if not entities_data:
        return {"memories_stored": 0, "memories_skipped": 0,
                "memories_updated": 0, "relationships_merged": 0}

    relations_data = filter_valid_relations(entities_data, relations_data)
    entities_data = await enrich_with_wikidata(entities_data)

    # Embed "{entity_type}: {name}" — short, typed, semantically precise
    embed_texts = [f"{e['entity_type']}: {e['name']}" for e in entities_data]
    embeddings = embed_batch(embed_texts)

    # Track (name, entity_type, scope) per index for relation lookup
    indexed: list[tuple[str, str, str]] = []
    stored_count = 0

    for ent, embedding in zip(entities_data, embeddings):
        scope = "global" if ent.get("is_global") else user_scope
        node = EntityNode(
            name=ent["name"],
            entity_type=ent["entity_type"],
            scope=scope,
            embedding=embedding,
            props=ent.get("properties", {}),
        )
        await store_entity(node)   # MERGE — creates or updates, dedup is free
        indexed.append((node.name, node.entity_type, scope))
        stored_count += 1

    # Create directed relationships (with contradiction detection)
    rel_count = 0
    n = len(indexed)
    for rel in relations_data:
        si = rel.get("subject_index")
        oi = rel.get("object_index")
        if si is None or oi is None or not (0 <= si < n) or not (0 <= oi < n):
            continue
        from_name, from_type, from_scope = indexed[si]
        to_name,   to_type,   to_scope   = indexed[oi]
        relation = rel["relation"]

        conflict = await detect_contradiction(from_name, from_type, from_scope, relation, to_name)
        if conflict:
            logger.warning(
                "Contradiction: %s -[%s]-> %s conflicts with existing %s → skipping",
                from_name, relation, to_name, conflict,
            )
            continue

        await create_entity_relation(
            from_name=from_name, from_type=from_type, from_scope=from_scope,
            to_name=to_name,     to_type=to_type,     to_scope=to_scope,
            relation=relation,
        )
        rel_count += 1

    await ensure_user_hub(user_id)
    await run_inference(f"user_{user_id}")

    return {
        "memories_stored":    stored_count,
        "memories_skipped":   0,
        "memories_updated":   0,
        "relationships_merged": rel_count,
    }


async def ingest_structured(entities_data: list[dict], relations_data: list[dict], user_id: str) -> dict:
    if not entities_data:
        return {"memories_stored": 0, "memories_skipped": 0, "memories_updated": 0, "relationships_merged": 0}

    relations_data = filter_valid_relations(entities_data, relations_data)
    entities_data = await enrich_with_wikidata(entities_data)

    user_scope = f"user_{user_id}"
    embed_texts = [f"{e['entity_type']}: {e['name']}" for e in entities_data]
    embeddings = embed_batch(embed_texts)

    indexed: list[tuple[str, str, str]] = []
    stored_count = 0

    for ent, embedding in zip(entities_data, embeddings):
        scope = "global" if ent.get("is_global") else user_scope
        node = EntityNode(
            name=ent["name"],
            entity_type=ent["entity_type"],
            scope=scope,
            embedding=embedding,
            props=ent.get("properties", {}),
        )
        await store_entity(node)
        indexed.append((node.name, node.entity_type, scope))
        stored_count += 1

    rel_count = 0
    n = len(indexed)
    for rel in relations_data:
        si, oi = rel.get("subject_index"), rel.get("object_index")
        if si is None or oi is None or not (0 <= si < n) or not (0 <= oi < n):
            continue
        from_name, from_type, from_scope = indexed[si]
        to_name, to_type, to_scope = indexed[oi]
        relation = rel["relation"]

        conflict = await detect_contradiction(from_name, from_type, from_scope, relation, to_name)
        if conflict:
            logger.warning(
                "Contradiction: %s -[%s]-> %s conflicts with existing %s → skipping",
                from_name, relation, to_name, conflict,
            )
            continue

        await create_entity_relation(
            from_name=from_name, from_type=from_type, from_scope=from_scope,
            to_name=to_name, to_type=to_type, to_scope=to_scope,
            relation=relation,
        )
        rel_count += 1

    await ensure_user_hub(user_id)
    await run_inference(f"user_{user_id}")

    return {
        "memories_stored": stored_count,
        "memories_skipped": 0,
        "memories_updated": 0,
        "relationships_merged": rel_count,
    }
