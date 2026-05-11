import json as _json
from app.db.neo4j_client import get_driver
from app.models.memory import EntityNode


async def ensure_user_hub(user_id: str) -> str:
    """MERGE the central User hub node, return its name."""
    from app.services.embedding import embed_batch
    user_scope = f"user_{user_id}"
    embedding = embed_batch([f"User: {user_id}"])[0]
    node = EntityNode(
        name=user_id,
        entity_type="User",
        scope=user_scope,
        embedding=embedding,
        props={"user_id": user_id},
    )
    await store_entity(node)
    return user_id

_MERGE_ENTITY = """
MERGE (e:Entity {name: $name, entity_type: $entity_type, scope: $scope})
ON CREATE SET
    e.id         = $id,
    e.embedding  = $embedding,
    e.props      = $props,
    e.created_at = $created_at,
    e.updated_at = $updated_at
ON MATCH SET
    e.embedding  = $embedding,
    e.props      = $props,
    e.updated_at = $updated_at
RETURN e.id AS id
"""

_CREATE_RELATION = """
MATCH (a:Entity {name: $from_name, entity_type: $from_type, scope: $from_scope})
MATCH (b:Entity {name: $to_name,   entity_type: $to_type,   scope: $to_scope})
MERGE (a)-[r:RELATED_TO {relation: $relation}]->(b)
"""

_VECTOR_SEARCH = """
CALL db.index.vector.queryNodes('entity_embedding_index', $top_k, $query_embedding)
YIELD node, score
WHERE node.scope IN [$user_scope, 'global']
RETURN node.id          AS id,
       node.name        AS name,
       node.entity_type AS entity_type,
       node.scope       AS scope,
       node.props       AS props,
       score
ORDER BY score DESC
"""

# Returns neighbors + the directed relation label (direction may be either way)
_GRAPH_HOP = """
MATCH (start:Entity {id: $node_id})
CALL {
    WITH start
    MATCH (start)-[r:RELATED_TO]-(neighbor:Entity)
    WHERE neighbor.scope IN [$user_scope, 'global']
    RETURN neighbor, r.relation AS relation, 1.0 AS hop_score
}
RETURN DISTINCT
    neighbor.id          AS id,
    neighbor.name        AS name,
    neighbor.entity_type AS entity_type,
    neighbor.scope       AS scope,
    neighbor.props       AS props,
    relation,
    hop_score
LIMIT 20
"""

# Fetch directed triples for a set of entity ids — used for context formatting
_FETCH_TRIPLES = """
MATCH (a:Entity)-[r:RELATED_TO]->(b:Entity)
WHERE a.id IN $ids AND a.scope IN [$user_scope, 'global']
  AND b.scope IN [$user_scope, 'global']
RETURN a.name        AS subject,
       a.entity_type AS subject_type,
       r.relation    AS relation,
       b.name        AS object,
       b.entity_type AS object_type,
       coalesce(r.inferred, false) AS inferred
"""

_FETCH_GRAPH_NODES = """
MATCH (e:Entity)
WHERE e.scope IN [$user_scope, 'global']
RETURN e.id AS id, e.name AS name, e.entity_type AS entity_type,
       e.scope AS scope, e.props AS props
"""

_FETCH_GRAPH_EDGES = """
MATCH (a:Entity)-[r:RELATED_TO]->(b:Entity)
WHERE a.scope IN [$user_scope, 'global']
  AND b.scope IN [$user_scope, 'global']
RETURN a.id AS source, b.id AS target, r.relation AS label
"""


async def store_entity(node: EntityNode) -> str:
    async with get_driver().session() as session:
        result = await session.run(_MERGE_ENTITY, {
            "name":        node.name,
            "entity_type": node.entity_type,
            "scope":       node.scope,
            "id":          node.id,
            "embedding":   node.embedding,
            "props":       _json.dumps(node.props) if node.props else "{}",
            "created_at":  node.created_at.isoformat(),
            "updated_at":  node.updated_at.isoformat(),
        })
        record = await result.single()
        return record["id"]


_LINK_HUB_TO_PROFILE = """
MATCH (hub:Entity {name: $hub_name, entity_type: 'User', scope: $user_scope})
MATCH (profile:Entity {name: $profile_name, entity_type: 'Person'})
WHERE profile.scope IN [$user_scope, 'global']
MERGE (hub)-[r:RELATED_TO {relation: $relation}]->(profile)
"""


async def link_hub_to_profile(
    user_scope: str, hub_name: str, profile_name: str, relation: str
) -> None:
    async with get_driver().session() as session:
        await session.run(_LINK_HUB_TO_PROFILE, {
            "user_scope":   user_scope,
            "hub_name":     hub_name,
            "profile_name": profile_name,
            "relation":     relation,
        })


async def create_entity_relation(
    from_name: str, from_type: str, from_scope: str,
    to_name: str,   to_type: str,   to_scope: str,
    relation: str,
) -> None:
    async with get_driver().session() as session:
        await session.run(_CREATE_RELATION, {
            "from_name":  from_name,
            "from_type":  from_type,
            "from_scope": from_scope,
            "to_name":    to_name,
            "to_type":    to_type,
            "to_scope":   to_scope,
            "relation":   relation,
        })


async def vector_search(
    query_embedding: list[float],
    user_scope: str,
    top_k: int = 10,
) -> list[dict]:
    async with get_driver().session() as session:
        result = await session.run(_VECTOR_SEARCH, {
            "query_embedding": query_embedding,
            "user_scope":      user_scope,
            "top_k":           top_k,
        })
        return [dict(r) async for r in result]


async def graph_hop(node_id: str, user_scope: str) -> list[dict]:
    async with get_driver().session() as session:
        result = await session.run(_GRAPH_HOP, {
            "node_id":    node_id,
            "user_scope": user_scope,
        })
        return [dict(r) async for r in result]


async def fetch_triples(entity_ids: list[str], user_scope: str) -> list[dict]:
    async with get_driver().session() as session:
        result = await session.run(_FETCH_TRIPLES, {
            "ids":        entity_ids,
            "user_scope": user_scope,
        })
        return [dict(r) async for r in result]


async def fetch_graph(user_scope: str) -> dict:
    async with get_driver().session() as session:
        node_result = await session.run(_FETCH_GRAPH_NODES, {"user_scope": user_scope})
        nodes = [dict(r) async for r in node_result]

        edge_result = await session.run(_FETCH_GRAPH_EDGES, {"user_scope": user_scope})
        edges = [dict(r) async for r in edge_result]

    return {"nodes": nodes, "edges": edges}


async def fetch_all_by_scope(scope: str) -> list[dict]:
    async with get_driver().session() as session:
        result = await session.run(
            "MATCH (e:Entity {scope: $scope}) "
            "RETURN e.id AS id, e.name AS name, e.embedding AS embedding, e.created_at AS created_at",
            {"scope": scope},
        )
        return [dict(r) async for r in result]


async def delete_entity(node_id: str) -> None:
    async with get_driver().session() as session:
        await session.run("MATCH (e:Entity {id: $id}) DETACH DELETE e", {"id": node_id})


async def clear_user_graph(user_scope: str) -> int:
    async with get_driver().session() as session:
        cnt_res = await session.run(
            "MATCH (e:Entity) WHERE e.scope IN [$user_scope, 'global'] RETURN count(e) AS cnt",
            {"user_scope": user_scope},
        )
        record = await cnt_res.single()
        cnt = record["cnt"] if record else 0
        await session.run(
            "MATCH (e:Entity) WHERE e.scope IN [$user_scope, 'global'] DETACH DELETE e",
            {"user_scope": user_scope},
        )
        return cnt
