"""
Neuro-Symbolic reasoning layer.

Neural: query intent detection (keyword-based, fast — no API call)
Symbolic: Cypher graph algorithms — directed traversal, forward-chain inference,
          contradiction detection, shortest path
"""
import logging
from app.db.neo4j_client import get_driver

logger = logging.getLogger(__name__)

# ── Inference rules ────────────────────────────────────────────────────────────
# A -[rel_a]-> B -[rel_b]-> C  implies  A -[inferred_rel]-> C
INFERENCE_RULES: list[tuple[str, str, str, str]] = [
    ("WORKS_AT",  "LOCATED_IN", "LOCATED_IN", "WORKS_AT→LOCATED_IN"),
    ("WORKS_AT",  "PART_OF",    "PART_OF",    "WORKS_AT→PART_OF"),
    ("ATTENDED",  "LOCATED_IN", "LOCATED_IN", "ATTENDED→LOCATED_IN"),
    ("LIVES_IN",  "PART_OF",    "PART_OF",    "LIVES_IN→PART_OF"),
    ("WORKED_ON", "USES",       "USES",       "WORKED_ON→USES"),
    ("HAS_SKILL", "PART_OF",    "INTERESTED_IN", "HAS_SKILL→PART_OF"),
]

# Single-valued relations — a subject is expected to have one value at a time.
# Used for contradiction detection.
EXCLUSIVE_RELATIONS: frozenset[str] = frozenset({"WORKS_AT", "LIVES_IN"})

# ── Intent detection ───────────────────────────────────────────────────────────
_INTENT_KEYWORDS: dict[str, list[str]] = {
    "WORKS_AT":      ["work", "job", "employ", "company", "profession", "role", "position", "occupation"],
    "HAS_SKILL":     ["skill", "know", "expertise", "proficient", "experience", "capable", "able"],
    "LOCATED_IN":    ["live", "location", "city", "where", "based", "country", "place", "reside"],
    "INTERESTED_IN": ["interest", "hobby", "like", "enjoy", "passionate", "fan", "follow", "care about"],
    "WORKED_ON":     ["project", "built", "created", "made", "developed", "shipped"],
    "ATTENDED":      ["school", "university", "college", "studied", "education", "degree", "graduate"],
}


def detect_query_intent(query: str) -> str | None:
    """
    Keyword-based intent detection — no API call, runs in microseconds.
    Returns a relation type (e.g. 'WORKS_AT') or None for general queries.
    """
    q = query.lower()
    scores = {
        rel: sum(1 for kw in keywords if kw in q)
        for rel, keywords in _INTENT_KEYWORDS.items()
    }
    best = max(scores, key=lambda r: scores[r])
    return best if scores[best] > 0 else None


# ── Inference engine ───────────────────────────────────────────────────────────
async def run_inference(user_scope: str) -> int:
    """
    Forward-chain all inference rules over the user's graph.
    New inferred edges are stored with {inferred: true, rule: <rule_name>}.
    Returns the number of new facts derived.
    """
    total = 0
    async with get_driver().session() as session:
        for rel_a, rel_b, inferred_rel, rule_name in INFERENCE_RULES:
            result = await session.run(
                """
                MATCH (a:Entity)-[r1:RELATED_TO]->(b:Entity)-[r2:RELATED_TO]->(c:Entity)
                WHERE r1.relation = $rel_a
                  AND r2.relation = $rel_b
                  AND a.scope = $scope
                  AND a <> c
                  AND NOT (a)-[:RELATED_TO {relation: $inferred_rel}]->(c)
                MERGE (a)-[r:RELATED_TO {relation: $inferred_rel}]->(c)
                ON CREATE SET r.inferred = true, r.rule = $rule_name
                RETURN count(r) AS created
                """,
                {
                    "rel_a": rel_a,
                    "rel_b": rel_b,
                    "inferred_rel": inferred_rel,
                    "rule_name": rule_name,
                    "scope": user_scope,
                },
            )
            record = await result.single()
            if record:
                n = record["created"]
                if n:
                    logger.info("Inference rule %s derived %d facts", rule_name, n)
                total += n
    return total


# ── Contradiction detection ────────────────────────────────────────────────────
async def detect_contradiction(
    from_name: str,
    from_type: str,
    from_scope: str,
    relation: str,
    to_name: str,
) -> str | None:
    """
    Check if (from -[relation]-> to) conflicts with an existing exclusive relation.
    Returns the name of the conflicting entity if found, else None.
    Only fires for EXCLUSIVE_RELATIONS (WORKS_AT, LIVES_IN).
    """
    if relation not in EXCLUSIVE_RELATIONS:
        return None
    async with get_driver().session() as session:
        result = await session.run(
            """
            MATCH (a:Entity {name: $from_name, entity_type: $from_type, scope: $from_scope})
                  -[r:RELATED_TO]->(existing:Entity)
            WHERE r.relation = $relation
              AND existing.name <> $to_name
              AND NOT coalesce(r.inferred, false)
            RETURN existing.name AS conflict
            LIMIT 1
            """,
            {
                "from_name": from_name,
                "from_type": from_type,
                "from_scope": from_scope,
                "relation": relation,
                "to_name": to_name,
            },
        )
        record = await result.single()
        return record["conflict"] if record else None


# ── Directed traversal ─────────────────────────────────────────────────────────
async def directed_traversal(
    user_id: str, user_scope: str, relation: str
) -> list[dict]:
    """
    Traverse from the User hub via a specific relation type.
    Returns direct hits and 2-hop inferences (e.g. hub→WORKS_AT→Org→LOCATED_IN→City).
    """
    results: list[dict] = []
    seen_ids: set[str] = set()

    async with get_driver().session() as session:
        # Direct: User hub -[relation]-> target
        direct = await session.run(
            """
            MATCH (hub:Entity {name: $user_id, entity_type: 'User', scope: $user_scope})
                  -[r:RELATED_TO]->(target:Entity)
            WHERE r.relation = $relation
            RETURN target.id AS id, target.name AS name,
                   target.entity_type AS entity_type, target.scope AS scope,
                   r.relation AS relation,
                   coalesce(r.inferred, false) AS inferred,
                   coalesce(r.rule, '') AS rule
            """,
            {"user_id": user_id, "user_scope": user_scope, "relation": relation},
        )
        async for rec in direct:
            node = dict(rec)
            node["score"] = 1.0
            results.append(node)
            seen_ids.add(node["id"])

        # 2-hop: User hub -[*]-> intermediate -[relation]-> target
        hop2 = await session.run(
            """
            MATCH (hub:Entity {name: $user_id, entity_type: 'User', scope: $user_scope})
                  -[r1:RELATED_TO]->(mid:Entity)
                  -[r2:RELATED_TO]->(target:Entity)
            WHERE r2.relation = $relation
              AND mid.scope  IN [$user_scope, 'global']
              AND target.scope IN [$user_scope, 'global']
            RETURN DISTINCT
                   target.id AS id, target.name AS name,
                   target.entity_type AS entity_type, target.scope AS scope,
                   r2.relation AS relation, true AS inferred,
                   r1.relation + ' → ' + r2.relation AS rule
            LIMIT 10
            """,
            {"user_id": user_id, "user_scope": user_scope, "relation": relation},
        )
        async for rec in hop2:
            node = dict(rec)
            if node["id"] not in seen_ids:
                node["score"] = 0.85
                results.append(node)
                seen_ids.add(node["id"])

    return results


# ── Shortest path ──────────────────────────────────────────────────────────────
async def find_path(
    start_name: str, end_name: str, user_scope: str
) -> list[dict]:
    """
    Shortest undirected path between two named entities (max 5 hops).
    Returns a list of step dicts: {from, from_type, relation, to, to_type}.
    """
    async with get_driver().session() as session:
        result = await session.run(
            """
            MATCH (a:Entity), (b:Entity)
            WHERE a.name = $start AND b.name = $end
              AND a.scope IN [$user_scope, 'global']
              AND b.scope IN [$user_scope, 'global']
            MATCH path = shortestPath((a)-[:RELATED_TO*1..5]-(b))
            RETURN
              [n IN nodes(path) | {name: n.name, type: n.entity_type}] AS path_nodes,
              [r IN relationships(path) | r.relation] AS path_relations
            LIMIT 1
            """,
            {"start": start_name, "end": end_name, "user_scope": user_scope},
        )
        record = await result.single()
        if not record:
            return []
        nodes = record["path_nodes"]
        rels  = record["path_relations"]
        return [
            {
                "from":      nodes[i]["name"],
                "from_type": nodes[i]["type"],
                "relation":  rel,
                "to":        nodes[i + 1]["name"],
                "to_type":   nodes[i + 1]["type"],
            }
            for i, rel in enumerate(rels)
        ]


# ── Main entry point ───────────────────────────────────────────────────────────
async def reason(
    query: str,
    user_id: str,
    user_scope: str,
    seed_nodes: list[dict],
) -> tuple[str, list[dict]]:
    """
    Neuro-symbolic reasoning over the query.

    Neural part : detect_query_intent() — maps natural language to relation type
    Symbolic part: directed_traversal() and find_path() — deterministic Cypher

    Returns:
        reasoning_context : str — structured reasoning block to prepend to Claude's context
        extra_nodes       : list[dict] — additional nodes to include in retrieval
    """
    intent = detect_query_intent(query)
    extra_nodes: list[dict] = []
    reasoning_parts: list[str] = []

    # ── Intent-directed traversal from User hub ──
    if intent:
        hub_results = await directed_traversal(user_id, user_scope, intent)
        if hub_results:
            direct   = [r for r in hub_results if not r.get("inferred")]
            inferred = [r for r in hub_results if r.get("inferred")]

            if direct:
                vals = ", ".join(f"{r['name']} ({r['entity_type']})" for r in direct)
                reasoning_parts.append(f"[Graph · {intent}] {vals}")
            if inferred:
                rule = inferred[0].get("rule", "multi-hop")
                vals = ", ".join(f"{r['name']} ({r['entity_type']})" for r in inferred)
                reasoning_parts.append(f"[Inferred · {rule}] {vals}")

            extra_nodes.extend(hub_results)

    # ── Path query detection ──
    q = query.lower()
    if any(p in q for p in ["related to", "connection between", "how does", "how is", "link between"]):
        seed_names = [n["name"] for n in seed_nodes[:2] if n.get("name")]
        if len(seed_names) >= 2:
            path = await find_path(seed_names[0], seed_names[1], user_scope)
            if path:
                path_str = " → ".join(
                    f"{s['from']} [{s['relation']}]" for s in path
                ) + f" → {path[-1]['to']}"
                reasoning_parts.append(f"[Shortest path] {path_str}")

    reasoning_context = "\n".join(reasoning_parts)
    return reasoning_context, extra_nodes
