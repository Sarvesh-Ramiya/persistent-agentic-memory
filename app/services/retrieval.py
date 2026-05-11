from app.services.embedding import embed
from app.services.memory_store import vector_search, graph_hop, fetch_triples
from app.services.reranker import rerank
from app.services.graph_reasoner import reason

RELEVANCE_THRESHOLD = 0.40

_META_PATTERNS = [
    "are you", "what are you", "who are you",
    "what model", "which model", "what llm", "which llm",
    "what version", "how do you work", "how are you built",
    "underlying model", "what technology", "built with",
    "powered by", "your architecture", "your training",
    "do you have feelings", "are you sentient", "are you conscious",
]


def _is_meta_query(query: str) -> bool:
    q = query.lower().strip()
    return any(p in q for p in _META_PATTERNS)


def _entity_text(node: dict) -> str:
    return f"{node['entity_type']}: {node['name']}"


def _format_triples(triples: list[dict]) -> str:
    lines = []
    for t in triples:
        suffix = " [inferred]" if t.get("inferred") else ""
        lines.append(
            f"{t['subject']} ({t['subject_type']}) "
            f"→ {t['relation']} → "
            f"{t['object']} ({t['object_type']})"
            f"{suffix}"
        )
    return "\n".join(lines)


async def retrieve_context(query: str, user_id: str) -> tuple[str, list[dict]]:
    if _is_meta_query(query):
        return "", []

    user_scope = f"user_{user_id}"
    query_vec = embed(query)

    candidates = await vector_search(query_vec, user_scope, top_k=20)
    if not candidates or candidates[0].get("score", 0.0) < RELEVANCE_THRESHOLD:
        # Still run reasoning even with no vector hits — hub traversal may find direct answers
        reasoning_ctx, extra_nodes = await reason(query, user_id, user_scope, [])
        if extra_nodes:
            top_ids = [n["id"] for n in extra_nodes[:10]]
            triples = await fetch_triples(top_ids, user_scope)
            parts = []
            if reasoning_ctx:
                parts.append(f"[Symbolic reasoning]\n{reasoning_ctx}")
            if triples:
                parts.append(_format_triples(triples))
            return "\n\n".join(parts) if parts else "", extra_nodes
        return "", []

    for c in candidates:
        c["content"] = _entity_text(c)
    relevant = rerank(query, candidates)
    if not relevant:
        return "", []

    # ── Neuro-Symbolic reasoning ──────────────────────────────────────────────
    # Neural: intent detected from query text
    # Symbolic: directed traversal + path finding over the graph
    reasoning_ctx, extra_nodes = await reason(query, user_id, user_scope, relevant[:5])

    # ── Graph hop from vector search seeds ───────────────────────────────────
    seen_ids: set[str] = set()
    all_nodes: list[dict] = []

    # Seed with reasoning-found nodes first (higher priority)
    for node in extra_nodes:
        nid = node["id"]
        if nid not in seen_ids:
            seen_ids.add(nid)
            all_nodes.append(node)

    for candidate in relevant[:10]:
        nid = candidate["id"]
        if nid not in seen_ids:
            seen_ids.add(nid)
            all_nodes.append(candidate)

        neighbors = await graph_hop(nid, user_scope)
        for nb in neighbors:
            if nb["id"] not in seen_ids:
                seen_ids.add(nb["id"])
                nb["score"] = candidate.get("score", 0.5) * 0.8
                all_nodes.append(nb)

    all_nodes.sort(key=lambda n: n.get("score", 0.0), reverse=True)
    top_nodes = all_nodes[:20]

    top_ids = [n["id"] for n in top_nodes]
    triples = await fetch_triples(top_ids, user_scope)

    # ── Format context: reasoning block + graph triples ───────────────────────
    parts: list[str] = []

    if reasoning_ctx:
        parts.append(f"[Symbolic reasoning]\n{reasoning_ctx}")

    if triples:
        parts.append(_format_triples(triples))
    elif top_nodes:
        parts.append("\n".join(f"{n['entity_type']}: {n['name']}" for n in top_nodes))

    context = "\n\n".join(parts)
    return context, top_nodes
