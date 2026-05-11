import asyncio
import logging
import httpx

logger = logging.getLogger(__name__)

_LINKABLE_TYPES = frozenset({"Organization", "Location", "Skill", "Topic", "Event"})
_WIKIDATA_URL = "https://www.wikidata.org/w/api.php"
_TIMEOUT = httpx.Timeout(4.0)


async def _lookup_entity(client: httpx.AsyncClient, entity: dict) -> dict:
    if entity.get("entity_type") not in _LINKABLE_TYPES:
        return entity
    name = entity.get("name", "")
    if not name:
        return entity
    try:
        resp = await client.get(
            _WIKIDATA_URL,
            params={
                "action": "wbsearchentities",
                "search": name,
                "language": "en",
                "format": "json",
                "limit": 1,
            },
        )
        data = resp.json()
        results = data.get("search", [])
        if results:
            hit = results[0]
            props = dict(entity.get("properties") or {})
            props["wikidata_qid"] = hit.get("id", "")
            props["wikidata_description"] = hit.get("description", "")
            return {**entity, "properties": props}
    except Exception:
        logger.warning("Wikidata lookup failed for entity '%s'", name)
    return entity


async def enrich_with_wikidata(entities: list[dict]) -> list[dict]:
    if not entities:
        return entities
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
            results = await asyncio.gather(
                *[_lookup_entity(client, e) for e in entities],
                return_exceptions=True,
            )
        enriched = []
        for original, result in zip(entities, results):
            if isinstance(result, Exception):
                enriched.append(original)
            else:
                enriched.append(result)
        return enriched
    except Exception:
        logger.warning("Wikidata enrichment failed entirely, returning original entities")
        return entities
