import logging
from neo4j import AsyncGraphDatabase, AsyncDriver
from app.core.config import settings

logger = logging.getLogger(__name__)

_driver: AsyncDriver | None = None


async def init_driver() -> None:
    global _driver
    _driver = AsyncGraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password),
    )
    await _driver.verify_connectivity()
    await _setup_schema()
    logger.info("Neo4j driver initialized")


async def close_driver() -> None:
    global _driver
    if _driver:
        await _driver.close()
        _driver = None


def get_driver() -> AsyncDriver:
    if _driver is None:
        raise RuntimeError("Neo4j driver not initialized")
    return _driver


async def _setup_schema() -> None:
    async with _driver.session() as session:
        # Drop old Memory schema if present
        try:
            await session.run("DROP CONSTRAINT memory_content_scope_unique IF EXISTS")
        except Exception:
            pass
        try:
            await session.run("DROP INDEX memory_embedding_index IF EXISTS")
        except Exception:
            pass

        # Entity uniqueness constraint: (name, entity_type, scope)
        await session.run("""
            CREATE CONSTRAINT entity_unique IF NOT EXISTS
            FOR (e:Entity) REQUIRE (e.name, e.entity_type, e.scope) IS UNIQUE
        """)

        # Vector index on entity embeddings
        await session.run("""
            CREATE VECTOR INDEX entity_embedding_index IF NOT EXISTS
            FOR (e:Entity) ON (e.embedding)
            OPTIONS {indexConfig: {
                `vector.dimensions`: 384,
                `vector.similarity_function`: 'cosine'
            }}
        """)
        logger.info("Neo4j schema ready")
