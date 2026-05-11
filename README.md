# Persistent Agentic Memory

A graph-augmented persistent memory layer for AI agents. Extracts structured knowledge from conversations and social profiles, stores it as a typed knowledge graph in Neo4j, and retrieves rich context via hybrid vector + graph search on every query.

## Architecture

```
                        ┌─────────────────────────────────────┐
                        │           FastAPI Service             │
                        │                                       │
         /ingest  ──►   │  Extraction → Embed → Store          │
         /chat    ──►   │  Embed → VectorSearch → GraphHop     │  ──► Claude
         /connect ──►   │  TemplateParser → Rebel → Store      │
                        └──────────────┬──────────────────────-┘
                                       │
                          ┌────────────▼────────────┐
                          │   Neo4j 5 (Graph DB)     │
                          │                          │
                          │  (:Entity)               │
                          │   name, entity_type,     │
                          │   scope, embedding,      │
                          │   wikidata_qid           │
                          │                          │
                          │  -[:RELATED_TO           │
                          │    {relation}]->         │
                          └──────────────────────────┘
```

### Ingestion Pipeline

```
Text input
   │
   ├─► Claude tool_use (extract_entities)     ← for chat / manual ingest
   │       │
   │       ▼
   │   Ontology validation                    ← rejects invalid (type, rel, type) triplets
   │       │
   │       ▼
   │   Wikidata entity linking                ← adds QID to global entities (parallel)
   │       │
   └──────-┤
           │
   ├─► Template parser                        ← for GitHub (deterministic, zero LLM)
   │
   ├─► Haiku synthesis + Rebel extraction     ← for Reddit (ML model, no prompting)
   │
   ▼
sentence-transformers embed ("{entity_type}: {name}")
   │
   ▼
Neo4j MERGE on (name, entity_type, scope)     ← deduplication is free
```

### Retrieval Pipeline

```
User query
   │
   ▼
Embed query
   │
   ▼
Vector search (entity_embedding_index, cosine, top-10)
   │
   ▼
Graph hop 1-2 hops from seed nodes            ← symbolic reasoning layer
   │
   ▼
Cross-encoder reranking (ms-marco-MiniLM)
   │
   ▼
Fetch directed triples for top nodes
   │
   ▼
Format as "Subject (Type) → RELATION → Object (Type)"
   │
   ▼
Inject into Claude system prompt
```

### Knowledge Graph Schema

**Node label:** `Entity`

**Entity types:** `User` · `Person` · `Organization` · `Location` · `Skill` · `Topic` · `Project` · `Event` · `Concept`

**Scope:** `user_{user_id}` (private) or `global` (shared across users)

**Relations (typed, UPPER_SNAKE_CASE):**
`WORKS_AT` · `HAS_SKILL` · `LOCATED_IN` · `LIVES_IN` · `INTERESTED_IN` · `WORKED_ON` · `ATTENDED` · `FOUNDED` · `USES` · `AUTHORED` · `KNOWS` · `PART_OF` · `RELATED_TO`

**Ontology constraints:** Every `(from_type, relation, to_type)` combination is validated before write. Invalid triplets are rejected at the pipeline level.

**Vector index:** `entity_embedding_index` — 384-dim cosine similarity on `all-MiniLM-L6-v2` embeddings.

### Central User Hub

Every user gets a gold `User` hub node (`entity_type="User"`, `name=user_id`). Social profile Person nodes connect directly to this hub:

```
User{sarvesh_01}
   ├─[HAS_GITHUB_PROFILE]──► Person{Sarvesh Ramiya}
   │                              ├─[HAS_SKILL]──► Skill{Python}
   │                              ├─[WORKS_AT]───► Organization{Anthropic}
   │                              └─[WORKED_ON]──► Project{persistent-agentic-memory}
   └─[HAS_REDDIT_PROFILE]──► Person{u/sarvesh}
                                  └─[INTERESTED_IN]──► Topic{MachineLearning}
```

## Stack

| Component | Technology |
|---|---|
| API | FastAPI (async) |
| Graph DB | Neo4j 5 Community |
| LLM | Claude Sonnet 4.6 (extraction, chat) · Claude Haiku 4.5 (synthesis) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (384-dim, local) |
| Relation Extraction | `Babelscape/rebel-large` (Rebel, local) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` (local) |
| Entity Linking | Wikidata API (free, no auth) |
| Session Logging | SQLite via aiosqlite |
| Container | Docker Compose |

## KG Construction Strategy

This project deliberately avoids pure prompt engineering for KG construction:

| Source | Method |
|---|---|
| GitHub profiles | **Deterministic template parser** — languages → Skill, repos → Project, company → Organization. Zero LLM. |
| Reddit profiles | **Haiku synthesis** (raw → narrative) + **Rebel** (narrative → typed triplets). No Claude extraction. |
| Chat / manual ingest | **Claude tool_use** with forced structured output + user identity context |
| All sources | **Ontology validation** rejects structurally invalid triplets before storage |
| Global entities | **Wikidata linking** adds canonical QIDs (parallel API calls, non-blocking) |

## API

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/ingest` | Store memories from text |
| `POST` | `/chat` | Chat with memory-augmented Claude |
| `POST` | `/query` | Raw context retrieval |
| `GET` | `/graph/{user_id}` | Fetch full graph (nodes + edges) |
| `DELETE` | `/graph/{user_id}` | Clear user graph |
| `GET` | `/insights/{user_id}` | Interaction signals + style hints |
| `POST` | `/connect/github/{user_id}` | Link GitHub profile |
| `POST` | `/connect/reddit/{user_id}` | Link Reddit profile |
| `POST` | `/enrich/{user_id}/preview` | Web enrich preview (no write) |
| `POST` | `/enrich/{user_id}/confirm` | Confirm and store enriched entities |
| `POST` | `/admin/deduplicate/{user_id}` | Cosine-similarity deduplication pass |
| `GET` | `/health` | Neo4j connectivity check |

## Setup

**1. Clone and configure**
```bash
git clone https://github.com/Sarvesh-Ramiya/persistent-agentic-memory
cd persistent-agentic-memory
cp .env.example .env   # fill in your keys
```

**.env**
```
NEO4J_URI=bolt://neo4j:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=password123
ANTHROPIC_API_KEY=sk-ant-...
```

**2. Build and run**
```bash
docker compose build   # downloads ~2GB of models on first build
docker compose up
```

The first build pre-bakes three models into the image:
- `all-MiniLM-L6-v2` (embeddings, ~80MB)
- `ms-marco-MiniLM-L-6-v2` (reranker, ~80MB)
- `Babelscape/rebel-large` (relation extraction, ~1.4GB)

**3. Open the UI**

Navigate to `http://localhost:8000`

**4. Verify**
```bash
curl http://localhost:8000/health
```

## UI

The web interface (served at `/`) has two tabs:

**Chat tab**
- Chat window with memory-augmented Claude responses
- Memory chips on each response showing which entities were used
- Profile connect panel: link GitHub and Reddit accounts
- Ingest bar: manually add facts to the knowledge graph
- Adaptive learning sidebar: interaction signals and style hints

**Graph tab**
- Full-page Cytoscape.js knowledge graph visualization
- Entity type color coding (User=gold, Person=blue, Org=green, Skill=purple, etc.)
- Click any node for detail panel
- Web enrich: preview extracted entities before committing to graph
- Clear graph button

## Design Decisions

**Why Neo4j over a vector DB?**
Pure vector search retrieves semantically similar nodes but misses relational reasoning. If the graph knows `Sarvesh WORKS_AT Anthropic` and `Anthropic LOCATED_IN San Francisco`, graph traversal surfaces San Francisco when asked about Sarvesh's location — vector search alone cannot do this.

**Why Rebel over prompting for Reddit?**
Rebel (`Babelscape/rebel-large`) is a seq2seq model trained on Wikipedia + Wikidata triplet extraction. For biographical text it produces deterministic, consistent relation types without prompt sensitivity. Claude is reserved for genuinely unstructured conversational text.

**Why template parsing for GitHub?**
GitHub's API already returns structured data. Sending it to an LLM wastes tokens and introduces nondeterminism. Language → Skill, company → Organization, repo → Project are unambiguous mappings.

**Why dual-scope (user vs global)?**
Personal facts (`Sarvesh WORKS_AT Anthropic`) should be private. Well-known entities (`Anthropic LOCATED_IN San Francisco`) are shared across all users so they're only stored once and retrieved for anyone who has a connection to them.

**Why a User hub node?**
Without a central hub, ingesting from multiple sources (GitHub, Reddit, chat) creates disconnected components. The User hub ensures the graph is one connected component, enabling full graph traversal from any starting point.
