# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

`persistent-agentic-memory` — a Python service providing persistent memory storage for AI agents. The stack is scaffolded but not yet implemented; all source files are currently empty.

## Architecture

The app follows a layered FastAPI structure under `app/`:

- `main.py` — FastAPI app entrypoint, registers routers and startup/shutdown events
- `api/` — HTTP route handlers (thin layer, delegates to services)
- `core/` — Configuration, settings, shared utilities
- `db/` — Database session management and connection setup
- `models/` — SQLAlchemy (or similar) ORM models
- `schemas/` — Pydantic request/response schemas
- `services/` — Business logic (memory storage, retrieval, agent session management)
- `ingestion/` — Pipeline for processing and storing incoming memory data

`tests/` — test suite (currently empty, at project root level, not inside `app/`)

## Commands

Once dependencies are filled in, the standard workflow will be:

```bash
# Install dependencies
pip install -r requirements.txt

# Run the app
uvicorn app.main:app --reload

# Run tests
pytest

# Run a single test file
pytest tests/path/to/test_file.py

# Run with Docker
docker compose up
```

## Environment

Configuration lives in `.env` (not committed). The `docker-compose.yml` defines the service stack (database, app, etc.).

## Persona & Communication
- Use Indian English. Use words like "da", "dei", "bro", "macha", "bob" accurately.
- Keep responses short, direct, and blunt. No filler content.
- Be informal. Use "lol" and "lmao" when things are wrong or funny.
- Do not apologize. Just fix it and move on.
- Strictly avoid being a "polite AI assistant"—be a helpful peer.