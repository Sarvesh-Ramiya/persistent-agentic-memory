from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from app.db.neo4j_client import init_driver, close_driver
from app.db.sqlite_client import init_db
from app.api.routes import router
from app.api.chat import router as chat_router
from app.services.embedding import get_embedding_model
from app.services.reranker import get_reranker


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_driver()
    await init_db()
    get_embedding_model()
    get_reranker()
    yield
    await close_driver()


app = FastAPI(title="Persistent Agentic Memory", lifespan=lifespan)
app.include_router(router)
app.include_router(chat_router)
app.mount("/static", StaticFiles(directory="app/static"), name="static")


@app.get("/")
async def serve_ui():
    return FileResponse("app/static/index.html")
