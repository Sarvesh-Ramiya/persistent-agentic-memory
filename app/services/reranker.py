import logging
from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)

# ms-marco cross-encoder: trained to score (query, passage) relevance jointly.
# Raw logits: positive = relevant, negative = not relevant.
_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_model: CrossEncoder | None = None

def get_reranker() -> CrossEncoder:
    global _model
    if _model is None:
        logger.info("Loading cross-encoder reranker...")
        _model = CrossEncoder(_MODEL_NAME, max_length=512)
        logger.info("Reranker loaded")
    return _model


def rerank(query: str, candidates: list[dict]) -> list[dict]:
    if not candidates:
        return []

    model = get_reranker()
    pairs = [(query, c["content"]) for c in candidates]
    scores = model.predict(pairs)  # raw logits — used for ordering only, not filtering

    scored = [
        dict(candidate) | {"rerank_score": float(score)}
        for candidate, score in zip(candidates, scores)
    ]
    scored.sort(key=lambda x: x["rerank_score"], reverse=True)
    return scored
