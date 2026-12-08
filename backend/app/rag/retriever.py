import json
import math
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import FAQChunk
from app.rag.embeddings import get_embedding_provider

FAQS_PATH = Path(__file__).parent / "faqs.json"


@dataclass
class RetrievedFAQ:
    id: str
    category: str
    question: str
    answer: str
    score: float


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def ingest_faqs(db: Session, faqs_path: Path = FAQS_PATH) -> int:
    faqs = json.loads(faqs_path.read_text(encoding="utf-8"))
    embedder = get_embedding_provider()

    texts = [f"Category: {item['category']}\nQ: {item['question']}\nA: {item['answer']}" for item in faqs]
    vectors = embedder.embed_documents(texts)

    count = 0
    for item, content, vec in zip(faqs, texts, vectors):
        existing = db.get(FAQChunk, item["id"])
        if existing:
            existing.category = item["category"]
            existing.question = item["question"]
            existing.answer = item["answer"]
            existing.content = content
            existing.embedding = vec
        else:
            db.add(
                FAQChunk(
                    id=item["id"],
                    category=item["category"],
                    question=item["question"],
                    answer=item["answer"],
                    content=content,
                    embedding=vec,
                )
            )
        count += 1
    db.commit()
    return count


def search_faqs(db: Session, query: str, top_k: int = 3, min_score: float = 0.05) -> list[RetrievedFAQ]:
    embedder = get_embedding_provider()
    query_vec = embedder.embed_query(query)

    dialect_name = db.bind.dialect.name if db.bind is not None else "sqlite"

    if dialect_name == "postgresql":
        distance_col = FAQChunk.embedding.cosine_distance(query_vec).label("distance")
        stmt = select(FAQChunk, distance_col).order_by(distance_col).limit(top_k)
        rows = db.execute(stmt).all()
        results = []
        for chunk, distance in rows:
            score = max(0.0, 1.0 - float(distance))
            if score >= min_score:
                results.append(
                    RetrievedFAQ(
                        id=chunk.id,
                        category=chunk.category,
                        question=chunk.question,
                        answer=chunk.answer,
                        score=round(score, 4),
                    )
                )
        return results

    chunks = db.scalars(select(FAQChunk)).all()
    scored = []
    for chunk in chunks:
        score = _cosine_similarity(query_vec, list(chunk.embedding))
        if score >= min_score:
            scored.append(
                RetrievedFAQ(
                    id=chunk.id,
                    category=chunk.category,
                    question=chunk.question,
                    answer=chunk.answer,
                    score=round(score, 4),
                )
            )
    scored.sort(key=lambda r: r.score, reverse=True)
    return scored[:top_k]
