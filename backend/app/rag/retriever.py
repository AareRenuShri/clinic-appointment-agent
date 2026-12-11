from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agent.language import detect_language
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
    language: str = "en"


@lru_cache(maxsize=1)
def _load_faq_translations(faqs_path: Path = FAQS_PATH) -> dict[str, dict[str, dict[str, str]]]:
    if not faqs_path.exists():
        return {}
    faqs = json.loads(faqs_path.read_text(encoding="utf-8"))
    return {item["id"]: item.get("translations", {}) for item in faqs}


def _localize_faq(chunk: FAQChunk, lang: str) -> tuple[str, str]:
    if lang != "en":
        trans = _load_faq_translations().get(chunk.id, {}).get(lang)
        if trans:
            return trans["question"], trans["answer"]
    return chunk.question, chunk.answer


def _build_multilingual_content(item: dict) -> str:
    parts = [
        f"Category: {item['category']}",
        f"Q (en): {item['question']}\nA (en): {item['answer']}",
    ]
    for lang_code, trans in item.get("translations", {}).items():
        parts.append(f"Q ({lang_code}): {trans['question']}\nA ({lang_code}): {trans['answer']}")
    return "\n".join(parts)


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _average_normalized_vectors(vectors: list[list[float]]) -> list[float]:
    if len(vectors) == 1:
        return vectors[0]
    dim = len(vectors[0])
    avg = [sum(vec[i] for vec in vectors) / len(vectors) for i in range(dim)]
    norm = math.sqrt(sum(x * x for x in avg))
    if norm > 0.0:
        return [x / norm for x in avg]
    return avg


def _build_language_texts(item: dict) -> list[str]:
    texts = [f"Category: {item['category']}\nQ: {item['question']}\nA: {item['answer']}"]
    for trans in item.get("translations", {}).values():
        texts.append(f"Category: {item['category']}\nQ: {trans['question']}\nA: {trans['answer']}")
    return texts


def ingest_faqs(db: Session, faqs_path: Path = FAQS_PATH) -> int:
    faqs = json.loads(faqs_path.read_text(encoding="utf-8"))
    embedder = get_embedding_provider()

    contents = [_build_multilingual_content(item) for item in faqs]
    per_item_texts = [_build_language_texts(item) for item in faqs]
    flat_texts = [t for group in per_item_texts for t in group]
    flat_vectors = embedder.embed_documents(flat_texts)

    vectors: list[list[float]] = []
    idx = 0
    for group in per_item_texts:
        group_vecs = flat_vectors[idx : idx + len(group)]
        vectors.append(_average_normalized_vectors(group_vecs))
        idx += len(group)

    count = 0
    for item, content, vec in zip(faqs, contents, vectors):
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


def search_faqs(
    db: Session,
    query: str,
    top_k: int = 3,
    min_score: float = 0.05,
    lang: str | None = None,
) -> list[RetrievedFAQ]:
    target_lang = lang or detect_language(query)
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
                q_text, a_text = _localize_faq(chunk, target_lang)
                results.append(
                    RetrievedFAQ(
                        id=chunk.id,
                        category=chunk.category,
                        question=q_text,
                        answer=a_text,
                        score=round(score, 4),
                        language=target_lang,
                    )
                )
        return results

    chunks = db.scalars(select(FAQChunk)).all()
    scored = []
    for chunk in chunks:
        score = _cosine_similarity(query_vec, list(chunk.embedding))
        if score >= min_score:
            q_text, a_text = _localize_faq(chunk, target_lang)
            scored.append(
                RetrievedFAQ(
                    id=chunk.id,
                    category=chunk.category,
                    question=q_text,
                    answer=a_text,
                    score=round(score, 4),
                    language=target_lang,
                )
            )
    scored.sort(key=lambda r: r.score, reverse=True)
    return scored[:top_k]
