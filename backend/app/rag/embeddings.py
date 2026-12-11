from functools import lru_cache
import hashlib
import math
import re
from typing import Protocol

from app.config import get_settings


class EmbeddingProvider(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class LocalHashEmbeddings:
    """Deterministic 384-dim token + n-gram hash embeddings for offline/CI/demo RAG."""

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _tokenize(self, text: str) -> list[str]:
        # Keep Latin, Devanagari (Hindi), and Telugu characters including combining marks
        cleaned = re.sub(r"[^\w\s\u0900-\u097f\u0c00-\u0c7f]", " ", text.lower(), flags=re.UNICODE)
        words = [w for w in cleaned.split() if len(w) > 1 or any(ord(c) > 127 for c in w)]
        bigrams = [f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1)]
        trigrams = []
        for w in words:
            if len(w) >= 4:
                for i in range(len(w) - 2):
                    trigrams.append(f"c3_{w[i : i + 3]}")
        return words + bigrams + trigrams

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = self._tokenize(text)
        if not tokens:
            return vec

        for tok in tokens:
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            weight = 1.5 if "_" not in tok else 1.0
            if tok.startswith("c3_"):
                weight = 0.45
            vec[idx] += sign * weight

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


class OpenAIEmbeddingAdapter:
    """OpenAI text-embedding-3-small adapter sized to match pgvector column dim."""

    def __init__(self, api_key: str, model: str, dim: int = 384):
        from langchain_openai import OpenAIEmbeddings

        self._client = OpenAIEmbeddings(api_key=api_key, model=model, dimensions=dim)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._client.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._client.embed_query(text)


@lru_cache(maxsize=2)
def _load_sentence_transformer(model_name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


class MultilingualSentenceTransformerEmbeddings:
    """384-dim multilingual embeddings (e.g. paraphrase-multilingual-MiniLM-L12-v2) for EN/TE/HI RAG."""

    def __init__(self, model_name: str = "paraphrase-multilingual-MiniLM-L12-v2", dim: int = 384):
        self.model_name = model_name
        self.dim = dim
        self._model = _load_sentence_transformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(texts, normalize_embeddings=True)
        return [vec[: self.dim].tolist() for vec in vectors]

    def embed_query(self, text: str) -> list[float]:
        vec = self._model.encode([text], normalize_embeddings=True)[0]
        return vec[: self.dim].tolist()


def get_embedding_provider() -> EmbeddingProvider:
    settings = get_settings()
    provider = settings.embedding_provider.lower()

    if provider == "local":
        return LocalHashEmbeddings(dim=settings.embedding_dim)

    use_openai = (
        provider == "openai"
        or (
            provider == "auto"
            and settings.llm_provider in ("auto", "openai")
            and bool(settings.openai_api_key)
        )
    )
    if use_openai and settings.openai_api_key:
        return OpenAIEmbeddingAdapter(
            api_key=settings.openai_api_key,
            model=settings.openai_embedding_model,
            dim=settings.embedding_dim,
        )

    if provider == "multilingual":
        return MultilingualSentenceTransformerEmbeddings(
            model_name=settings.multilingual_embedding_model,
            dim=settings.embedding_dim,
        )

    if provider == "auto":
        try:
            return MultilingualSentenceTransformerEmbeddings(
                model_name=settings.multilingual_embedding_model,
                dim=settings.embedding_dim,
            )
        except Exception:
            # Graceful fallback when sentence-transformers or HuggingFace weights are unavailable offline
            return LocalHashEmbeddings(dim=settings.embedding_dim)

    return LocalHashEmbeddings(dim=settings.embedding_dim)
