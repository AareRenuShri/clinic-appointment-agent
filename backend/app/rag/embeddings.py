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
        cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        words = [w for w in cleaned.split() if len(w) > 1]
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


def get_embedding_provider() -> EmbeddingProvider:
    settings = get_settings()
    use_openai = (
        settings.llm_provider == "openai"
        or (settings.llm_provider == "auto" and bool(settings.openai_api_key))
    )
    if use_openai and settings.openai_api_key:
        return OpenAIEmbeddingAdapter(
            api_key=settings.openai_api_key,
            model=settings.openai_embedding_model,
            dim=settings.embedding_dim,
        )
    return LocalHashEmbeddings(dim=settings.embedding_dim)
