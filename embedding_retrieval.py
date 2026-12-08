"""Local embedding encoder and in-memory vector index."""
from __future__ import annotations

import hashlib
from pathlib import Path
import threading
from typing import Protocol, Sequence

import numpy as np

from rag_core import KnowledgeDocument, RetrievalHit


class EmbeddingEncoder(Protocol):
    name: str
    fingerprint: str

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        ...

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        ...


_ENCODER_LOCK = threading.Lock()
_ENCODER_CACHE: dict[tuple[str, str, str], "TransformersEmbeddingEncoder"] = {}


def _file_signature(path: Path) -> str:
    if not path.is_file():
        return "missing"
    stat = path.stat()
    return f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}"


class TransformersEmbeddingEncoder:
    """CLS-pooled BGE encoder using the project's existing transformers stack."""

    def __init__(
        self,
        model_path,
        *,
        device: str = "cpu",
        batch_size: int = 32,
        query_prefix: str = "",
        max_length: int = 512,
    ) -> None:
        if batch_size < 1:
            raise ValueError("embedding batch size must be positive")
        if max_length < 1:
            raise ValueError("embedding max length must be positive")
        self.model_path = Path(model_path).expanduser().resolve()
        if not self.model_path.is_dir():
            raise FileNotFoundError(
                f"embedding model directory does not exist: {self.model_path}"
            )
        self.device = device
        self.batch_size = int(batch_size)
        self.query_prefix = query_prefix
        self.max_length = int(max_length)
        self.name = self.model_path.name
        signature = "|".join((
            str(self.model_path),
            self.device,
            self.query_prefix,
            str(self.max_length),
            _file_signature(self.model_path / "config.json"),
            _file_signature(self.model_path / "model.safetensors"),
            _file_signature(self.model_path / "pytorch_model.bin"),
        ))
        self.fingerprint = hashlib.sha256(signature.encode("utf-8")).hexdigest()
        self._tokenizer = None
        self._model = None
        self._torch = None

    def _load(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoModel, AutoTokenizer

        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"CUDA is unavailable for embedding device {self.device}")
        self._tokenizer = AutoTokenizer.from_pretrained(
            str(self.model_path), local_files_only=True
        )
        self._model = AutoModel.from_pretrained(
            str(self.model_path),
            local_files_only=True,
            torch_dtype=torch.float32,
        ).eval().to(self.device)
        self._torch = torch

    def prepare(self) -> None:
        self._load()

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        self._load()
        torch = self._torch
        batches: list[np.ndarray] = []
        for offset in range(0, len(texts), self.batch_size):
            batch = list(texts[offset:offset + self.batch_size])
            encoded = self._tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            with torch.inference_mode():
                hidden = self._model(**encoded).last_hidden_state
                vectors = hidden[:, 0]
                vectors = torch.nn.functional.normalize(vectors, p=2, dim=1)
            batches.append(vectors.detach().cpu().numpy().astype(np.float32, copy=False))
        return np.concatenate(batches, axis=0)

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts)

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        if self.query_prefix:
            texts = [self.query_prefix + text for text in texts]
        return self._encode(texts)


def get_transformers_encoder(
    model_path,
    *,
    device: str,
    batch_size: int,
    query_prefix: str,
) -> TransformersEmbeddingEncoder:
    resolved = str(Path(model_path).expanduser().resolve())
    key = (resolved, device, query_prefix)
    with _ENCODER_LOCK:
        encoder = _ENCODER_CACHE.get(key)
        if encoder is None:
            encoder = TransformersEmbeddingEncoder(
                resolved,
                device=device,
                batch_size=batch_size,
                query_prefix=query_prefix,
            )
            _ENCODER_CACHE[key] = encoder
        return encoder


class VectorKnowledgeBase:
    """A compact normalized-vector index for small local knowledge bases."""

    def __init__(
        self,
        documents: Sequence[KnowledgeDocument],
        encoder: EmbeddingEncoder,
        vectors: np.ndarray,
    ) -> None:
        self.documents = tuple(documents)
        self.encoder = encoder
        self._vectors = np.asarray(vectors, dtype=np.float32)
        if self._vectors.ndim != 2 or self._vectors.shape[0] != len(self.documents):
            raise ValueError("embedding matrix shape does not match document count")

    @classmethod
    def from_documents(
        cls,
        documents: Sequence[KnowledgeDocument],
        *,
        encoder: EmbeddingEncoder,
        title_only: bool,
        knowledge_sha256: str,
        cache_dir=None,
    ) -> "VectorKnowledgeBase":
        docs = tuple(documents)
        if not docs:
            raise ValueError("at least one document is required")
        texts = [
            doc.title if title_only else f"{doc.title}\n{doc.content}"
            for doc in docs
        ]
        cache_path = None
        if cache_dir is not None:
            cache_root = Path(cache_dir).expanduser().resolve()
            cache_root.mkdir(parents=True, exist_ok=True)
            key = hashlib.sha256("|".join((
                knowledge_sha256,
                encoder.fingerprint,
                "title" if title_only else "title-content",
                "v1",
            )).encode("utf-8")).hexdigest()
            cache_path = cache_root / f"{key}.npz"

        vectors = cls._load_cache(cache_path, docs) if cache_path is not None else None
        if vectors is None:
            vectors = encoder.encode_documents(texts)
            vectors = cls._normalize(vectors)
            if cache_path is not None:
                cls._write_cache(cache_path, docs, vectors)
        return cls(docs, encoder, vectors)

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2:
            raise ValueError("embedding output must be a two-dimensional matrix")
        if not np.isfinite(vectors).all():
            raise ValueError("embedding output contains non-finite values")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if np.any(norms <= 0):
            raise ValueError("embedding output contains a zero vector")
        return vectors / norms

    @staticmethod
    def _load_cache(
        cache_path: Path | None, documents: Sequence[KnowledgeDocument]
    ) -> np.ndarray | None:
        if cache_path is None or not cache_path.is_file():
            return None
        try:
            with np.load(cache_path, allow_pickle=False) as payload:
                ids = payload["ids"].tolist()
                vectors = payload["vectors"].astype(np.float32, copy=False)
        except (KeyError, OSError, ValueError):
            return None
        expected_ids = [document.id for document in documents]
        if ids != expected_ids:
            return None
        return VectorKnowledgeBase._normalize(vectors)

    @staticmethod
    def _write_cache(
        cache_path: Path,
        documents: Sequence[KnowledgeDocument],
        vectors: np.ndarray,
    ) -> None:
        temporary = cache_path.with_suffix(".tmp.npz")
        ids = np.asarray([document.id for document in documents])
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, ids=ids, vectors=vectors)
        temporary.replace(cache_path)

    def prepare(self) -> None:
        prepare = getattr(self.encoder, "prepare", None)
        if prepare is not None:
            prepare()

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> list[RetrievalHit]:
        return self.search_many(
            [query], top_k=top_k, min_score=min_score
        )[0]

    def search_many(
        self,
        queries: Sequence[str],
        *,
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> list[list[RetrievalHit]]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        normalized = [query.strip() for query in queries]
        if not normalized or any(not query for query in normalized):
            raise ValueError("queries must contain nonempty strings")
        query_vectors = self._normalize(self.encoder.encode_queries(normalized))
        if query_vectors.shape[1] != self._vectors.shape[1]:
            raise ValueError("query and document embedding dimensions differ")
        scores = query_vectors @ self._vectors.T
        results = []
        for row in scores:
            ranked = sorted(
                enumerate(row.tolist()),
                key=lambda item: item[1],
                reverse=True,
            )
            results.append([
                RetrievalHit(document=self.documents[index], score=score)
                for index, score in ranked[:top_k]
                if score > 0 and score >= min_score
            ])
        return results
