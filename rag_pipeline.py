"""Offline retrieval and answer orchestration, independent of model imports."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
import threading
import time
from typing import Callable

from embedding_retrieval import VectorKnowledgeBase, get_transformers_encoder
from rag_core import (
    EvidenceCard, KnowledgeBase, KnowledgeDocument, RetrievalHit, build_evidence_card,
)

REFUSAL = "当前知识库没有足够依据回答这个问题，请补充相关资料。"
ROOT = Path(__file__).resolve().parent
DEFAULT_EMBEDDING_MODEL = ROOT / "models/bge-small-zh-v1.5"
DEFAULT_EMBEDDING_CACHE = ROOT / "outputs/cache/retrieval_embeddings"
QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："
QUESTION_CUE = re.compile(
    r"多少|多久|多长|多大|多重|多远|多高|哪些|哪几|哪种|"
    r"几[个种次天秒位名人台件条元]|什么|何时|什么时候|是否|能否|怎么|为什么|吗"
)


def split_subquestions(query: str) -> list[str]:
    """Split explicit multi-question text while leaving ordinary lists intact."""
    normalized = query.strip()
    if not normalized:
        return []
    raw_parts = [
        part.strip(" \t\r\n，,。！？!?；;")
        for part in re.split(r"[，,。！？!?；;]+", normalized)
    ]
    parts = [part for part in raw_parts if part]
    if len(parts) <= 1:
        return [normalized]
    cue_count = sum(bool(QUESTION_CUE.search(part)) for part in parts)
    return parts if cue_count >= 2 else [normalized]


def _char_bigrams(text: str) -> set[str]:
    normalized = re.sub(r"\W+", "", text.casefold())
    return {normalized[index:index + 2] for index in range(len(normalized) - 1)}


def _has_lexical_support(
    query: str,
    document: KnowledgeDocument,
    *,
    title_only: bool,
    min_shared_bigrams: int,
) -> bool:
    query_grams = _char_bigrams(query)
    if not query_grams:
        return False
    document_text = (
        document.title
        if title_only
        else f"{document.title}{document.content}"
    )
    required = min(min_shared_bigrams, len(query_grams))
    return len(query_grams & _char_bigrams(document_text)) >= required


@dataclass(frozen=True)
class RetrievalConfig:
    top_k: int = 3
    min_score: float | None = None
    max_evidence_chars: int = 900
    min_shared_bigrams: int = 2
    title_only: bool = True
    backend: str = "tfidf"
    embedding_model_path: str = str(DEFAULT_EMBEDDING_MODEL)
    embedding_device: str = "cpu"
    embedding_batch_size: int = 32
    embedding_query_prefix: str = QUERY_INSTRUCTION
    embedding_cache_dir: str = str(DEFAULT_EMBEDDING_CACHE)
    split_subquestions: bool = False
    per_subquery_k: int = 3
    embedding_lexical_rescue: bool = True

    def __post_init__(self):
        if self.top_k < 1:
            raise ValueError("top_k must be positive")
        if self.min_score is not None and not 0 <= self.min_score <= 1:
            raise ValueError("min_score must be between 0 and 1")
        if self.max_evidence_chars < 1:
            raise ValueError("max_evidence_chars must be positive")
        if self.min_shared_bigrams < 1:
            raise ValueError("min_shared_bigrams must be positive")
        if self.backend not in {"tfidf", "embedding"}:
            raise ValueError("backend must be 'tfidf' or 'embedding'")
        if not str(self.embedding_model_path).strip():
            raise ValueError("embedding_model_path must not be empty")
        if not self.embedding_device.strip():
            raise ValueError("embedding_device must not be empty")
        if self.embedding_batch_size < 1:
            raise ValueError("embedding_batch_size must be positive")
        if self.per_subquery_k < 1:
            raise ValueError("per_subquery_k must be positive")

    @property
    def effective_min_score(self) -> float:
        if self.min_score is not None:
            return self.min_score
        return 0.08 if self.backend == "tfidf" else 0.45

    @property
    def embedding_rescue_min_score(self) -> float:
        return max(0.0, self.effective_min_score - 0.05)


@dataclass(frozen=True)
class RetrievalResult:
    query: str
    hits: tuple[RetrievalHit, ...]
    evidence: EvidenceCard
    knowledge_path: str
    knowledge_sha256: str
    retrieval_ms: float
    backend: str = "tfidf"
    subquestion_split: bool = False
    subqueries: tuple[str, ...] = ()
    min_score: float = 0.08
    embedding_model: str | None = None
    embedding_model_fingerprint: str | None = None
    lexical_rescue: bool = False

    @property
    def usable(self):
        return bool(self.evidence.text.strip() and self.evidence.citations)

    def to_dict(self):
        return {
            "query": self.query,
            "knowledge_path": self.knowledge_path,
            "knowledge_sha256": self.knowledge_sha256,
            "retrieval_ms": self.retrieval_ms,
            "backend": self.backend,
            "subquestion_split": self.subquestion_split,
            "subqueries": list(self.subqueries),
            "min_score": self.min_score,
            "embedding_model": self.embedding_model,
            "embedding_model_fingerprint": self.embedding_model_fingerprint,
            "lexical_rescue": self.lexical_rescue,
            "usable": self.usable,
            "hits": [
                {"document_id": h.document.id,
                 "topic_id": h.document.topic_id or h.document.id,
                 "title": h.document.title,
                 "source": h.document.source, "score": h.score}
                for h in self.hits
            ],
            "evidence": self.evidence.text,
            "citations": [asdict(c) for c in self.evidence.citations],
        }


class RAGRetriever:
    """Rebuild the tiny offline index when knowledge file contents change."""

    def __init__(
        self,
        knowledge_path,
        config: RetrievalConfig | None = None,
        *,
        embedding_encoder=None,
    ):
        self.path = Path(knowledge_path).expanduser().resolve()
        self.config = config or RetrievalConfig()
        self._knowledge_base = None
        self._sha256 = ""
        self._embedding_encoder = embedding_encoder
        self._reload_lock = threading.Lock()

    def _reload(self):
        raw = self.path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest == self._sha256:
            return
        payload = json.loads(raw)
        items = payload.get("documents") if isinstance(payload, dict) else None
        if not isinstance(items, list) or not items:
            raise ValueError("knowledge JSON must contain a nonempty documents list")
        documents, seen = [], set()
        for index, item in enumerate(items):
            if not isinstance(item, dict):
                raise ValueError(f"document {index} must be an object")
            for field in ("id", "title", "content"):
                if not isinstance(item.get(field), str) or not item[field].strip():
                    raise ValueError(f"document {index}: {field} must be a nonempty string")
            identity = item["id"].strip()
            if identity in seen:
                raise ValueError(f"duplicate document id: {identity}")
            seen.add(identity)
            if not isinstance(item.get("source", ""), str):
                raise ValueError(f"document {index}: source must be a string")
            documents.append(KnowledgeDocument(
                identity, item["title"].strip(), item["content"].strip(),
                item.get("source", "").strip(),
                str(item.get("topic_id", identity)).strip() or identity,
            ))
        if self.config.backend == "tfidf":
            knowledge_base = KnowledgeBase.from_documents(
                documents, title_only=self.config.title_only
            )
        else:
            if self._embedding_encoder is None:
                self._embedding_encoder = get_transformers_encoder(
                    self.config.embedding_model_path,
                    device=self.config.embedding_device,
                    batch_size=self.config.embedding_batch_size,
                    query_prefix=self.config.embedding_query_prefix,
                )
            knowledge_base = VectorKnowledgeBase.from_documents(
                documents,
                encoder=self._embedding_encoder,
                title_only=self.config.title_only,
                knowledge_sha256=digest,
                cache_dir=self.config.embedding_cache_dir,
            )
        # Commit both only after parsing and indexing succeed.
        self._knowledge_base = knowledge_base
        self._sha256 = digest

    def prepare(self):
        with self._reload_lock:
            self._reload()
            prepare = getattr(self._knowledge_base, "prepare", None)
            if prepare is not None:
                prepare()

    def _search_embedding(self, query: str):
        subqueries = (
            split_subquestions(query)
            if self.config.split_subquestions
            else [query.strip()]
        )
        candidate_min_score = (
            self.config.embedding_rescue_min_score
            if self.config.embedding_lexical_rescue
            else self.config.effective_min_score
        )
        result_sets = self._knowledge_base.search_many(
            subqueries,
            top_k=max(self.config.per_subquery_k, self.config.top_k),
            min_score=candidate_min_score,
        )
        if self.config.embedding_lexical_rescue:
            filtered_sets = []
            for subquery, hits in zip(subqueries, result_sets):
                filtered_sets.append([
                    hit for hit in hits
                    if hit.score >= self.config.effective_min_score
                    or _has_lexical_support(
                        subquery,
                        hit.document,
                        title_only=self.config.title_only,
                        min_shared_bigrams=self.config.min_shared_bigrams,
                    )
                ])
            result_sets = filtered_sets
        if len(subqueries) == 1:
            return subqueries, result_sets[0]

        best_scores: dict[str, tuple[float, RetrievalHit]] = {}
        first_hits = []
        for hits in result_sets:
            if hits:
                first_hits.append(hits[0])
            for hit in hits:
                previous = best_scores.get(hit.document.id)
                if previous is None or hit.score > previous[0]:
                    best_scores[hit.document.id] = (hit.score, hit)
        selected = []
        seen = set()
        for hit in first_hits:
            if hit.document.id not in seen:
                selected.append(hit)
                seen.add(hit.document.id)
        for hit in sorted(
            (item[1] for item in best_scores.values()),
            key=lambda item: item.score,
            reverse=True,
        ):
            if len(selected) >= self.config.top_k:
                break
            if hit.document.id not in seen:
                selected.append(hit)
                seen.add(hit.document.id)
        return subqueries, selected[:self.config.top_k]

    def retrieve(self, query: str) -> RetrievalResult:
        if not query.strip():
            raise ValueError("query must not be empty")
        start = time.perf_counter()
        with self._reload_lock:
            self._reload()
        if self.config.backend == "embedding":
            subqueries, hits = self._search_embedding(query.strip())
            return RetrievalResult(
                query.strip(), tuple(hits),
                build_evidence_card(hits, max_chars=self.config.max_evidence_chars),
                str(self.path), self._sha256,
                (time.perf_counter() - start) * 1000,
                backend="embedding",
                subquestion_split=self.config.split_subquestions,
                subqueries=tuple(subqueries),
                min_score=self.config.effective_min_score,
                embedding_model=getattr(self._embedding_encoder, "name", None),
                embedding_model_fingerprint=getattr(
                    self._embedding_encoder, "fingerprint", None
                ),
                lexical_rescue=self.config.embedding_lexical_rescue,
            )

        candidates = self._knowledge_base.search(
            query,
            top_k=len(self._knowledge_base.documents),
            min_score=self.config.effective_min_score,
        )

        query_grams = _char_bigrams(query)
        # A TF-IDF query's unknown terms are dropped from its vector. A single
        # shared generic word such as “实验” can therefore look falsely strong.
        # Retain the old recall threshold, but require two distinct matching
        # bigrams for longer questions (one for a two-character query).
        required = min(self.config.min_shared_bigrams, len(query_grams))
        hits = tuple(
            h for h in candidates
            if query_grams and len(query_grams & _char_bigrams(
                h.document.title if self.config.title_only else
                h.document.title + h.document.content
            )) >= required
        )[:self.config.top_k]
        card = build_evidence_card(hits, max_chars=self.config.max_evidence_chars)
        return RetrievalResult(
            query.strip(), hits, card, str(self.path), self._sha256,
            (time.perf_counter() - start) * 1000,
            backend="tfidf",
            subqueries=(query.strip(),),
            min_score=self.config.effective_min_score,
        )


class RAGPipeline:
    """One synchronous owner calls the runtime; no background model threads."""

    def __init__(self, retriever: RAGRetriever, runtime):
        self.retriever = retriever
        self.runtime = runtime

    def answer(self, query: str, *, audio=None, on_chunk: Callable | None = None):
        return self.answer_retrieved(
            self.retriever.retrieve(query), audio=audio, on_chunk=on_chunk
        )

    def answer_retrieved(
        self, retrieval: RetrievalResult, *, audio=None, on_chunk: Callable | None = None
    ):
        result = {
            "query": retrieval.query,
            "retrieval": retrieval.to_dict(),
            "citations": [asdict(c) for c in retrieval.evidence.citations],
            "units": [],
        }
        if not retrieval.usable:
            return {**result, "status": "no_evidence", "text": REFUSAL,
                    "ended_naturally": True, "model_called": False}
        if self.runtime is None:
            raise RuntimeError("an answer runtime is required")
        text = []
        end_of_turn = False
        stream = self.runtime.stream_answer(
            query=retrieval.query, evidence=retrieval.evidence.text, audio=audio
        )
        try:
            for chunk in stream:
                if on_chunk is not None:
                    on_chunk(chunk)
                text.append(chunk.get("text") or "")
                end_of_turn = bool(chunk["end_of_turn"])
                # Audio goes to the consumer, never duplicated in JSON.
                result["units"].append({
                    k: v for k, v in chunk.items() if k != "audio"
                })
        finally:
            # Consumer failures must release the runtime's active session too.
            close = getattr(stream, "close", None)
            if close is not None:
                close()
        joined = "".join(text)
        status = "answered" if end_of_turn and joined.strip() else "incomplete"
        return {**result, "status": status, "text": joined,
                "ended_naturally": end_of_turn, "model_called": True}
