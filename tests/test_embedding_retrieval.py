import json

import numpy as np
import pytest

from embedding_retrieval import VectorKnowledgeBase
from rag_core import KnowledgeDocument
from rag_pipeline import (
    RAGRetriever, RetrievalConfig, split_subquestions,
)


class FakeEncoder:
    name = "fake-encoder"
    fingerprint = "fake-fingerprint-v1"

    def __init__(self):
        self.document_calls = 0
        self.query_calls = 0

    def _encode(self, text):
        has_price = "价格" in text
        has_shipping = "发货" in text
        if has_price and has_shipping:
            return np.array([0.995, 0.10, 0.02, 0.0], dtype=np.float32)
        if has_price:
            return np.array([1.0, 0.0, 0.01, 0.0], dtype=np.float32)
        if has_shipping:
            return np.array([0.0, 1.0, 0.01, 0.0], dtype=np.float32)
        if "售后" in text:
            return np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

    def encode_documents(self, texts):
        self.document_calls += len(texts)
        return np.stack([self._encode(text) for text in texts])

    def encode_queries(self, texts):
        self.query_calls += len(texts)
        return np.stack([self._encode(text) for text in texts])


def write_vector_kb(path):
    path.write_text(json.dumps({"documents": [
        {
            "id": "price",
            "title": "商品价格",
            "content": "标准版价格为2999元。",
            "source": "price",
        },
        {
            "id": "shipping",
            "title": "发货时间",
            "content": "付款后48小时内发货。",
            "source": "shipping",
        },
        {
            "id": "other",
            "title": "售后网点",
            "content": "线下服务网点覆盖320个城市。",
            "source": "other",
        },
    ]}, ensure_ascii=False), encoding="utf-8")


def test_vector_retrieval_uses_multiple_documents_when_enabled(tmp_path):
    path = tmp_path / "kb.json"
    write_vector_kb(path)
    encoder = FakeEncoder()
    common = dict(
        backend="embedding",
        title_only=False,
        top_k=2,
        min_score=0.5,
        per_subquery_k=2,
        embedding_cache_dir=tmp_path / "cache",
    )
    query = "价格是多少，什么时候发货？"

    whole = RAGRetriever(
        path, RetrievalConfig(split_subquestions=False, **common),
        embedding_encoder=encoder,
    ).retrieve(query)
    split = RAGRetriever(
        path, RetrievalConfig(split_subquestions=True, **common),
        embedding_encoder=encoder,
    ).retrieve(query)

    assert [hit.document.id for hit in whole.hits] == ["price"]
    assert [hit.document.id for hit in split.hits] == ["price", "shipping"]
    assert split.backend == "embedding"
    assert split.subquestion_split is True
    assert split.subqueries == ("价格是多少", "什么时候发货")
    assert split.embedding_model == "fake-encoder"
    assert split.embedding_model_fingerprint == "fake-fingerprint-v1"


def test_vector_document_cache_is_reused(tmp_path):
    documents = [
        KnowledgeDocument("price", "商品价格", "标准版价格为2999元。", "price"),
        KnowledgeDocument("shipping", "发货时间", "付款后48小时内发货。", "shipping"),
    ]
    encoder = FakeEncoder()
    cache = tmp_path / "cache"
    first = VectorKnowledgeBase.from_documents(
        documents,
        encoder=encoder,
        title_only=False,
        knowledge_sha256="a" * 64,
        cache_dir=cache,
    )
    assert encoder.document_calls == 2
    assert len(first.search("价格", top_k=1, min_score=0.5)) == 1

    second = VectorKnowledgeBase.from_documents(
        documents,
        encoder=encoder,
        title_only=False,
        knowledge_sha256="a" * 64,
        cache_dir=cache,
    )
    assert encoder.document_calls == 2
    assert np.allclose(first._vectors, second._vectors)
    assert len(list(cache.glob("*.npz"))) == 1


def test_vector_retrieval_returns_no_evidence_below_threshold(tmp_path):
    path = tmp_path / "kb.json"
    write_vector_kb(path)
    retriever = RAGRetriever(
        path,
        RetrievalConfig(
            backend="embedding",
            title_only=False,
            min_score=0.5,
            embedding_cache_dir=tmp_path / "cache",
        ),
        embedding_encoder=FakeEncoder(),
    )
    result = retriever.retrieve("量子纠缠实验原理")
    assert not result.usable
    assert result.hits == ()


def test_subquestion_split_requires_multiple_question_signals():
    assert split_subquestions("价格是多少，什么时候发货？") == [
        "价格是多少", "什么时候发货",
    ]
    assert split_subquestions("可选颜色是月岩白，深空灰") == [
        "可选颜色是月岩白，深空灰",
    ]
    assert split_subquestions("宠物模式能避让多远，最多共享给几位家庭成员？") == [
        "宠物模式能避让多远", "最多共享给几位家庭成员",
    ]


def test_embedding_uses_backend_specific_default_threshold():
    assert RetrievalConfig(backend="tfidf").effective_min_score == 0.08
    assert RetrievalConfig(backend="embedding").effective_min_score == 0.45
    assert RetrievalConfig(
        backend="embedding", min_score=0.5
    ).effective_min_score == 0.5


def test_near_threshold_vector_hit_requires_lexical_support(tmp_path):
    class RescueEncoder:
        name = "rescue-encoder"
        fingerprint = "rescue-fingerprint-v1"

        def encode_documents(self, texts):
            values = []
            for text in texts:
                if "标准版日常售价" in text:
                    values.append([0.405, 0.914, 0.0])
                elif "双十二优惠活动" in text:
                    values.append([1.0, 0.0, 0.0])
                else:
                    values.append([0.430, 0.903, 0.0])
            return np.asarray(values, dtype=np.float32)

        def encode_queries(self, texts):
            return np.tile(
                np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32),
                (len(texts), 1),
            )

    path = tmp_path / "kb.json"
    path.write_text(json.dumps({"documents": [
        {
            "id": "price",
            "title": "Z8标准版日常售价",
            "content": "Z8标准版日常售价是2999元。",
        },
        {
            "id": "promo",
            "title": "双十二优惠活动",
            "content": "活动期间Z8标准版到手价2599元。",
        },
        {
            "id": "noise",
            "title": "售后服务",
            "content": "线下网点覆盖320个城市。",
        },
    ]}, ensure_ascii=False), encoding="utf-8")
    query = "不赶活动的话，Z8标准版是多少钱"

    strict = RAGRetriever(
        path,
        RetrievalConfig(
            backend="embedding",
            title_only=False,
            embedding_lexical_rescue=False,
            embedding_cache_dir=None,
        ),
        embedding_encoder=RescueEncoder(),
    ).retrieve(query)
    rescued = RAGRetriever(
        path,
        RetrievalConfig(
            backend="embedding",
            title_only=False,
            embedding_lexical_rescue=True,
            embedding_cache_dir=None,
        ),
        embedding_encoder=RescueEncoder(),
    ).retrieve(query)

    assert [hit.document.id for hit in strict.hits] == ["promo"]
    assert [hit.document.id for hit in rescued.hits] == ["promo", "price"]
    assert rescued.lexical_rescue is True


@pytest.mark.parametrize("config", [
    {"backend": "other"},
    {"embedding_model_path": ""},
    {"embedding_device": ""},
    {"embedding_batch_size": 0},
    {"per_subquery_k": 0},
])
def test_invalid_embedding_config_is_rejected(config):
    with pytest.raises(ValueError):
        RetrievalConfig(**config)
