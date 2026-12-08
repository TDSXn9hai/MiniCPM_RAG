"""Compare TF-IDF, whole-query embeddings and split-query embeddings."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag_pipeline import RAGRetriever, RetrievalConfig


MODES = (
    ("tfidf", "tfidf", False),
    ("embedding_whole", "embedding", False),
    ("embedding_split", "embedding", True),
)


def load_questions(paths):
    questions = []
    knowledge_paths = set()
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        knowledge = Path(payload["knowledge_path"])
        if not knowledge.is_absolute():
            knowledge = ROOT / knowledge
        knowledge_paths.add(knowledge.resolve())
        for question in payload["questions"]:
            questions.append({**question, "suite": payload["name"]})
    if len(knowledge_paths) != 1:
        raise ValueError("all question files must use the same knowledge base")
    return knowledge_paths.pop(), questions


def evaluate(name, backend, split, knowledge, questions, args):
    config = RetrievalConfig(
        top_k=args.top_k,
        min_score=args.min_score,
        title_only=False,
        backend=backend,
        embedding_model_path=str(args.embedding_model),
        embedding_device=args.embedding_device,
        embedding_batch_size=args.embedding_batch_size,
        split_subquestions=split,
        per_subquery_k=args.per_subquery_k,
        embedding_lexical_rescue=args.embedding_lexical_rescue,
    )
    retriever = RAGRetriever(knowledge, config)
    started = time.perf_counter()
    retriever.prepare()
    prepare_ms = (time.perf_counter() - started) * 1000
    rows = []
    for question in questions:
        started = time.perf_counter()
        result = retriever.retrieve(question["question"])
        retrieval_ms = (time.perf_counter() - started) * 1000
        ids = [hit.document.id for hit in result.hits]
        expected = [target["document_id"] for target in question["expected"]]
        matched = [document_id for document_id in expected if document_id in ids]
        rows.append({
            "suite": question["suite"],
            "question_id": question["id"],
            "question": question["question"],
            "expected_ids": expected,
            "retrieved_ids": ids,
            "matched_ids": matched,
            "target_count": len(expected),
            "hit_count": len(matched),
            "all_targets": len(matched) == len(expected),
            "subqueries": list(result.subqueries),
            "scores": [round(hit.score, 6) for hit in result.hits],
            "retrieval_ms": retrieval_ms,
        })
    times = [row["retrieval_ms"] for row in rows]
    encoder = getattr(retriever, "_embedding_encoder", None)
    return {
        "name": name,
        "backend": backend,
        "split_subquestions": split,
        "embedding_lexical_rescue": config.embedding_lexical_rescue,
        "effective_min_score": config.effective_min_score,
        "embedding_model": getattr(encoder, "name", None),
        "embedding_model_fingerprint": getattr(encoder, "fingerprint", None),
        "prepare_ms": prepare_ms,
        "questions": len(rows),
        "target_count": sum(row["target_count"] for row in rows),
        "hit_count": sum(row["hit_count"] for row in rows),
        "all_target_questions": sum(row["all_targets"] for row in rows),
        "mean_retrieval_ms": statistics.mean(times),
        "p95_retrieval_ms": sorted(times)[max(0, int(len(times) * 0.95) - 1)],
        "rows": rows,
    }


def render_markdown(results):
    embedding = next(
        (result for result in results if result["embedding_model"]), None
    )
    lines = [
        "# 检索后端对比",
        "",
        (
            f"向量模型：`{embedding['embedding_model']}`，"
            f"指纹：`{embedding['embedding_model_fingerprint']}`，"
            f"词法兜底：`{embedding['embedding_lexical_rescue']}`。"
            if embedding else ""
        ),
        "",
        "|模式|目标命中|全部目标命中题数|平均检索耗时|P95 检索耗时|",
        "|---|---:|---:|---:|---:|",
    ]
    for result in results:
        lines.append(
            f"|{result['name']}|{result['hit_count']}/{result['target_count']}|"
            f"{result['all_target_questions']}/{result['questions']}|"
            f"{result['mean_retrieval_ms']:.2f} ms|"
            f"{result['p95_retrieval_ms']:.2f} ms|"
        )
    lines += [
        "",
        "## 未命中的题目",
        "",
        "|模式|题目|目标|实际 Top-3|",
        "|---|---|---|---|",
    ]
    for result in results:
        for row in result["rows"]:
            if row["all_targets"]:
                continue
            lines.append(
                f"|{result['name']}|{row['question_id']}|"
                f"{', '.join(row['expected_ids'])}|"
                f"{', '.join(row['retrieved_ids']) or '—'}|"
            )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--questions", type=Path, action="append",
        default=None,
    )
    parser.add_argument("--embedding-model", type=Path,
                        default=ROOT / "models/bge-small-zh-v1.5")
    parser.add_argument("--embedding-device", default="cpu")
    parser.add_argument("--embedding-batch-size", type=int, default=32)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--per-subquery-k", type=int, default=3)
    parser.add_argument("--min-score", type=float, default=None)
    parser.add_argument(
        "--embedding-lexical-rescue",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    question_paths = args.questions or [
        ROOT / "tests/questions/ecommerce_robot_vacuum_40.json",
        ROOT / "tests/questions/ecommerce_robot_vacuum_composite_20.json",
    ]
    knowledge, questions = load_questions(question_paths)
    results = [
        evaluate(name, backend, split, knowledge, questions, args)
        for name, backend, split in MODES
    ]
    output = args.output or (
        ROOT / "outputs/retrieval_benchmark" /
        datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(
        json.dumps({
            "knowledge_path": str(knowledge),
            "question_files": [str(path.resolve()) for path in question_paths],
            "results": results,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output / "report.md").write_text(
        render_markdown(results), encoding="utf-8"
    )
    print(output)
    for result in results:
        print(
            result["name"],
            f"{result['hit_count']}/{result['target_count']}",
            f"all_target_questions={result['all_target_questions']}/{result['questions']}",
            f"mean_ms={result['mean_retrieval_ms']:.2f}",
            f"p95_ms={result['p95_retrieval_ms']:.2f}",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
