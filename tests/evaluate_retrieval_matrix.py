"""Evaluate original and paraphrased questions across retrieval configurations."""
import argparse
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag_pipeline import RAGRetriever, RetrievalConfig


@dataclass(frozen=True)
class RetrievalMode:
    name: str
    backend: str
    split_subquestions: bool
    lexical_rescue: bool


MODES = (
    RetrievalMode("tfidf", "tfidf", False, False),
    RetrievalMode("vector", "embedding", False, False),
    RetrievalMode("vector_split", "embedding", True, False),
    RetrievalMode("vector_rescue", "embedding", False, True),
    RetrievalMode("vector_split_rescue", "embedding", True, True),
)


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_sources(question_paths, paraphrase_path):
    originals = []
    knowledge_paths = set()
    for path in question_paths:
        payload = _load_json(path)
        knowledge_path = Path(payload["knowledge_path"])
        if not knowledge_path.is_absolute():
            knowledge_path = ROOT / knowledge_path
        knowledge_paths.add(knowledge_path.resolve())
        for item in payload["questions"]:
            originals.append({
                **item,
                "source_suite": payload["name"],
            })
    if len(knowledge_paths) != 1:
        raise ValueError("all source suites must use the same knowledge base")

    paraphrase_payload = _load_json(paraphrase_path)
    paraphrases = {}
    for item in paraphrase_payload["paraphrases"]:
        source_id = item["source_id"]
        if source_id in paraphrases:
            raise ValueError(f"duplicate paraphrase source id: {source_id}")
        paraphrases[source_id] = item["question"]
    original_ids = {item["id"] for item in originals}
    if set(paraphrases) != original_ids:
        missing = sorted(original_ids - set(paraphrases))
        extra = sorted(set(paraphrases) - original_ids)
        raise ValueError(f"paraphrase ids differ, missing={missing}, extra={extra}")

    paraphrased = []
    for item in originals:
        paraphrased.append({
            **item,
            "id": f"{item['id']}-paraphrase",
            "source_id": item["id"],
            "source_question": item["question"],
            "question": paraphrases[item["id"]],
        })
    return knowledge_paths.pop(), originals, paraphrased


def evaluate_mode(mode, knowledge_path, questions, variant, args):
    config = RetrievalConfig(
        top_k=args.top_k,
        min_score=args.min_score,
        title_only=False,
        backend=mode.backend,
        embedding_model_path=str(args.embedding_model),
        embedding_device=args.embedding_device,
        embedding_batch_size=args.embedding_batch_size,
        split_subquestions=mode.split_subquestions,
        per_subquery_k=args.per_subquery_k,
        embedding_lexical_rescue=mode.lexical_rescue,
    )
    retriever = RAGRetriever(knowledge_path, config)
    started = time.perf_counter()
    retriever.prepare()
    prepare_ms = (time.perf_counter() - started) * 1000
    rows = []
    for case in questions:
        started = time.perf_counter()
        result = retriever.retrieve(case["question"])
        retrieval_ms = (time.perf_counter() - started) * 1000
        ids = [hit.document.id for hit in result.hits]
        topic_ids = [
            hit.document.topic_id or hit.document.id
            for hit in result.hits
        ]
        expected = [target["document_id"] for target in case["expected"]]
        matched = [
            document_id for document_id in expected
            if document_id in ids or document_id in topic_ids
        ]
        ranks = [
            index + 1
            for index, (document_id, topic_id) in enumerate(zip(ids, topic_ids))
            if document_id in expected or topic_id in expected
        ]
        first_relevant_rank = min(ranks) if ranks else None
        rows.append({
            "mode": mode.name,
            "variant": variant,
            "source_suite": case["source_suite"],
            "source_id": case.get("source_id", case["id"]),
            "question_id": case["id"],
            "source_question": case.get("source_question"),
            "question": case["question"],
            "target_count": len(expected),
            "expected_ids": expected,
            "retrieved_ids": ids,
            "retrieved_topic_ids": topic_ids,
            "matched_ids": matched,
            "hit_count": len(matched),
            "all_targets": len(matched) == len(expected),
            "first_relevant_rank": first_relevant_rank,
            "reciprocal_rank": (
                1.0 / first_relevant_rank
                if first_relevant_rank is not None else 0.0
            ),
            "subqueries": list(result.subqueries),
            "lexical_rescue": result.lexical_rescue,
            "scores": [round(hit.score, 6) for hit in result.hits],
            "retrieval_ms": retrieval_ms,
        })

    latencies = [row["retrieval_ms"] for row in rows]
    return {
        "mode": mode.name,
        "variant": variant,
        "backend": mode.backend,
        "split_subquestions": mode.split_subquestions,
        "lexical_rescue": mode.lexical_rescue,
        "effective_min_score": config.effective_min_score,
        "prepare_ms": prepare_ms,
        "question_count": len(rows),
        "target_count": sum(row["target_count"] for row in rows),
        "hit_count": sum(row["hit_count"] for row in rows),
        "all_target_questions": sum(row["all_targets"] for row in rows),
        "mrr": statistics.mean(row["reciprocal_rank"] for row in rows),
        "mean_retrieval_ms": statistics.mean(latencies),
        "p95_retrieval_ms": sorted(
            latencies
        )[max(0, int(len(latencies) * 0.95) - 1)],
        "rows": rows,
    }


def _summary_table(results):
    lines = [
        "|模式|表述|题数|目标命中|全目标通过|MRR|平均耗时|P95|",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        lines.append(
            f"|{result['mode']}|{result['variant']}|{result['question_count']}|"
            f"{result['hit_count']}/{result['target_count']}|"
            f"{result['all_target_questions']}/{result['question_count']}|"
            f"{result['mrr']:.4f}|"
            f"{result['mean_retrieval_ms']:.2f} ms|"
            f"{result['p95_retrieval_ms']:.2f} ms|"
        )
    return lines


def _paraphrase_breakdown(results):
    lines = [
        "|模式|单问全目标|复合题全目标|复合题目标命中|",
        "|---|---:|---:|---:|",
    ]
    for result in results:
        if result["variant"] != "paraphrase":
            continue
        singles = [row for row in result["rows"] if row["target_count"] == 1]
        composites = [row for row in result["rows"] if row["target_count"] > 1]
        lines.append(
            f"|{result['mode']}|"
            f"{sum(row['all_targets'] for row in singles)}/{len(singles)}|"
            f"{sum(row['all_targets'] for row in composites)}/{len(composites)}|"
            f"{sum(row['hit_count'] for row in composites)}/"
            f"{sum(row['target_count'] for row in composites)}|"
        )
    return lines


def _question_matrix(results, variant):
    selected = [result for result in results if result["variant"] == variant]
    by_mode = {
        result["mode"]: {
            row["question_id"]: row for row in result["rows"]
        }
        for result in selected
    }
    ids = [row["question_id"] for row in selected[0]["rows"]]
    lines = [
        "|题目|类型|" + "|".join(result["mode"] for result in selected) + "|",
        "|---|---|" + "|".join("---" for _ in selected) + "|",
    ]
    for question_id in ids:
        first = by_mode[selected[0]["mode"]][question_id]
        kind = "复合" if first["target_count"] > 1 else "单问"
        values = []
        for result in selected:
            row = by_mode[result["mode"]][question_id]
            values.append(
                f"{row['hit_count']}/{row['target_count']}"
                if row["hit_count"] == row["target_count"]
                else f"**{row['hit_count']}/{row['target_count']}**"
            )
        lines.append(f"|{question_id}|{kind}|" + "|".join(values) + "|")
    return lines


def _paraphrase_catalog(results):
    result = next(
        result for result in results
        if result["variant"] == "paraphrase"
    )
    lines = [
        "|来源题目|原问题|同义问题|",
        "|---|---|---|",
    ]
    for row in result["rows"]:
        lines.append(
            f"|{row['source_id']}|{row['source_question']}|{row['question']}|"
        )
    return lines


def render_markdown(
    results, knowledge_path, knowledge_documents,
    paraphrases_path, model_name, model_fingerprint,
):
    lines = [
        "# 问题同义改写检索矩阵",
        "",
        f"知识库：`{knowledge_path}`，文档数：`{knowledge_documents}`。",
        f"同义改写文件：`{paraphrases_path}`。",
        f"向量模型：`{model_name}`，指纹：`{model_fingerprint}`。",
        "",
        "本矩阵只测试检索层，不调用 MiniCPM 生成回答。"
        "原题与同义题共享相同的预期文档 ID 和 Top-3 配置。",
        "",
        "## 汇总",
        "",
        *_summary_table(results),
        "",
        "## 改写题分类型",
        "",
        *_paraphrase_breakdown(results),
        "",
        "## 同义改写逐题矩阵",
        "",
        *_question_matrix(results, "paraphrase"),
        "",
        "## 同义改写题目",
        "",
        *_paraphrase_catalog(results),
        "",
        "## 原题逐题矩阵",
        "",
        *_question_matrix(results, "original"),
        "",
        "## 同义改写未全覆盖明细",
        "",
        "|模式|题目|同义问题|预期文档|实际 Top-3|",
        "|---|---|---|---|---|",
    ]
    for result in results:
        if result["variant"] != "paraphrase":
            continue
        for row in result["rows"]:
            if row["all_targets"]:
                continue
            lines.append(
                f"|{result['mode']}|{row['question_id']}|"
                f"{row['question']}|"
                f"{', '.join(row['expected_ids'])}|"
                f"{', '.join(row['retrieved_ids']) or '—'}|"
            )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--questions", type=Path, action="append", default=None,
    )
    parser.add_argument(
        "--paraphrases", type=Path,
        default=ROOT / "tests/questions/ecommerce_robot_vacuum_paraphrase_60.json",
    )
    parser.add_argument(
        "--knowledge", type=Path,
        help="override the knowledge path from the question suites",
    )
    parser.add_argument(
        "--embedding-model", type=Path,
        default=ROOT / "models/bge-small-zh-v1.5",
    )
    parser.add_argument("--embedding-device", default="cpu")
    parser.add_argument("--embedding-batch-size", type=int, default=32)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--per-subquery-k", type=int, default=3)
    parser.add_argument("--min-score", type=float, default=None)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    question_paths = args.questions or [
        ROOT / "tests/questions/ecommerce_robot_vacuum_40.json",
        ROOT / "tests/questions/ecommerce_robot_vacuum_composite_20.json",
    ]
    knowledge_path, originals, paraphrased = load_sources(
        question_paths, args.paraphrases
    )
    if args.knowledge is not None:
        knowledge_path = args.knowledge.expanduser().resolve()
    knowledge_documents = len(
        json.loads(knowledge_path.read_text(encoding="utf-8"))["documents"]
    )
    results = []
    for mode in MODES:
        results.append(evaluate_mode(
            mode, knowledge_path, originals, "original", args
        ))
        results.append(evaluate_mode(
            mode, knowledge_path, paraphrased, "paraphrase", args
        ))

    output = args.output or (
        ROOT / "outputs/retrieval_matrix" /
        datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    output.mkdir(parents=True, exist_ok=True)
    encoder_config = RetrievalConfig(
        backend="embedding",
        title_only=False,
        embedding_model_path=str(args.embedding_model),
        embedding_device=args.embedding_device,
    )
    retriever = RAGRetriever(knowledge_path, encoder_config)
    retriever.prepare()
    fingerprint = retriever._embedding_encoder.fingerprint
    payload = {
        "knowledge_path": str(knowledge_path),
        "knowledge_documents": knowledge_documents,
        "question_files": [str(path.resolve()) for path in question_paths],
        "paraphrases": str(args.paraphrases.resolve()),
        "modes": [mode.__dict__ for mode in MODES],
        "results": results,
    }
    (output / "results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output / "report.md").write_text(
        render_markdown(
            results, knowledge_path, knowledge_documents,
            args.paraphrases, args.embedding_model.name, fingerprint
        ),
        encoding="utf-8",
    )
    print(output)
    for result in results:
        print(
            result["variant"], result["mode"],
            f"{result['hit_count']}/{result['target_count']}",
            f"all={result['all_target_questions']}/{result['question_count']}",
            f"mrr={result['mrr']:.4f}",
            f"mean_ms={result['mean_retrieval_ms']:.2f}",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
