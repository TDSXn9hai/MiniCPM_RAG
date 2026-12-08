"""Summarize completed real-audio old/atomic knowledge-base matrix runs."""
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics


VARIANTS = ("original", "paraphrase", "human_paraphrase")
MODES = (
    "tfidf",
    "vector",
    "vector_split",
    "vector_rescue",
    "vector_split_rescue",
)


def load_rows(root):
    rows = []
    for knowledge in ("old", "atomic"):
        path = root / knowledge / "results.json"
        if not path.is_file():
            raise ValueError(f"missing matrix results: {path}")
        rows.extend(json.loads(path.read_text(encoding="utf-8")))
    expected = {
        (knowledge, variant, mode, question_index)
        for knowledge in ("old", "atomic")
        for variant in VARIANTS
        for mode in MODES
        for question_index in range(60)
    }
    actual = Counter(
        (
            row["knowledge"],
            row["variant"],
            row["mode"],
            int(row.get("question_index", -1)),
        )
        for row in rows
    )
    if set(actual) != expected or any(count != 1 for count in actual.values()):
        raise ValueError("matrix is incomplete or contains duplicate trials")
    return rows


def aggregate(rows):
    grouped = {}
    for row in rows:
        key = (row["knowledge"], row["variant"], row["mode"])
        grouped.setdefault(key, []).append(row)
    summaries = {}
    for key, group in grouped.items():
        latencies = [
            float(row["retrieval_ms"])
            for row in group if "retrieval_ms" in row
        ]
        summaries[key] = {
            "questions": len(group),
            "targets": sum(row.get("target_count", 0) for row in group),
            "hits": sum(row.get("hit_count", 0) for row in group),
            "all_targets": sum(bool(row.get("hit")) for row in group),
            "chain": sum(bool(row.get("chain")) for row in group),
            "raw": sum(bool(row.get("raw_match")) for row in group),
            "spoken": sum(bool(row.get("spoken_match")) for row in group),
            "passed": sum(bool(row.get("passed")) for row in group),
            "errors": sum("error" in row for row in group),
            "mean_retrieval_ms": statistics.mean(latencies) if latencies else 0,
            "p95_retrieval_ms": (
                sorted(latencies)[max(0, int(len(latencies) * 0.95) - 1)]
                if latencies else 0
            ),
        }
    return summaries


def render(root, rows, summaries):
    lines = [
        "# 新旧知识库真实语音问答矩阵",
        "",
        f"运行目录：`{root}`。",
        "每格包含 60 个问题，每题执行 1 次真实音频输入和 MiniCPM 音频回答。",
        "",
        "## 汇总",
        "",
        "|知识库|问题组|模式|目标命中|全目标|事件链|文本全事实|音频全事实|端到端|平均检索|",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for knowledge in ("old", "atomic"):
        for variant in VARIANTS:
            for mode in MODES:
                item = summaries[(knowledge, variant, mode)]
                lines.append(
                    f"|{knowledge}|{variant}|{mode}|"
                    f"{item['hits']}/{item['targets']}|"
                    f"{item['all_targets']}/60|"
                    f"{item['chain']}/60|"
                    f"{item['raw']}/60|"
                    f"{item['spoken']}/60|"
                    f"{item['passed']}/60|"
                    f"{item['mean_retrieval_ms']:.2f} ms|"
                )

    lines += [
        "",
        "## 新旧知识库端到端通过数",
        "",
        "|问题组|模式|旧知识库|原子知识库|变化|",
        "|---|---|---:|---:|---:|",
    ]
    for variant in VARIANTS:
        for mode in MODES:
            old = summaries[("old", variant, mode)]["passed"]
            atomic = summaries[("atomic", variant, mode)]["passed"]
            lines.append(
                f"|{variant}|{mode}|{old}/60|{atomic}/60|{atomic-old:+d}|"
            )

    for knowledge in ("old", "atomic"):
        for variant in VARIANTS:
            lines += [
                "",
                f"## {knowledge} / {variant}",
                "",
                "|题目|类型|TF-IDF|向量|向量拆分|向量兜底|向量拆分兜底|",
                "|---|---|---|---|---|---|---|",
            ]
            per_question = {}
            for row in rows:
                if (
                    row["knowledge"] == knowledge
                    and row["variant"] == variant
                ):
                    per_question.setdefault(row["question_id"], {})[
                        row["mode"]
                    ] = row
            ordered_ids = []
            for row in rows:
                if row["knowledge"] == knowledge and row["variant"] == variant:
                    if row["question_id"] not in ordered_ids:
                        ordered_ids.append(row["question_id"])
            for question_id in ordered_ids:
                values = per_question[question_id]
                first = next(iter(values.values()))
                kind = "复合" if first.get("target_count", 0) > 1 else "单问"
                cells = []
                for mode in MODES:
                    row = values[mode]
                    value = f"{row.get('hit_count',0)}/{row.get('target_count',0)}"
                    if row.get("passed"):
                        cells.append(value)
                    else:
                        cells.append(f"**{value}**")
                lines.append(
                    f"|{question_id}|{kind}|" + "|".join(cells) + "|"
                )

    lines += [
        "",
        "## 说明",
        "",
        "事件链只统计 `asr.final → retrieval.result → rag.injected → answer.audio`。"
        "回答音频由独立 Qwen3-ASR 再次转录，文本全事实和音频全事实均按题目文件中"
        "的全部目标事实判断。",
        "",
        "每题只执行一次，以避免 30 个矩阵单元重复两轮造成数千次生成。"
        "问题音频对同一问题组固定，MiniCPM 每轮重新加载 AUDIO 输入并重置会话。",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("markdown", type=Path)
    args = parser.parse_args()
    rows = load_rows(args.run_dir)
    summaries = aggregate(rows)
    (args.run_dir / "combined_results.json").write_text(
        json.dumps({
            "rows": rows,
            "summary": [
                {"knowledge": key[0], "variant": key[1], "mode": key[2], **value}
                for key, value in sorted(summaries.items())
            ],
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    args.markdown.write_text(
        render(args.run_dir, rows, summaries),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
