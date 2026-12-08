"""Create a portable Markdown report from a completed voice RAG suite."""
import argparse
from collections import Counter
import json
from pathlib import Path


def summarize(out):
    manifest_path = out / "questions.json"
    if not manifest_path.is_file():
        raise ValueError(f"Missing question manifest: {manifest_path}")
    suite = json.loads(manifest_path.read_text(encoding="utf-8"))
    questions = suite["questions"]
    rows = json.loads((out / "results.json").read_text(encoding="utf-8"))
    expected = {(case["id"], repeat) for case in questions for repeat in (1, 2)}
    actual = Counter((row["question_id"], row["repeat"]) for row in rows)
    if actual != Counter(expected):
        raise ValueError("Missing, duplicate, or unexpected trials")

    hashes = set()
    for row in rows:
        if not row.get("trace"):
            continue
        turn = json.loads((out / row["trace"]).read_text(encoding="utf-8"))
        hashes.add(turn["retrieval"]["knowledge_sha256"])
        if row.get("chain") and (
            not row.get("wav") or (out / row["wav"]).stat().st_size <= 44
        ):
            raise ValueError(f"Missing answer recording for {row['question_id']}")
    if len(hashes) != 1:
        raise ValueError("No usable trace or inconsistent knowledge versions")
    run_config_path = out / "run_config.json"
    retrieval = (
        json.loads(run_config_path.read_text(encoding="utf-8")).get("retrieval", {})
        if run_config_path.is_file() else {}
    )

    data = sorted(rows, key=lambda row: (
        next(index for index, case in enumerate(questions)
             if case["id"] == row["question_id"]),
        row["repeat"],
    ))
    single = [row for row in data if row["target_count"] == 1]
    composite = [row for row in data if row["target_count"] > 1]
    lines = [
        "# 全知识库语音问答双轮实测",
        "",
        f"运行目录：`outputs/e2e_voice_rag/{out.name}`。"
        f"知识库 SHA-256：`{hashes.pop()}`。",
        f"检索后端：`{retrieval.get('backend', 'tfidf')}`，"
        f"子问题拆分：`{retrieval.get('split_subquestions', False)}`。",
        "",
        "## 结果",
        "",
        "|范围|轮数|目标条目命中|全覆盖证据轮次|注入后出声|文本全事实|音频全事实|端到端规则|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, group in (
        ("单目标题", single),
        ("复合题", composite),
        ("合计", data),
    ):
        if not group:
            continue
        target_count = sum(row["target_count"] for row in group)
        hit_count = sum(row["hit_count"] for row in group)
        values = [
            len(group),
            f"{hit_count}/{target_count}",
            sum(bool(row.get("hit")) for row in group),
            sum(bool(row.get("chain")) for row in group),
            sum(bool(row.get("raw_match")) for row in group),
            sum(bool(row.get("spoken_match")) for row in group),
            sum(bool(row.get("passed")) for row in group),
        ]
        lines.append("|" + name + "|" + "|".join(map(str, values)) + "|")

    lines += [
        "",
        "## 方法",
        "",
        "问题由 PaddleSpeech 合成中文 WAV，同题音频在两轮中复用。每轮重置模型会话。"
        "问题音频经 Qwen3-ASR 转写后触发全文 Top-3 检索，"
        "MiniCPM 在 AUDIO 模式接收最多三条证据并生成 24 kHz 回答，"
        "回答音频再由独立 Qwen 会话转录。",
        "",
        "复合题只有全部目标文档进入证据才记为全覆盖证据。"
        "文本全事实和音频全事实分别要求模型原文及回答音频的二次转录覆盖全部目标事实。"
        "自动转录规则可能产生同音字误判，结果不等同于人工听评。",
        "",
        "## 逐轮结果",
        "",
        "|问题 ID / 轮|问题|问题 ASR|目标覆盖|文本覆盖|回答 ASR|音频覆盖|规则|",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in data:
        missing = [
            document_id for document_id in row["expected_ids"]
            if document_id not in row["matched_ids"]
        ]
        target = f"{row['hit_count']}/{row['target_count']}"
        if missing:
            target += " 缺 " + ", ".join(missing)
        fields = [
            f"{row['question_id']} / {row['repeat']}",
            row["question"],
            row.get("query") or "—",
            target,
            f"{row['raw_match_count']}/{row['target_count']}",
            row.get("spoken") or "—",
            f"{row['spoken_match_count']}/{row['target_count']}",
            "通过" if row.get("passed") else "未通过",
        ]
        lines.append("|" + "|".join(
            str(value).replace("|", "\\|").replace("\n", " ")
            for value in fields
        ) + "|")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("markdown", type=Path)
    args = parser.parse_args()
    args.markdown.write_text(summarize(args.run_dir), encoding="utf-8")
