"""Create a portable Markdown report from a *completed* double-run suite."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from test_e2e_voice_rag import CASES

ADDED_IN_THIS_SUITE = {"child-lock", "history", "spot", "firmware", "locate"}


def summarize(out):
    rows = json.loads((out / "results.json").read_text())
    expected = {(q, n) for q, *_ in CASES for n in (1, 2)}
    if Counter((r["question"], r["repeat"]) for r in rows) != Counter(expected):
        raise ValueError("Missing, duplicate, or unexpected trials")
    indexed = {(r["question"], r["repeat"]): r for r in rows}
    hashes, data = set(), []
    for q, suffix, gold, pattern in CASES:
        for n in (1, 2):
            row = indexed[q, n]
            if row.get("trace"):
                turn = json.loads((out / row["trace"]).read_text())
                hashes.add(turn["retrieval"]["knowledge_sha256"])
                if row["chain"] and (not row.get("wav") or (out / row["wav"]).stat().st_size <= 44):
                    raise ValueError("Missing answer recording")
            data.append(dict(row, new=suffix in ADDED_IN_THIS_SUITE, suffix=suffix, gold=gold,
                             raw_match=bool(re.search(pattern, row.get("raw", ""))),
                             top1=row.get("ids", [])[:1] == ["ecom-z8-" + suffix]))
    if len(hashes) != 1:
        raise ValueError("No usable trace or inconsistent knowledge versions")
    lines = ["# 砚舟扫拖机器人：全知识库语音问答双轮实测", "",
             f"运行目录：`outputs/e2e_voice_rag/{out.name}`；知识库 SHA-256：`{hashes.pop()}`。",
             "", "## 结果", "",
             "|范围|轮数|首条命中|目标在证据中|注入后出声|模型文本匹配|端到端规则通过|",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, group in (("原条目", [r for r in data if not r["new"]]),
                        ("新增条目", [r for r in data if r["new"]]), ("合计", data)):
        counts = [len(group)] + [sum(bool(r.get(k)) for r in group)
                                 for k in ("top1", "hit", "chain", "raw_match", "passed")]
        lines.append("|"+name+"|"+"|".join(map(str, counts))+"|")
    lines += ["", "## 方法与范围", "",
              "每条知识设计一个问题，PaddleSpeech 合成中文提问。两轮复用相同 WAV，"
              "重置模型会话。问题音频而非题面触发 Qwen3-ASR → 全文 Top-3 检索，"
              "MiniCPM 在 AUDIO 模式注入证据并生成 24 kHz 回答，再用独立 Qwen 会话转录回答。",
              "", "端到端规则要求目标来源、正确事件顺序、自然结束和回答转录事实匹配。"
              "文本匹配指标仅比较模型原文与同一规则，二者均非人工听评。"
              "重复同一音频衡量复现性，不代表跨说话人泛化；未设无 RAG 对照。",
              "", "## 可核查的逐轮结果", "",
              "|条目（省略 ecom-z8-）/轮|问题|问题 ASR|参考事实|模型原文|回答 ASR|首个来源|端到端|",
              "|---|---|---|---|---|---|---|---|"]
    for r in data:
        fields = [f"{r['suffix']} / {r['repeat']}", r['question'], r.get('query'), r['gold'],
                  r.get('raw'), r.get('spoken') or r.get('error'), (r.get('ids') or ['—'])[0],
                  "通过" if r.get('passed') else "未通过"]
        lines.append("|"+"|".join(str(x or '—').replace("|", "\\|").replace("\n", " ") for x in fields)+"|")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("markdown", type=Path)
    args = parser.parse_args()
    args.markdown.write_text(summarize(args.run_dir), encoding="utf-8")
