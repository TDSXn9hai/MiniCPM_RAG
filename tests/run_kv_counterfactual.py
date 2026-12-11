"""Measure whether earlier injected evidence changes later next-token logits.

The current query and current evidence are identical across branches. Only a
prior forced-listen evidence unit changes. The probe compares the next AUDIO
unit's first-step logits before generation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from official_runtime import OfficialDuplexRuntime, build_rag_prompt
from rag_pipeline import RAGRetriever, RetrievalConfig


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def mutate_price(source: Path, target: Path):
    payload = json.loads(source.read_text(encoding="utf-8"))
    replacements = 0
    for document in payload["documents"]:
        identity = document["id"]
        topic = document.get("topic_id", identity)
        if identity != "ecom-z8-price" and topic != "ecom-z8-price":
            continue
        content = document["content"]
        if "2999元" in content:
            document["content"] = content.replace("2999元", "3188元")
            replacements += 1
    if replacements < 1:
        raise RuntimeError(f"could not update price in {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    write_json(target, payload)


def retrieve(path: Path, query: str):
    retriever = RAGRetriever(
        path,
        RetrievalConfig(title_only=False, backend="tfidf", min_score=None),
    )
    retriever.prepare()
    result = retriever.retrieve(query)
    if not result.usable:
        raise RuntimeError(f"no evidence for {query!r} in {path}")
    return result


def logits_summary(logits, tokenizer):
    values = logits.detach().float().reshape(-1).cpu().numpy()
    top = np.argsort(values)[-10:][::-1]
    return {
        "raw": values,
        "top_ids": [int(item) for item in top],
        "top_values": [float(values[item]) for item in top],
        "top_tokens": [
            tokenizer.decode([int(item)]) for item in top
        ],
    }


def distribution_metrics(left: np.ndarray, right: np.ndarray):
    left = left.astype(np.float64)
    right = right.astype(np.float64)
    left -= left.max()
    right -= right.max()
    left_prob = np.exp(left)
    right_prob = np.exp(right)
    left_prob /= left_prob.sum()
    right_prob /= right_prob.sum()
    left_log = np.log(np.maximum(left_prob, 1e-300))
    right_log = np.log(np.maximum(right_prob, 1e-300))
    kl_left_right = float(
        np.sum(left_prob * (left_log - right_log))
    )
    kl_right_left = float(
        np.sum(right_prob * (right_log - left_log))
    )
    middle = 0.5 * (left_prob + right_prob)
    middle_log = np.log(np.maximum(middle, 1e-300))
    js = float(0.5 * np.sum(left_prob * (left_log - middle_log))
               + 0.5 * np.sum(right_prob * (right_log - middle_log)))
    denom = float(np.linalg.norm(left_prob) * np.linalg.norm(right_prob))
    cosine = float(np.dot(left_prob, right_prob) / denom) if denom else 1.0
    return {
        "kl_left_right": kl_left_right,
        "kl_right_left": kl_right_left,
        "js_divergence": js,
        "cosine_similarity": cosine,
    }


def capture_next_logits(runtime, history_evidence, current_query, current_evidence):
    runtime.reset_session()
    runtime._prepare()
    silence = np.zeros(16000, np.float32)
    runtime._listen_unit(
        silence,
        text=build_rag_prompt("历史问题", history_evidence),
        phase="history",
    )
    runtime._listen_unit(
        silence,
        text=build_rag_prompt(current_query, current_evidence),
        phase="current",
    )
    runtime._prefill(audio_waveform=silence)
    logits = runtime._duplex.pending_logits
    if logits is None:
        raise RuntimeError("official runtime did not expose pending logits")
    return logits_summary(logits, runtime._duplex.tokenizer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "outputs/kv_counterfactual" /
        time.strftime("%Y%m%d_%H%M%S"),
    )
    parser.add_argument("--model-path", type=Path, default=ROOT / "model")
    parser.add_argument(
        "--ref-audio", type=Path, default=ROOT / "assets/ref_audio.wav"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    knowledge = {
        "old": ROOT / "knowledge/ecommerce_robot_vacuum.json",
        "atomic": ROOT / "knowledge/ecommerce_robot_vacuum_atomic.json",
    }
    current_query = "不赶活动，标准版日常售价多少钱？"
    history_specs = [
        ("price-before", "不赶活动，标准版日常售价多少钱？"),
        ("warranty", "整机保修多久？"),
        ("battery", "充满电要多长时间？"),
    ]
    runtime = OfficialDuplexRuntime(
        model_path=args.model_path,
        ref_audio_path=args.ref_audio,
        device="cuda:0",
    )
    rows = []
    try:
        for knowledge_name, source in knowledge.items():
            current_path = args.output / knowledge_name / "current.json"
            mutate_price(source, current_path)
            current = retrieve(current_path, current_query)
            branches = {}
            for branch, query in history_specs:
                history = retrieve(source, query)
                captured = capture_next_logits(
                    runtime,
                    history.evidence.text,
                    current.query,
                    current.evidence.text,
                )
                branches[branch] = {
                    "history_query": query,
                    "history_document_ids": [
                        hit.document.id for hit in history.hits
                    ],
                    "top_ids": captured["top_ids"],
                    "top_tokens": captured["top_tokens"],
                    "top_values": captured["top_values"],
                }
                write_json(
                    args.output / knowledge_name / f"{branch}.json",
                    branches[branch],
                )
                branches[branch]["_raw"] = captured["raw"]
            comparisons = []
            names = [item[0] for item in history_specs]
            for left_index, left_name in enumerate(names):
                for right_name in names[left_index + 1:]:
                    metrics = distribution_metrics(
                        branches[left_name]["_raw"],
                        branches[right_name]["_raw"],
                    )
                    comparisons.append({
                        "left": left_name,
                        "right": right_name,
                        **metrics,
                    })
            for branch in branches.values():
                branch.pop("_raw", None)
            rows.append({
                "knowledge": knowledge_name,
                "current_query": current.query,
                "current_document_ids": [
                    hit.document.id for hit in current.hits
                ],
                "branches": branches,
                "comparisons": comparisons,
            })
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    finally:
        runtime.close()
    write_json(args.output / "results.json", rows)
    print(f"[saved] {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
