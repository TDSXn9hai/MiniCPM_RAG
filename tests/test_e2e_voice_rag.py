"""Real audio-only ecommerce QA benchmark (not a fast pytest unit test).

Start the loopback Qwen service as in start_console.sh, then run:
    .venv/bin/python tests/test_e2e_voice_rag.py --smoke --questions FILE
    .venv/bin/python tests/test_e2e_voice_rag.py --full --questions FILE

The default question file preserves the original 40 single-fact questions.
Other suites can be added by creating a version-1 JSON file with a list of
questions that each contain one or more expected documents and fact patterns.

By default synthesize the selected questions offline using the dedicated
PaddleSpeech environment under /root/.paddlespeech/downloads/tts_venv.
Set PADDLESPEECH_PYTHON to override that interpreter.
To replay the same suite use --inputs DIR containing its numbered q*.wav files.
Outputs, including question provenance in each trace, go under outputs/.
Use repeated --question-id values with --repeats N for targeted diagnostics.
Add --save-units to retain every streamed TTS audio unit as a separate WAV.
"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_QUESTIONS = ROOT / "tests/questions/ecommerce_robot_vacuum_40.json"


def load_question_suite(path):
    path = Path(path).expanduser().resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("version") != 1:
        raise ValueError(f"{path}: unsupported question file version")
    if not isinstance(payload.get("name"), str) or not payload["name"].strip():
        raise ValueError(f"{path}: name must be a nonempty string")
    knowledge_path = payload.get("knowledge_path")
    if not isinstance(knowledge_path, str) or not knowledge_path.strip():
        raise ValueError(f"{path}: knowledge_path must be a nonempty string")
    questions = payload.get("questions")
    if not isinstance(questions, list) or not questions:
        raise ValueError(f"{path}: questions must be a nonempty list")
    seen = set()
    for index, case in enumerate(questions):
        if not isinstance(case, dict):
            raise ValueError(f"{path}: question {index} must be an object")
        question_id = case.get("id")
        question = case.get("question")
        expected = case.get("expected")
        if not isinstance(question_id, str) or not question_id.strip():
            raise ValueError(f"{path}: question {index} needs a nonempty id")
        if question_id in seen:
            raise ValueError(f"{path}: duplicate question id {question_id}")
        seen.add(question_id)
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"{path}: question {question_id} needs text")
        if not isinstance(expected, list) or not expected:
            raise ValueError(f"{path}: question {question_id} needs expected facts")
        expected_ids = set()
        for target in expected:
            if not isinstance(target, dict):
                raise ValueError(f"{path}: {question_id} target must be an object")
            document_id = target.get("document_id")
            reference = target.get("reference")
            pattern = target.get("pattern")
            if not isinstance(document_id, str) or not document_id.strip():
                raise ValueError(f"{path}: {question_id} target needs document_id")
            if document_id in expected_ids:
                raise ValueError(f"{path}: {question_id} repeats {document_id}")
            expected_ids.add(document_id)
            if not isinstance(reference, str) or not reference.strip():
                raise ValueError(f"{path}: {question_id}/{document_id} needs reference")
            if not isinstance(pattern, str) or not pattern:
                raise ValueError(f"{path}: {question_id}/{document_id} needs pattern")
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(
                    f"{path}: {question_id}/{document_id} has invalid pattern: {exc}"
                ) from exc
    payload["_path"] = str(path)
    return payload


def synthesize(out, cases):
    # Chinese-only synthesis uses the local pinyin frontend because the
    # PaddleSpeech 1.4.1 G2PW download URL now returns HTTP 404.
    code = """
import sys, json, os, importlib, nltk
nltk.download = lambda *a, **k: False
import numpy as np
np.complex = complex
np.float = float
import paddle

# Paddle 2.6 changed a scalar shape operation on which PaddleSpeech 1.4.1
# relies. Restore the one-dimensional length mask shape used by FastSpeech2.
fastspeech2 = importlib.import_module(
    "paddlespeech.t2s.models.fastspeech2.fastspeech2")
original_make_pad_mask = fastspeech2.make_pad_mask
original_make_non_pad_mask = fastspeech2.make_non_pad_mask
def normalize_lengths(lengths):
    if paddle.is_tensor(lengths) and len(lengths.shape) == 0:
        return lengths.reshape([1])
    return lengths
fastspeech2.make_pad_mask = lambda lengths, xs=None, length_dim=-1: (
    original_make_pad_mask(normalize_lengths(lengths), xs, length_dim))
fastspeech2.make_non_pad_mask = lambda lengths, xs=None, length_dim=-1: (
    original_make_non_pad_mask(normalize_lengths(lengths), xs, length_dim))

syn_utils = importlib.import_module("paddlespeech.t2s.exps.syn_utils")
from paddlespeech.t2s.frontend.zh_frontend import Frontend
syn_utils.get_frontend = lambda lang="zh", phones_dict=None, tones_dict=None, use_rhy=False: (
    Frontend(g2p_model="pypinyin", phone_vocab_path=phones_dict,
             tone_vocab_path=tones_dict, use_rhy=use_rhy))
infer = importlib.import_module("paddlespeech.cli.tts.infer")
infer.get_frontend = syn_utils.get_frontend

tts = infer.TTSExecutor()
for question, path in json.loads(sys.argv[1]):
    tts(text=question, output=path, lang='zh', device='cpu')
print("PaddleSpeech synthesized", len(json.loads(sys.argv[1])), "questions")
# Paddle 2.6 leaves background workers waiting after inference. The WAV files
# are closed and complete at this point, so terminate the dedicated process.
os._exit(0)
"""
    items = [(case["question"], str(out / f"q{i}.wav"))
             for i, case in enumerate(cases)]
    tts_python = os.environ.get("PADDLESPEECH_PYTHON",
                                "/root/.paddlespeech/downloads/tts_venv/bin/python")
    environment = os.environ.copy()
    environment["NLTK_DATA"] = "/root/nltk_data"
    subprocess.run([tts_python, "-c", code,
                    json.dumps(items, ensure_ascii=False)], check=True,
                   env=environment, timeout=240 + 15 * len(items))
    for _, path in items:
        if not Path(path).is_file():
            raise RuntimeError(f"TTS did not produce {path}")


def match_expected(text, expected):
    normalized = re.sub(r"\s+", "", text or "")
    matches = [bool(re.search(target["pattern"], normalized)) for target in expected]
    return matches


def run_one(pipeline, asr, path, out, i, repeat, case, *, save_units=False):
    import librosa
    import numpy as np
    import soundfile as sf

    stem = f"q{i}_r{repeat}"
    audio, _ = librosa.load(path, sr=16000, mono=True)
    if not np.any(audio):
        raise ValueError(f"Silent question: {path}")
    pipeline.runtime.reset_session()
    events, waves = [], []

    def chunk(c):
        if c["audio"] is not None and c["audio"].size:
            events.append("answer.audio")
            audio = c["audio"].copy()
            waves.append(audio)
            if save_units:
                sf.write(out / f"{stem}.unit{len(waves) - 1:02d}.wav", audio, 24000)

    # Each utterance needs a fresh Qwen HTTP streaming session.
    asr.state = None
    turn = pipeline.answer(audio, source=str(path), on_chunk=chunk,
                           on_event=lambda name, **_: events.append(name))
    turn["sequence"] = events
    (out / f"{stem}.json").write_text(json.dumps(turn, ensure_ascii=False, indent=2))
    ids = [c["document_id"] for c in turn["citations"]]
    topic_ids = [c.get("topic_id") or c["document_id"] for c in turn["citations"]]
    expected = case["expected"]
    expected_ids = [target["document_id"] for target in expected]
    matched_ids = [
        document_id for document_id in expected_ids
        if document_id in ids or document_id in topic_ids
    ]
    sequence = ["asr.final", "retrieval.result", "rag.injected", "answer.audio"]
    chain = all(x in events for x in sequence) and (
        [events.index(x) for x in sequence] == sorted(events.index(x) for x in sequence))
    spoken = ""
    if waves:
        answer = out / f"{stem}.wav"
        sf.write(answer, np.concatenate(waves), 24000)
        asr.state = None
        spoken, _ = asr.transcribe(librosa.load(answer, sr=16000, mono=True)[0])
    raw_matches = match_expected(turn["text"], expected)
    spoken_matches = match_expected(spoken, expected)
    return {
        "question_id": case["id"],
        "question": case["question"],
        "repeat": repeat,
        "gold": " / ".join(target["reference"] for target in expected),
        "expected_ids": expected_ids,
        "matched_ids": matched_ids,
        "target_count": len(expected_ids),
        "hit_count": len(matched_ids),
        "hit": len(matched_ids) == len(expected_ids),
        "query": turn["query"],
        "ids": ids,
        "topic_ids": topic_ids,
        "retrieval_ms": turn["retrieval"]["retrieval_ms"],
        "chain": chain,
        "raw": turn["text"],
        "raw_matches": raw_matches,
        "raw_match_count": sum(raw_matches),
        "raw_match": all(raw_matches),
        "spoken": spoken,
        "spoken_matches": spoken_matches,
        "spoken_match_count": sum(spoken_matches),
        "spoken_match": all(spoken_matches),
        "passed": (len(matched_ids) == len(expected_ids) and chain
                   and turn["status"] == "answered" and all(spoken_matches)),
        "trace": f"{stem}.json",
        "wav": f"{stem}.wav" if waves else None,
    }


def report(out, rows):
    (out / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    rounds = len(rows)
    full_hits = sum(r.get("hit", False) for r in rows)
    chain_count = sum(r.get("chain", False) for r in rows)
    expected_total = sum(r.get("target_count", 0) for r in rows)
    matched_total = sum(r.get("hit_count", 0) for r in rows)
    raw_full = sum(r.get("raw_match", False) for r in rows)
    spoken_full = sum(r.get("spoken_match", False) for r in rows)
    passed = sum(r.get("passed", False) for r in rows)
    lines = ["# 电商语音 RAG 实测", "",
             f"已执行 {rounds} 轮。目标条目进入证据 {matched_total}/{expected_total}，"
             f"全部目标进入证据的轮次为 {full_hits}/{rounds}，"
             f"注入后出声 {chain_count}/{rounds} 轮，"
             f"文本覆盖全部目标事实 {raw_full}/{rounds} 轮，"
             f"回答音频覆盖全部目标事实 {spoken_full}/{rounds} 轮，"
             f"端到端规则通过 {passed}/{rounds} 轮。", "",
             "每次重置会话，同题复用同一 WAV。仅问题音频交给管线。"
             "复合题要求每轮的全部目标来源都进入证据，回答音频也要覆盖全部目标事实。"
             "规则命中不排除额外错误信息。", "",
             "|问题 / 轮次|问题 ASR|目标覆盖|文本覆盖|回答 ASR|出声|规则|",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        if "error" in r:
            lines.append(
                f"|{r.get('question_id','—')} / {r['repeat']}|"
                f"{r['error']}|—|—|—|否|未通过|")
            continue
        missing = [document_id for document_id in r["expected_ids"]
                   if document_id not in r["matched_ids"]]
        target = f"{r['hit_count']}/{r['target_count']}"
        raw = f"{r['raw_match_count']}/{r['target_count']}"
        spoken = f"{r['spoken_match_count']}/{r['target_count']}"
        lines.append(
            f"|{r['question_id']} / {r['repeat']}|{r.get('query','—')}|"
            f"{target}{' 缺 ' + ', '.join(missing) if missing else ''}|{raw}|"
            f"{r.get('spoken') or '—'}（{spoken}）|"
            f"{'是' if r.get('chain') else '否'}|"
            f"{'通过' if r.get('passed') else '未通过'}|")
    (out / "report.md").write_text("\n".join(lines) + "\n")


def main():
    from async_audio_rag import (ASRRetrievalWorker, AsyncAudioRAGPipeline,
                                 Qwen3ASRHTTPBackend, Qwen3ASRStreaming)
    from rag_pipeline import RAGRetriever, RetrievalConfig
    from official_runtime import OfficialDuplexRuntime
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--full", action="store_true")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS,
                        help="version-1 JSON question suite")
    parser.add_argument("--inputs", type=Path, help="已有本套全部问题的编号 WAV 目录")
    parser.add_argument("--asr-url", default="http://127.0.0.1:18180")
    parser.add_argument(
        "--knowledge", type=Path,
        help="override the knowledge path from the question suite",
    )
    parser.add_argument(
        "--retrieval-backend", choices=("tfidf", "embedding"), default="tfidf"
    )
    parser.add_argument("--split-subquestions", action="store_true")
    parser.add_argument(
        "--embedding-model", type=Path,
        default=ROOT / "models/bge-small-zh-v1.5",
    )
    parser.add_argument("--embedding-device", default="cpu")
    parser.add_argument("--embedding-batch-size", type=int, default=32)
    parser.add_argument("--min-score", type=float, default=None)
    parser.add_argument("--per-subquery-k", type=int, default=3)
    parser.add_argument(
        "--embedding-lexical-rescue",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--question-id", action="append",
        help="rerun only the matching question id; may be repeated",
    )
    parser.add_argument(
        "--save-units", action="store_true",
        help="also save each streamed answer unit as a separate WAV",
    )
    parser.add_argument(
        "--repeats", type=int,
        help="override the smoke/full repeat count for targeted diagnostics",
    )
    args = parser.parse_args()
    if args.repeats is not None and args.repeats < 1:
        parser.error("--repeats must be positive")
    repeat_count = args.repeats or (1 if args.smoke else 2)
    torch.set_num_threads(4)
    suite = load_question_suite(args.questions)
    all_cases = suite["questions"]
    selected_ids = set(args.question_id or [])
    known_ids = {case["id"] for case in all_cases}
    unknown_question_ids = selected_ids - known_ids
    if unknown_question_ids:
        raise ValueError(
            f"unknown question ids: {sorted(unknown_question_ids)}"
        )
    if selected_ids:
        cases = [
            index for index, case in enumerate(all_cases)
            if case["id"] in selected_ids
        ]
    else:
        cases = list(range(1 if args.smoke else len(all_cases)))
    kb = Path(suite["knowledge_path"])
    if not kb.is_absolute():
        kb = ROOT / kb
    if args.knowledge is not None:
        kb = args.knowledge.expanduser().resolve()
    knowledge_documents = json.loads(kb.read_text())["documents"]
    doc_ids = [d["id"] for d in knowledge_documents]
    topic_ids = [
        str(d.get("topic_id", d["id"])).strip() or d["id"]
        for d in knowledge_documents
    ]
    if len(set(doc_ids)) != len(doc_ids):
        raise ValueError(f"Knowledge base contains duplicate document ids: {kb}")
    expected_ids = {
        target["document_id"]
        for case in all_cases
        for target in case["expected"]
    }
    available_target_ids = set(doc_ids) | set(topic_ids)
    unknown_ids = expected_ids - available_target_ids
    if unknown_ids:
        raise ValueError(f"Question suite references unknown document ids: {sorted(unknown_ids)}")
    out = ROOT / "outputs/e2e_voice_rag" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print(f"输出: {out}", flush=True)
    print(f"题目: {suite['name']} ({len(all_cases)} 问)", flush=True)
    shutil.copyfile(args.questions.resolve(), out / "questions.json")
    inputs = args.inputs.resolve() if args.inputs else out
    if not args.inputs:
        synthesize(inputs, [all_cases[i] for i in cases])
    asr = Qwen3ASRStreaming(Qwen3ASRHTTPBackend(args.asr_url))
    retrieval_config = RetrievalConfig(
        title_only=False,
        backend=args.retrieval_backend,
        split_subquestions=args.split_subquestions,
        embedding_model_path=str(args.embedding_model),
        embedding_device=args.embedding_device,
        embedding_batch_size=args.embedding_batch_size,
        min_score=args.min_score,
        per_subquery_k=args.per_subquery_k,
        embedding_lexical_rescue=args.embedding_lexical_rescue,
    )
    (out / "run_config.json").write_text(json.dumps({
        "suite": suite["name"],
        "questions_file": str(args.questions.resolve()),
        "knowledge_path": str(kb),
        "inputs": str(inputs),
        "asr_url": args.asr_url,
        "repeats": repeat_count,
        "selected_question_ids": sorted(selected_ids),
        "retrieval": vars(retrieval_config),
        "effective_min_score": retrieval_config.effective_min_score,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    worker = ASRRetrievalWorker(asr, RAGRetriever(kb, retrieval_config))
    runtime = OfficialDuplexRuntime(model_path=ROOT / "model",
                                    ref_audio_path=ROOT / "assets/ref_audio.wav")
    pipeline = AsyncAudioRAGPipeline(worker, runtime)
    rows = []
    try:
        pipeline.warmup()
        for repeat in range(1, repeat_count + 1):
            for i in cases:
                case = all_cases[i]
                try:
                    row = run_one(
                        pipeline, asr, inputs / f"q{i}.wav", out, i, repeat, case,
                        save_units=args.save_units,
                    )
                except Exception as exc:
                    row = dict(question_id=case["id"], question=case["question"],
                               repeat=repeat, error=repr(exc))
                rows.append(row)
                report(out, rows)
                print(json.dumps(row, ensure_ascii=False), flush=True)
    finally:
        worker.close()
        runtime.close()
    return 0 if all(r.get("passed") for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
