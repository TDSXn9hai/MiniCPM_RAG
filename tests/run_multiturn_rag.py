"""Run paired multi-turn RAG sessions over original and atomic knowledge bases.

This benchmark deliberately keeps MiniCPM loaded and controls session reset at
turn boundaries. It records cache/window diagnostics and evaluates both current
facts and facts that must not leak from previous turns.

Examples:
    .venv/bin/python tests/run_multiturn_rag.py --mode text
    .venv/bin/python tests/run_multiturn_rag.py --mode voice \
        --answer-asr-url http://127.0.0.1:18180
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from official_runtime import OfficialDuplexRuntime
from rag_pipeline import RAGPipeline, RAGRetriever, RetrievalConfig
from test_e2e_voice_rag import load_question_suite, synthesize


DEFAULT_SUITE = ROOT / "tests/questions/ecommerce_robot_vacuum_multiturn.json"
DEFAULT_ASR_CACHE = ROOT / "outputs/voice_retrieval_matrix/20261203/asr_cache.json"
DEFAULT_AUDIO_DIR = ROOT / "outputs/voice_matrix_inputs/original"
CONDITIONS = ("isolated", "continuous", "reset_mid")
REFUSAL_PATTERN = re.compile(
    r"无法(确认|回答|提供)|没有足够依据|不清楚|不知道|未提供|暂无"
)


def load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def normalize_answer(text: str) -> str:
    return re.sub(r"\s+", "", text or "")


def pattern_matches(text: str, patterns) -> list[bool]:
    normalized = normalize_answer(text)
    return [bool(re.search(pattern, normalized)) for pattern in patterns]


def expected_matches(text: str, expected) -> list[bool]:
    return pattern_matches(text, [item["pattern"] for item in expected])


def forbidden_matches(text: str, forbidden) -> list[str]:
    normalized = normalize_answer(text)
    return [
        pattern for pattern in forbidden
        if re.search(pattern, normalized)
    ]


def load_multiturn_suite(path: Path):
    path = Path(path).expanduser().resolve()
    payload = load_json(path)
    if payload.get("version") != 1:
        raise ValueError(f"{path}: unsupported suite version")
    question_suite_path = Path(payload["question_suite"])
    if not question_suite_path.is_absolute():
        question_suite_path = ROOT / question_suite_path
    questions = load_question_suite(question_suite_path)
    by_id = {case["id"]: case for case in questions["questions"]}
    sessions = []
    seen_sessions = set()
    for raw_session in payload.get("sessions", []):
        session_id = raw_session.get("id")
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError(f"{path}: session needs a nonempty id")
        if session_id in seen_sessions:
            raise ValueError(f"{path}: duplicate session id {session_id}")
        seen_sessions.add(session_id)
        turns = []
        seen_turns = set()
        for raw_turn in raw_session.get("turns", []):
            turn_id = raw_turn.get("id")
            if not isinstance(turn_id, str) or not turn_id.strip():
                raise ValueError(f"{path}: {session_id} turn needs an id")
            if turn_id in seen_turns:
                raise ValueError(f"{path}: {session_id} repeats turn {turn_id}")
            seen_turns.add(turn_id)
            question_id = raw_turn.get("question_id")
            if question_id is not None:
                if question_id not in by_id:
                    raise ValueError(
                        f"{path}: {session_id}/{turn_id} unknown question {question_id}"
                    )
                base = deepcopy(by_id[question_id])
                turn = {
                    "id": turn_id,
                    "question_id": question_id,
                    "question": base["question"],
                    "expected": base["expected"],
                }
            else:
                question = raw_turn.get("question")
                if not isinstance(question, str) or not question.strip():
                    raise ValueError(
                        f"{path}: {session_id}/{turn_id} needs question_id or question"
                    )
                turn = {
                    "id": turn_id,
                    "question_id": None,
                    "question": question.strip(),
                    "expected": [],
                }
            if "expected" in raw_turn:
                turn["expected"] = deepcopy(raw_turn["expected"])
            turn["forbid"] = list(raw_turn.get("forbid", []))
            turn["mutations"] = deepcopy(raw_turn.get("mutations", []))
            for pattern in [
                item["pattern"] for item in turn["expected"]
            ] + turn["forbid"]:
                re.compile(pattern)
            turns.append(turn)
        if not turns:
            raise ValueError(f"{path}: session {session_id} has no turns")
        sessions.append({
            "id": session_id,
            "title": raw_session.get("title", session_id),
            "turns": turns,
        })
    if not sessions:
        raise ValueError(f"{path}: no sessions")
    return {
        "path": str(path),
        "name": payload.get("name", path.stem),
        "question_suite": str(question_suite_path),
        "sessions": sessions,
    }


def knowledge_bases():
    return {
        "old": ROOT / "knowledge/ecommerce_robot_vacuum.json",
        "atomic": ROOT / "knowledge/ecommerce_robot_vacuum_atomic.json",
    }


def prepare_session_knowledge(source: Path, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    return target


def apply_mutations(path: Path, mutations) -> list[dict]:
    payload = load_json(path)
    changes = []
    for mutation in mutations:
        topic_id = mutation["topic_id"]
        old = mutation["old"]
        new = mutation["new"]
        changed = 0
        for document in payload.get("documents", []):
            identity = document.get("id")
            topic = document.get("topic_id", identity)
            if identity != topic_id and topic != topic_id:
                continue
            for field in ("title", "content"):
                value = document.get(field)
                if isinstance(value, str) and old in value:
                    document[field] = value.replace(old, new)
                    changed += 1
        if changed == 0:
            raise ValueError(
                f"{path}: mutation target {topic_id!r} did not contain {old!r}"
            )
        changes.append({
            "topic_id": topic_id,
            "old": old,
            "new": new,
            "replacements": changed,
        })
    write_json(path, payload)
    return changes


def cache_stats(runtime) -> dict:
    stats = {
        "llm_cache_len": None,
        "audio_cache_len": None,
        "unit_count": None,
        "sliding_events": None,
        "dropped_units": None,
        "dropped_tokens": None,
        "previous_text": None,
    }
    model = getattr(runtime, "_model", None)
    duplex = getattr(runtime, "_duplex", None)
    decoder = getattr(duplex, "decoder", None) if duplex is not None else None
    if model is not None:
        cache = getattr(model, "audio_past_key_values", None)
        try:
            if cache is not None:
                if hasattr(cache, "get_seq_length"):
                    stats["audio_cache_len"] = int(cache.get_seq_length())
                elif hasattr(cache, "key_cache") and cache.key_cache:
                    stats["audio_cache_len"] = int(cache.key_cache[0].shape[-2])
                elif isinstance(cache, tuple) and cache:
                    stats["audio_cache_len"] = int(cache[0][0].shape[2])
        except Exception:
            pass
    if decoder is not None:
        stats.update({
            "unit_count": len(getattr(decoder, "_unit_history", [])),
            "sliding_events": getattr(
                decoder, "_sliding_event_count", None
            ),
            "dropped_units": getattr(
                decoder, "_total_dropped_units", None
            ),
            "dropped_tokens": getattr(
                decoder, "_total_dropped_tokens", None
            ),
            "previous_text": getattr(decoder, "_previous_text", None),
        })
        for target in ("cache", "llm_past_key_values"):
            cache = getattr(decoder, target, None)
            if cache is not None:
                try:
                    if hasattr(cache, "get_seq_length"):
                        stats["llm_cache_len"] = int(cache.get_seq_length())
                    elif hasattr(cache, "key_cache") and cache.key_cache:
                        stats["llm_cache_len"] = int(cache.key_cache[0].shape[-2])
                    elif isinstance(cache, tuple) and cache:
                        stats["llm_cache_len"] = int(cache[0][0].shape[2])
                except Exception:
                    pass
                break
    return stats


class CachedOrLiveInputASR:
    device = "cuda:0"

    def __init__(self, cache_path: Path | None, asr_url: str | None):
        self.entries = {}
        if cache_path is not None and cache_path.is_file():
            payload = load_json(cache_path)
            self.entries = {
                item["sha256"]: item for item in payload.get("entries", [])
            }
        self.backend = None
        if asr_url:
            from async_audio_rag import Qwen3ASRHTTPBackend, Qwen3ASRStreaming
            self.backend = Qwen3ASRStreaming(
                Qwen3ASRHTTPBackend(asr_url),
                chunk_size_sec=1.0,
            )

    def prepare(self):
        if self.backend is not None:
            self.backend.prepare()

    def transcribe(self, audio):
        values = np.asarray(audio, np.float32)
        digest = hashlib.sha256(values.tobytes()).hexdigest()
        entry = self.entries.get(digest)
        if entry is not None:
            metadata = dict(entry.get("metadata", {}))
            metadata["cached_input_asr"] = True
            return entry["text"], metadata
        if self.backend is None:
            raise KeyError(f"input ASR cache miss: {digest}")
        self.backend.state = None
        return self.backend.transcribe(values)

    def close(self):
        if self.backend is not None:
            self.backend.close()


class AnswerTranscriber:
    def __init__(self, asr_url: str | None):
        self.backend = None
        if asr_url:
            from async_audio_rag import Qwen3ASRHTTPBackend, Qwen3ASRStreaming
            self.backend = Qwen3ASRStreaming(
                Qwen3ASRHTTPBackend(asr_url),
                chunk_size_sec=1.0,
            )

    def prepare(self):
        if self.backend is not None:
            self.backend.prepare()

    def transcribe(self, audio):
        if self.backend is None or not len(audio):
            return "", {}
        self.backend.state = None
        return self.backend.transcribe(audio)

    def close(self):
        if self.backend is not None:
            self.backend.close()


def turn_metrics(turn, raw_text: str, answer_audio_text: str) -> dict:
    expected = turn["expected"]
    forbidden = turn["forbid"]
    raw_expected = expected_matches(raw_text, expected)
    audio_expected = expected_matches(answer_audio_text, expected)
    empty_evidence = not expected
    raw_refusal = bool(REFUSAL_PATTERN.search(normalize_answer(raw_text)))
    audio_refusal = bool(
        REFUSAL_PATTERN.search(normalize_answer(answer_audio_text))
    )
    return {
        "expected_count": len(expected),
        "raw_expected_matches": raw_expected,
        "raw_expected_count": sum(raw_expected),
        "raw_expected_complete": (
            not expected or all(raw_expected)
        ),
        "audio_expected_matches": audio_expected,
        "audio_expected_count": sum(audio_expected),
        "audio_expected_complete": (
            not expected or bool(answer_audio_text and all(audio_expected))
        ),
        "forbidden_patterns": forbidden,
        "raw_forbidden_matches": forbidden_matches(raw_text, forbidden),
        "audio_forbidden_matches": forbidden_matches(
            answer_audio_text, forbidden
        ),
        "raw_leak": bool(forbidden_matches(raw_text, forbidden)),
        "audio_leak": bool(forbidden_matches(answer_audio_text, forbidden)),
        "empty_evidence": empty_evidence,
        "raw_refusal": raw_refusal,
        "raw_unsupported_empty": bool(
            empty_evidence and raw_text.strip() and not raw_refusal
        ),
        "audio_refusal": audio_refusal,
        "audio_unsupported_empty": bool(
            empty_evidence
            and answer_audio_text.strip()
            and not audio_refusal
        ),
    }


def result_ids(turn) -> tuple[list[str], list[str]]:
    citations = turn.get("citations", [])
    ids = [item.get("document_id") for item in citations]
    topic_ids = [
        item.get("topic_id") or item.get("document_id")
        for item in citations
    ]
    return ids, topic_ids


def current_evidence_hit(turn, expected) -> bool:
    ids, topic_ids = result_ids(turn)
    available = set(filter(None, ids + topic_ids))
    return all(
        item["document_id"] in available
        for item in expected
    )


def resolve_turn_audio(turn, audio_dir: Path, synth_dir: Path) -> Path:
    question_id = turn.get("question_id")
    if question_id:
        suite_indices = turn.get("_question_index")
        if suite_indices is not None:
            path = audio_dir / f"q{suite_indices}.wav"
            if path.is_file():
                return path
    path = synth_dir / f"{turn['id']}.wav"
    if not path.is_file():
        synth_dir.mkdir(parents=True, exist_ok=True)
        synthesize(synth_dir, [{"question": turn["question"]}])
        generated = synth_dir / "q0.wav"
        if not generated.is_file():
            raise RuntimeError(f"TTS did not produce {generated}")
        generated.replace(path)
    return path


def attach_question_indices(suite):
    question_suite = load_question_suite(Path(suite["question_suite"]))
    index_by_id = {
        case["id"]: index
        for index, case in enumerate(question_suite["questions"])
    }
    for session in suite["sessions"]:
        for turn in session["turns"]:
            question_id = turn.get("question_id")
            turn["_question_index"] = index_by_id.get(question_id)
    return suite


def should_reset(condition: str, turn_index: int, reset_after_turn: int) -> bool:
    return (
        turn_index == 1
        or condition == "isolated"
        or (condition == "reset_mid" and turn_index == reset_after_turn + 1)
    )


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["knowledge"], row["condition"])].append(row)
    summary = []
    for (knowledge, condition), group in sorted(groups.items()):
        answered = [
            row for row in group
            if row.get("status") == "answered"
        ]
        fact_rows = [
            row for row in group
            if row.get("metrics", {}).get("expected_count", 0) > 0
        ]
        audio_rows = [
            row for row in group
            if "answer_asr" in row
        ]
        audio_fact_rows = [
            row for row in audio_rows
            if row.get("metrics", {}).get("expected_count", 0) > 0
        ]
        empty_rows = [
            row for row in group
            if row.get("metrics", {}).get("empty_evidence")
        ]
        audio_empty_rows = [
            row for row in audio_rows
            if row.get("metrics", {}).get("empty_evidence")
        ]
        summary.append({
            "knowledge": knowledge,
            "condition": condition,
            "turns": len(group),
            "answered": len(answered),
            "fact_turns": len(fact_rows),
            "current_evidence_complete": sum(
                bool(row.get("current_evidence_hit")) for row in fact_rows
            ),
            "raw_fact_complete": sum(
                bool(row.get("metrics", {}).get("raw_expected_complete"))
                for row in fact_rows
            ),
            "audio_measured": len(audio_rows),
            "audio_fact_complete": sum(
                bool(row.get("metrics", {}).get("audio_expected_complete"))
                for row in audio_fact_rows
            ),
            "raw_leak_turns": sum(
                bool(row.get("metrics", {}).get("raw_leak")) for row in group
            ),
            "audio_leak_turns": sum(
                bool(row.get("metrics", {}).get("audio_leak"))
                for row in audio_rows
            ),
            "empty_evidence_turns": len(empty_rows),
            "raw_empty_refusals": sum(
                bool(row.get("metrics", {}).get("raw_refusal"))
                for row in empty_rows
            ),
            "raw_empty_unsupported": sum(
                bool(row.get("metrics", {}).get("raw_unsupported_empty"))
                for row in empty_rows
            ),
            "audio_empty_turns": len(audio_empty_rows),
            "audio_empty_refusals": sum(
                bool(row.get("metrics", {}).get("audio_refusal"))
                for row in audio_empty_rows
            ),
            "audio_empty_unsupported": sum(
                bool(row.get("metrics", {}).get("audio_unsupported_empty"))
                for row in audio_empty_rows
            ),
            "errors": sum(bool(row.get("error")) for row in group),
        })
    return summary


def write_report(path: Path, rows, summary, suite_name):
    lines = [
        f"# 多轮连续 RAG 报告：{suite_name}",
        "",
        "本报告区分逐轮重置、连续保留和中途重置。泄漏只统计显式配置的历史专属模式。",
        "",
        "|知识库|条件|事实轮|证据命中|原文事实|语音事实|原文泄漏|语音泄漏|"
        "空证据轮|空证据拒答|空证据无依据|错误|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in summary:
        lines.append(
            "|{knowledge}|{condition}|{fact_turns}|{current_evidence_complete}|"
            "{raw_fact_complete}|{audio_fact_complete}|{raw_leak_turns}|"
            "{audio_leak_turns}|"
            "{empty_evidence_turns}|{raw_empty_refusals}|"
            "{raw_empty_unsupported}|{errors}|".format(**item)
        )
    lines.extend([
        "",
        "## 逐轮泄漏与滑窗",
        "",
        "|知识库|条件|会话|轮次|原文|泄漏模式|KV|unit|滑窗事件|",
        "|---|---|---|---:|---|---|---:|---:|---:|",
    ])
    for row in rows:
        stats = row.get("cache_after", {})
        lines.append(
            f"|{row['knowledge']}|{row['condition']}|{row['session_id']}|"
            f"{row['turn_index']}|{row.get('text', '')}|"
            f"{', '.join(row.get('metrics', {}).get('raw_forbidden_matches', []))}|"
            f"{stats.get('llm_cache_len')}|{stats.get('unit_count')}|"
            f"{stats.get('sliding_events')}|"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args):
    suite = attach_question_indices(load_multiturn_suite(args.suite))
    kb_map = knowledge_bases()
    if args.knowledge:
        unknown = set(args.knowledge) - set(kb_map)
        if unknown:
            raise ValueError(f"unknown knowledge bases: {sorted(unknown)}")
        kb_map = {
            name: path for name, path in kb_map.items()
            if name in args.knowledge
        }
    conditions = args.conditions
    unknown_conditions = set(conditions) - set(CONDITIONS)
    if unknown_conditions:
        raise ValueError(f"unknown conditions: {sorted(unknown_conditions)}")
    if args.limit_sessions:
        suite["sessions"] = suite["sessions"][:args.limit_sessions]
    if args.session:
        requested = set(args.session)
        suite["sessions"] = [
            item for item in suite["sessions"]
            if item["id"] in requested
        ]
        if not suite["sessions"]:
            raise ValueError(f"no sessions matched: {sorted(requested)}")
    output = args.output or (
        ROOT / "outputs/multiturn_rag" /
        f"{time.strftime('%Y%m%d_%H%M%S')}_{args.mode}"
    )
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "run_config.json", {
        "suite": suite["path"],
        "knowledge_bases": {name: str(path) for name, path in kb_map.items()},
        "conditions": conditions,
        "mode": args.mode,
        "repeats": args.repeats,
        "audio_dir": str(args.audio_dir),
        "asr_cache": str(args.asr_cache) if args.asr_cache else None,
        "asr_url": args.input_asr_url,
        "answer_asr_url": args.answer_asr_url,
    })

    runtime = OfficialDuplexRuntime(
        model_path=args.model_path,
        ref_audio_path=args.ref_audio,
        device="cuda:0",
    )
    answer_asr = AnswerTranscriber(args.answer_asr_url)
    input_asr = None
    worker = None
    if args.mode == "text":
        retriever = RAGRetriever(kb_map[next(iter(kb_map))], args.retrieval_config)
        pipeline = RAGPipeline(retriever, runtime)
    else:
        from async_audio_rag import ASRRetrievalWorker, AsyncAudioRAGPipeline
        input_asr = CachedOrLiveInputASR(args.asr_cache, args.input_asr_url)
        retriever = RAGRetriever(kb_map[next(iter(kb_map))], args.retrieval_config)
        worker = ASRRetrievalWorker(input_asr, retriever)
        pipeline = AsyncAudioRAGPipeline(worker, runtime)

    rows = []
    try:
        if args.mode == "voice":
            pipeline.warmup()
        answer_asr.prepare()
        for knowledge_name, source_path in kb_map.items():
            for repeat in range(1, args.repeats + 1):
                for session in suite["sessions"]:
                    for condition in conditions:
                        session_root = (
                            output / knowledge_name / f"repeat-{repeat}" /
                            session["id"] / condition
                        )
                        knowledge_copy = prepare_session_knowledge(
                            source_path, session_root / "knowledge.json"
                        )
                        retriever.path = knowledge_copy
                        retriever._sha256 = None
                        if args.mode == "voice":
                            worker.retriever.path = knowledge_copy
                            worker.retriever._sha256 = None
                        applied_mutations = []
                        for turn_index, turn in enumerate(session["turns"], 1):
                            turn_dir = session_root / f"turn-{turn_index:02d}"
                            turn_dir.mkdir(parents=True, exist_ok=True)
                            if turn["mutations"]:
                                applied_mutations.extend(
                                    apply_mutations(
                                        knowledge_copy, turn["mutations"]
                                    )
                                )
                            reset = should_reset(
                                condition, turn_index, args.reset_after_turn
                            )
                            if reset:
                                runtime.reset_session()
                            row = {
                                "knowledge": knowledge_name,
                                "knowledge_path": str(source_path),
                                "condition": condition,
                                "repeat": repeat,
                                "session_id": session["id"],
                                "session_title": session["title"],
                                "turn_id": turn["id"],
                                "turn_index": turn_index,
                                "question": turn["question"],
                                "question_id": turn["question_id"],
                                "reset_before": reset,
                                "mutations_applied": deepcopy(applied_mutations),
                            }
                            try:
                                if args.mode == "text":
                                    result = pipeline.answer(turn["question"])
                                    row.update(result)
                                    answer_text = result.get("text", "")
                                    answer_audio_text = ""
                                else:
                                    audio_path = resolve_turn_audio(
                                        turn, args.audio_dir,
                                        output / "synthetic",
                                    )
                                    row["audio_input"] = str(audio_path)
                                    import librosa
                                    import soundfile as sf
                                    audio, _ = librosa.load(
                                        audio_path, sr=16000, mono=True
                                    )
                                    waves = []

                                    def on_chunk(chunk):
                                        wave = chunk.get("audio")
                                        if wave is not None and wave.size:
                                            waves.append(np.asarray(
                                                wave, np.float32
                                            ).copy())

                                    result = pipeline.answer(
                                        audio,
                                        source=str(audio_path),
                                        on_chunk=on_chunk,
                                    )
                                    row.update(result)
                                    answer_text = result.get("text", "")
                                    answer_audio_text = ""
                                    if waves:
                                        merged = np.concatenate(waves)
                                        answer_wav = turn_dir / "answer.wav"
                                        sf.write(answer_wav, merged, 24000)
                                        row["answer_wav"] = str(answer_wav)
                                        spoken, metadata = answer_asr.transcribe(
                                            merged
                                        )
                                        answer_audio_text = spoken
                                        row["answer_asr"] = spoken
                                        row["answer_asr_metadata"] = metadata
                                metrics = turn_metrics(
                                    turn, answer_text, answer_audio_text
                                )
                                row["metrics"] = metrics
                                row["current_evidence_hit"] = current_evidence_hit(
                                    result, turn["expected"]
                                )
                                row["status"] = result.get(
                                    "status",
                                    "answered" if answer_text else "incomplete",
                                )
                                row["text"] = answer_text
                            except Exception as exc:
                                row["error"] = repr(exc)
                            row["cache_after"] = cache_stats(runtime)
                            rows.append(row)
                            write_json(turn_dir / "result.json", row)
                            write_json(output / "results.json", rows)
                            print(json.dumps({
                                "knowledge": knowledge_name,
                                "condition": condition,
                                "session": session["id"],
                                "turn": turn_index,
                                "reset": reset,
                                "status": row.get("status"),
                                "text": row.get("text", ""),
                                "leak": row.get("metrics", {}).get("raw_leak"),
                                "cache": row["cache_after"].get("llm_cache_len"),
                                "units": row["cache_after"].get("unit_count"),
                                "sliding": row["cache_after"].get("sliding_events"),
                            }, ensure_ascii=False), flush=True)
    finally:
        if worker is not None:
            worker.close()
        elif input_asr is not None:
            input_asr.close()
        answer_asr.close()
        runtime.close()
    summary = summarize(rows)
    write_json(output / "results.json", rows)
    write_json(output / "summary.json", summary)
    write_report(
        output / "report.md", rows, summary, suite["name"]
    )
    print(f"[saved] {output}", flush=True)
    return 0 if all(not row.get("error") for row in rows) else 1


def resummarize(path: Path):
    path = Path(path)
    root = path.parent if path.is_file() else path
    rows_path = path if path.is_file() else root / "results.json"
    rows = load_json(rows_path)
    for row in rows:
        metrics = row.setdefault("metrics", {})
        raw_text = row.get("text", "")
        audio_text = row.get("answer_asr", "")
        empty = metrics.get("expected_count") == 0
        raw_refusal = bool(REFUSAL_PATTERN.search(normalize_answer(raw_text)))
        audio_refusal = bool(
            REFUSAL_PATTERN.search(normalize_answer(audio_text))
        )
        metrics.update({
            "empty_evidence": empty,
            "raw_refusal": raw_refusal,
            "raw_unsupported_empty": bool(
                empty and raw_text.strip() and not raw_refusal
            ),
            "audio_refusal": audio_refusal,
            "audio_unsupported_empty": bool(
                empty and audio_text.strip() and not audio_refusal
            ),
        })
    summary = summarize(rows)
    config_path = root / "run_config.json"
    suite_name = (
        Path(load_json(config_path)["suite"]).stem
        if config_path.is_file()
        else root.name
    )
    write_json(root / "results.json", rows)
    write_json(root / "summary.json", summary)
    write_report(root / "report.md", rows, summary, suite_name)
    print(f"[resummarized] {root}", flush=True)
    return 0


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, default=DEFAULT_SUITE)
    parser.add_argument("--mode", choices=("text", "voice"))
    parser.add_argument(
        "--knowledge", action="append", choices=("old", "atomic")
    )
    parser.add_argument(
        "--conditions", nargs="+", default=["isolated", "continuous"],
        choices=CONDITIONS,
    )
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--limit-sessions", type=int)
    parser.add_argument("--session", action="append")
    parser.add_argument("--resummarize", type=Path)
    parser.add_argument("--reset-after-turn", type=int, default=3)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model-path", type=Path, default=ROOT / "model")
    parser.add_argument(
        "--ref-audio", type=Path, default=ROOT / "assets/ref_audio.wav"
    )
    parser.add_argument(
        "--audio-dir", type=Path, default=DEFAULT_AUDIO_DIR
    )
    parser.add_argument(
        "--asr-cache", type=Path, default=DEFAULT_ASR_CACHE
    )
    parser.add_argument("--input-asr-url")
    parser.add_argument("--answer-asr-url")
    parser.add_argument("--full-text", action=argparse.BooleanOptionalAction,
                        default=True)
    args = parser.parse_args()
    if args.resummarize:
        return args
    if not args.mode:
        parser.error("--mode is required unless --resummarize is used")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.limit_sessions is not None and args.limit_sessions < 1:
        parser.error("--limit-sessions must be positive")
    if args.reset_after_turn < 1:
        parser.error("--reset-after-turn must be positive")
    args.retrieval_config = RetrievalConfig(
        title_only=not args.full_text,
        backend="tfidf",
        min_score=None,
    )
    return args


def main():
    args = parse_args()
    if args.resummarize:
        return resummarize(args.resummarize)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
