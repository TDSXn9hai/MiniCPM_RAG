"""Run the real-audio MiniCPM retrieval matrix for one knowledge base."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time

import librosa
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from async_audio_rag import (
    ASRRetrievalWorker,
    AsyncAudioRAGPipeline,
    Qwen3ASRHTTPBackend,
    Qwen3ASRStreaming,
)
from official_runtime import OfficialDuplexRuntime
from rag_pipeline import RAGRetriever, RetrievalConfig
from test_e2e_voice_rag import load_question_suite, run_one


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def audio_digest(audio):
    values = np.asarray(audio, np.float32)
    return hashlib.sha256(values.tobytes()).hexdigest()


class CachedInputASR:
    device = "cuda:0"

    def __init__(self, entries):
        self.entries = entries
        self.calls = 0

    def prepare(self):
        pass

    def transcribe(self, audio):
        self.calls += 1
        digest = audio_digest(audio)
        entry = self.entries.get(digest)
        if entry is None:
            raise KeyError(f"input ASR cache miss: {digest}")
        metadata = dict(entry.get("metadata", {}))
        metadata["cached_input_asr"] = True
        return entry["text"], metadata

    def close(self):
        pass


class CachedAnswerASR:
    def __init__(self, path, asr_url):
        payload = load_json(path)
        self.entries = {
            entry["sha256"]: entry
            for entry in payload["entries"]
        }
        self.backend = Qwen3ASRStreaming(
            Qwen3ASRHTTPBackend(asr_url),
            chunk_size_sec=1.0,
        )

    def prepare(self):
        self.backend.prepare()

    def transcribe(self, audio):
        digest = audio_digest(audio)
        entry = self.entries.get(digest)
        if entry is None:
            return self.backend.transcribe(audio)
        metadata = dict(entry.get("metadata", {}))
        metadata["cached_answer_asr"] = True
        return entry["text"], metadata

    @property
    def state(self):
        return self.backend.state

    @state.setter
    def state(self, value):
        self.backend.state = value

    def close(self):
        self.backend.close()


def matrix_paths(config):
    root = Path(config["audio_root"])
    variants = []
    for item in config["variants"]:
        questions = load_question_suite(item["questions"])
        variants.append({
            **item,
            "questions": questions,
            "audio_dir": Path(item["audio_dir"]).resolve(),
        })
    return variants


def prepare_asr_cache(config, cache_path, asr_url):
    variants = matrix_paths(config)
    entries = {}
    if cache_path.is_file():
        payload = load_json(cache_path)
        entries = {
            entry["sha256"]: entry
            for entry in payload.get("entries", [])
        }
    backend = Qwen3ASRStreaming(
        Qwen3ASRHTTPBackend(asr_url),
        chunk_size_sec=1.0,
    )
    backend.prepare()
    processed = 0
    try:
        for variant in variants:
            for index, _ in enumerate(variant["questions"]["questions"]):
                path = variant["audio_dir"] / f"q{index}.wav"
                audio, _ = librosa.load(path, sr=16000, mono=True)
                digest = audio_digest(audio)
                if digest in entries:
                    continue
                backend.state = None
                text, metadata = backend.transcribe(audio)
                entries[digest] = {
                    "sha256": digest,
                    "text": text,
                    "metadata": metadata,
                    "input_audio": str(path),
                }
                processed += 1
                if processed % 10 == 0:
                    payload = {
                        "version": 1,
                        "entries": sorted(entries.values(), key=lambda x: x["sha256"]),
                    }
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    cache_path.write_text(
                        json.dumps(payload, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                    print(f"ASR cache: {processed} new entries", flush=True)
    finally:
        backend.close()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps({
            "version": 1,
            "entries": sorted(entries.values(), key=lambda x: x["sha256"]),
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"ASR cache ready: {len(entries)} entries", flush=True)


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def summarize_cell(rows):
    return {
        "questions": len(rows),
        "target_count": sum(row.get("target_count", 0) for row in rows),
        "hit_count": sum(row.get("hit_count", 0) for row in rows),
        "all_targets": sum(bool(row.get("hit")) for row in rows),
        "chain_complete": sum(bool(row.get("chain")) for row in rows),
        "raw_complete": sum(bool(row.get("raw_match")) for row in rows),
        "spoken_complete": sum(bool(row.get("spoken_match")) for row in rows),
        "passed": sum(bool(row.get("passed")) for row in rows),
        "errors": sum("error" in row for row in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--matrix", type=Path,
        default=ROOT / "tests/questions/ecommerce_robot_vacuum_voice_matrix.json",
    )
    parser.add_argument("--knowledge", required=False)
    parser.add_argument(
        "--prepare-asr-cache", type=Path,
        help="precompute input-question ASR and exit",
    )
    parser.add_argument("--asr-cache", type=Path)
    parser.add_argument("--asr-url", default="http://127.0.0.1:18180")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--variant", action="append")
    parser.add_argument("--mode", action="append")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = load_json(args.matrix)
    if args.prepare_asr_cache:
        prepare_asr_cache(config, args.prepare_asr_cache, args.asr_url)
        return 0
    if not args.knowledge:
        parser.error("--knowledge is required unless --prepare-asr-cache is used")
    if not args.asr_cache or not args.asr_cache.is_file():
        parser.error("--asr-cache must point to a prepared cache")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.repeats < 1:
        parser.error("--repeats must be positive")

    knowledge_items = {
        item["name"]: item["path"]
        for item in config["knowledge_bases"]
    }
    if args.knowledge not in knowledge_items:
        parser.error(f"unknown knowledge name: {args.knowledge}")
    knowledge_path = (ROOT / knowledge_items[args.knowledge]).resolve()
    variants = matrix_paths(config)
    if args.variant:
        requested = set(args.variant)
        variants = [item for item in variants if item["name"] in requested]
    modes = config["modes"]
    if args.mode:
        requested = set(args.mode)
        modes = [item for item in modes if item["name"] in requested]
    if not variants or not modes:
        parser.error("variant/mode selection is empty")

    output = args.output or (
        ROOT / "outputs/voice_retrieval_matrix" /
        f"{time.strftime('%Y%m%d_%H%M%S')}_{args.knowledge}"
    )
    output.mkdir(parents=True, exist_ok=True)
    config_payload = {
        "knowledge": args.knowledge,
        "knowledge_path": str(knowledge_path),
        "variants": [item["name"] for item in variants],
        "modes": [item["name"] for item in modes],
        "repeats": args.repeats,
        "asr_cache": str(args.asr_cache.resolve()),
        "asr_url": args.asr_url,
    }
    write_json(output / "run_config.json", config_payload)

    cache_payload = load_json(args.asr_cache)
    cached_asr = CachedInputASR({
        entry["sha256"]: entry
        for entry in cache_payload["entries"]
    })
    answer_asr = CachedAnswerASR(args.asr_cache, args.asr_url)
    answer_asr.prepare()

    retrievers = {}
    retrieval_configs = {}
    for mode in modes:
        retrieval_config = RetrievalConfig(
            title_only=False,
            backend=mode["backend"],
            split_subquestions=bool(mode["split_subquestions"]),
            embedding_lexical_rescue=bool(mode["embedding_lexical_rescue"]),
            min_score=None,
        )
        retriever = RAGRetriever(knowledge_path, retrieval_config)
        retriever.prepare()
        retrievers[mode["name"]] = retriever
        retrieval_configs[mode["name"]] = retrieval_config

    runtime = OfficialDuplexRuntime(
        model_path=ROOT / "model",
        ref_audio_path=ROOT / "assets/ref_audio.wav",
        device="cuda:0",
    )
    initial_mode = modes[0]["name"]
    worker = ASRRetrievalWorker(
        cached_asr, retrievers[initial_mode]
    )
    pipeline = AsyncAudioRAGPipeline(worker, runtime)
    all_rows = []
    try:
        pipeline.warmup()
        for variant in variants:
            questions = variant["questions"]["questions"]
            if args.limit:
                questions = questions[:args.limit]
            for mode in modes:
                mode_name = mode["name"]
                cell_dir = output / variant["name"] / mode_name
                cell_dir.mkdir(parents=True, exist_ok=True)
                result_path = cell_dir / "results.json"
                if args.resume and result_path.is_file():
                    existing = load_json(result_path)
                    if len(existing) == len(questions) * args.repeats:
                        all_rows.extend(existing)
                        print(f"resume {variant['name']}/{mode_name}", flush=True)
                        continue
                worker.retriever = retrievers[mode_name]
                rows = []
                for repeat in range(1, args.repeats + 1):
                    for index, case in enumerate(questions):
                        try:
                            row = run_one(
                                pipeline, answer_asr,
                                variant["audio_dir"] / f"q{index}.wav",
                                cell_dir, index, repeat, case,
                            )
                        except Exception as exc:
                            row = {
                                "question_id": case["id"],
                                "question": case["question"],
                                "repeat": repeat,
                                "error": repr(exc),
                            }
                        row.update({
                            "question_index": index,
                            "knowledge": args.knowledge,
                            "knowledge_path": str(knowledge_path),
                            "variant": variant["name"],
                            "mode": mode_name,
                            "backend": mode["backend"],
                            "split_subquestions": bool(
                                mode["split_subquestions"]
                            ),
                            "embedding_lexical_rescue": bool(
                                mode["embedding_lexical_rescue"]
                            ),
                            "effective_min_score": (
                                retrieval_configs[mode_name].effective_min_score
                            ),
                        })
                        rows.append(row)
                        all_rows.append(row)
                        write_json(result_path, rows)
                summary = summarize_cell(rows)
                write_json(cell_dir / "summary.json", summary)
                print(json.dumps({
                    "knowledge": args.knowledge,
                    "variant": variant["name"],
                    "mode": mode_name,
                    **summary,
                }, ensure_ascii=False), flush=True)
    finally:
        worker.close()
        answer_asr.close()
        runtime.close()
    write_json(output / "results.json", all_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
