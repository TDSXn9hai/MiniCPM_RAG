#!/usr/bin/env python3
"""WebSocket console for streaming voice RAG evaluation."""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
from pathlib import Path
import threading
from typing import Any, Callable

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
import numpy as np

from rag_pipeline import RetrievalConfig
from streaming_audio_rag import StreamingAudioRAGPipeline, VADConfig


STATIC_DIR = Path(__file__).resolve().parent / "static"


def _jsonable(value):
    if isinstance(value, np.ndarray):
        audio = np.asarray(value, "<f4").reshape(-1)
        return base64.b64encode(audio.tobytes()).decode("ascii")
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def create_app(
    *,
    knowledge_path,
    backend_factory: Callable[[], object],
    runtime_factory: Callable[[], object],
    output_dir,
    retrieval_config_factory: Callable[[], RetrievalConfig] | None = None,
    pipeline_factory: Callable[[], StreamingAudioRAGPipeline] | None = None,
    qwen_asr_url: str = "http://127.0.0.1:18180",
    vad_config: VADConfig | None = None,
) -> FastAPI:
    app = FastAPI(title="MiniCPM Streaming RAG Console")
    knowledge_path = Path(knowledge_path).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    retrieval_config_factory = retrieval_config_factory or RetrievalConfig

    def make_pipeline():
        if pipeline_factory is not None:
            return pipeline_factory()
        return StreamingAudioRAGPipeline(
            runtime_factory(),
            None,
            knowledge_path,
            retrieval_config_factory(),
            asr_backend_factory=backend_factory,
        )

    app.state.knowledge_path = knowledge_path
    app.state.output_dir = output_dir
    app.state.pipeline = None
    app.state.status = "loading"
    app.state.error = None
    app.state.warmup_lock = threading.Lock()
    app.state.qwen_asr_url = qwen_asr_url
    default_retrieval = retrieval_config_factory()
    vad_config = vad_config or VADConfig()

    def get_pipeline():
        if app.state.pipeline is None:
            app.state.pipeline = make_pipeline()
        return app.state.pipeline

    async def warmup():
        if app.state.status == "ready":
            return
        async with app.state._async_lock:
            if app.state.status == "ready":
                return
            try:
                await asyncio.to_thread(get_pipeline().warmup)
                app.state.status = "ready"
                app.state.error = None
            except BaseException as exc:
                app.state.status = "error"
                app.state.error = str(exc)
                raise

    app.state._async_lock = asyncio.Lock()

    @app.get("/api/health")
    async def health():
        try:
            await warmup()
        except BaseException:
            pass
        return {
            "status": app.state.status,
            "error": app.state.error,
            "knowledge": str(knowledge_path),
            "qwen_asr_url": qwen_asr_url,
            "audio_persistence": False,
        }

    @app.websocket("/ws/console")
    async def console_ws(websocket: WebSocket):
        await websocket.accept()
        try:
            await warmup()
        except BaseException as exc:
            await websocket.send_json(
                {"type": "session.error", "message": str(exc)}
            )
            await websocket.close()
            return

        try:
            await websocket.send_json(
                {
                    "type": "session.ready",
                    "knowledge": str(knowledge_path),
                    "input_format": "pcm_f32le_16000",
                    "output_format": "pcm_f32le_24000",
                    "chunk_samples": 16000,
                    "audio_persistence": False,
                    "retrieval_backend": default_retrieval.backend,
                    "split_subquestions": default_retrieval.split_subquestions,
                    "embedding_lexical_rescue": (
                        default_retrieval.embedding_lexical_rescue
                    ),
                    "continuous_session": True,
                }
            )
        except WebSocketDisconnect:
            return

        loop = asyncio.get_running_loop()
        event_queue: asyncio.Queue = asyncio.Queue()
        holder = {
            "continuous": None,
            "samples": 0,
            "last_sequence": -1,
            "session_active": False,
            "capture_active": False,
            "retrieval_config": None,
        }

        def emit(event: dict):
            loop.call_soon_threadsafe(event_queue.put_nowait, event)

        async def sender():
            while True:
                event = await event_queue.get()
                await websocket.send_json(_jsonable(event))

        sender_task = asyncio.create_task(sender())

        def protocol_error(code: str, message: str):
            emit(
                {
                    "type": "turn.error",
                    "code": code,
                    "message": message,
                    "t_ms": 0.0,
                }
            )

        def parse_retrieval_config(message):
            retrieval = message.get("retrieval") or {}
            if not retrieval:
                return None, None
            try:
                min_score = retrieval.get("min_score")
                return RetrievalConfig(
                    top_k=int(retrieval.get("top_k", 3)),
                    min_score=(
                        float(min_score) if min_score is not None else None
                    ),
                    max_evidence_chars=int(
                        retrieval.get("max_evidence_chars", 900)
                    ),
                    min_shared_bigrams=int(
                        retrieval.get("min_shared_bigrams", 2)
                    ),
                    title_only=bool(retrieval.get("title_only", False)),
                    backend=str(
                        retrieval.get("backend", default_retrieval.backend)
                    ),
                    embedding_model_path=str(retrieval.get(
                        "embedding_model_path",
                        default_retrieval.embedding_model_path,
                    )),
                    embedding_device=str(retrieval.get(
                        "embedding_device",
                        default_retrieval.embedding_device,
                    )),
                    embedding_batch_size=int(retrieval.get(
                        "embedding_batch_size",
                        default_retrieval.embedding_batch_size,
                    )),
                    embedding_query_prefix=str(retrieval.get(
                        "embedding_query_prefix",
                        default_retrieval.embedding_query_prefix,
                    )),
                    embedding_cache_dir=str(retrieval.get(
                        "embedding_cache_dir",
                        default_retrieval.embedding_cache_dir,
                    )),
                    split_subquestions=bool(retrieval.get(
                        "split_subquestions",
                        default_retrieval.split_subquestions,
                    )),
                    per_subquery_k=int(retrieval.get(
                        "per_subquery_k",
                        default_retrieval.per_subquery_k,
                    )),
                    embedding_lexical_rescue=bool(retrieval.get(
                        "embedding_lexical_rescue",
                        default_retrieval.embedding_lexical_rescue,
                    )),
                ), None
            except (TypeError, ValueError) as exc:
                return None, str(exc)

        async def stop_continuous_session():
            session = holder["continuous"]
            was_active = holder["session_active"] or session is not None
            holder["continuous"] = None
            holder["session_active"] = False
            holder["capture_active"] = False
            if session is not None:
                session.cancel()
                try:
                    await asyncio.to_thread(session.wait, 5)
                except BaseException:
                    pass
            if was_active:
                try:
                    await asyncio.to_thread(get_pipeline().end_session)
                except BaseException:
                    pass

        try:
            while True:
                message: Any = await websocket.receive_json()
                kind = message.get("type")

                if kind == "session.start":
                    if holder["session_active"]:
                        emit({
                            "type": "session.started",
                            "active": True,
                            "continuous": True,
                            "reset_on_turn": False,
                            "listen_while_asr": True,
                            "vad_start_rms": vad_config.start_rms,
                            "vad_continue_rms": vad_config.continue_rms,
                        })
                        continue
                    retrieval_config, error = parse_retrieval_config(message)
                    if error is not None:
                        protocol_error("invalid_retrieval_config", error)
                        continue
                    try:
                        session = await asyncio.to_thread(
                            get_pipeline().start_continuous_session,
                            emit,
                            retrieval_config=retrieval_config,
                            vad_config=vad_config,
                        )
                    except BaseException as exc:
                        protocol_error("session_start_failed", str(exc))
                        continue
                    holder["continuous"] = session
                    holder["session_active"] = True
                    holder["capture_active"] = False
                    holder["retrieval_config"] = retrieval_config
                    holder["samples"] = 0
                    holder["last_sequence"] = -1
                    emit({
                        "type": "session.started",
                        "active": True,
                        "continuous": True,
                        "reset_on_turn": False,
                        "listen_while_asr": True,
                        "all_audio_to_model": True,
                        "vad_gates_asr": True,
                        "real_audio_injection": True,
                        "vad_start_rms": vad_config.start_rms,
                        "vad_continue_rms": vad_config.continue_rms,
                        "vad_noise_floor": vad_config.noise_floor_rms,
                        "vad_noise_multiplier": vad_config.noise_multiplier,
                    })
                    continue

                if kind == "session.end":
                    await stop_continuous_session()
                    emit({"type": "session.ended", "active": False})
                    continue

                if kind == "input.start":
                    if not holder["session_active"]:
                        protocol_error(
                            "session_not_started",
                            "send session.start before input.start",
                        )
                        continue
                    if int(message.get("sample_rate", 16000)) != 16000:
                        protocol_error("invalid_sample_rate", "sample_rate must be 16000")
                        continue
                    if holder["capture_active"]:
                        protocol_error(
                            "input_already_started",
                            "continuous capture is already active",
                        )
                        continue
                    holder["capture_active"] = True
                    holder["samples"] = 0
                    holder["last_sequence"] = -1
                    emit({
                        "type": "input.started",
                        "sample_rate": 16000,
                        "continuous": True,
                        "chunk_samples": 16000,
                    })
                    continue

                if kind == "input.audio.append":
                    session = holder["continuous"]
                    if session is None or not holder["capture_active"]:
                        protocol_error("input_not_started", "send input.start first")
                        continue
                    sequence = int(message.get("sequence", -1))
                    if sequence <= holder["last_sequence"]:
                        protocol_error("invalid_sequence", "sequence must increase")
                        continue
                    try:
                        raw = base64.b64decode(
                            str(message.get("audio", "")), validate=True
                        )
                    except Exception:
                        protocol_error("invalid_audio", "audio must be base64 PCM")
                        continue
                    if len(raw) % 4:
                        protocol_error("invalid_audio", "PCM byte length must be multiple of 4")
                        continue
                    samples = np.frombuffer(raw, "<f4").astype(np.float32, copy=True)
                    if len(samples) > 16000:
                        protocol_error(
                            "invalid_pcm_length",
                            "PCM chunks must contain at most 16000 samples",
                        )
                        continue
                    if not samples.size or not np.isfinite(samples).all():
                        protocol_error("invalid_audio", "PCM must be finite and nonempty")
                        continue
                    if len(samples) < 16000:
                        samples = np.pad(samples, (0, 16000 - len(samples)))
                    try:
                        await asyncio.to_thread(session.append_audio, samples)
                    except BaseException as exc:
                        protocol_error("audio_rejected", str(exc))
                        continue
                    holder["samples"] += len(samples)
                    holder["last_sequence"] = sequence
                    continue

                if kind == "input.end":
                    if not holder["capture_active"]:
                        protocol_error("input_not_started", "no active turn")
                        continue
                    session = holder["continuous"]
                    if session is not None:
                        await asyncio.to_thread(session.end_capture)
                    holder["capture_active"] = False
                    emit({"type": "input.ended"})
                    continue

                if kind == "input.cancel":
                    protocol_error(
                        "unsupported_message",
                        "continuous sessions stop with session.end",
                    )
                    continue

                if kind == "session.reset":
                    if not holder["session_active"]:
                        protocol_error(
                            "session_not_started",
                            "send session.start before resetting",
                        )
                        continue
                    retrieval_config = holder["retrieval_config"]
                    capture_active = holder["capture_active"]
                    await stop_continuous_session()
                    try:
                        session = await asyncio.to_thread(
                            get_pipeline().start_continuous_session,
                            emit,
                            retrieval_config=retrieval_config,
                            vad_config=vad_config,
                        )
                    except BaseException as exc:
                        protocol_error("session_reset_failed", str(exc))
                        continue
                    holder["continuous"] = session
                    holder["session_active"] = True
                    holder["capture_active"] = capture_active
                    holder["retrieval_config"] = retrieval_config
                    emit({"type": "session.reset", "active": True})
                    continue

                if kind == "playback.state":
                    session = holder["continuous"]
                    if session is not None:
                        session.set_playback_active(bool(message.get("active")))
                    continue

                protocol_error("unsupported_message", f"unsupported type: {kind}")
        except (WebSocketDisconnect, RuntimeError, asyncio.CancelledError):
            pass
        finally:
            await stop_continuous_session()
            sender_task.cancel()
            try:
                await sender_task
            except BaseException:
                pass

    @app.get("/")
    async def index():
        return RedirectResponse("/console")

    @app.get("/console")
    async def console_page():
        return FileResponse(STATIC_DIR / "console" / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


def _build_parser():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--knowledge", type=Path, default=root / "knowledge/squad_zh_25.json")
    retrieval_mode = parser.add_mutually_exclusive_group()
    retrieval_mode.add_argument(
        "--full-text", dest="title_only", action="store_false",
        help="index title and content (default)",
    )
    retrieval_mode.add_argument(
        "--title-only", dest="title_only", action="store_true",
        help="index titles only",
    )
    parser.set_defaults(title_only=False)
    parser.add_argument(
        "--retrieval-backend", choices=("tfidf", "embedding"), default="tfidf",
    )
    parser.add_argument("--min-score", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--max-evidence-chars", type=int, default=900)
    parser.add_argument(
        "--embedding-model", type=Path,
        default=root / "models/bge-small-zh-v1.5",
    )
    parser.add_argument("--embedding-device", default="cpu")
    parser.add_argument("--embedding-batch-size", type=int, default=32)
    parser.add_argument(
        "--embedding-cache", type=Path,
        default=root / "outputs/cache/retrieval_embeddings",
    )
    parser.add_argument("--split-subquestions", action="store_true")
    parser.add_argument("--per-subquery-k", type=int, default=3)
    parser.add_argument(
        "--embedding-lexical-rescue",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--model-path", type=Path, default=root / "model")
    parser.add_argument("--ref-audio", type=Path, default=root / "assets/ref_audio.wav")
    parser.add_argument("--qwen-asr-url", default="http://127.0.0.1:18180")
    parser.add_argument("--vad-start-rms", type=float, default=0.03)
    parser.add_argument("--vad-continue-rms", type=float, default=0.015)
    parser.add_argument("--vad-noise-floor", type=float, default=0.02)
    parser.add_argument("--vad-noise-multiplier", type=float, default=2.5)
    parser.add_argument("--vad-silence-seconds", type=float, default=2.0)
    parser.add_argument("--vad-max-speech-seconds", type=float, default=20.0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8005)
    parser.add_argument("--ssl-certfile", type=Path)
    parser.add_argument("--ssl-keyfile", type=Path)
    parser.add_argument("--output", type=Path, default=root / "outputs/console")
    return parser


def main() -> int:
    import uvicorn
    from async_audio_rag import Qwen3ASRHTTPBackend
    from official_runtime import OfficialDuplexRuntime

    args = _build_parser().parse_args()
    if args.vad_silence_seconds <= 0 or args.vad_max_speech_seconds <= 0:
        raise SystemExit("VAD duration arguments must be positive")
    vad_config = VADConfig(
        start_rms=args.vad_start_rms,
        continue_rms=args.vad_continue_rms,
        noise_floor_rms=args.vad_noise_floor,
        noise_multiplier=args.vad_noise_multiplier,
        silence_units=max(1, int(round(args.vad_silence_seconds))),
        max_speech_units=max(1, int(round(args.vad_max_speech_seconds))),
    )
    app = create_app(
        knowledge_path=args.knowledge,
        backend_factory=lambda: Qwen3ASRHTTPBackend(args.qwen_asr_url),
        runtime_factory=lambda: OfficialDuplexRuntime(
            model_path=args.model_path,
            ref_audio_path=args.ref_audio,
            device=args.device,
        ),
        output_dir=args.output,
        retrieval_config_factory=lambda: RetrievalConfig(
            top_k=args.top_k,
            min_score=args.min_score,
            max_evidence_chars=args.max_evidence_chars,
            title_only=args.title_only,
            backend=args.retrieval_backend,
            embedding_model_path=str(args.embedding_model),
            embedding_device=args.embedding_device,
            embedding_batch_size=args.embedding_batch_size,
            embedding_cache_dir=str(args.embedding_cache),
            split_subquestions=args.split_subquestions,
            per_subquery_k=args.per_subquery_k,
            embedding_lexical_rescue=args.embedding_lexical_rescue,
        ),
        qwen_asr_url=args.qwen_asr_url,
        vad_config=vad_config,
    )
    if bool(args.ssl_certfile) != bool(args.ssl_keyfile):
        raise SystemExit("--ssl-certfile and --ssl-keyfile must be provided together")
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        ssl_certfile=str(args.ssl_certfile) if args.ssl_certfile else None,
        ssl_keyfile=str(args.ssl_keyfile) if args.ssl_keyfile else None,
        log_level="info",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
