"""Streaming PCM coordination for ASR, speculative retrieval and MiniCPM."""
from __future__ import annotations

from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from dataclasses import dataclass
import itertools
from pathlib import Path
import queue
import threading
import time
from typing import Callable, Literal

import numpy as np

from official_runtime import build_rag_prompt
from rag_pipeline import RAGRetriever


@dataclass(frozen=True)
class ASRUpdate:
    kind: Literal["partial", "final"]
    revision: int
    text: str
    sequence: int
    started_s: float
    finished_s: float
    metadata: dict


@dataclass(frozen=True)
class RetrievalUpdate:
    kind: Literal["partial", "final"]
    revision: int
    retrieval: object
    started_s: float
    finished_s: float
    thread_id: int


class BackpressureError(RuntimeError):
    pass


_START = object()
_FINISH = object()
_CANCEL = object()
_CLOSE = object()


class StreamingASRWorker:
    """Consume ordered 1-second PCM chunks on one background thread."""

    def __init__(
        self,
        backend,
        *,
        language: str = "Chinese",
        on_update: Callable[[ASRUpdate], None],
        on_error: Callable[[BaseException], None] | None = None,
        close_backend: bool = True,
        queue_size: int = 0,
    ) -> None:
        self.backend = backend
        self.language = language
        self.on_update = on_update
        self.on_error = on_error
        self.close_backend = close_backend
        self._queue: queue.Queue = queue.Queue(maxsize=queue_size)
        self._thread = threading.Thread(
            target=self._run, name="streaming-asr", daemon=True
        )
        self._thread.start()
        self._state = None
        self._revision = 0
        self._sequence = 0
        self._accepting = True
        self._finished = False
        self._closed = False
        self._canceled = False
        self._closed_event = threading.Event()
        self._started_event = threading.Event()
        self._start_error = None

    def _cancel_backend(self) -> None:
        if self._state is None:
            return
        cancel = getattr(self.backend, "cancel_streaming_transcribe", None)
        if cancel is not None:
            try:
                cancel(self._state)
            except Exception:
                pass
        self._state = None

    def _emit(self, kind, text, started_s, finished_s, metadata):
        if self._canceled:
            return
        update = ASRUpdate(
            kind=kind,
            revision=self._revision,
            text=text,
            sequence=self._sequence,
            started_s=started_s,
            finished_s=finished_s,
            metadata={**metadata, "thread_id": threading.get_ident()},
        )
        self._revision += 1
        self.on_update(update)

    def _fail(self, exc: BaseException) -> None:
        self._accepting = False
        if self.on_error is not None:
            self.on_error(exc)

    def _run(self) -> None:
        try:
            while True:
                item = self._queue.get()
                try:
                    if item is _CLOSE:
                        return
                    if item is _CANCEL:
                        self._cancel_backend()
                        return
                    if item is _START:
                        try:
                            self._state = self.backend.init_streaming_state(
                                context="",
                                language=self.language,
                                unfixed_chunk_num=2,
                                unfixed_token_num=5,
                                chunk_size_sec=1.0,
                            )
                        except BaseException as exc:
                            self._start_error = exc
                            raise
                        finally:
                            self._started_event.set()
                        continue
                    if item is _FINISH:
                        started = time.perf_counter()
                        result = self.backend.finish_streaming_transcribe(self._state)
                        finished = time.perf_counter()
                        text = _result_text(result)
                        metadata = dict(result) if isinstance(result, dict) else {}
                        metadata.pop("text", None)
                        self._emit("final", text, started, finished, metadata)
                        self._state = None
                        continue

                    started = time.perf_counter()
                    result = self.backend.streaming_transcribe(item, self._state)
                    finished = time.perf_counter()
                    if self._canceled:
                        self._cancel_backend()
                        return
                    text = _result_text(result)
                    if text:
                        metadata = dict(result) if isinstance(result, dict) else {}
                        metadata.pop("text", None)
                        self._emit("partial", text, started, finished, metadata)
                    self._sequence += 1
                finally:
                    self._queue.task_done()
        except BaseException as exc:
            if not self._canceled:
                self._fail(exc)
        finally:
            if self.close_backend:
                try:
                    self.backend.close()
                except Exception as exc:
                    self._fail(exc)
            self._closed_event.set()

    def start(self) -> None:
        if self._closed:
            raise RuntimeError("ASR worker is closed")
        self._queue.put(_START)
        if not self._started_event.wait(30):
            raise RuntimeError("ASR worker did not initialize within 30 seconds")
        if self._start_error is not None:
            raise RuntimeError("ASR worker failed to initialize") from self._start_error

    def append(self, audio: np.ndarray) -> None:
        if self._closed:
            raise RuntimeError("ASR worker is closed")
        if self._finished:
            raise RuntimeError("ASR worker is finished")
        if not self._accepting:
            raise RuntimeError("ASR worker is not accepting audio")
        audio = np.asarray(audio, np.float32)
        if audio.ndim != 1 or audio.shape[0] != 16000:
            self._fail(ValueError("ASR audio chunks must contain exactly 16000 samples"))
            return
        if not np.isfinite(audio).all():
            self._fail(ValueError("ASR audio chunks must contain finite samples"))
            return
        try:
            self._queue.put_nowait(audio.copy())
        except queue.Full as exc:
            error = BackpressureError("ASR worker queue is full")
            self._fail(error)
            raise error from exc

    def finish(self) -> None:
        if self._closed:
            raise RuntimeError("ASR worker is closed")
        if not self._accepting:
            raise RuntimeError("ASR worker is not accepting audio")
        self._accepting = False
        self._finished = True
        self._queue.put(_FINISH)

    def cancel(self) -> None:
        if self._canceled or self._closed:
            return
        self._canceled = True
        self._accepting = False
        self._finished = True
        while True:
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except queue.Empty:
                break
        try:
            self._queue.put_nowait(_CANCEL)
        except queue.Full:
            pass

    def wait_closed(self, timeout: float | None = None) -> bool:
        return self._closed_event.wait(timeout)

    def close(self) -> None:
        if self._closed:
            self._closed_event.wait()
            return
        self._closed = True
        self._accepting = False
        if not self._canceled:
            self._queue.put(_CLOSE)
        self._thread.join()


def _result_text(result) -> str:
    if result is None:
        return ""
    if isinstance(result, str):
        return result.strip()
    if isinstance(result, dict):
        return str(result.get("text", "")).strip()
    return str(getattr(result, "text", "")).strip()


class LatestWinsRetrievalWorker:
    """Run final first, otherwise only the newest queued speculative query."""

    def __init__(
        self,
        retriever,
        *,
        on_update: Callable[[RetrievalUpdate], None],
        on_error: Callable[[BaseException], None] | None = None,
    ) -> None:
        self.retriever = retriever
        self.on_update = on_update
        self.on_error = on_error
        self._queue: queue.PriorityQueue = queue.PriorityQueue()
        self._counter = itertools.count()
        self._latest_revision = -1
        self._final_revision = -1
        self._closed = False
        self._thread = threading.Thread(
            target=self._run, name="streaming-rag", daemon=True
        )
        self._thread.start()

    def submit(self, revision: int, query: str, kind: Literal["partial", "final"]) -> None:
        if self._closed:
            raise RuntimeError("retrieval worker is closed")
        if kind not in {"partial", "final"}:
            raise ValueError("retrieval kind must be 'partial' or 'final'")
        query = str(query).strip()
        if not query:
            return
        revision = int(revision)
        if kind == "final":
            self._final_revision = max(self._final_revision, revision)
        self._latest_revision = max(self._latest_revision, revision)
        priority = 0 if kind == "final" else 1
        self._queue.put((priority, -revision, next(self._counter), kind, revision, query))

    def _run(self) -> None:
        while True:
            priority, _, _, kind, revision, query = self._queue.get()
            try:
                if priority == 2:
                    return
                if kind == "partial" and (
                    revision < self._latest_revision
                    or revision <= self._final_revision
                ):
                    continue
                started = time.perf_counter()
                retrieval = self.retriever.retrieve(query)
                finished = time.perf_counter()
                if kind == "partial" and revision <= self._final_revision:
                    continue
                self.on_update(
                    RetrievalUpdate(
                        kind,
                        revision,
                        retrieval,
                        started,
                        finished,
                        threading.get_ident(),
                    )
                )
            except BaseException as exc:
                if self.on_error is not None:
                    self.on_error(exc)
            finally:
                self._queue.task_done()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._queue.put((2, 0, next(self._counter), "close", 0, ""))
        self._thread.join()


@dataclass(frozen=True)
class VADConfig:
    start_rms: float = 0.03
    continue_rms: float = 0.015
    frame_samples: int = 800
    min_start_frames: int = 3
    silence_units: int = 2
    noise_floor_rms: float = 0.02
    noise_multiplier: float = 2.5
    continue_noise_multiplier: float = 1.5
    noise_adaptation: float = 0.1
    max_speech_units: int = 20

    def __post_init__(self):
        if not 0 <= self.continue_rms <= self.start_rms:
            raise ValueError("VAD thresholds must satisfy 0 <= continue <= start")
        if self.frame_samples < 1 or self.min_start_frames < 1:
            raise ValueError("VAD frame settings must be positive")
        if self.silence_units < 1:
            raise ValueError("VAD silence_units must be positive")
        if self.noise_floor_rms < 0 or self.noise_multiplier < 1:
            raise ValueError("VAD noise settings are invalid")
        if self.continue_noise_multiplier < 1:
            raise ValueError("VAD continue_noise_multiplier must be >= 1")
        if not 0 < self.noise_adaptation <= 1:
            raise ValueError("VAD noise_adaptation must be in (0, 1]")
        if self.max_speech_units < 1:
            raise ValueError("VAD max_speech_units must be positive")


@dataclass(frozen=True)
class VADUpdate:
    active: bool
    started: bool
    ended: bool
    feed_asr: bool
    rms: float
    speech_frames: int
    silence_units: int
    speech_units: int
    start_threshold: float
    continue_threshold: float
    noise_floor_rms: float


class EnergyVAD:
    """One-second unit VAD with start/continue thresholds and hysteresis."""

    def __init__(self, config: VADConfig | None = None) -> None:
        self.config = config or VADConfig()
        self.active = False
        self._silence_units = 0
        self._speech_units = 0
        self.noise_floor_rms = self.config.noise_floor_rms

    @staticmethod
    def rms(audio: np.ndarray) -> float:
        values = np.asarray(audio, np.float32)
        return float(np.sqrt(np.mean(values * values))) if values.size else 0.0

    def reset(self) -> None:
        self.active = False
        self._silence_units = 0
        self._speech_units = 0

    def process(self, audio: np.ndarray) -> VADUpdate:
        values = np.asarray(audio, np.float32).reshape(-1)
        frame_size = self.config.frame_samples
        padded_size = (
            (values.size + frame_size - 1) // frame_size
        ) * frame_size
        if padded_size:
            padded = np.pad(values, (0, padded_size - values.size))
            frames = padded.reshape(-1, frame_size)
            frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
        else:
            frame_rms = np.zeros(0, np.float32)
        start_threshold = max(
            self.config.start_rms,
            self.noise_floor_rms * self.config.noise_multiplier,
        )
        continue_threshold = max(
            self.config.continue_rms,
            self.noise_floor_rms * self.config.continue_noise_multiplier,
        )
        start_frames = int(
            np.sum(frame_rms >= start_threshold)
        )
        active_frames = int(
            np.sum(frame_rms >= continue_threshold)
        )
        level = self.rms(values)

        started = False
        ended = False
        feed_asr = False
        if not self.active:
            if start_frames >= self.config.min_start_frames:
                self.active = True
                self._silence_units = 0
                self._speech_units = 1
                started = True
                feed_asr = True
            else:
                background_frames = frame_rms[frame_rms < start_threshold]
                if background_frames.size:
                    observed = float(np.median(background_frames))
                    alpha = self.config.noise_adaptation
                    self.noise_floor_rms = (
                        (1.0 - alpha) * self.noise_floor_rms
                        + alpha * observed
                    )
        elif active_frames > 0:
            self._silence_units = 0
            self._speech_units += 1
            feed_asr = True
            if self._speech_units >= self.config.max_speech_units:
                self.active = False
                ended = True
                feed_asr = False
        else:
            self._silence_units += 1
            if self._silence_units >= self.config.silence_units:
                self.active = False
                ended = True
                feed_asr = False
            else:
                feed_asr = True

        return VADUpdate(
            active=self.active,
            started=started,
            ended=ended,
            feed_asr=feed_asr,
            rms=level,
            speech_frames=start_frames,
            silence_units=self._silence_units,
            speech_units=self._speech_units,
            start_threshold=start_threshold,
            continue_threshold=continue_threshold,
            noise_floor_rms=self.noise_floor_rms,
        )


class ContinuousAudioRAGSession:
    """Keep all live PCM flowing into MiniCPM while VAD gates sidecar ASR."""

    def __init__(
        self,
        pipeline,
        on_event: Callable[[dict], None],
        retrieval_config,
        vad_config: VADConfig | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.runtime = pipeline.runtime
        self.on_event = on_event
        self.retrieval_config = retrieval_config
        self.vad = EnergyVAD(vad_config)
        self.audio_queue: queue.Queue = queue.Queue(
            maxsize=pipeline.queue_size
        )
        self.injection_queue: queue.Queue = queue.Queue(maxsize=1)
        self.hold_listen = threading.Event()
        self.model_speaking = threading.Event()
        self.answer_pending = threading.Event()
        self.playback_active = threading.Event()
        self.cancel_event = threading.Event()
        self._done = threading.Event()
        self._active = True
        self._closed = False
        self._error = None
        self._turn_counter = 0
        self._asr_worker = None
        self._asr_worker_turn_id = None
        self._asr_audio_units = {}
        self._asr_final_events = {}
        self._asr_timeout_timers = {}
        self._active_answer_turn = None
        self._answer_text = ""
        self._speaking_emitted = False
        self._turn_started = {}
        self._turn_retrieval = {}
        self._playback_guard_until = 0.0
        self._last_blocked_emit_s = 0.0
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="continuous-rag"
        )
        self.retriever = pipeline.retriever_factory(
            pipeline.knowledge_path, retrieval_config
        )
        prepare = getattr(self.retriever, "prepare", None)
        if prepare is not None:
            prepare()
        self._runtime_thread = threading.Thread(
            target=self._run_runtime,
            name="continuous-minicpm",
            daemon=True,
        )

    def start(self) -> None:
        self._runtime_thread.start()

    def _emit(self, kind: str, **payload) -> None:
        if not self._active and kind not in {"turn.error", "session.ended"}:
            return
        self.on_event({"type": kind, **payload})

    def _new_asr_backend(self):
        if self.pipeline.asr_backend_factory is not None:
            return self.pipeline.asr_backend_factory(), True
        if self.pipeline.asr_backend is not None:
            return self.pipeline.asr_backend, False
        raise RuntimeError("ASR backend is not configured")

    def append_audio(self, samples: np.ndarray) -> None:
        if not self._active:
            raise RuntimeError("continuous session is not accepting audio")
        audio = np.asarray(samples, np.float32).reshape(-1)
        if audio.size != 16000:
            raise ValueError("continuous PCM chunks require 16000 samples")
        if not np.isfinite(audio).all():
            raise ValueError("continuous PCM must contain finite samples")

        if (
            self.model_speaking.is_set()
            or self.playback_active.is_set()
            or self.answer_pending.is_set()
        ) and self._asr_worker is not None:
            worker = self._asr_worker
            self._asr_worker = None
            self.hold_listen.clear()
            self.vad.reset()
            worker.cancel()
            self._emit(
                "vad.speech.cancelled",
                reason="assistant_speaking",
            )
        elif (
            self.model_speaking.is_set()
            or self.playback_active.is_set()
            or self.answer_pending.is_set()
        ):
            self.vad.reset()

        if (
            self.model_speaking.is_set()
            or self.playback_active.is_set()
            or self.answer_pending.is_set()
        ):
            now = time.perf_counter()
            if (
                self.playback_active.is_set()
                and self._playback_guard_until > 0
                and now > self._playback_guard_until
            ):
                self.playback_active.clear()
                self._playback_guard_until = 0.0
                self._emit(
                    "playback.guard_expired",
                    restored_vad=True,
                )
                self.vad.reset()
                if not self.model_speaking.is_set() and not self.answer_pending.is_set():
                    vad = self.vad.process(audio)
                    if vad.started:
                        self._emit(
                            "vad.speech.start",
                            rms=vad.rms,
                            speech_frames=vad.speech_frames,
                            silence_units=vad.silence_units,
                            speech_units=vad.speech_units,
                            start_threshold=vad.start_threshold,
                            continue_threshold=vad.continue_threshold,
                            noise_floor_rms=vad.noise_floor_rms,
                        )
                        self._start_utterance(audio)
                    elif self._asr_worker is not None and vad.feed_asr:
                        self._asr_worker.append(audio)
                    self._enqueue_runtime_audio(audio)
                    return
            reason = (
                "model_speaking" if self.model_speaking.is_set()
                else "assistant_playback" if self.playback_active.is_set()
                else "answer_pending"
            )
            if now - self._last_blocked_emit_s >= 2.0:
                self._emit("vad.blocked", reason=reason)
                self._last_blocked_emit_s = now
            self._enqueue_runtime_audio(audio)
            return

        vad = self.vad.process(audio)
        if vad.started or vad.ended:
            self._emit(
                "vad.speech.start" if vad.started else "vad.speech.end",
                rms=vad.rms,
                speech_frames=vad.speech_frames,
                silence_units=vad.silence_units,
                speech_units=vad.speech_units,
                start_threshold=vad.start_threshold,
                continue_threshold=vad.continue_threshold,
                noise_floor_rms=vad.noise_floor_rms,
            )
        started_utterance = False
        if vad.started:
            try:
                self._start_utterance(audio)
            except BaseException:
                self.hold_listen.clear()
                raise
            started_utterance = True
        elif self._asr_worker is not None and vad.feed_asr:
            self._asr_worker.append(audio)
            self._asr_audio_units.setdefault(
                self._asr_worker_turn_id, []
            ).append(audio.copy())
        # Preserve capture order before ASR finalization can release retrieval.
        # Otherwise the VAD-ending unit can be timestamped after retrieval and
        # incorrectly consume the evidence injection intended for the next unit.
        if not started_utterance:
            self._enqueue_runtime_audio(audio)
        if vad.ended and self._asr_worker is not None:
            self._asr_worker.finish()
            self._schedule_asr_timeout(
                self._asr_worker_turn_id,
                self._asr_worker,
            )

    def _enqueue_runtime_audio(self, audio: np.ndarray) -> None:
        try:
            self.audio_queue.put_nowait((
                audio.copy(),
                time.perf_counter(),
            ))
        except queue.Full as exc:
            self._emit(
                "turn.error",
                code="backpressure",
                message="continuous MiniCPM audio queue is full",
            )
            raise BackpressureError(
                "continuous MiniCPM audio queue is full"
            ) from exc

    def _start_utterance(self, audio: np.ndarray) -> None:
        self._turn_counter += 1
        turn_id = f"live-{self._turn_counter}-{time.time_ns()}"
        self._turn_started[turn_id] = time.perf_counter()
        self._asr_audio_units[turn_id] = [audio.copy()]
        self._asr_final_events[turn_id] = threading.Event()
        self.hold_listen.set()
        self._emit(
            "turn.started",
            turn_id=turn_id,
            t_ms=0.0,
            source="vad",
        )
        # MiniCPM receives the onset unit before ASR backend initialization can
        # block the browser-facing websocket handler.
        self._enqueue_runtime_audio(audio)
        backend, close_backend = self._new_asr_backend()
        worker = StreamingASRWorker(
            backend,
            on_update=lambda update: self._on_asr(turn_id, worker, update),
            on_error=lambda exc: self._on_asr_error(turn_id, exc),
            close_backend=close_backend,
            queue_size=self.pipeline.queue_size,
        )
        self._asr_worker = worker
        self._asr_worker_turn_id = turn_id
        worker.start()
        worker.append(audio)

    def _on_asr(self, turn_id, worker, update: ASRUpdate) -> None:
        if not self._active:
            return
        elapsed = (
            max(0.0, update.finished_s - self._turn_started[turn_id])
            * 1000.0
        )
        self._emit(
            f"asr.{update.kind}",
            turn_id=turn_id,
            t_ms=elapsed,
            revision=update.revision,
            text=update.text,
            sequence=update.sequence,
            started_s=update.started_s,
            finished_s=update.finished_s,
            metadata=update.metadata,
            thread_id=update.metadata.get("thread_id"),
            asr_input_units=len(self._asr_audio_units.get(turn_id, [])),
        )
        if update.kind != "final":
            return
        final_event = self._asr_final_events.get(turn_id)
        if final_event is not None:
            final_event.set()
        timer = self._asr_timeout_timers.pop(turn_id, None)
        if timer is not None:
            timer.cancel()
        if self._asr_worker is worker:
            self._asr_worker = None
            self._asr_worker_turn_id = None
        self._executor.submit(
            self._finish_asr_and_retrieve, worker, turn_id, update
        )

    def _on_asr_error(self, turn_id, exc: BaseException) -> None:
        if not self._active:
            return
        self.hold_listen.clear()
        self._emit(
            "turn.error",
            turn_id=turn_id,
            code="asr_error",
            message=str(exc),
        )

    def _schedule_asr_timeout(self, turn_id, worker) -> None:
        event = self._asr_final_events.get(turn_id)
        if event is None or event.is_set():
            return

        def timeout():
            if event.is_set() or not self._active:
                return
            worker.cancel()
            if self._asr_worker is worker:
                self._asr_worker = None
                self._asr_worker_turn_id = None
            self.hold_listen.clear()
            self._emit(
                "turn.error",
                turn_id=turn_id,
                code="asr_timeout",
                message="ASR final did not arrive within 12 seconds",
                asr_input_units=len(self._asr_audio_units.get(turn_id, [])),
            )
            self._asr_audio_units.pop(turn_id, None)
            self._asr_final_events.pop(turn_id, None)

        timer = threading.Timer(12.0, timeout)
        timer.daemon = True
        self._asr_timeout_timers[turn_id] = timer
        timer.start()

    def _retry_asr(self, turn_id, audio_units):
        if not audio_units:
            return ""
        try:
            backend, close_backend = self._new_asr_backend()
        except BaseException:
            return ""
        final_text = [""]
        final_event = threading.Event()

        def on_update(update):
            if update.kind == "final":
                final_text[0] = update.text.strip()
                final_event.set()

        worker = StreamingASRWorker(
            backend,
            on_update=on_update,
            close_backend=close_backend,
            queue_size=max(len(audio_units) + 2, self.pipeline.queue_size),
        )
        try:
            worker.start()
            for unit in audio_units:
                worker.append(unit)
            worker.finish()
            if not final_event.wait(12.0):
                worker.cancel()
                return ""
            return final_text[0]
        except BaseException:
            return ""
        finally:
            try:
                worker.cancel()
            except BaseException:
                pass

    def _finish_asr_and_retrieve(self, worker, turn_id, update) -> None:
        try:
            # The final callback runs before the worker loop returns to its
            # queue. Joining it here can deadlock the only RAG executor, so
            # request cancellation without waiting.
            worker.cancel()
        except BaseException:
            pass
        if not self._active:
            return
        text = update.text.strip()
        if not text:
            units = list(self._asr_audio_units.get(turn_id, []))
            if units:
                self._emit(
                    "asr.retry",
                    turn_id=turn_id,
                    asr_input_units=len(units),
                )
                text = self._retry_asr(turn_id, units)
        if not text:
            self.hold_listen.clear()
            self._emit(
                "no_speech",
                turn_id=turn_id,
                asr_input_units=len(
                    self._asr_audio_units.get(turn_id, [])
                ),
                retry_attempted=bool(
                    self._asr_audio_units.get(turn_id)
                ),
                t_ms=max(
                    0.0,
                    (time.perf_counter() - self._turn_started[turn_id]) * 1000,
                ),
            )
            self._asr_audio_units.pop(turn_id, None)
            self._asr_final_events.pop(turn_id, None)
            return
        self._asr_audio_units.pop(turn_id, None)
        self._asr_final_events.pop(turn_id, None)
        started = time.perf_counter()
        try:
            retrieval = self.retriever.retrieve(text)
        except BaseException as exc:
            self.hold_listen.clear()
            self._emit(
                "turn.error",
                turn_id=turn_id,
                code="retrieval_error",
                message=str(exc),
            )
            return
        finished = time.perf_counter()
        payload = retrieval.to_dict()
        self._turn_retrieval[turn_id] = payload
        injection = {
            "turn_id": turn_id,
            "prompt": build_rag_prompt(
                retrieval.query, retrieval.evidence.text
            ),
            "retrieval": payload,
            "asr": {
                "text": text,
                "metadata": update.metadata,
            },
            "retrieval_finished_s": finished,
        }
        try:
            self.injection_queue.put_nowait(injection)
        except queue.Full:
            try:
                self.injection_queue.get_nowait()
            except queue.Empty:
                pass
            self.injection_queue.put_nowait(injection)
        self.answer_pending.set()
        self._emit(
            "retrieval.final",
            turn_id=turn_id,
            t_ms=max(
                0.0,
                (finished - self._turn_started[turn_id]) * 1000,
            ),
            started_s=started,
            finished_s=finished,
            thread_id=threading.get_ident(),
            **payload,
        )
        self._emit(
            "retrieval.queued",
            turn_id=turn_id,
            wait_for_real_audio=True,
        )

    def _run_runtime(self) -> None:
        try:
            for chunk in self.runtime.stream_continuous_session(
                audio_queue=self.audio_queue,
                injection_queue=self.injection_queue,
                hold_listen=self.hold_listen,
                model_speaking=self.model_speaking,
                cancel_event=self.cancel_event,
            ):
                turn_id = chunk.get("turn_id")
                injection = chunk.get("injection")
                if injection is not None:
                    retrieval = injection["retrieval"]
                    self._active_answer_turn = injection["turn_id"]
                    self._answer_text = ""
                    elapsed = max(
                        0.0,
                        (
                            chunk["metrics"]["finished_s"]
                            - injection["retrieval_finished_s"]
                        ) * 1000,
                    )
                    self._emit(
                        "rag.injected",
                        turn_id=injection["turn_id"],
                        t_ms=max(
                            0.0,
                            (
                                chunk["metrics"]["finished_s"]
                                - self._turn_started[injection["turn_id"]]
                            ) * 1000,
                        ),
                        wait_to_inject_ms=elapsed,
                        control_state="listen",
                        model_speaking=False,
                        actual_audio=True,
                        **retrieval,
                    )
                elif chunk["is_listen"] and self.hold_listen.is_set():
                    relative_ms = (
                        max(
                            0.0,
                            (
                                chunk["metrics"]["finished_s"]
                                - self._turn_started[turn_id]
                            ) * 1000,
                        )
                        if turn_id in self._turn_started else 0.0
                    )
                    self._emit(
                        "audio.listen",
                        turn_id=turn_id,
                        t_ms=relative_ms,
                        phase="asr_wait",
                        mode="AUDIO",
                        control_state="listen",
                        model_speaking=False,
                    )

                text = chunk.get("text") or ""
                if text and turn_id is not None:
                    self._answer_text += text
                    self._emit(
                        "answer.text.delta",
                        turn_id=turn_id,
                        t_ms=max(
                            0.0,
                            (
                                chunk["metrics"]["finished_s"]
                                - self._turn_started[turn_id]
                            ) * 1000,
                        ),
                        unit=chunk["unit"],
                        text=text,
                        metrics=chunk["metrics"],
                    )
                audio = chunk.get("audio")
                if audio is not None and np.asarray(audio).size:
                    duration = float(np.asarray(audio).size) / 24000.0
                    self._playback_guard_until = max(
                        self._playback_guard_until,
                        chunk["metrics"]["finished_s"] + duration + 2.0,
                    )
                    target_turn = turn_id or self._active_answer_turn
                    if target_turn is not None:
                        self._emit(
                            "answer.audio.delta",
                            turn_id=target_turn,
                            t_ms=max(
                                0.0,
                                (
                                    chunk["metrics"]["finished_s"]
                                    - self._turn_started[target_turn]
                                ) * 1000,
                            ),
                            unit=chunk["unit"],
                            sample_rate=24000,
                            format="pcm_f32le_24000",
                            audio=np.asarray(audio, np.float32),
                            metrics=chunk["metrics"],
                        )
                if chunk["speaking"] and not self._speaking_emitted and (
                    text or (audio is not None and np.asarray(audio).size)
                ):
                    self._emit(
                        "model.control",
                        turn_id=turn_id or self._active_answer_turn,
                        phase="generation",
                        control_state="speak",
                        forced_listen=False,
                        model_speaking=True,
                        started_s=chunk["metrics"]["started_s"],
                        finished_s=chunk["metrics"]["finished_s"],
                    )
                    self._speaking_emitted = True
                if not chunk["speaking"]:
                    self._speaking_emitted = False
                if chunk["end_of_turn"]:
                    target_turn = turn_id or self._active_answer_turn
                    if target_turn is not None:
                        self._emit(
                            "answer.done",
                            turn_id=target_turn,
                            t_ms=max(
                                0.0,
                                (
                                    chunk["metrics"]["finished_s"]
                                    - self._turn_started[target_turn]
                                ) * 1000,
                            ),
                            status=(
                                "answered"
                                if self._answer_text.strip() else "incomplete"
                            ),
                            text=self._answer_text,
                        )
                    self._active_answer_turn = None
                    self._answer_text = ""
                    self.model_speaking.clear()
                    self.answer_pending.clear()
        except CancelledError:
            pass
        except BaseException as exc:
            if not self.cancel_event.is_set():
                self._error = exc
                self._emit(
                    "turn.error",
                    code="runtime_error",
                    message=str(exc),
                )
        finally:
            self._active = False
            self.hold_listen.clear()
            self.answer_pending.clear()
            self.playback_active.clear()
            worker = self._asr_worker
            self._asr_worker = None
            if worker is not None:
                worker.cancel()
            self._executor.shutdown(wait=True, cancel_futures=True)
            if self.pipeline._active_turn is self:
                self.pipeline._active_turn = None
            self._done.set()

    @property
    def active(self) -> bool:
        return self._active

    def set_playback_active(self, active: bool) -> None:
        if active:
            self.playback_active.set()
            if self._playback_guard_until <= 0:
                self._playback_guard_until = time.perf_counter() + 8.0
            self.vad.reset()
        else:
            self.playback_active.clear()
            self._playback_guard_until = 0.0

    def end_capture(self) -> None:
        """Finalize an active VAD utterance when an external capture stops."""
        worker = self._asr_worker
        if worker is None:
            return
        self._asr_worker = None
        was_active = self.vad.active
        self.vad.reset()
        if was_active:
            self._emit(
                "vad.speech.end",
                rms=0.0,
                speech_frames=0,
                silence_units=self.vad.config.silence_units,
                forced=True,
            )
        try:
            worker.finish()
        except RuntimeError:
            pass

    def cancel(self) -> None:
        if not self._active:
            return
        self._active = False
        self.cancel_event.set()
        self.hold_listen.clear()
        self.answer_pending.clear()
        self.playback_active.clear()
        try:
            self.audio_queue.put_nowait(None)
        except queue.Full:
            pass
        worker = self._asr_worker
        self._asr_worker = None
        if worker is not None:
            worker.cancel()

    def wait(self, timeout: float | None = None) -> None:
        if not self._done.wait(timeout):
            raise TimeoutError("continuous session did not stop")
        if self._error is not None:
            raise self._error


class StreamingAudioRAGPipeline:
    """Coordinate independent MiniCPM, ASR and speculative retrieval workers."""

    def __init__(
        self,
        runtime,
        asr_backend,
        knowledge_path,
        retrieval_config,
        *,
        timeout_s: float = 120.0,
        queue_size: int = 8,
        retriever_factory: Callable[[Path, object], object] | None = None,
        asr_backend_factory: Callable[[], object] | None = None,
    ) -> None:
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if queue_size < 1:
            raise ValueError("queue_size must be positive")
        self.runtime = runtime
        self.asr_backend = asr_backend
        self.asr_backend_factory = asr_backend_factory
        self.knowledge_path = Path(knowledge_path).expanduser().resolve()
        self.retrieval_config = retrieval_config
        self.timeout_s = float(timeout_s)
        self.queue_size = int(queue_size)
        self.retriever_factory = retriever_factory or RAGRetriever
        self._active_turn = None
        self._lock = threading.Lock()
        self._warmed = False
        self._session_active = False

    def warmup(self) -> None:
        if self._warmed:
            return
        prepare = getattr(self.asr_backend, "prepare", None)
        if prepare is not None and self.asr_backend is not None:
            prepare()
        elif self.asr_backend_factory is not None:
            probe = self.asr_backend_factory()
            probe_prepare = getattr(probe, "prepare", None)
            if probe_prepare is not None:
                probe_prepare()
            probe_close = getattr(probe, "close", None)
            if probe_close is not None:
                probe_close()
        probe_retriever = self.retriever_factory(
            self.knowledge_path, self.retrieval_config
        )
        prepare_retriever = getattr(probe_retriever, "prepare", None)
        if prepare_retriever is not None:
            prepare_retriever()
        self.runtime.warmup()
        self._warmed = True

    def start_turn(
        self,
        on_event: Callable[[dict], None],
        retrieval_config=None,
    ) -> "LiveTurn":
        with self._lock:
            if self._active_turn is not None:
                raise RuntimeError("turn_busy")
            self.warmup()
            if not self._session_active:
                self.runtime.reset_session()
            turn = LiveTurn(self, on_event, retrieval_config or self.retrieval_config)
            self._active_turn = turn
        turn._start_workers()
        return turn

    @property
    def session_active(self) -> bool:
        return self._session_active

    def start_session(self) -> None:
        """Start one continuous conversation and reset only at this boundary."""
        with self._lock:
            if self._active_turn is not None:
                raise RuntimeError("turn_busy")
            self.warmup()
            self.runtime.reset_session()
            self._session_active = True

    def start_continuous_session(
        self,
        on_event: Callable[[dict], None],
        *,
        retrieval_config=None,
        vad_config: VADConfig | None = None,
    ) -> ContinuousAudioRAGSession:
        with self._lock:
            if self._active_turn is not None:
                raise RuntimeError("turn_busy")
            self.warmup()
            self.runtime.reset_session()
            session = ContinuousAudioRAGSession(
                self,
                on_event,
                retrieval_config or self.retrieval_config,
                vad_config=vad_config,
            )
            self._active_turn = session
            self._session_active = True
            session.start()
        return session

    def reset_session(self) -> None:
        """Reset the current conversation while keeping the session active."""
        with self._lock:
            if self._active_turn is not None:
                raise RuntimeError("turn_busy")
            self.runtime.reset_session()
            self._session_active = True

    def end_session(self) -> None:
        with self._lock:
            if self._active_turn is not None:
                raise RuntimeError("turn_busy")
            self.runtime.reset_session()
            self._session_active = False

    def close(self) -> None:
        with self._lock:
            turn = self._active_turn
        if turn is not None:
            turn.cancel()
            turn.wait(5)
        close = getattr(self.asr_backend, "close", None)
        if close is not None and self.asr_backend is not None:
            close()
        close_runtime = getattr(self.runtime, "close", None)
        if close_runtime is not None:
            close_runtime()


class LiveTurn:
    def __init__(self, pipeline: StreamingAudioRAGPipeline, on_event, retrieval_config) -> None:
        self.pipeline = pipeline
        self.on_event = on_event
        self.retrieval_config = retrieval_config
        self.turn_id = f"turn-{time.time_ns()}"
        self.origin_s = None
        self.runtime_queue: queue.Queue = queue.Queue(maxsize=pipeline.queue_size)
        self.retrieval_future: Future = Future()
        self.cancel_event = threading.Event()
        self._active = True
        self._input_ended = False
        self._done = threading.Event()
        self._error: BaseException | None = None
        self._asr_worker = None
        self._retrieval_worker = None
        self._runtime_thread = None
        self._text = []
        self._input_samples = 0
        self._input_ended_s = None
        self._final_retrieval_finished_s = None

    def _start_workers(self) -> None:
        retriever = self.pipeline.retriever_factory(
            self.pipeline.knowledge_path, self.retrieval_config
        )
        self._retrieval_worker = LatestWinsRetrievalWorker(
            retriever,
            on_update=self._on_retrieval,
            on_error=self._on_error,
        )
        backend = self.pipeline.asr_backend
        close_backend = False
        if backend is None:
            if self.pipeline.asr_backend_factory is None:
                raise RuntimeError("ASR backend is not configured")
            backend = self.pipeline.asr_backend_factory()
            close_backend = True
        self._asr_worker = StreamingASRWorker(
            backend,
            on_update=self._on_asr,
            on_error=self._on_error,
            close_backend=close_backend,
            queue_size=self.pipeline.queue_size,
        )
        self._asr_worker.start()
        self._runtime_thread = threading.Thread(
            target=self._run_runtime,
            name=f"minicpm-live-{self.turn_id}",
            daemon=True,
        )
        self._runtime_thread.start()

    def _emit_event(self, kind: str, **payload) -> None:
        if not self._active and kind not in {"turn.cancelled", "turn.error"}:
            return
        now = time.perf_counter()
        if self.origin_s is None:
            self.origin_s = now
        self.on_event(
            {
                "type": kind,
                "turn_id": self.turn_id,
                "t_ms": 0.0 if kind == "turn.started" else max(
                    0.0, (now - self.origin_s) * 1000.0
                ),
                **payload,
            }
        )

    def append_audio(self, samples: np.ndarray, *, final: bool = False) -> None:
        if not self._active or self._input_ended:
            raise RuntimeError("turn is not accepting audio")
        samples = np.asarray(samples, np.float32).reshape(-1)
        if samples.size == 0 or samples.size > 16000:
            raise ValueError("PCM chunks must contain 1..16000 samples")
        if not final and samples.size != 16000:
            raise ValueError("intermediate PCM chunks must contain 16000 samples")
        if not np.isfinite(samples).all():
            raise ValueError("PCM chunks must contain finite samples")
        if samples.size < 16000:
            samples = np.pad(samples, (0, 16000 - samples.size))
        if self.origin_s is None:
            self.origin_s = time.perf_counter()
            self._emit_event("turn.started")
        try:
            self.runtime_queue.put_nowait(samples.copy())
            self._asr_worker.append(samples)
        except queue.Full as exc:
            error = BackpressureError("backpressure: MiniCPM audio queue is full")
            self._on_error(error)
            raise error from exc
        except BaseException:
            self.cancel()
            raise
        self._input_samples += samples.size

    def end_input(self) -> None:
        if not self._active or self._input_ended:
            return
        self._input_ended = True
        self._input_ended_s = time.perf_counter()
        try:
            self.runtime_queue.put_nowait(None)
        except queue.Full as exc:
            error = BackpressureError("MiniCPM audio queue is full at input end")
            self._on_error(error)
            raise error from exc
        self._asr_worker.finish()

    def _on_asr(self, update: ASRUpdate) -> None:
        if not self._active or self.pipeline._active_turn is not self:
            return
        self._emit_event(
            f"asr.{update.kind}",
            revision=update.revision,
            text=update.text,
            sequence=update.sequence,
            started_s=update.started_s,
            finished_s=update.finished_s,
            metadata=update.metadata,
            thread_id=update.metadata.get("thread_id"),
            input_duration_ms=self._input_samples / 16000 * 1000.0,
            asr_final_after_end_ms=(
                (update.finished_s - self._input_ended_s) * 1000.0
                if update.kind == "final" and self._input_ended_s is not None
                else None
            ),
        )
        if update.kind == "partial" and update.text:
            self._retrieval_worker.submit(
                revision=update.revision,
                query=update.text,
                kind="partial",
            )
        elif update.kind == "final":
            if not update.text:
                self._emit_event("no_speech")
                self._cancel_runtime()
            else:
                self._retrieval_worker.submit(
                    revision=update.revision,
                    query=update.text,
                    kind="final",
                )

    def _on_retrieval(self, update: RetrievalUpdate) -> None:
        if not self._active or self.pipeline._active_turn is not self:
            return
        self._emit_event(
            f"retrieval.{update.kind}",
            revision=update.revision,
            revision_kind=update.kind,
            started_s=update.started_s,
            finished_s=update.finished_s,
            thread_id=update.thread_id,
            **update.retrieval.to_dict(),
        )
        if update.kind == "final" and not self.retrieval_future.done():
            self._final_retrieval_finished_s = update.finished_s
            self.retrieval_future.set_result(update.retrieval)

    def _on_error(self, exc: BaseException) -> None:
        if not self._active:
            return
        self._error = exc
        self._emit_event(
            "turn.error",
            code="backpressure" if isinstance(exc, BackpressureError) else "worker_error",
            message=str(exc),
        )
        self._cancel_runtime()

    def _cancel_runtime(self) -> None:
        self.cancel_event.set()
        try:
            self.runtime_queue.put_nowait(None)
        except queue.Full:
            pass
        if not self.retrieval_future.done():
            self.retrieval_future.cancel()

    def _run_runtime(self) -> None:
        try:
            if self.cancel_event.is_set():
                raise CancelledError()
            for chunk in self.pipeline.runtime.stream_live_answer(
                audio_queue=self.runtime_queue,
                retrieval_future=self.retrieval_future,
                cancel_event=self.cancel_event,
                on_ready=lambda result: None,
                on_event=self._on_runtime_event,
                timeout_s=self.pipeline.timeout_s,
                wait_unit_s=0.1,
            ):
                text = chunk.get("text") or ""
                if text:
                    self._text.append(text)
                    self._emit_event(
                        "answer.text.delta",
                        unit=chunk["unit"],
                        text=text,
                        metrics=chunk.get("metrics", {}),
                    )
                audio = chunk.get("audio")
                if audio is not None and np.asarray(audio).size:
                    self._emit_event(
                        "answer.audio.delta",
                        unit=chunk["unit"],
                        sample_rate=24000,
                        format="pcm_f32le_24000",
                        audio=np.asarray(audio, np.float32),
                        metrics=chunk.get("metrics", {}),
                    )
                if chunk.get("end_of_turn"):
                    break
            self._emit_event(
                "answer.done",
                text="".join(self._text),
                status="answered" if "".join(self._text).strip() else "incomplete",
            )
        except CancelledError:
            pass
        except BaseException as exc:
            self._error = exc
            self._emit_event("turn.error", code="runtime_error", message=str(exc))
        finally:
            self._active = False
            try:
                if self._asr_worker is not None:
                    if self.cancel_event.is_set():
                        self._asr_worker.cancel()
                    else:
                        self._asr_worker.close()
            finally:
                if self._retrieval_worker is not None:
                    self._retrieval_worker.close()
                if self.pipeline._active_turn is self:
                    self.pipeline._active_turn = None
                self._done.set()

    def _on_runtime_event(self, kind: str, **payload) -> None:
        if self._active:
            if kind == "rag.injected" and self._final_retrieval_finished_s is not None:
                payload["wait_to_inject_ms"] = max(
                    0.0,
                    (float(payload["started_s"]) - self._final_retrieval_finished_s)
                    * 1000.0,
                )
            self._emit_event(kind, **payload, thread_id=threading.get_ident())

    def cancel(self) -> None:
        if not self._active:
            return
        self._emit_event("turn.cancelled")
        self._active = False
        self._cancel_runtime()

    def wait(self, timeout: float | None = None) -> None:
        if not self._done.wait(timeout):
            raise TimeoutError("console turn did not finish")
        if self._error is not None:
            raise self._error
