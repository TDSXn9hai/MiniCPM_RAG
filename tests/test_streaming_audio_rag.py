from concurrent.futures import CancelledError
import json
from pathlib import Path
import queue
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from rag_pipeline import RetrievalConfig
from streaming_audio_rag import (
    ContinuousAudioRAGSession,
    EnergyVAD,
    StreamingAudioRAGPipeline,
    VADConfig,
)


class FakeRuntime:
    def __init__(self):
        self.received = []
        self.resets = 0
        self.generations = 0
        self.finished = threading.Event()
        self.consume_gate = threading.Event()
        self.consume_gate.set()

    def reset_session(self):
        self.resets += 1

    def warmup(self):
        pass

    def stream_live_answer(
        self, *, audio_queue, retrieval_future, cancel_event, on_ready,
        on_event=None, timeout_s=120.0, wait_unit_s=1.0,
    ):
        try:
            while True:
                if cancel_event.is_set():
                    raise CancelledError()
                assert self.consume_gate.wait(2)
                audio = audio_queue.get(timeout=1)
                if audio is None:
                    break
                self.received.append(np.asarray(audio).copy())
                if on_event:
                    on_event(
                        "audio.listen",
                        phase="input",
                        mode="AUDIO",
                        forced_listen=True,
                        started_s=time.perf_counter(),
                        finished_s=time.perf_counter(),
                    )
            deadline = time.monotonic() + timeout_s
            while not retrieval_future.done():
                if cancel_event.is_set():
                    raise CancelledError()
                if time.monotonic() >= deadline:
                    raise TimeoutError()
                if on_event:
                    on_event(
                        "audio.listen",
                        phase="waiting",
                        mode="AUDIO",
                        forced_listen=True,
                        started_s=time.perf_counter(),
                        finished_s=time.perf_counter(),
                    )
                time.sleep(wait_unit_s)
            if cancel_event.is_set():
                raise CancelledError()
            prepared = retrieval_future.result()
            self.generations += 1
            on_ready(prepared)
            yield {
                "unit": 0,
                "mode": "AUDIO",
                "text": "回答",
                "audio": np.zeros(2400, np.float32),
                "is_listen": False,
                "end_of_turn": True,
                "metrics": {"generation_ms": 1.0},
            }
        finally:
            self.finished.set()

    def close(self):
        pass


class FakeContinuousRuntime:
    device = "cuda:0"

    def __init__(self):
        self.resets = 0
        self.audio_units = []
        self.injections = []
        self.active_turn = None

    def reset_session(self):
        self.resets += 1

    def warmup(self):
        pass

    def stream_continuous_session(
        self, *, audio_queue, injection_queue, hold_listen,
        model_speaking, cancel_event,
    ):
        pending_injection = None
        while True:
            if cancel_event.is_set():
                raise CancelledError()
            audio = audio_queue.get(timeout=2)
            if audio is None:
                return
            received_s = time.perf_counter()
            if isinstance(audio, tuple):
                audio, received_s = audio
            self.audio_units.append(np.asarray(audio).copy())
            injection = None
            if not model_speaking.is_set() and pending_injection is None:
                try:
                    pending_injection = injection_queue.get_nowait()
                except queue.Empty:
                    pending_injection = None
            if (
                pending_injection is not None
                and received_s >= pending_injection["retrieval_finished_s"]
            ):
                injection = pending_injection
                pending_injection = None
            if injection is not None:
                hold_listen.clear()
                self.injections.append((
                    np.asarray(audio).copy(),
                    injection,
                ))
                self.active_turn = injection["turn_id"]
                yield {
                    "unit": len(self.audio_units) - 1,
                    "turn_id": injection["turn_id"],
                    "injected": True,
                    "injection": injection,
                    "is_listen": True,
                    "speaking": False,
                    "end_of_turn": False,
                    "text": "",
                    "audio": None,
                    "control_state": "listen",
                    "metrics": {
                        "started_s": time.perf_counter(),
                        "finished_s": time.perf_counter(),
                        "generation_ms": 0.0,
                    },
                }
                continue
            if hold_listen.is_set():
                yield {
                    "unit": len(self.audio_units) - 1,
                    "turn_id": None,
                    "injected": False,
                    "injection": None,
                    "is_listen": True,
                    "speaking": False,
                    "end_of_turn": False,
                    "text": "",
                    "audio": None,
                    "control_state": "listen",
                    "metrics": {
                        "started_s": time.perf_counter(),
                        "finished_s": time.perf_counter(),
                        "generation_ms": 0.0,
                    },
                }
                continue
            if self.active_turn is None:
                yield {
                    "unit": len(self.audio_units) - 1,
                    "turn_id": None,
                    "injected": False,
                    "injection": None,
                    "is_listen": True,
                    "speaking": False,
                    "end_of_turn": False,
                    "text": "",
                    "audio": None,
                    "control_state": "listen",
                    "metrics": {
                        "started_s": time.perf_counter(),
                        "finished_s": time.perf_counter(),
                        "generation_ms": 0.0,
                    },
                }
                continue
            model_speaking.set()
            yield {
                "unit": len(self.audio_units) - 1,
                "turn_id": self.active_turn,
                "injected": False,
                "injection": None,
                "is_listen": False,
                "speaking": True,
                "end_of_turn": True,
                "text": "回答",
                "audio": np.ones(2400, np.float32) * 0.01,
                "control_state": "speak",
                "metrics": {
                    "started_s": time.perf_counter(),
                    "finished_s": time.perf_counter(),
                    "generation_ms": 1.0,
                },
            }
            model_speaking.clear()
            self.active_turn = None

    def close(self):
        pass


class ContinuousBackend:
    def __init__(self, final="最终问题"):
        self.calls = 0
        self.closed = 0
        self.final = final

    def init_streaming_state(self, **kwargs):
        return {"session_id": "continuous"}

    def streaming_transcribe(self, audio, state):
        self.calls += 1
        return {"text": f"问题{self.calls}"}

    def finish_streaming_transcribe(self, state):
        return {"text": self.final}

    def cancel_streaming_transcribe(self, state):
        pass

    def close(self):
        self.closed += 1


class BlockingCloseBackend(ContinuousBackend):
    def __init__(self):
        super().__init__()
        self.close_started = threading.Event()
        self.release_close = threading.Event()

    def close(self):
        self.close_started.set()
        self.release_close.wait(5)
        super().close()


class FakeBackend:
    def __init__(self, final="最终问题"):
        self.final = final
        self.calls = 0
        self.block = threading.Event()
        self.first_started = threading.Event()
        self.closed = 0

    def prepare(self):
        pass

    def init_streaming_state(self, **kwargs):
        return {"session_id": "fake"}

    def streaming_transcribe(self, audio, state):
        self.calls += 1
        self.first_started.set()
        if self.calls == 1:
            assert self.block.wait(2)
        return {"text": f"问题{self.calls}"}

    def finish_streaming_transcribe(self, state):
        return {"text": self.final}

    def close(self):
        self.closed += 1


class FakeRetriever:
    def __init__(self, path, config):
        self.path = path
        self.config = config
        self.calls = 0

    def retrieve(self, query):
        self.calls += 1
        retrieval = SimpleNamespace(
            query=query,
            evidence=SimpleNamespace(text="证据"),
            usable=True,
            to_dict=lambda: {
                "query": query,
                "usable": True,
                "hits": [],
                "evidence": "证据",
                "citations": [],
            },
        )
        return retrieval


def make_pipeline(tmp_path, *, queue_size=8):
    knowledge = tmp_path / "knowledge.json"
    knowledge.write_text(
        json.dumps({"documents": [{"id": "d", "title": "t", "content": "c"}]}),
        encoding="utf-8",
    )
    runtime = FakeRuntime()
    backend = FakeBackend()
    pipeline = StreamingAudioRAGPipeline(
        runtime,
        backend,
        knowledge,
        RetrievalConfig(),
        timeout_s=2.0,
        queue_size=queue_size,
        retriever_factory=FakeRetriever,
    )
    return pipeline, runtime, backend


def wait_for(events, event_type, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if any(event["type"] == event_type for event in events):
            return
        time.sleep(0.005)
    raise AssertionError(f"event {event_type} was not emitted")


def test_minicpm_consumes_second_unit_while_asr_is_blocked(tmp_path):
    pipeline, runtime, backend = make_pipeline(tmp_path)
    events = []
    turn = pipeline.start_turn(events.append)
    turn.append_audio(np.ones(16000, np.float32))
    assert backend.first_started.wait(1)
    turn.append_audio(np.ones(16000, np.float32) * 2)
    deadline = time.monotonic() + 1
    while len(runtime.received) < 2 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert len(runtime.received) == 2
    backend.block.set()
    turn.end_input()
    turn.wait(3)
    assert runtime.generations == 1


def test_partial_retrieval_is_emitted_before_final_and_only_final_is_injected(tmp_path):
    pipeline, runtime, backend = make_pipeline(tmp_path)
    events = []
    turn = pipeline.start_turn(events.append)
    backend.block.set()
    turn.append_audio(np.ones(16000, np.float32))
    turn.append_audio(np.ones(16000, np.float32), final=True)
    turn.end_input()
    turn.wait(3)

    kinds = [event["type"] for event in events]
    assert kinds.index("retrieval.partial") < kinds.index("retrieval.final")
    assert "rag.injected" not in kinds
    assert runtime.generations == 1
    assert events[-1]["type"] == "answer.done"


def test_start_turn_resets_session_and_timestamps_share_origin(tmp_path):
    pipeline, runtime, _ = make_pipeline(tmp_path)
    events = []
    turn = pipeline.start_turn(events.append)
    turn.append_audio(np.zeros(16000, np.float32))
    turn.cancel()
    assert runtime.resets == 1
    assert events[0]["type"] == "turn.started"
    assert events[0]["t_ms"] == 0
    assert all(event["t_ms"] >= 0 for event in events)


def test_continuous_session_reuses_runtime_across_turns(tmp_path):
    pipeline, runtime, backend = make_pipeline(tmp_path)
    pipeline.start_session()
    assert runtime.resets == 1
    backend.block.set()

    first = pipeline.start_turn(lambda _: None)
    first.append_audio(np.zeros(16000, np.float32))
    first.end_input()
    first.wait(3)

    second = pipeline.start_turn(lambda _: None)
    second.append_audio(np.zeros(16000, np.float32))
    second.end_input()
    second.wait(3)

    assert runtime.resets == 1
    assert runtime.generations == 2


def test_session_reset_and_end_are_explicit(tmp_path):
    pipeline, runtime, _ = make_pipeline(tmp_path)
    pipeline.start_session()
    pipeline.reset_session()
    assert runtime.resets == 2
    assert pipeline.session_active
    pipeline.end_session()
    assert runtime.resets == 3
    assert not pipeline.session_active


def test_energy_vad_uses_start_continue_and_silence_thresholds():
    vad = EnergyVAD(VADConfig(
        start_rms=0.02,
        continue_rms=0.01,
        frame_samples=800,
        min_start_frames=2,
        silence_units=2,
    ))
    silence = np.zeros(16000, np.float32)
    loud = np.full(16000, 0.1, np.float32)

    first = vad.process(silence)
    assert not first.active and not first.feed_asr
    started = vad.process(loud)
    assert started.started and started.feed_asr
    bridging = vad.process(silence)
    assert bridging.active and bridging.feed_asr and not bridging.ended
    ended = vad.process(silence)
    assert ended.ended and not ended.feed_asr and not ended.active


def test_energy_vad_adapts_to_persistent_background_noise():
    vad = EnergyVAD(VADConfig(
        start_rms=0.03,
        continue_rms=0.015,
        noise_floor_rms=0.02,
        noise_multiplier=2.5,
        noise_adaptation=0.2,
    ))
    noise = np.full(16000, 0.04, np.float32)
    initial_floor = vad.noise_floor_rms
    updates = [vad.process(noise) for _ in range(8)]
    assert not any(update.started for update in updates)
    assert vad.noise_floor_rms > initial_floor
    assert updates[-1].start_threshold > 0.05


def test_energy_vad_forces_end_at_max_speech_duration():
    vad = EnergyVAD(VADConfig(
        start_rms=0.03,
        continue_rms=0.015,
        max_speech_units=3,
    ))
    loud = np.full(16000, 0.1, np.float32)
    updates = [vad.process(loud) for _ in range(3)]
    assert updates[0].started
    assert updates[-1].ended
    assert not updates[-1].active


def test_continuous_session_vad_gates_asr_and_injects_real_audio(tmp_path):
    knowledge = tmp_path / "knowledge.json"
    knowledge.write_text(
        json.dumps({"documents": [{"id": "d", "title": "t", "content": "c"}]}),
        encoding="utf-8",
    )
    runtime = FakeContinuousRuntime()
    backends = []

    def backend_factory():
        backend = ContinuousBackend()
        backends.append(backend)
        return backend

    pipeline = StreamingAudioRAGPipeline(
        runtime,
        None,
        knowledge,
        RetrievalConfig(),
        timeout_s=2.0,
        queue_size=8,
        retriever_factory=FakeRetriever,
        asr_backend_factory=backend_factory,
    )
    events = []
    session = pipeline.start_continuous_session(
        events.append,
        vad_config=VADConfig(
            start_rms=0.02,
            continue_rms=0.01,
            silence_units=2,
        ),
    )
    silence = np.zeros(16000, np.float32)
    loud = np.full(16000, 0.1, np.float32)

    session.append_audio(silence)
    session.append_audio(loud)
    session.append_audio(silence)
    session.append_audio(silence)
    deadline = time.monotonic() + 3
    while not any(
        event["type"] == "retrieval.final" for event in events
    ) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert any(event["type"] == "retrieval.final" for event in events)

    injection_audio = np.full(16000, 0.03, np.float32)
    session.append_audio(injection_audio)
    deadline = time.monotonic() + 3
    while not any(
        event["type"] == "rag.injected" for event in events
    ) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert any(event["type"] == "rag.injected" for event in events)

    session.append_audio(np.full(16000, 0.04, np.float32))
    deadline = time.monotonic() + 3
    while not any(
        event["type"] == "answer.done" for event in events
    ) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert any(event["type"] == "answer.done" for event in events)

    assert len(runtime.audio_units) >= 5
    assert len(runtime.injections) == 1
    np.testing.assert_allclose(runtime.injections[0][0], injection_audio)
    assert sum(backend.calls for backend in backends) == 2
    session.cancel()
    session.wait(2)


def test_playback_gate_watchdog_restores_vad(tmp_path):
    knowledge = tmp_path / "knowledge.json"
    knowledge.write_text(
        json.dumps({"documents": [{"id": "d", "title": "t", "content": "c"}]}),
        encoding="utf-8",
    )
    runtime = FakeContinuousRuntime()
    pipeline = StreamingAudioRAGPipeline(
        runtime,
        None,
        knowledge,
        RetrievalConfig(),
        queue_size=8,
        retriever_factory=FakeRetriever,
        asr_backend_factory=ContinuousBackend,
    )
    events = []
    session = pipeline.start_continuous_session(
        events.append,
        vad_config=VADConfig(start_rms=0.02, continue_rms=0.01),
    )
    session.set_playback_active(True)
    session._playback_guard_until = time.perf_counter() - 1
    session.append_audio(np.full(16000, 0.1, np.float32))
    deadline = time.monotonic() + 2
    while not any(
        event["type"] == "vad.speech.start" for event in events
    ) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert any(event["type"] == "playback.guard_expired" for event in events)
    assert any(event["type"] == "vad.speech.start" for event in events)
    session.cancel()
    session.wait(2)


def test_empty_asr_final_retries_buffered_speech(tmp_path):
    knowledge = tmp_path / "knowledge.json"
    knowledge.write_text(
        json.dumps({"documents": [{"id": "d", "title": "t", "content": "c"}]}),
        encoding="utf-8",
    )
    runtime = FakeContinuousRuntime()
    pipeline = StreamingAudioRAGPipeline(
        runtime,
        None,
        knowledge,
        RetrievalConfig(),
        queue_size=8,
        retriever_factory=FakeRetriever,
        asr_backend_factory=ContinuousBackend,
    )
    pipeline.warmup()
    finals = iter(["", "重试问题"])
    backends = []

    def retry_factory():
        backend = ContinuousBackend(final=next(finals))
        backends.append(backend)
        return backend

    pipeline.asr_backend_factory = retry_factory
    events = []
    session = pipeline.start_continuous_session(
        events.append,
        vad_config=VADConfig(
            start_rms=0.02,
            continue_rms=0.01,
            silence_units=2,
        ),
    )
    session.append_audio(np.full(16000, 0.1, np.float32))
    session.append_audio(np.zeros(16000, np.float32))
    session.append_audio(np.zeros(16000, np.float32))
    deadline = time.monotonic() + 5
    while not any(
        event["type"] == "retrieval.final" for event in events
    ) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert any(event["type"] == "asr.retry" for event in events)
    assert any(event["type"] == "retrieval.final" for event in events)
    assert [backend.final for backend in backends] == ["", "重试问题"]
    session.cancel()
    session.wait(2)


def test_blocked_asr_worker_close_does_not_block_retrieval(tmp_path):
    knowledge = tmp_path / "knowledge.json"
    knowledge.write_text(
        json.dumps({"documents": [{"id": "d", "title": "t", "content": "c"}]}),
        encoding="utf-8",
    )
    runtime = FakeContinuousRuntime()
    pipeline = StreamingAudioRAGPipeline(
        runtime,
        None,
        knowledge,
        RetrievalConfig(),
        queue_size=8,
        retriever_factory=FakeRetriever,
    )
    pipeline.warmup()
    backend = BlockingCloseBackend()
    pipeline.asr_backend_factory = lambda: backend
    events = []
    session = pipeline.start_continuous_session(
        events.append,
        vad_config=VADConfig(
            start_rms=0.02,
            continue_rms=0.01,
            silence_units=2,
        ),
    )
    session.append_audio(np.full(16000, 0.1, np.float32))
    session.append_audio(np.zeros(16000, np.float32))
    session.append_audio(np.zeros(16000, np.float32))
    deadline = time.monotonic() + 3
    while not any(
        event["type"] == "retrieval.final" for event in events
    ) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert any(event["type"] == "retrieval.final" for event in events)
    backend.release_close.set()
    session.cancel()
    session.wait(3)


def test_queue_full_reports_backpressure(tmp_path):
    pipeline, _, backend = make_pipeline(tmp_path, queue_size=1)
    pipeline.runtime.consume_gate.clear()
    events = []
    turn = pipeline.start_turn(events.append)
    backend.block.set()
    turn.append_audio(np.zeros(16000, np.float32))
    with pytest.raises(RuntimeError, match="backpressure"):
        for _ in range(3):
            turn.append_audio(np.zeros(16000, np.float32))
    assert any(
        event["type"] == "turn.error" and event.get("code") == "backpressure"
        for event in events
    )


def test_empty_final_transcript_emits_no_speech_without_generation(tmp_path):
    pipeline, runtime, backend = make_pipeline(tmp_path)
    backend.final = ""
    events = []
    turn = pipeline.start_turn(events.append)
    backend.block.set()
    turn.append_audio(np.zeros(16000, np.float32))
    turn.end_input()
    turn.wait(3)

    assert any(event["type"] == "no_speech" for event in events)
    assert runtime.generations == 0


def test_stale_callbacks_are_ignored_after_cancel(tmp_path):
    pipeline, _, backend = make_pipeline(tmp_path)
    events = []
    turn = pipeline.start_turn(events.append)
    turn.cancel()
    backend.block.set()
    with pytest.raises(RuntimeError, match="not accepting"):
        turn.append_audio(np.zeros(16000, np.float32))
    assert not any(event["type"] == "asr.partial" for event in events)


def test_cancel_releases_turn_while_asr_backend_is_blocked(tmp_path):
    pipeline, runtime, backend = make_pipeline(tmp_path)
    events = []
    turn = pipeline.start_turn(events.append)
    turn.append_audio(np.zeros(16000, np.float32))
    assert backend.first_started.wait(1)
    started = time.monotonic()
    turn.cancel()
    turn.wait(1)
    assert time.monotonic() - started < 1
    assert pipeline._active_turn is None
    backend.block.set()
