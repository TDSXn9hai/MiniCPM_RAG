import base64

import numpy as np
from fastapi.testclient import TestClient

from console_server import _build_parser, create_app


def encode_pcm(audio):
    return base64.b64encode(np.asarray(audio, "<f4").tobytes()).decode()


class FakeContinuousSession:
    def __init__(self, on_event):
        self.on_event = on_event
        self.frames = []
        self.cancelled = 0
        self.closed = False
        self.turns = 0
        self.playback_active = None
        self.end_capture_calls = 0

    def append_audio(self, samples):
        if self.closed:
            return
        self.frames.append(np.asarray(samples).copy())
        self.turns += 1
        turn_id = f"fake-{self.turns}"
        self.on_event({"type": "turn.started", "turn_id": turn_id, "t_ms": 0})
        self.on_event({
            "type": "asr.final",
            "turn_id": turn_id,
            "t_ms": 1,
            "text": f"问题{self.turns}",
            "started_s": 0,
            "finished_s": 0.001,
        })
        self.on_event({
            "type": "retrieval.final",
            "turn_id": turn_id,
            "t_ms": 2,
            "query": f"问题{self.turns}",
            "usable": True,
            "hits": [],
            "evidence": "证据",
            "citations": [],
            "started_s": 0.001,
            "finished_s": 0.002,
        })
        self.on_event({
            "type": "rag.injected",
            "turn_id": turn_id,
            "t_ms": 3,
            "actual_audio": True,
            "control_state": "listen",
            "started_s": 0.002,
            "finished_s": 0.003,
        })
        self.on_event(
            {
                "type": "answer.audio.delta",
                "turn_id": turn_id,
                "t_ms": 4,
                "sample_rate": 24000,
                "format": "pcm_f32le_24000",
                "unit": 0,
                "audio": np.array([0.0, 0.5], np.float32),
            }
        )
        self.on_event(
            {
                "type": "answer.done",
                "turn_id": turn_id,
                "t_ms": 5,
                "status": "answered",
                "text": "回答",
            }
        )

    def cancel(self):
        self.cancelled += 1
        self.closed = True

    def wait(self, timeout=None):
        return None

    def set_playback_active(self, active):
        self.playback_active = active

    def end_capture(self):
        self.end_capture_calls += 1


class FakePipeline:
    def __init__(self):
        self.sessions = []
        self.warmed = 0
        self.closed = 0
        self.started_sessions = 0
        self.reset_sessions = 0
        self.ended_sessions = 0

    def warmup(self):
        self.warmed += 1

    def start_session(self):
        self.started_sessions += 1

    def end_session(self):
        self.ended_sessions += 1

    def start_continuous_session(
        self, on_event, retrieval_config=None, vad_config=None,
    ):
        session = FakeContinuousSession(on_event)
        session.retrieval_config = retrieval_config
        session.vad_config = vad_config
        self.sessions.append(session)
        self.started_sessions += 1
        return session

    def close(self):
        self.closed += 1


def make_client(tmp_path):
    pipeline = FakePipeline()
    app = create_app(
        knowledge_path=tmp_path / "knowledge.json",
        backend_factory=lambda: object(),
        runtime_factory=lambda: object(),
        output_dir=tmp_path / "outputs",
        pipeline_factory=lambda: pipeline,
    )
    return TestClient(app), pipeline


def start_console_session(ws, retrieval=None):
    assert ws.receive_json()["type"] == "session.ready"
    message = {"type": "session.start"}
    if retrieval is not None:
        message["retrieval"] = retrieval
    ws.send_json(message)
    started = ws.receive_json()
    assert started["type"] == "session.started"
    assert started["continuous"] is True
    assert started["reset_on_turn"] is False
    assert started["listen_while_asr"] is True
    ws.send_json({"type": "input.start", "sample_rate": 16000})
    assert ws.receive_json()["type"] == "input.started"


def test_websocket_rejects_audio_before_input_start(tmp_path):
    client, _ = make_client(tmp_path)
    with client.websocket_connect("/ws/console") as ws:
        assert ws.receive_json()["type"] == "session.ready"
        ws.send_json(
            {
                "type": "input.audio.append",
                "sequence": 0,
                "audio": encode_pcm(np.zeros(16000, np.float32)),
            }
        )
        event = ws.receive_json()
        assert event["type"] == "turn.error"
        assert event["code"] == "input_not_started"


def test_websocket_rejects_wrong_chunk_and_invalid_base64(tmp_path):
    client, _ = make_client(tmp_path)
    with client.websocket_connect("/ws/console") as ws:
        start_console_session(ws)
        ws.send_json(
            {
                "type": "input.audio.append",
                "sequence": 0,
                "audio": encode_pcm(np.zeros(16001, np.float32)),
            }
        )
        assert ws.receive_json()["code"] == "invalid_pcm_length"
        ws.send_json(
            {
                "type": "input.audio.append",
                "sequence": 0,
                "audio": "not-base64",
            }
        )
        assert ws.receive_json()["code"] == "invalid_audio"


def test_websocket_streams_audio_as_pcm_and_done(tmp_path):
    client, pipeline = make_client(tmp_path)
    with client.websocket_connect("/ws/console") as ws:
        start_console_session(ws)
        ws.send_json(
            {
                "type": "input.audio.append",
                "sequence": 0,
                "audio": encode_pcm(np.zeros(16000, np.float32)),
            }
        )
        events = [ws.receive_json() for _ in range(6)]
        kinds = [event["type"] for event in events]
        assert kinds == [
            "turn.started",
            "asr.final",
            "retrieval.final",
            "rag.injected",
            "answer.audio.delta",
            "answer.done",
        ]
        audio_event = next(
            event for event in events
            if event["type"] == "answer.audio.delta"
        )
        decoded = np.frombuffer(base64.b64decode(audio_event["audio"]), "<f4")
        np.testing.assert_array_equal(decoded, np.array([0.0, 0.5], np.float32))
        assert len(pipeline.sessions[0].frames) == 1


def test_second_input_start_is_rejected_while_capture_active(tmp_path):
    client, _ = make_client(tmp_path)
    with client.websocket_connect("/ws/console") as ws:
        start_console_session(ws)
        ws.send_json({"type": "input.start", "sample_rate": 16000})
        assert ws.receive_json()["code"] == "input_already_started"


def test_continuous_session_accepts_multiple_units(tmp_path):
    client, pipeline = make_client(tmp_path)
    with client.websocket_connect("/ws/console") as ws:
        start_console_session(ws)
        for sequence in range(3):
            ws.send_json(
                {
                    "type": "input.audio.append",
                    "sequence": sequence,
                    "audio": encode_pcm(np.zeros(16000, np.float32)),
                }
            )
            for _ in range(6):
                ws.receive_json()
    assert len(pipeline.sessions[0].frames) == 3


def test_disconnect_cancels_active_turn(tmp_path):
    client, pipeline = make_client(tmp_path)
    with client.websocket_connect("/ws/console") as ws:
        start_console_session(ws)
    assert pipeline.sessions[0].cancelled == 1


def test_health_reports_ready(tmp_path):
    client, pipeline = make_client(tmp_path)
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ready"
    assert pipeline.warmed == 1


def test_console_defaults_to_full_text_retrieval():
    args = _build_parser().parse_args([])
    assert args.retrieval_backend == "tfidf"
    assert args.split_subquestions is False
    assert args.embedding_lexical_rescue is True
    assert args.title_only is False
    assert args.port == 8005
    assert args.vad_start_rms == 0.03
    assert args.vad_continue_rms == 0.015
    assert args.vad_silence_seconds == 2.0
    assert args.vad_max_speech_seconds == 20.0


def test_console_accepts_optional_vector_retrieval():
    args = _build_parser().parse_args([
        "--retrieval-backend", "embedding",
        "--split-subquestions",
    ])
    assert args.retrieval_backend == "embedding"
    assert args.split_subquestions is True


def test_console_accepts_tls_files():
    args = _build_parser().parse_args([
        "--ssl-certfile", "/tmp/cert.pem",
        "--ssl-keyfile", "/tmp/key.pem",
    ])
    assert args.ssl_certfile.name == "cert.pem"
    assert args.ssl_keyfile.name == "key.pem"


def test_input_start_applies_per_turn_retrieval_config(tmp_path):
    client, pipeline = make_client(tmp_path)
    with client.websocket_connect("/ws/console") as ws:
        start_console_session(ws, retrieval={
                "backend": "embedding",
                "title_only": False,
                "top_k": 5,
                "min_score": 0.12,
                "max_evidence_chars": 700,
                "split_subquestions": True,
                "per_subquery_k": 2,
                "embedding_lexical_rescue": False,
            })
    config = pipeline.sessions[0].retrieval_config
    assert config.backend == "embedding"
    assert config.top_k == 5
    assert config.min_score == 0.12
    assert config.title_only is False
    assert config.split_subquestions is True
    assert config.per_subquery_k == 2
    assert config.embedding_lexical_rescue is False


def test_input_start_requires_started_session(tmp_path):
    client, _ = make_client(tmp_path)
    with client.websocket_connect("/ws/console") as ws:
        ws.receive_json()
        ws.send_json({"type": "input.start", "sample_rate": 16000})
        event = ws.receive_json()
        assert event["type"] == "turn.error"
        assert event["code"] == "session_not_started"


def test_session_survives_sequential_turns_and_can_reset(tmp_path):
    client, pipeline = make_client(tmp_path)
    with client.websocket_connect("/ws/console") as ws:
        start_console_session(ws)
        for sequence in range(2):
            ws.send_json({
                "type": "input.audio.append",
                "sequence": sequence,
                "audio": encode_pcm(np.zeros(16000, np.float32)),
            })
            kinds = [ws.receive_json()["type"] for _ in range(6)]
            assert kinds[-1] == "answer.done"
        ws.send_json({"type": "session.reset"})
        assert ws.receive_json()["type"] == "session.reset"
    assert pipeline.started_sessions == 2
    assert pipeline.ended_sessions >= 1
    assert len(pipeline.sessions[0].frames) == 2


def test_session_end_disables_new_inputs(tmp_path):
    client, pipeline = make_client(tmp_path)
    with client.websocket_connect("/ws/console") as ws:
        assert ws.receive_json()["type"] == "session.ready"
        ws.send_json({"type": "session.start"})
        assert ws.receive_json()["type"] == "session.started"
        ws.send_json({"type": "session.end"})
        assert ws.receive_json()["type"] == "session.ended"
        ws.send_json({"type": "input.start", "sample_rate": 16000})
        event = ws.receive_json()
        assert event["code"] == "session_not_started"
    assert pipeline.ended_sessions == 1


def test_playback_state_and_input_end_control_continuous_session(tmp_path):
    client, pipeline = make_client(tmp_path)
    with client.websocket_connect("/ws/console") as ws:
        start_console_session(ws)
        ws.send_json({"type": "playback.state", "active": True})
        ws.send_json({"type": "input.end", "sequence": 0})
        assert ws.receive_json()["type"] == "input.ended"
        ws.send_json({"type": "session.end"})
        assert ws.receive_json()["type"] == "session.ended"
    session = pipeline.sessions[0]
    assert session.playback_active is True
    assert session.end_capture_calls == 1
