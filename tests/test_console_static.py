from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "static" / "console"


def test_console_page_has_required_regions():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert 'id="micButton"' in html
    assert 'id="evidenceList"' in html
    assert 'id="answerText"' in html
    assert 'id="latencyPanel"' in html
    assert 'id="topKInput"' in html
    assert 'id="minScoreInput"' in html
    assert 'id="retrievalMode"' in html
    assert 'id="retrievalBackend"' in html
    assert 'id="splitQuestionsInput"' in html
    assert 'id="lexicalRescueInput"' in html
    assert 'id="historyList"' in html
    assert 'id="sessionButton"' in html
    assert 'id="sessionState"' in html


def test_console_retrieval_options_include_vector_and_split_controls():
    source = (STATIC / "console.js").read_text(encoding="utf-8")
    assert 'backend,' in source
    assert 'split_subquestions:' in source
    assert 'per_subquery_k:' in source
    assert 'embedding_lexical_rescue:' in source


def test_capture_worklet_defaults_to_one_second():
    worklet = (STATIC / "capture-worklet.js").read_text(encoding="utf-8")
    assert "chunkSize || 16000" in worklet or "chunkSize ?? 16000" in worklet


def test_console_does_not_use_media_recorder():
    combined = "\n".join(
        path.read_text(encoding="utf-8")
        for path in STATIC.glob("*.js")
    )
    assert "MediaRecorder" not in combined


def test_audio_stream_does_not_create_or_download_wav_files():
    source = (STATIC / "audio-stream.js").read_text(encoding="utf-8")
    assert "audio/wav" not in source
    assert "download" not in source.lower()


def test_console_prepares_capture_before_start_and_aborts_on_disconnect():
    source = (STATIC / "console.js").read_text(encoding="utf-8")
    assert "await audio.prepare()" in source
    assert "audio.startCapture()" in source
    assert "audio.abort()" in source
    assert "socket.onclose" in source


def test_console_keeps_session_and_waits_for_playback_before_next_turn():
    source = (STATIC / "console.js").read_text(encoding="utf-8")
    assert "session.start" in source
    assert "session.end" in source
    assert "sessionActive" in source
    assert "playbackActive" in source
    assert "startContinuousCapture" in source
    assert "stopContinuousCapture" in source
    assert "input.audio.append" in source
    assert "vad.speech.start" in source
    assert "vad.speech.end" in source
    assert "micButton.disabled = true" in source


def test_console_renders_listen_and_speak_control_events():
    source = (STATIC / "console.js").read_text(encoding="utf-8")
    assert 'case "model.control"' in source
    assert 'control_state === "listen"' in source
    assert 'control_state === "speak"' in source


def test_new_turn_start_is_not_filtered_by_previous_turn_id():
    source = (STATIC / "console.js").read_text(encoding="utf-8")
    assert 'event.type !== "turn.started"' in source
    assert "event.turn_id !== currentTurn" in source


def test_evidence_uses_per_hit_source_and_full_injected_text():
    source = (STATIC / "console.js").read_text(encoding="utf-8")
    assert "hit.source" in source
    assert "完整注入证据" in source


def test_start_console_defaults_to_atomic_knowledge_and_local_tls():
    script = ROOT / "start_console.sh"
    source = script.read_text(encoding="utf-8")
    assert "knowledge/ecommerce_robot_vacuum_atomic.json" in source
    assert "outputs/console_certs" in source
    assert "openssl req -x509" in source
    assert "VAD_START_RMS" in source
    assert "VAD_MAX_SPEECH_SECONDS" in source
    subprocess.run(["bash", "-n", str(script)], check=True)
