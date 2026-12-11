import { StreamingAudioIO } from "./audio-stream.js";

const $ = (selector) => document.querySelector(selector);
const micButton = $("#micButton");
const sessionButton = $("#sessionButton");
const resetButton = $("#resetButton");
const connectionState = $("#connectionState");
const sessionState = $("#sessionState");
const transcriptText = $("#transcriptText");
const partialTag = $("#partialTag");
const answerText = $("#answerText");
const evidenceList = $("#evidenceList");
const eventLog = $("#eventLog");
const toast = $("#toast");
const replayButton = $("#replayButton");
const audioState = $("#audioState");
const miniWave = $(".mini-wave");

let socket = null;
let reconnectTimer = null;
let ready = false;
let busy = false;
let sessionActive = false;
let recording = false;
let preparingCapture = false;
let playbackActive = false;
let sequence = 0;
let currentTurn = null;
let recordStarted = 0;
let recordTimer = null;
let stageTimes = {};
let firstPartialAt = null;
let asrFinalAt = null;
let firstTextAt = null;
let firstAudioAt = null;
let finalRetrievalAt = null;
let totalAt = null;
let hasAudio = false;
let lastRetrievalHits = [];
let lastInjectionWait = null;
const history = [];

const audio = new StreamingAudioIO({
  onChunk: (samples, final, encoded) => {
    if (!recording || !socket || socket.readyState !== WebSocket.OPEN) return;
    socket.send(JSON.stringify({
      type: "input.audio.append",
      sequence: sequence++,
      final,
      audio: encoded,
    }));
  },
  onLevel: (level) => {
    $("#levelBar").style.width = `${Math.round(level * 100)}%`;
  },
  onPlayback: (playing) => {
    const changed = playbackActive !== playing;
    playbackActive = playing;
    if (
      changed
      && sessionActive
      && socket?.readyState === WebSocket.OPEN
    ) {
      socket.send(JSON.stringify({
        type: "playback.state",
        active: playing,
      }));
    }
    miniWave.classList.toggle("playing", playing);
    audioState.textContent = playing ? "正在播放" : (hasAudio ? "播放完成" : "等待回答");
    if (sessionActive) {
      setSessionState(
        playing ? "助手发言中" : "会话等待输入",
        playing ? "busy" : "ready",
      );
    }
    syncControls();
  },
});

function formatMs(value) {
  if (!Number.isFinite(value)) return "—";
  if (value < 1000) return `${Math.round(value)}ms`;
  return `${(value / 1000).toFixed(2)}s`;
}

function formatSeconds(value) {
  return `${value.toFixed(1)}s`;
}

function retrievalOptions() {
  const backend = $("#retrievalBackend").value;
  const topK = Math.max(1, Math.min(10, Number($("#topKInput").value) || 3));
  const minScoreInput = $("#minScoreInput").value.trim();
  const minScore = minScoreInput
    ? Math.max(0, Math.min(1, Number(minScoreInput)))
    : null;
  return {
    backend,
    title_only: $("#retrievalMode").value === "title",
    top_k: topK,
    min_score: minScore,
    max_evidence_chars: 900,
    min_shared_bigrams: 2,
    split_subquestions: backend === "embedding" && $("#splitQuestionsInput").checked,
    per_subquery_k: 3,
    embedding_lexical_rescue: (
      backend === "embedding" && $("#lexicalRescueInput").checked
    ),
  };
}

function setConnection(label, mode) {
  connectionState.textContent = label;
  connectionState.className = `status-pill ${mode}`;
}

function setSessionState(label, mode) {
  sessionState.textContent = label;
  sessionState.className = `status-pill ${mode}`;
}

function syncControls() {
  micButton.disabled = true;
  micButton.classList.toggle("live", recording);
  sessionButton.disabled = !ready || preparingCapture;
  resetButton.disabled = !ready || !sessionActive || preparingCapture;
  sessionButton.textContent = sessionActive ? "结束会话" : "开始会话";
  const primary = micButton.querySelector("strong");
  const secondary = micButton.querySelector("small");
  if (primary) primary.textContent = recording ? "持续监听中" : "等待开始会话";
  if (secondary) {
    secondary.textContent = recording
      ? "音频持续送入 MiniCPM，VAD 自动判断提问"
      : "点击右上角开始会话";
  }
}

function showToast(message) {
  toast.textContent = message;
  toast.hidden = false;
  clearTimeout(showToast.timer);
  showToast.timer = setTimeout(() => { toast.hidden = true; }, 4200);
}

function setStage(name, state, label) {
  const node = document.querySelector(`.stage[data-stage="${name}"]`);
  if (!node) return;
  node.classList.remove("active", "done", "error");
  if (state) node.classList.add(state);
  if (label !== undefined) node.querySelector("em").textContent = label;
}

function resetStages() {
  for (const name of ["mic", "asr", "retrieval", "injection", "model"]) {
    setStage(name, "", "等待");
  }
}

function resetTurn() {
  currentTurn = null;
  stageTimes = {};
  firstPartialAt = null;
  asrFinalAt = null;
  firstTextAt = null;
  firstAudioAt = null;
  finalRetrievalAt = null;
  totalAt = null;
  hasAudio = false;
  lastRetrievalHits = [];
  lastInjectionWait = null;
  transcriptText.textContent = sessionActive
    ? "正在监听，检测到讲话后自动开始识别"
    : "点击开始会话后持续监听";
  partialTag.hidden = true;
  answerText.textContent = "";
  evidenceList.innerHTML = `
    <div class="empty-state">
      <strong>等待问题</strong>
      <p>命中文档、分数和实际注入的证据会显示在这里。</p>
    </div>`;
  eventLog.innerHTML = '<div class="empty-state compact">事件将在这里按到达顺序追加。</div>';
  $("#retrievalState").textContent = "尚未检索";
  $("#turnId").textContent = "尚未开始";
  $("#latencySummary").textContent = "展开查看本轮时间线";
  for (const id of ["metricPartial", "metricAsr", "metricRetrieval", "metricFirstText", "metricFirstAudio", "metricTotal"]) {
    $(`#${id}`).textContent = "—";
  }
  document.querySelectorAll(".trace-row b").forEach((bar) => {
    bar.style.width = "0";
    bar.style.marginLeft = "0";
  });
  document.querySelectorAll(".trace-row em").forEach((node) => { node.textContent = "—"; });
  audio.resetAnswer();
  replayButton.disabled = true;
  resetStages();
  syncControls();
}

function addHistory(event) {
  if (event.type === "answer.done") {
    history.unshift({
      query: transcriptText.textContent || "未识别",
      asr: asrFinalAt,
      retrieval: finalRetrievalAt,
      injection: lastInjectionWait,
      total: event.t_ms,
      hits: lastRetrievalHits.length,
    });
    history.splice(10);
    renderHistory();
  }
}

function renderHistory() {
  if (!history.length) {
    $("#historyList").innerHTML = '<div class="empty-state compact">完成一轮后显示 ASR、检索、注入和总耗时。</div>';
    return;
  }
  $("#historyList").innerHTML = "";
  history.forEach((item) => {
    const row = document.createElement("div");
    row.className = "history-row";
    const query = document.createElement("strong");
    query.textContent = `${item.query} · ${item.hits} hits`;
    const values = [
      formatMs(item.asr),
      formatMs(item.retrieval),
      formatMs(item.injection),
      formatMs(item.total),
    ];
    row.append(query, ...values.map((value) => {
      const node = document.createElement("span");
      node.textContent = value;
      return node;
    }));
    $("#historyList").append(row);
  });
}

function evidenceSections(text) {
  const result = new Map();
  for (const part of String(text || "").split(/\n{2,}(?=\[K\d+\])/)) {
    const match = part.match(/^\[(K\d+)\]/);
    if (match) result.set(match[1], part.replace(/^\[K\d+\]\s*/, ""));
  }
  return result;
}

function logEvent(event, label, hot = false) {
  if (eventLog.querySelector(".empty-state")) eventLog.innerHTML = "";
  const row = document.createElement("div");
  const time = document.createElement("span");
  time.className = hot ? "hot" : "signal";
  time.textContent = `+ ${formatMs(event.t_ms)}`;
  row.append(time, document.createTextNode(`  ${label}`));
  eventLog.append(row);
  eventLog.scrollTop = eventLog.scrollHeight;
}

function updateTrace(name, start, end) {
  if (!Number.isFinite(start) || !Number.isFinite(end)) return;
  stageTimes[name] = { start, end };
  const maxEnd = Math.max(
    totalAt || 0,
    ...Object.values(stageTimes).map((item) => item.end),
    1,
  );
  const row = document.querySelector(`.trace-row[data-trace="${name}"]`);
  const bar = row.querySelector("b");
  bar.style.marginLeft = `${Math.max(0, (start / maxEnd) * 100)}%`;
  bar.style.width = `${Math.max(0.8, ((end - start) / maxEnd) * 100)}%`;
  row.querySelector("em").textContent = formatMs(end - start);
  $("#latencySummary").textContent = `${formatMs(maxEnd)} 已记录 ${Object.keys(stageTimes).length} 个阶段`;
}

function renderEvidence(event) {
  const exists = Array.isArray(event.hits) && event.hits.length;
  if (!exists) {
    evidenceList.innerHTML = `
      <div class="empty-state">
        <strong>无可用证据</strong>
        <p>检索未达到分数或词组门槛，本轮会明确标记为无证据。</p>
      </div>`;
    $("#retrievalState").textContent = "无证据";
    return;
  }
  evidenceList.innerHTML = "";
  const citations = new Map((event.citations || []).map((item) => [item.document_id, item]));
  const sections = evidenceSections(event.evidence);
  event.hits.forEach((hit, index) => {
    const citation = citations.get(hit.document_id) || {};
    const card = document.createElement("article");
    card.className = `evidence-card ${event.type === "retrieval.final" ? "final" : ""}`;
    const head = document.createElement("div");
    head.className = "evidence-head";
    const title = document.createElement("strong");
    title.textContent = hit.title || hit.document_id || `证据 ${index + 1}`;
    const score = document.createElement("span");
    score.className = "evidence-score";
    score.textContent = Number(hit.score).toFixed(3);
    head.append(title, score);
    const content = document.createElement("p");
    content.className = "evidence-content";
    content.textContent = sections.get(citation.id)
      || (event.type === "retrieval.final" ? "该命中未进入最终证据卡" : "候选命中，等待最终证据卡");
    const meta = document.createElement("div");
    meta.className = "evidence-meta";
    const source = document.createElement("span");
    source.textContent = hit.source || citation.source || hit.document_id || "";
    const kind = document.createElement("span");
    kind.textContent = event.type === "retrieval.final" ? "权威证据" : "partial 预检索";
    meta.append(source, kind);
    card.append(head, content, meta);
    evidenceList.append(card);
  });
  if (event.type === "retrieval.final" && event.evidence) {
    const details = document.createElement("details");
    details.className = "evidence-full";
    const summary = document.createElement("summary");
    summary.textContent = "完整注入证据";
    const pre = document.createElement("pre");
    pre.textContent = event.evidence;
    details.append(summary, pre);
    evidenceList.append(details);
  }
  $("#retrievalState").textContent = event.type === "retrieval.final" ? "最终命中" : "预检索";
}

function handleEvent(event) {
  if (
    event.type !== "turn.started"
    && event.turn_id
    && currentTurn
    && event.turn_id !== currentTurn
  ) return;
  switch (event.type) {
    case "session.ready":
      ready = true;
      busy = false;
      sessionActive = false;
      playbackActive = false;
      setConnection("链路在线", "ready");
      setSessionState("会话未开始", "waiting");
      $("#knowledgeName").textContent = event.knowledge.split("/").pop();
      $("#retrievalBackend").value = event.retrieval_backend || "tfidf";
      $("#splitQuestionsInput").checked = Boolean(event.split_subquestions);
      $("#lexicalRescueInput").checked = (
        event.embedding_lexical_rescue !== false
      );
      syncRetrievalControls();
      syncControls();
      break;
    case "session.started":
      sessionActive = true;
      busy = false;
      preparingCapture = false;
      sequence = 0;
      history.length = 0;
      resetTurn();
      renderHistory();
      setConnection("链路在线", "ready");
      setSessionState("持续监听中", "ready");
      logEvent(
        event,
        `session.started VAD start=${event.vad_start_rms ?? "?"} `
          + `continue=${event.vad_continue_rms ?? "?"}`,
      );
      startContinuousCapture();
      syncControls();
      break;
    case "session.ended":
      sessionActive = false;
      busy = false;
      stopContinuousCapture();
      resetTurn();
      setConnection("链路在线", "ready");
      setSessionState("会话已结束", "waiting");
      syncControls();
      break;
    case "session.error":
      ready = false;
      sessionActive = false;
      abortCapture();
      syncControls();
      setConnection("服务错误", "error");
      setSessionState("会话不可用", "error");
      showToast(event.message);
      break;
    case "session.reset":
      sessionActive = true;
      preparingCapture = false;
      sequence = 0;
      resetTurn();
      setConnection("链路在线", "ready");
      setSessionState("会话已重置", "ready");
      startContinuousCapture();
      syncControls();
      break;
    case "input.started":
      setStage("mic", "active", "持续监听");
      setSessionState("持续监听中", "ready");
      logEvent(event, "input.started continuous PCM");
      break;
    case "turn.started":
      currentTurn = event.turn_id;
      busy = true;
      $("#turnId").textContent = event.turn_id;
      setConnection("处理中", "busy");
      setSessionState("会话进行中", "busy");
      syncControls();
      setStage("asr", "active", "开始");
      logEvent(event, "turn.started");
      break;
    case "asr.partial":
      transcriptText.textContent = event.text;
      partialTag.hidden = false;
      if (firstPartialAt === null) {
        firstPartialAt = event.t_ms;
        $("#metricPartial").textContent = formatMs(event.t_ms);
      }
      setStage("asr", "active", "partial");
      logEvent(event, `asr.partial ${event.text}`);
      break;
    case "vad.speech.start":
      setStage("mic", "active", "检测到讲话");
      setSessionState("VAD 检测到讲话", "busy");
      logEvent(event, `vad.start rms=${Number(event.rms).toFixed(4)}`);
      break;
    case "vad.speech.end":
      setStage("mic", "active", "持续监听 / 转写");
      setSessionState("旁路转写中", "busy");
      logEvent(event, `vad.end silence=${event.silence_units}`);
      break;
    case "vad.speech.cancelled":
      logEvent(event, "vad.cancelled assistant speaking", true);
      break;
    case "vad.blocked":
      logEvent(event, `vad.blocked ${event.reason}`);
      break;
    case "playback.guard_expired":
      logEvent(event, "playback.guard_expired VAD restored", true);
      break;
    case "asr.final":
      asrFinalAt = event.t_ms;
      transcriptText.textContent = event.text || "未检测到语音";
      partialTag.hidden = true;
      syncControls();
      $("#metricAsr").textContent = formatMs(event.t_ms);
      setStage("asr", "done", "final");
      updateTrace("asr", firstPartialAt || event.t_ms - (event.finished_s - event.started_s) * 1000, event.t_ms);
      logEvent(event, `asr.final ${event.text || "(empty)"}`);
      break;
    case "asr.retry":
      setStage("asr", "active", "重试");
      logEvent(
        event,
        `asr.retry units=${event.asr_input_units ?? 0}`,
        true,
      );
      break;
    case "retrieval.partial":
      setStage("retrieval", "active", "预检索");
      renderEvidence(event);
      logEvent(event, `retrieval.partial ${event.hits?.length || 0} hits`);
      break;
    case "retrieval.final":
      finalRetrievalAt = event.t_ms;
      lastRetrievalHits = event.hits || [];
      $("#metricRetrieval").textContent = formatMs(event.t_ms);
      setStage("retrieval", "done", "final");
      renderEvidence(event);
      updateTrace("retrieval", event.t_ms - (event.finished_s - event.started_s) * 1000, event.t_ms);
      logEvent(event, `retrieval.final ${event.hits?.length || 0} hits`, true);
      break;
    case "audio.listen":
      if (event.phase === "waiting") {
        setStage("retrieval", "active", "等待 final");
      }
      if (event.control_state === "listen") {
        setStage("model", "active", "保持监听");
      }
      break;
    case "rag.injected":
      lastInjectionWait = event.wait_to_inject_ms;
      setStage("injection", "done", formatMs(event.t_ms));
      setStage("model", "active", "证据已入缓存");
      updateTrace("injection", event.t_ms - (event.finished_s - event.started_s) * 1000, event.t_ms);
      logEvent(event, "rag.injected AUDIO / force_listen", true);
      break;
    case "model.control":
      if (event.control_state === "speak") {
        setStage("model", "active", "发言中");
        setSessionState("助手发言中", "busy");
      } else if (event.control_state === "listen") {
        setStage("model", "active", "保持监听");
      }
      logEvent(event, `model.control ${event.control_state}`, true);
      break;
    case "answer.text.delta":
      if (!answerText.textContent) answerText.textContent = "";
      answerText.textContent += event.text;
      if (firstTextAt === null) {
        firstTextAt = event.t_ms;
        $("#metricFirstText").textContent = formatMs(event.t_ms);
      }
      setStage("model", "active", "文本");
      logEvent(event, `text.delta ${event.text}`);
      break;
    case "answer.audio.delta":
      hasAudio = true;
      replayButton.disabled = false;
      audio.playBase64(event.audio);
      if (firstAudioAt === null) {
        firstAudioAt = event.t_ms;
        $("#metricFirstAudio").textContent = formatMs(event.t_ms);
        audioState.textContent = "开始播放";
      }
      setStage("model", "active", "音频");
      logEvent(event, `audio.delta unit=${event.unit}`);
      break;
    case "answer.done":
      totalAt = event.t_ms;
      busy = false;
      $("#metricTotal").textContent = formatMs(event.t_ms);
      setStage("model", "done", "完成");
      setConnection("链路在线", "ready");
      setSessionState(
        playbackActive ? "助手发言中" : "会话等待输入",
        playbackActive ? "busy" : "ready",
      );
      updateTrace("model", firstTextAt || event.t_ms, event.t_ms);
      if (firstAudioAt !== null) updateTrace("audio", firstAudioAt, event.t_ms);
      logEvent(event, "answer.done", true);
      addHistory(event);
      syncControls();
      break;
    case "no_speech":
      busy = false;
      transcriptText.textContent = (
        `ASR未返回文本（输入 ${event.asr_input_units ?? 0} 个 unit`
        + `${event.retry_attempted ? "，已自动重试" : ""}）`
      );
      setConnection("链路在线", "ready");
      setSessionState("会话等待输入", "ready");
      showToast("ASR 未返回文本，本轮未触发生成");
      logEvent(event, "no_speech", true);
      syncControls();
      break;
    case "turn.error":
      busy = false;
      if (!sessionActive) preparingCapture = false;
      setConnection("本轮错误", "error");
      setSessionState(
        sessionActive ? "会话等待输入" : "会话未开始",
        sessionActive ? "ready" : "waiting",
      );
      setStage("model", "error", "错误");
      showToast(event.message || event.code || "处理失败");
      logEvent(event, `turn.error ${event.code || ""}`, true);
      syncControls();
      break;
    case "turn.cancelled":
      busy = false;
      setConnection("已取消", "waiting");
      setSessionState(
        sessionActive ? "会话等待输入" : "会话未开始",
        sessionActive ? "ready" : "waiting",
      );
      logEvent(event, "turn.cancelled", true);
      syncControls();
      break;
    default:
      break;
  }
}

function connect() {
  clearTimeout(reconnectTimer);
  setConnection("正在连接", "waiting");
  sessionActive = false;
  playbackActive = false;
  sessionButton.disabled = true;
  resetButton.disabled = true;
  syncControls();
  const protocol = location.protocol === "https:" ? "wss:" : "ws:";
  socket = new WebSocket(`${protocol}//${location.host}/ws/console`);
  socket.onopen = () => {
    setConnection("握手中", "waiting");
  };
  socket.onmessage = ({ data }) => {
    try {
      handleEvent(JSON.parse(data));
    } catch (error) {
      showToast(`无法解析服务端事件: ${error.message}`);
    }
  };
  socket.onerror = () => {
    setConnection("连接错误", "error");
  };
  socket.onclose = () => {
    ready = false;
    busy = false;
    sessionActive = false;
    playbackActive = false;
    abortCapture();
    syncControls();
    setConnection("连接断开", "error");
    setSessionState("会话已断开", "error");
    reconnectTimer = setTimeout(connect, 1800);
  };
}

async function startContinuousCapture() {
  if (!sessionActive || recording || preparingCapture) return;
  preparingCapture = true;
  setStage("mic", "active", "准备麦克风");
  syncControls();
  try {
    await audio.prepare();
    if (!sessionActive || !socket || socket.readyState !== WebSocket.OPEN) {
      await audio.abort();
      preparingCapture = false;
      syncControls();
      return;
    }
    sequence = 0;
    recording = true;
    socket.send(JSON.stringify({
      type: "input.start",
      sample_rate: 16000,
    }));
    audio.startCapture();
    preparingCapture = false;
    recordStarted = performance.now();
    clearInterval(recordTimer);
    recordTimer = setInterval(() => {
      const seconds = (performance.now() - recordStarted) / 1000;
      $("#recordTime").textContent = formatSeconds(seconds);
      $("#turnClock").textContent = formatSeconds(seconds);
    }, 80);
    micButton.classList.add("recording");
    setStage("mic", "active", "持续监听");
    syncControls();
  } catch (error) {
    preparingCapture = false;
    recording = false;
    clearInterval(recordTimer);
    micButton.classList.remove("recording");
    await audio.abort();
    if (sessionActive && socket?.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify({ type: "session.end" }));
    }
    showToast(error.message);
    setStage("mic", "error", "失败");
    setConnection("麦克风错误", "error");
    syncControls();
  }
}

async function stopContinuousCapture() {
  if (!recording) return;
  recording = false;
  clearInterval(recordTimer);
  recordTimer = null;
  micButton.classList.remove("recording");
  setStage("mic", "done", "已停止");
  await audio.stop();
  syncControls();
}

async function abortCapture() {
  recording = false;
  preparingCapture = false;
  clearInterval(recordTimer);
  recordTimer = null;
  micButton.classList.remove("recording");
  await audio.abort();
}

sessionButton.addEventListener("click", async () => {
  if (
    !ready
    || preparingCapture
    || !socket
    || socket.readyState !== WebSocket.OPEN
  ) return;
  if (sessionActive) {
    await stopContinuousCapture();
    socket.send(JSON.stringify({ type: "session.end" }));
    return;
  }
  preparingCapture = true;
  syncControls();
  try {
    await audio.prepare();
    socket.send(JSON.stringify({
      type: "session.start",
      retrieval: retrievalOptions(),
    }));
  } catch (error) {
    preparingCapture = false;
    await audio.abort();
    showToast(error.message);
    setStage("mic", "error", "失败");
    setConnection("麦克风错误", "error");
    syncControls();
  }
});

resetButton.addEventListener("click", async () => {
  if (
    !sessionActive
    || !socket
    || socket.readyState !== WebSocket.OPEN
  ) return;
  audio.resetAnswer();
  await stopContinuousCapture();
  socket.send(JSON.stringify({ type: "session.reset" }));
});

replayButton.addEventListener("click", () => {
  if (hasAudio) audio.replay();
});

function syncRetrievalControls() {
  const embedding = $("#retrievalBackend").value === "embedding";
  $("#splitQuestionsInput").disabled = !embedding;
  $("#lexicalRescueInput").disabled = !embedding;
  if (!embedding) $("#splitQuestionsInput").checked = false;
}

$("#retrievalBackend").addEventListener("change", syncRetrievalControls);
syncRetrievalControls();

window.addEventListener("beforeunload", () => {
  abortCapture();
  socket?.close();
});

resetTurn();
connect();
