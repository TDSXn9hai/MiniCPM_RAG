#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

ASR_GPU="${ASR_GPU:-2}"
MINICPM_GPU="${MINICPM_GPU:-0}"
ASR_HOST="${ASR_HOST:-127.0.0.1}"
ASR_PORT="${ASR_PORT:-18180}"
CONSOLE_HOST="${CONSOLE_HOST:-0.0.0.0}"
CONSOLE_PORT="${CONSOLE_PORT:-8005}"
SSL_DIR="${SSL_DIR:-${ROOT_DIR}/outputs/console_certs}"
SSL_CERTFILE_EXPLICIT="${SSL_CERTFILE:+1}"
SSL_KEYFILE_EXPLICIT="${SSL_KEYFILE:+1}"
SSL_CERTFILE="${SSL_CERTFILE:-${SSL_DIR}/cert.pem}"
SSL_KEYFILE="${SSL_KEYFILE:-${SSL_DIR}/key.pem}"
SSL_DAYS="${SSL_DAYS:-30}"
ASR_MODEL_PATH="${ASR_MODEL_PATH:-${ROOT_DIR}/models/Qwen3-ASR-1.7B}"
MINICPM_MODEL_PATH="${MINICPM_MODEL_PATH:-${ROOT_DIR}/model}"
KNOWLEDGE_PATH="${KNOWLEDGE_PATH:-${ROOT_DIR}/knowledge/ecommerce_robot_vacuum_atomic.json}"
REF_AUDIO_PATH="${REF_AUDIO_PATH:-${ROOT_DIR}/assets/ref_audio.wav}"
QWEN_PYTHON="${QWEN_PYTHON:-${ROOT_DIR}/.venv-qwen/bin/python}"
MINICPM_PYTHON="${MINICPM_PYTHON:-${ROOT_DIR}/.venv/bin/python}"
VAD_START_RMS="${VAD_START_RMS:-0.03}"
VAD_CONTINUE_RMS="${VAD_CONTINUE_RMS:-0.015}"
VAD_NOISE_FLOOR="${VAD_NOISE_FLOOR:-0.02}"
VAD_NOISE_MULTIPLIER="${VAD_NOISE_MULTIPLIER:-2.5}"
VAD_SILENCE_SECONDS="${VAD_SILENCE_SECONDS:-2}"
VAD_MAX_SPEECH_SECONDS="${VAD_MAX_SPEECH_SECONDS:-20}"

asr_pid=""

cleanup() {
    local status=$?
    trap - EXIT INT TERM
    if [[ -n "${asr_pid}" ]] && kill -0 "${asr_pid}" 2>/dev/null; then
        kill "${asr_pid}" 2>/dev/null || true
        wait "${asr_pid}" 2>/dev/null || true
    fi
    exit "${status}"
}
trap cleanup EXIT INT TERM

require_file() {
    if [[ ! -e "$1" ]]; then
        echo "missing required path: $1" >&2
        exit 1
    fi
}

ensure_tls_files() {
    if [[ -n "${SSL_CERTFILE_EXPLICIT}" || -n "${SSL_KEYFILE_EXPLICIT}" ]]; then
        require_file "${SSL_CERTFILE}"
        require_file "${SSL_KEYFILE}"
        return
    fi

    local renew=0
    if [[ ! -e "${SSL_CERTFILE}" || ! -e "${SSL_KEYFILE}" ]]; then
        renew=1
    elif ! openssl x509 -checkend 86400 -noout -in "${SSL_CERTFILE}" >/dev/null 2>&1; then
        renew=1
    fi
    if [[ "${renew}" -eq 0 ]]; then
        return
    fi
    if ! command -v openssl >/dev/null 2>&1; then
        echo "openssl is required to generate a local self-signed certificate" >&2
        exit 1
    fi
    mkdir -p "$(dirname -- "${SSL_CERTFILE}")"
    echo "generating local self-signed certificate: ${SSL_CERTFILE}"
    openssl req -x509 -newkey rsa:2048 -nodes \
        -keyout "${SSL_KEYFILE}" \
        -out "${SSL_CERTFILE}" \
        -days "${SSL_DAYS}" \
        -subj "/CN=localhost" \
        -addext "subjectAltName=DNS:localhost,IP:127.0.0.1" >/dev/null 2>&1
    chmod 600 "${SSL_KEYFILE}"
}

require_file "${QWEN_PYTHON}"
require_file "${MINICPM_PYTHON}"
require_file "${ASR_MODEL_PATH}"
require_file "${MINICPM_MODEL_PATH}"
require_file "${KNOWLEDGE_PATH}"
require_file "${REF_AUDIO_PATH}"
ensure_tls_files

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    cat <<USAGE
Start the Qwen3-ASR service and the MiniCPM streaming RAG console.

Environment overrides:
  ASR_GPU=2 MINICPM_GPU=0
  ASR_HOST=127.0.0.1 ASR_PORT=18180
  CONSOLE_HOST=0.0.0.0 CONSOLE_PORT=8005
  SSL_CERTFILE=... SSL_KEYFILE=... SSL_DAYS=30
  ASR_MODEL_PATH=... MINICPM_MODEL_PATH=...
  KNOWLEDGE_PATH=... REF_AUDIO_PATH=...
  VAD_START_RMS=0.03 VAD_CONTINUE_RMS=0.015 VAD_NOISE_FLOOR=0.02
  VAD_NOISE_MULTIPLIER=2.5 VAD_SILENCE_SECONDS=2
  VAD_MAX_SPEECH_SECONDS=20

Default knowledge:
  ${ROOT_DIR}/knowledge/ecommerce_robot_vacuum_atomic.json

Without explicit SSL_CERTFILE/SSL_KEYFILE, a local self-signed certificate is
generated under outputs/console_certs/ when missing or within one day of expiry.

Open https://${CONSOLE_HOST}:${CONSOLE_PORT}/console after startup.
USAGE
    trap - EXIT INT TERM
    exit 0
fi

echo "starting Qwen3-ASR on GPU ${ASR_GPU} at http://${ASR_HOST}:${ASR_PORT}"
CUDA_VISIBLE_DEVICES="${ASR_GPU}" \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_HOST_IP=127.0.0.1 VLLM_PORT=18580 \
NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo \
"${QWEN_PYTHON}" -m qwen_asr.cli.demo_streaming \
  --asr-model-path "${ASR_MODEL_PATH}" \
  --host "${ASR_HOST}" --port "${ASR_PORT}" \
  --chunk-size-sec 1.0 --unfixed-chunk-num 2 --unfixed-token-num 5 &
asr_pid=$!

echo "waiting for Qwen3-ASR service..."
for _ in $(seq 1 180); do
    if ! kill -0 "${asr_pid}" 2>/dev/null; then
        wait "${asr_pid}" || true
        echo "Qwen3-ASR exited before becoming ready" >&2
        exit 1
    fi
    if (exec 3<>"/dev/tcp/${ASR_HOST}/${ASR_PORT}") 2>/dev/null; then
        exec 3>&-
        exec 3<&-
        break
    fi
    sleep 1
done

if ! (exec 3<>"/dev/tcp/${ASR_HOST}/${ASR_PORT}") 2>/dev/null; then
    echo "timed out waiting for Qwen3-ASR at ${ASR_HOST}:${ASR_PORT}" >&2
    exit 1
fi
exec 3>&-
exec 3<&-

echo "starting MiniCPM streaming RAG console at https://${CONSOLE_HOST}:${CONSOLE_PORT}/console"
CUDA_VISIBLE_DEVICES="${MINICPM_GPU}" \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
"${MINICPM_PYTHON}" -u "${ROOT_DIR}/console_server.py" \
  --knowledge "${KNOWLEDGE_PATH}" \
  --full-text \
  --model-path "${MINICPM_MODEL_PATH}" \
  --ref-audio "${REF_AUDIO_PATH}" \
  --qwen-asr-url "http://${ASR_HOST}:${ASR_PORT}" \
  --vad-start-rms "${VAD_START_RMS}" \
  --vad-continue-rms "${VAD_CONTINUE_RMS}" \
  --vad-noise-floor "${VAD_NOISE_FLOOR}" \
  --vad-noise-multiplier "${VAD_NOISE_MULTIPLIER}" \
  --vad-silence-seconds "${VAD_SILENCE_SECONDS}" \
  --vad-max-speech-seconds "${VAD_MAX_SPEECH_SECONDS}" \
  --host "${CONSOLE_HOST}" --port "${CONSOLE_PORT}" \
  --ssl-certfile "${SSL_CERTFILE}" --ssl-keyfile "${SSL_KEYFILE}"
