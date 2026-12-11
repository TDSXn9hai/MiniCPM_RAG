# MiniCPM RAG：官方全双工 text_list 入口

最新副本同步行为见 [COPY_SYNC_UPDATE.md](COPY_SYNC_UPDATE.md)：默认标题检索；音频无证据交由模型生成；全文检索用 `--full-text`。

使用 MiniCPM-o 4.5 官方全双工接口，**后台 ASR/RAG 与 MiniCPM 同卡并行，应用全程保持 AUDIO**。
检索证据与问题通过 `streaming_prefill(audio_waveform=..., text_list=[...])` 合并输入，
注入所在 unit 保持强制监听，下一 AUDIO unit 才释放监听并生成文字与语音。
没有独立 TEXT prefill、私有 KV cache 注入或官方模型源码修改。

本仓库包含完整应用代码、知识样例、单元测试、集成测试和实验文档。
模型权重、模型目录、运行输出、虚拟环境与缓存均不上传。

## 安装

验证环境为 Linux、Python 3.10、CUDA GPU，PyTorch 2.8.0、Transformers 4.51.0。
原测试使用 A800 80GB；不代表其他硬件已经验证。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
# 请根据自己的驱动/CUDA 环境安装适配的 PyTorch；原测试版本为 2.8.0。
pip install -r requirements.txt
```

纯检索和单元测试可只安装轻量依赖：

```bash
pip install -r requirements-retrieval.txt
python run_rag.py --query '上海出差住宿能报多少' --retrieve-only
python -m pytest tests test_evaluation.py -q
```

## 准备模型

请将完整官方 MiniCPM-o 4.5 模型目录放到 `model/`，或通过 `--model-path` 指定。
目录必须包含官方 Python 实现、配置、tokenizer、全部权重分片及 Token2Wav 所需 assets，
不能只拷贝 safetensors。原验证采用官方 revision：
`fb09628e98b1f55d8d5b863e0eccfcdd11bff499`。
来源清单见 `source_manifest.json`，其中绝对路径仅记录原实验环境，不要求本机存在。

可复用已有完整目录；没有模型时，按官方模型说明获取：
https://huggingface.co/openbmb/MiniCPM-o-4_5

本项目运行时强制离线加载，不会自动下载缺失模型。`trust_remote_code=True` 会执行模型目录中的
官方 Python 实现，应使用可信官方文件。参考音色 `assets/ref_audio.wav` 来自原 MiniCPM demo，
模型及其资源的使用条件以各自上游授权为准，本仓库不重新授予模型授权。

## 运行

音频入口需要完整本地 Whisper-small，默认放在 `models/whisper-small/`，也可通过
`--asr-model` 指定。Whisper 和 MiniCPM 默认均常驻逻辑 `cuda:0`；启动阶段顺序加载，
每轮推理通过后台线程和独立 CUDA stream 并行。TF-IDF 检索在后台 CPU 执行。

```bash
# 同卡异步 ASR/RAG + AUDIO 监听和注入。
CUDA_VISIBLE_DEVICES=0 python -u run_rag.py \
  --audio /path/to/question.wav \
  --model-path /path/to/MiniCPM-o-4_5 \
  --asr-model /path/to/whisper-small --device cuda:0

# 仅检索，不需要模型或 GPU。
python run_rag.py --query '上海出差住宿能报多少' --retrieve-only

# 真实模型文字/语音生成。请先确认目标 GPU 空闲。
CUDA_VISIBLE_DEVICES=0 python -u run_rag.py \
  --model-path /path/to/MiniCPM-o-4_5 \
  --knowledge knowledge/sample.json \
  --query '上海出差住宿能报多少'

# 同一模型会话连续提问，知识文件每轮检查更新。
CUDA_VISIBLE_DEVICES=0 python -u run_rag.py \
  --model-path /path/to/MiniCPM-o-4_5 --interactive
```

交互时 `/reset` 重置模型会话，`/quit` 退出。可重复使用 `--query` 顺序提问。
默认模型路径为 `model/`，默认知识文件为 `knowledge/sample.json`。
使用原工程知识文件时传 `--knowledge /path/to/minicpm_rag_test/knowledge/sample.json`。
默认输出 `outputs/rag/<UTC时间>/`；用 `--output` 指定新目录，已有结果时拒绝覆盖。

## 数据流和代码

```text
后台 worker：完整音频 → Whisper ASR → TF-IDF RAG → Future
MiniCPM owner：音频 AUDIO + force_listen → 等待时静音 AUDIO + force_listen
→ AUDIO + text_list 注入，继续 listen → 下一 AUDIO unit 释放 → 分块文字/24kHz WAV
```

| 文件 | 用途 |
|---|---|
| `rag_core.py` | 从原 minicpm_rag_test 迁移的检索、证据卡与引用结构 |
| `rag_pipeline.py` | 文件校验、SHA256 热更新、弱命中过滤、无证据拒答及生成编排 |
| `async_audio_rag.py` | 常驻 Whisper、后台 ASR/RAG worker 和并行流水线 |
| `official_runtime.py` | 全 AUDIO API 适配、监听门控、会话管理和音频流输出 |
| `run_rag.py` | 可直接运行的 RAG CLI |
| `tests/` | 检索/API/CLI 单元测试与真实 GPU 集成驱动 |
| `run_probe.py` | 原官方入口与混合输入诊断实验，含明确标注的对照干预 |
| `transcribe_outputs.py` | 生成 WAV 的独立 Whisper 转写 |

新增 RAG 运行路径不调用诊断实验中的 pending_logits 干预。
原 run_probe.py 的音频诊断用例需通过 `--user-audio /path/to/fixture.wav` 提供输入音频。
检索参数、接口、会话约束及输出格式见 [RAG_GUIDE.md](RAG_GUIDE.md)。

## 验证结果和边界

**31 项自动化测试通过**。原工作区中已完成真实同 GPU 并行、检索等待门控和多轮热更新验证：

- 自然返回时序：ASR 约 0.58 秒与 MiniCPM AUDIO 处理区间重叠，检索也有重叠；模型正常回答，
  但只是泛化应答，没有展开资料细节。
- 受控延迟检索：等待两个 AUDIO unit、注入 unit 仍保持监听，之后回答包含全部目标资料细节。
- 文字入口改为 AUDIO 后，同一会话 600→437 元知识热更新和无证据拒答通过。
- 生成 WAV 的独立转写识别到资料细节和金额，存在同音字误识别。

两个模型同时 `from_pretrained` 曾出现 meta tensor 错误，现已改为顺序启动构造，
随后推理并行。该回归已加入测试。历史独立 TEXT 和音频空回答结果保留在旧报告中。

**模型使用证据的质量仍有格式/时序敏感性**。当前是完整音频文件后台 ASR 与 MiniCPM
CLI 文件音频路径不是麦克风增量转写服务；Web 控制台另行实现了 VAD 和 WebSocket。
独立 CUDA stream 允许同卡调度，不保证 kernel 必然同时运行。词面检索分数不是可信概率，
引用标识送入的证据，不表示已验证每句回答。

文件最多30秒。`--asr-device` 如显式设置必须与 `--device` 一致；不再以 CPU ASR 运行并行音频路径。
`--retrieval-timeout 120` 设置等待超时，`--wait-unit-seconds 1` 控制静音等待 unit 间隔。
音频无证据时保持监听并返回固定文字拒答，不生成拒答 WAV；此时 model_called=true、generation_called=false。
文字无证据时不调用 MiniCPM。

更多资料：

- [异步同卡实现验证](report/1116-ASYNC_AUDIO_RAG_REPORT.md)：最新实现、重叠时间线及真实结果。
- [AUDIO 门控与换行对照](report/1116-AUDIO_GATE_NEWLINE_REPORT.md)、[末段混合输入对照](report/1116-AUDIO_TAIL_RAG_REPORT.md)。
- [旧版 RAG 验证记录](report/1116-RAG_REPORT.md)：串行/独立 TEXT 入口的历史结果。
- [原官方入口实验说明](PROBE_README.md)及[详细报告](report/1116-REPORT.md)：包含混合输入问题的对照。
- [多轮连续会话 RAG 验证](report/1210-MULTITURN_RAG_REPORT.md)：KV 复用、知识热更新和历史事实泄漏检查。
- [真实语音 RAG 矩阵汇报](report/1203-REAL_VOICE_RAG_MATRIX_REPORT.pptx)：矩阵实验汇报材料。
- PPT 汇报材料由 `generate_voice_rag_ppt.py` 生成，额外依赖见 `requirements-reporting.txt`。
- `outputs/` 下的路径是历史运行记录位置，原始输出不随仓库上传。

本仓库是从 avatar_full/minicpm_official_rag_test 整理的独立版本。
历史文档中的原工作区路径/GPU 编号仅作实验溯源；新环境请优先按本 README 操作。

## 运行验证

```bash
python -m pytest tests test_evaluation.py -q
# 需已准备 model/ 和空闲 GPU，固定写入 outputs/rag_integration/；已有目录会拒绝重跑。
CUDA_VISIBLE_DEVICES=0 python -u tests/integration_rag.py --output outputs/new_text_regression
# 真实同卡并行及人为延迟检索门控，需完整 model/，输入使用自己的 WAV。
CUDA_VISIBLE_DEVICES=0 python -u tests/integration_async_audio.py \
  --audio /path/to/question.wav --asr-model /path/to/whisper-small
# 从真实输出 WAV 独立转写，需要本地 Whisper-small。
CUDA_VISIBLE_DEVICES=0 python transcribe_outputs.py \
  --results outputs/rag_integration/results.json --model /path/to/whisper-small
```

本次发布前对整理后的仓库运行了单元测试；没有在独立发布目录重复加载权重执行 GPU 实验。

末段混合输入和换行诊断脚本可显式运行：

```bash
python test_audio_tail_rag.py --audio /path/to/question.wav --asr-model /path/to/whisper-small
python probe_audio_gate_newline.py --audio /path/to/question.wav --asr-model /path/to/whisper-small
```

两个诊断脚本固定保留各自 outputs 子目录，已有目录时拒绝覆盖；与原 run_probe.py 一样，
包含实验对照的逻辑，不能替代正式 run_rag.py。pytest.ini 使默认测试只收集单元测试。


## 副本同步更新：标题检索与音频无证据行为

本次从 omni_bench_eval/minicpm_official_rag_test 同步四个文件的行为变化：
async_audio_rag.py、official_runtime.py、rag_pipeline.py 和音频流水线测试。

- 默认 title_only=True：仅对标题建立索引，正文仍作为证据返回。
- CLI新增 --full-text 显式使用标题+正文检索；API可用 RetrievalConfig(title_only=False)。
  差旅样例问题“上海出差住宿能报多少”需 --full-text，否则默认标题检索可能无命中。
- 默认检索后端保持 TF-IDF。可添加 `--retrieval-backend embedding` 使用本地
  `models/bge-small-zh-v1.5`，并可用 `--split-subquestions` 对显式复合问题拆分后多路召回。
- Web 控制台可在每轮请求中选择 TF-IDF 或向量后端，并单独开启复合题拆分。
- 向量后端默认开启“词法兜底”，只允许 0.40 到 0.45 附近且具有足够 bigram
  重合的候选进入证据，可在页面关闭以比较严格向量效果。
- 后端对比入口为 `.venv/bin/python tests/evaluate_retrieval_backends.py`。
- 音频路径无可用证据时仍注入空 reference，维持 AUDIO 注入门控后由模型决定回答或拒绝。
  返回 no_evidence=true、application_refusal_enabled=false、generation_called=true；
  status按正常结束及非空文字判定 answered/incomplete，不代表有证据或事实正确。
- 文字路径的应用层固定拒答和 retrieve-only 行为保持原有逻辑。
- 空参考资料下模型可能输出无依据内容；该变化是取消音频应用拒答，不是事实性改善。
- 差旅多轮集成脚本明确使用 --full-text；新增CLI测试覆盖默认标题模式与全文选项。

旧报告记录的是当时实现，本节更新覆盖其中“音频无证据不生成”的历史描述。
本次验证为单元测试及编译检查，没有重新运行真实GPU生成实验。


## Qwen3-ASR 流式服务与 final-only RAG

新增 `Qwen3ASRStreaming` 和 `Qwen3ASRHTTPBackend`。音频按约 2 秒分块发送到 Qwen 官方
streaming API（`/api/start`、`/api/chunk`、`/api/finish`），partial 文本只记录；
只有 final transcript 才进入 RAG，避免 partial 抖动造成重复检索。

```bash
CUDA_VISIBLE_DEVICES=0 python -u run_rag.py \
  --audio /path/to/question.wav \
  --asr-backend qwen-http \
  --qwen-asr-url http://127.0.0.1:18180 \
  --device cuda:0
```

实测组合为 Qwen3-ASR-1.7B、vLLM 0.14.0、Torch 2.9.1+cu128 和
Transformers 4.57.6。13.7 秒示例音频识别为
“当出现《植物大战僵尸》的时候，提醒我。”，vLLM 推理约 0.93 秒。

真实 HTTP ASR 结果已完成 RAG 命中，并在测试 runtime 中产生
`asr.final → retrieval.result → rag.injected` 事件；注入使用静音 AUDIO +
`text_list`，注入 unit 保持 `force_listen`。自动化测试增至 35 项。
环境、版本兼容矩阵和启动命令见 [QWEN3ASR_ENVIRONMENT.md](QWEN3ASR_ENVIRONMENT.md)。

## 流式语音 RAG 控制台

`console_server.py` 提供一个人工评测页面。浏览器使用 AudioWorklet 采集
16 kHz mono float32 PCM，每 1 秒通过 WebSocket 发送一次；服务端把同一 PCM unit
同时送入 MiniCPM AUDIO owner 和 Qwen3-ASR worker。ASR partial 进入独立
latest-wins RAG worker 做预检索，final transcript 产生唯一可注入的权威检索结果。

麦克风输入和 24 kHz 回答音频都只保存在内存中。控制台不使用 MediaRecorder，
不生成 WAV/WebM/Opus，也不在服务端保存输入或输出音频。

先启动 Qwen3-ASR：

```bash
CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_HOST_IP=127.0.0.1 VLLM_PORT=18580 \
NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo \
.venv-qwen/bin/python -m qwen_asr.cli.demo_streaming \
  --asr-model-path "$(pwd)/models/Qwen3-ASR-1.7B" \
  --host 127.0.0.1 --port 18180 \
  --chunk-size-sec 1.0 --unfixed-chunk-num 2 --unfixed-token-num 5
```

再启动控制台：

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
.venv/bin/python -u console_server.py \
  --knowledge knowledge/squad_zh_25.json \
  --full-text --host 0.0.0.0 --port 8005 \
  --ssl-certfile /root/paddlejob/workspace/env_run/avatar_full/audio_dual_avatar/minicpm_demo/certs/cert.pem \
  --ssl-keyfile /root/paddlejob/workspace/env_run/avatar_full/audio_dual_avatar/minicpm_demo/certs/key.pem \
  --qwen-asr-url http://127.0.0.1:18180
```

打开 `https://127.0.0.1:8005/console`。证书是自签名证书，首次访问需要在
浏览器中确认继续。麦克风需要 localhost 或 HTTPS。

点击“开始会话”后，麦克风持续采集，音频按 1 秒 unit 不间断送入 MiniCPM，包括静音和
助手发言期间的环境音频。只有开始会话和手动重置时清空 MiniCPM session，后续轮次复用
同一 LLM/音频 KV，不会重新加载模型。

旁路 ASR 由服务端 VAD 控制。默认基础开始阈值为 RMS `0.03`，持续讲话阈值为 RMS `0.015`，
并按背景噪声底自适应抬高：有效开始阈值为
`max(0.03, noise_floor * 2.5)`，有效持续阈值为
`max(0.015, noise_floor * 1.5)`。按 50 ms 帧计算，至少 150 ms 达到开始阈值才进入讲话态；
连续 2 秒低于持续阈值判定讲话结束，单段最长 20 秒。静音 unit 只进入 MiniCPM，不送入
ASR。VAD 讲话结束后 final transcript 触发 RAG；
检索完成后的下一条真实音频 unit 与证据一起注入，不再用静音 unit 填充。注入 unit 保持
`listen`，再下一条真实音频 unit 才允许发言。

如果 VAD 已收到讲话 PCM 但 ASR final 为空，服务端会用本轮全部讲话 unit 自动重试一次；
ASR finish 超过 12 秒仍无 final 时返回 `asr_timeout`。事件中包含 `asr_input_units`，
用于区分“没有送入音频”和“音频已送入但转写为空”。ASR final 后不再同步 join ASR worker，
避免 worker 清理阻塞检索。

助手发言期间 VAD/ASR 不启动新的问题，避免旁人说话或环境音频打断回答，但所有音频仍持续
进入 MiniCPM。如果浏览器漏发 `playback.state=false`，服务端会根据最近回答音频时长加
2 秒自动释放播放门控，并返回 `playback.guard_expired`。被门控期间会输出限频的
`vad.blocked` 事件，便于确认第二问未触发的原因。结束会话和重置按钮始终可用，可在异常
卡住时强制恢复。点击“结束会话”或断开页面时清理当前会话；“重置会话”清空 KV 后重新
进入持续监听。

也可以用仓库根目录的一键入口同时启动 Qwen3-ASR 和控制台：

```bash
./start_console.sh
```

脚本默认使用 ASR GPU `2`、MiniCPM GPU `0`、控制台端口 `8005`，并通过
HTTPS 启用麦克风。默认知识库为
`knowledge/ecommerce_robot_vacuum_atomic.json`；默认在 `outputs/console_certs/`
生成或续期本地自签名证书，不再依赖 avatar 工作区证书。可通过 `ASR_GPU`、
`MINICPM_GPU`、`ASR_PORT`、`CONSOLE_PORT`、`SSL_CERTFILE`、`SSL_KEYFILE`、
`SSL_DAYS`、`KNOWLEDGE_PATH`、`VAD_START_RMS`、`VAD_CONTINUE_RMS`、
`VAD_NOISE_FLOOR`、`VAD_NOISE_MULTIPLIER`、`VAD_SILENCE_SECONDS`、
`VAD_MAX_SPEECH_SECONDS` 和模型路径等环境变量覆盖。
脚本退出时会自动回收它启动的 ASR 子进程。

真实 WebSocket 集成入口：

```bash
.venv/bin/python tests/integration_console_stream.py \
  --url wss://127.0.0.1:8005/ws/console \
  --audio "/path/to/question.wav" \
  --output outputs/console_integration
```

集成测试只把输入 WAV 作为测试 fixture 读成内存 PCM，不经过控制台保存。
`squad_zh_25.json` 没有配套问题音频时，可先用
`run_rag.py --retrieve-only --full-text` 验证检索；麦克风交互由页面完成。

当前控制台已实现能量阈值 VAD 自动断句，不实现语义 VAD、用户主动插话或生成中途取消。
