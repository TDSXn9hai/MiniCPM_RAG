# ecommerce_robot_vacuum.json 真实音频 RAG 问答测试报告

测试日期：2026-12-01<br>
正式运行目录：`outputs/e2e_voice_rag/20261201_202920_344790`<br>
知识库：`knowledge/ecommerce_robot_vacuum.json`<br>
知识库 SHA-256：`4d1b45ba7671bdf8e2d4d1e7fea3462c2eb0c934c672e440d692a8d4e8039098`<br>
测试规模：40 条知识各对应 1 个问题，每个问题使用同一 WAV 提两遍，共 80 轮。

## 结论

本次完成了新的 80 轮真实音频测试，没有复用历史结果。问题音频由本机 PaddleSpeech 合成，测试管线只接收音频。

| 指标 | 本次结果 |
|---|---:|
| 问题 WAV | 40 个，24 kHz，总时长 116.4 秒 |
| 正式问答轮数 | 80 |
| `asr.final → retrieval.result → rag.injected → answer.audio` 完整链路 | 80/80 |
| 生成回答 WAV | 80/80，24 kHz，总时长 304.24 秒 |
| 正确知识条目进入引用 | 76/80 |
| MiniCPM 文本包含参考事实 | 76/80 |
| 回答音频二次 ASR 命中既定规则 | 69/80 |
| 测试脚本异常或中断轮次 | 0/80 |

完整音频服务能够持续运行并完成端到端处理。RAG 和回答正确性没有达到 80/80，共 4 轮未检索到目标知识，对应 MiniCPM 文本事实也不正确。

69/80 是回答音频再经 Qwen3-ASR 后的规则结果，不是人工听评准确率。逐轮复核发现该规则既有误报也有漏报。例如尘袋第一轮的回答转录为“十三升”，目录规则因其中包含“三升”而误判通过。唤醒词的“小周，小周”是“小舟小舟”的同音转录，却因标点被规则判错。因此不能把 69/80 直接解释为回答音频真实正确率。

## 正确性失败

| 条目 | 轮次 | 问题 ASR | 检索结果 | MiniCPM 文本 | 参考事实 | 判断 |
|---|---:|---|---|---|---|---|
| `ecom-z8-size` | 1、2 | 不算激战，只称主机有多重。 | 未命中 | 无法确认。 | 4.2 公斤 | 输入 ASR 将“基站”识别成“激战”，RAG 未召回 |
| `ecom-z8-consumables` | 1、2 | 单买一个主刷配件要多少钱？ | 未命中 | 单买一个主刷配件要100元。 | 69 元 | 检索失败，并生成了错误价格 |

主刷配件价格问题需要优先处理。问题 ASR 两次都正确，但检索两次都没有召回耗材条目，MiniCPM 随后给出了无证据的错误报价。

回答音频二次转录的主要问题还包括：

- 尘袋第一轮把 3 升转成“十三升”。
- 颜色两轮均未完整保留“月岩白”，模型原始文本两次都是正确的。
- 双十二到手价两轮分别转成“两千五”和“两千五百八十九”，模型原始文本两轮都是 2599 元。
- 上下水版问题的输入 ASR 两轮把“上下水版”识别成“上下甩板”，MiniCPM 重复了错误术语，但 1.5 米这一数值正确。
- 唤醒词两轮被转录成同音的“小周，小周”。主刷价格之外，未发现新的错误报价。

以上音频事实来自回答 WAV 的独立 ASR 转录。没有进行人工盲听，不能仅凭转录差异区分 MiniCPM 发音问题和回答 ASR 的识别问题。

## 检索与注入核查

以首轮电池问题为例，正式 trace 中记录了：

1. 问题音频被 Qwen3-ASR 转写为“充满电要多长时间？”。
2. RAG 命中 `ecom-z8-battery`，并在 trace 的 `retrieval.evidence` 中保存完整知识条目。
3. 事件顺序为 `asr.final → retrieval.result → rag.injected → answer.audio`。
4. MiniCPM 输出“充满电要约4小时。”。
5. 回答 WAV 再次经 Qwen3-ASR 得到“充满电要约四小时。”。

有证据的轮次都实际执行了 RAG 注入和回答音频生成。无证据的 4 轮也会完成事件链并生成音频，但 80/80 的链路完成数不能解释为 80/80 正确检索。

## 环境和资源

PaddleSpeech 主模型下载地址按要求只对目标 URL 清除代理变量后直连访问：

```text
URL: https://paddlespeech.bj.bcebos.com/Parakeet/released_models/fastspeech2/fastspeech2_nosil_baker_ckpt_0.4.zip
HTTP: 200
大小: 488,623,401 bytes
MD5: 637d28a5e53aa60275612ba4393d5f22
```

专用 TTS 环境位于 PaddleSpeech 下载路径内：

```text
/root/.paddlespeech/downloads/tts_venv
```

关键版本：

```text
Python 3.10.12
paddlespeech 1.4.1
paddlepaddle 2.6.2
numpy 1.24.4
scipy 1.10.1
librosa 0.8.1
paddlenlp 2.8.1
datasets 2.16.1
huggingface-hub 0.25.2
```

PaddleSpeech 1.4.1 自动请求的 `G2PWModel_1.1.zip` 地址返回 404。本测试改用 PaddleSpeech 自带的本地 `pypinyin` 中文前端，并针对 PaddleSpeech 1.4.1 与 PaddlePaddle 2.6.2 的标量长度兼容问题加入运行期补丁。Paddle 完成音频写入后仍会保留后台线程，因此批量 TTS 子进程在全部 WAV 写完后显式退出。上述处理都位于专用 TTS 环境中，没有影响 ASR 或 MiniCPM 环境。

ASR 使用 `models/Qwen3-ASR-1.7B`、vLLM 0.14.0、PyTorch 2.9.1+cu128，在物理 GPU 2 启动并监听 `127.0.0.1:18180`。MiniCPM 使用 `model/` 权重和 `assets/ref_audio.wav`，在物理 GPU 1 运行。本次测试前 ASR 与 MiniCPM 权重均存在，没有使用模拟 ASR、文本问题或外部 TTS 服务。

## 复现

启动 ASR：

```bash
CUDA_VISIBLE_DEVICES=2 \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
VLLM_ENABLE_V1_MULTIPROCESSING=0 \
VLLM_HOST_IP=127.0.0.1 VLLM_PORT=18580 \
NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo \
.venv-qwen/bin/python -m qwen_asr.cli.demo_streaming \
  --asr-model-path "$PWD/models/Qwen3-ASR-1.7B" \
  --host 127.0.0.1 --port 18180 \
  --gpu-memory-utilization 0.50 \
  --chunk-size-sec 1.0 \
  --unfixed-chunk-num 2 \
  --unfixed-token-num 5
```

运行正式 80 轮：

```bash
CUDA_VISIBLE_DEVICES=1 \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
PADDLESPEECH_PYTHON=/root/.paddlespeech/downloads/tts_venv/bin/python \
.venv/bin/python -u tests/test_e2e_voice_rag.py \
  --full \
  --inputs outputs/voice_inputs_paddlespeech_20261201 \
  --asr-url http://127.0.0.1:18180
```

机器可读结果位于 `outputs/e2e_voice_rag/20261201_202920_344790/results.json`。80 个逐轮 trace 和回答 WAV 也在同一目录。逐轮中文明细见 [docs/E2E_VOICE_RAG_40_20261201.md](docs/E2E_VOICE_RAG_40_20261201.md)。
