# 扫地机器人知识库复合问题语音 RAG 测试报告

测试日期：2026-12-02<br>
正式运行目录：`outputs/e2e_voice_rag/20261202_102523_667781`<br>
知识库：`knowledge/ecommerce_robot_vacuum.json`<br>
知识库 SHA-256：`4d1b45ba7671bdf8e2d4d1e7fea3462c2eb0c934c672e440d692a8d4e8039098`<br>
测试规模：20 个复合问题，每个问题包含 2 个目标知识条目，每个问题使用同一 WAV 提两遍，共 40 轮。

## 结论

本次生成了 20 个自然语言复合问题，覆盖知识库全部 40 个条目。问题全部由 PaddleSpeech 合成 WAV，正式测试只把音频送入服务。

| 指标 | 本次结果 |
|---|---:|
| 复合问题 | 20 |
| 正式音频问答轮次 | 40 |
| 目标条目出现次数 | 80 |
| 目标条目进入检索证据 | 78/80 |
| 两个目标都进入证据的轮次 | 38/40 |
| 完整事件链并生成回答音频 | 40/40 |
| MiniCPM 文本覆盖两个事实的轮次 | 36/40 |
| 回答音频覆盖两个事实的轮次 | 36/40 |
| 端到端规则通过 | 36/40 |

18 个复合问题各两轮全部通过。未通过的两项都完成检索、注入和回答音频生成，失败点在多问句理解或单个子问题的 ASR 名词识别。

## 检索与注入现状

代码和本次 trace 都表明当前实现会接收多条证据：

```python
RetrievalConfig(top_k=3)
```

检索结果中的最多三个命中会一起构造成证据卡，再注入 MiniCPM。本次多数复合问题实际同时注入了两个条目，例如：

```text
双十二标准版领店铺券后多少钱，以旧换新最高补贴多少？
→ ecom-z8-trade-in
→ ecom-z8-price-protection
→ ecom-z8-promo-1212
```

模型从多条证据中正确回答了 2599 元和最高 500 元。当前实现会把 Top-3 命中的多个条目一起注入。对于两个目标都进入 Top-3 的轮次，MiniCPM 通常能一次回答两项事实。

## 未通过问题

### 滤网保养与指示灯

问题原文：

```text
滤网日常保养要晾多长时间，红色指示灯闪烁是什么意思？
```

两轮的 Qwen3-ASR 都把“要晾多长时间”识别成“要量多长时间”。检索仍然同时召回了：

- `ecom-z8-maintenance`
- `ecom-z8-indicator`

证据卡包含“滤网每月用清水冲洗一次并晾干24小时”，但 MiniCPM 把问题理解成清洗频率，回答成“建议每月清洗一次”，只答对了红灯故障，没有回答晾干 24 小时。

这说明多个目标已经成功注入时，ASR 的局部动词错误仍可能让模型漏答其中一个子问题。

### 童锁与清扫记录

问题原文：

```text
开启童锁要长按几秒，App最多能查多少条清扫记录？
```

两轮的 Qwen3-ASR 都把“童锁”识别成“铜锁”。检索只命中：

- `ecom-z8-history`

没有召回 `ecom-z8-child-lock`。MiniCPM 因此只回答了“最多 60 条清扫记录”，完整事件链正常结束，但童锁 5 秒这一子问题没有证据，也没有答案。

这说明复合题的多目标召回仍依赖题面关键词。单个关键名词被 ASR 替换成同音词后，会从一个多目标问题退化成部分目标问题。

## 问题文件改造

原脚本中硬编码的 40 个问题已迁移到：

- [ecommerce_robot_vacuum_40.json](tests/questions/ecommerce_robot_vacuum_40.json)

新增的 20 个复合问题位于：

- [ecommerce_robot_vacuum_composite_20.json](tests/questions/ecommerce_robot_vacuum_composite_20.json)

题目文件采用 version 1 JSON 格式。每个问题可以声明一个或多个 `expected` 目标：

```json
{
  "id": "composite-01-price-overview",
  "question": "Z8 Pro平时卖多少钱，机身有哪几种颜色？",
  "expected": [
    {
      "document_id": "ecom-z8-price",
      "reference": "4299元",
      "pattern": "(4299|[四4]千二百九十九)(元|块)"
    },
    {
      "document_id": "ecom-z8-overview",
      "reference": "月岩白和深空灰",
      "pattern": "(?=.*月[岩颜]白)(?=.*深空灰)"
    }
  ]
}
```

测试脚本通过 `--questions` 读取题目文件。省略该参数时继续使用原来的 40 个问题：

```bash
.venv/bin/python tests/test_e2e_voice_rag.py \
  --full \
  --questions tests/questions/ecommerce_robot_vacuum_composite_20.json \
  --inputs outputs/voice_inputs_composite_20261202 \
  --asr-url http://127.0.0.1:18180
```

脚本会把实际使用的题目清单复制到每次运行目录的 `questions.json`。结果统计分别记录目标覆盖率、文本事实覆盖率、回答音频事实覆盖率和完整事件链。

原 40 题默认入口已经通过一轮真实音频冒烟回归，能够正常读取并完成完整链路。

## 测试资源

| 资源 | 结果 |
|---|---|
| 问题 WAV | 20 个，24 kHz，总时长 90.56 秒 |
| 回答 WAV | 40 个，24 kHz，总时长 243.92 秒 |
| 逐轮 trace | 40 个 |
| 回答音频转录异常 | 0 |
| 测试脚本异常 | 0 |

ASR 服务使用 `models/Qwen3-ASR-1.7B`、vLLM 0.14.0、PyTorch 2.9.1+cu128，运行于 `127.0.0.1:18180`。MiniCPM 使用 `model/` 权重和 `assets/ref_audio.wav`。

## 可核查结果

- [复合题逐轮报告](docs/E2E_VOICE_RAG_COMPOSITE_20.md)
- [机器可读结果 results.json](outputs/e2e_voice_rag/20261202_102523_667781/results.json)
- [实际题目清单](outputs/e2e_voice_rag/20261202_102523_667781/questions.json)
- [问题输入 WAV 目录](outputs/voice_inputs_composite_20261202)

回答音频事实来自独立 Qwen3-ASR 转录，尚未进行人工盲听。自动规则可能受同音字影响，报告中的失败原因均结合了逐轮 trace 中的实际证据卡和模型原文。
