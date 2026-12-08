# 回答音频尾部截断诊断报告

诊断日期：2026-12-02<br>
原正式运行：`outputs/e2e_voice_rag/20261202_111103_493771`<br>
定向复测运行：`outputs/e2e_voice_rag/20261202_121841_767532`<br>
检索模式：向量检索加子问题拆分

## 结论

检查结果支持“MiniCPM 生成的回答音频本身没有完整读出末尾内容”，保存和 ASR 分块没有丢失末尾数据。

原始回答 WAV 均真实存在，采样率为 24 kHz，文件有效，最后一个采样点仍有非零波形。三个失败 WAV 的时长分别为 4.28、4.24 和 6.28 秒。trace 中 `answer.audio` 事件、最后一帧 `end_of_turn=true` 和 MiniCPM 完整文本都存在。

更强的证据来自“最后一帧单独转写”。失败轮的最后一帧约 1.28 秒，文本 token 要求说“修2年。”或“0%。”，但将这一帧单独送入 Qwen3-ASR 时稳定得到“整机保修。”或“电量达到百分之。”，没有识别出末尾的“两年”或“五十”。

MiniCPM 文本流完整，最终文本 token 也包含目标事实。问题出在文本 token 对应的音频 token 或 Token2Wav 声音实现。相同文本和相同 `n_tts_tokens=25` 的去重跑可能生成包含末尾内容的音频，也可能生成缺失末尾音节的音频。

## 双工测试链路检查

测试链路确实使用 MiniCPM 的 AUDIO 双工模式。初始化位于
`official_runtime.py` 的 `OfficialDuplexRuntime._load()`：

```python
self._duplex = self._model.as_duplex(
    force_listen_count=0,
    sliding_window_mode="context",
    context_max_units=24,
)
```

问题音频按 1 秒 unit 送入模型。文件末尾不足 1 秒时补零。ASR 和检索尚未完成时，运行时继续送入 1 秒合成静音，并通过 `wait_unit_s` 控制补充节奏。

证据注入使用 1 秒静音加 `text_list`，并保持强制监听。随后每次生成回答前都会再次执行：

```python
self._prefill(audio_waveform=silence)
result = self._generate()
```

也就是说，测试链路在生成期间持续提供了上游 AUDIO unit。回答阶段并没有出现只调用生成、却不提供 1 秒音频块的情况。

当前循环在模型返回 `end_of_turn=true` 后停止：

```python
if result["end_of_turn"]:
    break
```

为了验证这个停止条件是否漏掉后续音频，我把 `end_of_turn=true` 后的循环改为继续送入 4 个额外静音 unit。模型返回：

```text
unit 4  is_listen=True  text=""  end_of_turn=False
unit 5  is_listen=True  text=""  end_of_turn=False
unit 6  is_listen=True  text=""  end_of_turn=False
unit 7  is_listen=True  text=""  end_of_turn=False
```

额外静音没有生成任何补充语音。模型自己已经结束回答并回到监听状态，继续输入无法补回尾音。

## 分块参数检查

`OfficialDuplexRuntime._generate()` 固定使用：

```python
max_new_speak_tokens_per_chunk=20
```

为排除 20 token 上限切掉尾音，我对同一问题分别测试了 16、20、24 和 32 token。

各配置的最后一帧文本 token 都是“修2年。”，`n_tts_tokens` 都是 25，音频样本长度也都是 30720。Qwen3-ASR 仍有部分结果缺少“两年”：

```text
16 token -> 整机保修，亮眼
20 token -> 整机保修量
24 token -> 整机保修两
32 token -> 整机保修两年
```

单独对 32 token 再跑 5 次，只有 2 次完整，另外 3 次仍然缺少“两年”。固定 20 token 不是根本原因。

## 随机来源

文本 token 使用 `decode_mode="greedy"`，因此回答文本稳定。

音频 token 由 TTS `generate_chunk()` 使用 `torch.multinomial()` 采样。MiniCPM duplex 默认
`tts_temperature=0.8`。同一最终文本和相同音频 token 数会产生不同音频 token 序列，随后 Token2Wav 得到不同的声学结果。

把 `tts_temperature` 降到 0.1 后，复测仍有 3/5 次缺少“两年”。这进一步说明截断同时涉及 TTS 音频 token 采样与流式 Token2Wav 解码，不能简单归因于输入静音或测试循环。

## 是否由测试链路导致

现有证据不支持“测试链路没有持续送 1 秒 AUDIO unit 导致截断”这一解释。

测试链路的实际行为符合官方 duplex API：

- 问题音频按 1 秒 unit 输入
- 等待检索期间补 1 秒静音
- 检索证据通过静音 AUDIO 加文本注入
- 每个回答 unit 前都继续送入 1 秒静音
- 最终 unit 的文本、`end_of_turn` 和音频都存在
- 额外静音不会产生被遗漏的尾音

异常发生在 MiniCPM 返回最后一个 unit 时的音频 token 或 Token2Wav 波形。测试脚本负责接收和保存这些音频，现有调用方式符合模型公开接口。

## 原始失败文件

|逻辑文件|时长|MiniCPM 文本|原始回答 ASR|
|---|---:|---|---|
|`q3_r1.wav`|4.28 秒|官方旗舰店付款后48小时内发货，整机保修2年。|官方旗舰店付款后四十八小时内发货，整机保修。|
|`q3_r2.wav`|4.24 秒|官方旗舰店付款后48小时内发货，整机保修2年。|官方旗舰店付款后四十八小时内发货，整机保修。|
|`q18_r2.wav`|6.28 秒|局部清洁区域的边长是1.6米，升级固件最低需要剩余电量达到50%。|局部清洁区域的边长是1.6米，升级固线最低需要剩余电量达到百分之。|

原始 WAV 的末尾 100 ms 仍有明显能量。例如 `q3_r1` 尾段峰值为 0.3978，`q18_r2` 尾段峰值为 0.3897。文件没有表现为零字节、末尾全静音或只写入部分音频帧。

## 最后一帧转写

定向复测保存了每个 TTS 流式 unit。最后一帧大约都是 1.28 秒。

|样本|MiniCPM 最后一帧文本|最后一帧独立 ASR|
|---|---|---|
|`composite-04-shipping-warranty / r1`|修2年。|整机保修。|
|`composite-04-shipping-warranty / r2`|修2年。|整机保修两年。|
|`composite-04-shipping-warranty / r3`|修2年。|整机保修两年。|
|`composite-04-shipping-warranty / r4`|修2年。|整机保修两年。|
|`composite-04-shipping-warranty / r5`|修2年。|发货，整机保修。|
|`composite-19-spot-firmware / r1`|0%。|量达到百分之五十。|
|`composite-19-spot-firmware / r2`|0%。|量达到百分之五十。|
|`composite-19-spot-firmware / r3`|0%。|达到百分之五十。|
|`composite-19-spot-firmware / r4`|0%。|量达到百分之五十。|
|`composite-19-spot-firmware / r5`|0%。|达到百分之五十。|

“保修2年”最后一帧的文本始终是“修2年。”，音频帧长度和 TTS token 数也一致，但独立 ASR 只有部分运行能够听到“两年”。这说明不是 Qwen 流式 ASR 在 `/api/finish` 阶段丢了固定尾部。

## 复测结果

使用相同问题音频、同一 MiniCPM 和同一向量拆分检索，各重跑 5 次。

|问题|证据命中|文本完整|音频完整|音频失败|
|---|---:|---:|---:|---:|
|`composite-04-shipping-warranty`|5/5|5/5|3/5|r1、r5|
|`composite-19-spot-firmware`|5/5|5/5|5/5|无|

`composite-04-shipping-warranty` 的末尾缺失是间歇性的。`composite-19-spot-firmware` 原始失败在本次 5 次复测中没有重现，但原始失败 WAV 用不同 ASR chunk 大小重复转录都缺少“五十”，因此原始失败不是某一次 Qwen 流式 chunk 边界造成的。

## 双 ASR 交叉检查

Qwen3-ASR 使用 0.5、1.0、2.0 和 3.0 秒四种 chunk 大小转写原始失败文件，输出完全一致。

本地 Whisper-small 对原始失败文件的转写也没有得到完整事实：

```text
q3_r1  -> 整机保修啊
q3_r2  -> 整机保训料拟
q18_r2 -> 剩余电量达到百分之二
```

Whisper-small 的中文准确率低于 Qwen3-ASR，但其末尾内容判断与 Qwen3-ASR 一致，因此可以排除“单一 ASR 模型偶发漏最后一个 token”的解释。

## 可查看音频

为方便人工确认，相关文件已复制到：

```text
outputs/tail_truncation_analysis
```

重点文件：

- `shipping_warranty_original_r1_truncated.wav`
- `shipping_warranty_original_r2_truncated.wav`
- `spot_firmware_original_r2_truncated.wav`
- `shipping_warranty_rerun_r1_truncated.wav`
- `shipping_warranty_rerun_r2_complete.wav`
- `shipping_warranty_rerun_r5_truncated.wav`
- `spot_firmware_rerun_r1_complete.wav`
- `shipping_warranty_rerun_r1_final_unit.wav`
- `shipping_warranty_rerun_r2_final_unit.wav`
- `spot_firmware_rerun_r1_final_unit.wav`
- `shipping_warranty_question.wav`
- `spot_firmware_question.wav`

这些文件包含原始问题、完整回答，以及失败和成功样本的最后一帧，可直接对比末尾发音。

## 测试脚本增强

真实音频脚本新增定向诊断参数：

```bash
CUDA_VISIBLE_DEVICES=1 \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
.venv/bin/python -u tests/test_e2e_voice_rag.py \
  --full \
  --questions tests/questions/ecommerce_robot_vacuum_composite_20.json \
  --inputs outputs/voice_inputs_composite_20261202 \
  --retrieval-backend embedding \
  --split-subquestions \
  --question-id composite-04-shipping-warranty \
  --question-id composite-19-spot-firmware \
  --repeats 5 \
  --save-units
```

`--question-id` 可按题目 ID 定向重跑。`--repeats` 可覆盖正式双轮次数。`--save-units` 会保存每个流式回答 unit，便于定位最后音频帧。

## 后续建议

测试评分应增加“回答音频尾部完整性”检查，不能只检查事件顺序和非空 WAV。

可增加三层检测：

1. 保存每个回答 unit，检查最后 unit 是否包含预期末尾音素或数字。
2. 对完整回答和最后 unit 分别执行两个独立 ASR。
3. 当文本事实完整但音频事实缺失时，标记为 `audio_generation_incomplete`，不要误标成 ASR 截断。

修复方向应放在 MiniCPM 音频 token 生成或 Token2Wav 解码阶段。增加文件尾部静音只能扩大文件长度，无法补回没有生成的音节。
