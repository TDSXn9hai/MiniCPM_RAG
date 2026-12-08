# TF-IDF、向量检索与子问题拆分实测报告

测试日期：2026-12-02<br>
知识库：`knowledge/ecommerce_robot_vacuum.json`<br>
知识库 SHA-256：`4d1b45ba7671bdf8e2d4d1e7fea3462c2eb0c934c672e440d692a8d4e8039098`<br>
向量模型：`BAAI/bge-small-zh-v1.5`<br>
模型 revision：`7999e1d3359715c523056ef9478215996d62a620`

## 实现结果

检索现在有两个并列后端，默认仍为 TF-IDF：

```text
tfidf
embedding
```

向量后端由独立开关控制是否拆分复合问题：

```text
--retrieval-backend embedding
--split-subquestions
```

未指定 `--split-subquestions` 时，整句问题编码成一个查询向量并在索引中实现 Top-K。指定后按问号、逗号和分号拆分含多个提问信号的句子，对每个子问题分别召回，再按 `document_id` 合并和限制最终 Top-K。

默认参数：

|后端|默认最低分|说明|
|---|---:|---|
|TF-IDF|0.08|保留原有词法过滤和共享 bigram 规则|
|Embedding|0.45|BGE 余弦相似度阈值|

实现没有增加新的向量数据库或推理依赖。BGE 使用现有 Transformers 和 PyTorch 加载，执行 CLS pooling、L2 归一化，再用 NumPy 点积计算余弦相似度。

向量后端默认开启可关闭的词法兜底。高于 0.45 的命中直接保留。0.40 到 0.45
之间的邻近候选，只有在与当前问题共享至少两个中文 bigram 时才允许补入。
这样既能恢复 ASR 同音词造成的临界召回，又能避免仅因余弦分数接近而注入无关证据。

## 离线检索对比

本测试覆盖原 40 个单问题与 20 个复合问题，共 60 个题面、80 个目标条目。

|模式|目标条目命中|全部目标命中题数|平均耗时|P95 耗时|
|---|---:|---:|---:|---:|
|TF-IDF|78/80|58/60|0.95 ms|1.00 ms|
|整句向量|78/80|58/60|5.21 ms|5.85 ms|
|拆分向量|79/80|59/60|5.09 ms|7.88 ms|

拆分向量是三种模式中精确题面召回率最高的方案。

未命中情况：

- TF-IDF 在“主机重量”和“主刷价格”两个单问题上未通过词法过滤。
- 整句向量在“标准版续航与 Pro 充电时间”和“宠物避让与家庭成员数”两个复合题上只覆盖部分意图。
- 拆分向量在“价格和颜色”问题上召回价格相关候选和颜色候选时仍会受短 ASR 问题影响。

完整机器结果：

- [离线对比报告](outputs/retrieval_benchmark/20261202_comparison/report.md)
- [离线对比 JSON](outputs/retrieval_benchmark/20261202_comparison/results.json)
- [词法兜底后对比](outputs/retrieval_benchmark/20261202_lexical_rescue/report.md)

## 真实音频对比

同一组 20 个复合问题 WAV 各重复两轮。所有模式都完成了 40/40 的
`asr.final → retrieval.result → rag.injected → answer.audio` 链路。

|模式|目标条目命中|全证据轮次|文本全事实|音频全事实|端到端通过|平均检索耗时|
|---|---:|---:|---:|---:|---:|---:|
|TF-IDF|78/80|38/40|36/40|36/40|36/40|2.36 ms|
|整句向量|74/80|34/40|34/40|31/40|29/40|12.50 ms|
|拆分向量|78/80|38/40|36/40|31/40|31/40|11.94 ms|

TF-IDF 结果来自同一题目和 WAV 的上一轮正式测试。检索代码的 TF-IDF 分支本次没有改变语义，并已通过复合题真实音频冒烟回归。

拆分向量把目标条目命中从整句向量的 74/80 提升到 78/80，把全证据轮次从 34/40 提升到 38/40。这个结果验证了复合问题拆分对多目标召回的作用。

### 整句向量的典型漏召回

问题：

```text
标准版续航是多少分钟，Z8 Pro从零充满要多久？
```

整句向量召回了 Pro 的电池条目、保修条目和噪音条目，没有召回标准版与 Pro 的对比条目。MiniCPM 因此把 Pro 的 180 分钟错误回答成标准版续航。

拆分后，两个子问题分别召回：

- `ecom-z8-battery`
- `ecom-z8-compare`

模型随后正确回答“标准版 150 分钟，充满需要 4 小时”。

### 拆分后仍需处理的问题

价格与颜色题在音频转写中将 “Z8 Pro” 变成了“八”。拆分向量的第一路召回偏向活动价和指示灯，第二路召回了颜色简介，但没有稳定召回日常价格条目。最终模型只能回答颜色，并说需要查询售价。

滤网题两轮都把“晾多长时间”识别为“量多长时间”。两个证据条目都进入 Top-3，但 MiniCPM 把问题解释成清洗频率，只回答“每月清洗一次”，没有给出“晾干 24 小时”。

整句向量在“童锁 / 清扫记录”和“滤网 / 指示灯”上反而表现较好。这说明是否拆分应根据问题结构选择，拆分并非所有输入的固定最优方案。

### 非活动价问题回归

人工问题“如果不赶活动的话，Z8标准版是多少钱”经 ASR 后可能变成：

```text
如果不敢活动的话，八标准版是多少钱？
```

关闭词法兜底时，所有向量分数都低于 0.45，没有证据。仅把阈值降到 0.40 会召回：

```text
ecom-z8-promo-1212  0.4467
ecom-z8-trade-in    0.4189
ecom-z8-price       0.4053
```

其中以旧换新条目缺少足够的词法支持，会带来额外噪声。启用词法兜底后保留：

```text
ecom-z8-promo-1212  0.4467
ecom-z8-price       0.4053
```

恢复后的向量音频链路正确回答：

```text
根据资料，如果不参加活动的话，八标准版的价格是2999元。
```

相同规则对“上海住宿报销多少”和“今天天气怎么样”等无关问法没有召回。

本次 WebSocket 前端复现的事件记录和回答音频位于：

- `outputs/manual_console_repro/vector_rescue_events.json`
- `outputs/manual_console_repro/vector_rescue_answer.wav`

## 缓存和预热

文档向量缓存键包含：

- 知识库 SHA-256
- 向量模型指纹
- 模型文件和配置签名
- 标题或标题加正文的索引模式
- 文本向量化规则版本

缓存位于 `outputs/cache/retrieval_embeddings`。知识库或模型变化时会生成新缓存，旧缓存不受影响。

`RAGRetriever.prepare()` 会在 ASR/检索 worker 和流式控制台 warmup 阶段加载模型并构建索引。后续单次查询只做问题编码和矩阵点积。

向量 trace 会记录：

```text
backend
subquestion_split
subqueries
min_score
embedding_model
embedding_model_fingerprint
lexical_rescue
```

## 使用方式

TF-IDF 仍为默认：

```bash
.venv/bin/python run_rag.py \
  --query '标准版续航是多少分钟，Z8 Pro从零充满要多久？' \
  --knowledge knowledge/ecommerce_robot_vacuum.json \
  --retrieve-only --full-text
```

整句向量：

```bash
.venv/bin/python run_rag.py \
  --query '标准版续航是多少分钟，Z8 Pro从零充满要多久？' \
  --knowledge knowledge/ecommerce_robot_vacuum.json \
  --retrieve-only --full-text \
  --retrieval-backend embedding
```

向量加子问题拆分：

```bash
.venv/bin/python run_rag.py \
  --query '标准版续航是多少分钟，Z8 Pro从零充满要多久？' \
  --knowledge knowledge/ecommerce_robot_vacuum.json \
  --retrieve-only --full-text \
  --retrieval-backend embedding \
  --split-subquestions
```

Web 控制台已增加“检索后端”和“复合题拆分”控件。每轮请求可以单独选择 TF-IDF 或向量后端。最低分输入留空时使用对应后端的默认值。

## 测试验证

```text
.venv/bin/python -m pytest tests -q
80 passed
```

新增覆盖包括向量索引、缓存复用、阈值拒答、子问题拆分、多路召回、配置校验、CLI/WebSocket 字段和静态控制台控件。

完整逐轮结果：

- [TF-IDF 复合题](docs/E2E_VOICE_RAG_COMPOSITE_20.md)
- [整句向量复合题](docs/E2E_VOICE_RAG_COMPOSITE_EMBEDDING_WHOLE.md)
- [拆分向量复合题](docs/E2E_VOICE_RAG_COMPOSITE_EMBEDDING_SPLIT.md)

回答音频事实来自独立 Qwen3-ASR 转录，没有进行人工盲听。实时音频结果包含 ASR 数字误差和 MiniCPM 漏答，因此不能将检索证据指标直接等同为最终回答准确率。

对 `composite-04-shipping-warranty` 和
`composite-19-spot-firmware` 末尾缺失的定向复测见
[TAIL_TRUNCATION_ANALYSIS.md](TAIL_TRUNCATION_ANALYSIS.md)。复测确认部分失败音频的最后一帧实际缺失末尾音节，问题发生在 MiniCPM 音频 token 或 Token2Wav 声音实现阶段。
