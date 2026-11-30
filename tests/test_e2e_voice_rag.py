"""Real audio-only ecommerce QA benchmark (not a fast pytest unit test).

Start the loopback Qwen service as in start_console.sh, then run:
    .venv/bin/python tests/test_e2e_voice_rag.py --smoke
    .venv/bin/python tests/test_e2e_voice_rag.py --full

By default synthesize the selected questions offline using /tmp/tts_venv.
To replay the same suite use --inputs DIR containing its numbered q*.wav files.
Outputs, including question provenance in each trace, go under outputs/.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Question, expected citation suffix, reference answer, spoken-number variants.
CASES = [
    ("充满电要多长时间？", "battery", "约4小时", r"(4|四)个?(小时|钟头)"),
    ("整机保修多久？", "warranty", "2年", r"(两|二|2)年"),
    ("双十二下单后多久发货？", "shipping", "72小时内", r"(72|七十二)个?小时|(3|三)天"),
    ("尘袋容量是多少升？", "station-dust", "3升", r"(3|三)升"),
    ("定时清扫最多可以预约几个任务？", "schedule", "10个", r"(10|十)个"),
    ("拖布转速每分钟多少转？", "mopping", "每分钟200转", r"(200|两百|二百)转"),
    ("最多能保存几张楼层地图？", "navigation", "4张", r"(4|四)(张|层|个|幅)"),
    ("价格保护的保价期限是多少天？", "price-protection", "30天", r"(30|三十)天"),
    ("语音助手的唤醒词是什么？", "voice", "小舟小舟", r"小[舟周州]小[舟周州]"),
    ("安静档的运行噪音是多少分贝？", "noise", "约52分贝", r"(52|五十二)分贝"),
    ("机身能选哪两种颜色？", "overview", "月岩白和深空灰", r"(?=.*月[岩颜]白)(?=.*深空灰)"),
    ("不赶活动，标准版日常售价多少钱？", "price", "2999元", r"(2999|[两二]千九百九十九)(元|块)"),
    ("双十二标准版领完店铺券，到手价是多少？", "promo-1212", "2599元", r"(2599|[两二]千五百九十九)(元|块)"),
    ("拿旧扫地机器人以旧换新，最多能抵多少钱？", "trade-in", "500元", r"(500|五百)(元|块)"),
    ("强力档的吸力具体是多少帕？", "suction", "6000帕", r"(6000|六千)帕"),
    ("防缠绕主刷有多少厘米宽？", "brush", "18厘米", r"(18|十八)(厘米|公分)"),
    ("遇上地毯的时候，拖布能自动抬高多少毫米？", "carpet", "10毫米", r"(10|十)毫米|(1|一)(厘米|公分)"),
    ("不算基站，只称主机有多重？", "size", "4.2公斤", r"(4[.]2|四点二)(公斤|千克)"),
    ("摆放基站，正前方至少留多少空间？", "station-placement", "1.5米", r"(1[.]5|一点五)米|一米(半|五)|150厘米"),
    ("洗完拖布，默认烘干时长是几个小时？", "station-water", "3小时", r"(3|三)个?小时"),
    ("自动添加清洁液的仓能装多少毫升？", "detergent", "400毫升", r"(400|四百)毫升"),
    ("上下水版的进水角阀要在基站多远以内？", "plumbing", "1.5米以内", r"(1[.]5|一点五)米|一米(半|五)"),
    ("摄像头避障能认出多少类障碍物？", "obstacle", "63类", r"(63|六十三)(种|类)"),
    ("机身底部有几个防跌落传感器？", "threshold", "6个", r"(6|六)个"),
    ("宠物模式下，机器会离宠物粪便多远？", "pet", "15厘米", r"(15|十五)(厘米|公分)"),
    ("一台机器最多可以共享给几个家庭成员？", "app-wifi", "5个", r"(5|五)(人|个|名|位)"),
    ("收到货还没拆箱，整箱包装重多少公斤？", "package", "18公斤", r"(18|十八)(公斤|千克)"),
    ("单买一个主刷配件要多少钱？", "consumables", "69元", r"(69|六十九)(元|块)"),
    ("用清水洗过的滤网，装回前要晾干多久？", "maintenance", "24小时", r"(24|二十四)个?小时|一(整)?天"),
    ("机身指示灯红色闪烁是什么意思？", "indicator", "故障", r"故障|异常"),
    ("主机额定功率多少瓦？", "power", "65瓦", r"(65|六十五)瓦"),
    ("和专业版相比，标准版的续航是多少分钟？", "compare", "150分钟", r"(150|一百五十)分钟|两个半小时"),
    ("无理由退货的运费险，最多能抵扣多少钱？", "return", "25元", r"(25|二十五)(元|块)"),
    ("公司要增值税专用发票，收货确认后几个工作日内寄出？", "invoice", "7个工作日", r"(7|七)个?工作日"),
    ("线下售后服务网点覆盖多少个城市？", "service", "320个城市", r"(320|三百二十)个?城市"),
    ("孩子爱乱按，开启童锁要长按几秒？", "child-lock", "5秒", r"(5|五)秒"),
    ("我想翻以前的清扫记录，最多能查多少条？", "history", "60条", r"(60|六十)条"),
    ("启动局部清洁时，那个正方形区域的边长是多少？", "spot", "1.6米", r"(1[.]6|一点六)米|一米六"),
    ("在基站上升级固件，最低要有百分之多少电量？", "firmware", "50%", r"50%|百分之(50|五十)|一半"),
    ("在手机上点寻找机器人，它会连续响铃几次？", "locate", "3次", r"(3|三)(次|声|下)"),
]


def synthesize(out, cases):
    # Chinese-only offline synthesis: do not fetch optional English NLTK data.
    code = """
import sys, json, nltk
nltk.download = lambda *a, **k: False
from paddlespeech.cli.tts import TTSExecutor
tts = TTSExecutor()
for question, path in json.loads(sys.argv[1]):
    tts(text=question, output=path, lang='zh', device='cpu')
"""
    items = [(CASES[i][0], str(out / f"q{i}.wav")) for i in cases]
    subprocess.run(["/tmp/tts_venv/bin/python", "-c", code,
                    json.dumps(items, ensure_ascii=False)], check=True, timeout=240 + 15 * len(items))
    for _, path in items:
        if not Path(path).is_file():
            raise RuntimeError(f"TTS did not produce {path}")


def run_one(pipeline, asr, path, out, i, repeat):
    import librosa
    import numpy as np
    import soundfile as sf

    q, suffix, gold, pattern = CASES[i]
    stem = f"q{i}_r{repeat}"
    audio, _ = librosa.load(path, sr=16000, mono=True)
    if not np.any(audio):
        raise ValueError(f"Silent question: {path}")
    pipeline.runtime.reset_session()
    events, waves = [], []

    def chunk(c):
        if c["audio"] is not None and c["audio"].size:
            events.append("answer.audio")
            waves.append(c["audio"].copy())

    # Each utterance needs a fresh Qwen HTTP streaming session.
    asr.state = None
    turn = pipeline.answer(audio, source=str(path), on_chunk=chunk,
                           on_event=lambda name, **_: events.append(name))
    turn["sequence"] = events
    (out / f"{stem}.json").write_text(json.dumps(turn, ensure_ascii=False, indent=2))
    ids = [c["document_id"] for c in turn["citations"]]
    sequence = ["asr.final", "retrieval.result", "rag.injected", "answer.audio"]
    chain = all(x in events for x in sequence) and (
        [events.index(x) for x in sequence] == sorted(events.index(x) for x in sequence))
    spoken = ""
    if waves:
        answer = out / f"{stem}.wav"
        sf.write(answer, np.concatenate(waves), 24000)
        asr.state = None
        spoken, _ = asr.transcribe(librosa.load(answer, sr=16000, mono=True)[0])
    hit = "ecom-z8-" + suffix in ids
    match = bool(re.search(pattern, re.sub(r"\s+", "", spoken)))
    return dict(question=q, repeat=repeat, gold=gold, query=turn["query"], ids=ids,
                hit=hit, chain=chain, raw=turn["text"], spoken=spoken, match=match,
                passed=hit and chain and turn["status"] == "answered" and match,
                trace=f"{stem}.json", wav=f"{stem}.wav" if waves else None)


def report(out, rows):
    (out / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    lines = ["# 电商语音 RAG 实测", "",
             f"已执行 {len(rows)} 轮；正确条目进入证据 {sum(r.get('hit', False) for r in rows)} 轮，"
             f"注入后出声 {sum(r.get('chain', False) for r in rows)} 轮，"
             f"端到端规则通过 {sum(r.get('passed', False) for r in rows)} 轮。", "",
             "每次重置会话；同题复用同一 WAV。仅问题音频交给管线。"
             "规则要求目标来源、事件顺序、自然结束及回答音频的 Qwen 转录匹配预设事实。"
             "规则命中不排除额外错误信息。", "",
             "|问题 / 轮次|问题 ASR|目标事实|回答 ASR|注入后出声|规则|",
             "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"|{r['question']} / {r['repeat']}|{r.get('query','—')}|"
                     f"{r.get('gold','—')}|{r.get('spoken') or r.get('error','—')}|"
                     f"{'是' if r.get('chain') else '否'}|{'通过' if r.get('passed') else '未通过'}|")
    (out / "report.md").write_text("\n".join(lines) + "\n")


def main():
    from async_audio_rag import (ASRRetrievalWorker, AsyncAudioRAGPipeline,
                                 Qwen3ASRHTTPBackend, Qwen3ASRStreaming)
    from rag_pipeline import RAGRetriever, RetrievalConfig
    from official_runtime import OfficialDuplexRuntime
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--full", action="store_true")
    parser.add_argument("--inputs", type=Path, help="已有本套全部问题的编号 WAV 目录")
    parser.add_argument("--asr-url", default="http://127.0.0.1:18180")
    args = parser.parse_args()
    torch.set_num_threads(4)
    cases = range(1 if args.smoke else len(CASES))
    kb = ROOT / "knowledge/ecommerce_robot_vacuum.json"
    doc_ids = [d["id"] for d in json.loads(kb.read_text())["documents"]]
    target_ids = ["ecom-z8-" + c[1] for c in CASES]
    if sorted(doc_ids) != sorted(target_ids) or len(set(doc_ids)) != len(doc_ids):
        raise ValueError("Benchmark requires exactly one case per unique knowledge entry")
    out = ROOT / "outputs/e2e_voice_rag" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print(f"输出: {out}", flush=True)
    inputs = args.inputs.resolve() if args.inputs else out
    if not args.inputs:
        synthesize(inputs, cases)
    asr = Qwen3ASRStreaming(Qwen3ASRHTTPBackend(args.asr_url))
    worker = ASRRetrievalWorker(asr, RAGRetriever(kb, RetrievalConfig(title_only=False)))
    runtime = OfficialDuplexRuntime(model_path=ROOT / "model",
                                    ref_audio_path=ROOT / "assets/ref_audio.wav")
    pipeline = AsyncAudioRAGPipeline(worker, runtime)
    rows = []
    try:
        pipeline.warmup()
        for repeat in range(1, 2 if args.smoke else 3):
            for i in cases:
                try:
                    row = run_one(pipeline, asr, inputs / f"q{i}.wav", out, i, repeat)
                except Exception as exc:
                    row = dict(question=CASES[i][0], repeat=repeat, error=repr(exc))
                rows.append(row)
                report(out, rows)
                print(json.dumps(row, ensure_ascii=False), flush=True)
    finally:
        worker.close()
        runtime.close()
    return 0 if all(r.get("passed") for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
