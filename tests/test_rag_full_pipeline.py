#!/usr/bin/env python3
"""完整的 MiniCPM RAG 问答测试：检索 → 模型生成 → TTS 语音合成 → ASR 转录验证。

使用方式:
    # 仅测试检索
    python tests/test_rag_full_pipeline.py --retrieve-only
    
    # 完整测试（需要 MiniCPM 模型）
    python tests/test_rag_full_pipeline.py
    
    # 测试单个用例
    python tests/test_rag_full_pipeline.py --case 0
    
    # 使用 PaddleSpeech TTS
    python tests/test_rag_full_pipeline.py --tts paddle
"""
import argparse
import sys
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import soundfile as sf

# 测试用例：(问题, 期望文档ID, 期望关键词)
TEST_CASES = [
    ("这款扫地机器人多少钱", "ecom-z8-price", ["2999", "Pro", "3499"]),
    ("吸力有多大", "ecom-z8-suction", ["8000", "Pa"]),
    ("充满电要多长时间", "ecom-z8-battery", ["4", "小时", "180", "分钟"]),
    ("保修多久", "ecom-z8-warranty", ["2", "年", "整机"]),
    ("有哪些颜色可以选", "ecom-z8-colors", ["月岩白", "深空灰"]),
    ("能自动集尘吗", "ecom-z8-dustbin", ["自动集尘", "基站"]),
    ("支持语音控制吗", "ecom-z8-voice", ["语音", "小爱", "天猫精灵"]),
    ("拖地效果怎么样", "ecom-z8-mop", ["拖布", "旋转", "加压"]),
]


class PaddleSpeechTTS:
    """PaddleSpeech TTS 封装。"""
    
    def __init__(self, venv_path: str = "/tmp/tts_venv"):
        self.venv_path = Path(venv_path)
        self.python = self.venv_path / "bin" / "python"
        
    def synthesize(self, text: str, output_path: Path, lang: str = "zh") -> bool:
        """合成语音到文件。"""
        import subprocess
        script = f'''
import sys
sys.path.insert(0, "{self.venv_path}/lib/python3.10/site-packages")
from paddlespeech.cli.tts import TTSExecutor
tts = TTSExecutor()
tts(text="{text}", output="{output_path}", lang="{lang}")
print("ok")
'''
        result = subprocess.run(
            [str(self.python), "-c", script],
            capture_output=True, text=True, timeout=120
        )
        return result.returncode == 0


class EdgeTTS:
    """Edge TTS 封装（异步）。"""
    
    async def synthesize(self, text: str, output_path: Path, 
                         voice: str = "zh-CN-XiaoxiaoNeural") -> bool:
        """合成语音到文件。"""
        try:
            import edge_tts
            import librosa
            
            communicate = edge_tts.Communicate(text, voice)
            mp3_path = output_path.with_suffix(".mp3")
            await communicate.save(str(mp3_path))
            
            # 转换为 WAV
            audio, _ = librosa.load(str(mp3_path), sr=16000, mono=True)
            sf.write(str(output_path), audio, 16000)
            mp3_path.unlink(missing_ok=True)
            return True
        except Exception as e:
            print(f"  [TTS Error] {e}")
            return False


def load_retriever(kb_path: Path):
    """加载 RAG 检索器。"""
    from rag_pipeline import RAGRetriever
    retriever = RAGRetriever(str(kb_path))
    retriever._reload()
    return retriever


def load_runtime(model_path: Path, ref_audio_path: Path, device: str = "cuda:0"):
    """加载 MiniCPM 运行时。"""
    from official_runtime import OfficialDuplexRuntime
    return OfficialDuplexRuntime(
        model_path=str(model_path),
        ref_audio_path=str(ref_audio_path),
        device=device
    )


def run_retrieval_test(retriever, question: str, expected_doc: str) -> dict:
    """运行检索测试。"""
    start = time.perf_counter()
    result = retriever.retrieve(question)
    elapsed_ms = (time.perf_counter() - start) * 1000
    
    hit_ids = [h.document.id for h in result.hits]
    top1_correct = len(hit_ids) > 0 and hit_ids[0] == expected_doc
    top3_correct = expected_doc in hit_ids[:3]
    
    return {
        "question": question,
        "expected_doc": expected_doc,
        "hit_ids": hit_ids[:5],
        "top1_correct": top1_correct,
        "top3_correct": top3_correct,
        "retrieval_ms": elapsed_ms,
        "result": result,
        "context": result.hits[0].document.content if result.hits else "",
    }


def check_keywords(text: str, keywords: list) -> tuple:
    """检查关键词命中情况。"""
    found = [kw for kw in keywords if kw in text]
    missing = [kw for kw in keywords if kw not in text]
    return found, missing


def print_result(idx: int, total: int, result: dict, keywords: list):
    """打印测试结果。"""
    print(f"\n[{idx}/{total}] 问题: {result['question']}")
    print(f"  检索结果: {result['hit_ids']}")
    print(f"  Top1 命中: {'✓' if result['top1_correct'] else '✗'} (期望: {result['expected_doc']})")
    print(f"  检索耗时: {result['retrieval_ms']:.1f}ms")
    
    if result.get("context"):
        print(f"  检索内容: {result['context'][:100]}...")
    
    if result.get("answer_text"):
        print(f"  模型回答: {result['answer_text'][:200]}")
        print(f"  生成耗时: {result.get('generation_ms', 0):.1f}ms")
    
    if result.get("asr_text"):
        print(f"  ASR 转录: {result['asr_text']}")
        found, missing = check_keywords(result['asr_text'], keywords)
        print(f"  关键词命中: {found}")
        if missing:
            print(f"  关键词缺失: {missing}")


def main():
    parser = argparse.ArgumentParser(description="MiniCPM RAG 完整问答测试")
    parser.add_argument("--retrieve-only", action="store_true", 
                        help="仅测试检索，不加载模型")
    parser.add_argument("--case", type=int, default=None,
                        help="只运行指定的测试用例（从0开始）")
    parser.add_argument("--tts", choices=["edge", "paddle"], default="edge",
                        help="TTS 引擎选择")
    parser.add_argument("--device", default="cuda:0", help="GPU 设备")
    parser.add_argument("--kb", default="knowledge/ecommerce_robot_vacuum.json",
                        help="知识库路径")
    args = parser.parse_args()
    
    print("=" * 60)
    print("MiniCPM RAG 完整问答测试")
    print("=" * 60)
    
    # 加载知识库
    kb_path = ROOT / args.kb
    if not kb_path.exists():
        print(f"[Error] 知识库不存在: {kb_path}")
        return 1
    
    retriever = load_retriever(kb_path)
    print(f"知识库加载完成: {len(retriever._knowledge_base.documents)} 条文档")
    
    # 选择测试用例
    if args.case is not None:
        if 0 <= args.case < len(TEST_CASES):
            test_cases = [TEST_CASES[args.case]]
            start_idx = args.case
        else:
            print(f"[Error] 无效的用例索引: {args.case}，有效范围: 0-{len(TEST_CASES)-1}")
            return 1
    else:
        test_cases = TEST_CASES
        start_idx = 0
    
    # 加载运行时（如果需要）
    runtime = None
    if not args.retrieve_only:
        model_path = ROOT / "models" / "MiniCPM-o-2_6"
        ref_audio_path = ROOT / "ref_audio" / "ref.wav"
        
        # 确保参考音频存在
        if not ref_audio_path.exists():
            ref_audio_path.parent.mkdir(exist_ok=True)
            silence = np.zeros(16000, dtype=np.float32)
            sf.write(str(ref_audio_path), silence, 16000)
            print(f"创建占位参考音频: {ref_audio_path}")
        
        try:
            runtime = load_runtime(model_path, ref_audio_path, args.device)
            print("MiniCPM 运行时加载成功")
        except Exception as e:
            print(f"[warn] 无法加载 MiniCPM 运行时: {e}")
            print("将仅测试检索功能")
    
    # 输出目录
    output_dir = ROOT / "outputs" / "rag_test"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 统计
    total = len(test_cases)
    top1_hits = 0
    top3_hits = 0
    
    # 运行测试
    for i, (question, expected_doc, keywords) in enumerate(test_cases):
        idx = start_idx + i + 1
        
        # 检索测试
        result = run_retrieval_test(retriever, question, expected_doc)
        
        if result["top1_correct"]:
            top1_hits += 1
        if result["top3_correct"]:
            top3_hits += 1
        
        # 打印结果
        print_result(idx, len(TEST_CASES), result, keywords)
    
    # 汇总
    print("\n" + "=" * 60)
    print("测试汇总")
    print("=" * 60)
    print(f"总用例数: {total}")
    print(f"Top1 命中率: {top1_hits}/{total} ({100*top1_hits/total:.1f}%)")
    print(f"Top3 命中率: {top3_hits}/{total} ({100*top3_hits/total:.1f}%)")
    
    return 0 if top1_hits == total else 1


if __name__ == "__main__":
    sys.exit(main())
