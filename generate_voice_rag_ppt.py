from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.shapes import MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "report" / "1203-REAL_VOICE_RAG_MATRIX_REPORT.pptx"

W, H = 13.333, 7.5
NAVY = RGBColor(15, 31, 54)
BLUE = RGBColor(37, 104, 184)
CYAN = RGBColor(36, 166, 180)
GREEN = RGBColor(37, 145, 104)
ORANGE = RGBColor(226, 133, 42)
RED = RGBColor(201, 76, 75)
INK = RGBColor(32, 43, 56)
MUTED = RGBColor(95, 110, 126)
PALE = RGBColor(239, 244, 248)
WHITE = RGBColor(255, 255, 255)


def add_text(slide, text, x, y, w, h, size=18, color=INK, bold=False,
             align=PP_ALIGN.LEFT, font="Microsoft YaHei", valign=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.vertical_anchor = valign
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return box


def rect(slide, x, y, w, h, fill, line=None, radius=False):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = line or fill
    return shape


def line(slide, x1, y1, x2, y2, color=MUTED, width=1.5):
    shape = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)
    )
    shape.line.color.rgb = color
    shape.line.width = Pt(width)
    return shape


def title(slide, kicker, headline, number):
    add_text(slide, kicker.upper(), 0.65, 0.35, 3.2, 0.25, 10, CYAN, True)
    add_text(slide, headline, 0.65, 0.68, 11.4, 0.55, 27, NAVY, True)
    add_text(slide, f"{number:02d}", 12.1, 0.42, 0.55, 0.35, 13, MUTED, True, PP_ALIGN.RIGHT)
    line(slide, 0.65, 1.38, 12.68, 1.38, RGBColor(205, 216, 226), 1)


def footer(slide, text="基于真实语音端到端矩阵报告"):
    line(slide, 0.65, 7.12, 12.68, 7.12, RGBColor(215, 223, 230), 0.8)
    add_text(slide, text, 0.68, 7.18, 5.0, 0.18, 8, MUTED)


def metric_card(slide, x, y, w, label, value, detail, color=BLUE):
    rect(slide, x, y, w, 1.22, WHITE, RGBColor(218, 226, 234), True)
    rect(slide, x, y, 0.08, 1.22, color, color)
    add_text(slide, label, x + 0.23, y + 0.16, w - 0.35, 0.2, 10, MUTED, True)
    add_text(slide, value, x + 0.23, y + 0.42, w - 0.35, 0.42, 25, color, True)
    add_text(slide, detail, x + 0.23, y + 0.91, w - 0.35, 0.18, 9, MUTED)


def bar(slide, x, y, label, old, atomic, max_value=60):
    add_text(slide, label, x, y, 1.62, 0.27, 11, INK, True)
    base_x = x + 1.72
    bar_w = 3.35
    rect(slide, base_x, y + 0.03, bar_w, 0.16, PALE)
    rect(slide, base_x, y + 0.03, bar_w * old / max_value, 0.16, RGBColor(146, 164, 181))
    add_text(slide, f"{old}", base_x + bar_w + 0.08, y - 0.01, 0.35, 0.25, 11, MUTED, True)
    rect(slide, base_x, y + 0.31, bar_w, 0.16, PALE)
    rect(slide, base_x, y + 0.31, bar_w * atomic / max_value, 0.16, BLUE)
    add_text(slide, f"{atomic}", base_x + bar_w + 0.08, y + 0.27, 0.35, 0.25, 11, BLUE, True)


def add_bullet(slide, text, x, y, w, size=15, color=INK, bullet_color=CYAN):
    add_text(slide, "●", x, y, 0.18, 0.25, size - 2, bullet_color, True)
    add_text(slide, text, x + 0.25, y - 0.01, w - 0.25, 0.46, size, color)


def build():
    prs = Presentation()
    prs.slide_width = Inches(W)
    prs.slide_height = Inches(H)
    blank = prs.slide_layouts[6]

    # 1. Cover
    slide = prs.slides.add_slide(blank)
    rect(slide, 0, 0, W, H, NAVY)
    rect(slide, 0, 0, 0.18, H, CYAN)
    add_text(slide, "REAL VOICE RAG / MATRIX REVIEW", 0.85, 0.72, 5.4, 0.3, 12, CYAN, True)
    add_text(slide, "真实语音 RAG 矩阵验证汇报", 0.82, 1.45, 10.8, 0.7, 31, WHITE, True)
    add_text(slide, "从召回、证据组织到音频回答的全链路评估", 0.85, 2.35, 8.5, 0.35, 17, RGBColor(205, 220, 235))
    line(slide, 0.85, 3.05, 5.2, 3.05, CYAN, 2)
    add_text(slide, "向量检索 × 子问题拆分 × 词法兜底 × 原子知识库", 0.85, 3.38, 8.8, 0.35, 16, WHITE, True)
    metric_card(slide, 0.85, 5.18, 2.45, "全矩阵", "1,800", "真实音频问答轮次", CYAN)
    metric_card(slide, 3.52, 5.18, 2.45, "知识库", "40 → 123", "文档 / 原子事实单元", GREEN)
    metric_card(slide, 6.19, 5.18, 2.45, "端到端", "698 → 720", "两套知识库累计通过轮次", ORANGE)
    add_text(slide, "项目汇报材料", 10.3, 6.78, 2.0, 0.2, 10, RGBColor(170, 190, 208), False, PP_ALIGN.RIGHT)

    # 2. Executive summary
    slide = prs.slides.add_slide(blank)
    title(slide, "Executive summary", "结论先行：原子库 + 向量拆分，成为当前最强主路径", 2)
    metric_card(slide, 0.7, 1.75, 2.75, "原子库总通过", "720 / 900", "较旧库增加 22 轮", GREEN)
    metric_card(slide, 3.68, 1.75, 2.75, "最佳配置", "157 / 180", "原子库 + 向量拆分", BLUE)
    metric_card(slide, 6.66, 1.75, 2.75, "证据覆盖", "177 / 180", "目标事实进入证据", CYAN)
    metric_card(slide, 9.64, 1.75, 2.75, "音频端到端", "158 / 180", "回答音频覆盖全部事实", ORANGE)
    add_text(slide, "三条判断", 0.72, 3.45, 2.2, 0.3, 14, NAVY, True)
    add_bullet(slide, "收益主要集中在机器同义改写与人工改写，原子化显著降低了主题重复造成的召回竞争。", 0.8, 3.9, 11.2, 16)
    add_bullet(slide, "向量拆分对复合问题更稳，拆开检索后再合并证据，原子库下达到 157/180。", 0.8, 4.62, 11.2, 16)
    add_bullet(slide, "检索已经接近完整，剩余损失更多来自模型复述、音频生成尾音和回答 ASR。", 0.8, 5.34, 11.2, 16)
    rect(slide, 0.7, 6.35, 11.85, 0.45, RGBColor(230, 242, 239), RGBColor(188, 222, 210), True)
    add_text(slide, "建议：生产优先原子知识库 + 向量拆分，词法兜底保留为可关闭的临界召回策略。", 0.95, 6.46, 11.3, 0.22, 13, GREEN, True, PP_ALIGN.CENTER)
    footer(slide)

    # 3. Test design
    slide = prs.slides.add_slide(blank)
    title(slide, "Test design", "一次覆盖 2 库 × 3 问题集 × 5 模式 × 60 题", 3)
    add_text(slide, "验证对象", 0.75, 1.72, 2, 0.25, 14, NAVY, True)
    cards = [
        ("2 套知识库", "旧库 40 条文档\n原子库 123 条事实单元", BLUE),
        ("3 组问题", "原问题\n机器同义改写 / 人工改写", CYAN),
        ("5 种检索模式", "TF-IDF / 整句向量\n向量拆分 / 兜底组合", GREEN),
        ("真实音频链路", "问题音频 → ASR → RAG\n→ MiniCPM → WAV → ASR", ORANGE),
    ]
    for i, (head, body, color) in enumerate(cards):
        x = 0.75 + (i % 2) * 3.25
        y = 2.18 + (i // 2) * 1.58
        rect(slide, x, y, 2.82, 1.22, WHITE, RGBColor(218, 226, 234), True)
        rect(slide, x, y, 0.09, 1.22, color, color)
        add_text(slide, head, x + 0.25, y + 0.18, 2.3, 0.25, 15, color, True)
        add_text(slide, body, x + 0.25, y + 0.53, 2.3, 0.55, 11, INK)
    add_text(slide, "全链路完整性", 7.35, 1.72, 2.5, 0.25, 14, NAVY, True)
    stages = [("ASR", "输入转写"), ("检索", "命中证据"), ("注入", "进入回答"), ("回答 WAV", "生成音频"), ("回答 ASR", "复核事实")]
    for i, (head, body) in enumerate(stages):
        x = 7.38 + (i % 3) * 1.75
        y = 2.25 + (i // 3) * 1.28
        rect(slide, x, y, 1.38, 0.82, RGBColor(231, 242, 247), RGBColor(185, 214, 226), True)
        add_text(slide, head, x, y + 0.14, 1.38, 0.2, 13, BLUE, True, PP_ALIGN.CENTER)
        add_text(slide, body, x, y + 0.45, 1.38, 0.18, 9, MUTED, False, PP_ALIGN.CENTER)
        if i < 4:
            line(slide, x + 1.4, y + 0.4, x + 1.65, y + 0.4, BLUE, 1.5)
    rect(slide, 7.35, 5.18, 5.1, 1.0, RGBColor(245, 248, 251), RGBColor(215, 225, 234), True)
    add_text(slide, "执行结果", 7.62, 5.37, 1.1, 0.2, 11, MUTED, True)
    add_text(slide, "900 / 900 事件链完整    ·    0 异常轮次    ·    900 / 900 回答 WAV", 7.62, 5.68, 4.5, 0.25, 14, NAVY, True)
    footer(slide)

    # 4. Architecture
    slide = prs.slides.add_slide(blank)
    title(slide, "Approach", "两个关键改造：让知识更原子，让检索更懂复合问题", 4)
    add_text(slide, "原子知识库", 0.78, 1.72, 2.4, 0.28, 16, GREEN, True)
    rect(slide, 0.75, 2.18, 3.55, 3.58, RGBColor(244, 250, 247), RGBColor(184, 220, 202), True)
    add_text(slide, "旧库", 1.05, 2.52, 1.05, 0.25, 14, MUTED, True)
    add_text(slide, "同一事实被多个主题重复描述", 1.05, 2.88, 2.75, 0.4, 16, INK, True)
    add_text(slide, "↓ 召回竞争", 1.05, 3.48, 2.75, 0.3, 14, RED, True)
    line(slide, 1.05, 4.05, 3.9, 4.05, RGBColor(198, 214, 204), 1)
    add_text(slide, "原子库", 1.05, 4.35, 1.2, 0.25, 14, GREEN, True)
    add_text(slide, "一个事实对应一个可检索单元\n同主题细节边界更清晰", 1.05, 4.7, 2.75, 0.58, 15, INK)
    add_text(slide, "40 条 → 123 条", 1.05, 5.42, 2.5, 0.25, 16, GREEN, True)
    add_text(slide, "向量-拆分-兜底", 4.72, 1.72, 3.2, 0.28, 16, BLUE, True)
    rect(slide, 4.7, 2.18, 7.8, 3.58, RGBColor(244, 248, 252), RGBColor(188, 211, 232), True)
    flow = [
        ("向量", "语义召回\n解决改写"),
        ("拆分", "多问题分别检索\n避免证据互挤"),
        ("合并去重", "保留各子问题\n代表性证据"),
        ("词法兜底", "ASR 临界词\n补召回边界"),
    ]
    for i, (head, body) in enumerate(flow):
        x = 4.98 + i * 1.82
        rect(slide, x, 3.03, 1.48, 1.42, WHITE, RGBColor(199, 215, 230), True)
        add_text(slide, head, x, 3.25, 1.48, 0.25, 14, BLUE if i < 3 else ORANGE, True, PP_ALIGN.CENTER)
        add_text(slide, body, x + 0.08, 3.7, 1.32, 0.5, 10, INK, False, PP_ALIGN.CENTER)
        if i < 3:
            line(slide, x + 1.5, 3.74, x + 1.78, 3.74, BLUE, 1.5)
    add_text(slide, "设计原则", 4.98, 5.06, 1.1, 0.22, 11, MUTED, True)
    add_text(slide, "让语义召回负责“找得到”，让拆分负责“找全”，让词法兜底只处理已知临界场景。", 6.02, 5.03, 5.8, 0.35, 13, NAVY, True)
    footer(slide, "实现依据：rag_pipeline.py 中的 split_subquestions / embedding_lexical_rescue")

    # 5. Question sets
    slide = prs.slides.add_slide(blank)
    title(slide, "Benchmark result", "三组问题集：原子库的优势集中在改写鲁棒性", 5)
    add_text(slide, "原子库端到端通过数（向量拆分 / 向量拆分兜底）", 0.75, 1.7, 5.5, 0.28, 14, NAVY, True)
    add_text(slide, "灰色：旧库    蓝色：原子库", 9.55, 1.72, 2.3, 0.2, 10, MUTED, False, PP_ALIGN.RIGHT)
    bar(slide, 0.8, 2.35, "原问题", 56, 54)
    bar(slide, 0.8, 3.2, "机器改写", 46, 51)
    bar(slide, 0.8, 4.05, "人工改写", 46, 52)
    add_text(slide, "关键变化", 7.18, 2.38, 2, 0.25, 14, NAVY, True)
    add_bullet(slide, "机器同义改写：向量拆分从 46/60 提升至 51/60。", 7.2, 2.88, 5.0, 14, INK, GREEN)
    add_bullet(slide, "人工改写：向量拆分从 46/60 提升至 52/60。", 7.2, 3.62, 5.0, 14, INK, GREEN)
    add_bullet(slide, "原问题：拆分本身略降，但加兜底后达到 55/60，说明边界策略仍有价值。", 7.2, 4.36, 5.0, 14, INK, ORANGE)
    rect(slide, 0.78, 5.34, 11.65, 0.92, RGBColor(235, 244, 251), RGBColor(194, 216, 234), True)
    add_text(slide, "解读", 1.02, 5.57, 0.75, 0.22, 12, BLUE, True)
    add_text(slide, "原子化不是单纯增加文档数量，而是把事实边界对齐到问题粒度，因此对表达变化更敏感、更容易命中。", 1.82, 5.5, 10.2, 0.32, 14, NAVY, True)
    footer(slide)

    # 6. Overall matrix
    slide = prs.slides.add_slide(blank)
    title(slide, "Benchmark result", "全量 180 题：拆分提升最稳定，兜底并非单调增益", 6)
    add_text(slide, "旧库 vs 原子库端到端通过数", 0.75, 1.72, 3.5, 0.25, 14, NAVY, True)
    modes = [("TF-IDF", 119, 127), ("整句向量", 144, 141), ("向量拆分", 148, 157),
             ("向量兜底", 145, 140), ("拆分兜底", 142, 155)]
    for i, (label, old, atomic) in enumerate(modes):
        y = 2.2 + i * 0.68
        add_text(slide, label, 0.8, y, 1.35, 0.25, 12, INK, True)
        base = 2.32
        maxw = 4.2
        rect(slide, base, y + 0.04, maxw, 0.15, PALE)
        rect(slide, base, y + 0.04, maxw * old / 180, 0.15, RGBColor(153, 169, 184))
        add_text(slide, str(old), 6.62, y - 0.02, 0.45, 0.25, 11, MUTED, True)
        rect(slide, base, y + 0.31, maxw, 0.15, PALE)
        rect(slide, base, y + 0.31, maxw * atomic / 180, 0.15, BLUE if label != "向量拆分" else GREEN)
        add_text(slide, str(atomic), 6.62, y + 0.25, 0.45, 0.25, 11, BLUE if label != "向量拆分" else GREEN, True)
    add_text(slide, "为什么不把兜底默认打开？", 7.55, 1.72, 3.8, 0.25, 14, NAVY, True)
    rect(slide, 7.55, 2.18, 4.72, 2.42, RGBColor(255, 248, 239), RGBColor(239, 211, 171), True)
    add_bullet(slide, "低分候选可能挤占复合问题的证据名额。", 7.8, 2.55, 4.1, 14, INK, ORANGE)
    add_bullet(slide, "原子库下，向量拆分兜底为 155/180，低于纯拆分的 157/180。", 7.8, 3.25, 4.1, 14, INK, ORANGE)
    add_bullet(slide, "更适合做可关闭的临界召回开关。", 7.8, 3.95, 4.1, 14, INK, ORANGE)
    rect(slide, 7.55, 5.02, 4.72, 1.12, RGBColor(236, 247, 242), RGBColor(192, 222, 207), True)
    add_text(slide, "主路径选择", 7.83, 5.26, 1.2, 0.2, 11, GREEN, True)
    add_text(slide, "原子库 + 向量拆分\n157 / 180", 9.0, 5.17, 2.8, 0.48, 17, GREEN, True, PP_ALIGN.CENTER)
    footer(slide)

    # 7. Evidence gap
    slide = prs.slides.add_slide(blank)
    title(slide, "End-to-end gap", "检索已接近完整，主要损失发生在生成与回答复核", 7)
    add_text(slide, "原子库 + 向量拆分的事实覆盖漏斗", 0.76, 1.72, 4.2, 0.25, 14, NAVY, True)
    funnel = [
        ("目标条目命中", "237 / 240", BLUE),
        ("全部目标进入证据", "177 / 180", CYAN),
        ("文本覆盖全部事实", "166 / 180", GREEN),
        ("回答音频 ASR 覆盖", "158 / 180", ORANGE),
        ("端到端通过", "157 / 180", RED),
    ]
    for i, (label, value, color) in enumerate(funnel):
        y = 2.25 + i * 0.72
        width = 5.0 - i * 0.45
        x = 0.85 + i * 0.22
        rect(slide, x, y, width, 0.45, color, color, True)
        add_text(slide, label, x + 0.18, y + 0.1, width - 1.45, 0.2, 12, WHITE, True)
        add_text(slide, value, x + width - 1.22, y + 0.08, 1.0, 0.22, 14, WHITE, True, PP_ALIGN.RIGHT)
    add_text(slide, "损失定位", 7.1, 1.72, 2, 0.25, 14, NAVY, True)
    loss = [
        ("01", "回答模型没有完整复述全部证据事实", "文本覆盖 ↓"),
        ("02", "Token2Wav 偶发末尾音节缺失", "音频内容 ↓"),
        ("03", "回答音频二次 ASR 出现同音字、数字或尾部截断", "复核通过 ↓"),
    ]
    for i, (num, head, detail) in enumerate(loss):
        y = 2.3 + i * 1.1
        rect(slide, 7.1, y, 0.52, 0.52, NAVY, NAVY, True)
        add_text(slide, num, 7.1, y + 0.12, 0.52, 0.2, 11, WHITE, True, PP_ALIGN.CENTER)
        add_text(slide, head, 7.88, y + 0.02, 4.35, 0.28, 14, INK, True)
        add_text(slide, detail, 7.88, y + 0.39, 3.0, 0.2, 11, ORANGE, True)
    rect(slide, 7.1, 5.72, 5.05, 0.6, RGBColor(245, 248, 251), RGBColor(215, 225, 234), True)
    add_text(slide, "原子化改善了检索边界，但无法替代生成与音频质量治理。", 7.35, 5.9, 4.55, 0.22, 12, NAVY, True, PP_ALIGN.CENTER)
    footer(slide)

    # 8. Cases and decisions
    slide = prs.slides.add_slide(blank)
    title(slide, "Cases & decision", "用例说明优势，也保留方案边界", 8)
    add_text(slide, "先进方案带来的明确收益", 0.76, 1.7, 3.4, 0.25, 14, GREEN, True)
    rect(slide, 0.75, 2.12, 5.8, 1.65, RGBColor(239, 249, 244), RGBColor(190, 222, 204), True)
    add_text(slide, "人工改写 / composite-01-price-overview", 1.0, 2.4, 4.9, 0.25, 13, GREEN, True)
    add_text(slide, "TF-IDF：1/2\n整句向量、向量拆分、兜底组合：2/2", 1.0, 2.84, 4.85, 0.6, 15, INK, True)
    add_text(slide, "拆分把价格与概览两个目标分别保住。", 1.0, 3.48, 4.9, 0.2, 11, MUTED)
    add_text(slide, "需要诚实保留的反例", 6.9, 1.7, 3.2, 0.25, 14, ORANGE, True)
    rect(slide, 6.88, 2.12, 5.65, 1.65, RGBColor(255, 248, 239), RGBColor(239, 211, 171), True)
    add_text(slide, "原子库 / original / composite-10-dust-water", 7.12, 2.4, 4.95, 0.25, 13, ORANGE, True)
    add_text(slide, "五种模式均为 1/2\n某些复合问题仍会被同主题片段占满 Top-3。", 7.12, 2.84, 4.95, 0.6, 15, INK, True)
    add_text(slide, "原子化不能保证每次都覆盖所有子问题。", 7.12, 3.48, 4.95, 0.2, 11, MUTED)
    add_text(slide, "落地建议", 0.76, 4.35, 2, 0.25, 14, NAVY, True)
    recommendations = [
        "生产主路径：原子知识库 + 向量拆分。",
        "词法兜底：作为可关闭开关，用于已知 ASR 临界召回。",
        "旧知识库：保留为稳定基线与回退路径。",
        "下一步：评估每个 topic 最多一条证据、动态 Top-K，继续压缩检索到音频回答的损失。",
    ]
    for i, text in enumerate(recommendations):
        add_bullet(slide, text, 0.9, 4.78 + i * 0.42, 11.3, 13, INK, CYAN if i < 3 else ORANGE)
    footer(slide, "结论口径：以端到端通过为最终指标，以分层覆盖定位损失")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    build()
