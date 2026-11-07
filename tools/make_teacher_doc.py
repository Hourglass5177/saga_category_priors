"""Build the teacher-facing PDF source (DOCX) from the same numbers and figures as the markdown.

``docs/给老师的一页材料.md`` is the editable version; this script renders the same content as a
DOCX so it can be converted to PDF and handed over. It is written explicitly rather than by
parsing the markdown: the document has two tables, four charts and two render plates, and a
hand-kept layout is less fragile than a markdown subset parser. Both files must be updated
together when a number changes.

    python tools/make_teacher_doc.py
    soffice --headless --convert-to pdf --outdir docs docs/给老师的一页材料.docx
"""
from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "docs" / "figures"
CJK_FONT = "Microsoft YaHei"
GREY = RGBColor(0x59, 0x59, 0x59)


def set_font(document: Document) -> None:
    style = document.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.5)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), CJK_FONT)
    for level in range(1, 4):
        heading = document.styles[f"Heading {level}"]
        heading.font.name = CJK_FONT
        heading.element.rPr.rFonts.set(qn("w:eastAsia"), CJK_FONT)
        heading.font.color.rgb = RGBColor(0x1F, 0x1F, 0x1F)


def body(document: Document, text: str, *, size: float = 10.5, bold: bool = False,
         colour: RGBColor | None = None) -> None:
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.space_after = Pt(6)
    run = paragraph.add_run(text)
    run.font.size = Pt(size)
    run.bold = bold
    if colour is not None:
        run.font.color.rgb = colour


def bullet(document: Document, text: str) -> None:
    paragraph = document.add_paragraph(text, style="List Bullet")
    paragraph.paragraph_format.space_after = Pt(3)
    for run in paragraph.runs:
        run.font.size = Pt(10.5)


def figure(document: Document, name: str, caption: str, width: float = 6.4) -> None:
    path = FIGURES / name
    if not path.is_file():
        raise SystemExit(f"missing figure: {path}")
    document.add_picture(str(path), width=Inches(width))
    document.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if caption:
        note = document.add_paragraph()
        note.alignment = WD_ALIGN_PARAGRAPH.CENTER
        note.paragraph_format.space_after = Pt(10)
        run = note.add_run(caption)
        run.font.size = Pt(9)
        run.font.color.rgb = GREY
    else:
        document.paragraphs[-1].paragraph_format.space_after = Pt(10)


def table(document: Document, header: list[str], rows: list[list[str]],
          widths: list[float] | None = None) -> None:
    block = document.add_table(rows=1, cols=len(header))
    block.style = "Table Grid"
    block.alignment = WD_TABLE_ALIGNMENT.CENTER
    for index, text in enumerate(header):
        cell = block.rows[0].cells[index]
        cell.text = ""
        run = cell.paragraphs[0].add_run(text)
        run.bold = True
        run.font.size = Pt(9.5)
    for row in rows:
        cells = block.add_row().cells
        for index, text in enumerate(row):
            cells[index].text = ""
            run = cells[index].paragraphs[0].add_run(text)
            run.font.size = Pt(9.5)
    if widths:
        for row in block.rows:
            for index, width in enumerate(widths):
                row.cells[index].width = Inches(width)
    document.add_paragraph().paragraph_format.space_after = Pt(4)


def main() -> int:
    document = Document()
    set_font(document)
    section = document.sections[0]
    section.left_margin = section.right_margin = Inches(0.8)
    section.top_margin = section.bottom_margin = Inches(0.75)

    title = document.add_heading("类别先验与长尾：结论与证据", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.LEFT

    body(document, "老师的要求是：3DGS 实例分割没用上语义物体的先验（一般大小、平滑程度等），"
                   "代码里另设 other 类收小物件，值得往下挖，并要在通用数据集上证明有效。")
    body(document, "这一轮把“先验有没有用、用在哪、为什么救不回小物体”测清楚了。（2026-11-07）")
    body(document, "一句话结论：类别先验能回答“这块是什么”，不能回答“这里有没有东西”。"
                   "小物体的损失发生在候选形成这一步，而这一步现在连 15% 都不到。",
         size=11, bold=True)

    document.add_heading("一、先看两个真实例子", level=1)
    body(document, "ScanNet++（人工精标）——一本书：", bold=True)
    figure(document, "example_book_scannetpp.png", "")
    body(document, "ScanNet——台面上的一只杯子：", bold=True)
    figure(document, "example_cup_scannet.png", "")
    body(document, "这不是个别现象：44 个小目标里 25 个（57%）是这样被“吞并”掉的，"
                   "比彻底漏检（17 个）更多。")

    document.add_heading("二、整体差距：两个数量级", level=1)
    figure(document, "fig1_buckets.png", "71 个场景、8 个目标类、188 个可评实例，按高斯支持度分桶")
    body(document, "小物体（<1500 个高斯）只有 2/44 被正确分出，中等 20/87，大物体 36/57。")

    document.add_heading("三、换知识源：总体有效，但收益不在小物体", level=1)
    body(document, "原来的“每类多大”来自 ScanNet200 观测网格，稀有类样本极少（cup 52、socket 6）。"
                   "换成 ScanNet++ 的 784 个场景人工框标注重建后，样本量涨一个量级"
                   "（cup 592、socket 220）。留出验证时把 20 个场景整批从拟合数据中剔除，"
                   "只保留两个先验都真正有统计、都能打分的类（466 个实例）。")
    figure(document, "fig2_prior.png", "左：两先验共有的可打分实例（466）；右：目标八类（122）")
    bullet(document, "总体 +15.0 点（0.429 → 0.579）——知识源确实该换；")
    bullet(document, "目标八类 ±0（0.549 → 0.549）——我们关心的物体一点没改善。")
    body(document, "涨幅主要来自桌面（+47）。墙、地板这两类旧先验根本没有样本，属于“覆盖扩展”，"
                   "没有计入这个比较——否则会把“补上一整类”当成“判得更准”。")
    body(document, "更正：上一版材料里“5 cm 映射把 GT 放大了 1.4–1.8 倍”撤回。"
                   "同批物体、同一算法、只改关联半径实测：1 cm→5 cm 包围盒中位只增大 16%，"
                   "而支持点数涨 4.6 倍。旧数字是跨数据集、跨统计量比较得来的。",
         size=9.5, colour=GREY)

    document.add_heading("四、瓶颈在候选形成，不在选择", level=1)
    figure(document, "fig3_funnel.png", "44 个低支持目标在各环节的通过率")
    bullet(document, "44 个小目标里 24 个有可用的自动种子；")
    bullet(document, "但在 26,236 个自动候选里，即使选择完全正确，能达到 IoU 0.25 的也只有 13.6%；")
    bullet(document, "实际基线命中 2/44。")
    body(document, "把选择交给人也救不回来——候选池里就没有足够多的正确小块。", bold=True)

    document.add_heading("五、四个解释，已逐一排除", level=1)
    figure(document, "fig4_audit.png", "左：关联半径只增加点数；右：训练量加大没有救回小物体")
    table(document,
          ["解释", "怎么查的", "结果"],
          [["ScanNet 标注脏", "换到人工精标的 ScanNet++", "同样吞并 11/12"],
           ["5 cm 映射放大 GT", "同批物体 1/2/5 cm 配对测量", "只大 16%，解释不了"],
           ["监督覆盖 / 训练量不足", "掩码覆盖统计 + 官方配置重训",
            "目标在 120 帧里有 38–46 帧被掩码覆盖；训练量加大后命中 1→0"],
           ["尺寸先验不准", "留出判类", "目标八类 micro 无变化，但先验不是形成瓶颈"]],
          widths=[1.5, 2.1, 3.2])

    document.add_heading("六、试过并失败的机制", level=1)
    table(document,
          ["机制", "结果"],
          [["按类别尺寸区间筛候选", "8 类窗口并集覆盖 0.10–1.54 m，99.4% 候选通过"],
           ["按“最像哪个类”排序", "AUC 0.425，低于随机"],
           ["学习排序器选种子", "长尾 AUC 0.78，前 8 个候选精度 0.5%"],
           ["切开大实例再按尺寸验收", "6 场景接受 242 块，新增命中 0，诊断精度 37%→20.6%"],
           ["跨场景学“切分方向”", "1/26（该方向本身跨场景不可识别）"]],
          widths=[2.4, 4.4])
    body(document, "这些只说明这五个具体实现没达到要求，不等于整条路线没有空间。", size=9.5, colour=GREY)

    document.add_heading("七、请老师定方向", level=1)
    body(document, "1. 换实例形成主干：用端到端三维实例分割（Mask3D / SPFormer 一类）替代"
                   "“训类无关特征再聚类”。可先用现成 ScanNet 权重做对照，不必先在 ScanNet++ 重训。")
    body(document, "2. 改问题设定：承认自动发现做不到，把“捞出来再放回校验”作为设计的一部分。"
                   "但当前候选池上限只有 13.6%，只改选择机制不够，得先提高候选形成率。")
    body(document, "我的判断：先做 1 的最小对照（现成权重、不改数据），同时把 2 的指标定义起来。", bold=True)

    document.add_heading("八、边界", level=1)
    bullet(document, "数字来自 outputs/ 的结果 JSON，图由 tools/make_teacher_figures.py 与 "
                     "tools/make_example_plate.py 重绘，脚本和数据都在仓库。")
    bullet(document, "判类：20 个留出场景、466 个两先验共有的可打分实例（其中目标类 122 个）。")
    bullet(document, "候选形成 13.6%：26 个场景、59 个小目标、26,236 个候选，是池子上限而非最终性能。")
    bullet(document, "ScanNet++ 结论目前来自 1 个场景 12 个实例，单次运行，扩场景正在进行。")
    bullet(document, "仍未排除：ROI 裁剪、粗块占点、最小支持、特征坐标未对齐。")

    output = ROOT / "docs" / "给老师的一页材料.docx"
    document.save(str(output))
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
