"""把 _src/*.md 的论文内容按中科大模板样式写入 docx。

用法: python build_thesis.py
输出: 面向心电图分析的情境感知与自主交互学习AIAgent-结题论文.docx
"""
import copy
import json
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from docx.enum.text import WD_TAB_ALIGNMENT, WD_TAB_LEADER

HERE = Path(__file__).resolve().parent
TPL = HERE / "中国科学技术大学本科毕业论文（设计）格式式样 (1).docx"
OUT = (Path(sys.argv[1]) if len(sys.argv) > 1
       else HERE / "面向心电图分析的情境感知与自主交互学习AIAgent-结题论文.docx")
SRC = HERE / "_src"

TITLE_LINES = ["面向心电图分析的情境感知", "与自主交互学习 AI Agent"]
COVER = {"姓名": "王允", "学号": "PB********", "专业": "计算机科学与技术",
         "导师": "谢洪", "完成时间": "2026 年 12 月"}


# ---------------------------------------------------------------- 基础工具
def set_font(run, size, cn="宋体", en="Times New Roman", bold=False):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.name = en
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), en)
    rfonts.set(qn("w:hAnsi"), en)
    rfonts.set(qn("w:eastAsia"), cn)
    rfonts.set(qn("w:cs"), en)


def body_para(doc, text, indent=True):
    p = doc.add_paragraph(style="Normal")
    pf = p.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.EXACTLY
    pf.line_spacing = Pt(20)
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    pf.first_line_indent = Pt(24) if indent else Pt(0)
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    set_font(p.add_run(text), 12)
    return p


def heading(doc, text, level, first=False):
    style = {1: "Heading 1", 2: "Heading 2", 3: "Heading 3"}[level]
    p = doc.add_paragraph(style=style)
    pf = p.paragraph_format
    if level == 1:
        pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pf.space_before = Pt(24)
        pf.space_after = Pt(18)
        pf.line_spacing_rule = WD_LINE_SPACING.SINGLE
        pf.page_break_before = not first
        set_font(p.add_run(text), 16, cn="黑体", en="Times New Roman")
    elif level == 2:
        pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pf.space_before = Pt(12)
        pf.space_after = Pt(6)
        pf.line_spacing_rule = WD_LINE_SPACING.SINGLE
        set_font(p.add_run(text), 15, cn="黑体", en="Times New Roman")
    else:
        pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pf.space_before = Pt(6)
        pf.space_after = Pt(6)
        pf.line_spacing_rule = WD_LINE_SPACING.SINGLE
        set_font(p.add_run(text), 14, cn="黑体", en="Times New Roman")
    return p


def caption(doc, text):
    p = doc.add_paragraph(style="Normal")
    pf = p.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf.first_line_indent = Pt(0)
    pf.space_before = Pt(6)
    pf.space_after = Pt(6)
    pf.keep_with_next = True
    pf.line_spacing_rule = WD_LINE_SPACING.SINGLE
    set_font(p.add_run(text), 12, cn="宋体", en="Times New Roman", bold=False)
    return p


def figure(doc, img_path, cap):
    p = doc.add_paragraph(style="Normal")
    pf = p.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf.first_line_indent = Pt(0)
    pf.space_before = Pt(6)
    pf.space_after = Pt(3)
    run = p.add_run()
    run.add_picture(str(img_path), width=Cm(14.5))
    return [p, caption(doc, cap)]


def table(doc, cap, rows):
    blocks = [caption(doc, cap)]
    ncol = max(len(r) for r in rows)
    t = doc.add_table(rows=len(rows), cols=ncol)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = True
    for i, row in enumerate(rows):
        for j in range(ncol):
            cell = t.cell(i, j)
            cell.text = ""
            para = cell.paragraphs[0]
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            para.paragraph_format.space_before = Pt(1)
            para.paragraph_format.space_after = Pt(1)
            txt = row[j] if j < len(row) else ""
            set_font(para.add_run(txt), 10.5, bold=(i == 0))
    # 行内不跨页断开
    for idx, row in enumerate(t.rows):
        trPr = row._tr.get_or_add_trPr()
        cant = OxmlElement("w:cantSplit")
        trPr.append(cant)
        if idx == 0:                      # 首行跨页重复（表头）
            trPr.append(OxmlElement("w:tblHeader"))
    # 按内容长度分配列宽（总宽 14.6 cm，最小 1.4 cm）
    weights = []
    for j in range(ncol):
        longest = max(len(r[j]) if j < len(r) else 0 for r in rows)
        weights.append(max(4.5, min(float(longest), 26.0)))
    total_w = sum(weights)
    widths = [max(1.4, 14.6 * w / total_w) for w in weights]
    t.autofit = False
    tbl = t._tbl
    tblPr = tbl.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tblPr.append(layout)
    grid = tbl.find(qn("w:tblGrid"))
    if grid is not None:
        for gc, w in zip(grid.findall(qn("w:gridCol")), widths):
            gc.set(qn("w:w"), str(int(w * 567)))
    for j, w in enumerate(widths):
        for row in t.rows:
            if j < len(row.cells):
                row.cells[j].width = Cm(w)
    blocks.append(t)
    # 表后留一点空隙（用小字号空段，避免整行高度）
    gap = doc.add_paragraph(style="Normal")
    gap.paragraph_format.space_before = Pt(0)
    gap.paragraph_format.space_after = Pt(0)
    gap.paragraph_format.line_spacing = Pt(8)
    set_font(gap.add_run(""), 6)
    blocks.append(gap)
    return blocks


def move_before(elements, anchor_el):
    for el in elements:
        anchor_el.addprevious(el._element if hasattr(el, "_element") else el)


def delete_between(doc, start_el, end_el):
    """删除 body 中位于 start_el 与 end_el 之间（不含两端）的所有元素。"""
    body = doc.element.body
    children = list(body.iterchildren())
    i0, i1 = children.index(start_el), children.index(end_el)
    for el in children[i0 + 1:i1]:
        body.remove(el)


def parse_md(path, doc, anchor, first_chapter_flag):
    """解析 md 并把元素插到 anchor 之前；返回 (是否已插入章, 统计)。"""
    stats = {"fig": 0, "tab": 0, "para": 0, "head": 0}
    lines = path.read_text(encoding="utf-8").splitlines()
    buf_table = []
    pending_caption = None
    i = 0
    while i < len(lines):
        line = lines[i]
        s = line.strip()
        if s.startswith("|"):
            buf_table.append([c.strip() for c in s.strip("|").split("|")])
            i += 1
            # 收集完整表格
            while i < len(lines) and lines[i].strip().startswith("|"):
                buf_table.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            els = table(doc, pending_caption or "", buf_table)
            move_before(els, anchor)
            stats["tab"] += 1
            buf_table = []
            pending_caption = None
            continue
        if s.startswith("FIG|"):
            _, rel, cap = s.split("|", 2)
            img = (HERE / rel).resolve()
            els = figure(doc, img, cap)
            move_before(els, anchor)
            stats["fig"] += 1
            i += 1
            continue
        if s.startswith("# "):
            p = heading(doc, s[2:].strip(), 1, first=first_chapter_flag)
            anchor.addprevious(p._element)
            first_chapter_flag = False
            stats["head"] += 1
        elif s.startswith("## "):
            p = heading(doc, s[3:].strip(), 2)
            anchor.addprevious(p._element)
            stats["head"] += 1
        elif s.startswith("### "):
            p = heading(doc, s[4:].strip(), 3)
            anchor.addprevious(p._element)
            stats["head"] += 1
        elif re.match(r"^表\s*\d+\s", s):
            pending_caption = s
            i += 1
            continue
        elif s.startswith("[") and re.match(r"^\[\d+\]", s):
            p = body_para(doc, s, indent=False)
            anchor.addprevious(p._element)
            stats["para"] += 1
        elif s:
            p = body_para(doc, s)
            anchor.addprevious(p._element)
            stats["para"] += 1
        i += 1
    return first_chapter_flag, stats


FIELD_BEGIN = "begin"


def _fld_run(paragraph, kind):
    r = paragraph.add_run()
    fld = OxmlElement("w:fldChar")
    fld.set(qn("w:fldCharType"), kind)
    if kind == "begin":
        fld.set(qn("w:dirty"), "true")
    r._element.append(fld)
    return r


def _toc_entry_para(doc, level, text, page):
    p = doc.add_paragraph(style="Normal")
    pf = p.paragraph_format
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    pf.line_spacing_rule = WD_LINE_SPACING.EXACTLY
    pf.line_spacing = Pt(20)
    pf.left_indent = Pt(24 * (level - 1))
    pf.tab_stops.add_tab_stop(Cm(14.4), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
    set_font(p.add_run(text), 12, cn="宋体", bold=(level == 1))
    p.add_run().add_tab()
    set_font(p.add_run(str(page)), 12, cn="宋体", bold=(level == 1))
    return p


def toc_field(doc, entries=None):
    """生成目录：优先用静态条目（嵌在 TOC 域的结果区，Word 里仍可按 F9 更新）。"""
    if not entries:
        p = doc.add_paragraph(style="Normal")
        r = _fld_run(p, "begin")
        r2 = p.add_run()
        instr = OxmlElement("w:instrText")
        instr.set(qn("xml:space"), "preserve")
        instr.text = ' TOC \\o "1-3" \\h \\z \\u '
        r2._element.append(instr)
        _fld_run(p, "separate")
        set_font(p.add_run("（请在 Word 中按 Ctrl+A 后按 F9 更新域，或右键“更新域”生成目录）"),
                 10.5, cn="宋体")
        _fld_run(p, "end")
        return [p]

    paras = []
    first = True
    for level, text, page in entries:
        p = _toc_entry_para(doc, level, text, page)
        if first:
            # 把域代码放到第一条之前
            r_first = p.runs[0]._element
            pre = OxmlElement("w:r")
            begin = OxmlElement("w:fldChar")
            begin.set(qn("w:fldCharType"), "begin")
            begin.set(qn("w:dirty"), "true")
            pre.append(begin)
            r_first.addprevious(pre)
            pre2 = OxmlElement("w:r")
            instr = OxmlElement("w:instrText")
            instr.set(qn("xml:space"), "preserve")
            instr.text = ' TOC \\o "1-3" \\h \\z \\u '
            pre2.append(instr)
            r_first.addprevious(pre2)
            pre3 = OxmlElement("w:r")
            sep = OxmlElement("w:fldChar")
            sep.set(qn("w:fldCharType"), "separate")
            pre3.append(sep)
            r_first.addprevious(pre3)
            first = False
        paras.append(p)
    end = OxmlElement("w:r")
    fld = OxmlElement("w:fldChar")
    fld.set(qn("w:fldCharType"), "end")
    end.append(fld)
    paras[-1]._element.append(end)
    return paras


def set_para_text(para, text, size=16, cn="黑体", en="Times New Roman"):
    """清空段落原有 run，写入一个格式统一的新 run。"""
    for r in list(para.runs):
        r.text = ""
    run = para.add_run(text)
    set_font(run, size, cn=cn, en=en)
    return run


def enable_update_fields(doc):
    settings = doc.settings.element
    for tag in ("w:updateFields",):
        if settings.find(qn(tag)) is None:
            el = OxmlElement(tag)
            el.set(qn("w:val"), "true")
            settings.append(el)


# ---------------------------------------------------------------- 主流程
def main():
    doc = Document(str(TPL))
    paras = list(doc.paragraphs)

    # ① 封面：题目文本框
    for tb in doc.element.body.iter(qn("w:txbxContent")):
        for p in tb.iter(qn("w:p")):
            runs_t = list(p.iter(qn("w:t")))
            joined = "".join(t.text or "" for t in runs_t)
            if "论文题目" not in joined:
                continue
            line = TITLE_LINES[1] if "第二行" in joined else TITLE_LINES[0]
            if runs_t:
                runs_t[0].text = line
                for t in runs_t[1:]:
                    t.text = ""
    # ② 封面信息表
    cover_vals = list(COVER.values())
    tb0 = doc.tables[0]
    for i, val in enumerate(cover_vals):
        if i < len(tb0.rows):
            cell = tb0.cell(i, 1)
            for para in cell.paragraphs:
                for run in para.runs:
                    run.text = ""
            cell.paragraphs[0].add_run(val)

    # ③ 前置内容（摘要 / ABSTRACT / 关键词）
    front = (SRC / "01_front_ch1_ch2.md").read_text(encoding="utf-8")
    m_abs = front.split("摘要\n", 1)[1]
    zh_abs, rest = m_abs.split("关键词：", 1)
    zh_kw, rest = rest.split("ABSTRACT\n", 1)
    en_abs, rest = rest.split("Key Words:", 1)
    en_kw, body_md = rest.split("# 第一章", 1)
    body_md = "# 第一章" + body_md
    zh_paras = [p.strip() for p in zh_abs.strip().splitlines() if p.strip()]
    en_paras = [p.strip() for p in en_abs.strip().splitlines() if p.strip()]

    # 摘要段：P17 标题、P18/P19 正文、P20 空、P21 关键词、P22 空、P23-27 说明、P28 分节
    set_para_text(paras[17], "摘  要")
    for idx, target in ((18, zh_paras[0]), (19, zh_paras[1] if len(zh_paras) > 1 else "")):
        set_para_text(paras[idx], target, size=12, cn="宋体")
    set_para_text(paras[21], "关键词：" + "；".join(x.strip() for x in zh_kw.strip().split("；")),
                  size=12, cn="宋体")
    for idx in (23, 24, 25, 26, 27):
        paras[idx]._element.getparent().remove(paras[idx]._element)
    for r in list(paras[28].runs):
        r.text = ""
    # 摘要段的分节符挂到关键词段末尾，并删掉多余空段（否则会多出一张空白页）
    p28_pPr = paras[28]._element.find(qn("w:pPr"))
    if p28_pPr is not None:
        sect = p28_pPr.find(qn("w:sectPr"))
        if sect is not None:
            paras[21]._element.get_or_add_pPr().append(sect)
            for idx in (22, 28):
                paras[idx]._element.getparent().remove(paras[idx]._element)

    # ABSTRACT 段：P29 标题、P30/P31 正文、P33 Key Words（含分节）
    set_para_text(paras[29], "ABSTRACT", size=16, cn="Times New Roman", en="Times New Roman")
    for r in paras[29].runs:
        r.font.bold = True          # 模板要求：Times New Roman 三号加粗
    for idx, target in ((30, en_paras[0]), (31, en_paras[1] if len(en_paras) > 1 else "")):
        set_para_text(paras[idx], target, size=12, cn="宋体")
    set_para_text(paras[33],
                  "Key Words: " + "; ".join(x.strip() for x in en_kw.strip().split(";")),
                  size=12, cn="宋体")

    # ④ 目录：标题 + TOC 域（清空模板自带的旧目录与说明，只留新域）
    set_para_text(paras[34], "目  录")
    map_file = HERE / "_toc_map.json"
    entries = json.loads(map_file.read_text(encoding="utf-8")) if map_file.exists() else None
    toc_paras = toc_field(doc, entries)
    toc_anchor = paras[37]._element          # 目录段末的分节段
    for i, tp in enumerate(toc_paras):
        toc_anchor.addprevious(tp._element)
        if i == 0:
            delete_between(doc, paras[34]._element, tp._element)

    # ⑤ 删除模板示例正文（含 3 个示例表格）与模板自带的致谢段；正文改为单一分节
    delete_between(doc, paras[37]._element, paras[107]._element)
    for idx in range(107, 114):
        el = paras[idx]._element
        if el.getparent() is not None:
            el.getparent().remove(el)
    anchor = doc.element.body.find(qn("w:sectPr"))   # 文档级分节属性（页眉/页脚/页码）

    # ⑥ 插入正文（章节 + 参考文献 + 附录）
    first = True
    total = {"fig": 0, "tab": 0, "para": 0, "head": 0}
    # 第一章与第二章在 front 文件里（body_md），其余在各自文件
    md_all = [(body_md, "内联 1-2 章")]
    for name in ["02_ch3.md", "03_ch4.md", "04_ch5.md", "05_ch6_ch7_back.md"]:
        md_all.append(((SRC / name).read_text(encoding="utf-8"), name))
    tmp = HERE / "_tmp_chunk.md"
    for text, name in md_all:
        tmp.write_text(text, encoding="utf-8")
        first, st = parse_md(tmp, doc, anchor, first)
        for k in total:
            total[k] += st[k]
    tmp.unlink(missing_ok=True)

    # ⑦ 正文页码：阿拉伯数字，从 1 开始（整篇正文+参考文献+附录+致谢同一分节）
    for old in anchor.findall(qn("w:pgNumType")):
        anchor.remove(old)
    pg = OxmlElement("w:pgNumType")
    pg.set(qn("w:fmt"), "decimal")
    pg.set(qn("w:start"), "1")
    anchor.append(pg)

    # 目录分节页码：罗马数字（旧版缺 fmt，Word 默认按十进制，与正文重号）
    toc_pPr = paras[37]._element.find(qn("w:pPr"))
    toc_sect = toc_pPr.find(qn("w:sectPr")) if toc_pPr is not None else None
    if toc_sect is not None:
        for old_pg in toc_sect.findall(qn("w:pgNumType")):
            toc_sect.remove(old_pg)
        tpg = OxmlElement("w:pgNumType")
        tpg.set(qn("w:fmt"), "upperRoman")
        tpg.set(qn("w:start"), "1")
        toc_sect.append(tpg)

    enable_update_fields(doc)

    # 参考文献：悬挂缩进（模板样例为 -21.25 pt）
    for p in doc.paragraphs:
        if re.match(r"^\[\d+\]", p.text.strip()):
            pf = p.paragraph_format
            pf.left_indent = Pt(21.25)
            pf.first_line_indent = Pt(-21.25)

    # 致谢日期右对齐
    for p in doc.paragraphs:
        if p.text.strip() in ("2026 年 12 月", "2026年12月"):
            pf = p.paragraph_format
            pf.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            pf.first_line_indent = Pt(0)

    # ⑨ 页眉去掉模板批注“（小五宋体）”
    for s in doc.sections:
        for hp in list(s.header.paragraphs):
            for r in hp.runs:
                if r.text and "（小五宋体）" in r.text:
                    r.text = r.text.replace("（小五宋体）", "")
    doc.save(str(OUT))
    print(f"已生成: {OUT.name}")
    print(f"  章/节/段标题 {total['head']} 个, 图 {total['fig']} 张, 表 {total['tab']} 个, 正文段落 {total['para']} 段")
    text_len = sum(len(p.text) for p in Document(str(OUT)).paragraphs)
    print(f"  总字符数约 {text_len:,}")


if __name__ == "__main__":
    main()
