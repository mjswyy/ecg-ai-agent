"""从渲染后的 PDF 提取标题页码，生成 _toc_map.json（配合 build_thesis.py 生成带页码的目录）。

用法：python toc_map.py [docx] [pdf]
"""
import json
import sys
from pathlib import Path

import docx
import pypdf

HERE = Path(__file__).resolve().parent
DOCX = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "面向心电图分析的情境感知与自主交互学习AIAgent-结题论文.docx"
PDF = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "_预览.pdf"
MAP = HERE / "_toc_map.json"

d = docx.Document(str(DOCX))
heads = [(int(p.style.name[-1]), p.text.strip()) for p in d.paragraphs
         if p.style.name in ("Heading 1", "Heading 2", "Heading 3") and p.text.strip()]

r = pypdf.PdfReader(str(PDF))
pages = [[ln.strip() for ln in (pg.extract_text() or "").splitlines()] for pg in r.pages]

entries, page_i = [], 0
for level, text in heads:
    found = next((i for i in range(page_i, len(pages)) if text in pages[i]), None)
    if found is None:
        print("  [未定位]", text)
        entries.append([level, text, "-"])
        continue
    page_i = found
    entries.append([level, text, found + 1])

first = next((e for e in entries if e[0] == 1 and e[2] != "-"), None)
offset = (first[2] - 1) if first else 0
for e in entries:
    if isinstance(e[2], int):
        e[2] -= offset

MAP.write_text(json.dumps(entries, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"偏移 {offset}，条目 {len(entries)}，首条 {entries[0]}，末条 {entries[-1]}")
