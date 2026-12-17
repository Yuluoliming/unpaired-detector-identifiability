# -*- coding: utf-8 -*-
"""L5 material gathering: download each core paper from arXiv and extract text.

Input : lit/core_list.json  [{pid, arxiv_id, title}]
Output: lit/raw/pdf/<id>.pdf, lit/raw/txt/<id>.txt, lit/raw/txt/_index.json

PDF is preferred (task book R3 allows arXiv HTML or PDF).  Downloads are paced
through lit_api.fetch, so the arXiv 3 s rule also holds here.
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lit_api as api

TXT = r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit\raw\txt"


def pdf_text(data):
    import fitz  # pymupdf
    doc = fitz.open(stream=data, filetype="pdf")
    parts = []
    for page in doc:
        parts.append(page.get_text("text"))
    return "\n".join(parts), doc.page_count


def html_text(data):
    raw = data.decode("utf-8", "ignore")
    raw = re.sub(r"(?is)<(script|style).*?</\1>", " ", raw)
    raw = re.sub(r"(?s)<[^>]+>", " ", raw)
    raw = re.sub(r"&nbsp;?", " ", raw)
    raw = re.sub(r"&amp;", "&", raw)
    return re.sub(r"[ \t]+", " ", raw)


def main():
    items = json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit\core_list.json", encoding="utf-8"))
    os.makedirs(TXT, exist_ok=True)
    index = []
    for it in items:
        aid = it["arxiv_id"]
        out_txt = os.path.join(TXT, aid + ".txt")
        row = {"pid": it["pid"], "arxiv_id": aid, "title": it["title"]}
        if os.path.exists(out_txt) and os.path.getsize(out_txt) > 2000:
            row.update({"status": "cached", "chars": os.path.getsize(out_txt)})
            index.append(row)
            print("%-6s %-12s cached (%d bytes)" % (it["pid"], aid, os.path.getsize(out_txt)))
            continue
        text, how = "", ""
        try:
            data, cached = api.fetch("http://export.arxiv.org/pdf/" + aid, "arxiv",
                                     "pdf_%s.pdf" % aid)
            text, pages = pdf_text(data)
            how = "pdf"
        except Exception as exc:  # noqa: BLE001
            print("  pdf failed for %s: %s" % (aid, exc))
        if len(text) < 2000:
            try:
                data, _ = api.fetch("https://ar5iv.labs.arxiv.org/html/" + aid, "arxiv",
                                    "ar5iv_%s.html" % aid)
                text = html_text(data)
                how = "ar5iv-html"
            except Exception as exc:  # noqa: BLE001
                print("  html failed for %s: %s" % (aid, exc))
        if len(text) < 2000:
            row.update({"status": "FAILED", "chars": len(text)})
        else:
            with open(out_txt, "w", encoding="utf-8") as f:
                f.write(text)
            row.update({"status": how, "chars": len(text)})
        index.append(row)
        print("%-6s %-12s %-10s %d chars" % (it["pid"], aid, row["status"], row["chars"]))
    with open(os.path.join(TXT, "_index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=1)
    bad = [r for r in index if r["status"] == "FAILED"]
    print("\ndone: %d ok / %d failed" % (len(index) - len(bad), len(bad)))
    for b in bad:
        print("  FAILED", b["pid"], b["arxiv_id"])


if __name__ == "__main__":
    main()
