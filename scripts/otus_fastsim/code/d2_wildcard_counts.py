# -*- coding: utf-8 -*-
"""D2 补轮：15 个关键词的**通配**命中（`<kw>*`），限定 CMS。

原因：API 的 `q=` 是字面匹配，`DYJetsToLL` 只命中 1 条，`DYJetsToLL*` 命中 188 条。
首轮脚本只在字面命中为 0 时才回退通配，导致覆盖不足。本脚本对全部 15 个关键词统一补一轮通配。
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from opendata_api import search  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEYWORDS = ["DYJetsToLL", "DYToMuMu", "DYToLL", "JPsi", "Jpsi", "JpsiToMuMu",
            "Upsilon", "Psi2S", "BuToJpsiK", "Onia", "MuMu", "reduced NanoAOD",
            "NanoAOD", "DoubleMuParked", "SingleMu"]


def main():
    out = {}
    for kw in KEYWORDS:
        q = kw + "*"
        tag = "kw_%s_wildcard2" % kw.replace(" ", "_")
        r = search({"q": q, "experiment": "CMS", "size": 100}, tag)
        total = r["hits"]["total"]
        top = [{"id": h["id"], "title": h["metadata"]["title"]} for h in r["hits"]["hits"][:5]]
        out[kw] = {"q": q, "total": total, "top5": top, "raw": "search_%s.json" % tag}
        print("%-16s %-20s total=%d" % (kw, q, total))
    with open(os.path.join(r"D:\otus_program_data\otus_fastsim\data_inventory\raw", "D2_wildcard_counts.json"), "w",
              encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
