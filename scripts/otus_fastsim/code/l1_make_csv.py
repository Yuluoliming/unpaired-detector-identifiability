# -*- coding: utf-8 -*-
"""L1 (cont.): build lit/seeds.csv from the records actually returned by the APIs.

Every field below is copied from lit/seeds_raw.json (which holds the parsed API
responses).  No value is typed from memory.
"""
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lit_api as api


# resolution: seed -> (source, record key, verification note)
RES = {
    "S1": ("arxiv", "2101.08944", "arXiv id 与题名、四位作者全部一致"),
    "S2": ("inspire", "2785026", "期刊卷期页与线索完全一致；该文无 arXiv 版本，INSPIRE 记录无 eprint"),
    "S3": ("arxiv", "1911.09107", "arXiv id 与题名一致；作者为 Andreassen, Komiske, Metodiev, Nachman, Thaler"),
    "S4": ("arxiv", "2303.08797", "arXiv id 与题名、三位作者一致；API 未返回期刊信息"),
    "S5": ("arxiv", "2603.20903", "arXiv id 与作者一致；题名由 API 给出（线索未给题名）：Unfolding with a Wasserstein Loss"),
    "S6": ("arxiv", "2602.24282", "arXiv id 有效；摘要正文明确写出 AUSSIE 缩写，作者为 Ore, Plehn（线索'AUSSIE'指方法名而非作者）"),
    "S7": ("inspire", "1128257", "期刊卷期页一致；实际为 Bodek 单作者（线索写 et al.），API 同时给出 arXiv:1208.3710"),
    "S8": ("arxiv", "1804.04528", "arXiv id、期刊卷期页一致"),
    "S9": ("arxiv", "2212.07338", "arXiv id、期刊卷期页一致；线索中的'μ 校准'与该文主题相符"),
}


def main():
    raw = json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit\seeds_raw.json", encoding="utf-8"))
    rows = []
    for key in ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9"]:
        rec = raw[key]
        seed = rec["seed"]
        src, ident, note = RES[key]
        if src == "arxiv":
            e = rec["arxiv_record"]
            title = e["title"]
            authors = "; ".join(e["authors"])
            year = e["published"][:4]
            journal = e["journal_ref"] or "arXiv preprint (API 无期刊信息)"
            if e["journal_ref"]:
                year = e["journal_ref"].split("(")[-1].split(")")[0].strip() or year
            arxiv = e["arxiv_id"]
            recid = ""
            for h in rec["inspire_hits"]:
                if h.get("arxiv_id") == e["arxiv_id"]:
                    recid = h["recid"]
                    break
        else:
            hit = None
            for h in rec["inspire_hits"]:
                if h["recid"] == ident:
                    hit = h
                    break
            title = hit["title"]
            authors = "; ".join(hit["authors"][:20]) + (" (等 %d 人)" % len(hit["authors"]) if len(hit["authors"]) > 20 else "")
            journal = hit["journal_ref"]
            year = journal.split("(")[-1].split(")")[0].strip() if "(" in journal else (hit.get("earliest_date") or "")[:4]
            arxiv = hit["arxiv_id"]
            recid = hit["recid"]
        rows.append({
            "编号": key,
            "标题": title,
            "作者": authors,
            "年份": year,
            "期刊": journal,
            "是否核实": "已核实",
            "arXiv": arxiv,
            "INSPIRE记录号": recid,
            "核实依据": note,
        })
    out = r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit\seeds.csv"
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote", out)
    for r in rows:
        print(r["编号"], "|", r["年份"], "|", r["期刊"][:44], "|", r["arXiv"], "|", r["标题"][:70])
        print("     ", r["作者"][:110])


if __name__ == "__main__":
    main()
