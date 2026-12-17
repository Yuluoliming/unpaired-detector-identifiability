# -*- coding: utf-8 -*-
"""L3: forward-citation expansion on INSPIRE for the four anchor works.

OTUS (1842430), FlashSim (2785026), OmniFold (1766424), Rochester (1128257).
At most 100 citing records per anchor, sorted by citation count.  Citing records
without an arXiv id are dropped, because L4 scores abstracts only and arXiv is
the only API here that serves abstracts.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lit_api as api

ANCHORS = [
    ("OTUS", "1842430"),
    ("FlashSim", "2785026"),
    ("OmniFold", "1766424"),
    ("Rochester", "1128257"),
]


def main():
    keep, book = {}, []
    for name, recid in ANCHORS:
        res = api.inspire_citations(recid, size=100, sort="mostcited", tag="cit_" + recid)
        hits = res.get("hits", {}).get("hits", [])
        total = res.get("hits", {}).get("total", 0)
        n_arxiv = 0
        for h in hits:
            r = api.inspire_norm(h)
            if not r["arxiv_id"]:
                continue
            n_arxiv += 1
            k = r["arxiv_id"]
            if k in keep:
                keep[k]["anchors"].append(name)
                continue
            keep[k] = {"arxiv_id": k, "title": r["title"], "authors": r["authors"],
                       "journal_ref": r["journal_ref"], "year": r["year"],
                       "citation_count": r["citation_count"],
                       "recid": r["recid"], "anchors": [name]}
        book.append({"anchor": name, "recid": recid, "total_citing": total,
                     "fetched": len(hits), "with_arxiv": n_arxiv,
                     "raw": "ins_cit_%s.json" % recid})
        print("%-10s recid=%-8s citing_total=%-6s fetched=%-3d with_arxiv=%-3d" % (
            name, recid, total, len(hits), n_arxiv))
    # fetch arXiv abstracts in batches of 100 (R2: <=100 ids per request)
    ids = sorted(keep.keys())
    batched = {}
    for i in range(0, len(ids), 100):
        chunk = ids[i:i + 100]
        try:
            res = api.arxiv_by_id(",".join(chunk), tag="l3_b%d" % (i // 100))
        except Exception as exc:  # noqa: BLE001
            print("arXiv batch failed:", exc)
            continue
        for e in res["entries"]:
            batched[e["arxiv_id"]] = e
        print("arXiv batch %d: asked %d got %d" % (i // 100, len(chunk), len(res["entries"])))
    for k, rec in keep.items():
        e = batched.get(k)
        rec["has_abstract"] = bool(e)
        if e:
            rec["abstract"] = e["abstract"]
            rec["published"] = e["published"]
            rec["primary_category"] = e["primary_category"]
            rec["categories"] = e["categories"]
            rec["arxiv_authors"] = e["authors"]
            if not rec["journal_ref"]:
                rec["journal_ref"] = e["journal_ref"]
    with open(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit\raw\l3_citers.json", "w", encoding="utf-8") as f:
        json.dump({"book": book, "records": keep}, f, ensure_ascii=False, indent=1)
    print("\nunique citing arXiv records:", len(keep),
          "| with abstract:", sum(1 for r in keep.values() if r["has_abstract"]))


if __name__ == "__main__":
    main()
