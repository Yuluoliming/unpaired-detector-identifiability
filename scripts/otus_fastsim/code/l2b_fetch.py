# -*- coding: utf-8 -*-
"""L2, second wave: HEP-anchored queries for the topics whose first-wave results
were dominated by generic ML noise (C4, C6, C7) plus gap fillers for C1-C3.
Same pacing rules and same raw cache. Writes lit/raw/l2b_queries.json and
lit/raw/l2b_merged.json.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lit_api as api

DATE = "submittedDate:[201501010000 TO 202612312359]"

QUERIES = [
    ("C1", "c1b1", 'abs:muon AND abs:response AND abs:simulation AND ' + DATE),
    ("C1", "c1b2", 'abs:tracking AND abs:"fast simulation" AND ' + DATE),
    ("C1", "c1b3", 'abs:muon AND abs:smearing AND ' + DATE),
    ("C1", "c1b4", 'abs:detector AND abs:"fast simulation" AND abs:generative AND ' + DATE),
    ("C2", "c2b1", 'abs:"tag and probe" AND ' + DATE),
    ("C2", "c2b2", 'abs:muon AND abs:scale AND abs:correction AND cat:hep-ex AND ' + DATE),
    ("C3", "c3b1", 'abs:CycleGAN AND abs:detector AND ' + DATE),
    ("C3", "c3b2", 'abs:simulation AND abs:"domain shift" AND abs:detector AND ' + DATE),
    ("C3", "c3b3", 'abs:simulation AND abs:correction AND abs:data AND cat:hep-ex AND ' + DATE),
    ("C4", "c4b1", 'abs:"normalizing flow" AND (abs:calorimeter OR abs:detector OR abs:"particle physics") AND ' + DATE),
    ("C4", "c4b2", 'abs:"flow matching" AND (abs:detector OR abs:"particle physics" OR abs:jet) AND ' + DATE),
    ("C4", "c4b3", 'abs:diffusion AND abs:particle AND abs:generative AND ' + DATE),
    ("C4", "c4b4", 'abs:"conditional generative" AND abs:"particle physics" AND ' + DATE),
    ("C4", "c4b5", 'abs:"density estimation" AND abs:jet AND ' + DATE),
    ("C4", "c4b6", 'abs:"mixture density" AND abs:particle AND ' + DATE),
    ("C4", "c4b7", 'abs:flow AND abs:jet AND abs:generative AND ' + DATE),
    ("C4", "c4b8", 'abs:"heavy tail" AND abs:"particle physics" AND ' + DATE),
    ("C5", "c5b1", 'abs:identifiability AND abs:physics AND ' + DATE),
    ("C5", "c5b2", 'abs:unfolding AND abs:"prior" AND abs:"model dependence" AND ' + DATE),
    ("C6", "c6b1", 'abs:"fine-tuning" AND abs:simulation AND abs:generative AND ' + DATE),
    ("C6", "c6b2", 'abs:"physics-constrained" AND abs:generative AND abs:data AND ' + DATE),
    ("C6", "c6b3", 'abs:moment AND abs:constraint AND abs:generative AND ' + DATE),
    ("C6", "c6b4", 'abs:unfolding AND abs:prior AND abs:regularization AND ' + DATE),
    ("C6", "c6b5", 'abs:calibrating AND abs:"generative model" AND ' + DATE),
    ("C6", "c6b6", 'abs:"fine-tune" AND abs:simulator AND ' + DATE),
    ("C7", "c7b1", 'abs:"two-sample" AND abs:physics AND ' + DATE),
    ("C7", "c7b2", 'abs:Frechet AND abs:jet AND ' + DATE),
    ("C7", "c7b3", 'abs:evaluating AND abs:generative AND abs:particle AND ' + DATE),
    ("C7", "c7b4", 'abs:diagnostics AND abs:generative AND abs:detector AND ' + DATE),
    ("C7", "c7b5", 'abs:closure AND abs:unfolding AND ' + DATE),
    ("C7", "c7b6", 'abs:precision AND abs:generative AND abs:jet AND ' + DATE),
]


def main():
    book, merged = [], {}
    for topic, tag, q in QUERIES:
        try:
            res = api.arxiv_query(q, max_results=100, tag=tag)
        except Exception as exc:  # noqa: BLE001
            print("FAIL", tag, exc)
            book.append({"topic": topic, "tag": tag, "query": q, "error": str(exc)})
            continue
        book.append({"topic": topic, "tag": tag, "query": q,
                     "total_available": res["total"], "returned": len(res["entries"]),
                     "raw": "arx_%s.xml" % tag})
        print("%-4s %-6s total=%-6s kept=%-3d %s" % (topic, tag, res["total"], len(res["entries"]), q[:74]))
        for rank, e in enumerate(res["entries"], 1):
            k = e["arxiv_id"]
            if k in merged:
                merged[k]["queries"].append(tag)
                merged[k]["topics"].append(topic)
                merged[k]["best_rank"] = min(merged[k]["best_rank"], rank)
            else:
                rec = dict(e)
                rec["queries"] = [tag]
                rec["topics"] = [topic]
                rec["best_rank"] = rank
                merged[k] = rec
    with open(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit\raw\l2b_queries.json", "w", encoding="utf-8") as f:
        json.dump(book, f, ensure_ascii=False, indent=1)
    with open(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit\raw\l2b_merged.json", "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=1)
    print("\nqueries:", len(book), "| unique:", len(merged))


if __name__ == "__main__":
    main()
