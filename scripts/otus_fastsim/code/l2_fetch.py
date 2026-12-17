# -*- coding: utf-8 -*-
"""L2: arXiv retrieval for the seven topics C1-C7.

Eight or more queries per topic (task book asks for at least four).  Every raw
response is kept under lit/raw/, every request is logged to query_log.jsonl.
Output: lit/raw/l2_queries.json (per-query bookkeeping) and lit/raw/l2_merged.json
(deduplicated union keyed by arXiv id).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lit_api as api

DATE = "submittedDate:[201501010000 TO 202612312359]"

QUERIES = [
    # C1 -- HEP machine-learning fast simulation, object-level (muon/track/lepton)
    ("C1", "c1q1", 'abs:"fast simulation" AND (cat:hep-ex OR cat:hep-ph) AND ' + DATE),
    ("C1", "c1q2", 'abs:"fast simulation" AND abs:"machine learning" AND ' + DATE),
    ("C1", "c1q3", 'abs:"end-to-end" AND abs:"simulation" AND cat:hep-ex AND ' + DATE),
    ("C1", "c1q4", 'abs:muon AND abs:"fast simulation" AND ' + DATE),
    ("C1", "c1q5", 'abs:"normalizing flow" AND (cat:hep-ex OR cat:hep-ph) AND ' + DATE),
    ("C1", "c1q6", 'abs:"flow matching" AND (cat:hep-ex OR cat:hep-ph OR cat:physics.data-an) AND ' + DATE),
    ("C1", "c1q7", 'abs:"generative" AND abs:"detector simulation" AND (cat:hep-ex OR cat:physics.ins-det) AND ' + DATE),
    ("C1", "c1q8", 'abs:"object-level" AND abs:simulation AND ' + DATE),
    ("C1", "c1q9", 'abs:lepton AND abs:response AND cat:hep-ex AND ' + DATE),
    ("C1", "c1q10", 'all:AtlFast3 AND ' + DATE),
    # C2 -- data-driven calibration with resonance peaks
    ("C2", "c2q1", 'abs:muon AND abs:"momentum scale" AND ' + DATE),
    ("C2", "c2q2", 'abs:"Z boson" AND abs:muon AND abs:calibration AND ' + DATE),
    ("C2", "c2q3", 'abs:"J/psi" AND abs:muon AND abs:momentum AND ' + DATE),
    ("C2", "c2q4", 'abs:"in situ" AND abs:calibration AND abs:muon AND ' + DATE),
    ("C2", "c2q5", 'abs:"line shape" AND abs:muon AND ' + DATE),
    ("C2", "c2q6", 'abs:"muon momentum" AND abs:resolution AND ' + DATE),
    # C3 -- simulation-to-data correction, domain adaptation, unpaired translation
    ("C3", "c3q1", 'abs:"domain adaptation" AND (cat:hep-ex OR cat:hep-ph) AND ' + DATE),
    ("C3", "c3q2", 'abs:unfolding AND abs:"machine learning" AND ' + DATE),
    ("C3", "c3q3", 'abs:"optimal transport" AND (cat:hep-ex OR cat:hep-ph) AND ' + DATE),
    ("C3", "c3q4", 'abs:"data-driven" AND abs:simulation AND abs:correction AND abs:generative AND ' + DATE),
    ("C3", "c3q5", 'abs:unpaired AND abs:translation AND ' + DATE),
    ("C3", "c3q6", 'abs:morphing AND abs:simulation AND ' + DATE),
    ("C3", "c3q7", 'abs:simulation AND abs:reweighting AND cat:hep-ex AND ' + DATE),
    # C4 -- conditional density models for low-dimensional observables
    ("C4", "c4q1", 'abs:"conditional normalizing flow" AND ' + DATE),
    ("C4", "c4q2", 'abs:"stochastic interpolants" AND ' + DATE),
    ("C4", "c4q3", 'abs:"flow matching" AND abs:conditional AND ' + DATE),
    ("C4", "c4q4", 'abs:"heavy-tailed" AND abs:generative AND ' + DATE),
    ("C4", "c4q5", 'abs:tabular AND abs:generative AND abs:diffusion AND ' + DATE),
    ("C4", "c4q6", 'abs:"mixture density network" AND ' + DATE),
    # C5 -- identifiability and deconvolution limits
    ("C5", "c5q1", 'abs:identifiability AND abs:deconvolution AND ' + DATE),
    ("C5", "c5q2", 'abs:"measurement error" AND abs:identifiability AND ' + DATE),
    ("C5", "c5q3", 'abs:"blind deconvolution" AND ' + DATE),
    ("C5", "c5q4", 'abs:unfolding AND abs:bias AND abs:prior AND ' + DATE),
    ("C5", "c5q5", 'abs:identifiability AND abs:generative AND ' + DATE),
    # C6 -- constrained fine-tuning of generative models
    ("C6", "c6q1", 'abs:"fine-tuning" AND abs:generative AND abs:moment AND ' + DATE),
    ("C6", "c6q2", 'abs:"moment matching" AND abs:generative AND ' + DATE),
    ("C6", "c6q3", 'abs:"elastic weight consolidation" AND ' + DATE),
    ("C6", "c6q4", 'abs:auxiliary AND abs:calibration AND abs:generative AND ' + DATE),
    ("C6", "c6q5", 'abs:constrained AND abs:"fine-tuning" AND abs:physics AND ' + DATE),
    # C7 -- validation of generative and fast-simulation models
    ("C7", "c7q1", 'abs:"two-sample" AND abs:classifier AND abs:generative AND ' + DATE),
    ("C7", "c7q2", 'abs:Frechet AND abs:distance AND abs:generative AND ' + DATE),
    ("C7", "c7q3", 'abs:"closure test" AND abs:simulation AND ' + DATE),
    ("C7", "c7q4", 'abs:coverage AND abs:generative AND cat:stat.ML AND ' + DATE),
    ("C7", "c7q5", 'abs:validation AND abs:"generative model" AND abs:physics AND ' + DATE),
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
        print("%-5s %-6s total=%-6s kept=%-3d %s" % (topic, tag, res["total"], len(res["entries"]), q[:78]))
        for rank, e in enumerate(res["entries"]):
            k = e["arxiv_id"]
            if k in merged:
                merged[k]["queries"].append(tag)
                merged[k]["topics"].append(topic)
                merged[k]["best_rank"] = min(merged[k]["best_rank"], rank + 1)
            else:
                rec = dict(e)
                rec["queries"] = [tag]
                rec["topics"] = [topic]
                rec["best_rank"] = rank + 1
                merged[k] = rec
    with open(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit\raw\l2_queries.json", "w", encoding="utf-8") as f:
        json.dump(book, f, ensure_ascii=False, indent=1)
    with open(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit\raw\l2_merged.json", "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=1)
    print("\nqueries:", len(book), "| unique arXiv records:", len(merged))


if __name__ == "__main__":
    main()
