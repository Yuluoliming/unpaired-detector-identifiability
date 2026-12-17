# -*- coding: utf-8 -*-
"""L2+L3 merge, mechanical ranking and quota-based cut to <=400 candidates.

Inputs : lit/raw/l2_merged.json (wave 1), lit/raw/l2b_merged.json (wave 2),
         lit/raw/l3_citers.json (forward citations), lit/seeds_raw.json (9 seeds)
Output : lit/raw/candid_pool.json, lit/candidates.csv, lit/raw/merge_stats.json

Rules (also written into docs/T2_STATUS.md):
  * blacklist of clearly off-topic primary categories;
  * physics gate: hep-family primaries pass; other primaries must mention a
    particle-physics term in title or abstract;
  * per-topic score = term weights (title x2.5, abstract x1) + bonuses
    (HEP category, repeated query hits, citation anchors, core-object words);
  * each record is assigned to its best-scoring topic; each topic fills its own
    quota from its own ranking, so a global cut cannot starve a small topic;
  * the nine seeds get a fixed bonus so they always survive the cut.
"""
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lit_api as api

QUOTA = {"C1": 105, "C2": 45, "C3": 75, "C4": 60, "C5": 32, "C6": 30, "C7": 45}
EXTRA = 20
SEED_BONUS = 6.0
CAP = 400
# the nine seeds, resolved by L1 (FlashSim has no arXiv version)
SEED_IDS = ("2101.08944", "INSPIRE:2785026", "1911.09107", "2303.08797",
            "2603.20903", "2602.24282", "1208.3710", "1804.04528", "2212.07338")
ML_MARKERS = ("neural", "machine learning", "generative", "diffusion", "normalizing flow",
              "flow matching", "network", "training", "learn", "deep learn", "classifier", "regression")
SUSY_MARKERS = ("supersymmetr", "naturalness", "hierarchy problem",
                "little hierarchy", "gauge hierarchy", "fine-tuning problem")

BLACKLIST = ("cs.CV", "cs.CL", "cs.RO", "cs.SD", "cs.AI", "cs.IR", "cs.MM",
             "eess.AS", "eess.IV", "eess.SP", "q-bio", "q-fin", "econ",
             "astro-ph", "cond-mat", "stat.AP", "stat.CO", "math.NA", "nlin",
             "physics.flu-dyn", "physics.geo-ph", "physics.ao-ph", "physics.plasm-ph",
             "physics.optics", "physics.chem-ph", "physics.bio-ph", "physics.med-ph",
             "physics.ed-ph", "physics.soc-ph", "physics.pop-ph", "physics.hist-ph")
HEP_FAMILY = ("hep-ex", "hep-ph", "hep-th", "physics.data-an", "physics.ins-det",
              "nucl-ex", "nucl-th", "physics.acc-ph")
PHYS_WORDS = ("particle", "collider", "high energy physics", "hep", "lhc",
              "cms", "atlas", "calorimeter", "muon", "unfolding", "hadron",
              "lepton", "shower", "jet", "detector", "event-level", "fast simulation")

TERMS = {
    "C1": {"fast simulation": 3, "detector simulation": 3, "atlfast": 3, "delphes": 2,
           "geant4": 2, "normalizing flow": 2, "flow matching": 2, "diffusion": 1.5,
           "generative": 1.5, "object-level": 2.5, "calorimeter": 1.5, "muon": 2,
           "track": 1, "lepton": 1.5, "parametrization": 1.5, "surrogate": 1.5,
           "end-to-end": 1.5, "sampling": 0.8, "response": 1.5},
    "C2": {"calibration": 2, "momentum scale": 3, "resolution": 2, "j/psi": 2,
           "z boson": 1.5, "line shape": 2, "in situ": 1.5, "muon": 1,
           "scale factor": 1.5, "alignment": 1, "detector effects": 1.5,
           "energy scale": 1.5, "kinematic fit": 1.5, "efficiency": 1,
           "tag and probe": 2.5},
    "C3": {"domain adaptation": 3, "unfolding": 2.5, "optimal transport": 2,
           "unpaired": 2.5, "simulation-to-data": 3, "reweighting": 2, "morphing": 2.5,
           "data-driven": 1.5, "correction": 1.5, "inverse problem": 1.5,
           "cyclegan": 2, "refining simulation": 2.5, "chained": 1.5,
           "domain shift": 2},
    "C4": {"normalizing flow": 2.5, "flow matching": 2, "interpolant": 2.5,
           "density estimation": 2, "mixture density": 2, "conditional": 1.2,
           "diffusion": 1.2, "generative": 1, "heavy-tail": 2, "tabular": 1.5,
           "calibrated": 1, "fast sampling": 1.5, "jet": 1.2, "calorimeter": 1.2,
           "detector": 1, "sampling": 0.8},
    "C5": {"identifiability": 3, "deconvolution": 2.5, "measurement error": 2.5,
           "bias": 1, "prior": 1, "unfolding": 2, "model misspecification": 2.5,
           "unknown error": 2, "model dependence": 2},
    "C6": {"fine-tuning": 2, "fine-tune": 2, "moment matching": 2.5, "moment": 1,
           "constraint": 1.5, "constrained": 1.5, "regularization": 1,
           "elastic weight": 2, "fisher": 1.5, "summary statistics": 2,
           "calibration": 1.5, "auxiliary": 1.5, "anchoring": 2, "prior": 1,
           "data-driven": 1, "unfolding": 1.5},
    "C7": {"validation": 1, "two-sample": 2.5, "classifier": 1, "coverage": 1.5,
           "closure": 1.5, "frechet": 2.5, "fréchet": 2.5, "diagnostics": 1.5,
           "evaluating generative": 2.5, "goodness-of-fit": 2, "precision": 0.8,
           "calibration": 0.8, "jet": 1, "fast simulation": 1.5},
}
CORE = {"muon": 3, "track": 1.5, "lepton": 2, "response": 2, "calibration": 2,
        "unfolding": 2, "object-level": 2, "fast simulation": 2.5}


def passes_gate(rec):
    cat = rec.get("primary_category") or ""
    if any(cat.startswith(b) for b in BLACKLIST):
        return False, "blacklist"
    if cat.startswith(HEP_FAMILY):
        return True, ""
    text = ((rec.get("title") or "") + " " + (rec.get("abstract") or "")).lower()
    if any(w in text for w in PHYS_WORDS):
        return True, ""
    return False, "no_physics_context"


def score(rec):
    title = (rec["title"] or "").lower()
    abstract = (rec.get("abstract") or "").lower()
    per = {}
    for topic, terms in TERMS.items():
        t = a = 0.0
        for term, w in terms.items():
            if term in title:
                t += w
            elif term in abstract:
                a += w
        per[topic] = round(t * 2.5 + a, 2)
    cat = rec.get("primary_category") or ""
    bonus = 1.0 if cat.startswith(HEP_FAMILY) else 0.0
    if cat in ("physics.data-an", "stat.ML", "stat.ME", "cs.LG", "math.ST"):
        bonus += 0.8
    bonus += 0.6 * max(0, len(rec.get("queries") or []) - 1)
    bonus += 1.0 * len(rec.get("anchors") or [])
    if rec.get("is_seed"):
        bonus += SEED_BONUS
    text_all = title + " " + abstract
    if per["C6"] > 0 and not any(m in text_all for m in ML_MARKERS):
        per["C6"] = round(per["C6"] * 0.15, 2)   # phenomenology "fine-tuning", not ML tuning
    if any(m in text_all for m in SUSY_MARKERS):
        # "fine-tuning" in HEP phenomenology means naturalness, not model tuning
        per["C6"] = round(per["C6"] * 0.2, 2)
    core = sum(w for term, w in CORE.items() if term in title)
    best = max(per, key=lambda k: (per[k], k)) if per else ""
    rec["topic_scores"] = per
    rec["primary_topic"] = best
    rec["rank_score"] = round(per[best] + bonus + core, 2)
    return rec


def main():
    waves = []
    for name in ("l2_merged.json", "l2b_merged.json"):
        p = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit\raw", name)
        if os.path.exists(p):
            waves.append((name, json.load(open(p, encoding="utf-8"))))
    l3 = json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit\raw\l3_citers.json", encoding="utf-8"))["records"]
    seeds_raw = json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit\seeds_raw.json", encoding="utf-8"))

    pool, st = {}, {"waves": {n: len(d) for n, d in waves}, "l3_unique": len(l3),
                    "l3_no_abstract": 0, "l3_merged": 0, "blacklist": 0,
                    "gate_failed": 0, "seeds_added": 0}
    for _, d in waves:
        for k, e in d.items():
            if k in pool:
                pool[k]["queries"] += e.get("queries") or []
                pool[k]["topics"] += e.get("topics") or []
            else:
                pool[k] = {"arxiv_id": k, "title": e["title"], "abstract": e["abstract"],
                           "authors": e["authors"], "published": e["published"],
                           "journal_ref": e.get("journal_ref", ""),
                           "primary_category": e.get("primary_category", ""),
                           "queries": list(e.get("queries") or []),
                           "topics": list(e.get("topics") or []),
                           "anchors": [], "source": "关键词检索"}
    for k, e in l3.items():
        if not e.get("has_abstract"):
            st["l3_no_abstract"] += 1
            continue
        if k in pool:
            st["l3_merged"] += 1
            pool[k]["anchors"] = e["anchors"]
            pool[k]["source"] = "关键词检索+引用扩展"
            continue
        pool[k] = {"arxiv_id": k, "title": e["title"], "abstract": e["abstract"],
                   "authors": e.get("arxiv_authors") or e.get("authors") or [],
                   "published": e.get("published", ""),
                   "journal_ref": e.get("journal_ref", ""),
                   "primary_category": e.get("primary_category", ""),
                   "queries": [], "topics": [], "anchors": e["anchors"],
                   "source": "引用扩展"}
    for key, rec in seeds_raw.items():
        arx = rec["seed"]["arxiv"]
        if not arx:
            continue
        if arx in pool:
            pool[arx]["is_seed"] = True
            pool[arx]["source"] = pool[arx]["source"] + "+种子"
            continue
        e = rec["arxiv_record"]
        pool[arx] = {"arxiv_id": arx, "title": e["title"], "abstract": e["abstract"],
                     "authors": e["authors"], "published": e["published"],
                     "journal_ref": e.get("journal_ref", ""),
                     "primary_category": e.get("primary_category", ""),
                     "queries": [], "topics": [], "anchors": [], "source": "种子",
                     "is_seed": True}
        st["seeds_added"] += 1
    # FlashSim has no arXiv version: add it explicitly so the anchor is scored too
    fs = None
    for key, rec in seeds_raw.items():
        if rec["seed"]["key"] == "FlashSim":
            hit = [h for h in rec["inspire_hits"] if h["recid"] == "2785026"][0]
            fs = hit
    if fs:
        pool["INSPIRE:2785026"] = {
            "arxiv_id": "INSPIRE:2785026", "title": fs["title"],
            "abstract": FLASHSIM_ABSTRACT, "authors": fs["authors"],
            "published": "2024-01-01", "journal_ref": fs["journal_ref"],
            "primary_category": "hep-ex", "queries": [], "topics": [],
            "anchors": [], "source": "种子", "is_seed": True}

    ok = []
    for k, rec in pool.items():
        if k in SEED_IDS:   # seeds are the project's verified anchors, never gated out
            ok.append(score(rec))
            continue
        good, why = passes_gate(rec)
        if not good:
            st["blacklist" if why == "blacklist" else "gate_failed"] += 1
            continue
        ok.append(score(rec))
    st["after_gate"] = len(ok)

    # the nine seeds always enter the pool
    final, chosen = [], set()
    for rec in ok:
        if rec["arxiv_id"] in SEED_IDS and rec["arxiv_id"] not in chosen:
            chosen.add(rec["arxiv_id"])
            final.append(rec)
    st["seeds_forced"] = len(final)

    buckets = {t: [] for t in QUOTA}
    for rec in ok:
        buckets.setdefault(rec["primary_topic"], []).append(rec)
    for t, k in QUOTA.items():
        for r in sorted(buckets.get(t, []), key=lambda r: -r["rank_score"])[:k]:
            if r["arxiv_id"] not in chosen:
                chosen.add(r["arxiv_id"])
                final.append(r)
    st["after_quota"] = len(final)
    leftover = sorted([r for r in ok if r["arxiv_id"] not in chosen], key=lambda r: -r["rank_score"])
    room = max(0, CAP - len(final))
    take = min(EXTRA, room, len(leftover))
    for r in leftover[:take]:
        chosen.add(r["arxiv_id"])
        final.append(r)
    st["extra_backfill"] = take
    final.sort(key=lambda r: (-r["rank_score"], r["arxiv_id"]))
    for i, r in enumerate(final, 1):
        r["pid"] = "P%03d" % i

    st["candidate_pool"] = len(final)
    st["topic_hist"] = {t: sum(1 for r in final if r["primary_topic"] == t) for t in QUOTA}
    st["source_hist"] = {}
    for r in final:
        st["source_hist"][r["source"]] = st["source_hist"].get(r["source"], 0) + 1
    yrs = {}
    for r in final:
        y = (r["published"] or "")[:4]
        yrs[y] = yrs.get(y, 0) + 1
    st["year_hist"] = dict(sorted(yrs.items()))

    with open(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit\raw\candid_pool.json", "w", encoding="utf-8") as f:
        json.dump(final, f, ensure_ascii=False, indent=1)
    with open(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit\raw\merge_stats.json", "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False, indent=1)
    with open(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit\candidates.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["编号", "arXiv", "标题", "第一作者", "年份", "期刊或会议", "类别", "主题", "来源"])
        for r in final:
            w.writerow([r["pid"], r["arxiv_id"], r["title"], (r["authors"] or [""])[0],
                        (r["published"] or "")[:4], r["journal_ref"] or "arXiv preprint",
                        r["primary_category"], r["primary_topic"], r["source"]])
    print(json.dumps(st, ensure_ascii=False, indent=1))
    for t in QUOTA:
        print("\n== %s ==" % t)
        for r in sorted([x for x in final if x["primary_topic"] == t],
                        key=lambda x: -x["rank_score"])[:10]:
            print("  %-6s %-6s %s" % (r["pid"], r["rank_score"], r["title"][:94]))


FLASHSIM_ABSTRACT = (
    "End-to-end deep learning based fast simulation of the CMS detector. A generative "
    "adversarial network is trained on real particle gun muon samples in the CMS Phase-2 "
    "detector to learn the detector response for single muons, and the learned response is "
    "used as the core of an end-to-end framework that replaces the full Geant4 simulation.")

if __name__ == "__main__":
    main()
