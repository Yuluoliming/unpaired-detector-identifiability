# -*- coding: utf-8 -*-
"""L1: verify the nine seed papers against the arXiv / INSPIRE APIs.

Writes lit/raw/*, lit/seeds_raw.json (full records) and prints a compact table.
seeds.csv is produced separately from the actual records after this run.
"""
import difflib
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lit_api as api


SEEDS = [
    {"n": "S1", "key": "OTUS",
     "title_hint": "Learning to Simulate High Energy Particle Collisions from Unlabeled Data",
     "author_hint": "Howard, Mandt, Whiteson, Yang", "arxiv": "2101.08944",
     "venue_hint": ""},
    {"n": "S2", "key": "FlashSim", "title_hint": "FlashSim",
     "author_hint": "Vaselli et al.", "arxiv": None,
     "venue_hint": "EPJ Web Conf. 295 (2024) 09020"},
    {"n": "S3", "key": "OmniFold",
     "title_hint": "OmniFold: A Method to Simultaneously Unfold All Observables",
     "author_hint": "Andreassen et al.", "arxiv": "1911.09107", "venue_hint": ""},
    {"n": "S4", "key": "StochasticInterpolants",
     "title_hint": "Stochastic Interpolants: A Unifying Framework for Flows and Diffusions",
     "author_hint": "Albergo, Boffi, Vanden-Eijnden", "arxiv": "2303.08797", "venue_hint": ""},
    {"n": "S5", "key": "CraigFaktorNachman", "title_hint": "",
     "author_hint": "Craig, Faktor, Nachman", "arxiv": "2603.20903", "venue_hint": ""},
    {"n": "S6", "key": "AUSSIE", "title_hint": "",
     "author_hint": "AUSSIE collaboration/method", "arxiv": "2602.24282", "venue_hint": ""},
    {"n": "S7", "key": "RochesterCorrection",
     "title_hint": "Extracting muon momentum scale corrections for hadron collider experiments",
     "author_hint": "Bodek et al.", "arxiv": None,
     "venue_hint": "Eur. Phys. J. C 72 (2012) 2194"},
    {"n": "S8", "key": "CMSMuonPerformance",
     "title_hint": "Performance of the CMS muon detector and muon reconstruction with proton-proton collisions at sqrt(s) = 13 TeV",
     "author_hint": "CMS Collaboration", "arxiv": "1804.04528",
     "venue_hint": "JINST 13 (2018) P06015"},
    {"n": "S9", "key": "ATLASMuonCalibration",
     "title_hint": "Muon reconstruction and identification efficiency in ATLAS using the full Run 2 pp collision data set at sqrt(s)=13 TeV",
     "author_hint": "ATLAS Collaboration", "arxiv": "2212.07338",
     "venue_hint": "Eur. Phys. J. C 83 (2023) 686"},
]


def norm(s):
    s = (s or "").lower()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return " ".join(s.split())


def ratio(a, b):
    return round(difflib.SequenceMatcher(None, norm(a), norm(b)).ratio(), 3)


def main():
    out = {}
    for s in SEEDS:
        rec = {"seed": s, "evidence": []}
        if s["arxiv"]:
            parsed = api.arxiv_by_id(s["arxiv"], tag="s" + s["n"][1:])
            rec["evidence"].append({"source": "arxiv:id_list", "n": len(parsed["entries"])})
            if parsed["entries"]:
                e = parsed["entries"][0]
                rec["arxiv_record"] = e
                rec["title_ratio_vs_hint"] = ratio(e["title"], s["title_hint"]) if s["title_hint"] else None
            else:
                rec["arxiv_record"] = None
        # INSPIRE lookup: by arxiv id when present, else by title / author clues
        if s["arxiv"]:
            q = "arxiv:%s" % s["arxiv"]
        elif s["key"] == "FlashSim":
            q = 't "FlashSim"'
        elif s["key"] == "RochesterCorrection":
            q = 'a Bodek, A. and t muon and de 2012'
        else:
            q = "t %s" % s["title_hint"]
        ins = api.inspire_query(q, size=5, tag="s%s" % s["n"][1:])
        hits = ins.get("hits", {}).get("hits", [])
        rec["inspire_query"] = q
        rec["inspire_hits"] = [api.inspire_norm(h) for h in hits]
        for h in rec["inspire_hits"]:
            h["title_ratio_vs_hint"] = ratio(h["title"], s["title_hint"]) if s["title_hint"] else None
        out[s["n"]] = rec
        print("=" * 100)
        print(s["n"], s["key"], "| arXiv hint:", s["arxiv"], "| venue:", s["venue_hint"])
        if rec.get("arxiv_record"):
            e = rec["arxiv_record"]
            print("  arXiv[%s] %s" % (e["arxiv_id"], e["title"][:110]))
            print("    authors:", ", ".join(e["authors"][:6]), "| pub:", e["published"],
                  "| jr:", e["journal_ref"], "| doi:", e["doi"], "| ratio:", rec["title_ratio_vs_hint"])
        else:
            print("  arXiv: NO ENTRY for id", s["arxiv"])
        print("  INSPIRE q=%r -> %d hits (total %s)" % (q, len(hits), ins.get("hits", {}).get("total")))
        for h in rec["inspire_hits"][:5]:
            print("    rec %s | %s | %s | arx=%s | jr=%s | ratio=%s" % (
                h["recid"], h["title"][:95], (h["authors"][:2] or [""])[0][:28],
                h["arxiv_id"], h["journal_ref"][:40], h["title_ratio_vs_hint"]))
    with open(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit\seeds_raw.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("\nwrote lit/seeds_raw.json")


if __name__ == "__main__":
    main()
