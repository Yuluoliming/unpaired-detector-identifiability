# -*- coding: utf-8 -*-
"""Quick diagnostics on the merged L2 pool (no network)."""
import json, os, re, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lit_api as api
d = json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit\raw\l2_merged.json", encoding="utf-8"))
print("unique:", len(d))
c = collections.Counter((r.get("primary_category") or "?") for r in d.values())
print("primary cats:", c.most_common(18))
PHYS = ("particle","collider","hep","detector","lhc","cms","atlas","jet","muon","calorim",
        "unfold","simulation","physics","event","lepton","hadron","shower","gen-level",
        "fast sim","resonance","track")
def phys(rec):
    t = ((rec.get("title") or "") + " " + (rec.get("abstract") or "")).lower()
    return any(w in t for w in PHYS)
hep_cats = ("hep-ex","hep-ph","physics.data-an","physics.ins-det","nucl-ex","nucl-th","physics.acc-ph")
n_hep = sum(1 for r in d.values() if (r.get("primary_category") or "").startswith(hep_cats))
n_cs_phys = sum(1 for r in d.values() if not (r.get("primary_category") or "").startswith(hep_cats) and phys(r))
print("hep-family:", n_hep, "| non-hep with physics words:", n_cs_phys, "| total kept by gate:", n_hep + n_cs_phys)
yrs = collections.Counter((r.get("published") or "")[:4] for r in d.values())
print("years:", dict(sorted(yrs.items())))
# how many hit >=2 queries
multi = sum(1 for r in d.values() if len(r.get("queries") or []) >= 2)
print("hit >=2 queries:", multi)
