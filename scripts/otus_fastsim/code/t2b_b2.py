# -*- coding: utf-8 -*-
"""T2b B2: five-theme searches (arXiv + INSPIRE), save normalized hits per theme."""
import json, os, re, sys, time
sys.path.insert(0, os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code"))
import t2b_api as A, lit_api

THEMES = {
 "S1": [
  ("arxiv", 'all:"muon momentum scale"'),
  ("arxiv", 'all:"muon momentum calibration"'),
  ("arxiv", 'all:"sagitta bias"'),
  ("arxiv", 'all:"curvature bias" AND all:muon'),
  ("arxiv", 'abs:"J/psi" AND abs:muon AND abs:"momentum scale"'),
  ("arxiv", 'all:"W-like" AND all:"Z boson mass"'),
  ("arxiv", 'all:"muon resolution" AND all:calibration'),
  ("arxiv", 'all:"muon scale" AND all:resolution AND all:LHC'),
  ("arxiv", 'all:Upsilon AND all:muon AND all:calibration'),
  ("inspire", 'title "muon momentum scale"'),
  ("inspire", 'title "muon momentum calibration"'),
  ("inspire", 'title "sagitta bias"'),
  ("inspire", 'title "curvature bias"'),
  ("inspire", 'title "muon resolution" and title calibration'),
  ("inspire", 'title "W-like"'),
  ("inspire", 'title "Z boson mass" and title dimuon'),
  ("inspire", 'title "J/psi" and title muon and title "momentum scale"'),
  ("inspire", 'title Upsilon and title muon and title calibration'),
  ("inspire", 'title muon and title scale and title resolution'),
 ],
 "S2": [
  ("arxiv", 'all:"fast simulation" AND all:correction'),
  ("arxiv", 'all:"data-driven" AND all:correction AND all:"detector simulation"'),
  ("arxiv", 'all:morphing AND all:"normalizing flow"'),
  ("arxiv", 'all:reweighting AND all:generative AND all:simulation'),
  ("arxiv", 'all:calibration AND all:generative AND all:detector'),
  ("arxiv", 'all:unfolding AND all:OmniFold'),
  ("arxiv", 'all:conditional AND all:"normalizing flow" AND all:detector'),
  ("arxiv", 'all:"fast simulation" AND all:generative AND all:calorimeter'),
  ("arxiv", 'all:parameterized AND all:"detector response"'),
  ("inspire", 'title "fast simulation" and title correction'),
  ("inspire", 'title morphing and title "normalizing flow"'),
  ("inspire", 'title unfolding and title "machine learning"'),
  ("inspire", 'title "data-driven" and title simulation'),
  ("inspire", 'title generative and title "detector simulation"'),
  ("inspire", 'title reweighting and title simulation'),
  ("inspire", 'title "flows for flows"'),
  ("inspire", 'title "chained quantile morphing"'),
  ("inspire", 'title calibration and title generative'),
  ("inspire", 'title "fast simulation" and title generative'),
 ],
 "S3": [
  ("arxiv", 'all:sloppiness'),
  ("arxiv", 'all:"practical identifiability"'),
  ("arxiv", 'all:"structural identifiability"'),
  ("arxiv", 'all:"profile likelihood" AND all:identifiability'),
  ("arxiv", 'all:"catastrophic forgetting"'),
  ("arxiv", 'all:"elastic weight consolidation"'),
  ("arxiv", 'all:"parameter identifiability" AND all:"neural network"'),
  ("arxiv", 'all:"Fisher information" AND all:"continual learning"'),
  ("arxiv", 'all:"sloppy models"'),
  ("arxiv", 'all:"model manifold" AND all:identifiability'),
  ("inspire", 'title sloppiness'),
  ("inspire", 'title identifiability'),
  ("inspire", 'title "profile likelihood"'),
  ("inspire", 'title "sloppy"'),
  ("inspire", 'title "model manifold"'),
 ],
 "S4": [
  ("arxiv", 'all:"muon momentum" AND all:correction'),
  ("arxiv", 'all:"muon scale" AND all:systematic'),
  ("arxiv", 'all:"muon resolution" AND all:analysis'),
  ("arxiv", 'all:dimuon AND all:calibration'),
  ("arxiv", 'all:"Z boson" AND all:dimuon AND all:calibration'),
  ("arxiv", 'all:"J/psi" AND all:dimuon AND all:calibration'),
  ("arxiv", 'all:muon AND all:unfolding'),
  ("arxiv", 'all:"lepton momentum" AND all:calibration'),
  ("arxiv", 'all:muon AND all:"scale factor" AND all:analysis'),
  ("arxiv", 'all:track AND all:"momentum scale" AND all:calibration'),
  ("inspire", 'title "muon momentum" and title correction'),
  ("inspire", 'title muon and title scale and title systematic'),
  ("inspire", 'title dimuon and title calibration'),
  ("inspire", 'title "Z boson" and title dimuon'),
  ("inspire", 'title "J/psi" and title dimuon'),
  ("inspire", 'title muon and title unfolding'),
  ("inspire", 'title lepton and title momentum and title calibration'),
  ("inspire", 'title track and title "momentum scale"'),
 ],
 "S5": [
  ("arxiv", 'all:"fast simulation" AND all:muon'),
  ("arxiv", 'all:"fast simulation" AND all:tracking'),
  ("arxiv", 'all:generative AND all:"detector simulation" AND all:muon'),
  ("arxiv", 'all:surrogate AND all:"detector simulation"'),
  ("arxiv", 'all:benchmark AND all:"fast simulation" AND all:"high energy physics"'),
  ("arxiv", 'all:muon AND all:generative AND all:simulation'),
  ("arxiv", 'all:tracking AND all:generative AND all:detector'),
  ("arxiv", 'all:"fast simulation" AND all:"machine learning" AND all:LHC'),
  ("inspire", 'title "fast simulation" and title muon'),
  ("inspire", 'title "fast simulation" and title tracking'),
  ("inspire", 'title surrogate and title detector'),
  ("inspire", 'title generative and title "detector simulation"'),
  ("inspire", 'title benchmark and title "fast simulation"'),
  ("inspire", 'title muon and title simulation and title "machine learning"'),
 ],
}

def abstract_of(hit):
    md = hit.get("metadata", {})
    for a in (md.get("abstracts") or []):
        v = a.get("value")
        if v: return " ".join(v.split())
    return ""

out={}
for theme, qs in THEMES.items():
    items=[]; stats=[]
    for i,(kind,q) in enumerate(qs):
        tag="t2b_%s_%s%d" % (theme.lower(), "a" if kind=="arxiv" else "i", i)
        try:
            if kind=="arxiv":
                r=lit_api.arxiv_query(q, max_results=50, tag=tag)
                n=r["total"]; got=len(r["entries"])
                for e in r["entries"]:
                    items.append({"src":"arxiv","theme":theme,"q":q,"id":e["arxiv_id"],"title":e["title"],
                                  "authors":e["authors"],"year":(e["published"] or "")[:4],
                                  "journal":e.get("journal_ref",""),"doi":e.get("doi",""),
                                  "abstract":e["abstract"],"cats":e.get("categories",[])})
            else:
                r=lit_api.inspire_query(q, size=50, tag=tag)
                n=r["hits"].get("total",0); got=len(r["hits"].get("hits",[]))
                for h in r["hits"].get("hits",[]):
                    x=lit_api.inspire_norm(h)
                    items.append({"src":"inspire","theme":theme,"q":q,"id":x["recid"],"title":x["title"],
                                  "authors":x["authors"],"year":x["year"] or (x["earliest_date"][:4] if x["earliest_date"] else ""),
                                  "journal":x["journal_ref"],"doi":(x["dois"][0] if x["dois"] else ""),
                                  "arxiv":x["arxiv_id"],"abstract":abstract_of(h),"cats":[]})
            stats.append({"theme":theme,"kind":kind,"query":q,"total":n,"returned":got})
            print(theme,kind,got,"/",n,"|",q[:70], flush=True)
        except Exception as exc:
            stats.append({"theme":theme,"kind":kind,"query":q,"error":str(exc)})
            print("ERR",theme,q,exc, flush=True)
    out[theme]={"items":items,"stats":stats}
    print("THEME",theme,"items",len(items), flush=True)

A.save("b2_results.json", out)
print("saved b2_results.json")
