# -*- coding: utf-8 -*-
"""T2b B2 supplement: exact queries required by task book that were not in first pass."""
import json, os, sys
sys.path.insert(0, os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code"))
import t2b_api as A, lit_api

Q = [
 ("S1","arxiv",'all:"muon momentum scale calibration"'),
 ("S1","arxiv",'all:"curvature bias" AND all:"J/psi"'),
 ("S1","arxiv",'all:"momentum scale" AND all:Upsilon AND all:Z'),
 ("S1","arxiv",'all:LHCb AND all:"momentum scale" AND all:calibration'),
 ("S1","arxiv",'all:"muon momentum resolution" AND all:"Run 1"'),
 ("S1","inspire",'title "muon momentum scale calibration"'),
 ("S1","inspire",'title "curvature bias" and title "J/psi"'),
 ("S1","inspire",'title "momentum scale" and title Upsilon and title Z'),
 ("S1","inspire",'title LHCb and title "momentum scale"'),
 ("S1","inspire",'title "muon momentum resolution"'),
 ("S2","arxiv",'all:"fast simulation" AND (all:"data-driven" OR all:calibration OR all:"in situ") AND (all:"normalizing flow" OR all:diffusion OR all:generative)'),
 ("S2","arxiv",'all:"refining simulation"'),
 ("S2","arxiv",'all:"simulation-to-data" AND all:generative'),
 ("S2","arxiv",'all:morphing AND all:simulation AND all:data'),
 ("S2","arxiv",'all:FlashSim'),
 ("S2","inspire",'title "refining simulation"'),
 ("S2","inspire",'title "simulation-to-data"'),
 ("S2","inspire",'title morphing and title simulation and title data'),
 ("S2","inspire",'title FlashSim'),
 ("S2","inspire",'title "fast simulation" and title "data-driven"'),
 ("S3","arxiv",'all:"Fisher information" AND all:"fine-tuning"'),
 ("S3","arxiv",'all:"information geometry" AND (all:detector OR all:calibration)'),
 ("S3","arxiv",'(all:sloppy OR all:identifiability) AND (cat:hep-ex OR cat:hep-ph OR cat:physics.data-an)'),
 ("S3","inspire",'title "information geometry" and title detector'),
 ("S3","inspire",'title "information geometry" and title calibration'),
 ("S3","inspire",'(title sloppy or title identifiability) and (title hep-ex or title hep-ph or title "data analysis")'),
 ("S4","arxiv",'all:recasting AND all:detector AND (all:smearing OR all:parametrization)'),
 ("S4","arxiv",'all:Delphes AND all:muon'),
 ("S4","arxiv",'all:"CMS open data" AND (all:muon OR all:dimuon)'),
 ("S4","inspire",'title recasting and title detector'),
 ("S4","inspire",'title Delphes and title muon'),
 ("S4","inspire",'title "CMS open data" and title muon'),
 ("S5","arxiv",'all:benchmark AND all:"fast simulation" AND (all:muon OR all:track)'),
 ("S5","arxiv",'all:"CMS open data" AND (all:generative OR all:"fast simulation")'),
 ("S5","inspire",'title benchmark and title "fast simulation" and (title muon or title track)'),
 ("S5","inspire",'title "CMS open data" and title simulation'),
]

def abstract_of(hit):
    md = hit.get("metadata", {})
    for a in (md.get("abstracts") or []):
        v=a.get("value")
        if v: return " ".join(v.split())
    return ""

out=[]
for i,(theme,kind,q) in enumerate(Q):
    tag="t2b_%s_x%s%d" % (theme.lower(), "a" if kind=="arxiv" else "i", i)
    try:
        if kind=="arxiv":
            r=lit_api.arxiv_query(q, max_results=50, tag=tag)
            n=r["total"]; got=len(r["entries"])
            items=[{"src":"arxiv","theme":theme,"q":q,"id":e["arxiv_id"],"title":e["title"],
                    "authors":e["authors"],"year":(e["published"] or "")[:4],
                    "journal":e.get("journal_ref",""),"doi":e.get("doi",""),"abstract":e["abstract"]} 
                   for e in r["entries"]]
        else:
            r=lit_api.inspire_query(q, size=50, tag=tag)
            n=r["hits"].get("total",0); got=len(r["hits"].get("hits",[]))
            items=[]
            for h in r["hits"].get("hits",[]):
                x=lit_api.inspire_norm(h)
                items.append({"src":"inspire","theme":theme,"q":q,"id":x["recid"],"title":x["title"],
                              "authors":x["authors"],"year":x["year"] or (x["earliest_date"][:4] if x["earliest_date"] else ""),
                              "journal":x["journal_ref"],"doi":(x["dois"][0] if x["dois"] else ""),
                              "arxiv":x["arxiv_id"],"abstract":abstract_of(h)})
        out.append({"theme":theme,"kind":kind,"query":q,"total":n,"returned":got,"items":items})
        print(theme,kind,got,"/",n,"|",q[:80], flush=True)
    except Exception as exc:
        out.append({"theme":theme,"kind":kind,"query":q,"error":str(exc),"items":[]})
        print("ERR",theme,q,exc, flush=True)
A.save("b2_supp.json", out)
print("saved b2_supp.json")
