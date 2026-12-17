# -*- coding: utf-8 -*-
"""T2b B3: INSPIRE citation expansion for K1, P040, P061, P173, P116 (<=100 each)."""
import json, os, sys
sys.path.insert(0, os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code"))
import t2b_api as A, lit_api

SEEDS = [("K1","2860928"),("P040","2760415"),("P061","2703877"),("P173","2697177"),("P116","2841514")]
def abstract_of(hit):
    md=hit.get("metadata",{})
    for a in (md.get("abstracts") or []):
        v=a.get("value")
        if v: return " ".join(v.split())
    return ""

out={}
for name,recid in SEEDS:
    r=lit_api.inspire_citations(recid, size=100, tag="t2b_b3_"+name.lower())
    total=r["hits"].get("total",0)
    items=[]
    for h in r["hits"].get("hits",[]):
        x=lit_api.inspire_norm(h); md=h.get("metadata",{})
        cats=[]
        for c in (md.get("inspire_categories") or []): cats.append(c.get("term",""))
        items.append({"recid":x["recid"],"title":x["title"],"authors":x["authors"],
                      "year":x["year"] or (x["earliest_date"][:4] if x["earliest_date"] else ""),
                      "journal":x["journal_ref"],"doi":(x["dois"][0] if x["dois"] else ""),
                      "arxiv":x["arxiv_id"],"citation_count":x["citation_count"],
                      "abstract":abstract_of(h),"cats":cats})
    out[name]={"seed_recid":recid,"total":total,"returned":len(items),"items":items}
    print(name,"total",total,"returned",len(items), flush=True)
A.save("b3_citations.json", out)
print("saved b3_citations.json")
