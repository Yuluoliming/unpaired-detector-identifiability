import json,sys,os
sys.path.insert(0,os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code"))
import t2b_api as A, lit_api
d=json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/raw/t2b/b1_results.json",encoding="utf-8"))
print("K2 dates:", d["k2"][0].get("earliest_date"), d["k2"][0].get("citation_count"))
raw=json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/raw/t2b/ins_t2b_k2.json",encoding="utf-8"))
md=raw["hits"]["hits"][0]["metadata"]
print("K2 urls:", json.dumps(md.get("urls"),ensure_ascii=False)[:500])
print("K2 keys:", sorted(md.keys())[:40])
print("P018 dates:", d["p018"][0].get("earliest_date"))
# arXiv MuScleFit
r=lit_api.arxiv_query('all:MuScleFit', max_results=20, tag="t2b_k4arx")
print("arxiv MuScleFit:", r["total"], [(e["arxiv_id"],e["title"][:80]) for e in r["entries"][:5]])
# INSPIRE title search
h=lit_api.inspire_query('title "muon momentum scale"', size=20, tag="t2b_s1ins")
print("inspire title:", h["hits"]["total"], [ (lit_api.inspire_norm(x)["recid"], lit_api.inspire_norm(x)["title"][:80]) for x in h["hits"]["hits"][:8]])
# crossref for K5 DOI and K6 title
cr5=A.crossref("Overcoming catastrophic forgetting in neural networks", rows=2, tag="k5")
print("K5:", [A.crossref_norm(i) for i in cr5["message"]["items"]])
cr6=A.crossref("Sloppiness and Emergent Theories in Physics, Biology, and Beyond Transtrum 2015", rows=3, tag="k6")
print("K6:", [(x["title"][:70],x["doi"],x["year"],x["container"]) for x in [A.crossref_norm(i) for i in cr6["message"]["items"]]])
