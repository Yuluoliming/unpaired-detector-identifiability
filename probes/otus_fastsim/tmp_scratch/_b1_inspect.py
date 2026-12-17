import json
d=json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/raw/t2b/b1_results.json",encoding="utf-8"))
for k,e in d["arxiv"].items():
    print(k,"|",e["title"][:110],"|",e["published"],"|",e.get("journal_ref",""),"|",e.get("doi",""),"|",e.get("primary_category",""))
    print("   ABS:",e["abstract"][:260])
print("K1 INS:",json.dumps({x:d["k1_inspire"][0][x] for x in ("recid","title","year","dois","journal_ref")},ensure_ascii=False)[:400])
print("K2:",json.dumps({x:d["k2"][0][x] for x in ("recid","title","arxiv_id","dois","journal_ref","report_numbers","pub_info")},ensure_ascii=False)[:800])
print("K2 ABS:",d["k2"][0]["abstract"][:300])
print("K4:",json.dumps(d["k4"],ensure_ascii=False)[:900])
print("P018:",json.dumps({x:d["p018"][0][x] for x in ("recid","title","arxiv_id","dois","journal_ref","pub_info","report_numbers")},ensure_ascii=False)[:700])
print("P018 ABS:",d["p018"][0]["abstract"][:300])
print("FT:",json.dumps(d["fulltext"],ensure_ascii=False)[:600])
for i,x in enumerate(d["crossref_k7"][:3]): print("K7",i,x["title"][:90],"|",x["doi"],"|",x["year"],"|",x["container"])
for i,x in enumerate(d["crossref_k8"][:3]): print("K8",i,x["title"][:90],"|",x["doi"],"|",x["year"],"|",x["container"])