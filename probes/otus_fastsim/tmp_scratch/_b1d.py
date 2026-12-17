import json
d=json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/raw/t2b/b1_results.json",encoding="utf-8"))
for k,e in d["arxiv"].items(): print(k,e["arxiv_id"],e["authors"][:1],len(e["authors"]))
print(d["seeds_extra"] if "seeds_extra" in d else "")
