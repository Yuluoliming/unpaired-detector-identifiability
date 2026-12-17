import json
j=json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/raw/t2b/cr_k6.json",encoding="utf-8"))
for it in j["message"]["items"][:2]:
    print(it.get("DOI"),it.get("volume"),it.get("page"),it.get("container-title"),it.get("issued"))
