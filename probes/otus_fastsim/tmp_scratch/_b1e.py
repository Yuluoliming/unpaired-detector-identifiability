import json
for tag in ["k5doi","k7doi","k8doi"]:
    m=json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/raw/t2b/cr_"+tag+".json",encoding="utf-8"))["message"]
    print(tag,m.get("volume"),m.get("page"),m.get("container-title"),m.get("issued"))
