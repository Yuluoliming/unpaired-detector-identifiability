import json, os
K5 = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t4c_k56", "K5_interim.json")
with open(K5, encoding="utf-8") as f:
    k5 = json.load(f)
for st, pk in k5["peaks"].items():
    print("\n==", st, "status", pk.get("status"))
    print("summary", json.dumps(pk.get("summary"), ensure_ascii=False, indent=1)[:2500])
    for side, sd in pk["sides"].items():
        print(" side", side, "summary", json.dumps(sd.get("summary"), ensure_ascii=False)[:1200])
        okcells = [c["label"] for c in sd["cells"] if c.get("g4_status") == "ok"]
        print("  g4 ok cells", okcells)
        for c in sd["cells"]:
            if c.get("g4_status") == "ok":
                print("   ", c["label"], "n_eff", c.get("n_eff_biased"), "fits", {m: (v["biased"].get("mu"), v["biased"].get("sigma"), v["biased"].get("converged")) for m,v in c["fits"].items()}, "pull", {m: (v.get("pull",{}).get("mu",{}).get("value"), v.get("pull",{}).get("sigma",{}).get("value")) for m,v in c["fits"].items()})
