import json, os
for fn in ("K6_interim.json","K5_interim.json"):
    with open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t4c_k56",fn), encoding="utf-8") as f:
        d=json.load(f)
    print(fn, "variant", d.get("variant"), "timing_s", d.get("timing_s"), "status", d.get("status"))
    if fn.startswith("K5"):
        for st,pk in d["peaks"].items():
            print(" ", st, "maxpull", pk["summary"].get("max_abs_pull"), "n", pk["summary"].get("n_measured"), "g4ok_with_pull", pk["summary"].get("g4_ok_cells_with_pull"))
