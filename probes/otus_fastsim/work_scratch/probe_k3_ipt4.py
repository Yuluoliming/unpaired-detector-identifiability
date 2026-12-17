import json
d = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c/K3_pilot.json"))
for st in ("553",):
    blk = d["resonances"][st]
    for tag in ("pow3_ref6", "pow2_ref4", "pow4_ref8"):
        r = blk["runs"][tag]
        nc = r["n_per_cell"]; ne = r["neff_per_cell"]
        print("%-10s N ipt4=%s Neff ipt4=%s | min16=%.2f n_stored=%d" % (
            tag, [nc[i*5+4] for i in range(4)], [round(ne[i*5+4],1) for i in range(4)],
            r["neff_min_16"], r["n_stored"]))
