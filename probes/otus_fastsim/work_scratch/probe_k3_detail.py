import json
d = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c/K3_pilot.json"))
for st, blk in d["resonances"].items():
    print("state", st, "chosen", blk["chosen"], blk["chosen_rule"])
    for tag, r in sorted(blk["runs"].items()):
        print("  %-12s pow=%d ref=%d status=%-18s wall=%6.0f n=%6d neffT=%8.1f min16=%6.1f min12=%6.1f wmax=%.3e wmed=%.3e" % (
            tag, r["bias_pow"], r["bias_ref"], r["status"], r["wall_s"], r["n_stored"],
            r["neff_total"], r["neff_min_16"], r["neff_min_12"], r["weight_max"], r["weight_median"]))
