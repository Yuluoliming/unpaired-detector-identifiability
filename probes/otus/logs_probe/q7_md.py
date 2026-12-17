import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/staged_calibration/results.json", encoding="utf-8"))
md = d["mechanism_diagnosis"]
print("mechanism keys:", list(md.keys()))
for arm in md["arms"]:
    print("--", arm)
    for n in md["arms"][arm]:
        blk = md["arms"][arm][n]
        print("  ", n, "keys:", list(blk.keys())[:12])
        for k in ("width_ratio_mean","width_ratio_min","width_ratio_max","pooled_std_z"):
            if k in blk: print("     ", k, "=", blk[k])
