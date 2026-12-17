import json
d=json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/tmp_round_runs/fsr_kernel_partial.json"))
for r,v in d["regions"].items():
    ind=v["independence"]
    print(r, "p5", [round(b["p5"],4) for b in ind["bins"]], "cis", [[round(x,4) for x in b["p5_ci95"]] for b in ind["bins"]], "overlap", ind["p5_cis_overlap"], "median", [round(b["median"],4) for b in ind["bins"]])
