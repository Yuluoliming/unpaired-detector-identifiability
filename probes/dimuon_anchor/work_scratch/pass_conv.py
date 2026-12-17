import json, pathlib
import numpy as np
arms={"data/all":"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v10_fixedboost/hist_validation.json",
      "prior/all":"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v12_prior_rw/hist_validation.json",
      "data/train->test":"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v11_split_test/hist_validation.json",
      "prior/train->test":"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v14_prior_test/hist_validation.json",
      "seeds1":"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v13_seed1/hist_validation.json",
      "seeds2":"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v13_seed2/hist_validation.json"}
print(f"{'arm':20s} {'abs(ratio-1)':>13s} {'|log ratio|':>12s}   difference")
tab={}
for name,f in arms.items():
    d=json.loads(pathlib.Path(f).read_text(encoding="utf-8"))
    rr=[]
    for reg in ("jpsi","psi2s","ups1s"):
        rr += [r["ratio"] for r in d["regions"].get(reg,{}).get("rows",[])]
    a=int(sum(abs(x-1)<=0.10 for x in rr))
    b=int(sum(abs(np.log(x))<=np.log(1.10) for x in rr))
    tab[name]={"n":len(rr),"pass_absdev":a,"pass_log":b}
    print(f"  {name:18s} {a:4d}/{len(rr):<3d} {b:9d}/{len(rr):<3d}   {a-b:+d}")
out={"conventions":{"A":"|ratio-1| <= 0.10","B":"|log(ratio)| <= log(1.10)"},
     "chosen":"A (the natural reading of 'within 10%', and what validate_hist prints)",
     "table":tab,
     "note":("the two conventions differ only in the window ratio in [0.900,0.909]; "
             "convention B is stricter there. The paper now states the definition and "
             "every count uses convention A.")}
pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/pass_convention.json").write_text(json.dumps(out,indent=1),encoding="utf-8")
print("\nwrote results/ml/pass_convention.json")
print("  -> adopting convention A everywhere")
