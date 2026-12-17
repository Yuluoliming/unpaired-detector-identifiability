import json, pathlib
import numpy as np
r = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/rochester_baseline.json").read_text(encoding="utf-8"))
n = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/kincap_16m/hist_validation.json").read_text(encoding="utf-8"))
TOL = 0.10
print("STRICT LIKE-FOR-LIKE: restrict both methods to the SAME (region, ieta, ipt) bins\n")
matched = {}
for reg in ("jpsi","psi2s","ups1s"):
    rb = {(b["ieta"], b["ipt"]): b["ratio"] for b in r["regions"][reg]["per_bin"]}
    nb = {(b["ieta"], b["ipt"]): b["ratio"] for b in n["regions"].get(reg,{}).get("rows",[])}
    common = sorted(set(rb) & set(nb))
    if not common: 
        print(f"  {reg}: no common bins"); continue
    nr = [rb[k] for k in common]; nn = [nb[k] for k in common]
    pf = sum(abs(np.log(x))<=TOL for x in nr); pn = sum(abs(np.log(x))<=TOL for x in nn)
    matched[reg] = {"n_bins": len(common), "rochester_pass": pf, "neural_pass": pn,
                    "rochester_median": float(np.median(nr)),
                    "neural_median": float(np.median(nn)),
                    "rochester_loss": float(np.mean(np.log(nr)**2)),
                    "neural_loss": float(np.mean(np.log(nn)**2))}
    tag = "in-sample" if reg=="jpsi" else "OUT-OF-SAMPLE"
    print(f"  {reg:7s} ({tag:13s}) {len(common):2d} bins   "
          f"Rochester {pf:2d}/{len(common):<2d} med {np.median(nr):.4f}   "
          f"neural {pn:2d}/{len(common):<2d} med {np.median(nn):.4f}")
oos = [k for k in matched if k!="jpsi"]
onn = sum(matched[k]["n_bins"] for k in oos)
opr = sum(matched[k]["rochester_pass"] for k in oos)
opn = sum(matched[k]["neural_pass"] for k in oos)
print(f"\n  OUT-OF-SAMPLE, same bins: Rochester {opr}/{onn} = {opr/onn*100:.0f}%   "
      f"neural {opn}/{onn} = {opn/onn*100:.0f}%")
print(f"  mean (log ratio)^2 over those bins: "
      f"Rochester {np.mean([matched[k]['rochester_loss'] for k in oos]):.5f}   "
      f"neural {np.mean([matched[k]['neural_loss'] for k in oos]):.5f}")
out = {"method":"both restricted to the intersection of (region, ieta, ipt) bins",
       "tolerance":TOL, "per_region":matched,
       "out_of_sample":{"n_bins":onn,"rochester_pass":opr,"neural_pass":opn,
                        "rochester_fraction":opr/onn,"neural_fraction":opn/onn}}
pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/rochester_matched.json").write_text(json.dumps(out,indent=1),encoding="utf-8")
print("\nwrote results/ml/rochester_matched.json")
