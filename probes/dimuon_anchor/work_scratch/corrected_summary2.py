import json, pathlib
import numpy as np
new = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v10_fixedboost/hist_validation.json").read_text(encoding="utf-8"))
old = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/kincap_16m/hist_validation.json").read_text(encoding="utf-8"))
TOL=0.10
def summarize(d):
    out={}
    for reg, blk in d.get("regions",{}).items():
        rows=blk.get("rows",[])
        if not rows: continue
        out[reg]={"n":int(len(rows)),
                  "pass":int(sum(abs(np.log(r["ratio"]))<=TOL for r in rows)),
                  "median":float(np.median([r["ratio"] for r in rows]))}
    return out
s_new, s_old = summarize(new), summarize(old)
on=sum(s_new[r]["n"] for r in s_new if r!="jpsi"); op=sum(s_new[r]["pass"] for r in s_new if r!="jpsi")
on_o=sum(s_old[r]["n"] for r in s_old if r!="jpsi"); op_o=sum(s_old[r]["pass"] for r in s_old if r!="jpsi")
tot_new=sum(v["pass"] for v in s_new.values()); tot_old=sum(v["pass"] for v in s_old.values())
out={
 "what_changed":"the inverse boost in the pseudo-truth construction was wrong: "
   "eta*=0.5(eta1-eta2) and phi*=phi1-phi_pair are only valid for a pair without a "
   "transverse boost, and the median J/psi pair pT in this sample is 26 GeV. Verified by "
   "(a) round trip: a 25 GeV pair arrives back as 24.972/0.1916 GeV; (b) rotation: "
   "rotating the event by 90 degrees changes the rebuilt pT by 50 percent; (c) 100 percent "
   "of J/psi pairs here have pair pT > 5 GeV, so it affects every event.",
 "fix":"rest_frame_directions + rescale_mass_4vec: boost to the pair rest frame, rescale "
   "|p*| to the target mass, boost back. Round trip exact to 1e-13, rotation covariant to "
   "0, target mass exact to 1e-10, pair (pt,y) preserved.",
 "corrected_results":{
   "old":{**s_old,"out_of_sample":{"pass":int(op_o),"n":int(on_o)},"total":int(tot_old)},
   "new":{**s_new,"out_of_sample":{"pass":int(op),"n":int(on)},"total":int(tot_new)}},
 "headline":f"closure drops from {tot_old}/36 to {tot_new}/36; out-of-sample from "
            f"{op_o}/{on_o} ({op_o/on_o*100:.0f}%) to {op}/{on} ({op/on*100:.0f}%)",
 "failure_pattern":("the remaining ratios are systematically BELOW 1 (0.85-0.98) at "
                    "|eta| < 1.8 and above 1 (1.06) at |eta| 1.8-2.4: an eta-SLOPE error, "
                    "not scatter"),
 "consequence":("every closure number, the Upsilon transfer result, the Rochester "
                "comparison and the tail-vs-core analysis in the paper were computed with "
                "the broken construction and must be re-derived. The paper's central "
                "empirical claim is NOT currently supported."),
 "what_survives":["the anchor measurements themselves (sigma_m, mu from the data)",
                  "the Gamma/sigma criterion (pure physics)",
                  "the kinematic coverage numbers (data only)",
                  "the FSR isolation (prior/LHE only)",
                  "the same-sign background extraction (data only)",
                  "the continuum decomposition (data + prior only)"],
 "review_item": "item 1 of the external review is CONFIRMED and was the most serious issue"
}
pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/corrected_closure.json").write_text(json.dumps(out,indent=1),encoding="utf-8")
print(f"OLD total {tot_old}/36   NEW total {tot_new}/36")
print(f"OLD out-of-sample {op_o}/{on_o}   NEW {op}/{on}")
print("wrote results/ml/corrected_closure.json")
