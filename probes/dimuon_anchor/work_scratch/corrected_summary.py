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
        pas=sum(abs(np.log(r["ratio"]))<=TOL for r in rows)
        out[reg]={"n":len(rows),"pass":pas,"median":float(np.median([r["ratio"] for r in rows]))}
    return out
s_new, s_old = summarize(new), summarize(old)
print(f"{'region':8s} {'bins':>5s} {'OLD 29/36':>16s} {'NEW 22/36':>16s}")
for reg in sorted(set(s_new)|set(s_old)):
    a=s_old.get(reg,{}); b=s_new.get(reg,{})
    print(f"{reg:8s} {b.get('n',a.get('n',0)):5d} "
          f"{a.get('pass',0):2d}/{a.get('n',0):<2d} med {a.get('median',float('nan')):.4f}   "
          f"{b.get('pass',0):2d}/{b.get('n',0):<2d} med {b.get('median',float('nan')):.4f}")
oos=[r for r in s_new if r!="jpsi"]
on=sum(s_new[r]["n"] for r in oos); op=sum(s_new[r]["pass"] for r in oos)
oo_old=[r for r in s_old if r!="jpsi"]
on_o=sum(s_old[r]["n"] for r in oo_old); op_o=sum(s_old[r]["pass"] for r in oo_old)
print(f"\n  out-of-sample: OLD {op_o}/{on_o} = {op_o/on_o*100:.0f}%   "
      f"NEW {op}/{on} = {op/on*100:.0f}%")
# the systematic eta trend in the new run
print("\n  NEW run: ratio vs |eta| (the failures are systematic, not random)")
for reg in ("jpsi","psi2s","ups1s"):
    for r in new["regions"].get(reg,{}).get("rows",[]):
        e=r["abseta"][0]
        print(f"    {reg:6s} |eta| {r['abseta']} pT {r['apt']}  ratio {r['ratio']:.4f}")
    break
out={
 "what_changed":"the inverse boost in the pseudo-truth construction was wrong "
   "(eta*=0.5(eta1-eta2), phi*=phi1-phi_pair): valid only without a transverse boost, "
   "while the median J/psi pair pT here is 26 GeV. Verified by round trip (a 25 GeV pair "
   "came back as 24.97/0.19 GeV) and by rotation covariance (rotating the event changed "
   "the answer by 50%).",
 "fix":"rest_frame_directions + rescale_mass_4vec: boost to the pair rest frame, rescale "
   "|p*|, boost back. Round trip exact to 1e-13, rotation covariant to 0, mass exact.",
 "corrected_results":{"old":{"jpsi":s_old.get("jpsi"),"psi2s":s_old.get("psi2s"),
                             "ups1s":s_old.get("ups1s"),
                             "out_of_sample":f"{op_o}/{on_o}"},
                      "new":{"jpsi":s_new.get("jpsi"),"psi2s":s_new.get("psi2s"),
                             "ups1s":s_new.get("ups1s"),
                             "out_of_sample":f"{op}/{on}"}},
 "headline":f"the closure drops from 29/36 to {sum(v['pass'] for v in s_new.values())}/36",
 "failure_pattern":("the remaining failures are systematic in |eta|: too narrow at "
                    "|eta| 0.6-1.2 and too wide at 1.2-2.4, i.e. an eta-SLOPE error, not "
                    "scatter. That is the physically expected place to fail, because the "
                    "anchor precision degrades with |eta|."),
 "status":"every quoted closure number in the paper must be replaced; the review's item 1 "
          "is confirmed and this artifact supersedes hist_validation.json"
}
pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/corrected_closure.json").write_text(json.dumps(out,indent=1),encoding="utf-8")
print("\nwrote results/ml/corrected_closure.json")
