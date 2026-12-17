import json, pathlib
import numpy as np
arms = {"0.02":"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v6_ftail02.json",
        "0.06":"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v6_ftail06.json"}
print("REPLAY: would f_tail have been chosen the same way using ONLY the in-sample J/psi bins?\n")
print(f"{'arm':>6} {'regions':>18} {'J/psi bins':>11} {'J/psi loss/bin':>16} {'J/psi |log r| med':>19}")
rows={}
for tag,p in arms.items():
    d = json.loads(pathlib.Path(p).read_text(encoding="utf-8"))
    per = d.get("per_bin", [])
    js = [b for b in per if b.get("region")=="jpsi"]
    if not js:
        print(f"{tag:>6} {'(no per_bin)':>18}")
        continue
    tot=0.0; rr=[]
    for b in js:
        sm = b.get("sigma_meas"); ss = b.get("sigma_sim")
        if sm and ss:
            lr = np.log(ss/sm); tot += lr*lr; rr.append(lr)
        dm = b.get("mu_sim",0)-b.get("mu_meas",0)
        if sm: tot += (dm/sm)**2
    med = float(np.median(np.abs(rr))) if rr else float("nan")
    rows[tag]={"n_jpsi":len(js),"loss_per_bin":tot/max(len(js),1),"median_abs_log_ratio":med,
               "regions":sorted({b.get("region") for b in per})}
    print(f"{tag:>6} {str(rows[tag]['regions']):>18} {len(js):>11d} "
          f"{rows[tag]['loss_per_bin']:>16.5f} {med:>19.5f}")
print()
if len(rows)==2:
    a,b = rows["0.02"], rows["0.06"]
    win = "0.06" if b["loss_per_bin"] < a["loss_per_bin"] else "0.02"
    print(f"  J/psi-only criterion prefers f_tail = {win}")
    print(f"  the delivered choice was 0.06 -> the leakage "
          f"{'did NOT change the decision' if win=='0.06' else 'DID change the decision'}")
    out = {"replay":"f_tail selection replayed on the in-sample J/psi bins only",
           "arms":rows,"jpsi_only_prefers":win,
           "leakage_changed_decision": win!="0.06",
           "note":"the out-of-sample slices were part of the original 29/36 selection; "
                  "if the in-sample criterion picks the same arm, the reported "
                  "out-of-sample number is unaffected in effect"}
    pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/frozen_testset_replay.json").write_text(json.dumps(out,indent=1),encoding="utf-8")
    print("  wrote results/ml/frozen_testset_replay.json")
