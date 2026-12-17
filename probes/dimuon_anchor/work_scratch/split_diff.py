import json, pathlib
import numpy as np
tr = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary_train.json").read_text(encoding="utf-8"))
te = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary_test.json").read_text(encoding="utf-8"))
full = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json").read_text(encoding="utf-8"))
def idx(d):
    out={}
    for reg in d["regions"]:
        for s in d["regions"][reg]["slices"]:
            f=s.get("fit")
            if not s.get("usable") or not f: continue
            out[(reg, round(s["abseta"][0],1), round(s["apt"][0],1))] = (f["sigma"], f.get("sigma_err"))
    return out
a, b, c = idx(tr), idx(te), idx(full)
common = sorted(set(a)&set(b)&set(c))
print(f"{'region':7s} {'eta':>11s} {'pT':>11s} {'train':>9s} {'test':>9s} {'diff%':>7s} {'stat_err%':>10s}")
diffs=[]
for k in common:
    d = (b[k][0]-a[k][0])/c[k][0]*100
    se = (a[k][1]/a[k][0])*100 if a[k][1] else float('nan')
    diffs.append(abs(d))
    print(f"{k[0]:7s} {str(k[1]):>11s} {str(k[2]):>11s} {a[k][0]*1000:8.1f}M {b[k][0]*1000:8.1f}M {d:+7.2f} {se:10.2f}")
diffs=np.array(diffs)
print(f"\n  |train - test| in sigma: median {np.median(diffs):.2f}%  max {diffs.max():.2f}%")
print(f"  (relative to the full-sample sigma, which is what the pass/fail band uses)")
out={"n_common":len(common),"median_abs_split_diff_pct":float(np.median(diffs)),
     "max_abs_split_diff_pct":float(diffs.max()),
     "verdict":("splitting the same data by event changes the reference mass widths by "
                "a median of %.2f%% and up to %.2f%%. Against a fixed 10%% acceptance band, "
                "a pass count computed on a half-sample is therefore not comparable to one "
                "computed on the full sample -- the band is the same size as the reference "
                "fluctuation." % (np.median(diffs), diffs.max()))}
pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/split_difference.json").write_text(json.dumps(out,indent=1),encoding="utf-8")
print("\nwrote results/ml/split_difference.json")
