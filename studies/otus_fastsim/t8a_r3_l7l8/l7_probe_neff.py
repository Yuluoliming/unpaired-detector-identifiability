
import sys, json, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, r"C:\Users\AhrixMarin\Desktop\otus_program\src")
from otus_fastsim.anchors import cells as cellgrid
from otus_fastsim.anchors import fit as anchorfit

base = r"D:\otus_program_data\otus_fastsim\priors\biased_v1"
out = {}
for state in ["jpsi","psi2s","ups1s"]:
    lo,hi,bw = anchorfit.WINDOWS[{"jpsi":"jpsi","psi2s":"psi2s","ups1s":"ups1s"}[state]][:3]
    print(f"### {state}: window=[{lo},{hi}] bw={bw}")
    for fsr in ["fsr","nofsr"]:
        p = rf"{base}\{state}_{fsr}_biased_v1.npz"
        d = np.load(p)
        n = len(d["pt1"])
        w = d["weight"].astype(np.float64)
        m = d["m"].astype(np.float64)
        acc = cellgrid.assign(d["pt1"], d["eta1"], d["pt2"], d["eta2"], apply_muon_selection=True)
        valid = acc["valid"]
        inwin = (m>=lo)&(m<hi)
        print(f"== {state} {fsr}: n={n} sumw={w.sum():.1f} neff_tot={(w.sum()**2)/(w*w).sum():.1f} acc_frac={valid.mean():.4f} inwin={inwin.mean():.4f} acc&inwin={(valid&inwin).mean():.4f}")
        rows = []
        for (ieta,ipt) in cellgrid.cells_for("onia"):
            c = cellgrid.cell_index(ieta, ipt)
            for tag, extra in (("all", np.ones(n,bool)), ("win", inwin)):
                sel = valid & (acc["cell"]==c) & extra
                ww = w[sel]
                ne = (ww.sum()**2)/(ww*ww).sum() if len(ww) else 0.0
                rows.append((c, tag, int(sel.sum()), float(ne)))
        print("   per-cell cell|tag|n|n_eff:", " ".join(f"{c}:{t}:{nn}:{ne:.0f}" for c,t,nn,ne in rows))
        out[f"{state}_{fsr}"] = {"n":n,"per_cell":rows,"window":[lo,hi]}
json.dump(out, open(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r3_l7l8\probe_neff.json","w"), indent=0)
