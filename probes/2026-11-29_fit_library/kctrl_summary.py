"""Fold the control-row diagnostics into one table.

Reads kctrl.json (per cell control chi2 of the adopted solutions), kctrl_disp.json (the
same-sign template's local over-dispersion index) and kctrl3.json (the refit with a
smoothed template), and writes kctrl_summary.json with the correlation between the two.
"""
import json
import numpy as np

k = json.load(open("kctrl.json"))
d = json.load(open("kctrl_disp.json"))
r = json.load(open("kctrl3.json"))
out = {}
for res in ("J", "Z"):
    cells = k[res]["cells"]
    ids = [int(c) for c in cells]
    chi = np.array([cells[str(c)]["ctrl"] / cells[str(c)]["ctrl_ndf"] for c in ids])
    dsp = np.array([x["ss_ctrl"] for x in d[res]])
    o = np.argsort(dsp)
    corr = float(np.corrcoef(dsp, chi)[0, 1])
    raw = np.array(r["refit"][res]["raw"]["theta"])
    sm = np.array(r["refit"][res]["smooth"]["theta"])
    sig = np.array(r["refit"][res]["raw"]["sigma"])
    shift = (sm - raw) / sig
    out[res] = dict(cells=ids, ctrl_per_row=chi.tolist(), ss_dispersion=dsp.tolist(),
                    corr=corr, shift_sigma=shift.tolist(),
                    max_shift=float(np.max(np.abs(shift))),
                    argmax=int(np.argmax(np.abs(shift))),
                    ctrl_total=float(sum(cells[str(c)]["ctrl"] for c in ids)),
                    ctrl_ndf=int(sum(cells[str(c)]["ctrl_ndf"] for c in ids)),
                    win_total=float(sum(cells[str(c)]["win"] for c in ids)),
                    chi2_sol=float(k[res]["chi2_sol"]), ndf=int(k[res]["ndf"]))
    print("%s: control %.1f/%d = %.3f   dispersion %s   corr %.2f   max |smooth-raw|/sig %.2f (param %d)"
          % (res, out[res]["ctrl_total"], out[res]["ctrl_ndf"],
             out[res]["ctrl_total"] / out[res]["ctrl_ndf"],
             " ".join("%.2f" % v for v in dsp), corr, out[res]["max_shift"], out[res]["argmax"]))
    print("   shifts (smooth - raw)/sigma: %s" % np.round(shift, 2).tolist())
json.dump(out, open("kctrl_summary.json", "w"), indent=1)
print("wrote kctrl_summary.json")
