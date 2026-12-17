import sys, json; sys.path.insert(0,'code')
import numpy as np
from otus_core import RESONANCES
from ml.spectra_closure import load_window

m0 = RESONANCES["z"].mass
print(f"Z window scan with SAME-SIGN background estimate\n")
print(f"{'window':>14} {'OS':>10} {'SS':>10} {'S=OS-SS':>10} {'B=SS':>10} {'S/B':>7}")
out = {}
for half in (1.5, 2.5, 3.0, 4.0, 6.0, 10.0):
    lo, hi = m0-half, m0+half
    d = load_window(lo, hi, cap=4_000_000)
    q1, q2 = d["q1"], d["q2"]
    os_mask = (q1*q2) < 0
    ss_mask = (q1*q2) > 0
    nos = int(os_mask.sum()); nss = int(ss_mask.sum())
    s = nos - nss; b = nss
    r = s/max(b,1)
    print(f"{'+/-%4.1f' % half:>14} {nos:10d} {nss:10d} {s:10d} {b:10d} {r:7.2f}")
    out[f"{half}"] = {"os": nos, "ss": nss, "S": s, "B": b, "s_over_b": r}
# also a per-bin view inside +-3 sigma to see if the peak stands out
sig = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json"))["regions"]["z"]["inclusive"]["fit"]["sigma"]
lo, hi = m0-4*sig, m0+4*sig
d = load_window(lo, hi, cap=4_000_000)
edges = np.linspace(lo, hi, 33); c = 0.5*(edges[:-1]+edges[1:])
q1,q2 = d["q1"], d["q2"]
ho = np.histogram(d["m"][(q1*q2)<0], bins=edges)[0]
hs = np.histogram(d["m"][(q1*q2)>0], bins=edges)[0]
print(f"\nper-bin inside +-4 sigma ({sig*1000:.0f} MeV):")
print(f"{'m':>8} {'OS':>9} {'SS':>9} {'net':>9}")
for i in range(0, len(c), 3):
    print(f"{c[i]:8.2f} {ho[i]:9d} {hs[i]:9d} {ho[i]-hs[i]:9d}")
json.dump(out, open("C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/work_scratch/z_ss_background.json","w"), indent=1)
