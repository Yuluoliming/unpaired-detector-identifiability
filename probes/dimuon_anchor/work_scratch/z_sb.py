import sys, json; sys.path.insert(0,'code')
import numpy as np
from otus_core import RESONANCES
from ml.spectra_closure import load_window
from plots.paper_plots import fit_data_background

anc=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json'))
sig=anc['regions']['z']['inclusive']['fit']['sigma']
m0=RESONANCES['z'].mass
print(f"Z anchor sigma = {sig*1000:.0f} MeV, m0 = {m0}")
print(f"{'window (GeV)':>18} {'N_data':>10} {'N_bkg':>10} {'N_sig':>10} {'S/B':>8}")
for half in (1.0, 1.5, 2.0, 3.0, 4.0, 6.0):
    lo, hi = m0-half, m0+half
    d = load_window(lo, hi, cap=3_000_000)
    edges = np.linspace(lo, hi, 61); c = 0.5*(edges[:-1]+edges[1:])
    hd = np.histogram(d['m'], bins=edges)[0].astype(float)
    fb = fit_data_background(hd, c, lo, hi)
    if fb is None: print(f"  +-{half}: fit failed"); continue
    bkg,_ = fb
    nb = float(np.asarray(bkg)[ (c>=lo)&(c<=hi) ].sum())
    nd = float(hd.sum())
    ns = nd - nb
    print(f"{'+/-%4.1f' % half:>18} {nd:10.0f} {nb:10.0f} {ns:10.0f} {ns/max(nb,1):8.2f}")
