import pathlib
q = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/fig_mass_response.py")
s = q.read_text(encoding="utf-8")

s = s.replace('''from ml.fastsim import FastSimulator  # noqa: E402
from plots.paper_plots import (ANCHOR_FIT_WINDOW, HISTS,  # noqa: E402
                               build_region, fit_data_background)''',
'''from ml.encoder_pair import dimuon_mass  # noqa: E402
from ml.fastsim import FastSimulator  # noqa: E402
from ml.spectra_closure import load_window  # noqa: E402
from ml.zprior import load as load_prior  # noqa: E402
from plots.paper_plots import (ANCHOR_FIT_WINDOW, HISTS,  # noqa: E402
                               build_region, fit_data_background)''')

s = s.replace('''def one_panel(ax, axr, sim, region, n_bins=50):
    m0 = RESONANCES_MASS[region]
    lo, hi = ANCHOR_FIT_WINDOW[region]
    d, s = build_region(sim, region, 200_000, seed=3000)''',
'''def one_panel(ax, axr, sim, region, n_bins=50, truth="data"):
    """truth="data"  : observed pairs boosted to the PDG mass (acceptance folded in)
       truth="prior" : generator prior (used for Z, whose width contains QED FSR
                       and the Breit-Wigner; boosting observed pairs to the PDG
                       mass would erase both and bias the comparison)"""
    m0 = RESONANCES_MASS[region]
    lo, hi = ANCHOR_FIT_WINDOW[region]
    if truth == "data":
        d, s = build_region(sim, region, 200_000, seed=3000)
    else:
        d = load_window(lo, hi, cap=4_000_000)
        zp = load_prior(region)
        r = sim.dimuon(zp["pt1"], zp["eta1"], zp["phi1"], zp["q1"],
                       zp["pt2"], zp["eta2"], zp["phi2"], zp["q2"])
        s = {"m": dimuon_mass(r["pt1"], r["eta1"], r["phi1"],
                              r["pt2"], r["eta2"], r["phi2"])}''')

s = s.replace('        st = one_panel(ax, axr, sim, reg)',
              '        st = one_panel(ax, axr, sim, reg,\n'
              '                       truth=("prior" if reg == "z" else "data"))')
s = s.replace('    return {"region": region, "median_ratio": med, "ks": ks}',
              '    return {"region": region, "median_ratio": med, "ks": ks, "truth": truth}')
s = s.replace('            print(f"  {r:7s} median {v[\'median_ratio\']:.3f}  KS {v[\'ks\']:.3f}")',
              '            print(f"  {r:7s} [{v[\'truth\']:5s}] median {v[\'median_ratio\']:.3f}  KS {v[\'ks\']:.3f}")')
q.write_text(s, encoding="utf-8", newline="\n")
print("two truth routes wired")
