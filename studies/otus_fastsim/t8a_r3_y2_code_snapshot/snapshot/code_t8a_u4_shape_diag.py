# -*- coding: utf-8 -*-
"""Diagnostic only (not a result): shape of the B0-smeared J/psi peak with/without acceptance."""
import json, os, sys
import numpy as np
from otus_fastsim.anchors import cells as cg
from otus_fastsim.anchors.fit import WINDOWS, fit_poisson_data
from otus_fastsim.closure.chains import mass_from_kin
from otus_fastsim.models.b0_gauss import B0Gauss
import otus_fastsim.paths as paths

PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SEED = 20261107
state = sys.argv[1] if len(sys.argv) > 1 else "jpsi"
region = "ups" if state == "ups1s" else state
z = np.load(os.path.join(PROJECT, "work", "priors", "fsr_v2", "%s_fsr_v2.npz" % state))
cols = lambda p: z[p].astype(np.float64)
model = B0Gauss.from_params_json(str(paths.repo_root() / "artifacts" / "b0_gauss_params_v2.json"))
rng = np.random.default_rng(SEED)
n = cols("a1_pt").size

import torch
def sample(pt, eta, phi, charge):
    zz = torch.as_tensor(rng.standard_normal((pt.size, 3)), dtype=torch.float64)
    t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float64)
    with torch.no_grad():
        out = model(q=t(charge), pt=t(pt), eta=t(eta), phi=t(phi), z=zz)
    return (out["pt_reco"].numpy(), out["eta_reco"].numpy(), out["phi_reco"].numpy())
p1, e1, f1 = sample(cols("a1_pt"), cols("a1_eta"), cols("a1_phi"), np.ones(n))
p2, e2, f2 = sample(cols("a2_pt"), cols("a2_eta"), cols("a2_phi"), -np.ones(n))
m_all = mass_from_kin(p1, e1, f1, p2, e2, f2)
acc = (p1 > 3.5) & (np.abs(e1) < 2.4) & (p2 > 3.5) & (np.abs(e2) < 2.4)
g = cg.assign(p1, e1, p2, e2, apply_muon_selection=False)
cells = np.array([cg.cell_index(i, j) for i, j in cg.cells_for("onia")])
in_cell = np.isin(g["cell"], cells)
keep_all = (m_all > 2.55) & (m_all < 3.60)
lo, hi, bw = WINDOWS[region]
rep = {"state": state, "seed": SEED, "n_events": int(n)}
for tag, sel in (("no_acceptance", in_cell & keep_all), ("acceptance", acc & in_cell & keep_all),
                 ("acceptance_any_cell", acc & keep_all)):
    mm = m_all[sel]
    rep[tag] = {
        "n": int(mm.size),
        "median_MeV": float(np.median(mm) * 1e3) if mm.size else None,
        "q16_MeV": float(np.quantile(mm, 0.16) * 1e3) if mm.size else None,
        "q84_MeV": float(np.quantile(mm, 0.84) * 1e3) if mm.size else None,
        "sigma68_MeV": float(0.5 * (np.quantile(mm, 0.84) - np.quantile(mm, 0.16)) * 1e3) if mm.size else None,
        "frac_below_pdg_minus_100MeV": float(np.mean(mm < 3.0969 - 0.100)) if mm.size else None,
        "frac_below_pdg_minus_50MeV": float(np.mean(mm < 3.0969 - 0.050)) if mm.size else None,
        "frac_above_pdg_plus_50MeV": float(np.mean(mm > 3.0969 + 0.050)) if mm.size else None,
    }
    if mm.size > 50:
        nb = max(int(round((hi - lo) / bw)), 1)
        idx = np.clip(((mm - lo) / bw).astype(int), 0, nb - 1)
        counts = np.bincount(idx, minlength=nb).astype(float)
        cen = lo + (np.arange(nb) + 0.5) * bw
        from scipy.optimize import curve_fit
        def fg(x, A, mu, sig, b0, b1, b2):
            return A * np.exp(-0.5 * ((x - mu) / sig) ** 2) + b0 + b1 * (x - mu) + b2 * (x - mu) ** 2
        p0 = [max(counts.max(), 1.0), 3.0969, 0.02, 0.0, 0.0, 0.0]
        try:
            popt, pcov = curve_fit(fg, cen, counts, p0=p0, maxfev=200000,
                                   bounds=([0, 3.0, 0.001, -1e6, -1e6, -1e6],
                                           [np.inf, 3.2, 0.2, 1e6, 1e6, 1e6]))
            perr = np.sqrt(np.diag(pcov))
            rep[tag]["gauss_fit"] = {"mu_MeV": float(popt[1] * 1e3), "mu_err_MeV": float(perr[1] * 1e3),
                                     "sigma_MeV": float(popt[2] * 1e3), "sigma_err_MeV": float(perr[2] * 1e3)}
        except Exception as exc:
            rep[tag]["gauss_fit"] = {"error": repr(exc)}
print(json.dumps(rep, indent=2))
