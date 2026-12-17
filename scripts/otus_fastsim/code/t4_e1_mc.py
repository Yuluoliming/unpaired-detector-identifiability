# -*- coding: utf-8 -*-
"""T4/E1 simulation side: Z -> mumu charge x phi x signed-eta mass structure.

PROVENANCE (task rule R1): the pair selection below is the T3 V6 selection,
copied without numerical change from
  source file : C:\\Users\\AhrixMarin\\Desktop\\otus_program\\scripts\\otus_fastsim\\code\\t3_v6.py
  sha256      : 458F54A44A0769C1C58AE7F4E39718F6808F527EB4BAB2F016A8D1DC33537887
  (function select_pairs, lines 83-137 of that file: two leading-pT reco muons per
  event, opposite charge, both pT>20, both |eta|<2.4, m from the four-vectors).
Only the Z selection is used here (E1 asks for simulation of the Z only).  The
reading loop follows t3_common.iter_mc (uproot 5.7.6: TTree.iterate, because the
top-level uproot.iterate ignores entry_stop).

Binning, reference fit and delta m/m follow code/t4_e1_common.py; the peak model is
the copied anchor fit (code/t4_anchorfit.py).  Output: verify/T4/E1_fit_mc_z.json.
"""
from __future__ import annotations

import json
import os
import sys
import time

import awkward as ak
import numpy as np
import uproot

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import t4_anchorfit as af  # noqa: E402
import t4_e1_common as C  # noqa: E402

MC = r"D:\cms_opendata\12353\DYJetsToLL.root"
TREE = "Events"
BRANCHES = ["nMuon", "Muon_pt", "Muon_eta", "Muon_phi", "Muon_mass", "Muon_charge"]
STEP = 1000000
OUT = os.path.join(HERE, "..", "verify", "T4", "E1_fit_mc_z.json")


def select_z(ch):
    """T3 V6 leading-two-muon Z selection (verbatim logic, Z only)."""
    cnt = np.asarray(ak.to_numpy(ch["nMuon"]), dtype=np.int64)
    nev = cnt.size

    def flat(name):
        return np.asarray(ak.to_numpy(ak.flatten(ch[name], axis=1)), dtype=np.float64)

    pt = flat("Muon_pt")
    eta = flat("Muon_eta")
    phi = flat("Muon_phi")
    mass = flat("Muon_mass")
    charge = flat("Muon_charge")
    ev_of_mu = np.repeat(np.arange(nev, dtype=np.int64), cnt)
    order = np.lexsort((-pt, ev_of_mu))
    pt, eta, phi, mass, charge = pt[order], eta[order], phi[order], mass[order], charge[order]

    off = np.concatenate(([0], np.cumsum(cnt)))
    n2 = np.flatnonzero(cnt >= 2)
    i0 = off[n2]
    i1 = i0 + 1
    p0, p1 = pt[i0], pt[i1]
    e0, e1 = eta[i0], eta[i1]
    f0, f1 = phi[i0], phi[i1]
    m0, m1 = mass[i0], mass[i1]
    q0, q1 = charge[i0], charge[i1]
    sel = ((q0 * q1 < 0.0) & (p0 > 20.0) & (p1 > 20.0)
           & (np.abs(e0) < 2.4) & (np.abs(e1) < 2.4))
    E0 = np.sqrt(p0 * p0 * np.cosh(e0) ** 2 + m0 * m0)
    E1 = np.sqrt(p1 * p1 * np.cosh(e1) ** 2 + m1 * m1)
    pz0, pz1 = p0 * np.sinh(e0), p1 * np.sinh(e1)
    m2 = m0 * m0 + m1 * m1 + 2.0 * (E0 * E1 - p0 * p1 * np.cos(f0 - f1) - pz0 * pz1)
    m = np.sqrt(np.maximum(m2, 0.0))

    pos = q0 > 0
    return {
        "m": m[sel],
        "pt_p": np.where(pos, p0, p1)[sel], "eta_p": np.where(pos, e0, e1)[sel],
        "phi_p": np.where(pos, f0, f1)[sel],
        "pt_m": np.where(pos, p1, p0)[sel], "eta_m": np.where(pos, e1, e0)[sel],
        "phi_m": np.where(pos, f1, f0)[sel],
        "nmu": cnt, "n_pairs": int(sel.sum()), "n_ev": int(nev),
        "n_ev_sel": int(n2[sel].size),
        "nmul": np.bincount(np.minimum(cnt, 6), minlength=7),
    }


def main():
    t0 = time.time()
    np.random.seed(20261105)
    hists = {role: np.zeros(C.hist_shape("z"), dtype=np.int64) for role in ("plus", "minus")}
    incl = np.zeros(len(af.REGIONS["z"]["m_edges"]) - 1, dtype=np.int64)
    tot = {"n_pairs": 0, "n_ev": 0, "n_ev_sel": 0, "nmul": np.zeros(7, dtype=np.int64)}
    n_chunk = 0
    with uproot.open(MC) as fh:
        tree = fh[TREE]
        for ch in tree.iterate(expressions=BRANCHES, step_size=STEP, library="ak"):
            d = select_z(ch)
            n_chunk += 1
            tot["n_pairs"] += d["n_pairs"]
            tot["n_ev"] += d["n_ev"]
            tot["n_ev_sel"] += d["n_ev_sel"]
            tot["nmul"] += d["nmul"]
            m = d["m"]
            if m.size:
                im = np.searchsorted(af.REGIONS["z"]["m_edges"], m, side="right") - 1
                ok = (im >= 0) & (im < incl.size)
                incl += np.bincount(im[ok], minlength=incl.size)
                ones = np.ones(m.size, dtype=bool)
                C.add_pairs(hists["plus"], "z", m, d["pt_p"], d["eta_p"], d["phi_p"], ones)
                C.add_pairs(hists["minus"], "z", m, d["pt_m"], d["eta_m"], d["phi_m"], ones)
            if n_chunk % 10 == 0:
                print("  chunk %d  events=%d  pairs=%d  %.1fs" % (
                    n_chunk, tot["n_ev"], tot["n_pairs"], time.time() - t0), flush=True)
    t_read = time.time() - t0
    hz = {("z", role): hists[role] for role in ("plus", "minus")}
    t1 = time.time()
    ref, bins = C.fit_all("z", incl, hz, tag="mc")
    t_fit = time.time() - t1
    n_ok = sum(1 for b in bins if b["converged"])
    print("MC z ref n=%d mu=%.6f+-%.6f  bins=%d/%d  read %.1fs fit %.1fs" % (
        ref["n_window"], ref.get("mu", float("nan")), ref.get("mu_err", float("nan")),
        n_ok, len(bins), t_read, t_fit), flush=True)

    meta = {
        "task": "T4 E1 simulation side (Z only)",
        "file": MC,
        "tree": TREE,
        "selection": "T3 V6: two leading-pT reco muons per event, OS, both pT>20 GeV, "
                     "both |eta|<2.4; m from the muon four-vectors",
        "selection_provenance": "code/t3_v6.py sha256 "
                                "458F54A44A0769C1C58AE7F4E39718F6808F527EB4BAB2F016A8D1DC33537887",
        "n_events": int(tot["n_ev"]),
        "n_events_with_selected_pair": int(tot["n_ev_sel"]),
        "n_selected_pairs": int(tot["n_pairs"]),
        "reco_muon_multiplicity": {str(i): int(v) for i, v in enumerate(tot["nmul"])},
        "cross_check_t3_v6": {"t3_v6_selected_pairs": 4440243,
                              "mine": int(tot["n_pairs"]),
                              "equal": bool(tot["n_pairs"] == 4440243)},
        "fit_model": "copied anchor fit (code/t4_anchorfit.py): Voigt + quadratic "
                     "background, 76-106 GeV, 20 MeV bins",
        "delta_m_over_m": "dmm = (mu_bin - mu_ref)/mu_ref; dmm_err = hypot(mu_err_bin, "
                          "mu_err_ref)/mu_ref (reference uncertainty common to all bins)",
        "timing_s": {"read_select": round(t_read, 1), "fits": round(t_fit, 1)},
    }
    out = {"meta": meta, "reference": ref, "bins": bins}
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("total %.1fs -> %s" % (time.time() - t0, os.path.abspath(OUT)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
