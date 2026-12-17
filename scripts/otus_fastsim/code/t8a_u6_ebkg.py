# -*- coding: utf-8 -*-
"""U6 E-bkg variant (C-onia): inject combinatorial background into the pseudo
data and run it through the same E chain (window selection -> rebuild at m_PDG
-> FSR kernel -> B0 copies).

Definition (task book U6): "pseudo data mixed with combinatorial background
(muons from different events paired at random), injected according to the
per-cell S/B of the U4 data fit".

Implementation notes
--------------------
* Background pairs: reject-1 muon of event i paired with reject-2 muon of event
  j != i, opposite charge, pair mass inside the onia fit window 8.5-11 GeV.
* Normalisation: per onia cell c the fit gives the signal density at the peak
  (A_1S, the CB value at its maximum) and the background density at the peak
  (b0 + b1*d + b2*d^2, d = m0 - 9.45).  Their ratio r_c = bkg/signal per bin is
  applied to the observed number of pseudo-data pairs inside the closure peak
  window |m - m0| < 2 sigma_c, giving the target background yield B_c; the
  injected pairs of that cell are scaled by B_c / N_peak(c).
* The background template is the pseudo sample's own combinatorial shape
  (cross-event muon pairing); this is stated as a caveat in the report.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from otus_fastsim.anchors import cells as cellgrid
from otus_fastsim.closure.chains import ChainAccumulator, cell_labels, mass_from_kin
from otus_fastsim.closure.embedchain import embed_pairs
from otus_fastsim.closure.pseudo import acceptance_mask, iter_b0_copies, load_b0
from otus_fastsim.truth.rebuild import kin_from_muons, muons_from_kinematics

PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
M0 = 9.4603
SEED = 20261107
SEED_KERNEL = 20261107
SEED_B0 = 20261108


def _four_array(mu):
    return np.stack([np.asarray(mu["e"], dtype=np.float64),
                     np.asarray(mu["px"], dtype=np.float64),
                     np.asarray(mu["py"], dtype=np.float64),
                     np.asarray(mu["pz"], dtype=np.float64)], axis=-1)


def _four_dict(v):
    v = np.asarray(v, dtype=np.float64)
    return {"px": v[:, 1], "py": v[:, 2], "pz": v[:, 3], "e": v[:, 0]}


def _cell_records(obj):
    if not isinstance(obj, dict):
        return {}
    return {k: v for k, v in obj.items() if isinstance(v, dict) and "nominal" in v}


def cell_tables(path):
    """{cell_index: {sigma, A, b0, b1, b2}} for the Upsilon(1S) cells."""
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    nested = payload.get("cells", {})
    cells = _cell_records(nested.get("ups1s")) or _cell_records(nested)
    out = {}
    for label, info in cells.items():
        ieta, ipt = int(info["ieta"]), int(info["ipt"])
        p = info["nominal"]["params"]
        out[cellgrid.cell_index(ieta, ipt)] = {
            "sigma": float(p["sigma_1S"]), "A": float(p["A_1S"]),
            "b0": float(p["b0"]), "b1": float(p.get("b1", 0.0)),
            "b2": float(p.get("b2", 0.0)), "label": label}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default="ups1s")
    ap.add_argument("--pseudo", default=None)
    ap.add_argument("--sigma-source", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U4_anchor_fits.json")
    ap.add_argument("--n-random", type=int, default=4_000_000)
    ap.add_argument("--n-os", type=int, default=50)
    ap.add_argument("--tag", default="ebkg")
    args = ap.parse_args()
    t0 = time.time()

    p = np.load(os.path.join(PROJECT, args.pseudo or
                             "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/conia_pseudo_%s.npz" % args.state))
    pt1, eta1, phi1, q1 = (p["reco_pt1"], p["reco_eta1"], p["reco_phi1"], p["reco_q1"])
    pt2, eta2, phi2, q2 = (p["reco_pt2"], p["reco_eta2"], p["reco_phi2"], p["reco_q2"])
    n = pt1.size
    tabs = cell_tables(os.path.join(PROJECT, args.sigma_source))

    # ---------------- combinatorial background pairs
    rng = np.random.default_rng(SEED)
    i = rng.integers(0, n, args.n_random)
    j = rng.integers(0, n, args.n_random)
    ok = (i != j) & (q1[i] * q2[j] < 0)
    i, j = i[ok], j[ok]
    b_pt1, b_eta1, b_phi1 = pt1[i], eta1[i], phi1[i]
    b_pt2, b_eta2, b_phi2 = pt2[j], eta2[j], phi2[j]
    mb = mass_from_kin(b_pt1, b_eta1, b_phi1, b_pt2, b_eta2, b_phi2)
    win = (mb > 8.5) & (mb < 11.0)
    b_pt1, b_eta1, b_phi1 = b_pt1[win], b_eta1[win], b_phi1[win]
    b_pt2, b_eta2, b_phi2 = b_pt2[win], b_eta2[win], b_phi2[win]
    mb = mb[win]
    b_q1 = q1[i][win].astype(np.float64)
    b_q2 = q2[j][win].astype(np.float64)
    print("bg pairs generated", args.n_random, "->", b_pt1.size, flush=True)

    # per-cell target normalisation
    grid = cellgrid.assign(b_pt1, b_eta1, b_pt2, b_eta2, apply_muon_selection=True)
    b_cell = np.where(grid["valid"], grid["cell"], -1).astype(np.int64)
    # signal side: pseudo-data pairs inside the peak window
    m_sig = mass_from_kin(pt1, eta1, phi1, pt2, eta2, phi2)
    w_sig = p["weight"].astype(np.float64)
    gsig = cellgrid.assign(pt1, eta1, pt2, eta2, apply_muon_selection=True)
    s_cell = np.where(gsig["valid"], gsig["cell"], -1).astype(np.int64)

    from otus_fastsim.truth.fsr_kernel import FsrKernel
    kernel = FsrKernel.load(os.path.join(PROJECT, "D:/otus_program_data/otus_fastsim/priors/fsr_v2/fsr_kernel_v1.npz"),
                            state="ups1s", variant="nominal")

    model = load_b0()
    acc = ChainAccumulator("ups")
    rng_embed = np.random.default_rng(SEED)
    rng_kernel = np.random.default_rng(SEED_KERNEL)
    rng_b0 = np.random.default_rng(SEED_B0)
    diag = {}
    n_tot = 0
    for c, tab in sorted(tabs.items()):
        sig_mask = (s_cell == c)
        sig_in_peak = sig_mask & (np.abs(m_sig - M0) < 2.0 * tab["sigma"])
        # weighted by the pseudo-sample (inverse-bias) weight so the bkg level is
        # compared with the same data-equivalent normalisation as the signal
        S_c = float(w_sig[sig_in_peak].sum())
        d = M0 - 9.45
        bkg_dens = tab["b0"] + tab["b1"] * d + tab["b2"] * d * d
        r_c = bkg_dens / tab["A"] if tab["A"] > 0 else float("nan")
        target = r_c * S_c
        bmask = (b_cell == c) & (np.abs(mb - M0) < 2.0 * tab["sigma"])
        n_pk = int(np.count_nonzero(bmask))
        if n_pk == 0 or not np.isfinite(target) or target <= 0:
            diag[str(c)] = {"S_c": S_c, "r_c": r_c, "target": target, "n_peak_bkg": n_pk,
                            "skipped": True}
            continue
        scale = target / n_pk
        sel = np.flatnonzero(bmask)
        sample = embed_pairs(b_pt1[sel], b_eta1[sel], b_phi1[sel], b_q1[sel],
                             b_pt2[sel], b_eta2[sel], b_phi2[sel], b_q2[sel],
                             region="ups1s", sigma_by_cell={c: tab["sigma"]},
                             rng=rng_embed, fsr=None, mass=M0)
        w_s = np.asarray(sample.weight, dtype=np.float64) * scale
        ev = np.arange(sample.weight.size, dtype=np.int64) + 10_000_000 + 1_000_000 * c
        n_sel = w_s.size
        for rep in range(args.n_os):
            v1 = _four_array(muons_from_kinematics(sample.truth_pt1, sample.truth_eta1, sample.truth_phi1))
            v2 = _four_array(muons_from_kinematics(sample.truth_pt2, sample.truth_eta2, sample.truth_phi2))
            entries = kernel.sample(np.asarray(sample.onia_pt, dtype=np.float64), rng=rng_kernel)
            v1, v2 = kernel.apply_entries(v1, v2, entries)
            k1 = kin_from_muons(_four_dict(v1))
            k2 = kin_from_muons(_four_dict(v2))
            g1 = list(iter_b0_copies(k1["pt"], k1["eta"], k1["phi"], b_q1[sel],
                                     n_os=1, rng=rng_b0, model=model))
            g2 = list(iter_b0_copies(k2["pt"], k2["eta"], k2["phi"], b_q2[sel],
                                     n_os=1, rng=rng_b0, model=model))
            for a, b in zip(g1, g2):
                good = acceptance_mask(a["pt"], a["eta"], b["pt"], b["eta"])
                if not np.any(good):
                    continue
                t = a["truth_index"][good]
                cells = cell_labels(a["pt"][good], a["eta"][good], b["pt"][good], b["eta"][good])
                m = mass_from_kin(a["pt"][good], a["eta"][good], a["phi"][good],
                                  b["pt"][good], b["eta"][good], b["phi"][good])
                n_tot += acc.add(m, cells, w_s[t] / float(args.n_os), ev[t])
        diag[str(c)] = {"S_c": S_c, "r_c": r_c, "target": target, "n_peak_bkg": n_pk,
                        "scale": scale, "n_embed_selected": int(n_sel), "label": tab["label"]}
    fin = acc.finish()
    tag = "%s_%s" % (args.state, args.tag)
    outnpz = os.path.join(PROJECT, "work", "closure", "chain_e_%s.npz" % tag)
    np.savez(outnpz, global_bin=fin["global_bin"], event_index=fin["event_index"],
             weight=fin["weight"], region=np.array("ups1s"))
    out = {"task": "T8a", "step": "U6_e_bkg", "state": args.state, "tag": args.tag,
           "n_random_pairs": args.n_random, "n_os": args.n_os,
           "n_bg_in_window": int(b_pt1.size), "n_entries": n_tot,
           "sum_weight": float(fin["weight"].sum()), "cells": diag,
           "caveat": "background template = pseudo sample's own cross-event pairing, "
                     "normalised per cell to the U4 data background density at the peak",
           "wall_s": round(time.time() - t0, 1)}
    with open(os.path.join(PROJECT, "verify", "T8a", "U6_ebkg_%s.json" % args.state), "w",
              encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != "cells"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())