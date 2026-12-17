# -*- coding: utf-8 -*-
"""T8a-r V5.2: C-Z E chain with a gen-level donor (12353 gen muons after FSR).

Everything is identical to the T8a C-Z E chain (code/t8a_u6_e.py) except the
kinematics handed to rebuild_at_mass_4vec: instead of the reconstructed pair
motion the generator-level (post-FSR) muon kinematics of the same event are
used.  Peak/sideband classification, cell assignment, the U3 Z line-shape mass
draw, the nominal FSR kernel applied per oversampling copy, B0 n_os=50 and the
acceptance/cell/histogram bookkeeping stay exactly as in the E chain.

Outputs
  work/closure/chain_e_z_gendor_<tag>.npz
  verify/T8a-r/V5_2_gen_donor.json
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from otus_fastsim.anchors import cells as cellgrid
from otus_fastsim.anchors import fit as af
from otus_fastsim.closure.chains import ChainAccumulator, cell_labels, mass_from_kin
from otus_fastsim.closure.embedchain import embed_pairs
from otus_fastsim.closure.pseudo import acceptance_mask, iter_b0_copies, load_b0
from otus_fastsim.truth.rebuild import (
    kin_from_muons,
    mass_of,
    muons_from_kinematics,
    rebuild_at_mass_4vec,
)

PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
N_OS = 50
SEED_EMBED = 20261107       # same as the C-Z E chain (U6)
SEED_KERNEL_DRAW = 20261107  # same as the C-Z E chain
SEED_B0 = 20261108          # same as the C-Z E chain
NB_Z = 2000                 # Z window 70-110 GeV at 0.02 GeV
Z_LO, Z_HI = 0, 2000


def sigma_table(path: str, region_key: str) -> dict:
    """{cell_index: sigma_GeV} from the U4 anchor fit JSON (as in U6)."""
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)

    def records(obj):
        if not isinstance(obj, dict):
            return {}
        return {k: v for k, v in obj.items() if isinstance(v, dict) and "nominal" in v}

    nested = payload.get("cells")
    cells = {}
    if isinstance(nested, dict):
        cells = records(nested.get(region_key))
        if not cells:
            cells = records(nested)
    if not cells:
        cells = records(payload.get(region_key))
    if not cells:
        raise KeyError("no cell table %r in %s" % (region_key, path))
    out = {}
    for label, info in cells.items():
        if "ieta" in info and "ipt" in info:
            ieta, ipt = int(info["ieta"]), int(info["ipt"])
        else:
            head, tail = str(label).split("_p")
            ieta, ipt = int(head.lstrip("e")), int(tail)
        params = info["nominal"]["params"]
        sigma = float(params["sigma"] if isinstance(params, dict) else params[2])
        out[cellgrid.cell_index(ieta, ipt)] = sigma
    return out


def mass_sampler_from_table(path: str, lo=50.0, hi=150.0):
    """Inverse-CDF sampler of the U3 Z line shape (pre-radiation m_mumu)."""
    z = np.load(path)
    m = np.sort(z["onia_m"].astype(np.float64))
    m = m[(m >= lo) & (m <= hi)]
    if m.size < 1000:
        raise ValueError("mass table has only %d entries in [%g, %g]" % (m.size, lo, hi))

    def sampler(rng, n):
        u = rng.random(n)
        return np.interp(u, np.linspace(0, 1, m.size), m)

    sampler.table = m
    return sampler


def _four_array(mu):
    return np.stack([np.asarray(mu["e"], dtype=np.float64),
                     np.asarray(mu["px"], dtype=np.float64),
                     np.asarray(mu["py"], dtype=np.float64),
                     np.asarray(mu["pz"], dtype=np.float64)], axis=-1)


def _four_dict(v):
    v = np.asarray(v, dtype=np.float64)
    return {"px": v[:, 1], "py": v[:, 2], "pz": v[:, 3], "e": v[:, 0]}


def build_chain(args):
    t0 = time.time()
    pseudo = np.load(os.path.join(PROJECT, args.pseudo))
    reco = dict(
        pt1=pseudo["reco_pt1"], eta1=pseudo["reco_eta1"], phi1=pseudo["reco_phi1"],
        q1=pseudo["reco_q1"].astype(np.float64),
        pt2=pseudo["reco_pt2"], eta2=pseudo["reco_eta2"], phi2=pseudo["reco_phi2"],
        q2=pseudo["reco_q2"].astype(np.float64),
    )
    gen = dict(
        pt1=pseudo["gen_pt1"], eta1=pseudo["gen_eta1"], phi1=pseudo["gen_phi1"],
        q1=pseudo["gen_q1"].astype(np.float64),
        pt2=pseudo["gen_pt2"], eta2=pseudo["gen_eta2"], phi2=pseudo["gen_phi2"],
        q2=pseudo["gen_q2"].astype(np.float64),
    )
    n_events = int(pseudo["n_val_events"]) if "n_val_events" in pseudo.files else reco["pt1"].size

    sigma = sigma_table(os.path.join(PROJECT, args.sigma_source), "z")
    sampler = mass_sampler_from_table(os.path.join(PROJECT, args.mass_table))
    from otus_fastsim.truth.fsr_kernel import FsrKernel
    kernel = FsrKernel.load(os.path.join(PROJECT, args.kernel), state="z", variant="nominal")

    # --- stage 1: identical window/cell selection as the E chain (reco input)
    rng_embed = np.random.default_rng(SEED_EMBED)
    sample = embed_pairs(
        reco["pt1"], reco["eta1"], reco["phi1"], reco["q1"],
        reco["pt2"], reco["eta2"], reco["phi2"], reco["q2"],
        region="z", sigma_by_cell=sigma, rng=rng_embed,
        mass=None, mass_sampler=sampler,
    )
    idx = np.asarray(sample.event_index, dtype=np.int64)
    n_sel = int(idx.size)
    if not np.array_equal(gen["q1"][idx], reco["q1"][idx]) or \
       not np.array_equal(gen["q2"][idx], reco["q2"][idx]):
        raise RuntimeError("gen/reco charges differ on the selected pairs")

    # --- the only change: rebuild from the GEN (post-FSR) pair directions
    m0 = np.asarray(sample.mass_truth, dtype=np.float64)  # = drawn line-shape mass
    g1d, g2d = rebuild_at_mass_4vec(gen["pt1"][idx], gen["eta1"][idx], gen["phi1"][idx],
                                   gen["pt2"][idx], gen["eta2"][idx], gen["phi2"][idx], m0)
    k1 = kin_from_muons(g1d)
    k2 = kin_from_muons(g2d)
    donor = dict(
        pt1=np.asarray(k1["pt"], dtype=np.float64), eta1=np.asarray(k1["eta"], dtype=np.float64),
        phi1=np.asarray(k1["phi"], dtype=np.float64),
        pt2=np.asarray(k2["pt"], dtype=np.float64), eta2=np.asarray(k2["eta"], dtype=np.float64),
        phi2=np.asarray(k2["phi"], dtype=np.float64),
    )
    m_donor = np.asarray(
        mass_of({k: g1d[k] + g2d[k] for k in ("px", "py", "pz", "e")}),
        dtype=np.float64)
    donor_dev = float(np.max(np.abs(m_donor - m0)))

    # --- stage 2: per-copy kernel redraw + B0, exactly as in the C-Z E chain
    model = load_b0()
    acc = ChainAccumulator("z")
    rng_kernel = np.random.default_rng(SEED_KERNEL_DRAW)
    rng_b0 = np.random.default_rng(SEED_B0)
    n_os = int(args.n_os)
    n_entries_total = 0
    for chunk_start in range(0, n_sel, args.chunk):
        chunk_stop = min(chunk_start + args.chunk, n_sel)
        sl = slice(chunk_start, chunk_stop)
        pt1s = donor["pt1"][sl]; eta1s = donor["eta1"][sl]; phi1s = donor["phi1"][sl]
        pt2s = donor["pt2"][sl]; eta2s = donor["eta2"][sl]; phi2s = donor["phi2"][sl]
        w_s = np.asarray(sample.weight[sl], dtype=np.float64)
        ev_s = idx[sl]
        onia_pt = np.asarray(sample.onia_pt[sl], dtype=np.float64)
        q1s = gen["q1"][idx][sl]
        q2s = gen["q2"][idx][sl]
        for _rep in range(n_os):
            v1 = _four_array(muons_from_kinematics(pt1s, eta1s, phi1s))
            v2 = _four_array(muons_from_kinematics(pt2s, eta2s, phi2s))
            entries = kernel.sample(onia_pt, rng=rng_kernel)
            v1, v2 = kernel.apply_entries(v1, v2, entries)
            d1 = kin_from_muons(_four_dict(v1))
            d2 = kin_from_muons(_four_dict(v2))
            w_rep = w_s / float(n_os)
            gen1 = list(iter_b0_copies(d1["pt"], d1["eta"], d1["phi"], q1s,
                                       n_os=1, rng=rng_b0, model=model,
                                       chunk=args.chunk))
            gen2 = list(iter_b0_copies(d2["pt"], d2["eta"], d2["phi"], q2s,
                                       n_os=1, rng=rng_b0, model=model,
                                       chunk=args.chunk))
            for a, b in zip(gen1, gen2):
                good = acceptance_mask(a["pt"], a["eta"], b["pt"], b["eta"])
                if not np.any(good):
                    continue
                t = a["truth_index"][good]
                cells = cell_labels(a["pt"][good], a["eta"][good],
                                    b["pt"][good], b["eta"][good])
                m = mass_from_kin(a["pt"][good], a["eta"][good], a["phi"][good],
                                  b["pt"][good], b["eta"][good], b["phi"][good])
                n_entries_total += acc.add(m, cells, w_rep[t], ev_s[t])
    fin = acc.finish()

    tag = "z_%s" % args.tag
    outnpz = os.path.join(PROJECT, "work", "closure", "chain_e_z_gendor_%s.npz" % args.tag)
    np.savez(outnpz,
             global_bin=fin["global_bin"], event_index=fin["event_index"],
             weight=fin["weight"], region=np.array("z"))
    out = {
        "task": "T8a-r V5.2", "tag": args.tag,
        "purpose": "C-Z E chain with gen-level (post-FSR) donor kinematics",
        "inputs": {"pseudo": args.pseudo, "sigma_source": args.sigma_source,
                   "mass_table": args.mass_table, "kernel": args.kernel},
        "n_pseudo_events": n_events,
        "n_input_pairs": int(reco["pt1"].size),
        "n_selected_pairs": n_sel,
        "sum_selected_weight": float(np.sum(sample.weight)),
        "n_os": n_os,
        "fsr_applied_per_copy": True, "fsr_redraw_per_copy": True,
        "embed_diag": {k: v for k, v in sample.diag.items() if k != "cells"},
        "embed_cells": {str(k): v for k, v in sample.diag["cells"].items()},
        "donor": {"source": "12353 gen_pt/eta/phi (post-FSR) of the same events",
                  "rebuild_mass_dev_GeV": donor_dev,
                  "mean_pt_ratio_donor_over_reco_1": float(np.mean(donor["pt1"] / sample.truth_pt1)),
                  "n_entries": int(fin["global_bin"].size),
                  "sum_weight": float(fin["weight"].sum())},
        "seeds": {"embed": SEED_EMBED, "kernel_draw": SEED_KERNEL_DRAW, "b0": SEED_B0},
        "wall_s": round(time.time() - t0, 1),
    }
    return out, outnpz


# ----------------------------- fitting (V4 estimator) -----------------------------
CELLS_Z = [cellgrid.cell_index(i, j) for i, j in cellgrid.cells_for("z")]


def load_chain(path, region="z"):
    d = np.load(path)
    if region + "__global_bin" in d.files:
        return d[region + "__global_bin"], d[region + "__weight"]
    return d["global_bin"], d["weight"]


def hist(gb, w, cells, nb=NB_Z, lo=Z_LO, hi=Z_HI):
    cell = np.asarray(gb) // nb
    b = np.asarray(gb) % nb
    mask = np.isin(cell, cells)
    b = b[mask]; ww = np.asarray(w)[mask]
    h = np.bincount(b, weights=ww, minlength=nb)
    h2 = np.bincount(b, weights=ww ** 2, minlength=nb)
    hi = nb if hi is None else hi
    return h[lo:hi], h2[lo:hi], int(mask.sum())


def fit_hist(h, h2, statistic="pearson"):
    return af.multi_start(af.fit_weighted_sim, h, h2, "z",
                          background="exponential", statistic=statistic,
                          sigma0s=(0.5, 1.0, 2.0, 3.0))


def summary(res):
    return {"params": [float(v) for v in res.params],
            "errors": [float(v) for v in res.errors],
            "chi2": float(res.chi2), "ndf": int(res.ndf),
            "chi2_ndf": float(res.chi2 / res.ndf) if res.ndf else None,
            "objective": float(res.objective),
            "converged": bool(res.converged),
            "at_bound": {k: bool(v) for k, v in res.at_bound.items()},
            "statistic": res.extra.get("statistic")}


def rel_of(o, e):
    po, pe = o["params"], e["params"]
    return {"rel_mu_pct": 100.0 * (pe[1] / po[1] - 1.0),
            "rel_sigma_pct": 100.0 * (pe[2] / po[2] - 1.0),
            "mu_o": po[1], "sigma_o": po[2], "mu_e": pe[1], "sigma_e": pe[2],
            "sigma_o_err": o["errors"][2], "sigma_e_err": e["errors"][2]}


def fit_compare(o_path, e_path):
    gb_o, w_o = load_chain(o_path, "z")
    gb_e, w_e = load_chain(e_path, "z")
    h_o, h2_o, n_o = hist(gb_o, w_o, CELLS_Z)
    h_e, h2_e, n_e = hist(gb_e, w_e, CELLS_Z)
    o = summary(fit_hist(h_o, h2_o))
    e = summary(fit_hist(h_e, h2_e))
    cells = {}
    for cell in CELLS_Z:
        ho, h2o, no = hist(gb_o, w_o, [cell])
        he, h2e, ne = hist(gb_e, w_e, [cell])
        try:
            ro = summary(fit_hist(ho, h2o))
            re = summary(fit_hist(he, h2e))
            rc = rel_of(ro, re)
            rc.update({"n_entries_o": no, "n_entries_e": ne,
                       "converged_o": ro["converged"], "converged_e": re["converged"],
                       "at_bound_o": ro["at_bound"], "at_bound_e": re["at_bound"],
                       "chi2_ndf_o": ro["chi2_ndf"], "chi2_ndf_e": re["chi2_ndf"]})
        except Exception as exc:  # pragma: no cover - diagnostic table
            rc = {"error": "%s: %s" % (type(exc).__name__, exc)}
        cells[str(cell)] = rc
    return {"n_entries_o": n_o, "n_entries_e": n_e,
            "sum_w_o": float(h_o.sum()), "sum_w_e": float(h_e.sum()),
            "O": o, "E": e, "rel": rel_of(o, e), "per_cell": cells}


def _sanitize(obj):
    """Recursively make a payload json-safe (NaN/Inf -> None, numpy scalars -> Python)."""
    import math
    if isinstance(obj, dict):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pseudo", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/cz_pseudo_val.npz")
    ap.add_argument("--sigma-source", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U4_anchor_fits.json")
    ap.add_argument("--mass-table", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/z_mass_table_v1.npz")
    ap.add_argument("--kernel", default="D:/otus_program_data/otus_fastsim/priors/fsr_v2/fsr_kernel_v1.npz")
    ap.add_argument("--tag", default="nominal")
    ap.add_argument("--n-os", type=int, default=N_OS)
    ap.add_argument("--chunk", type=int, default=200_000)
    ap.add_argument("--out-json", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V5_2_gen_donor.json")
    ap.add_argument("--reuse-npz", action="store_true",
                    help="skip generation and fit the existing ntuple")
    args = ap.parse_args()
    t0 = time.time()

    outnpz = os.path.join(PROJECT, "work", "closure", "chain_e_z_gendor_%s.npz" % args.tag)
    meta = {}
    if args.reuse_npz and os.path.exists(outnpz):
        # recover the generation metadata from the matching JSON if present
        jpath = os.path.join(PROJECT, "verify", "T8a-r", "V5_2_gen_donor.json")
        if os.path.exists(jpath):
            with open(jpath, "r", encoding="utf-8") as fh:
                meta = json.load(fh).get("generation", {})
        wall_gen = float(meta.get("wall_s", 0.0))
    else:
        meta, outnpz = build_chain(args)
        wall_gen = meta["wall_s"]

    cmp_gen = fit_compare(
        os.path.join(PROJECT, "work", "closure", "chain_o_cz.npz"), outnpz)
    cmp_reco = fit_compare(
        os.path.join(PROJECT, "work", "closure", "chain_o_cz.npz"),
        os.path.join(PROJECT, "work", "closure", "chain_e_z_nominal_nominal_nominal.npz"))

    diff_pp = {
        "rel_mu_pp": cmp_gen["rel"]["rel_mu_pct"] - cmp_reco["rel"]["rel_mu_pct"],
        "rel_sigma_pp": cmp_gen["rel"]["rel_sigma_pct"] - cmp_reco["rel"]["rel_sigma_pct"],
    }
    per_cell_diff = {}
    for cell in cmp_gen["per_cell"]:
        a = cmp_gen["per_cell"][cell]; b = cmp_reco["per_cell"].get(cell, {})
        if "rel_sigma_pct" in a and "rel_sigma_pct" in b:
            per_cell_diff[cell] = {
                "rel_mu_pp": a["rel_mu_pct"] - b["rel_mu_pct"],
                "rel_sigma_pp": a["rel_sigma_pct"] - b["rel_sigma_pct"]}
        else:
            per_cell_diff[cell] = {"note": "one of the two fits failed"}

    donor_resolution_excluded = bool(abs(diff_pp["rel_sigma_pp"]) < 1.0)
    gb_all, w_all = load_chain(outnpz, "z")
    doc = {
        "task": "T8a-r V5.2",
        "purpose": ("C-Z E chain with the gen-level (post-FSR) 12353 muon pair as "
                    "the donor; everything else identical to the C-Z E chain. "
                    "Tests whether the E-chain width excess comes from donor resolution."),
        "criterion": ("V5 item 5: if |rel_sigma(gen donor) - rel_sigma(reco donor)| "
                      "< 1 percentage point, donor resolution is excluded as the explanation"),
        "generation": meta,
        "n_entries": int(gb_all.size),
        "sum_w": float(np.sum(w_all)),
        "n_entries_in_fit": cmp_gen["n_entries_e"],
        "sum_w_in_fit": cmp_gen["sum_w_e"],
        "comparison_gen_donor": cmp_gen,
        "comparison_reco_donor": cmp_reco,
        "gen_minus_reco_pp": diff_pp,
        "per_cell_gen_minus_reco_pp": per_cell_diff,
        "conclusion": {
            "reco_donor_rel_mu_pct": cmp_reco["rel"]["rel_mu_pct"],
            "reco_donor_rel_sigma_pct": cmp_reco["rel"]["rel_sigma_pct"],
            "gen_donor_rel_mu_pct": cmp_gen["rel"]["rel_mu_pct"],
            "gen_donor_rel_sigma_pct": cmp_gen["rel"]["rel_sigma_pct"],
            "difference_rel_mu_pp": diff_pp["rel_mu_pp"],
            "difference_rel_sigma_pp": diff_pp["rel_sigma_pp"],
            "donor_resolution_excluded": donor_resolution_excluded,
            "note": ("donor_resolution_excluded is true iff |diff_rel_sigma| < 1 pp "
                     "(pre-registered V5 item 5 criterion); no rule is changed by it"),
        },
        "files": {"ntuple": os.path.relpath(outnpz, PROJECT).replace("\\", "/")},
        "wall_s": round(time.time() - t0, 1),
        "wall_generation_s": wall_gen,
    }
    dest = os.path.join(PROJECT, args.out_json)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, "w", encoding="utf-8") as fh:
        json.dump(_sanitize(doc), fh, indent=2, allow_nan=False)
    print(json.dumps({
        "n_entries_gen": cmp_gen["n_entries_e"],
        "sum_w_gen": cmp_gen["sum_w_e"],
        "rel_gen": cmp_gen["rel"],
        "rel_reco": cmp_reco["rel"],
        "diff_pp": diff_pp,
        "donor_resolution_excluded": donor_resolution_excluded,
        "n_selected": meta.get("n_selected_pairs"),
        "donor_mass_dev": (meta.get("donor") or {}).get("rebuild_mass_dev_GeV"),
        "wall_s": doc["wall_s"], "wall_gen_s": wall_gen,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())