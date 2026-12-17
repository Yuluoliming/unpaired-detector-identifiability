# -*- coding: utf-8 -*-
"""T8a-r2 W5.1 / W5.3: C-Z chain variants around the nominal E chain.

Jobs
----
erepro : reproduce the stored nominal E chain (kernel + sampled U3 line shape)
         exactly, to validate the chain simulator before using it.
eprime : E' chain -- the same embedding selection, but the donor pair is
         rebuilt at *its own* 12353 generator-level post-radiation mass
         (computed from gen_pt/eta/phi), no line-shape draw and no FSR kernel.
scan   : E' chain with the kernel entries rescaled as
         (1 - x) -> (1 + s) * (1 - x) for both muons (delta-theta, delta-phi
         unchanged); s = -0.50 .. +0.20 in steps of 0.05.

Charge handling
---------------
The stored E chain (`code/t8a_u6_e.py`) passes `q1[sl]` / `q2[sl]` to
`iter_b0_copies`, where sl indexes the *selected* array, not the pseudo-data
row.  `--charge-mode e` reproduces that; `--charge-mode align` uses the
per-event charge `q1[sample.event_index]` (what the O leg uses).  Both are
kept so the two can be compared.

Every run writes work/closure/w5_hist/<label>.npz with the (20, 2000) weighted
histogram and sum-of-weights-squared, plus metadata.  The eprime job also
writes the full chain npz (global_bin / event_index / weight) for provenance.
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
from otus_fastsim.truth.fsr_kernel import FsrKernel
from otus_fastsim.truth.rebuild import (
    kin_from_muons,
    mass_of,
    muons_from_kinematics,
    rebuild_at_mass_4vec,
)

PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
N_OS = 50
SEED_EMBED = 20261107
SEED_KERNEL_DRAW = 20261107
SEED_B0 = 20261108
CHUNK = 200_000
KERNEL = "D:/otus_program_data/otus_fastsim/priors/fsr_v2/fsr_kernel_v1.npz"
MASS_TABLE = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/z_mass_table_v1.npz"
SIGMA_SOURCE = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U4_anchor_fits.json"
PSEUDO = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/cz_pseudo_val.npz"
HIST_DIR = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/w5_hist"
X_FLOOR = 1e-3


def _cell_records(obj) -> dict:
    if not isinstance(obj, dict):
        return {}
    return {k: v for k, v in obj.items() if isinstance(v, dict) and "nominal" in v}


def sigma_table(path: str, region_key: str) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    nested = payload.get("cells")
    cells = {}
    if isinstance(nested, dict):
        cells = _cell_records(nested.get(region_key))
        if not cells:
            cells = _cell_records(nested)
    if not cells:
        cells = _cell_records(payload.get(region_key))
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
    z = np.load(path)
    m = np.sort(z["onia_m"].astype(np.float64))
    m = m[(m >= lo) & (m <= hi)]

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


def stage2(truth, onia_pt, event_index, q_use, kernel, s_shift, model,
           charge_mode, save_chain=None):
    t0 = time.time()
    n_sel = truth["pt1"].size
    acc = ChainAccumulator("z")
    rng_kernel = np.random.default_rng(SEED_KERNEL_DRAW)
    rng_b0 = np.random.default_rng(SEED_B0)
    n_clip_mu = 0
    n_clip_pairs = 0
    for start in range(0, n_sel, CHUNK):
        stop = min(start + CHUNK, n_sel)
        sl = slice(start, stop)
        pt1s = np.asarray(truth["pt1"][sl], dtype=np.float64)
        eta1s = np.asarray(truth["eta1"][sl], dtype=np.float64)
        phi1s = np.asarray(truth["phi1"][sl], dtype=np.float64)
        pt2s = np.asarray(truth["pt2"][sl], dtype=np.float64)
        eta2s = np.asarray(truth["eta2"][sl], dtype=np.float64)
        phi2s = np.asarray(truth["phi2"][sl], dtype=np.float64)
        w_s = np.ones(stop - start, dtype=np.float64)
        ev_s = np.asarray(event_index[sl], dtype=np.int64)
        q1s = np.asarray(q_use[0][sl], dtype=np.float64)
        q2s = np.asarray(q_use[1][sl], dtype=np.float64)
        for _rep in range(N_OS):
            v1 = _four_array(muons_from_kinematics(pt1s, eta1s, phi1s))
            v2 = _four_array(muons_from_kinematics(pt2s, eta2s, phi2s))
            if kernel is not None:
                entries = kernel.sample(np.asarray(onia_pt[sl], dtype=np.float64),
                                        rng=rng_kernel)
                if s_shift != 0.0:
                    n_bad_mu = 0
                    n_bad_ev = 0
                    bad_any = np.zeros(entries.shape[0], dtype=bool)
                    for col in (0, 3):
                        x = 1.0 - (1.0 + s_shift) * (1.0 - entries[:, col])
                        bad = x <= 0.0
                        if np.any(bad):
                            n_bad_mu += int(np.count_nonzero(bad))
                            bad_any |= bad
                            x = np.where(bad, X_FLOOR, x)
                        entries[:, col] = x
                    n_clip_mu += n_bad_mu
                    n_clip_pairs += int(np.count_nonzero(bad_any))
                v1, v2 = kernel.apply_entries(v1, v2, entries)
            k1 = kin_from_muons(_four_dict(v1))
            k2 = kin_from_muons(_four_dict(v2))
            w_rep = w_s / float(N_OS)
            gen1 = list(iter_b0_copies(k1["pt"], k1["eta"], k1["phi"], q1s,
                                       n_os=1, rng=rng_b0, model=model, chunk=CHUNK))
            gen2 = list(iter_b0_copies(k2["pt"], k2["eta"], k2["phi"], q2s,
                                       n_os=1, rng=rng_b0, model=model, chunk=CHUNK))
            for a, b in zip(gen1, gen2):
                good = acceptance_mask(a["pt"], a["eta"], b["pt"], b["eta"])
                if not np.any(good):
                    continue
                t = a["truth_index"][good]
                cells = cell_labels(a["pt"][good], a["eta"][good],
                                    b["pt"][good], b["eta"][good])
                m = mass_from_kin(a["pt"][good], a["eta"][good], a["phi"][good],
                                  b["pt"][good], b["eta"][good], b["phi"][good])
                acc.add(m, cells, w_rep[t], ev_s[t])
    fin = acc.finish()
    h = acc.histogram()
    h2 = acc.sumw2_histogram()
    out = {
        "h": np.asarray(h, dtype=np.float64),
        "h2": np.asarray(h2, dtype=np.float64),
        "n_entries": int(fin["global_bin"].size),
        "sum_w": float(fin["weight"].sum()),
        "wall_s": round(time.time() - t0, 2),
        "charge_mode": charge_mode,
        "s_shift": float(s_shift),
        "n_clip_mu": int(n_clip_mu),
        "n_clip_pairs": int(n_clip_pairs),
    }
    if save_chain:
        np.savez(save_chain,
                 global_bin=fin["global_bin"], event_index=fin["event_index"],
                 weight=fin["weight"], region=np.array("z"))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, choices=("erepro", "eprime", "scan"))
    ap.add_argument("--charge-mode", default="e", choices=("e", "align"))
    ap.add_argument("--s-list", default="all",
                    help="comma list of s values, or 'all' for -0.50..+0.20 step 0.05")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    t_start = time.time()

    pseudo = np.load(os.path.join(PROJECT, PSEUDO))
    pt1 = pseudo["reco_pt1"]; eta1 = pseudo["reco_eta1"]; phi1 = pseudo["reco_phi1"]
    q1 = pseudo["reco_q1"].astype(np.float64)
    pt2 = pseudo["reco_pt2"]; eta2 = pseudo["reco_eta2"]; phi2 = pseudo["reco_phi2"]
    q2 = pseudo["reco_q2"].astype(np.float64)
    gen_m = mass_from_kin(pseudo["gen_pt1"], pseudo["gen_eta1"], pseudo["gen_phi1"],
                          pseudo["gen_pt2"], pseudo["gen_eta2"], pseudo["gen_phi2"])

    sigma = sigma_table(os.path.join(PROJECT, SIGMA_SOURCE), "z")
    sampler = mass_sampler_from_table(os.path.join(PROJECT, MASS_TABLE))
    sample = embed_pairs(pt1, eta1, phi1, q1, pt2, eta2, phi2, q2,
                         region="z", sigma_by_cell=sigma,
                         rng=np.random.default_rng(SEED_EMBED), fsr=None,
                         variant="nominal", mass=None, mass_sampler=sampler)
    idx = np.asarray(sample.event_index, dtype=np.int64)
    n_sel = int(sample.weight.size)
    print("stage1: n_pairs=%d n_selected=%d rebuild_dev=%.3e"
          % (pt1.size, n_sel, sample.rebuild_mass_dev), flush=True)

    if args.charge_mode == "e":
        q_use = (q1, q2)
    else:
        q_use = (q1[idx], q2[idx])
    agree = float(np.mean(q_use[0][:n_sel] == q1[idx]))
    print("charge_mode=%s  q1 agreement with per-event charge = %.6f"
          % (args.charge_mode, agree), flush=True)

    truth = {"pt1": np.asarray(sample.truth_pt1, dtype=np.float64),
             "eta1": np.asarray(sample.truth_eta1, dtype=np.float64),
             "phi1": np.asarray(sample.truth_phi1, dtype=np.float64),
             "pt2": np.asarray(sample.truth_pt2, dtype=np.float64),
             "eta2": np.asarray(sample.truth_eta2, dtype=np.float64),
             "phi2": np.asarray(sample.truth_phi2, dtype=np.float64)}
    onia_pt = np.asarray(sample.onia_pt, dtype=np.float64)
    event_index = idx

    if args.job == "eprime":
        m0 = np.asarray(gen_m[idx], dtype=np.float64)
        n_low = int(np.count_nonzero(m0 < 0.3))
        if n_low:
            m0 = np.where(m0 < 0.3, 0.3, m0)
        print("E': m_gen(idx) min=%.6f max=%.6f median=%.6f  clipped<0.3: %d"
              % (m0.min(), m0.max(), np.median(m0), n_low), flush=True)
        mu1, mu2 = rebuild_at_mass_4vec(pt1[idx], eta1[idx], phi1[idx],
                                        pt2[idx], eta2[idx], phi2[idx], m0)
        m_built = mass_of({k: mu1[k] + mu2[k] for k in ("px", "py", "pz", "e")})
        print("E': rebuild mass dev max=%.3e" % float(np.max(np.abs(m_built - m0))), flush=True)
        k1 = kin_from_muons(mu1)
        k2 = kin_from_muons(mu2)
        truth = {"pt1": np.asarray(k1["pt"]), "eta1": np.asarray(k1["eta"]),
                 "phi1": np.asarray(k1["phi"]), "pt2": np.asarray(k2["pt"]),
                 "eta2": np.asarray(k2["eta"]), "phi2": np.asarray(k2["phi"])}
        kernel = None
        s_list = [0.0]
        label = "eprime_%s%s" % (args.charge_mode, args.tag)
        chain_path = os.path.join(PROJECT, "work", "closure",
                                  "chain_e_z_genmass_%s.npz" % args.charge_mode)
    elif args.job == "erepro":
        kernel = FsrKernel.load(os.path.join(PROJECT, KERNEL), state="z")
        s_list = [0.0]
        label = "erepro_%s%s" % (args.charge_mode, args.tag)
        chain_path = None
    else:
        kernel = FsrKernel.load(os.path.join(PROJECT, KERNEL), state="z")
        if args.s_list == "all":
            s_list = [round(-0.50 + 0.05 * i, 2) for i in range(15)]
        else:
            s_list = [float(v) for v in args.s_list.split(",")]
        label = None
        chain_path = None

    model = load_b0()
    results = {}
    os.makedirs(os.path.join(PROJECT, HIST_DIR), exist_ok=True)
    for s in s_list:
        if args.job == "scan":
            tag = "scan_s%+.2f_%s%s" % (s, args.charge_mode, args.tag)
        else:
            tag = label
        res = stage2(truth, onia_pt, event_index, q_use, kernel, s, model,
                     args.charge_mode, save_chain=chain_path)
        res["label"] = tag
        res["s"] = float(s)
        np.savez(os.path.join(PROJECT, HIST_DIR, tag + ".npz"), **res)
        results[tag] = {k: v for k, v in res.items() if k not in ("h", "h2")}
        print(json.dumps(results[tag], indent=None), flush=True)

    meta = {
        "job": args.job, "charge_mode": args.charge_mode,
        "n_pairs": int(pt1.size), "n_selected": n_sel,
        "charge_agreement": agree,
        "gen_m_idx_min": float(np.min(gen_m[idx])),
        "gen_m_idx_max": float(np.max(gen_m[idx])),
        "seeds": {"embed": SEED_EMBED, "kernel_draw": SEED_KERNEL_DRAW, "b0": SEED_B0},
        "n_os": N_OS, "chunk": CHUNK, "runs": results,
        "wall_s": round(time.time() - t_start, 2),
    }
    with open(os.path.join(PROJECT, HIST_DIR,
                           "meta_%s_%s%s.json" % (args.job, args.charge_mode, args.tag)),
              "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    print(json.dumps({k: meta[k] for k in ("job", "charge_mode", "n_selected", "wall_s")},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())