
# -*- coding: utf-8 -*-
"""T8a-r2 W3: Upsilon prediction with the 1S+2S+3S components (R16 compliant).

For one component (1S/2S/3S) the V6 embedded truth kinematics are rebuilt to that
component's mass, dressed with the 1S kernel (for 2S/3S the kernel's 1-x is scaled by
the log(m^2/m_mu^2) ratio recorded as an approximation in the JSON), pushed through B0
(n_os copies) and the acceptance, and histogrammed per anchor cell.
"""
from __future__ import annotations

import argparse, json, os, time

import numpy as np

from otus_fastsim.anchors import cells as cellgrid
from otus_fastsim.anchors.fit import WINDOWS
from otus_fastsim.closure.chains import mass_from_kin
from otus_fastsim.closure.pseudo import acceptance_mask, iter_b0_copies, load_b0
from otus_fastsim.truth.fsr_kernel import FsrKernel
from otus_fastsim.truth.rebuild import kin_from_muons, rebuild_at_mass_4vec

PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MASS = {"1S": 9.4603, "2S": 10.02326, "3S": 10.3552}
M_MU = 0.1056583755
SEED_KERNEL, SEED_B0 = 20261109, 20261110
N_OS = 200


def _kin_from(pt, eta, phi):
    return {"pt": pt, "eta": eta, "phi": phi}


def _array(k):
    return np.stack([k["e"], k["px"], k["py"], k["pz"]], axis=-1)


def scale_entries(entries, r):
    e = entries.copy()
    e[:, 0] = 1.0 - (1.0 - e[:, 0]) * r
    e[:, 3] = 1.0 - (1.0 - e[:, 3]) * r
    return e


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--component", required=True, choices=("1S", "2S", "3S"))
    ap.add_argument("--variant", default="plain", choices=("plain", "massratio"))
    ap.add_argument("--n-os", type=int, default=N_OS)
    ap.add_argument("--chunk", type=int, default=50000)
    ap.add_argument("--max-pairs", type=int, default=0)
    ap.add_argument("--out-dir", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r2_w3_hist")
    args = ap.parse_args()
    t0 = time.time()
    m_nS = MASS[args.component]
    r = (np.log(m_nS * m_nS / (M_MU * M_MU))
         / np.log(MASS["1S"] ** 2 / (M_MU * M_MU)))
    kpath = os.path.join(PROJECT, "work", "priors", "fsr_v2", "fsr_kernel_v1.npz")
    kern = FsrKernel.load(kpath, state="ups1s", variant="nominal")
    lo, hi, bw = WINDOWS["ups"]
    nb = int(round((hi - lo) / bw))
    edges = lo + bw * np.arange(nb + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    model = load_b0()
    rng_k = np.random.default_rng(SEED_KERNEL)
    rng_b = np.random.default_rng(SEED_B0)
    hist = np.zeros((cellgrid.N_CELLS, nb))
    var = np.zeros((cellgrid.N_CELLS, nb))
    n_pairs = n_acc = 0
    tdir = os.path.join(PROJECT, "work", "truth", "embed_v1", "ups1s")
    files = sorted(f for f in os.listdir(tdir) if f.endswith("__nominal.npz"))
    for fname in files:
        d = np.load(os.path.join(tdir, fname))
        pt1 = d["pt1"].astype(np.float64); eta1 = d["eta1"].astype(np.float64); phi1 = d["phi1"].astype(np.float64)
        pt2 = d["pt2"].astype(np.float64); eta2 = d["eta2"].astype(np.float64); phi2 = d["phi2"].astype(np.float64)
        q1 = d["q1"].astype(np.float64); q2 = d["q2"].astype(np.float64)
        w = d["weight"].astype(np.float64)
        n = pt1.size
        n_pairs += n
        if args.max_pairs and n_pairs > args.max_pairs:
            keep = max(0, n - (n_pairs - args.max_pairs))
            pt1, eta1, phi1 = pt1[:keep], eta1[:keep], phi1[:keep]
            pt2, eta2, phi2 = pt2[:keep], eta2[:keep], phi2[:keep]
            q1, q2, w = q1[:keep], q2[:keep], w[:keep]
            n = keep
            n_pairs = args.max_pairs
        for start in range(0, n, args.chunk):
            sl = slice(start, min(start + args.chunk, n))
            p1, e1, f1 = pt1[sl], eta1[sl], phi1[sl]
            p2, e2, f2 = pt2[sl], eta2[sl], phi2[sl]
            qq1, qq2 = q1[sl], q2[sl]
            ww = w[sl] / float(args.n_os)
            if args.variant == "massratio":
                f = m_nS / MASS["1S"]
                p1, p2 = p1 * f, p2 * f
            mu1, mu2 = rebuild_at_mass_4vec(p1, e1, f1, p2, e2, f2, m_nS)
            onia_pt = np.hypot(mu1["px"] + mu2["px"], mu1["py"] + mu2["py"])
            ent = kern.sample(onia_pt, rng=rng_k)
            if args.component != "1S":
                ent = scale_entries(ent, r)
            a1, a2 = kern.apply_entries(_array(mu1), _array(mu2), ent)
            k1 = kin_from_muons({"e": a1[:, 0], "px": a1[:, 1], "py": a1[:, 2], "pz": a1[:, 3]})
            k2 = kin_from_muons({"e": a2[:, 0], "px": a2[:, 1], "py": a2[:, 2], "pz": a2[:, 3]})
            g1 = iter_b0_copies(k1["pt"], k1["eta"], k1["phi"], qq1, n_os=args.n_os,
                                rng=rng_b, model=model, chunk=20000)
            g2 = iter_b0_copies(k2["pt"], k2["eta"], k2["phi"], qq2, n_os=args.n_os,
                                rng=rng_b, model=model, chunk=20000)
            for a, b in zip(g1, g2):
                good = acceptance_mask(a["pt"], a["eta"], b["pt"], b["eta"])
                if not np.any(good):
                    continue
                t = a["truth_index"][good]
                n_acc += int(good.sum())
                cells = cellgrid.assign(a["pt"][good], a["eta"][good], b["pt"][good], b["eta"][good],
                                        apply_muon_selection=False)["cell"]
                m = mass_from_kin(a["pt"][good], a["eta"][good], a["phi"][good],
                                  b["pt"][good], b["eta"][good], b["phi"][good])
                inwin = (m >= lo) & (m < hi) & (cells >= 0)
                if not np.any(inwin):
                    continue
                ib = np.minimum(((m[inwin] - lo) / bw).astype(np.int64), nb - 1)
                idx = cells[inwin].astype(np.int64) * nb + ib
                ww_t = ww[t][inwin]
                hist.ravel()[:] += np.bincount(idx, weights=ww_t, minlength=cellgrid.N_CELLS * nb)
                var.ravel()[:] += np.bincount(idx, weights=ww_t ** 2, minlength=cellgrid.N_CELLS * nb)
    os.makedirs(os.path.join(PROJECT, args.out_dir), exist_ok=True)
    out = os.path.join(PROJECT, args.out_dir, "ups1s_%s_%s.npz" % (args.component, args.variant))
    np.savez(out, hist=hist, sumw2=var, edges=edges, centres=centres,
             component=np.array(args.component), mass=np.array(m_nS), x_scale=np.array(r),
             n_os=np.array(args.n_os))
    meta = {"task": "T8a-r2", "step": "W3", "component": args.component, "variant": args.variant,
            "mass_GeV": m_nS, "x_scale_ln_ratio": float(r), "n_os": args.n_os,
            "kernel_entry_mode": "one entry per rebuilt truth pair",
            "n_pairs": int(n_pairs), "n_accepted_copies": int(n_acc),
            "seed_kernel": SEED_KERNEL, "seed_b0": SEED_B0,
            "window": [lo, hi, bw], "n_bins": nb, "files": files,
            "hist_sum": float(hist.sum()), "wall_s": round(time.time() - t0, 1)}
    with open(out.replace(".npz", ".json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
