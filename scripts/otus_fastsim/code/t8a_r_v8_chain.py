# -*- coding: utf-8 -*-
"""T8a-r V8 prediction chain: V6 embedded truth -> FSR kernel -> B0 -> acceptance -> per-cell hist.

One (region, fsr|nofsr) run at a time.  The kernel entry is drawn once per truth
pair (V8 wording: truth -> kernel -> B0); the B0 noise is redrawn n_os times per
pair and the repetition weight is w / n_os.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from otus_fastsim.anchors import cells as cellgrid
from otus_fastsim.anchors.fit import WINDOWS
from otus_fastsim.closure.chains import mass_from_kin
from otus_fastsim.closure.pseudo import acceptance_mask, iter_b0_copies, load_b0
from otus_fastsim.truth.fsr_kernel import FsrKernel, PT_EDGES
from otus_fastsim.truth.rebuild import kin_from_muons, muons_from_kinematics

PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SEED = 20261108
N_OS = {"jpsi": 200, "psi2s": 200, "ups1s": 200, "z": 50}
WINDOW = {"jpsi": WINDOWS["jpsi"], "psi2s": WINDOWS["psi2s"],
          "ups1s": WINDOWS["ups"], "z": WINDOWS["z"]}


def _four(pt, eta, phi, mass=0.1056583755):
    k = muons_from_kinematics(pt, eta, phi, mass=mass)
    return k, np.stack([k["e"], k["px"], k["py"], k["pz"]], axis=-1)


def _kin(v):
    return kin_from_muons({"e": v[:, 0], "px": v[:, 1], "py": v[:, 2], "pz": v[:, 3]})


def apply_kernel(kernel_nom, kernel_single, pt1, eta1, phi1, pt2, eta2, phi2, onia_pt, rng):
    """Apply one kernel entry per pair; blocked pT bins fall back to 'single'."""
    k1, v1 = _four(pt1, eta1, phi1)
    k2, v2 = _four(pt2, eta2, phi2)
    bins = kernel_nom.bins_of(onia_pt)
    allowed = np.array([b["weight"].size > 0 for b in kernel_nom.bins], dtype=bool)
    ok = allowed[bins]
    out1 = np.empty_like(v1)
    out2 = np.empty_like(v2)
    for mask, kern in ((ok, kernel_nom), (~ok, kernel_single)):
        if not np.any(mask):
            continue
        ent = kern.sample(onia_pt[mask], rng=rng)
        a, b = kern.apply_entries(v1[mask], v2[mask], ent)
        out1[mask] = a
        out2[mask] = b
    kk1 = _kin(out1)
    kk2 = _kin(out2)
    return kk1, kk2, int(ok.sum()), int((~ok).sum())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", required=True, choices=("jpsi", "psi2s", "ups1s", "z"))
    ap.add_argument("--variant", required=True, choices=("fsr", "nofsr"))
    ap.add_argument("--n-os", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=50000)
    ap.add_argument("--out-dir", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r_v8_hist")
    ap.add_argument("--tag", default="nominal")
    args = ap.parse_args()
    t0 = time.time()
    region = args.region
    n_os = int(args.n_os) if args.n_os else N_OS[region]

    truth_dir = os.path.join(PROJECT, "work", "truth", "embed_v1", region)
    files = sorted(f for f in os.listdir(truth_dir)
                   if f.endswith("__nominal.npz"))
    kpath = os.path.join(PROJECT, "work", "priors", "fsr_v2", "fsr_kernel_v1.npz")
    kstate = region
    kern_nom = FsrKernel.load(kpath, state=kstate, variant="nominal")
    kern_single = FsrKernel.load(kpath, state=kstate, variant="single")
    lo, hi, bw = WINDOW[region]
    nb = int(round((hi - lo) / bw))
    edges = lo + bw * np.arange(nb + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])

    model = load_b0()
    rng_k = np.random.default_rng(SEED)
    rng_b = np.random.default_rng(SEED + 1)
    hist = np.zeros((cellgrid.N_CELLS, nb))
    var = np.zeros((cellgrid.N_CELLS, nb))
    n_pairs = 0
    n_ok_bin = 0
    n_fallback = 0
    n_acc = 0
    for fname in files:
        d = np.load(os.path.join(truth_dir, fname))
        pt1 = d["pt1"].astype(np.float64); eta1 = d["eta1"].astype(np.float64); phi1 = d["phi1"].astype(np.float64)
        pt2 = d["pt2"].astype(np.float64); eta2 = d["eta2"].astype(np.float64); phi2 = d["phi2"].astype(np.float64)
        q1 = d["q1"].astype(np.float64); q2 = d["q2"].astype(np.float64)
        w = d["weight"].astype(np.float64)
        onia_pt = np.hypot(pt1 * np.cos(phi1) + pt2 * np.cos(phi2),
                           pt1 * np.sin(phi1) + pt2 * np.sin(phi2))
        n = pt1.size
        n_pairs += n
        for start in range(0, n, args.chunk):
            sl = slice(start, min(start + args.chunk, n))
            p1, e1, f1 = pt1[sl], eta1[sl], phi1[sl]
            p2, e2, f2 = pt2[sl], eta2[sl], phi2[sl]
            qq1, qq2 = q1[sl], q2[sl]
            ww = w[sl] / float(n_os)
            if args.variant == "fsr":
                kk1, kk2, nok, nfb = apply_kernel(kern_nom, kern_single, p1, e1, f1, p2, e2, f2,
                                                 onia_pt[sl], rng_k)
                n_ok_bin += nok; n_fallback += nfb
            else:
                kk1 = {"pt": p1, "eta": e1, "phi": f1}
                kk2 = {"pt": p2, "eta": e2, "phi": f2}
            g1 = iter_b0_copies(kk1["pt"], kk1["eta"], kk1["phi"], qq1, n_os=n_os,
                                rng=rng_b, model=model, chunk=20000)
            g2 = iter_b0_copies(kk2["pt"], kk2["eta"], kk2["phi"], qq2, n_os=n_os,
                                rng=rng_b, model=model, chunk=20000)
            for a, b in zip(g1, g2):
                good = acceptance_mask(a["pt"], a["eta"], b["pt"], b["eta"])
                if not np.any(good):
                    continue
                t = a["truth_index"][good]
                n_acc += int(good.sum())
                cells = cellgrid.assign(a["pt"][good], a["eta"][good],
                                        b["pt"][good], b["eta"][good],
                                        apply_muon_selection=False)["cell"]
                m = mass_from_kin(a["pt"][good], a["eta"][good], a["phi"][good],
                                  b["pt"][good], b["eta"][good], b["phi"][good])
                inwin = (m >= lo) & (m < hi) & (cells >= 0)
                if not np.any(inwin):
                    continue
                ib = np.minimum(((m[inwin] - lo) / bw).astype(np.int64), nb - 1)
                idx = cells[inwin].astype(np.int64) * nb + ib
                hist.ravel()[:] += np.bincount(idx, weights=ww[t][inwin], minlength=cellgrid.N_CELLS * nb)
                var.ravel()[:] += np.bincount(idx, weights=(ww[t][inwin]) ** 2, minlength=cellgrid.N_CELLS * nb)
    os.makedirs(os.path.join(PROJECT, args.out_dir), exist_ok=True)
    out = os.path.join(PROJECT, args.out_dir, "%s_%s_%s.npz" % (region, args.variant, args.tag))
    np.savez(out, hist=hist, sumw2=var, edges=edges, centres=centres,
             region=np.array(region), n_os=np.array(n_os))
    meta = {"task": "T8a-r", "step": "V8", "region": region, "variant": args.variant,
            "n_os": n_os, "kernel_entry_mode": "one entry per truth pair",
            "n_pairs": int(n_pairs), "n_ok_bin": int(n_ok_bin), "n_fallback_bin": int(n_fallback),
            "n_accepted_copies": int(n_acc), "seed_kernel": SEED, "seed_b0": SEED + 1,
            "window": [lo, hi, bw], "n_bins": nb, "files": files,
            "hist_sum": float(hist.sum()), "wall_s": round(time.time() - t0, 1)}
    with open(out.replace(".npz", ".json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())