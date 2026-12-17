# -*- coding: utf-8 -*-
"""U6 E chain: pseudo-data reco pairs -> embedding -> FSR kernel -> B0 copies -> fit-ready hist.

Two flavours (--sample):
  cz    : C-Z pseudo data from 12353 val (B' matched gen/reco muons); region 'z'.
  conia : C-onia pseudo data per resonance from biased_v1 FSR-on; region = resonance.

Order of operations follows the task book U5/U6:
  peak-window / sideband selection -> rebuild at the resonance mass -> FSR kernel
  -> K_sim (B0 placeholder).  The oversampling repeats are generated one at a
  time so that *every* repetition draws its own kernel entry and its own B0
  noise (U5: "oversampling redraws one kernel entry and one K_sim noise per
  repetition"); the repetition weight is weight / n_os so the total weight of a
  selected pair is unchanged.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from otus_fastsim.anchors import cells as cellgrid
from otus_fastsim.closure.chains import (
    ChainAccumulator,
    cell_labels,
    mass_from_kin,
)
from otus_fastsim.closure.embedchain import embed_pairs
from otus_fastsim.closure.pseudo import acceptance_mask, iter_b0_copies, load_b0
from otus_fastsim.truth.rebuild import kin_from_muons, muons_from_kinematics

PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
N_OS = 50
# Kernel entry draws use the R7 default seed; the K_sim (B0) draws use a
# different value because the task book requires the O and E legs to use
# different seeds (U6).
SEED_KERNEL = 20261107
SEED_KERNEL_DRAW = 20261107
SEED_B0_E = 20261108
# CLI spelling -> FsrKernel.load variant spelling (U3 uses "noMPI").
KVARIANT_LOAD = {"nominal": "nominal", "single": "single", "nompi": "noMPI"}

REGION_MASS = {"jpsi": 3.0969, "psi2s": 3.686097, "ups1s": 9.4603}


def _cell_records(obj) -> dict:
    """Keep only the entries that are fit records (they carry a 'nominal' block)."""
    if not isinstance(obj, dict):
        return {}
    return {k: v for k, v in obj.items() if isinstance(v, dict) and "nominal" in v}


def sigma_table(path: str, region_key: str) -> dict:
    """{cell_index: sigma_GeV} from a U4 fit-table JSON.

    The U4 JSON does not use one layout for every region: the Z cells sit flat
    under "cells" (next to a nested "<region>" table), while the onia tables are
    nested under "cells" -> "<region>". All layouts are tried in turn; entries
    that are not fit records are ignored, so a flat table mixed with nested
    sub-tables still resolves.
    """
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
        if isinstance(params, dict):
            sigma = float(params["sigma"] if "sigma" in params else params["sigma_1S"])
        else:
            sigma = float(params[2])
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
    """dict of component arrays -> (N, 4) array ordered (E, px, py, pz)."""
    return np.stack([np.asarray(mu["e"], dtype=np.float64),
                     np.asarray(mu["px"], dtype=np.float64),
                     np.asarray(mu["py"], dtype=np.float64),
                     np.asarray(mu["pz"], dtype=np.float64)], axis=-1)


def _four_dict(v):
    """(N, 4) array ordered (E, px, py, pz) -> dict of component arrays."""
    v = np.asarray(v, dtype=np.float64)
    return {"px": v[:, 1], "py": v[:, 2], "pz": v[:, 3], "e": v[:, 0]}


def _mass_draws(table_path: str) -> int:
    with np.load(table_path) as z:
        return int(z["onia_m"].size)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", required=True, choices=("cz", "conia"))
    ap.add_argument("--state", default=None, help="resonance for --sample conia")
    ap.add_argument("--kernel", default="D:/otus_program_data/otus_fastsim/priors/fsr_v2/fsr_kernel_v1.npz")
    ap.add_argument("--window-variant", default="nominal", choices=("nominal", "variation"))
    ap.add_argument("--kernel-variant", default="nominal", choices=("nominal", "single", "nompi", "none"))
    ap.add_argument("--sigma-source", required=True)
    ap.add_argument("--mass-table", default=None)
    ap.add_argument("--n-os", type=int, default=N_OS)
    ap.add_argument("--chunk", type=int, default=200_000)
    ap.add_argument("--tag", default="nominal")
    args = ap.parse_args()
    t0 = time.time()

    if args.sample == "cz":
        region = "z"
        pseudo = np.load(os.path.join(PROJECT, "work", "closure", "cz_pseudo_val.npz"))
        n_events = int(pseudo["n_val_events"]) if "n_val_events" in pseudo.files else pseudo["reco_pt1"].size
        state = "z"
    else:
        region = args.state
        state = args.state
        pseudo = np.load(os.path.join(PROJECT, "work", "closure", "conia_pseudo_%s.npz" % state))
        n_events = int(pseudo["reco_pt1"].size)

    pt1 = pseudo["reco_pt1"]; eta1 = pseudo["reco_eta1"]; phi1 = pseudo["reco_phi1"]
    q1 = pseudo["reco_q1"].astype(np.float64)
    pt2 = pseudo["reco_pt2"]; eta2 = pseudo["reco_eta2"]; phi2 = pseudo["reco_phi2"]
    q2 = pseudo["reco_q2"].astype(np.float64)

    sigma = sigma_table(args.sigma_source, region)
    kernel = None
    kpath = os.path.join(PROJECT, args.kernel)
    if args.kernel_variant != "none":
        from otus_fastsim.truth.fsr_kernel import FsrKernel
        kernel = FsrKernel.load(kpath, state=region,
                                variant=KVARIANT_LOAD[args.kernel_variant])
    sampler = None
    if region == "z":
        sampler = mass_sampler_from_table(os.path.join(PROJECT, args.mass_table))

    # --- stage 1: peak/sideband selection + rebuild at the resonance mass
    rng_embed = np.random.default_rng(SEED_KERNEL)
    sample = embed_pairs(pt1, eta1, phi1, q1, pt2, eta2, phi2, q2,
                         region=region, sigma_by_cell=sigma, rng=rng_embed,
                         fsr=None, variant=args.window_variant,
                         mass=REGION_MASS.get(region), mass_sampler=sampler)
    n_sel = int(sample.weight.size)

    # --- stage 2: oversampling with a fresh kernel entry + fresh B0 noise per copy
    chain_region = "ups" if region == "ups1s" else region
    model = load_b0()
    acc = ChainAccumulator(chain_region)
    rng_kernel = np.random.default_rng(SEED_KERNEL_DRAW)
    rng_b0 = np.random.default_rng(SEED_B0_E)
    n_os = int(args.n_os)
    n_entries_total = 0
    for chunk_start in range(0, n_sel, args.chunk):
        chunk_stop = min(chunk_start + args.chunk, n_sel)
        sl = slice(chunk_start, chunk_stop)
        pt1s = np.asarray(sample.truth_pt1[sl], dtype=np.float64)
        eta1s = np.asarray(sample.truth_eta1[sl], dtype=np.float64)
        phi1s = np.asarray(sample.truth_phi1[sl], dtype=np.float64)
        pt2s = np.asarray(sample.truth_pt2[sl], dtype=np.float64)
        eta2s = np.asarray(sample.truth_eta2[sl], dtype=np.float64)
        phi2s = np.asarray(sample.truth_phi2[sl], dtype=np.float64)
        w_s = np.asarray(sample.weight[sl], dtype=np.float64)
        ev_s = np.asarray(sample.event_index[sl], dtype=np.int64)
        for _rep in range(n_os):
            v1 = _four_array(muons_from_kinematics(pt1s, eta1s, phi1s))
            v2 = _four_array(muons_from_kinematics(pt2s, eta2s, phi2s))
            if kernel is not None:
                entries = kernel.sample(np.asarray(sample.onia_pt[sl], dtype=np.float64),
                                        rng=rng_kernel)
                v1, v2 = kernel.apply_entries(v1, v2, entries)
            k1 = kin_from_muons(_four_dict(v1))
            k2 = kin_from_muons(_four_dict(v2))
            w_rep = w_s / float(n_os)
            # T8a-r3 Y2: charges must come from the source event, not from the
            # position inside the selected sample (q1[sl] mixed unrelated events).
            qsrc1 = np.asarray(q1[sample.event_index[sl]], dtype=np.float64)
            qsrc2 = np.asarray(q2[sample.event_index[sl]], dtype=np.float64)
            gen1 = list(iter_b0_copies(k1["pt"], k1["eta"], k1["phi"], qsrc1,
                                       n_os=1, rng=rng_b0, model=model,
                                       chunk=args.chunk))
            gen2 = list(iter_b0_copies(k2["pt"], k2["eta"], k2["phi"], qsrc2,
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
    if "weight" in pseudo.files:  # C-onia: biased sample weights must survive
        pw = pseudo["weight"].astype(np.float64)
        fin["weight"] = fin["weight"] * pw[fin["event_index"]]
    tag = "%s_%s_%s" % (state, args.tag, args.window_variant)
    outnpz = os.path.join(PROJECT, "work", "closure", "chain_e_%s_%s.npz" % (tag, args.kernel_variant))
    np.savez(outnpz,
             global_bin=fin["global_bin"], event_index=fin["event_index"],
             weight=fin["weight"], region=np.array(region))
    out = {
        "task": "T8a", "step": "U6_e", "sample": args.sample, "state": state,
        "region": region, "window_variant": args.window_variant,
        "kernel_variant": args.kernel_variant, "n_os": args.n_os,
        "n_pseudo_events": n_events, "n_input_pairs": int(pt1.size),
        "n_selected_pairs": n_sel,
        "fsr_applied_per_copy": bool(args.kernel_variant != "none"),
        "fsr_redraw_per_copy": True,
        "embed_diag": {k: v for k, v in sample.diag.items() if k != "cells"},
        "embed_cells": {str(k): v for k, v in sample.diag["cells"].items()},
        "n_entries": int(fin["global_bin"].size),
        "sum_weight": float(fin["weight"].sum()),
        "seeds": {"kernel_embed": SEED_KERNEL, "kernel_draw": SEED_KERNEL_DRAW,
                  "b0_e": SEED_B0_E},
        "pseudo_weights_applied": bool("weight" in pseudo.files),
        "wall_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(PROJECT, "verify", "T8a", "U6_e_%s_%s.json" % (tag, args.kernel_variant)),
              "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
