# -*- coding: utf-8 -*-
"""T8a U6 stage 2: O chain histograms (generator level -> K_sim -> acceptance).

Reads the pseudo-data samples from work/closure/, runs the B0 placeholder
K_sim chain with N_os copies per event (default 50) and stores, per region and
per cell, the (global bin, event index, weight) entries needed for event-level
bootstrap.  No fitting here; U4 fitting happens in t8a_u6_fit.py once the
Crystal Ball shape parameters are available.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\src")))

from otus_fastsim.closure.chains import run_b0_chain  # noqa: E402
from otus_fastsim.closure.pseudo import load_b0  # noqa: E402

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure")
VER = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T8a"

STATE_KEY = {"jpsi": "jpsi", "psi2s": "psi2s", "ups1s": "ups"}


def load_pairs(sample: str, state: str | None = None):
    if sample == "cz":
        d = np.load(OUT / "cz_pseudo_val.npz")
        return {
            "pt1": d["gen_pt1"], "eta1": d["gen_eta1"], "phi1": d["gen_phi1"], "q1": d["gen_q1"],
            "pt2": d["gen_pt2"], "eta2": d["gen_eta2"], "phi2": d["gen_phi2"], "q2": d["gen_q2"],
            "weight": np.ones(d["gen_pt1"].size),
        }
    d = np.load(OUT / f"conia_pseudo_{state}.npz")
    return {
        "pt1": d["gen_pt1"], "eta1": d["gen_eta1"], "phi1": d["gen_phi1"], "q1": d["gen_q1"],
        "pt2": d["gen_pt2"], "eta2": d["gen_eta2"], "phi2": d["gen_phi2"], "q2": d["gen_q2"],
        "weight": d["weight"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", choices=["cz", "conia"], required=True)
    ap.add_argument("--state", default=None)
    ap.add_argument("--n-os", type=int, default=50)
    ap.add_argument("--seed-copies", type=int, default=20261107)
    ap.add_argument("--chunk", type=int, default=10_000)
    ap.add_argument("--out-tag", default=None, help="suffix for the output npz/json (T8a-r N_os scans)")
    args = ap.parse_args()

    t0 = time.time()
    pairs = load_pairs(args.sample, args.state)
    n = pairs["pt1"].size
    model = load_b0()
    accs = run_b0_chain(pairs["pt1"], pairs["eta1"], pairs["phi1"], pairs["q1"],
                        pairs["pt2"], pairs["eta2"], pairs["phi2"], pairs["q2"],
                        pairs["weight"], n_os=args.n_os,
                        rng=np.random.default_rng(args.seed_copies),
                        model=model, chunk=args.chunk)
    tag = args.sample if args.sample == "cz" else f"conia_{args.state}"
    if args.out_tag:
        tag = f"{tag}_{args.out_tag}"
    out = {}
    summary = {"sample": tag, "n_events": int(n), "n_os": args.n_os,
               "seed_copies": args.seed_copies, "regions": {}}
    for region, acc in accs.items():
        d = acc.finish()
        out[f"{region}__global_bin"] = d["global_bin"]
        out[f"{region}__event_index"] = d["event_index"].astype(np.int32)
        out[f"{region}__weight"] = d["weight"].astype(np.float32)
        h = acc.histogram()
        summary["regions"][region] = {
            "n_entries": int(d["global_bin"].size),
            "n_in_window": float(h.sum()),
            "per_cell_n": [float(x) for x in h.sum(axis=1)],
        }
    np.savez_compressed(OUT / f"chain_o_{tag}.npz", **out)
    summary["wall_s"] = round(time.time() - t0, 2)
    jp = (VER / "U6_chains.json") if not args.out_tag else (VER.parent / "T8a-r" / f"U6_O_chains_{tag}.json")
    old = json.loads(jp.read_text()) if jp.exists() else {}
    old[tag] = summary
    jp.write_text(json.dumps(old, indent=1))
    print(json.dumps(summary, indent=1)[:3000])


if __name__ == "__main__":
    main()
