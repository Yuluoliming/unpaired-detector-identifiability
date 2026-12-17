"""One-off probe for the metrics v2 G2 interface (not a deliverable).

Synthetic perfect model and a few distortions; prints the C1/C3/C4 z
distributions so that the real test file can be written against measured
behaviour.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

sys.path.insert(0, r"C:\Users\AhrixMarin\Desktop\otus_program\src")

from otus_fastsim.metrics import (  # noqa: E402
    GRID_D4,
    cell_index,
    g2_evaluate,
    half_selection,
    phi_bin_index,
)

RNG_SEED = 20261106


def make_kinematics(n_per_cell: int, rows_per_event: int, seed: int):
    """One row sample per D4 cell, grouped into events; returns gen kinematics."""
    rng = np.random.default_rng(seed)
    eta = GRID_D4.eta_edges
    pt = GRID_D4.pt_edges
    pt_list, eta_list, q_list = [], [], []
    for cell in range(GRID_D4.n_cells):
        q_bit = cell % 2
        base = cell // 2
        eta_bin = base // GRID_D4.n_pt
        pt_bin = base % GRID_D4.n_pt
        n = n_per_cell
        u = rng.random(n)
        pt_values = pt[pt_bin] + u * (pt[pt_bin + 1] - pt[pt_bin])
        eta_values = eta[eta_bin] + rng.random(n) * (eta[eta_bin + 1] - eta[eta_bin])
        sign = 1.0 if q_bit == 0 else -1.0
        pt_list.append(pt_values)
        eta_list.append(eta_values)
        q_list.append(np.full(n, int(sign), dtype=np.int8))
    gen_pt = np.concatenate(pt_list)
    gen_eta = np.concatenate(eta_list)
    gen_q = np.concatenate(q_list)
    gen_phi = rng.uniform(-np.pi, np.pi, gen_pt.size)
    cells = cell_index(gen_pt, gen_eta, gen_q, GRID_D4)
    assert np.all(cells < GRID_D4.n_cells)
    n = gen_pt.size
    n_events = int(np.ceil(n / rows_per_event))
    event_key = (np.arange(n) // rows_per_event).astype(np.int64)
    # half of the events fall on residue 1, the other half on 11 (mod 20)
    event_number = 1000 + event_key * 20 + np.where(event_key % 2 == 0, 1, 11)
    return {
        "pt": gen_pt,
        "eta": gen_eta,
        "phi": gen_phi,
        "q": gen_q,
        "cells": cells,
        "event_key": event_key,
        "event_number": event_number,
    }


def draw_residuals(n, rng, shift=0.0, widen=1.0, tail=0.0, phi_dependence=0.0, phi=None):
    r_k = rng.normal(0.0005 + shift, 0.02 * widen, n)
    if tail > 0.0:
        n_tail = int(tail * n)
        idx = rng.choice(n, n_tail, replace=False)
        r_k[idx] += rng.normal(0.0, 0.08 * widen, n_tail)
    d_eta = rng.normal(0.0, 0.01, n)
    d_phi = rng.normal(0.0, 0.01, n)
    if phi_dependence != 0.0 and phi is not None:
        d_phi = d_phi + phi_dependence * np.sin(phi)
    return {"r_k": r_k, "d_eta": d_eta, "d_phi": d_phi}


def build(seed, n_per_cell=3000, rows_per_event=2, model_kwargs=None):
    gen = make_kinematics(n_per_cell, rows_per_event, seed)
    halves = half_selection(gen["event_number"])
    rng = np.random.default_rng(seed + 1)
    truth = draw_residuals(gen["pt"].size, rng)
    model = draw_residuals(gen["pt"].size, rng, **(model_kwargs or {}), phi=gen["phi"])
    mask_a = halves["mask_a"]
    mask_b = halves["mask_b"]
    return {
        "gen": gen,
        "truth_a": {k: v[mask_a] for k, v in truth.items()},
        "truth_b": {k: v[mask_b] for k, v in truth.items()},
        "model_a": {k: v[mask_a] for k, v in model.items()},
        "cells_a": gen["cells"][mask_a],
        "cells_b": gen["cells"][mask_b],
        "event_key_a": gen["event_key"][mask_a],
        "event_key_b": gen["event_key"][mask_b],
        "phi_a": gen["phi"][mask_a],
        "phi_b": gen["phi"][mask_b],
    }


def run(name, data, **kwargs):
    started = time.perf_counter()
    result = g2_evaluate(
        data["model_a"],
        data["truth_a"],
        data["truth_b"],
        data["cells_a"],
        data["cells_b"],
        data["event_key_a"],
        data["event_key_b"],
        components=("C1", "C2", "C3", "C4"),
        phi_a=data["phi_a"],
        phi_b=data["phi_b"],
        n_boot=20,
        mmd_max_points=600,
        n_workers=2,
        dataset_tag=7,
        **kwargs,
    )
    seconds = time.perf_counter() - started
    c1 = result["C1"]["summary"]
    c3 = result["C3"]["summary"]
    c2 = result["C2"]["summary"]
    c4 = result["C4"]["summary"]
    if name == "perfect":
        print("C4 summary:", json.dumps(c4, indent=2)[:2000])
        bad = [c for c in result["C4"]["cells"] if c.get("error") or c.get("skipped")][:3]
        print("C4 bad cells:", json.dumps(bad, indent=2)[:3000])
    print(
        f"{name:22s} {seconds:7.2f}s  "
        f"C1 f3/f5 exceed {c1['n_cells_exceed_f3']}/{c1['n_cells_exceed_f5']}  "
        f"C3 exceed {c3['n_cells_exceed']}  "
        f"C2 pass {c2['n_groups_pass']}/8  "
        f"C4 z med {c4['z_median']} max {c4['z_max']}"
    )
    return result


def main():
    print("grid", GRID_D4.n_cells, "cells")
    data = build(RNG_SEED)
    result = run("perfect", data)
    json.dump(
        {"C1": result["C1"]["summary"], "C2": result["C2"]["summary"],
         "C3": result["C3"]["summary"], "C4": result["C4"]["summary"],
         "timing": result["timing_seconds"]},
        sys.stdout,
        indent=2,
    )
    print()
    run("shift_0.004", build(RNG_SEED, model_kwargs={"shift": 0.004}))
    run("widen_1.3", build(RNG_SEED, model_kwargs={"widen": 1.3}))
    run("tail_2pct", build(RNG_SEED, model_kwargs={"tail": 0.02}))
    run("phi_0.01", build(RNG_SEED, model_kwargs={"phi_dependence": 0.01}))


if __name__ == "__main__":
    main()
