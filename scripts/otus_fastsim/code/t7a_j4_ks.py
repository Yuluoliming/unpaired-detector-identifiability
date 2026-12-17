
"""T7a J4: mean KS of B0 vs truth-B, and symmetric zero reference (A truth vs B truth).

Replicates the T6 H4 v1 method (per-cell scipy KS on full finite arrays, unweighted
mean over the 40 D4 x charge cells) under the T7a halves and cut, so that the
"mean KS relative to the zero reference" line of the J4 closing block is traceable.

Outputs verify/T7a/J4_b0_v2_ks.json.
"""
from __future__ import annotations

import json
import pathlib
import sys
import time

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[1] / "repo"
ROOT = REPO.parent
sys.path.insert(0, str(REPO / "src"))

from otus_fastsim import adapters, metrics  # noqa: E402

DATASET = ROOT / "work" / "datasets" / "sim12353_muons_v1"
MODEL = REPO / "artifacts" / "b0_gauss_io_v1.onnx"
PARAMS = REPO / "artifacts" / "b0_gauss_params_v1.json"
OUT = ROOT / "verify" / "T7a" / "J4_b0_v2_ks.json"
SEED = 20261106
SPLIT_VAL = 1


def load_val():
    shards = sorted(DATASET.glob("part-*.npz"))
    cols = {
        "event": [], "gen_pt": [], "gen_eta": [], "gen_phi": [], "gen_charge": [],
        "reco_pt": [], "reco_eta": [], "reco_phi": [], "dxy": [], "pass_dxy": [], "split": [],
    }
    for shard in shards:
        with np.load(shard, allow_pickle=False) as data:
            for key in cols:
                cols[key].append(np.asarray(data[key]))
    out = {k: np.concatenate(v) for k, v in cols.items()}
    sel = out["split"] == SPLIT_VAL
    return {k: v[sel] for k, v in out.items()}, [s.name for s in shards]


def residuals_of(gen_pt, gen_eta, gen_phi, reco_pt, reco_eta, reco_phi):
    return metrics.residuals(gen_pt, gen_eta, gen_phi, reco_pt, reco_eta, reco_phi)


def ks_means(model_res, truth_res, model_cells, truth_cells, grid):
    per_cell = []
    for cell in range(grid.n_cells):
        mm = model_cells == float(cell)
        tm = truth_cells == float(cell)
        if not np.any(mm) or not np.any(tm):
            continue
        entry = {"cell": cell, "label": grid.cell_label(cell),
                 "N_model": int(mm.sum()), "N_truth": int(tm.sum())}
        for key in metrics.COMPONENTS:
            entry[key] = metrics.ks_1d(model_res[key][mm], truth_res[key][tm])["statistic"]
        per_cell.append(entry)
    means = {}
    for key in metrics.COMPONENTS:
        vals = [c[key] for c in per_cell if c[key] is not None]
        means[key] = float(np.mean(vals)) if vals else None
    return per_cell, means


def main():
    t0 = time.time()
    val, shard_names = load_val()
    print("val rows:", val["event"].size, "shards:", shard_names, flush=True)

    ev = val["event"]
    q = val["gen_charge"]
    cut = val["pass_dxy"] == 1

    # T7a halves: A = event%20==1, B = event%20==11
    a_pre = (ev % 20) == 1
    b_pre = (ev % 20) == 11
    z_all = np.random.default_rng(SEED).standard_normal((int(a_pre.sum()), 3))
    # cut applied after z generation (g2_eval convention)
    a_mask = a_pre & cut
    b_mask = b_pre & cut

    gen = {
        "q": q[a_mask], "pt": val["gen_pt"][a_mask],
        "eta": val["gen_eta"][a_mask], "phi": val["gen_phi"][a_mask],
    }
    adapter = adapters.from_spec(
        {"name": "b0_gauss", "backend": "onnx", "path": str(MODEL),
         "params": [str(PARAMS)]},
        root=str(REPO),
    )
    t_fwd = time.time()
    z_a = z_all[cut[a_pre]]  # z generated on pre-cut A rows, then the cut kept its rows
    model_out = adapter.forward(gen, z_a)
    forward_s = time.time() - t_fwd
    model_res = residuals_of(
        gen["pt"], gen["eta"], gen["phi"],
        model_out["pt_reco"], model_out["eta_reco"], model_out["phi_reco"],
    )
    truth_a_res = residuals_of(
        val["gen_pt"][a_mask], val["gen_eta"][a_mask], val["gen_phi"][a_mask],
        val["reco_pt"][a_mask], val["reco_eta"][a_mask], val["reco_phi"][a_mask],
    )
    truth_b_res = residuals_of(
        val["gen_pt"][b_mask], val["gen_eta"][b_mask], val["gen_phi"][b_mask],
        val["reco_pt"][b_mask], val["reco_eta"][b_mask], val["reco_phi"][b_mask],
    )
    cells_a = metrics.cell_index(gen["pt"], gen["eta"], gen["q"], metrics.GRID_D4)
    cells_b = metrics.cell_index(val["gen_pt"][b_mask], val["gen_eta"][b_mask], val["gen_charge"][b_mask], metrics.GRID_D4)

    print("n_a", int(a_mask.sum()), "n_b", int(b_mask.sum()), flush=True)
    per_cell_model, mean_model = ks_means(model_res, truth_b_res, cells_a, cells_b, metrics.GRID_D4)
    per_cell_ab, mean_ab = ks_means(truth_a_res, truth_b_res, cells_a, cells_b, metrics.GRID_D4)
    per_cell_ba, mean_ba = ks_means(truth_b_res, truth_a_res, cells_b, cells_a, metrics.GRID_D4)

    # T6-style cross-check: model over ALL val cut rows vs truth over ALL val cut rows
    z_t6 = np.random.default_rng(SEED).standard_normal((int(cut.sum()), 3))
    gen_all = {"q": q[cut], "pt": val["gen_pt"][cut], "eta": val["gen_eta"][cut], "phi": val["gen_phi"][cut]}
    out_all = adapter.forward(gen_all, z_t6)
    model_all = residuals_of(gen_all["pt"], gen_all["eta"], gen_all["phi"],
                             out_all["pt_reco"], out_all["eta_reco"], out_all["phi_reco"])
    truth_all = residuals_of(val["gen_pt"][cut], val["gen_eta"][cut], val["gen_phi"][cut],
                             val["reco_pt"][cut], val["reco_eta"][cut], val["reco_phi"][cut])
    cells_all = metrics.cell_index(gen_all["pt"], gen_all["eta"], gen_all["q"], metrics.GRID_D4)
    per_cell_t6, mean_t6 = ks_means(model_all, truth_all, cells_all, cells_all, metrics.GRID_D4)

    def ratio(num, den):
        return {k: (num[k] / den[k] if (num[k] and den[k]) else None) for k in metrics.COMPONENTS}

    sym_zero = {k: (0.5 * (mean_ab[k] + mean_ba[k])) for k in metrics.COMPONENTS}
    out = {
        "schema": "t7a_j4_ks_v1",
        "task": "T7a J4: mean KS of B0 vs truth-B and symmetric zero reference",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": None,
        "definitions": {
            "method": "per-cell two-sample KS (scipy ks_2samp, two-sided, method=auto) on all finite rows; unweighted mean over the 40 D4xcharge cells",
            "model_side": "B0 ONNX sampled once per A-half muon (standard_normal, seed 20261106, generated on A-half rows before the pass_dxy cut, dataset row order)",
            "halves": "A = event%20==1, B = event%20==11 (PREREG 4.1); cut = pass_dxy==1 (caliber B)",
            "zero_reference": "A truth vs B truth (a_to_b) and B truth vs A truth (b_to_a); symmetric value = mean of the two",
            "t6_style": "model over all val cut rows vs truth over all val cut rows (T6 H4 method), kept only as a cross-check",
        },
        "dataset": {"path": str(DATASET), "shards": shard_names, "n_val_rows": int(val["event"].size),
                    "n_a": int(a_mask.sum()), "n_b": int(b_mask.sum())},
        "model": {"path": str(MODEL), "params": str(PARAMS), "sha256": adapter.metadata.get("sha256"),
                  "forward_seconds": forward_s},
        "t7a": {"per_cell_model_vs_truth_b": per_cell_model, "mean_model": mean_model,
                "per_cell_zero_a_to_b": per_cell_ab, "per_cell_zero_b_to_a": per_cell_ba,
                "mean_zero_a_to_b": mean_ab, "mean_zero_b_to_a": mean_ba,
                "mean_zero_symmetric": sym_zero,
                "ratio_model_over_zero_a_to_b": ratio(mean_model, mean_ab),
                "ratio_model_over_zero_symmetric": ratio(mean_model, sym_zero)},
        "t6_style": {"per_cell": per_cell_t6, "mean_model": mean_t6,
                     "t6_h4_reference": {"ks_mean_r_k": 0.01878759, "ks_mean_d_eta": 0.02344101,
                                         "ks_mean_d_phi": 0.02185148,
                                         "zero_a_to_b_ks_mean_r_k": 0.023969250807725172}},
        "seconds": None,
    }
    out["seconds"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(out, indent=1, allow_nan=False), encoding="utf-8")
    print("wrote", OUT, out["seconds"], "s")
    print("mean model:", mean_model)
    print("mean zero a_to_b:", mean_ab, "b_to_a:", mean_ba)
    print("ratio vs symmetric:", out["t7a"]["ratio_model_over_zero_symmetric"])
    print("t6-style mean:", mean_t6)


if __name__ == "__main__":
    main()
