"""Recompute the round-6 G5 provenance quantities from released artifacts.

Every output goes to results/provenance/<quantity>.json.  The script never
rewrites an existing result file; it only adds the new provenance records.
Run from the repository root:  py -3.10 tools/recompute_g5_provenance.py
Optionally select one section: --which power|nuisance|peak|truth.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "provenance"
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))
M0 = 3.0969
MU = 0.1056583755


def write(name: str, payload: dict) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.json"
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    return path


def power() -> None:
    n = 36
    p = 0.5
    alpha = 0.05
    power_level = 0.80
    z_alpha = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z_power = float(stats.norm.ppf(power_level))
    delta = (z_alpha + z_power) * float(np.sqrt(2.0 * p * (1.0 - p) / n))
    slices = n * delta
    payload = {
        "method": "independent two-proportion normal approximation",
        "alpha": alpha,
        "alpha_sides": "two-sided",
        "power": power_level,
        "p_pass": p,
        "p_pass_note": "p=0.5 gives the most conservative binomial variance",
        "n_slices_per_arm": n,
        "z_alpha_over_2": z_alpha,
        "z_power": z_power,
        "delta": delta,
        "slices": slices,
        "source": "computed from the definition below (normal-approximation two-proportion power)",
        "definition": "delta is the pass-probability difference resolvable at 80 percent power for two 36-slice arms; slices is 36*delta",
    }
    print(f"power: delta={delta:.6f}  slices={slices:.4f}")
    print("  wrote", write("power", payload))


def nuisance() -> None:
    path = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "v26_meanlim" / "tail_sweep.json"
    d = json.loads(path.read_text(encoding="utf-8"))
    rows = d["rows"]
    passes = [int(r["pass"]) for r in rows]
    spread = int(max(passes) - min(passes))
    payload = {
        "value": spread,
        "definition": "max minus min of the 10 percent-band pass count over the four f_tail arms",
        "n_slices": int(rows[0]["n"]),
        "arm_passes": {str(r["f_tail"]): int(r["pass"]) for r in rows},
        "arms": [r["arm"] for r in rows],
        "stored_spread": d.get("spread"),
        "scope": "tail-fraction nuisance only; the seed and binning/grid arms are not included",
        "source": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/tail_sweep.json",
        "note": "the paper sentence calls this the nuisance spread; it is the spread of the single nuisance scan stored in this artifact",
    }
    if int(d.get("spread", spread)) != spread:
        raise SystemExit(f"stored spread {d.get('spread')} != recomputed {spread}")
    print(f"nuisance: passes={passes} spread={spread}")
    print("  wrote", write("nuisance_pass_spread", payload))


def _kin(mu):
    px = np.asarray(mu["px"], float)
    py = np.asarray(mu["py"], float)
    pz = np.asarray(mu["pz"], float)
    pt = np.hypot(px, py)
    return pt, np.arcsinh(pz / np.maximum(pt, 1e-12))


def _build(pt, eta, phi):
    return {"px": pt * np.cos(phi), "py": pt * np.sin(phi), "pz": pt * np.sinh(eta)}


def _mass(a, b):
    e = (np.sqrt(a["px"] ** 2 + a["py"] ** 2 + a["pz"] ** 2 + MU ** 2)
         + np.sqrt(b["px"] ** 2 + b["py"] ** 2 + b["pz"] ** 2 + MU ** 2))
    return np.sqrt(np.clip(e ** 2 - (a["px"] + b["px"]) ** 2
                           - (a["py"] + b["py"]) ** 2
                           - (a["pz"] + b["pz"]) ** 2, 1e-9, None))


def _load_window(cap: int):
    sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))
    from ml.spectra_closure import load_window
    return load_window(M0 - 0.15, M0 + 0.15, cap=cap)


def _simulate(d):
    import torch
    from ml.fastsim import DELIVERED
    from ml.neural_response import NeuralResponse
    from otus_core import rebuild_at_mass_4vec

    data = _mass(_build(d["pt1"], d["eta1"], d["phi1"]),
                 _build(d["pt2"], d["eta2"], d["phi2"]))
    t1, t2 = rebuild_at_mass_4vec(d["pt1"], d["eta1"], d["phi1"],
                                  d["pt2"], d["eta2"], d["phi2"], M0)
    ck = torch.load(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / DELIVERED, map_location="cpu")
    state = ck["state_dict"] if "state_dict" in ck else ck
    net = NeuralResponse(
        n_components=int(state["head_w.weight"].shape[0]),
        hidden=int(state["trunk.0.weight"].shape[0]),
        n_layers=sum(1 for k in state if k.startswith("trunk.") and k.endswith(".weight")),
        sig_hi=tuple(float(x) for x in state["sig_hi"].tolist()))
    net.load_state_dict(state)
    net.eval()
    sims = []
    for mu, seed, q in ((t1, 11, d["q1"]), (t2, 12, d["q2"])):
        pt, eta = _kin(mu)
        px = np.asarray(mu["px"], float)
        py = np.asarray(mu["py"], float)
        phi = np.arctan2(py, px)
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            abc, _ = net.sample(
                torch.as_tensor(np.log(np.maximum(pt, 1e-6)), dtype=torch.float32),
                torch.as_tensor(eta, dtype=torch.float32),
                torch.as_tensor(q, dtype=torch.float32), generator=g)
        sims.append(_build(np.asarray(pt) * (1 + abc[:, 0].numpy()),
                           eta + abc[:, 1].numpy(), phi + abc[:, 2].numpy()))
    return data, _mass(*sims), t1, t2


def peak_shift() -> None:
    d = _load_window(200_000)
    data, sim, _, _ = _simulate(d)
    lo, hi, nb = M0 - 0.15, M0 + 0.15, 300
    edges = np.linspace(lo, hi, nb + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    hd, _ = np.histogram(data, bins=edges)
    hs, _ = np.histogram(sim, bins=edges)
    idata = int(np.argmax(hd))
    isim = int(np.argmax(hs))
    diff = 1000.0 * float(centers[idata] - centers[isim])
    payload = {
        "value": diff,
        "definition": "difference between the centres of the highest 1 MeV histogram bins in data and simulation; data minus simulation",
        "data_peak_bin_center_gev": float(centers[idata]),
        "sim_peak_bin_center_gev": float(centers[isim]),
        "bin_width_mev": 1000.0 * float(centers[1] - centers[0]),
        "n_data": int(data.size),
        "n_sim": int(sim.size),
        "window_gev": [lo, hi],
        "source": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fwhm_systematics.json companion reproduction (code/ml/fwhm_systematics.py:166-188)",
        "note": "the full-histogram Gaussian and double-Gaussian estimators give 2.09 and 2.33 MeV; this record is the bin-centre estimator quoted in the paper",
    }
    print(f"peak: data bin {idata} {centers[idata]:.4f}  sim bin {isim} {centers[isim]:.4f}  shift {diff:.4f} MeV")
    print("  wrote", write("peak_shift_vertex", payload))


def truth_band() -> None:
    from otus_core import rebuild_at_mass_4vec
    d = _load_window(300_000)
    i = np.arange(d["m"].size)
    t1, t2 = rebuild_at_mass_4vec(d["pt1"][i], d["eta1"][i], d["phi1"][i],
                                  d["pt2"][i], d["eta2"][i], d["phi2"][i], M0)
    tr1, _ = _kin(t1)
    tr2, _ = _kin(t2)
    rel = np.concatenate([d["pt1"][i] / np.maximum(tr1, 1e-9) - 1.0,
                          d["pt2"][i] / np.maximum(tr2, 1e-9) - 1.0])
    low, high = np.percentile(rel, [16.0, 84.0])
    payload = {
        "low_pct": float(100.0 * low),
        "high_pct": float(100.0 * high),
        "confidence_pct": 68,
        "definition": "central 68 percent interval (16th to 84th percentile) of the per-muon relative pT shift obs_pt/rebuilt_pt - 1 applied by rebuild_at_mass_4vec",
        "median_pct": float(100.0 * np.median(rel)),
        "n_pairs": int(i.size),
        "n_muons": int(rel.size),
        "source": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/truth_construction_shift.json companion reproduction (code/ml/truth_construction_shift.py)",
    }
    print(f"truth: median {payload['median_pct']:.4f}%  68% [{payload['low_pct']:.4f}%, {payload['high_pct']:.4f}%]")
    print("  wrote", write("truth_band", payload))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--which", choices=["all", "power", "nuisance", "peak", "truth"], default="all")
    a = ap.parse_args()
    if a.which in ("all", "power"):
        power()
    if a.which in ("all", "nuisance"):
        nuisance()
    if a.which in ("all", "peak"):
        peak_shift()
    if a.which in ("all", "truth"):
        truth_band()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
