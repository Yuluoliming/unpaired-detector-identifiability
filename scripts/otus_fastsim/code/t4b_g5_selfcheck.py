"""T4b G5: self-consistency of the FSR priors.

For each of J/psi (443), psi(2S) (100443) and Upsilon(1S) (553):

1. Upsilon(1S) only: fraction of the FSR prior with m < 9.3 GeV and with
   8.5 <= m < 9.0 GeV, placed beside the old OTUS FSR Upsilon(1S) numbers
   (5.39% / 2.07%, T4 E4).  The two priors come from different production
   mechanisms, so only the order of magnitude of the radiative tail is
   compared, not the values themselves.
2. Kinematic distributions (pair pT, pair y, single-muon pT, single-muon eta)
   of the FSR prior vs the no-FSR reference set: two-sample KS test.

Writes verify/T4b/G5_fsr_selfcheck.json.  Nothing is written into the inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np
from scipy.stats import ks_2samp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FSR_DIR = os.path.join(r"D:\otus_program_data\otus_fastsim\priors", "fsr_v1")
OUT = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify", "T4b", "G5_fsr_selfcheck.json")

DIMUON_ZPRIOR = r"D:\otus_program_data\dimuon_anchor\zpriors\dimuon_zprior.npz"
UPS1S_V1 = os.path.join(r"D:\otus_program_data\otus_fastsim\priors", "ups1s_v1.npz")
OTUS_DIR = r"D:\otus_program_data\otus\data"
OTUS_1M = os.path.join(OTUS_DIR, "cms_upsilon_mumu_mg5py8_ckkwl_8tev_inclusive_0j1j_fiducial_8p5_11p5_1M.hdf5")
OTUS_REWEIGHTED = os.path.join(OTUS_DIR, "upsilon_prior_continuumReweighted.hdf5")

STATES = ("jpsi", "psi2s", "ups1s")
QUANTILES = (1, 25, 50, 75, 99)


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_npz_cols(path: str, prefix: str, cols) -> dict:
    out = {}
    with np.load(path) as z:
        for c in cols:
            key = prefix + c
            if key in z:
                out[c] = np.asarray(z[key], dtype=np.float64)
    return out


COLS = ("m", "pt", "y", "pt1", "eta1", "pt2", "eta2")


def nofsr_reference(state: str) -> tuple[dict, list]:
    """No-FSR reference set for one onia state."""
    parts, sources = [], []
    if state == "ups1s":
        d = load_npz_cols(UPS1S_V1, "", COLS)
        n = d["m"].size
        parts.append((d, n))
        sources.append({"file": UPS1S_V1, "n_rows": int(n), "role": "T4 E5 production (ups1s_v1.npz)"})
        d2 = load_npz_cols(DIMUON_ZPRIOR, "ups1s__", COLS)
        n2 = d2["m"].size
        parts.append((d2, n2))
        sources.append({"file": DIMUON_ZPRIOR, "n_rows": int(n2), "role": "dimuon_zprior.npz ups1s__*"})
    else:
        d = load_npz_cols(DIMUON_ZPRIOR, state + "__", COLS)
        n = d["m"].size
        parts.append((d, n))
        sources.append({"file": DIMUON_ZPRIOR, "n_rows": int(n), "role": f"dimuon_zprior.npz {state}__*"})
    merged = {c: np.concatenate([p[c] for p, _ in parts]) for c in COLS}
    return merged, sources


def fsr_set(state: str) -> tuple[dict, dict]:
    path = os.path.join(FSR_DIR, f"{state}_fsr_v1.npz")
    if not os.path.exists(path):
        return None, {"path": path, "exists": False}
    d = load_npz_cols(path, "", COLS)
    meta = {
        "path": path,
        "exists": True,
        "n_rows": int(d["m"].size),
        "size_bytes": os.path.getsize(path),
        "sha256": sha256(path),
    }
    return d, meta


def qstats(x: np.ndarray) -> dict:
    qs = np.percentile(x, QUANTILES)
    return {f"q{q}": float(v) for q, v in zip(QUANTILES, qs)}


def ks_block(a: np.ndarray, b: np.ndarray) -> dict:
    res = ks_2samp(a, b, alternative="two-sided", method="auto")
    return {
        "n_fsr": int(a.size),
        "n_nofsr": int(b.size),
        "ks": float(res.statistic),
        "pvalue": float(res.pvalue),
        "fsr_quantiles": qstats(a),
        "nofsr_quantiles": qstats(b),
        "median_ratio_fsr_over_nofsr": float(np.median(a) / np.median(b)) if np.median(b) != 0 else None,
    }


def otus_ups1s(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    import h5py

    with h5py.File(path, "r") as f:
        comp = np.asarray(f["FDL/component_id"])
        data = np.asarray(f["FDL/zData"])
        attrs = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in f.attrs.items()}
    sel = comp == 0  # component_id_mapping: upsilon1s -> 0
    z = data[sel].astype(np.float64)
    e1, p1 = z[:, 3], z[:, 0:3]
    e2, p2 = z[:, 7], z[:, 4:7]
    m = np.sqrt(np.maximum((e1 + e2) ** 2 - ((p1 + p2) ** 2).sum(axis=1), 0.0))
    pt1 = np.hypot(z[:, 0], z[:, 1])
    pt2 = np.hypot(z[:, 4], z[:, 5])
    eta1 = np.arcsinh(z[:, 2] / np.maximum(pt1, 1e-12))
    eta2 = np.arcsinh(z[:, 6] / np.maximum(pt2, 1e-12))
    pz = z[:, 2] + z[:, 6]
    pt = np.hypot(z[:, 0] + z[:, 4], z[:, 1] + z[:, 5])
    y = np.arcsinh(pz / np.maximum(pt, 1e-12))
    return {
        "path": path,
        "n_component_1s": int(sel.sum()),
        "n_rows_total": int(comp.size),
        "component_id_mapping": attrs.get("component_id_mapping"),
        "m_lt_9p3": float((m < 9.3).mean()),
        "m_8p5_9p0": float(((m >= 8.5) & (m < 9.0)).mean()),
        "m_lt_9p0": float((m < 9.0).mean()),
        "m_quantiles": qstats(m),
        "pair_pt_quantiles": qstats(pt),
        "pair_y_quantiles": qstats(y),
        "mu_pt_quantiles": qstats(np.concatenate([pt1, pt2])),
        "mu_eta_quantiles": qstats(np.concatenate([eta1, eta2])),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", default="jpsi,psi2s,ups1s")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    states = [s.strip() for s in args.states.split(",") if s.strip()]

    result = {
        "task": "T4b G5 FSR prior self-consistency",
        "generated_by": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4b_g5_selfcheck.py",
        "definitions": {
            "pair_pt": "pt column of the pair (dimuon) sample",
            "pair_y": "rapidity column of the pair",
            "mu_pt": "concatenation of pt1 and pt2 (each muon enters once)",
            "mu_eta": "concatenation of eta1 and eta2",
            "ks_test": "scipy.stats.ks_2samp, two-sided, method=auto",
            "ups1s_reference_values": "old OTUS FSR Upsilon(1S): m<9.3 GeV 5.39%, 8.5<=m<9.0 GeV 2.07% (T4 E4)",
        },
        "inputs": {"dimuon_zprior": DIMUON_ZPRIOR, "ups1s_v1": UPS1S_V1},
        "states": {},
    }

    # --- Upsilon(1S) mass tail vs old OTUS --------------------------------------
    tail = {}
    fsr_u, fsr_u_meta = fsr_set("ups1s")
    if fsr_u is not None:
        m = fsr_u["m"]
        tail["fsr_v1_ups1s"] = {
            "n": int(m.size),
            "m_lt_9p3": float((m < 9.3).mean()),
            "m_8p5_9p0": float(((m >= 8.5) & (m < 9.0)).mean()),
            "m_lt_9p0": float((m < 9.0).mean()),
            "m_min": float(m.min()),
            "m_quantiles": qstats(m),
        }
    else:
        tail["fsr_v1_ups1s"] = "MISSING (G3 not finished)"
    ref, ref_sources = nofsr_reference("ups1s")
    tail["nofsr_ups1s"] = {
        "n": int(ref["m"].size),
        "m_lt_9p3": float((ref["m"] < 9.3).mean()),
        "m_8p5_9p0": float(((ref["m"] >= 8.5) & (ref["m"] < 9.0)).mean()),
        "sources": ref_sources,
    }
    for label, path in (("otus_1M_hdf5", OTUS_1M), ("otus_continuumReweighted_hdf5", OTUS_REWEIGHTED)):
        try:
            got = otus_ups1s(path)
        except Exception as exc:  # noqa: BLE001 - report, do not mask
            got = {"path": path, "error": repr(exc)}
        tail[label] = got
    result["ups1s_mass_tail"] = tail

    # --- kinematics: FSR vs no-FSR ---------------------------------------------
    for state in states:
        fsr_data, fsr_meta = fsr_set(state)
        ref, ref_sources = nofsr_reference(state)
        entry = {
            "fsr": fsr_meta,
            "nofsr": {"n_rows": int(ref["m"].size), "sources": ref_sources},
            "kinematics": {},
        }
        if fsr_data is None:
            entry["status"] = "MISSING (G3 not finished)"
            result["states"][state] = entry
            continue
        pairs = {
            "pair_pt": (fsr_data["pt"], ref["pt"]),
            "pair_y": (fsr_data["y"], ref["y"]),
            "pair_abs_y": (np.abs(fsr_data["y"]), np.abs(ref["y"])),
            "mu_pt": (np.concatenate([fsr_data["pt1"], fsr_data["pt2"]]), np.concatenate([ref["pt1"], ref["pt2"]])),
            "mu_eta": (np.concatenate([fsr_data["eta1"], fsr_data["eta2"]]), np.concatenate([ref["eta1"], ref["eta2"]])),
            "mu_abs_eta": (np.abs(np.concatenate([fsr_data["eta1"], fsr_data["eta2"]])), np.abs(np.concatenate([ref["eta1"], ref["eta2"]]))),
            "m": (fsr_data["m"], ref["m"]),
        }
        for name, (a, b) in pairs.items():
            entry["kinematics"][name] = ks_block(a, b)
        entry["status"] = "ok"
        result["states"][state] = entry

    max_ks = None
    for state, entry in result["states"].items():
        if entry.get("status") != "ok":
            continue
        for name, blk in entry["kinematics"].items():
            if name == "m":
                continue  # mass shift is the intended FSR effect, not a consistency check
            cand = {"state": state, "variable": name, "ks": blk["ks"], "pvalue": blk["pvalue"]}
            if max_ks is None or cand["ks"] > max_ks["ks"]:
                max_ks = cand
    result["max_kinematic_ks"] = max_ks

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
    print(json.dumps({s: result["states"].get(s, {}).get("status") for s in states}, ensure_ascii=False))
    if max_ks:
        print("max kinematic KS:", json.dumps(max_ks, ensure_ascii=False))
    if "fsr_v1_ups1s" in result["ups1s_mass_tail"] and isinstance(result["ups1s_mass_tail"]["fsr_v1_ups1s"], dict):
        print("ups1s tail:", json.dumps({k: result["ups1s_mass_tail"]["fsr_v1_ups1s"][k] for k in ("n", "m_lt_9p3", "m_8p5_9p0")}, ensure_ascii=False))
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
