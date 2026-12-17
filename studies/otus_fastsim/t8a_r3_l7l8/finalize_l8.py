# -*- coding: utf-8 -*-
"""Finalize verify/T8a-r3/L8_fsroff_world.json (T8a-r3 L8).

Adds a top-level summary, records the fit-basin caveat, and recomputes the
J/psi unpaired bootstrap with n_boot=100 from the saved chains (the accepted
J/psi entry had only 4 replicas).  Merged/v7style fits are left untouched.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

P = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\src")))

spec = importlib.util.spec_from_file_location("l8mod", Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code") / "t8a_r3_l8_fsroff_world.py")
l8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(l8)


def load_chain(path):
    d = np.load(path)
    return {"global_bin": d["global_bin"].astype(np.int64),
            "weight": d["weight"].astype(np.float64),
            "event_index": d["event_index"].astype(np.int64)}


def main():
    out = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T8a-r3" / "L8_fsroff_world.json"
    with open(out, "r", encoding="utf-8") as fh:
        j = json.load(fh)
    states = j["states"]
    print("states:", list(states))

    # ---- J/psi bootstrap 4 -> 100 from the saved chains ------------------
    if "jpsi" in states:
        st = states["jpsi"]
        v7a = st["arms"]["A_fsr_on"].get("v7style")
        v7b = st["arms"]["B_fsroff_kernel"].get("v7style")
        if v7a and v7b:
            oa = load_chain(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r3_l7l8") / "l8_chain_o_jpsi_A.npz")
            ea = load_chain(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r3_l7l8") / "l8_chain_e_jpsi_A.npz")
            ob = load_chain(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r3_l7l8") / "l8_chain_o_jpsi_B.npz")
            eb = load_chain(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r3_l7l8") / "l8_chain_e_jpsi_B.npz")
            keep = st["cells_used"]
            alpha, nn = st["alpha"], st["n"]
            base_mu, base_sig = v7a["O"]["mu"], v7a["O"]["sigma"]
            ba = l8.bootstrap_arm(oa, ea, "jpsi", keep, alpha, nn, 0.02, 0.02,
                                  base_mu, base_sig, 100, 20271801)
            bb = l8.bootstrap_arm(ob, eb, "jpsi", keep, alpha, nn, 0.02, 0.02,
                                  base_mu, base_sig, 100, 20271801)
            old = [st["arms"]["A_fsr_on"]["bootstrap"]["n_boot"],
                   st["arms"]["B_fsroff_kernel"]["bootstrap"]["n_boot"]]
            st["arms"]["A_fsr_on"]["bootstrap"] = ba
            st["arms"]["B_fsroff_kernel"]["bootstrap"] = bb
            bd = {}
            for key, lk in (("d_rel_mu_pct", "rel_mu_pct_list"),
                            ("d_rel_sigma_pct", "rel_sigma_pct_list")):
                xa = np.asarray(ba[lk], dtype=np.float64)
                xb = np.asarray(bb[lk], dtype=np.float64)
                bd[key] = l8._summary(xb - xa)
            bd["pairing"] = ("independent samples (biased_v1 fsr vs nofsr); replica index "
                             "pairing is arbitrary, so this is an unpaired difference "
                             "distribution, not an event-paired one")
            st["difference"]["bootstrap_difference_unpaired"] = bd
            j.setdefault("deviations", []).append(
                "J/psi bootstrap recomputed at n_boot=100 (seed 20271801) from the saved "
                "chains; was n_boot=%s in the accepted 03:38 file. Merged/v7style fits and "
                "all other J/psi fields are unchanged." % old)

    j.setdefault("deviations", []).append(
        "E-chain sigma table includes every finite positive per-cell sigma, not only the "
        "fit-usable cells: psi2s e3_p1 (cell 16, sigma 0.1876 GeV, V2 usable=0) is needed to "
        "classify its 2578 pseudo pairs and is then dropped from the fit exactly as V7 "
        "(drop_cells [16]); Upsilon cells 1/6/11/16 use U4 sigma_1S = 0.0005/0.91/1.15/0.89 "
        "GeV (at-bound fits) for classification only and are dropped from the fit. This "
        "reproduces the U6/V7 E-chain sigma-table behaviour (no usable/range filter).")
    j["deviations"].append(
        "Fit-basin caveat for the width difference: the V7 J/psi reference (+5.30572%) was "
        "obtained with a single LM start at sigma0=0.02, which lands in a local minimum "
        "(sigma_O=0.028720 GeV). The same stored O histogram has three converged minima "
        "(0.028720 / 0.029159 / 0.030594 GeV, objectives 10783/8093/6328), so the "
        "single-start result is basin-unstable. This file quotes the primary B-A difference "
        "from the multi_start merged fit (both arms select the same global basin, "
        "sigma_O=0.030594 vs 0.030614 GeV) and keeps the V7-style single-start difference "
        "as a cross-check only.")

    # ---- top-level summary ----------------------------------------------
    summary = {
        "definition": ("arm A = biased_v1 <state>_fsr world; arm B = biased_v1 "
                       "<state>_nofsr world dressed with one R18-keyed FSR kernel entry "
                       "per event. Same U6 flow, N_os=50. d_* = B - A."),
        "primary_protocol": ("merged multi_start fit (sigma0s jpsi/psi2s "
                             "(0.02,0.03,0.04,0.05), ups1s (0.05,0.10,0.20,0.30)); "
                             "both arms must select the same basin"),
        "cross_check_protocol": ("v7style single start (jpsi 0.02/0.02, psi2s 0.03/0.02); "
                                 "basin-unstable, not used for the conclusion"),
        "wall_s_by_state": {s: states[s].get("wall_s") for s in states},
        "states": {},
    }
    for s, st in states.items():
        a, b = st["arms"]["A_fsr_on"], st["arms"]["B_fsroff_kernel"]
        d = st.get("difference", {})
        summary["states"][s] = {
            "n_pseudo_A": a["pseudo"]["n_pseudo"],
            "n_pseudo_B": b["pseudo"]["n_pseudo"],
            "acceptance_A": a["pseudo"]["acceptance"],
            "acceptance_B": b["pseudo"]["acceptance"],
            "n_selected_E_A": a["E"]["n_selected_pairs"],
            "n_selected_E_B": b["E"]["n_selected_pairs"],
            "rel_mu_pct_A": a["merged"].get("rel_mu_pct"),
            "rel_mu_pct_B": b["merged"].get("rel_mu_pct"),
            "rel_sigma_pct_A": a["merged"].get("rel_sigma_pct"),
            "rel_sigma_pct_B": b["merged"].get("rel_sigma_pct"),
            "d_rel_mu_pct": d.get("d_rel_mu_pct"),
            "d_rel_sigma_pct": d.get("d_rel_sigma_pct"),
            "d_O_sigma_GeV": d.get("d_O_sigma"),
            "d_E_sigma_GeV": d.get("d_E_sigma"),
            "v7style": {
                "rel_mu_pct_A": (a.get("v7style") or {}).get("rel_mu_pct"),
                "rel_mu_pct_B": (b.get("v7style") or {}).get("rel_mu_pct"),
                "rel_sigma_pct_A": (a.get("v7style") or {}).get("rel_sigma_pct"),
                "rel_sigma_pct_B": (b.get("v7style") or {}).get("rel_sigma_pct"),
                "d_rel_mu_pct": (d.get("v7style") or {}).get("d_rel_mu_pct"),
                "d_rel_sigma_pct": (d.get("v7style") or {}).get("d_rel_sigma_pct"),
            },
            "bootstrap_difference_unpaired": d.get("bootstrap_difference_unpaired"),
            "reference_v7": st.get("documented_reference_v7"),
            "validation": st.get("validation"),
        }
    j["summary"] = summary
    j["script"] = l8.stat("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t8a_r3_l8_fsroff_world.py")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(j, fh, indent=1, allow_nan=True)
    data = out.read_bytes()
    print("written", out, len(data), "sha256", hashlib.sha256(data).hexdigest())
    print(json.dumps(summary["states"], indent=1, allow_nan=True)[:4000])


if __name__ == "__main__":
    main()
