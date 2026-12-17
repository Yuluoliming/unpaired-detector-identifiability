# -*- coding: utf-8 -*-
"""How the phi structure learned from the data extrapolates to a Z-prime, as a function of the power p of pT.
Probe, sandbox; CPU; field arithmetic only, no kernel pass.  Fable, 2026-12-03.  Nothing here is a result.

Why: the term table of the network route writes the charge-odd shift as q (pT/45)^p O(eta, phi) with p = 1.  On the
data (muon pT 8 to 60 GeV) the profiled power came out at 1.235 +- 0.063 (Z rows) and 1.167 +- 0.058 (Z and J/psi
rows): probes/2026-12-03_network_joint.  A Z-prime muon has pT of several hundred GeV, ten times beyond the trained
range, so a difference of 0.2 in p changes the predicted phi structure by (10)^0.2 = 1.6.  This script puts a number
on that for the generated Z-prime samples of zp_response.py.

What is computed, per event with both muons inside |eta| < 2.4 and pT > 3.5 GeV (generator level):
    x = -1/2 * sum over the two muons of [ E(eta, phi) + q (pT / 45 GeV)^p O(eta, phi) ]
the first-order relative mass shift made by the fields alone (zp_response.mass_of: pT_reco = pT_gen / (1 + r'), so a
positive shift of the residual lowers the mass; the sign does not enter the readings).  Fields: the phi-centred joint
fields, probes/2026-12-03_network_joint/fields_centred/joint_finegrid.npz (trained on Z and J/psi rows with p = 1).
CAVEAT, by construction: O was fitted with p = 1 and is used unchanged for every p.  Re-fitting O at another p
would rescale it so that the product (pT/45)^p O stays about the same at the Z muons' own pT; with a typical pT of
41 GeV that is a factor (41/45)^(1-p), 2 percent for p = 1.2.  It is ignored against the factor 1.6.

Readings per mass and power: the rms of x over the events; the same with both muons at |eta| < 1.2; the modulation
of the mean of x in 12 bins of the positive muon's phi (rms over the bins and peak to peak), as zp_response.py does.

Known answer, written before the run:
  KZP1  M = 1000, p = 1, both |eta| < 1.2: the modulation rms is within 20 percent of the kernel-pass number of
        zp_response.json (V2, phi_both_below_1.2: Z-only fields, uncentred, full kernel) -- different fields
        (correlation of the two O maps 0.998) and first order against the full pass, so not a tight line.
Predictions (2026-12-03; probability):
  ZP1 (0.7)  M = 1000: modulation(p = 1.2) / modulation(p = 1.0) is between 1.5 and 1.8.
  ZP2 (0.6)  M = 1000, p = 1.0, all accepted events: the rms of x is below the kernel's own 68 percent half-width
             (4.59 percent, V0) but above a third of it.
usage: python -B zp_power.py -> zp_power.json
"""
import glob
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
FIELDS = os.path.join(PROBES, "2026-12-03_network_joint", "fields_centred", "joint_finegrid.npz")
DATA_ZP = "D:/otus_program_data/ZP_probe"
MASSES = (500, 1000, 2000)
POWERS = (0.8, 1.0, 1.17, 1.3)
NPHI = 12


def modulation(x, phi):
    b = np.clip(((phi + np.pi) / (2 * np.pi) * NPHI).astype(int), 0, NPHI - 1)
    mean = np.array([x[b == i].mean() for i in range(NPHI)])
    d = mean - mean.mean()
    return float(np.sqrt(np.mean(d ** 2))), float(mean.max() - mean.min())


def main():
    z = np.load(FIELDS)
    E, O = np.asarray(z["E"], float), np.asarray(z["O"], float)
    ref = json.load(open(os.path.join(HERE, "zp_response.json"), encoding="utf-8"))
    out = {"label": "probe, sandbox; field arithmetic only", "fields": FIELDS, "powers": list(POWERS), "masses": {}}
    for M in MASSES:
        path = sorted(glob.glob(os.path.join(DATA_ZP, "zp_%d_*.bin" % M)))[0]
        a = np.fromfile(path, dtype=np.float32).reshape(-1, 22).astype(np.float64)
        pt, eta, phi, q = a[:, [3, 7]], a[:, [4, 8]], a[:, [5, 9]], a[:, [6, 10]]
        acc = np.all((np.abs(eta) < 2.4) & (pt > 3.5), axis=1)
        pt, eta, phi, q = pt[acc], eta[acc], phi[acc], q[acc]
        row = np.clip(((eta + 2.4) * 10.0).astype(int), 0, 47)
        col = np.clip(((phi + np.pi) * (96 / (2.0 * np.pi))).astype(int), 0, 95)
        Ef, Of = E[row, col], O[row, col]
        pos = np.where(q[:, 0] > 0, 0, 1)
        phi_pos = phi[np.arange(phi.shape[0]), pos]
        lo = np.all(np.abs(eta) < 1.2, axis=1)
        rec = {"file": os.path.basename(path), "n_accepted": int(acc.sum()), "n_both_below_1.2": int(lo.sum()),
               "median_muon_pt": float(np.median(pt)), "share_of_muons_above_200": float(np.mean(pt > 200.0)), "powers": {}}
        for p in POWERS:
            x = -0.5 * np.sum(Ef + q * (pt / 45.0) ** p * Of, axis=1)
            m_all, ptp_all = modulation(x, phi_pos)
            m_lo, ptp_lo = modulation(x[lo], phi_pos[lo])
            rec["powers"]["%.2f" % p] = {"rms_all": float(x.std()), "rms_both_below_1.2": float(x[lo].std()), "modulation_rms_all": m_all,
                                         "modulation_ptp_all": ptp_all, "modulation_rms_both_below_1.2": m_lo, "modulation_ptp_both_below_1.2": ptp_lo}
        kv = ref["masses"][str(M)]["variants"] if str(M) in ref.get("masses", {}) else None
        rec["kernel_pass"] = None
        if kv is not None:
            try:
                rec["kernel_pass"] = {"V0_half68_all": kv["V0"]["all"]["half68"], "V2_half68_all": kv["V2"]["all"]["half68"],
                                      "V2_modulation_rms_both_below_1.2": kv["V2"]["phi_both_below_1.2"]["rms"],
                                      "V0_modulation_rms_both_below_1.2": kv["V0"]["phi_both_below_1.2"]["rms"]}
            except (KeyError, TypeError) as e:
                rec["kernel_pass"] = {"error": "layout of zp_response.json not as expected: %r ; keys %s" % (e, list(kv.keys())[:12])}
        out["masses"][str(M)] = rec
        print("M = %d GeV: %d accepted events (%d with both |eta| < 1.2), median muon pT %.0f GeV, %.1f%% of the muons above 200 GeV"
              % (M, rec["n_accepted"], rec["n_both_below_1.2"], rec["median_muon_pt"], 100 * rec["share_of_muons_above_200"]))
        for p in POWERS:
            r = rec["powers"]["%.2f" % p]
            print("   p = %.2f: rms of the field-made mass shift %.2f%% (all), %.2f%% (both |eta| < 1.2) ; modulation over phi, both |eta| < 1.2: rms %.2f%%, peak to peak %.2f%%"
                  % (p, 100 * r["rms_all"], 100 * r["rms_both_below_1.2"], 100 * r["modulation_rms_both_below_1.2"], 100 * r["modulation_ptp_both_below_1.2"]))
        print("   kernel pass (zp_response.json):", rec["kernel_pass"])
    r1 = out["masses"]["1000"]
    kp = r1["kernel_pass"] or {}
    tests = {}
    if "V2_modulation_rms_both_below_1.2" in kp:
        ratio = r1["powers"]["1.00"]["modulation_rms_both_below_1.2"] / kp["V2_modulation_rms_both_below_1.2"]
        tests["KZP1"] = bool(0.8 < ratio < 1.2)
        tests["KZP1_ratio"] = float(ratio)
        tests["ZP2"] = bool(kp["V0_half68_all"] / 3.0 < r1["powers"]["1.00"]["rms_all"] < kp["V0_half68_all"])
    # 1.17 stands in for the prediction's 1.2 (the data's joint profile); the ratio at exactly 1.2 is interpolated in log
    m10, m117 = r1["powers"]["1.00"]["modulation_rms_both_below_1.2"], r1["powers"]["1.17"]["modulation_rms_both_below_1.2"]
    ratio12 = float(np.exp(np.log(m117 / m10) * 0.2 / 0.17))
    tests["ZP1"] = bool(1.5 < ratio12 < 1.8)
    tests["ZP1_ratio_at_1.2"] = ratio12
    out["tests"] = tests
    print(tests)
    json.dump(out, open(os.path.join(HERE, "zp_power.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
