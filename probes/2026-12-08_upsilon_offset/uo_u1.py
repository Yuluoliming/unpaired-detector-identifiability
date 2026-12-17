# -*- coding: utf-8 -*-
"""U1 of the Upsilon-offset probe: the pole masses the templates are built with, against PDG 2026 (probe; one implementation).
Label: probe; one implementation; sandbox numbers.  Written 2026-12-08.

What it does.  For every line the gun samples store the generated mass of the onium before radiation (column m_onium,
a truncated Breit-Wigner about the generator's pole).  The templates are made from those pairs, so the pole the template
has is the centre of that distribution (the median; the mean is reported too).  The pole the code uses for stretching
(ho_common.POLES, "morph pole") is printed next to it.  PDG 2026 (pdglive, read 2026-12-08, given by the requester):
Upsilon(1S) 9460.40 +- 0.10 MeV, J/psi 3096.900 +- 0.006, psi(2S) 3686.097 +- 0.010; Upsilon(2S), (3S): not fetched.
Reported (1e-4 units): (m_PDG - m_template)/m for each line, with m_template = sample median.  Expected contribution to
delta(Upsilon) = [Upsilon(1S) own] - 0.93 x [J/psi own] (0.93 = the J/psi's weight at the Upsilon's muon momenta, given).
Known answer (written before the run): the first 5 million rows of each sample have a median of m_onium within 1 MeV
of ho_common.POLES (otherwise the column or the file is not what it is thought to be).

Predictions (requester's, copied verbatim; see uo_fit.py for all)
PU-a: U1's expected contribution is between +0.10 and +0.20 (probability 0.85).
usage: python -B uo_u1.py -> uo_u1.json
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import uo_common as C  # noqa: E402

COLS = ("m", "pt", "y", "pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2", "m_onium", "n_fsr_gamma", "e_fsr_gamma_sum", "pt_onium", "y_onium")
IM = COLS.index("m_onium")
FOLDERS = {"Jpsi": "JPG2", "psi2S": "PSI2S", "Y1S": "UPS1S", "Y2S": "UPS2S", "Y3S": "UPS3S"}
PDG = {"Jpsi": (3096.900, 0.006), "psi2S": (3686.097, 0.010), "Y1S": (9460.40, 0.10)}
NFILES = 10


def main():
    out = {"label": "probe; one implementation; sandbox numbers", "lines": {}}
    for line, fol in FOLDERS.items():
        paths = sorted(glob.glob(os.path.join("D:/otus_program_data", fol, "*.bin")))
        hi = [p for p in paths if os.path.basename(p).startswith("hi")] or paths
        vals = []
        for p in hi[:NFILES]:
            a = np.fromfile(p, dtype=np.float32)
            assert a.size % 16 == 0, p
            vals.append(a.reshape(-1, 16)[:, IM].astype(np.float64))
        v = np.concatenate(vals)
        med, mean = float(np.median(v)), float(v.mean())
        pole = C.POLE[line]
        r = {"files_read": len(hi[:NFILES]), "rows": int(v.size), "m_onium_median_MeV": 1e3 * med, "m_onium_mean_MeV": 1e3 * mean,
             "m_onium_16_84_MeV": [1e3 * float(np.quantile(v, 0.158655)), 1e3 * float(np.quantile(v, 0.841345))],
             "code_morph_pole_MeV": 1e3 * pole, "median_minus_code_pole_MeV": 1e3 * (med - pole),
             "known_answer_median_within_1MeV_of_code_pole": bool(abs(med - pole) < 1e-3)}
        if line in PDG:
            m, e = PDG[line]
            r["pdg_MeV"], r["pdg_error_MeV"] = m, e
            r["pdg_minus_template_over_m_1e4"] = 1e4 * (m - 1e3 * med) / m
            r["pdg_minus_template_over_m_1e4_mean_based"] = 1e4 * (m - 1e3 * mean) / m
            r["pdg_minus_code_pole_over_m_1e4"] = 1e4 * (m - 1e3 * pole) / m
            r["pdg_error_over_m_1e4"] = 1e4 * e / m
        else:
            r["pdg_note"] = "not fetched; value the code/sample uses reported only"
        out["lines"][line] = r
        print(line, json.dumps({k: (round(x, 5) if isinstance(x, float) else x) for k, x in r.items() if k != "m_onium_16_84_MeV"}), flush=True)
    L = out["lines"]
    w = 0.93
    own_y, own_j = L["Y1S"]["pdg_minus_template_over_m_1e4"], L["Jpsi"]["pdg_minus_template_over_m_1e4"]
    out["expected_contribution_to_delta_Upsilon_1e4"] = {"Upsilon_own": own_y, "Jpsi_own": own_j, "weight_Jpsi": w, "value": own_y - w * own_j,
                                                         "error_from_pdg": float(np.hypot(L["Y1S"]["pdg_error_over_m_1e4"], w * L["Jpsi"]["pdg_error_over_m_1e4"])),
                                                         "using_code_morph_poles": L["Y1S"]["pdg_minus_code_pole_over_m_1e4"] - w * L["Jpsi"]["pdg_minus_code_pole_over_m_1e4"]}
    json.dump(out, open(os.path.join(HERE, "uo_u1.json"), "w", encoding="utf-8"), indent=1)
    print("expected contribution:", json.dumps(out["expected_contribution_to_delta_Upsilon_1e4"]))


if __name__ == "__main__":
    main()
