# -*- coding: utf-8 -*-
"""The twelve parameters with and without the model-side window-mean systematic.

Prints, per resonance, the value, the quoted sigma, rho = sigma/prior and the tier (0.316 / 0.949 lines) for
the two treatments: the mean row as counting noise only (data_fit_<res>.json) and the mean row floored by the
model's own measured window-mean discrepancy (data_fit_floor_<res>.json; floor 3.64 MeV on J/psi, 144.32 MeV on
Z, from kbase_vs_data.py).

usage:  python -B kfloor_table.py J Z
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kfit as K  # noqa: E402


def tier(r):
    return "data" if r <= 0.316 else ("prior" if r >= 0.949 else "partial")


def main():
    for res in sys.argv[1:] or ["J", "Z"]:
        a = json.load(open(os.path.join(HERE, "data_fit_%s.json" % res), encoding="utf-8"))
        b = json.load(open(os.path.join(HERE, "data_fit_floor_%s.json" % res), encoding="utf-8"))
        print("== %s   no floor: chi2 %.1f/%d = %.3f    floored %.5f GeV: chi2 %.1f/%d = %.3f"
              % (res, a["chi2_sol"], a["ndf"], a["chi2_sol"] / a["ndf"], K.MEAN_FLOOR_MEASURED[res],
                 b["chi2_sol"], b["ndf"], b["chi2_sol"] / b["ndf"]))
        print("  %-9s %22s %22s   %s" % ("parameter", "no floor: value +- sigma", "floored: value +- sigma",
                                        "rho no/floor   tier no -> floor"))
        for i, n in enumerate(K.NAMES):
            pa, sa = a["par"][i], a["sigma_sol"][i]
            pb, sb = b["par"][i], b["sigma_sol"][i]
            ra, rb = sa / K.PRIOR[i], sb / K.PRIOR[i]
            print("  %-9s %+8.5f +- %7.5f  %+8.5f +- %7.5f   %5.3f/%5.3f  %s -> %s"
                  % (n, pa, sa, pb, sb, ra, rb, tier(ra), tier(rb)))


if __name__ == "__main__":
    main()
