# -*- coding: utf-8 -*-
"""How much the background moves a group row, per window (probe; a diagnostic of the data side only; GPU for the block).

Label: probe, sandbox; my check (Fable).  Numbers not to be quoted.

nd_step2.py's docstring gives as the reason for the narrow windows an ESTIMATE: in the J/psi's frozen window the
background raises the window variance by about 90 percent of the signal's, at 2 sigma68 by about 4 percent.  This
script measures it on the data sums, with the same subtraction the fit uses (BlockD.tstat): per group and window
    share      1 - S0' / S0                      (what the subtraction removes from the count)
    d_var      v(raw) / v(subtracted) - 1        (what the background adds to the window variance)
    d_mean     mu(raw) - mu(subtracted)          (what it adds to the window mean), also in units of the row's error
Nothing here enters the fit.  Written before the data stage is looked at; no prediction attached (it checks a number
quoted as a reason, and the reading is reported whatever it is).
usage: python -B nd_diag.py -> nd_diag.json
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("ND_STAGE", "none")
import nd_step2 as ND  # noqa: E402


def main():
    out = {"label": "probe, sandbox; diagnostic of the data side"}
    for res in ("Z", "J"):
        B = ND.BlockD(res)
        out[res] = {}
        for wi, name in enumerate(ND.WNAME):
            d = B.data(wi)
            ok = d["ok"]
            t = B.tstat(wi)
            raw = B.d_os[wi][:, :3]
            with np.errstate(divide="ignore", invalid="ignore"):
                mu_r = raw[:, 1] / raw[:, 0]
                v_r = raw[:, 2] / raw[:, 0] - mu_r ** 2
                share = 1.0 - t["S0"] / raw[:, 0]
                dvar = v_r / t["v"] - 1.0
                dmu = mu_r - t["mu"]
                dmu_err = dmu / np.sqrt(t["var_mu"])
                dvar_err = (v_r - t["v"]) / np.sqrt(t["var_v"])
            q = lambda a: [float(np.min(a[ok])), float(np.median(a[ok])), float(np.max(a[ok]))]
            pooled = float(1.0 - t["S0"][ok].sum() / raw[ok, 0].sum())
            out[res][name] = {"groups_used": int(ok.sum()), "share_pooled": pooled, "share_min_median_max": q(share), "variance_added_min_median_max": q(dvar),
                              "mean_added_GeV_min_median_max": q(dmu), "mean_added_in_row_errors_min_median_max": q(dmu_err),
                              "variance_added_in_row_errors_min_median_max": q(dvar_err)}
            print("%s %-6s: %3d groups ; background share pooled %.4f (median %.4f) ; added to the window variance: median %+.3f (min %+.3f, max %+.3f) of the signal's ; "
                  "added to the mean: median %+.2e GeV = %+.1f row errors ; variance: %+.1f row errors"
                  % (res, name, ok.sum(), pooled, np.median(share[ok]), np.median(dvar[ok]), np.min(dvar[ok]), np.max(dvar[ok]), np.median(dmu[ok]), np.median(dmu_err[ok]),
                     np.median(dvar_err[ok])), flush=True)
        del B
        ND.torch.cuda.empty_cache()
    json.dump(out, open(os.path.join(HERE, "nd_diag.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
