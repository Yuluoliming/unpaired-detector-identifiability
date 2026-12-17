# -*- coding: utf-8 -*-
"""FGDATA1-REV1, step S9b (CPU): spectrum fits of the held-out resonances on the templates of every field vector, and
the G4 verdict of 8.7 with the total error assembled from the frozen section 9.

8.7 -> code
  * judged: psi(2S) cells 2 3 7 8 12 13 (17, 18 only reported), Upsilon(1S) cells 2 3 7 8 12 13 17 18 (the three
    Upsilon lines fitted together), each delta and s (28 tests), plus each resonance's combination of its judged cells
    (4 tests): 32 tests, |pull| line 3.906;
  * spectrum fit: OS = sum_l N_l T_l + (k0 + k1 x) SS, same-sign template ALL same-sign pairs times a free line;
    delta (peak still to move, 1e-4) and s (width still to stretch) from the closure fit (ni_fit.build / work, ho_fit
    unchanged; HOREV1/2); configurations "psi2S|rule, SS all" and "Ups|glob, SS all|weighted, reference N";
    the Upsilon with the rule on both signs is reported beside;
  * expectation delta = 0, s = 1; the Upsilon's delta: +0.165 (generator pole masses against PDG, a correction);
  * total error = statistical (+) the posterior of the fields (s.d., ddof 1, over the draws from N(x_hat, H^-1), each
    draw's templates rebuilt and refitted; a combination per draw with that draw's own fit errors) (+) the rows of
    section 9 that carry a number for delta and s, at their frozen sizes (stored probe files, all written before the
    freeze, 2026-12-09/10):
        Z group rows' same-sign factor 1.5 / 2.0 (larger shift)            gt_var_fit.json kss1p5, kss2p0
        |dxy| < 0.05 cm                                                    gt_var_fit.json dxy
        Z pass table on / off (bound)                                      gt_var_fit.json noweight
        J/psi pass map: largest of the three alternative maps              gt_jmap_fit.json jtable, jwide, jshare
        Z truth, full simulation against ours: 6.6 MeV = 0.66 x the shift for +10 MeV     gt_jmap_fit.json ztruth10
        Z truth, our generator's switches: bound 9.2 MeV = 0.92 x the shift for +10 MeV   gt_jmap_fit.json ztruth10
        the resonance's own pass numbers on / off (Upsilon 16 numbers; psi(2S) its table)  gi_fit_results_p1.json N vs Nnp / N_nopass
        Upsilon pT weight on / off (bound)                                 gi_fit_results_p1.json weighted vs no weight
        correlation length: larger of the shifts at 0.354 and 0.177        gt_cl_fit.json
        J/psi spectrum weight: three directions in quadrature              gt_rs_fit.json swnorm, swindex, swcurv
        background shape of the spectrum fit (quadratic - straight line), cell by cell (no number when the quadratic
        fit is at its bound)                                               quadratic_background.json
        Upsilon delta only: total radiation 20 % (0.145) and the error of the pole correction (0.107)
    Not in the error (8.7, section 9): the group-row window, the other spectrum-fit methods, the training statistic
    against the spectrum fit, the event selection, the kernel against the full simulation, the same-sign template choice.
  * pull = (value - expectation) / total; g4_passed = all 32 |pull| <= 3.906.
Assemblies reported: "stat" (statistical only), "B" (the rows of the 2026-12-09 rehearsal), "ALL" (B plus the three rows
added 2026-12-10), "decided" = ALL + correlation length + J/psi spectrum weight (the verdict is taken on "decided").

KA9 (mode ka9): the same assembly on the stored 12-09/12-10 inputs (central fit gi_fit_results_p1.json, posterior
gt_post_fit.json) against the numbers printed in the frozen text.
usage: python -B s9_fit.py ka9
       python -B s9_fit.py fit <prefix> [smoke]      (templates templates/gi_<line>_<prefix>_<key>[_smoke].npz,
                                                       keys from S9_fields[_smoke].npz; or the KA8 check with prefix ka8)
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PROBES = os.path.join(ROOT, "probes")
GT = os.path.join(PROBES, "2026-12-09_global_track_rule")
sys.path.insert(0, os.path.join(GT, "interp"))
sys.stdout.reconfigure(encoding="utf-8")
import gi_fit as GF  # noqa: E402   (module level only: imports ni_fit and ho_fit)

NF, HF = GF.NF, GF.HF
LINE, POLE, POLE_ERR, FSR = 3.906, 0.165, 0.107, 0.145
PSI, UPS, UPS_RULE = "psi2S|rule, SS all", "Ups|glob, SS all|weighted, reference N", "Ups|glob|weighted, reference N"
JUDGED = {PSI: [2, 3, 7, 8, 12, 13], UPS: [2, 3, 7, 8, 12, 13, 17, 18]}
CONF = [(PSI, "psi2S", False, None, ("D", "psi2S_os", "psi2S_ss_all")),
        (UPS, "Ups", True, "N", ("G", "Ups_os_glob", "Ups_ss_all")),
        (UPS_RULE, "Ups", True, "N", ("G", "Ups_os_glob", "Ups_ss_glob"))]
LINES_USED = ("psi2S", "Y1S", "Y2S", "Y3S")
Q = (("delta1e4", "err_delta1e4"), ("s", "err_s"))
load = lambda *p: json.load(open(os.path.join(*p), encoding="utf-8"))


def wmean(vals, errs):
    v, e = np.asarray(vals, float), np.asarray(errs, float)
    w = 1.0 / e ** 2
    return float((w * v).sum() / w.sum()), float(1.0 / np.sqrt(w.sum()))


# --------------------------------------------------------------------------------------------- the frozen rows
class Rows:
    """The section-9 rows for a test (configuration, cells, quantity), read from the stored probe files."""

    def __init__(self):
        self.var, self.jm = load(GT, "gt_var_fit.json"), load(GT, "gt_jmap_fit.json")
        self.cl, self.rs = load(GT, "gt_cl_fit.json"), load(GT, "gt_rs_fit.json")
        self.p1 = load(GT, "interp", "gi_fit_results_p1.json")["configurations"]
        self.qb = load(PROBES, "2026-12-09_spectrum_fit_background_shape", "quadratic_background.json")["configurations"]

    @staticmethod
    def series(F, conf, q, cells):
        """(central, {key: value}) of a single cell, or of the stored combination with exactly these cells."""
        C = F["configurations"][conf]
        keys = F["other_keys_in_the_order_of_the_lists"]
        if len(cells) == 1:
            b = C["cells"][str(cells[0])]
            return b["central"][q], dict(zip(keys, b["draws_" + q]))
        for b in C["combined"].values():
            if sorted(b["cells"]) == sorted(cells):
                return b["central_" + q]["mean"], dict(zip(keys, b["draws_" + q]))
        # not stored (only for readings reported beside): weights 1 / err^2 of each cell's central fit, for every key
        eq = "err_" + q
        e = [C["cells"][str(c)]["central"][eq] for c in cells]
        cen = wmean([C["cells"][str(c)]["central"][q] for c in cells], e)[0]
        return cen, {k: wmean([C["cells"][str(c)]["draws_" + q][i] for c in cells], e)[0] for i, k in enumerate(keys)}

    def p1_wmean(self, conf, variant, cells, q, eq):
        c = self.p1[conf]["variants"][variant]["cells"]
        return wmean([c[str(k)][q] for k in cells], [c[str(k)][eq] for k in cells])[0]

    def of(self, conf, cells, q, eq):
        r = {}
        cen, v = self.series(self.var, conf, q, cells)
        r["Z same-sign factor 1.5 / 2.0"] = max(abs(v["kss1p5"] - cen), abs(v["kss2p0"] - cen))
        r["|dxy| < 0.05 cm"] = abs(v["dxy"] - cen)
        r["Z pass table on / off (bound)"] = abs(v["noweight"] - cen)
        cen, v = self.series(self.jm, conf, q, cells)
        r["J/psi pass map (largest of three)"] = max(abs(v[k] - cen) for k in ("jtable", "jwide", "jshare"))
        r["Z truth: full simulation (6.6 MeV)"] = 0.66 * abs(v["ztruth10"] - cen)
        r["Z truth: our generator's switches (bound 9.2 MeV)"] = 0.92 * abs(v["ztruth10"] - cen)
        val = self.p1_wmean(conf, "N", cells, q, eq)
        V = self.p1[conf]["variants"]
        r["own pass numbers on / off (bound)"] = abs(self.p1_wmean(conf, "Nnp" if "Nnp" in V else "N_nopass", cells, q, eq) - val)
        if conf.startswith("Ups"):
            nw = "Ups|glob, SS all|no weight" if conf == UPS else "Ups|glob|no weight"
            r["Upsilon pT weight on / off (bound)"] = abs(self.p1_wmean(nw, "N", cells, q, eq) - val)
        cen, v = self.series(self.cl, conf, q, cells)
        r["correlation length (larger of two)"] = max(abs(v["ell0p354"] - cen), abs(v["ell0p177"] - cen))
        cen, v = self.series(self.rs, conf, q, cells)
        r["J/psi spectrum weight (three directions)"] = float(np.sqrt(sum((v[k] - cen) ** 2 for k in ("swnorm", "swindex", "swcurv"))))
        lc, qc = self.qb[conf]["line_cells"], self.qb[conf]["quad_cells"]
        if any(qc[str(c)]["at_bound"] for c in cells):
            r["background shape (quadratic - line)"] = None
        else:
            a = wmean([lc[str(c)][q] for c in cells], [lc[str(c)][eq] for c in cells])[0]
            b = wmean([qc[str(c)][q] for c in cells], [qc[str(c)][eq] for c in cells])[0]
            r["background shape (quadratic - line)"] = abs(b - a)
        if conf.startswith("Ups") and q == "delta1e4":
            r["total radiation 20 %"] = FSR
            r["error of the pole correction"] = POLE_ERR
        return r


B_ROWS = ("Z same-sign factor 1.5 / 2.0", "|dxy| < 0.05 cm", "Z pass table on / off (bound)", "J/psi pass map (largest of three)",
          "background shape (quadratic - line)", "Z truth: full simulation (6.6 MeV)", "total radiation 20 %", "error of the pole correction")
ALL_EXTRA = ("own pass numbers on / off (bound)", "Upsilon pT weight on / off (bound)", "Z truth: our generator's switches (bound 9.2 MeV)")
DECIDED_EXTRA = ("correlation length (larger of two)", "J/psi spectrum weight (three directions)")
ASSEMBLIES = {"B": B_ROWS, "ALL": B_ROWS + ALL_EXTRA, "decided": B_ROWS + ALL_EXTRA + DECIDED_EXTRA}


# --------------------------------------------------------------------------------------------- one test
def test(conf, cells, q, eq, central, draws, rows, label, judged):
    """central: {cell: fit dict}; draws: list of {cell: fit dict}."""
    val, stat = wmean([central[c][q] for c in cells], [central[c][eq] for c in cells])
    dv = [wmean([d[c][q] for c in cells], [d[c][eq] for c in cells])[0] for d in draws]
    post = float(np.std(dv, ddof=1)) if len(dv) > 1 else float("nan")
    expect = (POLE if conf.startswith("Ups") else 0.0) if q == "delta1e4" else 1.0
    r = rows.of(conf, cells, q, eq)
    t = {"configuration": conf, "cells": cells, "label": label, "quantity": "delta" if q == "delta1e4" else "s", "judged": judged,
         "value": val, "expectation": expect, "stat": stat, "posterior": post,
         "posterior_mean_shift_listed_not_used": (float(np.mean(dv)) - val) if dv else None, "rows": r,
         "at_bound_central": [c for c in cells if central[c].get("at_bound")], "at_bound_in_draws": int(sum(any(d[c].get("at_bound") for c in cells) for d in draws))}
    t["pull_stat_only"] = (val - expect) / stat
    for name, keys in ASSEMBLIES.items():
        tot = float(np.sqrt(stat ** 2 + post ** 2 + sum(r[k] ** 2 for k in keys if r.get(k) is not None)))
        t["total_" + name], t["pull_" + name] = tot, (val - expect) / tot
    return t


def assemble(central, draws, rows):
    """central[conf][cell], draws[k][conf][cell] -> tests (32 judged) and the reported-beside readings."""
    out = {"line": LINE, "tests": [], "beside": []}
    for conf in (PSI, UPS):
        for c in sorted(central[conf]):
            for q, eq in Q:
                (out["tests"] if c in JUDGED[conf] else out["beside"]).append(test(conf, [c], q, eq, central[conf], [d[conf] for d in draws], rows, "cell %d" % c, c in JUDGED[conf]))
        for q, eq in Q:
            out["tests"].append(test(conf, JUDGED[conf], q, eq, central[conf], [d[conf] for d in draws], rows, "combined, judged cells", True))
    for q, eq in Q:
        out["beside"].append(test(UPS, [2, 3, 7, 8], q, eq, central[UPS], [d[UPS] for d in draws], rows, "combined, four barrel cells (2, 3, 7, 8)", False))
        if UPS_RULE in central:
            out["beside"].append(test(UPS_RULE, [18], q, eq, central[UPS_RULE], [d[UPS_RULE] for d in draws], rows, "cell 18, rule on both signs", False))
            out["beside"].append(test(UPS_RULE, JUDGED[UPS], q, eq, central[UPS_RULE], [d[UPS_RULE] for d in draws], rows, "combined, rule on both signs", False))
    T = out["tests"]
    assert len(T) == 32
    summ = {}
    for name in ("stat_only",) + tuple(ASSEMBLIES):
        key = "pull_" + name
        big = max(T, key=lambda t: abs(t[key]))
        summ[name] = {"above_the_line": [[t["configuration"].split("|")[0], t["label"], t["quantity"], t[key]] for t in T if abs(t[key]) > LINE],
                      "largest_abs_pull": abs(big[key]), "largest": [big["configuration"].split("|")[0], big["label"], big["quantity"], big[key]]}
    out["summary"] = summ
    out["g4_passed"] = bool(not summ["decided"]["above_the_line"])
    out["combined"] = {"%s %s" % (t["configuration"].split("|")[0], t["quantity"]): {k: t[k] for k in ("value", "expectation", "stat", "posterior", "total_decided",
                                                                                                    "pull_stat_only", "pull_B", "pull_ALL", "pull_decided")}
                       for t in T if len(t["cells"]) > 1}
    return out


# --------------------------------------------------------------------------------------------- fits
def load_model(prefix, key, line, smoke):
    z = np.load(os.path.join(HERE, "templates", "gi_%s_%s_%s%s.npz" % (line, prefix, key, "_smoke" if smoke else "")))
    return {"cells": [int(c) for c in z["cells"]], "h": {str(v): z[str(v)] for v in z["variants"]}}


def fit_keys(prefix, keys, smoke, workers=6):
    data = {"D": dict(np.load(os.path.join(GF.NI_DIR, "ni_data.npz"))), "G": dict(np.load(os.path.join(GF.HERE, "gi_data.npz")))}
    tasks = []
    for key in keys:
        Mo = {l: load_model(prefix, key, l, smoke) for l in LINES_USED}
        for name, reg, wt, ref, (src, o, s) in CONF:
            B = NF.build(reg, ["N"], wt, ref, data[src][o], data[src][s], Mo)
            for c, d in B["cells"].items():
                tasks.append((key + "||" + name, c, d["os"], d["ss"], B["fe"], d["T"], d["T2"], d["poles"], B["de"], B["x"]))
    got = {}
    with ProcessPoolExecutor(workers) as ex:
        for name, c, out in ex.map(NF.work, tasks):
            k, conf = name.split("||")
            got.setdefault(k, {}).setdefault(conf, {})[int(c)] = {q: (bool(v) if q == "at_bound" else float(v)) for q, v in out["N"][0].items()
                                                                  if q in ("delta1e4", "err_delta1e4", "s", "err_s", "at_bound", "fixed_chi2", "fixed_ndf")}
    return got


def main():
    t0 = time.time()
    mode = sys.argv[1]
    rows = Rows()
    if mode == "ka9":
        p1 = load(GT, "interp", "gi_fit_results_p1.json")["configurations"]
        post = load(GT, "gt_post_fit.json")
        central = {conf: {int(c): v for c, v in p1[conf]["variants"]["N"]["cells"].items()} for conf in (PSI, UPS, UPS_RULE)}
        keys = post["other_keys_in_the_order_of_the_lists"]
        draws = []
        for i in range(len(keys)):
            d = {}
            for conf in (PSI, UPS, UPS_RULE):
                C = post["configurations"][conf]["cells"]
                d[conf] = {int(c): {"delta1e4": C[c]["draws_delta1e4"][i], "s": C[c]["draws_s"][i],
                                    # the draws' own fit errors are not stored per cell; the combination of a draw uses the
                                    # central fit's errors here (the stored combinations used each draw's own; KA9 notes it)
                                    "err_delta1e4": central[conf][int(c)]["err_delta1e4"], "err_s": central[conf][int(c)]["err_s"]} for c in C}
            draws.append(d)
        res = assemble(central, draws, rows)
        # for the two judged combinations the stored combinations (each draw with its own errors) are used, as 12-10 did
        for t in res["tests"]:
            if len(t["cells"]) > 1:
                qq = "delta1e4" if t["quantity"] == "delta" else "s"
                cen, dv = Rows.series(post, t["configuration"], qq, t["cells"])
                t["posterior"] = float(np.std(list(dv.values()), ddof=1))
                for name, keys_ in ASSEMBLIES.items():
                    tot = float(np.sqrt(t["stat"] ** 2 + t["posterior"] ** 2 + sum(t["rows"][k] ** 2 for k in keys_ if t["rows"].get(k) is not None)))
                    t["total_" + name], t["pull_" + name] = tot, (t["value"] - t["expectation"]) / tot
        get = lambda conf, q: [t for t in res["tests"] if t["configuration"] == conf and len(t["cells"]) > 1 and t["quantity"] == q][0]
        U, Us, P_, Ps = get(UPS, "delta"), get(UPS, "s"), get(PSI, "delta"), get(PSI, "s")
        cl_only = float((U["value"] - U["expectation"]) / np.sqrt(U["total_ALL"] ** 2 + U["rows"]["correlation length (larger of two)"] ** 2))
        checks = {"Ups_delta_stat_only": [U["pull_stat_only"], 3.34, 0.01], "Ups_delta_ALL": [U["pull_ALL"], 1.983, 0.002],
                  "Ups_delta_ALL_plus_correlation_length": [cl_only, 1.977, 0.002], "psi_delta_ALL": [P_["pull_ALL"], 1.33, 0.01],
                  "psi_s_ALL": [Ps["pull_ALL"], 0.24, 0.01], "Ups_s_ALL": [Us["pull_ALL"], -0.04, 0.01]}
        ka = {k: {"got": v[0], "frozen_text": v[1], "tolerance": v[2], "pass": bool(abs(v[0] - v[1]) <= v[2])} for k, v in checks.items()}
        ka["pass"] = bool(all(v["pass"] for v in ka.values()))
        res["KA9"] = ka
        res["label"] = "KA9: the assembly on the stored pre-freeze inputs (12-09 fields), against the frozen text"
        json.dump(res, open(os.path.join(HERE, "S9_ka9.json"), "w", encoding="utf-8"), indent=1, default=float)
        print("KA9 " + json.dumps(ka, default=float), flush=True)
        print("summary " + json.dumps(res["summary"], default=float), flush=True)
        return
    prefix = sys.argv[2]
    smoke = len(sys.argv) > 3 and sys.argv[3] == "smoke"
    if prefix == "ka8":
        got = fit_keys("ka8", ["main_n2p0"], False)["main_n2p0"]
        p1 = load(GT, "interp", "gi_fit_results_p1.json")["configurations"]
        wd = ws = 0.0
        for conf in (PSI, UPS, UPS_RULE):
            rc = p1[conf]["variants"]["N"]["cells"]
            for c, v in got[conf].items():
                wd, ws = max(wd, abs(v["delta1e4"] - rc[str(c)]["delta1e4"])), max(ws, abs(v["s"] - rc[str(c)]["s"]))
        ka = {"largest_abs_difference_delta1e4": wd, "line_delta": 1e-3, "largest_abs_difference_s": ws, "line_s": 1e-5, "pass": bool(wd < 1e-3 and ws < 1e-5)}
        json.dump({"KA8": ka, "fits": got}, open(os.path.join(HERE, "S9_ka8.json"), "w", encoding="utf-8"), indent=1, default=float)
        print("KA8 " + json.dumps(ka), flush=True)
        return
    keys = list(np.load(os.path.join(HERE, "S9_fields%s.npz" % ("_smoke" if smoke else ""))).files)
    got = fit_keys(prefix, keys, smoke)
    draws = [got[k] for k in keys if k != "central"]
    res = assemble(got["central"], draws, rows)
    res.update({"label": "FGDATA1-REV1 S9: G4 on the active solution (clean-room second implementation)", "smoke": smoke, "prefix": prefix,
                "keys": keys, "draws": len(draws), "fits": got, "wall_s": time.time() - t0})
    json.dump(res, open(os.path.join(HERE, "S9_g4%s.json" % ("_smoke" if smoke else "")), "w", encoding="utf-8"), indent=1, default=float)
    print("summary " + json.dumps(res["summary"], default=float), flush=True)
    print("g4_passed %s ; %.0f s" % (res["g4_passed"], time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
