"""Assemble the fit-side systematic table for the twelve parameters.

Inputs (all next to this file): data_fit_floor_<res>.json (the adopted fit), ksyst_<res>.json (likelihood knobs)
and ksyst_bg_<res>.json (data-side shifts).  Each pair of variations is turned into a one-sigma entry as

    half the spread between the two directions, times the ratio (adopted one sigma) / (variation size)

so the entry answers "if this input is wrong by its own one sigma, how far does the parameter move".  The adopted
one-sigma amounts, written before the table was read:

  floor      the measured displacement itself (0.09066 Z, 0.00267 J/psi GeV); the pair runs 0 and twice it
  yield      sigma_delta between 5 per cent and free (the design value 20 / 30 per cent is in between)
  tail       TAIL_SIGMA = 0.20 of N_m, moved as a truth shift of N_c (the pair is +-0.2 N_m)
  bg stat    sB of the layer, the K1b factor already applied
  bg method  J/psi 8 per cent of B (half of the measured 7 to 23 per cent gap to the sideband line);
             Z has no measured method spread beyond sB, so its +-100 per cent row is a lever arm, not an entry
  charge     one row width (the variation inflates the row by three)
  eps        the prior itself, 3 MeV, moved as a truth shift of the model's window mean

The J/psi baseline is the fit that uses the pool the model stage actually uses: the JPG2 gun pool with the
pool's own all-row derivative table (data_fit_floor_J_jpg2full.json, chi2 440.209 / 336).  Two model-side
rows are the chain that leads there, each one-sided like the weight row:

  pool       cached npz pool -> JPG2 pool, both with the cached derivative table (426.235 -> 424.650)
  deriv      cached derivative table -> the pool's own table (424.650 -> 440.209)

The three steps weight -> pool -> deriv are the whole model-side chain.  The other rows were measured against
earlier baselines; they are kept because they are expressed in units of the statistical error, which moved by
less than 0.3 per cent across the chain.  The caveats in the json say which parameters are not measurements.

The last row of the table is a diagnostic, not an entry: freeing eps's prior by a factor ten measures how strongly
a and eps trade against each other.  The total is the quadrature sum of the entries; the statement it supports is
the ratio of that total to the statistical error, not a new central value.

Usage: python ksyst_table.py
Writes ksyst_table.json and prints the tables.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = ["a_g0", "kappa_g0", "c_g0", "s_g0", "d_g0", "eps_g0",
         "a_g1", "kappa_g1", "c_g1", "s_g1", "d_g1", "eps_g1"]
PRIOR = np.array([0.002, 0.15, 0.002, 0.002, 0.002, 0.003, 0.002, 0.15, 0.008, 0.008, 0.02, 0.003])
BG_METHOD_SIGMA = {"J": 0.08, "Z": None}   # fraction of B; None = no entry, only the lever arm
# 2026-12-02: the class row can be read from kclass1.json (prior counted once); defaults are the old files
CLASS_FILE = os.environ.get("KSYST_CLASS", "kclass.json")
OUT_FILE = os.environ.get("KSYST_OUT", "ksyst_table.json")
TIER = lambda r: "data" if r <= 0.316 else ("prior" if r >= 0.949 else "partial")
BASE = {"Z": "data_fit_floor_Z.json", "J": "data_fit_floor_J_jpg2full.json"}
CHAIN = {"Z": [],
         "J": [("pool", "data_fit_floor_J_v5.json", "data_fit_floor_J_jpg2.json"),
               ("deriv", "data_fit_floor_J_jpg2.json", "data_fit_floor_J_jpg2full.json")]}
CAVEAT_TAIL = ("window-mean value, not a peak position: the model's low-mass tail is about half the data's, "
               "worth at least 3.5 MeV (1.8 priors) on a; do not quote it until the tail is modelled")
CAVEAT_KAPPA = ("statistical error plus 0.014 from the model sample: the two halves of the pool disagree by "
                "10 per cent in the variance derivative")
CAVEAT_NULL = ("the variance response is second order and dominated by kernel threshold crossings; this entry "
               "is a property of the model sample, not a smooth derivative")
CAVEAT_K2 = ("the move of the fit when the same-sign template's mass shape is allowed to be quadratic, one more "
             "term per cell; it is an upper bound on the shape systematic, not evidence that the true shape is "
             "quadratic: the control rows' excess chi2 is five sixths explained by the template's own scatter "
             "(kctrl5), so part of the k2 improvement is that scatter being absorbed; the row also "
             "moves with the control region: widening the "
             "bands lowers the largest entry by a fifth to a third (kwide: 0.63 -> 0.40 in Z, 1.20 -> "
             "0.94 in J/psi) while the J/psi kappa_g1 entry falls from 1.10 to 0.13, so the row is "
             "band-convention dependent at the factor-of-two level")
CAVEAT_CLASS = ("the move of the joint fit when {a, c, d} are freed per resonance (kclass.py); the split "
                "exists only in the joint likelihood, so the same absolute move enters both columns, expressed "
                "in each column's own statistical error (in the joint fit's units the moves run up to 1.89, a_g0, "
                "and 1.82, c_g0; in Z's units a_g0 0.99 and c_g0 0.67, in J/psi's a_g0 0.80 and c_g0 0.42).  It is "
                "a defensive upper bound, not evidence: the data do not prefer separate responses (delta chi2 "
                "4.89 for six parameters, p 0.56) and every move is at the noise floor of the freed freedom "
                "(move over floor 0.06 to 1.82); adding the row flips one tier: Z's c_g0 goes from partially "
                "determined to back at the prior (0.997)")
CAVEAT = {"Z": {},
          "J": dict([("a_g0", CAVEAT_TAIL), ("a_g1", CAVEAT_TAIL),
                     ("kappa_g0", CAVEAT_KAPPA), ("kappa_g1", CAVEAT_TAIL),
                     ("c_g0", CAVEAT_NULL), ("s_g0", CAVEAT_NULL), ("d_g0", CAVEAT_NULL),
                     ("c_g1", CAVEAT_NULL), ("s_g1", CAVEAT_NULL), ("d_g1", CAVEAT_NULL)])}


def load(res):
    bl = json.load(open(os.path.join(HERE, BASE[res]), encoding="utf-8"))
    kn = json.load(open(os.path.join(HERE, "ksyst_%s.json" % res), encoding="utf-8"))
    bg = json.load(open(os.path.join(HERE, "ksyst_bg_%s.json" % res), encoding="utf-8"))
    return bl, kn["variations"], bg["variations"]


def half(vp, vm):
    return 0.5 * (np.array(vp["shift_in_sigma0"]) - np.array(vm["shift_in_sigma0"]))


def weight_entry(res):
    """The model side's own weight: one alternative per resonance, so the move itself is the entry.

    Z: A x T x U (zuw.py / zuw_fit.py) against the unweighted pool the baseline uses.  J/psi: the fifth-version
    weights (kv5.py / kv5_fit.py) against the old step4 recipe.  Both are one-sided (there is no plus and minus
    variation), and both are the move of the fitted parameters in units of their statistical error.
    """
    fn = {"Z": "ksyst_weight_Z.json", "J": "ksyst_v5_J.json"}[res]
    o = json.load(open(os.path.join(HERE, fn), encoding="utf-8"))
    key = "ATU" if res == "Z" else "weight_v5"
    return np.array(o["rows"][key]["entry_stat"], float)


def k2_entry(res):
    """The quadratic background shape: the move of the quadratic refit, in units of the adopted sigma0.

    kfit_k2.py fits (k0, k1, k2) per cell from the adopted solution; shift_over_sigma0 is exactly the entry
    convention of this table.  It is one-sided by nature (there is no plus/minus pair), like the weight row.
    """
    fn = os.path.join(HERE, "ksyst_k2.json")
    if not os.path.exists(fn):
        return np.zeros(12)
    o = json.load(open(fn, encoding="utf-8"))
    return np.abs(np.array(o[res]["shift_over_sigma0"], float))


def chain_entries(res, sig):
    """The model-side chain: the move of every parameter from one fit to the next, in units of the adopted
    statistical error.  One-sided by nature (the later fit is the better-motivated one, not a plus/minus pair)."""
    out = {}
    for label, fa, fb in CHAIN[res]:
        a = json.load(open(os.path.join(HERE, fa), encoding="utf-8"))
        b = json.load(open(os.path.join(HERE, fb), encoding="utf-8"))
        out[label] = np.abs((np.array(b["par"])[:12] - np.array(a["par"])[:12]) / sig)
    return out


def truth_entry(res):
    """The truth-class row: the three groups of inputs each moved by one sigma (draft section 6).

    J/psi: group 1, the spectrum weight, is measured in ktruth.py; its three directions (normalisation,
    index, curvature) are independent inputs and enter in quadrature.  Z: group 2, the ATLAS angular
    coefficients A0 to A4, is measured in ktruth_z.py the same way.  Group 3, the two efficiency tables, is
    degenerate with the per-|y| normalisation direction (they are 1 everywhere the window's pairs live), so
    it is covered by group 1's normalisation row rather than measured separately; see NOTE.md.
    """
    f = os.path.join(HERE, "ktruth.json" if res == "J" else "ktruth_z.json")
    if not os.path.exists(f):
        return np.zeros(12)
    d = json.load(open(f, encoding="utf-8"))
    rows = d["rows"]
    return np.sqrt(sum(np.array(rows[k]) ** 2 for k in rows))


def class_entry(res, sig):
    """The 2a diagnostic: freeing {a, c, d} per resonance (kclass.py) moves the joint twelve.

    kclass.json stores the move in units of the joint fit's sigma; here it is divided by this column's own
    statistical error, so that the entry answers the table's question in the table's units.  The split exists
    only in the joint likelihood, so both columns carry the same absolute move (CAVEAT_CLASS).
    """
    f = os.path.join(HERE, CLASS_FILE)
    if not os.path.exists(f):
        return np.zeros(12)
    d = json.load(open(f, encoding="utf-8"))
    th = np.array(d["theta_shared"], float)
    move_abs = np.maximum(np.abs(np.array(d["theta_Z"], float) - th),
                          np.abs(np.array(d["theta_J"], float) - th))
    return move_abs / np.asarray(sig, float)


def chi2_sf(x, k):
    """Survival function of the chi2 distribution for even k (only k = 6 and 12 are used)."""
    from math import exp, factorial
    return exp(-x / 2.0) * sum((x / 2.0) ** j / factorial(j) for j in range(k // 2))


def class_summary():
    f = os.path.join(HERE, CLASS_FILE)
    if not os.path.exists(f):
        return {}
    d = json.load(open(f, encoding="utf-8"))
    nd = len(d["free"])
    return {"free": d["free"], "ndof": nd,
            "chi2_shared": d["chi2_shared"], "chi2_split": d["chi2_fixedmetric"],
            "delta_chi2": d["delta_chi2_fixedmetric"], "p_value": chi2_sf(-d["delta_chi2_fixedmetric"], nd),
            "move_over_noise_max": float(max(d["move_over_noise"])),
            "diff_over_sigma_max": float(max(abs(v) for v in d["diff_over_sigma"]))}


CAVEAT_UB = ("U-boundary probe number, not a refit: the 25 GeV table's model change is projected with",
  "z_weights_v3.py's fixed sensitivity matrix (line 218), in joint-fit statistical-error units for",
  "both columns.  Largest single entry is a_g0 0.20; the eps entries (0.17, 0.01) lie in directions",
  "the data barely constrain (their priors are four to six times wider than the data error), and no",
  "parameter changes tier when the row is added.")


CAVEAT_LOWTAIL = ("truth-side size, not a fit: adding a low-mass tail to the model as large as the "
                   "core-minus-wide excess the data show (2.5 to 6.8 MeV per cell) moves the two a's by 2.6 "
                   "sigma each and the two kappa's by 2.1 and 1.4, everything else below 0.1 (ktail3.py, "
                   "per-resonance two-pass baseline; direction is model window mean lowered).  The same "
                   "variation inside the joint likelihood moves a_g0 by 1.14 and a_g1 by 1.82 and costs "
                   "chi2 7.8, because Z's 192 control rows hold the shift (ktail2.py); the row quoted here is "
                   "the per-resonance one, consistent with how the other rows are measured.  J/psi only.")


def low_tail_entry():
    """Low-mass tail: model window means lowered by the data's core-minus-wide excess (ktail3.json)."""
    with open(os.path.join(HERE, "ktail3.json"), encoding="utf-8") as f:
        d = json.load(f)
    return np.abs(np.array(d["runs"]["tail_added"]["move_over_sigma"], float)[:12])


def ubound_entry():
    """The 25 GeV against 30 GeV U boundary, from the probe's projection (kubound.json)."""
    with open(os.path.join(HERE, "kubound.json"), encoding="utf-8") as f:
        d = json.load(f)
    return np.abs(np.array(d["vector"]))


def entries(res, var, varbg, sig):
    out = {}
    out["floor"] = half(var["floor_x2"], var["floor_off"])
    out["yield"] = half(var["yield_5"], var["yield_free"])
    out["tail"] = half(varbg["tail_plus"], varbg["tail_minus"])
    out["bg_stat"] = half(varbg["bg_stat_plus"], varbg["bg_stat_minus"])
    out["charge"] = np.array(var["charge_x3"]["shift_in_sigma0"]) / 3.0
    out["eps"] = half(varbg["eps_truth_plus"], varbg["eps_truth_minus"])
    lev = half(varbg["bg_method_plus"], varbg["bg_method_minus"]) / (2.0 * {"J": 0.15, "Z": 1.0}[res])
    out["bg_method_lever"] = lev            # per 100 per cent of B
    out["bg_method"] = lev * BG_METHOD_SIGMA[res] if BG_METHOD_SIGMA[res] else np.zeros(12)
    out["weight"] = weight_entry(res)
    out["bg_shape"] = k2_entry(res)
    out["eps_free_diag"] = np.array(var["eps_x10"]["shift_in_sigma0"])
    out["truth"] = truth_entry(res)
    out["class"] = class_entry(res, sig)
    out["u_boundary"] = ubound_entry()
    out["low_tail"] = low_tail_entry() if res == "J" else np.zeros(12)
    ce = chain_entries(res, sig)
    for label in ("pool", "deriv"):
        out[label] = ce.get(label, np.zeros(12))
    return out


def main():
    allout = {}
    for res in ("Z", "J"):
        bl, var, varbg = load(res)
        par = np.array(bl["par"])[:12]
        sig = np.array(bl["sigma_sol"])[:12]
        cov = np.array(bl["cov_sol"])[:12, :12]
        corr = cov / np.outer(sig, sig)
        ent = entries(res, var, varbg, sig)
        chain = [{"step": lab, "from": fa, "to": fb,
                  "chi2_from": float(json.load(open(os.path.join(HERE, fa), encoding="utf-8"))["chi2_sol"]),
                  "chi2_to": float(json.load(open(os.path.join(HERE, fb), encoding="utf-8"))["chi2_sol"])}
                 for lab, fa, fb in CHAIN[res]]
        names = [k for k in ent if k not in ("bg_method_lever", "eps_free_diag")]
        syst = np.sqrt(sum(ent[k] ** 2 for k in names))
        tot = np.sqrt(sig ** 2 + 1e-0 * syst ** 2)  # placeholder, replaced below
        sig_abs = sig  # sigma_sol is already absolute
        syst_abs = syst * sig_abs
        tot_abs = np.sqrt(sig_abs ** 2 + syst_abs ** 2)
        allout[res] = {"names": NAMES, "par": par.tolist(), "sigma": sig_abs.tolist(),
                       "rho": (sig_abs / PRIOR).tolist(), "tier": [TIER(r) for r in sig_abs / PRIOR],
                       "corr": corr.tolist(), "entries_sigma0": {k: ent[k].tolist() for k in ent},
                       "systematic_sigma0": syst.tolist(), "systematic_abs": syst_abs.tolist(),
                       "total_abs": tot_abs.tolist(), "syst_over_stat": (syst_abs / sig_abs).tolist(),
                       "ndf": int(bl["ndf"]), "chi2_sol": float(bl["chi2_sol"]),
                       "entries_used": names, "bg_method_sigma_fraction": BG_METHOD_SIGMA[res],
                       "baseline": BASE[res], "chain": chain, "caveats": CAVEAT[res],
                       "source_caveats": {"bg_shape": CAVEAT_K2, "class": CAVEAT_CLASS,
                                       "u_boundary": CAVEAT_UB, "low_mass_tail": CAVEAT_LOWTAIL},
                       "class_split": class_summary()}
        print("==== %s  chi2/ndf %.3f ====" % (res, bl["chi2_sol"] / bl["ndf"]), flush=True)
        print("%-9s %12s %11s %6s %-8s" % ("parameter", "value", "stat", "rho", "tier"), flush=True)
        for k in range(12):
            print("%-9s %12.5g %11.4g %6.3f %-8s" % (NAMES[k], par[k], sig_abs[k],
                                                     sig_abs[k] / PRIOR[k], TIER(sig_abs[k] / PRIOR[k])), flush=True)
        print("-- correlation with eps (same group): a_g0/eps_g0 %.3f  a_g1/eps_g1 %.3f" %
              (corr[0, 5], corr[6, 11]), flush=True)
        print("-- baseline %s  chi2_sol %.3f" % (BASE[res], bl["chi2_sol"]), flush=True)
        for c in chain:
            print("   %-6s %.3f -> %.3f  (%s -> %s)" % (c["step"], c["chi2_from"], c["chi2_to"],
                                                     c["from"], c["to"]), flush=True)
        print("-- systematic entries, in units of the statistical error", flush=True)
        print("%-14s" % "source" + "".join("%9s" % n for n in NAMES), flush=True)
        for k in names:
            print("%-14s" % k + "".join("%9.2f" % s for s in ent[k]), flush=True)
        print("%-14s" % "total syst" + "".join("%9.2f" % s for s in syst), flush=True)
        print("%-14s" % "bg lever/100%" + "".join("%9.2f" % s for s in ent["bg_method_lever"]), flush=True)
        print("%-14s" % "eps freed x10" + "".join("%9.2f" % s for s in ent["eps_free_diag"]), flush=True)
        cs = allout[res]["class_split"]
        if cs:
            print("-- class split (2a): delta chi2 %.2f for %d, p %.2f; largest move in the joint sigma %.2f, "
                  "largest class difference %.2f sigma" % (cs["delta_chi2"], cs["ndof"], cs["p_value"],
                                                           max(ent["class"] * 0 + np.array(
                                                               json.load(open(os.path.join(HERE, CLASS_FILE),
                                                                              encoding="utf-8"))["move_over_sigma"])),
                                                           cs["diff_over_sigma_max"]), flush=True)
        print("", flush=True)
    p = os.path.join(HERE, OUT_FILE)
    json.dump(allout, open(p, "w", encoding="utf-8"), indent=1)
    print("wrote", p, flush=True)


if __name__ == "__main__":
    main()
