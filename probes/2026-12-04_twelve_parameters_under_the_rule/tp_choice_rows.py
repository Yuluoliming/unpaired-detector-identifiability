# -*- coding: utf-8 -*-
"""Model-choice rows of the twelve-parameter fit under the rule, read off the ladder's controls (probe; CPU).

Label: probe; my check (Fable).  Sandbox numbers, not results.
Every row is the difference of two fits of kbase4.py that differ in one choice, in units of the baseline's
statistical errors (the sigma of the file named by TP_BASE, default kbase4.json).  No refit is made here.

  row                     difference    the choice
  angle_table_two_bins    Ve2 - Ve      the signed opening-angle table with one factor per charge ordering
  pass_map_symmetric      Ves - Ve      the pass map without its charge asymmetry
  same_sign_template      Vk  - Ve      the kept same-sign pairs as the template (control: section 2 of the NOTE
                                        gives the evidence for the main template; not an entry)
  bands_not_scaled        Vfu - Vf      the opening-angle table from the side bands as they are
  cs_held                 Vfh - Vf      c, s held at the tables' expansion point
  cs_expansion_point      Vg3 - Vf      the tables expanded at another point in c, s (the linear tables give the
                                        four a lever that depends on the expansion point)
  closure_residual        tp_closure_row.py   (baseline with the quadratic form only) the model made exact at the
                                        baseline's own point: |move| of the refit
  form_against_linear     Vf  - Vq      (quadratic baseline only) what the linear tables kept at Vf's point give
  cs_at_zero              Vzh - Vq      (quadratic baseline only) c = s = 0 exactly: another family, not a choice

Entries of the table (added in quadrature) and controls (reported only), decided before the numbers were put
together, with the reason:
  entry    pass_map_symmetric   the map's charge asymmetry is about twice the signal's and is not understood
  control  angle_table_two_bins, bands_not_scaled   coarser versions of a measured table
  control  same_sign_template   the two templates cannot both go with a straight line; the data chose
 baseline on linear tables (Vf):
  entry    cs_held, cs_expansion_point (the larger of the two per parameter)   the response to c, s is of second
           order and the linear tables do not hold it; no treatment on linear tables is exact
 baseline with the quadratic form (Vq; added 2026-12-04 after the form passed its closure):
  entry    closure_residual     what is left of the c, s treatment: the form against the exact pass at the solution
  superseded  cs_held, cs_expansion_point   they describe the linear tables, which this baseline does not use
  control  form_against_linear, cs_at_zero
 The rows taken from the ladder (the first four) were measured on linear tables; they are differences of two fits
 with the same treatment of c, s and are carried over as they are, in the new baseline's errors.  Not remeasured
 with the form: said so in the NOTE.
usage: [TP_BASE=kbase4_Vq.json] python -B tp_choice_rows.py  ->  tp_choice_rows_<fit>.json
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.environ.get("TP_BASE", "kbase4.json")
NAMES = ["a_g0", "kappa_g0", "c_g0", "s_g0", "d_g0", "eps_g0", "a_g1", "kappa_g1", "c_g1", "s_g1", "d_g1", "eps_g1"]
LADDER = (("angle_table_two_bins", "Ve2", "Ve", "control"), ("pass_map_symmetric", "Ves", "Ve", "entry"), ("same_sign_template", "Vk", "Ve", "control"),
          ("bands_not_scaled", "Vfu", "Vf", "control"), ("cs_held", "Vfh", "Vf", "cs"), ("cs_expansion_point", "Vg3", "Vf", "cs"))
QUAD = (("form_against_linear", "Vf", "Vq", "control"), ("cs_at_zero", "Vzh", "Vq", "control"))


def load(n):
    return json.load(open(os.path.join(HERE, "kbase4_%s.json" % n), encoding="utf-8"))


def main():
    base = json.load(open(os.path.join(HERE, BASE), encoding="utf-8"))
    tag = base.get("adopted_from") or os.path.splitext(BASE)[0].replace("kbase4_", "")
    quad = bool(base["configuration"].get("quadratic"))
    sig = np.array(base["sigma"][:12], float)
    out = {"label": "probe; model-choice rows from the ladder, in the baseline's statistical errors", "baseline": tag, "baseline_file": BASE,
           "quadratic_form": quad, "names": NAMES, "sigma": sig.tolist(), "rows": {}}
    print("baseline %s (%s)" % (tag, "quadratic form in c, s" if quad else "linear tables"))
    print("%-22s %-10s " % ("row", "kind") + " ".join("%8s" % n.replace("kappa", "kap") for n in NAMES) + "    dchi2")
    for name, a, b, kind in LADDER + (QUAD if quad else ()):
        if kind == "cs":
            kind = "superseded" if quad else "entry"
        ja, jb = load(a), load(b)
        d = (np.array(ja["theta"][:12]) - np.array(jb["theta"][:12])) / sig
        out["rows"][name] = {"difference": "%s - %s" % (a, b), "kind": kind, "entries": d.tolist(), "dchi2": ja["chi2"] - jb["chi2"],
                             "sigma_ratio": (np.array(ja["sigma"][:12]) / np.array(jb["sigma"][:12])).tolist()}
        print("%-22s %-10s " % (name, kind) + " ".join("%+8.2f" % v for v in d) + "   %+7.2f" % (ja["chi2"] - jb["chi2"]))
    if quad:
        cr = json.load(open(os.path.join(HERE, "tp_closure_row.json"), encoding="utf-8"))
        assert cr["baseline"].replace("kbase4_", "").replace(".json", "") == tag and cr["KR0"]["pass"], "the closure row belongs to another baseline"
        assert np.allclose(np.array(cr["sigma"]), sig, rtol=1e-12)
        d = np.array(cr["runs"]["+1"]["move"], float)
        out["rows"]["closure_residual"] = {"difference": "refit with the model made exact at the baseline's point - baseline", "kind": "entry",
                                           "entries": d.tolist(), "dchi2": cr["runs"]["+1"]["chi2"] - base["chi2"]}
        print("%-22s %-10s " % ("closure_residual", "entry") + " ".join("%+8.2f" % v for v in d) + "   %+7.2f" % (cr["runs"]["+1"]["chi2"] - base["chi2"]))
        second = np.abs(d)
        out["second_entry"] = "closure_residual"
    else:
        second = np.maximum(np.abs(out["rows"]["cs_held"]["entries"]), np.abs(out["rows"]["cs_expansion_point"]["entries"]))
        out["second_entry"] = "c, s treatment: the larger of cs_held and cs_expansion_point"
        out["cs_treatment_larger_of_the_two"] = second.tolist()
    quadsum = np.sqrt(np.array(out["rows"]["pass_map_symmetric"]["entries"]) ** 2 + second ** 2)
    out["entries_in_quadrature"] = quadsum.tolist()
    print("%-22s %-10s " % ("second entry", "") + " ".join("%8.2f" % v for v in second))
    print("%-22s %-10s " % ("entries in quadrature", "") + " ".join("%8.2f" % v for v in quadsum))
    json.dump(out, open(os.path.join(HERE, "tp_choice_rows_%s.json" % tag), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
