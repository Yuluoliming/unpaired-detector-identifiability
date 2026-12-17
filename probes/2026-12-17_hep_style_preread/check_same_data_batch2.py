# -*- coding: utf-8 -*-
"""Check that the 2026-12-17 restyle of the four thesis figures (batch 2) draws the same numbers as before.

For each script, the backed-up version (paper/preread/figures_before_hep_style/batch2/<path>) and the current one are
run in their own process with every drawing call of matplotlib's Axes recorded; Figure.savefig is a no-op and the
_sources.json files go to a temporary folder.  Histograms are recorded as what they bin (counts and edges) plus the
size, sum and sum of squares of their input, not value by value.  Then the set of numbers drawn (12 significant
digits) and the numbers written in text are compared, script by script.

usage: python -B check_same_data_batch2.py
       python -B check_same_data_batch2.py dump old|new <key> <out.pkl>
"""
import os
import pickle
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
BACK = os.path.join(ROOT, "paper", "preread", "figures_before_hep_style", "batch2")
SCRIPTS = {
    "fsh2_rho": "paper/figures/scripts/fsh2_which_parameters_the_data_fix.py",
    "fsh2_d": "paper/figures/scripts/fsh2_what_fixes_the_curvature_offset.py",
    "F1_bench": "paper/figures/scripts/thesis_F1_bench_response_layout.py",
    "phi_rows": "probes/2026-12-04_phi_rows_in_the_joint_fit/plot_pr.py",
}
METHODS = ["scatter", "bar", "barh", "hist", "hist2d", "step", "plot", "errorbar", "fill_between", "fill_betweenx",
           "axvline", "axhline", "axvspan", "axhspan", "vlines", "hlines", "text", "annotate", "stairs"]
DATA_KW = ("x", "y", "y1", "y2", "x1", "x2", "xmin", "xmax", "ymin", "ymax", "height", "width", "left", "bottom",
           "yerr", "xerr", "values", "edges", "baseline", "xy")
NUM = re.compile(r"[-+]?\d+(?:\.\d+)?")


def _flat(v):
    import numpy as np
    try:
        a = np.asarray(v, dtype=float).ravel()
    except (TypeError, ValueError):
        if isinstance(v, (list, tuple)):
            out = []
            for e in v:
                out.extend(_flat(e))
            return out
        return []
    return [float(e) for e in a if np.isfinite(e)]


def _summary(a):
    import numpy as np
    a = np.asarray(a, dtype=float).ravel()
    a = a[np.isfinite(a)]
    return [float(a.size), float(a.sum()), float((a * a).sum())]


def dump(which, key, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.axes
    import matplotlib.figure
    import numpy as np

    rec = {"data": [], "text": []}

    def wrap(name, orig):
        def f(self, *args, **kw):
            if name in ("text", "annotate"):
                s = args[2] if name == "text" and len(args) > 2 else (args[0] if name == "annotate" else kw.get("s", ""))
                rec["text"].extend(float(m) for m in NUM.findall(str(s)))
            elif name == "hist":
                c, e = np.histogram(args[0], bins=kw.get("bins", 10), range=kw.get("range"))
                rec["data"].append(("hist", _flat(c) + _flat(e) + _summary(args[0])))
            elif name == "hist2d":
                c, ex, ey = np.histogram2d(args[0], args[1], bins=kw.get("bins", 10), range=kw.get("range"))
                rec["data"].append(("hist2d", _flat(c) + _flat(ex) + _flat(ey) + _summary(args[0]) + _summary(args[1])))
            else:
                vals = []
                for a in args:
                    if not isinstance(a, str):
                        vals.extend(_flat(a))
                for k in DATA_KW:
                    if k in kw and not isinstance(kw[k], str):
                        vals.extend(_flat(kw[k]))
                rec["data"].append((name, vals))
            return orig(self, *args, **kw)
        return f

    for m in METHODS:
        setattr(matplotlib.axes.Axes, m, wrap(m, getattr(matplotlib.axes.Axes, m)))
    matplotlib.figure.Figure.savefig = lambda self, *a, **k: None

    rel = SCRIPTS[key]
    path = os.path.join(BACK, rel) if which == "old" else os.path.join(ROOT, rel)
    src = open(path, encoding="utf-8").read()
    if key == "phi_rows":          # the module runs at import; point HERE at the probe folder, not the backup
        anchor = "HERE = os.path.dirname(os.path.abspath(__file__))"
        assert src.count(anchor) == 1
        src = src.replace(anchor, "HERE = r{!r}".format(os.path.dirname(os.path.join(ROOT, rel))))
    ns = {"__name__": "recorded", "__file__": path}
    exec(compile(src, path, "exec"), ns)
    if key != "phi_rows":
        ns["main"](tempfile.mkdtemp(prefix="chk_b2_"))
    import matplotlib.pyplot as plt
    plt.close("all")
    with open(out, "wb") as fh:
        pickle.dump(rec, fh)


def _key(x):
    return float(f"{x:.12g}")


def compare():
    import json
    tmp = os.environ.get("TEMP", HERE)
    report = {}
    for key in SCRIPTS:
        res = {}
        for which in ("old", "new"):
            out = os.path.join(tmp, f"chk_b2_{key}_{which}.pkl")
            subprocess.run([sys.executable, "-B", os.path.abspath(__file__), "dump", which, key, out], check=True)
            res[which] = pickle.load(open(out, "rb"))
        vo = {_key(v) for _, vals in res["old"]["data"] for v in vals}
        vn = {_key(v) for _, vals in res["new"]["data"] for v in vals}
        to = sorted({_key(v) for v in res["old"]["text"]})
        tn = sorted({_key(v) for v in res["new"]["text"]})
        hist_o = [v for n, v in res["old"]["data"] if n in ("hist", "hist2d")]
        hist_n = [v for n, v in res["new"]["data"] if n in ("hist", "hist2d")]
        r = report[key] = {
            "n_values_old": len(vo), "n_values_new": len(vn),
            "only_old": sorted(vo - vn), "only_new": sorted(vn - vo),
            "text_numbers_old": to, "text_numbers_new": tn,
            "text_only_old": sorted(set(to) - set(tn)), "text_only_new": sorted(set(tn) - set(to)),
            "histograms_identical": hist_o == hist_n, "n_histograms": [len(hist_o), len(hist_n)],
        }
        print(f"== {key}: drawn values old {r['n_values_old']}, new {r['n_values_new']}; only in old "
              f"{len(r['only_old'])}, only in new {len(r['only_new'])}; histograms identical {r['histograms_identical']} "
              f"{r['n_histograms']}; text numbers only in old {r['text_only_old']}, only in new {r['text_only_new']}")
        print("   only in old:", r["only_old"][:40])
        print("   only in new:", r["only_new"][:40])
    with open(os.path.join(HERE, "check_same_data_batch2.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "dump":
        dump(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        compare()
