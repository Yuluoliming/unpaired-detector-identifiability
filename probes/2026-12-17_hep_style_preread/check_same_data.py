# -*- coding: utf-8 -*-
"""Check that the 2026-12-17 restyle of paper/preread/make_figures.py draws the same numbers as before.

Runs the backed-up script (paper/preread/figures_before_hep_style/make_figures.py) and the current one, each in its
own process, with every drawing call of matplotlib's Axes recorded (positional data, the data keywords, and the
numbers written in text).  Nothing is saved: Figure.savefig is replaced by a no-op.  Then, figure by figure, the set of
numbers drawn by the old script is compared with the set drawn by the new one (12 significant digits).

usage: python -B check_same_data.py            (runs both and compares)
       python -B check_same_data.py dump old|new <out.pkl>
"""
import os
import pickle
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
PREREAD = os.path.join(ROOT, "paper", "preread")
SCRIPTS = {
    "old": os.path.join(PREREAD, "figures_before_hep_style", "make_figures.py"),
    "new": os.path.join(PREREAD, "make_figures.py"),
}
FIGS = ["make_fig1", "make_fig2", "make_fig3", "make_fig4_and_5", "make_fig6"]
METHODS = ["scatter", "bar", "barh", "hist", "step", "plot", "errorbar", "fill_between", "fill_betweenx",
           "axvline", "axhline", "vlines", "hlines", "text", "annotate", "stairs"]
DATA_KW = ("x", "y", "y1", "y2", "x1", "x2", "height", "width", "left", "bottom", "yerr", "xerr", "values",
           "edges", "baseline", "xy")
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


def dump(which, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.axes
    import matplotlib.figure

    rec = {"current": None, "data": {}, "text": {}}

    def wrap(name, orig):
        def f(self, *args, **kw):
            cur = rec["current"]
            if cur is not None:
                if name in ("text", "annotate"):
                    s = args[2] if name == "text" and len(args) > 2 else (args[0] if name == "annotate" else kw.get("s", ""))
                    rec["text"].setdefault(cur, []).extend(float(m) for m in NUM.findall(str(s)))
                    pos = args[:2] if name == "text" else [args[1] if len(args) > 1 else kw.get("xy")]
                    rec["data"].setdefault(cur, []).append((name + ":pos", _flat(list(pos))))
                else:
                    vals = []
                    for a in args:
                        if not isinstance(a, str):
                            vals.extend(_flat(a))
                    for k in DATA_KW:
                        if k in kw and not isinstance(kw[k], str):
                            vals.extend(_flat(kw[k]))
                    rec["data"].setdefault(cur, []).append((name, vals))
                    if name == "hist":                   # what ax.hist bins and draws
                        import numpy as np
                        c, e = np.histogram(args[0], bins=kw.get("bins", 10))
                        rec["data"][cur].append(("hist:binned", _flat(c) + _flat(e)))
            return orig(self, *args, **kw)
        return f

    for m in METHODS:
        setattr(matplotlib.axes.Axes, m, wrap(m, getattr(matplotlib.axes.Axes, m)))
    matplotlib.figure.Figure.savefig = lambda self, *a, **k: None

    path = SCRIPTS[which]
    src = open(path, encoding="utf-8").read()
    anchor = "HERE = os.path.dirname(os.path.abspath(__file__))"
    assert src.count(anchor) == 1
    src = src.replace(anchor, f"HERE = r{PREREAD!r}")
    ns = {"__name__": "recorded", "__file__": path}
    exec(compile(src, path, "exec"), ns)
    for fn in FIGS:
        rec["current"] = fn
        ns[fn]()
        rec["current"] = None
    import matplotlib.pyplot as plt
    plt.close("all")
    with open(out, "wb") as fh:
        pickle.dump({"data": rec["data"], "text": rec["text"]}, fh)


def _key(x):
    return float(f"{x:.12g}")


def compare():
    tmp = os.environ.get("TEMP", HERE)
    py = sys.executable
    res = {}
    for which in ("old", "new"):
        out = os.path.join(tmp, f"chk_same_data_{which}.pkl")
        subprocess.run([py, "-B", os.path.abspath(__file__), "dump", which, out], check=True)
        res[which] = pickle.load(open(out, "rb"))
    report = {}
    for fn in FIGS:
        vo = {_key(v) for _, vals in res["old"]["data"].get(fn, []) for v in vals}
        vn = {_key(v) for _, vals in res["new"]["data"].get(fn, []) for v in vals}
        to = sorted({_key(v) for v in res["old"]["text"].get(fn, [])})
        tn = sorted({_key(v) for v in res["new"]["text"].get(fn, [])})
        report[fn] = {
            "n_values_old": len(vo), "n_values_new": len(vn),
            "only_old": sorted(vo - vn), "only_new": sorted(vn - vo),
            "text_numbers_old": to, "text_numbers_new": tn,
            "text_only_old": sorted(set(to) - set(tn)), "text_only_new": sorted(set(tn) - set(to)),
        }
        r = report[fn]
        print(f"== {fn}: drawn values old {r['n_values_old']}, new {r['n_values_new']}; "
              f"only in old {len(r['only_old'])}, only in new {len(r['only_new'])}; "
              f"text numbers only in old {r['text_only_old']}, only in new {r['text_only_new']}")
        print("   only in old:", r["only_old"][:60])
        print("   only in new:", r["only_new"][:60])
    import json
    with open(os.path.join(HERE, "check_same_data.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "dump":
        dump(sys.argv[2], sys.argv[3])
    else:
        compare()
