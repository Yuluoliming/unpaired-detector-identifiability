import json, sys
sys.stdout.reconfigure(encoding="utf-8")
for nm in ("Z","J"):
    d = json.load(open("part_%s_diag.json" % nm, encoding="utf-8"))
    print(nm, "cells", d["cells"], "total seconds", d["seconds_total"])
    print("  files:", len([f for f in d["files"] if f["dir"]=="OS"]), "OS,",
          len([f for f in d["files"] if f["dir"]=="SS"]), "SS")
    for c, v in d["per_cell"].items():
        print("  cell %-3s n_os=%9.0f n_ss=%9.0f ctrl_os=%9.0f win_os=%9.0f" %
              (c, v["n_os"], v["n_ss"], v["n_os_control"], v["n_os_window"]))
        for lvl in ("const","linear","low","high"):
            w = v[lvl]
            print("      %-6s rows=%3d chi2=%12.4f cond=%.3e pinv=%d k0=%.6f +- %.6f%s"
                  % (lvl, w["n_rows"], w["chi2"], w["cond"], w["n_pinv"], w["k0"], w["k0_error"],
                     "" if lvl!="linear" else "  k1=%.6f" % w["k1"]))
        print("      bkg const  count=%12.4f mean=%.6f var=%.6e" % tuple(v["const_bkg"]))
        print("      bkg linear count=%12.4f mean=%.6f var=%.6e" % tuple(v["linear_bkg"]))
