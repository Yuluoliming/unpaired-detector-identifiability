# -*- coding: utf-8 -*-
import json
from pathlib import Path
s = json.loads(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results\anchoring\summary.json").read_text(encoding="utf-8"))
for reg in ("jpsi", "psi2s", "ups1s"):
    rv = s["regions"][reg]
    print("=" * 70)
    print(reg, "n_usable_slices", rv.get("n_usable_slices"), "natural_width", rv.get("natural_width"))
    print("%-16s %-14s %8s %9s %11s %9s %9s %10s" % ("abseta", "apt", "n_win", "mu", "mu_err", "sigma", "sig_err", "sig_err/sig"))
    for sl in rv["slices"]:
        f = sl.get("fit") or {}
        ab = sl.get("abseta_lo", sl.get("abseta")); ap = sl.get("apt_lo", sl.get("apt"))
        if not f:
            print("%-16s %-14s  no fit (n_window=%s)" % (ab, ap, sl.get("n_window")))
            continue
        sig, se = f["sigma"], f["sigma_err"]
        print("%-16s %-14s %8.0f %9.5f %11.3g %9.5f %9.2g %10.3f" % (
            ab, ap, f.get("n_window", 0), f["mu"], f["mu_err"], sig, se, (se / sig if sig else float("nan"))))
