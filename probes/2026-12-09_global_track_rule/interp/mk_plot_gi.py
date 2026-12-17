# -*- coding: utf-8 -*-
"""Builds plot_gi_all_cells.py from the 12-04 plot_ni.py (all_cells only), pointing at the phase B results."""
s = open(r"C:\Users\AhrixMarin\Desktop\otus_program\probes\2026-12-04_network_interpolation\plot_ni.py", encoding="utf-8").read()
s = s.replace("PROBES = os.path.dirname(HERE)", "PROBES = os.path.dirname(os.path.dirname(HERE))")
s = s.replace('FIG = os.path.join(ROOT, "figures", "2026-12-04_network_interpolation")', 'FIG = os.path.join(ROOT, "figures", "2026-12-09_global_track_rule")')
s = s.replace("ni_fit_results.json", "gi_fit_results_p1.json").replace("ni_fit_curves.npz", "gi_fit_curves_p1.npz")
a, b = s.index("def all_cells"), s.index("REG = ((")
blk = s[a:b]
head = s[:a]
UPS = '(("Ups|weighted", "B"), ("Ups|weighted, reference V1", "V1"), ("Ups|weighted", "N"))'
assert UPS in blk
blk = blk.replace(UPS, '(("Ups|glob, SS all|weighted, reference V1", "B"), ("Ups|glob, SS all|weighted, reference V1", "V1p"), ("Ups|glob, SS all|weighted, reference N", "N"))')
ZZ = '(("Z", "B"), ("Z", "V1"), ("Z", "N"))'
assert ZZ in blk
blk = blk.replace(ZZ, '(("Z|glob, SS all", "B"), ("Z|glob, SS all", "V1p"), ("Z|glob, SS all", "N"))')
blk = blk.replace("fitted together", "fitted together, both muons with a global track (SS all)")
blk = blk.replace('("Z", "Z", "pairs per 0.5 GeV"', '("Z", "Z, both muons with a global track (SS all)", "pairs per 0.5 GeV"')
blk = blk.replace("probe, numbers are not results", "probe; fields refit on Z under the global-track rule; numbers are not results")
head = head.replace('ci = C[conf]["index"]\n    return sum(Z["%d|%s|%d|%s" % (ci, variant', 'ci = C[conf]["index"]\n    variant = "V0" if variant == "B" else variant\n    return sum(Z["%d|%s|%d|%s" % (ci, variant')
open("plot_gi_all_cells.py", "w", encoding="utf-8").write(head + blk + '\nif __name__ == "__main__":\n    os.makedirs(FIG, exist_ok=True)\n    all_cells()\n')
