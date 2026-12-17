# Probe: the charge statistic split in two pT classes instead of cut.  Only errors and sensitivities; the value
# of the statistic is not computed.
import sys, numpy as np
sys.path.insert(0, sys.argv[1])
import sizing as z
d = z.load()
lo = np.minimum(d["pt_pos"], d["pt_neg"])
forms = {"threshold 17/8, r 10%": z.threshold(17.0, 8.0, 0.10), "bending 1/pT": lambda pt, eta, lead: z.PT_REF / pt - 1.0}
for cut in (20.0, 25.0):
    rows = {}
    for name, keep in (("low", lo <= cut), ("high", lo > cut)):
        part = {k: v[keep] for k, v in d.items()}
        for fname, f in forms.items():
            for cls, r in z.read_out(part, f).items():
                rows.setdefault(cls, {}).setdefault(name, {"n": r["n_pairs"], "err": r["stat_error_of_q_in_d"]})[fname] = r["shift_in_d_per_unit_size"]
    for cls, r in rows.items():
        w = (1 / r["low"]["err"] ** 2) / (1 / r["low"]["err"] ** 2 + 1 / r["high"]["err"] ** 2)
        comb = (1 / r["low"]["err"] ** 2 + 1 / r["high"]["err"] ** 2) ** -0.5
        print("split at %g | %s | low: n %d err %.2e | high: n %d err %.2e | weight of low %.4f | combined err %.2e" % (
            cut, cls, r["low"]["n"], r["low"]["err"], r["high"]["n"], r["high"]["err"], w, comb))
        for fname in forms:
            print("    %s: shift per unit size  low %+.3e  high %+.3e" % (fname, r["low"][fname], r["high"][fname]))
