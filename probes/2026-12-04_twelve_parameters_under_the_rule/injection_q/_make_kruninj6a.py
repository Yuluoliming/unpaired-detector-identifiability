# -*- coding: utf-8 -*-
"""Builds kruninj6a.py (variant A, sandbox, not protocol v2) from kruninj6.py by explicit replacements."""
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
txt = open(os.path.join(HERE, "kruninj6.py"), encoding="utf-8").read()


def rep(old, new, count=1):
    global txt
    assert txt.count(old) == count, (txt.count(old), old[:80])
    txt = txt.replace(old, new)


rep('"""The data-stage injection test, protocol v2, on the joint fit version 4 (kbase4.json, the stored fit Vq, quadratic term).',
    '"""VARIANT A (sandbox, NOT protocol v2): prior rows of c_g0, s_g0, c_g1, s_g1 kept as auxiliary measurements.\n\n'
    'Made from kruninj6.py by _make_kruninj6a.py.  The only change: the calibration likelihood keeps four more rows\n'
    '(theta_k - centre_k)/P_k for k in c_g0, s_g0, c_g1, s_g1 (539 rows); centre_k = truth_k + P_k z, z from a generator seeded with\n'
    '(the pseudo-experiment seed + 5000000); noise off: centre = truth.  A smoke gate is evaluated at the end of a smoke run.\n\n'
    'Previous docstring follows.\n'
    'The data-stage injection test, protocol v2, on the joint fit version 4 (kbase4.json, the stored fit Vq, quadratic term).')
# extra rows
rep('NOYIELD = {"on": False}\n',
    'NOYIELD = {"on": False}\nCS_IDX = [2, 3, 8, 9]\nCENTRE = {"c": None}   # None: centre = truth (set per pseudo-experiment)\nTRUTH_CS = {"t": None}\n')
rep('    return np.concatenate(out)\n\n\ndef use_calibration',
    '    P = np.asarray(F.PRIOR, float)[CS_IDX]\n    cen = CENTRE["c"] if CENTRE["c"] is not None else TRUTH_CS["t"]\n'
    '    out.append((np.asarray(x, float)[CS_IDX] - cen) / P)\n    return np.concatenate(out)\n\n\ndef use_calibration')
# pe: seed and centre
rep('def pe(ctx, x_t, rng, noise=True):\n    real = {res: ctx[res]["data"] for res in RES}\n    try:\n',
    'def pe(ctx, x_t, rng, noise=True, seed=None):\n    real = {res: ctx[res]["data"] for res in RES}\n    try:\n'
    '        P = np.asarray(F.PRIOR, float)[CS_IDX]\n        TRUTH_CS["t"] = np.asarray(x_t, float)[CS_IDX]\n'
    '        if noise:\n            assert seed is not None\n            CENTRE["c"] = TRUTH_CS["t"] + P * np.random.default_rng(seed + 5000000).normal(size=4)\n'
    '        else:\n            CENTRE["c"] = None\n')
rep('    finally:\n        for res in RES:\n            ctx[res]["data"] = real[res]\n        ctx["sd"] = None\n',
    '    finally:\n        CENTRE["c"] = None\n        for res in RES:\n            ctx[res]["data"] = real[res]\n        ctx["sd"] = None\n')
rep('r = pe(ctx, x_truth, np.random.default_rng(seed_zero + i))', 'r = pe(ctx, x_truth, np.random.default_rng(seed_zero + i), seed=seed_zero + i)')
rep('r = pe(ctx, x_t, np.random.default_rng(seed + j))', 'r = pe(ctx, x_t, np.random.default_rng(seed + j), seed=seed + j)')
# truth for KC/KB (centre = truth): set before known answers
rep('    ctx = F.new_context()\n', '    ctx = F.new_context()\n    TRUTH_CS["t"] = x_truth[CS_IDX]\n')
rep('"rows_ok": bool(n_cal == n_prod - 12 - ncell)', '"rows_ok": bool(n_cal == n_prod - 12 - ncell + 4)')
rep('seed_zero = 880900 if a.smoke else 20261810', 'seed_zero = 880900 if a.smoke else 20261810')
rep('out=ev("OTUS_OUT", "kinject6.json"))', 'out=ev("OTUS_OUT", "kinject6a.json"))')
rep('"label": "probe, sandbox; protocol v2 on fit version 4 (kbase4.json, Vq)"',
    '"label": "variant A: prior rows of c, s kept as auxiliary measurements; not protocol v2 (probe, sandbox; fit version 4, Vq)"')
# smoke gate at the end
rep('    out["seconds"] = time.time() - t0\n',
    '    out["seconds"] = time.time() - t0\n'
    '    med = float(np.median(chi0)) if chi0 else None\n'
    '    gate_ok = bool(nonconv <= 1 and med is not None and 0.80 <= med <= 1.10)\n'
    '    out["smoke_gate"] = {"nonconverged": nonconv, "n_pe": allpe, "chi2_ndf_median_zero": med, "seconds_per_pe": out["seconds"] / max(allpe, 1), "holds": gate_ok}\n'
    '    print("SMOKE GATE (nonconverged <= 1, zero-injection chi2/ndf median in 0.80..1.10): nonconverged %d of %d, median %s, %.2f s/pe  %s" % (nonconv, allpe, med, out["seconds"] / max(allpe, 1), "holds" if gate_ok else "DOES NOT HOLD"), flush=True)\n')
open(os.path.join(HERE, "kruninj6a.py"), "w", encoding="utf-8").write(txt)
print("written kruninj6a.py", len(txt))

pl = open(os.path.join(HERE, "plot_kinject6.py"), encoding="utf-8").read()
for a, b in [("kinject6.json", "kinject6a.json"), ("injection_v2_fit_v4_q.png", "injection_v2_fit_v4_q_variant_a.png"),
             ('"Injection test, protocol v2, fit version 4, Vq (probe, sandbox); e = %.2f (line 29.8)" % z["e"]',
              '"variant A: prior rows of c, s kept as auxiliary measurements; not protocol v2\\n(probe, sandbox; fit version 4, Vq); e = %.2f (line 29.8)" % z["e"]')]:
    assert pl.count(a) == 1, a
    pl = pl.replace(a, b)
open(os.path.join(HERE, "plot_kinject6a.py"), "w", encoding="utf-8").write(pl)
print("written plot_kinject6a.py")
