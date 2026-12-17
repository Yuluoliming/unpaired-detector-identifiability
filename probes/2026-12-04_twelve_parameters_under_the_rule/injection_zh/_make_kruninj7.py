# -*- coding: utf-8 -*-
"""Builds kruninj7.py from ../injection/kruninj5.py (read only) by explicit replacements."""
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "injection", "kruninj5.py")
txt = open(SRC, encoding="utf-8").read()


def rep(old, new):
    global txt
    assert txt.count(old) == 1, (txt.count(old), old[:80])
    txt = txt.replace(old, new)


rep('"""The data-stage injection test, protocol v2, on the joint fit version 4 (kbase4.json, the stored fit Vf).',
    '"""The data-stage injection test, protocol v2 with one adaptation, on the stored fit kbase4_Vzh.json (c, s held at zero).\n\n'
    'kruninj7.py: made from ../injection/kruninj5.py by _make_kruninj7.py.  Adaptation: the model has no response to c_g0, s_g0,\n'
    'c_g1, s_g1, so the calibration likelihood = production minus the eight theta-prior rows of a, kappa, d, eps minus the 13 tail rows,\n'
    'the four prior rows of c, s kept (centre 0, not drawn): 539 rows.  Every summary is made on the eight parameters only.\n'
    'No bypass of a gate.  Old docstring follows.\n')
rep('KBASE4 = os.path.join(FV4, "kbase4.json")', 'KBASE4 = os.path.join(FV4, "kbase4_Vzh.json")')
# gate: no bypass
rep('            if os.environ.get("OTUS_CONTINUE", "") != "1":\n                print("KNOWN ANSWER FAILED: stop.", flush=True)\n                return\n            print("KNOWN ANSWER FAILED: continuing as OTUS_CONTINUE=1 (reported, not repaired).", flush=True)\n',
    '            print("KNOWN ANSWER FAILED: stop.", flush=True)\n            return\n')
# calibration likelihood: four prior rows of c, s kept at centre 0
rep('NOYIELD', 'NOYIELD') if False else None
rep('def r_of_cal(x, ctx):', 'NOYIELD = {"on": False}\nCS = [2, 3, 8, 9]\nEIGHT = [0, 1, 4, 5, 6, 7, 10, 11]\n\n\ndef r_of_cal(x, ctx):')
rep('        out.append(np.concatenate(keep + [r[off:]]))\n    return np.concatenate(out)',
    '        out.append(np.concatenate(keep + ([] if NOYIELD["on"] else [r[off:]])))\n'
    '    out.append(np.asarray(x, float)[CS] / np.asarray(F.PRIOR, float)[CS])   # the four prior rows kept, centre 0\n'
    '    return np.concatenate(out)')
rep('"rows_ok": bool(n_cal == n_prod - 12 - ncell)', '"rows_ok": bool(n_cal == n_prod - 8 - ncell and n_cal == 539)')
# KA split, on the eight parameters
i0 = txt.index("    # KA: noise off\n")
i1 = txt.index("    # KB: variances of the draws")
ka = '''    # KA: noise off.  KA-a (gates): the 13 yield-prior rows also left out, the eight parameters within 1e-3; KA-b (reported)
    def run_ka(tag):
        ka = {}
        rng = np.random.default_rng(1)
        r0 = pe(ctx, x_truth, rng, noise=False)
        ka["zero"] = {"max_abs_pull": float(np.max(np.abs(np.array(r0["pull"])[EIGHT]))), "iters": r0["iters"], "ok": r0["ok"]}
        for nm, sg in (("kappa_g0", +1), ("eps_g1", -1)):
            k = names.index(nm)
            delta = np.zeros(12)
            delta[k] = sg * sizes[k]
            x_t = np.array(x_truth, float)
            x_t[:12] += delta
            r1 = pe(ctx, x_t, rng, noise=False)
            ka[nm] = {"max_abs_pull": float(np.max(np.abs(np.array(r1["pull"])[EIGHT]))), "injected_pull": float(r1["pull"][k]),
                      "recovered_over_injected": float((r1["theta"][k] - x_truth[k]) / delta[k]), "iters": r1["iters"]}
        ka["pass"] = bool(all(v["max_abs_pull"] < 1e-3 for k, v in ka.items() if k != "pass"))
        print("KA-%s noise off: zero max|pull| %.2e; kappa_g0+ %.2e (recovered/injected %.6f); eps_g1- %.2e (%.6f)  %s"
              % (tag, ka["zero"]["max_abs_pull"], ka["kappa_g0"]["max_abs_pull"], ka["kappa_g0"]["recovered_over_injected"],
                 ka["eps_g1"]["max_abs_pull"], ka["eps_g1"]["recovered_over_injected"], "pass" if ka["pass"] else "FAIL"),
              flush=True)
        return ka

    NOYIELD["on"] = True
    out["KA_a"] = run_ka("a (yield rows left out; gates)")
    NOYIELD["on"] = False
    out["KA_b"] = run_ka("b (calibration likelihood as defined; reported only)")
    out["KA"] = out["KA_a"]

'''
txt = txt[:i0] + ka + txt[i1:]
rep('    out["pass"] = bool(out["KA"]["pass"] and out["KB"]["pass"] and out["KC"]["pass"])',
    '    out["pass"] = bool(out["KA_a"]["pass"] and out["KB"]["pass"] and out["KC"]["pass"])')
# seeds, output, labels
rep('seed_zero = 880200 if a.smoke else 20261710', 'seed_zero = 881600 if a.smoke else 20261910')
rep('seed = 20261711 + 10000 * ik + 100 * g', 'seed = 20261911 + 10000 * ik + 100 * g')
rep('seed = 880700 + 100 * ik + 10 * g', 'seed = 882100 + 100 * ik + 10 * g')
rep('out=ev("OTUS_OUT", "kinject5.json"))', 'out=ev("OTUS_OUT", "kinject7.json"))')
rep('(kbase4.json); roster', '(kbase4_Vzh.json, c and s held at zero); roster')
rep('"label": "probe, sandbox; protocol v2 on fit version 4 (kbase4.json)"',
    '"label": "probe, sandbox; protocol v2 with one adaptation (four prior rows of c, s kept at 0) on kbase4_Vzh.json", '
    '"parameters_summarised": ["a_g0", "kappa_g0", "d_g0", "eps_g0", "a_g1", "kappa_g1", "d_g1", "eps_g1"], "rows_calibration": 539')
# nonconverged in the zero set counted apart
rep('            nonconv += int(not r["ok"])\n        except Exception:\n            fails += 1\n            traceback.print_exc()\n        allpe += 1\n        if (i + 1) % 25 == 0:',
    '            nonconv += int(not r["ok"])\n            nonconv_zero += int(not r["ok"])\n        except Exception:\n            fails += 1\n            fails_zero += 1\n            traceback.print_exc()\n        allpe += 1\n        if (i + 1) % 25 == 0:')
rep('    fails, nonconv, allpe = 0, 0, 0\n', '    fails, nonconv, allpe = 0, 0, 0\n    fails_zero, nonconv_zero = 0, 0\n')
rep('    p0 = np.array(out["zero"]["pulls"])\n    out["zero"]["chi2_ndf_median"]',
    '    out["zero"]["failed"], out["zero"]["nonconverged"] = fails_zero, nonconv_zero\n'
    '    print("ZERO SET: failed %d, at the iteration cap %d of %d (smoke gate: both 0)" % (fails_zero, nonconv_zero, a.nzero), flush=True)\n'
    '    p0 = np.array(out["zero"]["pulls"])\n    out["zero"]["chi2_ndf_median"]')
# the eight in the summary
rep('    p0 = np.array(out["zero"]["pulls"])\n    pbar = p0.mean(axis=0)\n',
    '    p0 = np.array(out["zero"]["pulls"])[:, EIGHT]\n    pbar = p0.mean(axis=0)\n')
rep('if p0.shape[0] > 13 else float("nan")', 'if p0.shape[0] > 9 else float("nan")')
rep('"in1": [int((np.abs(p0[:, k]) <= 1).sum()) for k in range(12)]', '"in1": [int((np.abs(p0[:, k]) <= 1).sum()) for k in range(8)]')
rep('"in196": [int((np.abs(p0[:, k]) <= 1.96).sum()) for k in range(12)]', '"in196": [int((np.abs(p0[:, k]) <= 1.96).sum()) for k in range(8)]')
rep('out["zero"].update({"e": e,', 'out["zero"].update({"parameters": [names[k] for k in EIGHT], "e": e,')
open(os.path.join(HERE, "kruninj7.py"), "w", encoding="utf-8").write(txt)
print("written kruninj7.py", len(txt))

pl = open(os.path.join(os.path.dirname(HERE), "injection", "plot_kinject5.py"), encoding="utf-8").read()
for a, b in [("kinject5.json", "kinject7.json"), ("injection_v2_fit_v4.png", "injection_v2_fit_vzh.png"),
             ("names, z = d[\"names\"], d[\"zero\"]", "z = d[\"zero\"]\nnames = z[\"parameters\"]"),
             ("x = np.arange(12)", "x = np.arange(8)"),
             ("fit version 4 (probe, sandbox)", "fit Vzh, c and s held at zero; eight parameters (probe, sandbox)")]:
    assert pl.count(a) == 1, a
    pl = pl.replace(a, b)
open(os.path.join(HERE, "plot_kinject7.py"), "w", encoding="utf-8").write(pl)
print("written plot_kinject7.py")
