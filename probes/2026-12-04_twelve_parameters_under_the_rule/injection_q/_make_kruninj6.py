# -*- coding: utf-8 -*-
"""Builds kruninj6.py from ../injection/kruninj5.py (read only) by explicit replacements."""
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
    '"""The data-stage injection test, protocol v2, on the joint fit version 4 (kbase4.json, the stored fit Vq, quadratic term).\n\n'
    'kruninj6.py: made from ../injection/kruninj5.py by _make_kruninj6.py.  Changes: no OTUS_CONTINUE switch; the known answer KA is\n'
    'split into KA-a (noise off, the 13 yield-prior rows also left out; gates the run, line 1e-3) and KA-b (noise off, protocol\n'
    'likelihood; reported only); new seeds; reports the skewness of the zero-injection pulls and the number of pseudo-experiments in\n'
    'which any of c_g0, s_g0, c_g1, s_g1 ends more than 3 prior widths from its truth.')
# the gate: no bypass
rep('            if os.environ.get("OTUS_CONTINUE", "") != "1":\n                print("KNOWN ANSWER FAILED: stop.", flush=True)\n                return\n            print("KNOWN ANSWER FAILED: continuing as OTUS_CONTINUE=1 (reported, not repaired).", flush=True)\n',
    '            print("KNOWN ANSWER FAILED: stop.", flush=True)\n            return\n')
# yield-row switch
rep('def r_of_cal(x, ctx):', 'NOYIELD = {"on": False}\n\n\ndef r_of_cal(x, ctx):')
rep('        out.append(np.concatenate(keep + [r[off:]]))\n    return np.concatenate(out)',
    '        out.append(np.concatenate(keep + ([] if NOYIELD["on"] else [r[off:]])))\n    return np.concatenate(out)')
# KA split
i0 = txt.index("    # KA: noise off\n")
i1 = txt.index("    # KB: variances of the draws")
ka = '''    # KA: noise off.  KA-a (gates): the 13 yield-prior rows also left out; KA-b (reported): protocol likelihood
    def run_ka(tag):
        ka = {}
        rng = np.random.default_rng(1)
        r0 = pe(ctx, x_truth, rng, noise=False)
        ka["zero"] = {"max_abs_pull": float(np.max(np.abs(r0["pull"]))), "iters": r0["iters"], "ok": r0["ok"]}
        for nm, sg in (("kappa_g0", +1), ("eps_g1", -1)):
            k = names.index(nm)
            delta = np.zeros(12)
            delta[k] = sg * sizes[k]
            x_t = np.array(x_truth, float)
            x_t[:12] += delta
            r1 = pe(ctx, x_t, rng, noise=False)
            ka[nm] = {"max_abs_pull": float(np.max(np.abs(r1["pull"]))), "injected_pull": float(r1["pull"][k]),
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
    out["KA_b"] = run_ka("b (protocol likelihood; reported only)")
    out["KA"] = out["KA_a"]

'''
txt = txt[:i0] + ka + txt[i1:]
rep('    out["pass"] = bool(out["KA"]["pass"] and out["KB"]["pass"] and out["KC"]["pass"])',
    '    out["pass"] = bool(out["KA_a"]["pass"] and out["KB"]["pass"] and out["KC"]["pass"])')
# seeds
rep('seed_zero = 880200 if a.smoke else 20261710', 'seed_zero = 880900 if a.smoke else 20261810')
rep('seed = 20261711 + 10000 * ik + 100 * g', 'seed = 20261811 + 10000 * ik + 100 * g')
rep('seed = 880700 + 100 * ik + 10 * g', 'seed = 881400 + 100 * ik + 10 * g')
rep('out=ev("OTUS_OUT", "kinject5.json"))', 'out=ev("OTUS_OUT", "kinject6.json"))')
rep('(kbase4.json); roster', '(kbase4.json, Vq); roster')
rep('"label": "probe, sandbox; protocol v2 on fit version 4 (kbase4.json)"', '"label": "probe, sandbox; protocol v2 on fit version 4 (kbase4.json, Vq)"')
# the "far" counts: pe records them
rep('                "ok": bool(it1 < 40 and it2 < 40 and mv2 < 1e-3)}',
    '                "ok": bool(it1 < 40 and it2 < 40 and mv2 < 1e-3),\n'
    '                "far": bool(np.any(np.abs(th - x_t[:12])[[2, 3, 8, 9]] > 3.0 * np.asarray(F.PRIOR, float)[[2, 3, 8, 9]])),\n'
    '                "far_which": [int(j) for j in (2, 3, 8, 9) if abs(th[j] - x_t[j]) > 3.0 * float(F.PRIOR[j])]}')
rep('            out["zero"]["pulls"].append(r["pull"])\n', '            out["zero"]["pulls"].append(r["pull"])\n            out["zero"].setdefault("far", []).append(r["far"])\n')
rep('                    pulls.append(r["pull"])\n', '                    pulls.append(r["pull"])\n                    fars.append(r["far"])\n')
rep('            pulls = []\n            for j in range(a.nper):', '            pulls, fars = [], []\n            for j in range(a.nper):')
rep('"pulls": pulls, "self_mean"', '"pulls": pulls, "far": fars, "n_far": int(sum(fars)), "self_mean"')
# skewness and far counts in analyse
rep('    crit = []\n    n = 4 * nper', '    sk = (((p0 - pbar) ** 3).mean(axis=0) / p0.std(axis=0, ddof=0) ** 3)\n'
    '    out["zero"]["skewness"] = sk.tolist()\n    out["zero"]["n_far"] = int(sum(out["zero"].get("far", [])))\n'
    '    out["far_injected"] = {nm: int(sum(g["n_far"] for g in out["groups"] if g["name"] == nm)) for nm in roster}\n'
    '    out["far_injected_total"] = int(sum(g["n_far"] for g in out["groups"]))\n    crit = []\n    n = 4 * nper')
open(os.path.join(HERE, "kruninj6.py"), "w", encoding="utf-8").write(txt)
print("written kruninj6.py", len(txt))
