# -*- coding: utf-8 -*-
"""Builds kruninj5.py from kruninj4.py by explicit string replacements (each must match exactly once)."""
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(os.path.dirname(HERE)), "2026-12-03_fit_v2", "injection", "kruninj4.py")
txt = open(SRC, encoding="utf-8").read()

REPL = [
    # header
    ('"""The data-stage injection test, protocol v2, on the joint fit version 2 (kbase2.json).',
     '"""The data-stage injection test, protocol v2, on the joint fit version 4 (kbase4.json, the stored fit Vf).\n\n'
     'Adapted from probes/2026-12-03_fit_v2/injection/kruninj4.py (fit version 2) by _make_kruninj5.py; the docstring below is the\n'
     'old one, kept for the specification; the changes are listed in NOTE.md.  Switches by environment variables\n'
     '(OTUS_SMOKE=1, OTUS_NZERO, OTUS_NPER, OTUS_MAXROSTER, OTUS_NKB, OTUS_OUT) because the fit library reads sys.argv[1] at import.'),
    # imports
    ('HERE = os.path.dirname(os.path.abspath(__file__))\nFV2 = os.path.dirname(HERE)\nsys.path.insert(0, FV2)\nimport fitv2 as F  # noqa: E402\n',
     'HERE = os.path.dirname(os.path.abspath(__file__))\nFV4 = os.path.dirname(HERE)\nsys.path.insert(0, FV4)\n'
     'import fitv4 as F  # noqa: E402\n\n'
     'KBASE4 = os.path.join(FV4, "kbase4.json")\nKB4 = F.configure_from(KBASE4)   # before anything else of the library is used\n'),
    # KC: the production fit through this code path starts from the baseline's own solution
    ('def known_answers(ctx, x_truth, kj_par, sizes, n_kb=2000):', 'def known_answers(ctx, x_truth, kj_par, sizes, n_kb=2000):\n    """kj_par: the vector the production fit is started from (here kbase4.json par itself)."""'),
    ('    base = json.load(open(os.path.join(FV2, "kbase2.json"), encoding="utf-8"))\n',
     '    base = json.load(open(KBASE4, encoding="utf-8"))\n'),
    ('"chi2_kbase2": base["chi2"]', '"chi2_kbase4": base["chi2"]'),
    ('np.array(base["theta"])) / np.array(base["sigma"][:12])))', 'np.array(base["theta"])) / np.array(base["sigma"][:12])))'),
    # argparse -> environment
    ('    ap = argparse.ArgumentParser()\n    ap.add_argument("--nzero", type=int, default=200)\n    ap.add_argument("--nper", type=int, default=50)\n'
     '    ap.add_argument("--max-roster", type=int, default=99)\n    ap.add_argument("--smoke", action="store_true")\n'
     '    ap.add_argument("--skip-known", action="store_true")\n    ap.add_argument("--n-kb", type=int, default=2000)\n'
     '    ap.add_argument("--out", default="kinject4.json")\n    a = ap.parse_args()\n',
     '    ev = os.environ.get\n    a = argparse.Namespace(nzero=int(ev("OTUS_NZERO", "200")), nper=int(ev("OTUS_NPER", "50")),\n'
     '                           max_roster=int(ev("OTUS_MAXROSTER", "99")), smoke=ev("OTUS_SMOKE", "") == "1",\n'
     '                           skip_known=ev("OTUS_SKIPKNOWN", "") == "1", n_kb=int(ev("OTUS_NKB", "2000")),\n'
     '                           out=ev("OTUS_OUT", "kinject5.json"))\n'),
    ('    kb2 = json.load(open(os.path.join(FV2, "kbase2.json"), encoding="utf-8"))\n    kj = json.load(open(os.path.join(F.JR.FIT, "kjoint.json"), encoding="utf-8"))\n    x_truth = np.array(kb2["par"], float)\n    sizes = np.array(kb2["injection_sizes"], float)\n    roster = list(kb2["roster"])[:a.max_roster]\n',
     '    kb2 = KB4\n    x_truth = np.array(kb2["par"], float)\n    kj = {"par": x_truth.tolist()}\n'
     '    # kbase4.json stores no injection_sizes: the rule of kbase3.py / kbase2.py, min(3 sigma, half the prior width)\n'
     '    sizes = np.minimum(3.0 * np.array(kb2["sigma"][:12], float), 0.5 * np.asarray(F.PRIOR, float))\n'
     '    roster = list(kb2["roster"])[:a.max_roster]\n'),
    ('seed_zero = 881000 if a.smoke else 20261510', 'seed_zero = 880200 if a.smoke else 20261710'),
    ('seed = 20261511 + 10000 * ik + 100 * g', 'seed = 20261711 + 10000 * ik + 100 * g'),
    ('seed = 881500 + 100 * ik + 10 * g', 'seed = 880700 + 100 * ik + 10 * g'),
    ('print("probe, sandbox; fit version 2; roster %s" % roster, flush=True)', 'print("probe, sandbox; fit version 4 (kbase4.json); roster %s" % roster, flush=True)'),
    ('"label": "probe, sandbox; protocol v2 on fit version 2"', '"label": "probe, sandbox; protocol v2 on fit version 4 (kbase4.json)"'),
    # the known-answer gate: continue (and report) when OTUS_CONTINUE=1
    ('        if not out["known_answers"]["pass"]:\n            print("KNOWN ANSWER FAILED: stop.", flush=True)\n            return\n',
     '        if not out["known_answers"]["pass"]:\n            if os.environ.get("OTUS_CONTINUE", "") != "1":\n                print("KNOWN ANSWER FAILED: stop.", flush=True)\n                return\n            print("KNOWN ANSWER FAILED: continuing as OTUS_CONTINUE=1 (reported, not repaired).", flush=True)\n'),
]
for old, new in REPL:
    assert txt.count(old) == 1, (txt.count(old), old[:70])
    txt = txt.replace(old, new)
open(os.path.join(HERE, "kruninj5.py"), "w", encoding="utf-8").write(txt)
print("written kruninj5.py", len(txt))
