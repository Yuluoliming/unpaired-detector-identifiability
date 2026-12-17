# -*- coding: utf-8 -*-
"""M4 (2026-12-08: legacy\\ taken apart by type): one dry run and one smoke, each run once.

    .venv\\Scripts\\python.exe probes\\2026-12-08_legacy_dissolve\\m4_check.py dry     -> dry_run.json
    .venv\\Scripts\\python.exe probes\\2026-12-08_legacy_dissolve\\m4_check.py smoke   -> smoke.json

dry: no computation (the layout M4 promises, the registry, the door to otus_fastsim, the anchors' inputs, imports and
the frozen G3 libraries by sha256, test collection, places that frozen code builds from strings).  smoke: the test
suites and the refits of the eight anchors against their records.  Criteria and predictions: NOTE.md, written before
either run.  The M3 check (probes/2026-12-08_refactor/refactor_check.py) is a record of M3 and is not re-run: its D4
tests M3 facts (the root junctions, legacy\\).
Reads: the library, the anchors' inputs and records, _merge/M4_legacy_dissolve/*.json.  Writes: the two JSON.
"""
import glob
import hashlib
import importlib
import importlib.util
import json
import os
import platform
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np  # noqa: E402

from otus_analysis import legacy, paths  # noqa: E402

LINE = 1e-6
MODULES = ("paths", "legacy", "background", "fit", "kernel", "network", "taskkit", "codemap")
M4 = os.path.join(ROOT, "_merge", "M4_legacy_dissolve")
GIT_HISTORY = ("otus", "otus_fastsim_repo", "dimuon_anchor_release", "dimuon_anchor_tut_stage")


def sha256(p, normalise=False):
    with open(p, "rb") as fh:
        b = fh.read()
    return hashlib.sha256(b.replace(b"\r\n", b"\n") if normalise else b).hexdigest()


def is_junction(p):
    try:
        return bool(os.lstat(p).st_file_attributes & 0x400)
    except OSError:
        return False


def pytest_run(args, timeout):
    t0 = time.time()
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"] + args
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       timeout=timeout)
    lines = [ln for ln in p.stdout.splitlines() if ln.strip()]
    summary = next((ln for ln in reversed(lines) if re.search(r"\d+ (passed|failed|error|skipped|tests? collected)", ln)),
                   lines[-1] if lines else "")
    counts = {k: int(n) for n, k in re.findall(r"(\d+) (passed|failed|skipped|errors?|deselected)", summary)}
    return {"cmd": " ".join(cmd[1:]), "returncode": p.returncode, "summary": summary.strip("= "), "counts": counts,
            "seconds": round(time.time() - t0, 1), "tail": lines[-40:] if p.returncode else lines[-3:],
            "stderr_tail": p.stderr.splitlines()[-10:]}


def _module_from(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _spec_files(obj, out):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "file" and isinstance(v, str):
                out.append(v)
            else:
                _spec_files(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _spec_files(v, out)
    return out


# -- dry ------------------------------------------------------------------------------------------------------------
def dry():
    out = {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "checks": {}}
    c = out["checks"]
    import torch
    exe_ok = os.path.normcase(os.path.realpath(sys.executable)) == os.path.normcase(
        os.path.join(ROOT, ".venv", "Scripts", "python.exe"))
    c["D1"] = {"executable": paths.rel(sys.executable), "python": platform.python_version(), "torch": torch.__version__,
               "cuda": bool(torch.cuda.is_available()),
               "pass": exe_ok and platform.python_version() == "3.10.0" and torch.__version__ == "2.11.0+cu128"
               and bool(torch.cuda.is_available())}
    reg = paths.check()
    c["D2"] = {"n": len(reg), "missing": sorted(k for k, v in reg.items() if not v["exists"]),
               "on_E": sorted(k for k, v in reg.items() if str(v.get("path", "")).upper().startswith("E:"))}
    c["D2"]["pass"] = not c["D2"]["missing"] and not c["D2"]["on_E"]
    v = legacy.verify()
    c["D3"] = {k: v[k] for k in ("ok", "import_from", "n_files", "n_ok")}
    c["D3"]["pass"] = bool(v["ok"])
    # D4: the layout M4 promises
    neutral = os.environ.get("TEMP") or os.path.expanduser("~")
    r = subprocess.run([sys.executable, "-I", "-c", "import otus_fastsim; print(otus_fastsim.__file__)"], cwd=neutral,
                       capture_output=True, text=True)
    pth = os.path.join(ROOT, ".venv", "Lib", "site-packages", "__editable__.otus_fastsim-0.0.1.pth")
    gh = {n: os.path.isdir(os.path.join(ROOT, "archive", "git_history", n, ".git")) for n in GIT_HISTORY}
    g = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    c["D4"] = {"legacy_exists": os.path.lexists(os.path.join(ROOT, "legacy")),
               "root_junctions": [n for n in ("otus_fastsim", "dimuon_anchor", "otus") if os.path.lexists(os.path.join(ROOT, n))],
               "pth": open(pth, encoding="utf-8").read().strip(),
               "otus_fastsim_imported_from": r.stdout.strip(),
               "git_history": gh,
               "git_status_returncode": g.returncode, "git_status_lines": len(g.stdout.splitlines()),
               "git_status_errors": g.stderr.splitlines()[-5:],
               "legacy_links_ps1_gone": not os.path.exists(os.path.join(ROOT, "scripts", "legacy_links.ps1"))}
    c["D4"]["pass"] = (not c["D4"]["legacy_exists"] and not c["D4"]["root_junctions"]
                       and os.path.normcase(c["D4"]["pth"]) == os.path.normcase(os.path.join(ROOT, "src"))
                       and os.path.normcase(c["D4"]["otus_fastsim_imported_from"]) == os.path.normcase(
                           os.path.join(ROOT, "src", "otus_fastsim", "__init__.py"))
                       and all(gh.values()) and g.returncode == 0 and c["D4"]["legacy_links_ps1_gone"])
    from otus_analysis.fit import ANCHORS, JointFit, presets
    from otus_analysis.fit.model import read_json
    pre = presets()
    rows = {}
    for name in ANCHORS:
        cfg = pre[name]
        files = cfg.files()
        miss = [rr for rr, p in files.items() if not os.path.isfile(p)]
        rec = read_json(cfg.record)
        x0 = JointFit(cfg).start()
        rows[name] = {"inputs": {rr: {"path": paths.rel(p), "sha256": sha256(p)} for rr, p in files.items()
                                 if os.path.isfile(p)},
                      "missing": miss, "start_size": int(np.size(x0)), "record_par_size": len(rec["par"])}
        rows[name]["pass"] = not miss and rows[name]["start_size"] == rows[name]["record_par_size"]
    c["D5"] = {"anchors": rows, "pass": all(rr["pass"] for rr in rows.values())}
    imp = {}
    for m in MODULES:
        try:
            importlib.import_module("otus_analysis." + m)
            imp[m] = "ok"
        except Exception as e:                                       # noqa: BLE001  (the dry run reports all)
            imp[m] = "{}: {}".format(type(e).__name__, e)
    try:
        from otus_analysis.kernel import engine
        libs = engine.load_libs()
        imp["kernel.load_libs (frozen G3, sha256 checked)"] = sorted(libs)
        libs_ok = True
    except Exception as e:                                           # noqa: BLE001
        imp["kernel.load_libs (frozen G3, sha256 checked)"] = "{}: {}".format(type(e).__name__, e)
        libs_ok = False
    c["D6"] = {"imports": imp, "pass": libs_ok and all(imp[m] == "ok" for m in MODULES)}
    col = {"tests": pytest_run(["--collect-only", "tests"], 600),
           "tests_otus": pytest_run(["--collect-only", os.path.join("tests", "otus")], 600)}
    c["D7"] = {**col, "pass": col["tests"]["returncode"] == 0}
    # D8: places that frozen code builds from strings (the M4 review's cases)
    fig = _module_from(os.path.join(ROOT, "_audit", "FIG2", "fig2_common.py"), "m4check_fig2_common")
    spec_files = []
    for n in (2, 3, 4):
        sp = os.path.join(ROOT, "task_book", "OTUS_PROJECT_FIG%d_SPEC_2026-11-11.json" % n)
        if os.path.isfile(sp):
            _spec_files(json.load(open(sp, encoding="utf-8")), spec_files)
    spec_missing = sorted({f for f in spec_files if not os.path.exists(fig.abspath(f))})
    ds = paths.loc("anchor_datasets")
    rev = {sub: len(glob.glob(os.path.join(ds, sub, "part-*.npz"))) for sub in ("dimuon_pairs_v1", "dimuon_pairs_ss_v1")}
    cells = os.path.join(ROOT, "src", "otus_fastsim", "anchors", "cells.py")
    c["D8"] = {"fig_spec_files": len(set(spec_files)), "fig_spec_missing": spec_missing,
               "rev17_rev18_parts": rev, "psi2s_borrowed_sha_lf": sha256(cells, normalise=True)[:16]}
    c["D8"]["pass"] = (not spec_missing and len(set(spec_files)) > 0 and rev["dimuon_pairs_v1"] == 19
                       and rev["dimuon_pairs_ss_v1"] == 14 and c["D8"]["psi2s_borrowed_sha_lf"].startswith("d5261609"))
    out["pass"] = {k: vv["pass"] for k, vv in c.items()}
    out["all_pass"] = all(out["pass"].values())
    return out


# -- smoke ----------------------------------------------------------------------------------------------------------
def smoke():
    out = {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "line": LINE}
    out["S1"] = pytest_run(["tests"], 3600)
    out["S1"]["pass"] = out["S1"]["returncode"] == 0
    from otus_analysis.fit import ANCHORS, JointFit, presets
    from otus_analysis.fit import report
    pre = presets()
    rows = {}
    for name in ANCHORS:
        cfg = pre[name]
        t0 = time.time()
        fit = JointFit(cfg).fit()
        cmp = report.compare(fit, cfg.record, cfg.record_chi2_key)
        s = report.summary(fit)
        cmp.update({"seconds": round(time.time() - t0, 1), "tiers": s["tier"],
                    "n_directions_fixed_by_data": s["n_directions_fixed_by_data"],
                    "exactly_equal": cmp["d_chi2"] == 0.0 and cmp["max_dtheta_over_sigma"] == 0.0
                    and cmp["max_dsigma_rel"] == 0.0})
        cmp["pass"] = (abs(cmp["d_chi2"]) <= LINE and cmp["max_dtheta_over_sigma"] <= LINE
                       and cmp["max_dsigma_rel"] <= LINE and cmp["iters_equal"] and cmp["cycles_equal"])
        rows[name] = cmp
        print(name, {k: cmp[k] for k in ("d_chi2", "max_dtheta_over_sigma", "max_dsigma_rel", "iters", "iters_record",
                                          "seconds", "pass")}, flush=True)
    out["S2"] = {"anchors": rows, "pass": all(r["pass"] for r in rows.values()),
                 "all_exactly_equal": all(r["exactly_equal"] for r in rows.values())}
    # S3: the otus project's own suite, against its count before M4 (476 passed, 38 skipped, 26 failed for want of
    # h5py, in legacy\otus\tests on 2026-12-08)
    # Run 2 (deviation, written before run 2 started): the count before M4 was taken with
    # --continue-on-collection-errors, and run 1 left the flag out, so pytest stopped at the 23 h5py collection errors
    # ("Interrupted: 23 errors during collection") and S3 failed as written.  Run 2 passes the flag.  The 26 of the
    # count before M4 are 3 failed + 23 collection errors, which pytest reports apart under the flag, so the line counts
    # both against 26 (stricter than the line as written, which counted only "failed").
    out["S3"] = pytest_run(["--continue-on-collection-errors", os.path.join("tests", "otus")], 3600)
    k = out["S3"]["counts"]
    out["S3"]["before_M4"] = {"passed": 476, "skipped": 38, "failed": 26}
    out["S3"]["deviation"] = "run 2: --continue-on-collection-errors; failed + errors <= 26"
    bad = k.get("failed", 0) + k.get("errors", 0) + k.get("error", 0)
    out["S3"]["pass"] = k.get("passed", 0) >= 476 and bad <= 26
    out["pass"] = {kk: out[kk]["pass"] for kk in ("S1", "S2", "S3")}
    out["all_pass"] = all(out["pass"].values())
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    mode = sys.argv[1]
    res = {"dry": dry, "smoke": smoke}[mode]()
    name = {"dry": "dry_run.json", "smoke": "smoke.json"}[mode]
    with open(os.path.join(HERE, name), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1, default=str)
    print(json.dumps({"pass": res["pass"], "all_pass": res["all_pass"]}, indent=1))
