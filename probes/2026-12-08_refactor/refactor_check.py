# -*- coding: utf-8 -*-
"""The refactor of 2026-12-08 (M3 and the analysis library): one dry run and one smoke, each run once.

    .venv\\Scripts\\python.exe probes\\2026-12-08_refactor\\refactor_check.py dry     -> dry_run.json
    .venv\\Scripts\\python.exe probes\\2026-12-08_refactor\\refactor_check.py smoke   -> smoke.json

dry: no computation (places, files, imports, starting vectors).  smoke: the test suites and the refits of the eight
anchors against their records.  Criteria and predictions: NOTE.md, written before either run.
Reads: the library, the anchors' inputs and records, _merge/M3_desktop_cleanup/verify.json.  Writes: the two JSON.
"""
import hashlib
import importlib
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
DESK_ITEMS = ("otus", "dimuon_anchor", "otus_fastsim", "otus_rebirth", "otus_project", "otus.pptx",
              "OTUS_FASTSIM_PLAN_v1.2_2026-11-06.md", "REVIEW_PROMPT_dimuon_anchor_CSBS_2026-11-06.md",
              "OTUS 重开记：从原项目到 rebirth 的研究进展.pdf")
MODULES = ("paths", "legacy", "background", "fit", "kernel", "network", "taskkit", "codemap")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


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
    return {"cmd": " ".join(cmd[1:]), "returncode": p.returncode, "summary": summary.strip("= "),
            "seconds": round(time.time() - t0, 1), "tail": lines[-25:] if p.returncode else lines[-3:],
            "stderr_tail": p.stderr.splitlines()[-10:]}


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
    c["D2"] = {"n": len(reg), "missing": sorted(k for k, v in reg.items() if not v["exists"])}
    c["D2"]["pass"] = not c["D2"]["missing"]
    v = legacy.verify()
    c["D3"] = {k: v[k] for k in ("ok", "import_from", "n_files", "n_ok")}
    c["D3"]["pass"] = bool(v["ok"])
    desk = os.path.dirname(ROOT)
    with open(os.path.join(ROOT, "_merge", "M3_desktop_cleanup", "verify.json"), encoding="utf-8") as fh:
        m3 = json.load(fh)
    kept = {n: (is_junction(os.path.join(ROOT, n)) and os.path.normcase(os.path.realpath(os.path.join(ROOT, n)))
                == os.path.normcase(paths.loc("legacy", n))) for n in ("otus_fastsim", "dimuon_anchor")}
    temp = [p for p in (os.path.join(ROOT, "otus"), os.path.join(paths.loc("fastsim_repo"), ".venv"))
            if os.path.lexists(p)]
    c["D4"] = {"desktop_items": sorted(n for n in os.listdir(desk) if n in DESK_ITEMS), "kept_junctions": kept,
               "temporary_links_present": temp, "frozen_unchanged": {t: f["same"] for t, f in m3["frozen"].items()},
               "old_references_left": len(m3["old_references_left"])}
    c["D4"]["pass"] = (not c["D4"]["desktop_items"] and all(kept.values()) and not temp
                       and all(c["D4"]["frozen_unchanged"].values()) and c["D4"]["old_references_left"] == 0)
    from otus_analysis.fit import ANCHORS, JointFit, presets
    from otus_analysis.fit.model import read_json
    pre = presets()
    rows = {}
    for name in ANCHORS:
        cfg = pre[name]
        files = cfg.files()
        miss = [r for r, p in files.items() if not os.path.isfile(p)]
        rec = read_json(cfg.record)
        x0 = JointFit(cfg).start()
        rows[name] = {"inputs": {r: {"path": paths.rel(p), "sha256": sha256(p)} for r, p in files.items()
                                 if os.path.isfile(p)},
                      "missing": miss, "start_size": int(np.size(x0)), "record_par_size": len(rec["par"])}
        rows[name]["pass"] = not miss and rows[name]["start_size"] == rows[name]["record_par_size"]
    c["D5"] = {"anchors": rows, "pass": all(r["pass"] for r in rows.values())}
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
           "legacy_otus_fastsim": pytest_run(["--collect-only", os.path.join("legacy", "otus_fastsim", "repo", "tests")], 600)}
    c["D7"] = {**col, "pass": all(r["returncode"] == 0 for r in col.values())}
    out["pass"] = {k: v["pass"] for k, v in c.items()}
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
    out["S3"] = pytest_run([os.path.join("legacy", "otus_fastsim", "repo", "tests")], 3600)
    out["S3"]["pass"] = out["S3"]["returncode"] == 0
    out["pass"] = {k: out[k]["pass"] for k in ("S1", "S2", "S3")}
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
