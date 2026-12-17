# -*- coding: utf-8 -*-
"""Sort the uncommitted files into the proposed commits (2026-12-15). Reads git status; commits nothing.
Run from the project root: .venv\\Scripts\\python.exe probes\\2026-12-15_commit_plan\\batches.py"""
import json, hashlib, os, re, collections, subprocess, sys
sys.stdout.reconfigure(encoding="utf-8")
out = subprocess.run(["git", "-c", "core.quotepath=off", "status", "--porcelain=v1", "-uall", "-z"], capture_output=True).stdout.decode("utf-8")
items = [x for x in out.split("\0") if x]
mod = [x[3:] for x in items if x[:2].strip() == "M"]; unt = [x[3:] for x in items if x[:2] == "??"]
fx = {r["file"]: r["sha256_after"] for r in json.load(open("_merge/M4_legacy_dissolve/fix7_done.json", encoding="utf-8")) if r["step"] == "edit"}
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
B = collections.OrderedDict((k, []) for k in ("1 FGV1/FGDATA1 leftovers", "2 FGDATA1-REV1 and reconciliation", "3 preread", "4 earlier probes, reply draft, slides", "5 path rewrites of 12-08 (fix 7)", "6 decision record and plans", "HOLD thesis style diff", "LEAVE smoke output", "LEAVE other people's papers", "LEAVE pickles", "LEAVE generator logs", "LEAVE old run logs (left out on 12-04 too)", "LEAVE TeX by-products and the pdf copies of the backup", "??"))
same = changed = 0
for m in mod:
    if m in fx:
        B["5 path rewrites of 12-08 (fix 7)"].append(m)
        if sha(m) == fx[m]: same += 1
        else: changed += 1; print("   changed since fix 7:", m)
    elif m.startswith("probes/2026-12-08_legacy_dissolve/"): B["5 path rewrites of 12-08 (fix 7)"].append(m)
    elif m.startswith("paper/thesis/"): B["HOLD thesis style diff"].append(m)
    elif m == "CLAIMS_REGISTRY.csv": B["2 FGDATA1-REV1 and reconciliation"].append(m)
    elif m in ("CLAUDE.md", ".gitignore"): B["6 decision record and plans"].append(m)
    else: B["??"].append(m)
print("fix 7 files unchanged since:", same, "changed:", changed)
for u in unt:
    n = os.path.basename(u).lower()
    if u.endswith(".pkl"): k = "LEAVE pickles"
    elif "/sources_raw/" in u: k = "LEAVE other people's papers"
    elif u.startswith(("studies/PSI2S/", "probes/2026-11-29_upsilon_gen/")): k = "LEAVE generator logs"
    elif u.startswith("probes/2026-12-08_legacy_dissolve/"): k = "5 path rewrites of 12-08 (fix 7)"
    elif "smoke" in u.lower() or u in ("probes/2026-12-04_stretch_function/log_ka.txt", "probes/2026-12-04_stretch_function/sf_in_ka.json"): k = "LEAVE smoke output"
    elif re.match(r"probes/(2026-11-29_fit_library|2026-12-04_stretch_function)/_[^/]*\.log$", u): k = "LEAVE old run logs (left out on 12-04 too)"
    elif u.startswith(("task_book/OTUS_PROJECT_FGV1_", "task_book/FGV1_colab_bundle/", "probes/2026-12-11_fgv1_sandbox/", "probes/2026-12-09_global_track_rule/")): k = "1 FGV1/FGDATA1 leftovers"
    elif u.startswith(("studies/FGDATA1-REV1/", "probes/2026-12-15_fgdata1_rev1", "figures/2026-12-15_fgdata1_rev1", "task_book/OTUS_PROJECT_FGDATA1_REV1")): k = "2 FGDATA1-REV1 and reconciliation"
    elif u in ("paper/preread/build.txt", "paper/preread/otus_dimuon_prereadNotes.bib") or (u.startswith("paper/preread/before_2026-12-15/") and u.endswith(".pdf")): k = "LEAVE TeX by-products and the pdf copies of the backup"
    elif u.startswith(("paper/preread/", "paper/notes/meeting", "paper/notes/style", "probes/2026-12-15_preread", "figures/2026-12-15_preread")): k = "3 preread"
    elif u.startswith(("probes/2026-12-04_phi_rows", "figures/2026-12-04_phi_rows", "probes/2026-12-07_pt", "figures/2026-12-07_pt", "task_book/OTUS_PROJECT_REPLY", "paper/slides/")): k = "4 earlier probes, reply draft, slides"
    elif u.startswith(("paper/notes/thesis_compression", "task_book/OTUS_PROJECT_COMMIT_PLAN", "probes/2026-12-15_commit_plan/")): k = "6 decision record and plans"
    else: k = "??"
    B[k].append(u)
for k, v in B.items(): print("%-60s %5d files %9.2f MB" % (k, len(v), sum(os.path.getsize(x) for x in v) / 1e6))
print("not placed:"); [print("   ", x, os.path.getsize(x)) for x in B["??"][:60]]
pat = re.compile(rb"(sk-[A-Za-z0-9_\-]{20,}|ghp_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|xox[baprs]-[A-Za-z0-9\-]{10,}|-----BEGIN [A-Z ]*PRIVATE KEY|AIza[0-9A-Za-z_\-]{35}|(?i:api[_-]?key|secret|password|token)\s*[=:]\s*[\"'][^\"'\s]{12,}[\"'])")
hits = [x for k, v in B.items() if k[0].isdigit() for x in v if pat.search(open(x, "rb").read())]
print("files with key-like strings among the batches:", hits)
mail = re.compile(rb"[A-Za-z0-9._%+-]+@(?:uci\.edu|gmail\.com|qq\.com|[a-z0-9.-]+\.edu)")
print("files with e-mail addresses among the batches:", [x for k, v in B.items() if k[0].isdigit() for x in v if mail.search(open(x, "rb").read())])
here = os.path.dirname(os.path.abspath(__file__))
json.dump(B, open(os.path.join(here, "batches.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)
