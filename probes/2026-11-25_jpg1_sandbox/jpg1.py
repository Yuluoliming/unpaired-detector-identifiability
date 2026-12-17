# -*- coding: utf-8 -*-
"""JPG1 driver -- a generator-level J/psi -> mu mu sample in the kinematic region of the 2012 dimuon data.

Run only as: "<PY>" -B "<OUT>\\jpg1.py" --step <S1 | smoke | G_01 ... G_30 | merge | S5>

What it does.  Pythia 8.318 (WSL) with the generator source jpsi_gen_v2.cc: the source of the 2026-11-07 sample
(scripts/otus_fastsim/code/t4c_onia_bias_gen.cc) with a memo in the search for the ancestors of a photon and nothing
else changed.  Settings: pp at 8 TeV, pTHat above 8 GeV, phase space oversampled as (pTHat / 20)^5, everything
else as on 2026-11-07.  Each G step runs 28 jobs side by side and stores their rows as one array file.

S1 proves, before anything is generated: the inputs; that v2 gives byte-identical output to the base for the
same seed and settings (expected sha256 of the output written here beforehand); that Pythia reports 8 TeV and
the changed settings and no others; that the reader of the generator's text output is right.
Nothing here uses data.  Seeds of the production are not used anywhere else.
"""
import hashlib
import os
import re
import subprocess
import sys
import time

import numpy as np

ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
P_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src", "otus_analysis", "taskkit"))

import taskkit as T  # noqa: E402

SANDBOX = os.environ.get("JPG1_SANDBOX") == "1"        # the author's run-through; never set in the task
P_DATA = os.path.join(P_HERE, "data_sandbox") if SANDBOX else os.path.join("D:" + os.sep, "otus_program_data", "JPG1")
P_CC = os.path.join(P_HERE, "jpsi_gen_v2.cc")
P_SET = os.path.join(P_HERE, "set_443_e8_min8_pow5_ref20.txt")
P_SH = os.path.join(P_HERE, "run_jobs.sh")
P_BASE_CC = os.path.join(ROOT, "scripts", "otus_fastsim", "code", "t4c_onia_bias_gen.cc")
P_BASE_SET = os.path.join(ROOT, r"D:\otus_program_data\otus_fastsim\priors", "biased_v1", "settings", "set_443_pow2_ref6.txt")
P_CELLS = os.path.join(ROOT, "src", "otus_fastsim", "anchors", "cells.py")
P_INPUTS = (
    ("GEN_V2", P_CC, "aed68133f897d264865f3547b98a96f962d82bc864b1cbd9dd3bc76a8acf465e"),
    ("SETTINGS", P_SET, "5bee08d448c2ada0941fa28dea66880f9c76b330346d1a617481cb0ef30209bf"),
    ("RUN_JOBS", P_SH, "bd99fff2f89b2fb58080b74288da69d53da3eeadb879f173bd16a0765d9a913c"),
    ("BASE_CC", P_BASE_CC, "aa57d4f9072bf65dad1650cfd1b6d0277c636c433e235703cecf70214c69a3a7"),
    ("BASE_SETTINGS", P_BASE_SET, "fba51527dee55064546266406fa57dffdc74126de970893a6f1595a5af462755"),
    ("CELLPY", P_CELLS, "d5261609f9e50bd586e880c5df12d475aaeb53bb934a99da5090a96059e113fc"),
)

TASK = T.Task("JPG1", P_HERE, [os.path.abspath(__file__), P_CC, P_SET, P_SH])
P_S1 = TASK.path("S1_checks.json")
P_S2 = TASK.path("S2_smoke.json")
P_S3 = TASK.path("S3_manifest.json")
P_BIN = TASK.path("bin")
P_WORK = TASK.path("work")

# ----------------------------------------------------------------------------- frozen choices
N_JOBS = 28                                   # WSL shows 32 logical processors; four are left free
N_STEPS = 2 if SANDBOX else 30
N_EVENTS = 1500 if SANDBOX else 24000         # per job; a G step is N_JOBS * N_EVENTS events
N_SMOKE = 200 if SANDBOX else 500
SEED0 = 73720000 if SANDBOX else 20270000     # production seeds: SEED0 + 100 * step + job; smoke: SEED0 + 9000 + job
STEP_WALL_MAX = 420.0                         # seconds; the smoke step projects the wall time of a G step against it
# identity check: fixed seeds, the same in the author's run-through, with the sha256 of the output written
# beforehand (rows of the generator's text output; identical for base and v2)
IDENT = (
    ("low_1", "base_settings", 1500, 73712001, "c94542e44f3c9ed4d57355be75389c9531889a8ca6622b4de3e118d5af8366b9"),
    ("low_2", "base_settings", 1500, 73712002, "437081614c31ec4560acf021c978ebcb8772859aa67240dc1cee3c9a558f4f85"),
    ("high", "settings", 40, 73715010, "f152a38c23ea0c983957dc680740d00a72cf9bdfab3c4ded8e9a190bc288975f"),
)
BANNER_SEED = 73715011
COLS = ("m", "pt", "y", "pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2", "m_onium", "n_fsr_gamma",
        "e_fsr_gamma_sum", "weight")
HEADER = "source," + ",".join(COLS)
E_PT = (0.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 23.0, 26.0, 30.0, 35.0, 40.0, 50.0, 60.0, 80.0, 1.0e4)
E_Y = (0.0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1, 2.4, 10.0)
ONIA = (1, 2, 3, 6, 7, 8, 11, 12, 13, 16, 17, 18)
# Pythia's own table of the settings changed from their defaults (name, value as printed; None: any value).
# Apart from the Charmonium: and Bottomonium: lines of the settings file the table must hold these names and
# no others; so multiparton interactions, showers and hadronisation are at their defaults.
CHANGED = (("Beams:eCM", "8000.000"), ("PhaseSpace:pTHatMin", "8.00000"), ("PhaseSpace:bias2Selection", "on"),
           ("PhaseSpace:bias2SelectionPow", "5.00000"), ("PhaseSpace:bias2SelectionRef", "20.00000"),
           ("HadronLevel:QED", "on"), ("Onia:all(3S1)", "on"), ("Random:setSeed", "on"), ("Random:seed", None),
           ("Print:errors", "off"), ("StringZ:useOldAExtra", "on"))
TABLE_START = "Settings (changes only)"
TABLE_END = "End PYTHIA Flag + Mode + Parm + Word + FVec + MVec + PVec + WVec Settings"
ENERGY_LINE = "We collide p+ with p+ at a CM energy of 8.000e+03 GeV"
COMPILE = ("g++ -O2 -std=c++17 -o {out} {src} -I$HOME/hep/pythia8/include -L$HOME/hep/pythia8/lib -lpythia8 "
           "-Wl,-rpath,$HOME/hep/pythia8/lib")


# ----------------------------------------------------------------------------- WSL
def wsl_path(p):
    p = os.path.abspath(p)
    return "/mnt/" + p[0].lower() + p[2:].replace("\\", "/")


def wsl(cmd, timeout):
    """Run one bash command line in WSL; returns (exit code, stdout, stderr) as text."""
    r = subprocess.run(["wsl.exe", "-e", "bash", "-lc", cmd], capture_output=True, timeout=timeout)
    return r.returncode, r.stdout.decode("utf-8", "replace"), r.stderr.decode("utf-8", "replace").replace("\x00", "")


def run_jobs(binary, settings, out_dir, tag, n_events, seed, n_jobs, timeout):
    """Run n_jobs jobs side by side (run_jobs.sh); returns the parsed BATCH and TIME lines per seed."""
    cmd = "bash {} {} {} {} {} {} {} {}".format(wsl_path(P_SH), wsl_path(binary), wsl_path(settings), wsl_path(out_dir),
                                                tag, n_events, seed, n_jobs)
    t0 = time.time()
    code, out, err = wsl(cmd, timeout)
    if code != 0:
        raise RuntimeError("run_jobs.sh returned {}: {}".format(code, err[-400:]))
    bad = [ln for ln in out.splitlines() if not (ln.startswith("BATCH ") or ln.startswith("TIME "))]
    if bad:
        raise RuntimeError("the generator reported: {}".format(bad[:3]))
    jobs = {}
    for ln in out.splitlines():
        kv = dict(x.split("=", 1) for x in ln.split()[1:] if "=" in x)
        jobs.setdefault(int(kv["seed"]), {}).update({"batch_line": ln} if ln.startswith("BATCH ") else {})
        for k, v in kv.items():
            if k not in ("tag", "seed"):
                jobs[int(kv["seed"])][k] = float(v)
    want = [seed + j for j in range(n_jobs)]
    if sorted(jobs) != want or any("stored" not in jobs[s] or "wall" not in jobs[s] for s in want):
        raise RuntimeError("jobs missing: wanted seeds {} to {}, got {} complete".format(
            want[0], want[-1], sum(1 for s in jobs if "stored" in jobs[s] and "wall" in jobs[s])))
    return {"jobs": jobs, "wall_s": time.time() - t0}


# ----------------------------------------------------------------------------- reading the generator's output
def parse_csv(path):
    """Rows of one output file as {column: float64 array}; the header must be the expected one."""
    with open(path, "r", encoding="ascii") as f:
        head = f.readline().strip()
        if head != HEADER:
            raise ValueError("unexpected header in {}: {}".format(path, head))
        body = [ln.split(",")[1:] for ln in f if ln.strip()]
    if any(len(r) != len(COLS) for r in body):
        raise ValueError("a row of {} does not have {} fields".format(path, len(COLS) + 1))
    a = np.array(body, dtype=np.float64).reshape(len(body), len(COLS))
    return {c: a[:, i].copy() for i, c in enumerate(COLS)}


def rows_sha256(path):
    """sha256 of the bytes of an output file."""
    return T.sha256_file(path)


def check_rows(v):
    """Physical sanity of rows: the storage filter of the generator and the forced decay."""
    n = int(v["m"].size)
    ok = {"finite": bool(all(np.all(np.isfinite(v[c])) for c in COLS)),
          "muon_pt_above_2p5": bool(n == 0 or min(v["pt1"].min(), v["pt2"].min()) > 2.5),
          "muon_abs_eta_below_2p5": bool(n == 0 or max(np.abs(v["eta1"]).max(), np.abs(v["eta2"]).max()) < 2.5),
          "opposite_charge": bool(np.all(v["q1"] * v["q2"] == -1.0)),
          "mass_at_most_onium_mass": bool(np.all(v["m"] <= v["m_onium"] + 1.0e-5)),
          "onium_mass_near_3p0969": bool(n == 0 or (v["m_onium"].min() > 3.09 and v["m_onium"].max() < 3.105)),
          "weight_positive": bool(np.all(v["weight"] > 0.0))}
    return ok


def cells_of(v):
    if "grid" not in STACK:
        src = os.path.dirname(os.path.dirname(os.path.dirname(P_CELLS)))
        if src not in sys.path:
            sys.path.insert(0, src)
        from otus_fastsim.anchors import cells as grid
        STACK["grid"] = grid
    return np.asarray(STACK["grid"].assign(v["pt1"], v["eta1"], v["pt2"], v["eta2"])["cell"], dtype=np.int64)


STACK = {}


def shape_counts(v):
    """Rows by pair pT and |pair rapidity| (all rows, and rows inside the twelve onia cells)."""
    cell = cells_of(v)
    inc = np.isin(cell, ONIA)
    h = lambda m: np.histogram2d(v["pt"][m], np.abs(v["y"][m]), bins=[E_PT, E_Y])[0].astype(np.int64)
    return {"rows": int(v["m"].size), "rows_in_onia_cells": int(inc.sum()),
            "rows_per_onia_cell": {str(c): int((cell == c).sum()) for c in ONIA},
            "pt_absy_all": h(np.ones(inc.shape, dtype=bool)), "pt_absy_in_onia_cells": h(inc)}


# ----------------------------------------------------------------------------- S1
def compile_both():
    os.makedirs(P_BIN, exist_ok=True)
    res = {}
    for name, src in (("jpsi_gen_v2", P_CC), ("base", P_BASE_CC)):
        out = os.path.join(P_BIN, name)
        code, so, se = wsl(COMPILE.format(out=wsl_path(out), src=wsl_path(src)), 600)
        res[name] = {"exit_code": code, "exists": bool(os.path.isfile(out)), "stderr_tail": se[-300:]}
    return res


def identity_case(tag, settings, n_events, seed, want):
    """Base and v2 with the same seed and settings: the outputs are byte-identical and are the expected ones."""
    out = {}
    for name in ("base", "jpsi_gen_v2"):
        d = os.path.join(P_WORK, "identity_" + name)
        r = run_jobs(os.path.join(P_BIN, name), settings, d, tag, n_events, seed, 1, 1200)
        j = r["jobs"][seed]
        p = os.path.join(d, "{}_{}.csv".format(tag, seed))
        out[name] = {"sha256": rows_sha256(p), "rows": int(j["stored"]), "batch_line": j["batch_line"], "user_s": j["user"]}
    same = out["base"]["sha256"] == out["jpsi_gen_v2"]["sha256"] and out["base"]["batch_line"] == out["jpsi_gen_v2"]["batch_line"]
    out.update({"identical": bool(same), "expected_sha256": want, "as_expected": bool(out["jpsi_gen_v2"]["sha256"] == want),
                "rows_positive": bool(out["jpsi_gen_v2"]["rows"] > 0), "events": n_events, "seed": seed})
    out["pass"] = bool(same and out["as_expected"] and out["rows_positive"])
    return out


def banner_check():
    """What Pythia itself reports for the production settings: the energy and the list of changed settings."""
    d = os.path.join(P_WORK, "banner")
    os.makedirs(d, exist_ok=True)
    p_set = os.path.join(d, "settings_with_banner.txt")
    with open(P_SET, "r", encoding="ascii") as f:
        text = f.read()
    with open(p_set, "w", encoding="ascii", newline="\n") as f:
        f.write(text + "Print:quiet = off\n")
    cmd = "cd {} && {} 1 {} banner.csv banner 443 {} 1 > banner.log 2>&1; echo done".format(
        wsl_path(d), wsl_path(os.path.join(P_BIN, "jpsi_gen_v2")), BANNER_SEED, wsl_path(p_set))
    wsl(cmd, 300)
    with open(os.path.join(d, "banner.log"), "r", encoding="utf-8", errors="replace") as f:
        log = f.read()
    start, end = log.find(TABLE_START), log.find(TABLE_END)
    table = {}
    for m in re.finditer(r"^ \| (\S+)\s+\|\s+(\S+) \|", log[start:end] if 0 <= start < end else "", flags=re.M):
        if m.group(1) != "Name":
            table.setdefault(m.group(1), m.group(2))
    others = sorted(k for k in table if not (k.startswith("Charmonium:") or k.startswith("Bottomonium:")))
    out = {"energy_line": bool(ENERGY_LINE in log), "changes_table_found": bool(0 <= start < end),
           "changed": {k: table.get(k) for k, _ in CHANGED},
           "changed_as_expected": bool(all(k in table and (v is None or table[k] == v) for k, v in CHANGED)),
           "names_in_table_besides_the_onium_lines": others,
           "no_other_change": bool(others == sorted(k for k, _ in CHANGED)),
           "onium_lines_in_table": int(len(table) - len(others)),
           "no_rejected_line": bool("SETTINGS_LINE_REJECTED" not in log), "batch_line": bool("\nBATCH banner" in log)}
    out["pass"] = bool(out["energy_line"] and out["changes_table_found"] and out["changed_as_expected"]
                       and out["no_other_change"] and out["no_rejected_line"] and out["batch_line"])
    return out


def parser_check():
    """A hand-made output file of three rows."""
    d = os.path.join(P_WORK, "parser")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "hand.csv")
    rows = ["jpsi,3.096900,25.5,-0.25,15.0,0.1,1.0,1,10.5,-0.6,1.2,-1,3.096900,0,0.0,0.5",
            "jpsi,3.050000,9.0,1.5,5.0,1.4,-2.0,-1,4.0,1.6,-2.2,1,3.096950,1,0.046,2.25",
            "jpsi,3.096800,61.0,0.0,40.0,0.0,0.5,1,21.0,0.01,0.55,-1,3.096800,0,0.0,1.0e-05"]
    with open(p, "w", encoding="ascii", newline="\n") as f:
        f.write(HEADER + "\n" + "\n".join(rows) + "\n")
    v = parse_csv(p)
    sc = shape_counts(v)
    out = {"n": int(v["m"].size), "m": v["m"].tolist(), "q1": v["q1"].tolist(), "weight": v["weight"].tolist(),
           "cells": cells_of(v).tolist(), "rows_in_onia_cells": sc["rows_in_onia_cells"],
           "pt_bins": np.flatnonzero(sc["pt_absy_all"].sum(axis=1)).tolist(), "sanity": check_rows(v)}
    # mean pT 12.75, 4.5, 30.5 and mean |eta| 0.35, 1.5, 0.005: cells (ieta 0, ipt 2) = 2, outside (4.5 < 5 is
    # ipt 0, cell 10, not an onia cell), (ieta 0, ipt 3) = 3
    out["pass"] = bool(out["n"] == 3 and out["m"] == [3.0969, 3.05, 3.0968] and out["q1"] == [1.0, -1.0, 1.0]
                       and out["weight"] == [0.5, 2.25, 1.0e-05] and out["cells"] == [2, 10, 3]
                       and out["rows_in_onia_cells"] == 2 and out["pt_bins"] == [1, 8, 14] and all(out["sanity"].values()))
    return out


def run_s1():
    out = {"step": "S1", "sandbox": SANDBOX, "frozen": TASK.hashes(), "env": T.env_versions(("numpy",))}
    out.update(T.check_inputs(P_INPUTS))
    code, so, se = wsl("ls $HOME/hep/pythia8/lib/libpythia8.so && g++ --version | head -1 && nproc && ls -d {}".format(
        wsl_path(os.path.splitdrive(P_DATA)[0] + os.sep)), 120)
    out["wsl"] = {"exit_code": code, "stdout": so.strip().splitlines()}
    out["data_dir_absent"] = bool(not os.path.exists(P_DATA))
    crit = {"K1_inputs": bool(out["pass"]), "K2_wsl_and_data_dir": bool(code == 0 and out["data_dir_absent"])}
    out["compile"] = compile_both()
    crit["K3_compiled"] = bool(all(c["exit_code"] == 0 and c["exists"] for c in out["compile"].values()))
    out["identity"], out["banner"], out["parser"] = {}, None, None
    if crit["K1_inputs"] and crit["K3_compiled"]:
        sets = {"base_settings": P_BASE_SET, "settings": P_SET}
        for tag, which, n, seed, want in IDENT:
            out["identity"][tag] = identity_case(tag, sets[which], n, seed, want)
            print("identity", tag, out["identity"][tag]["pass"], out["identity"][tag]["jpsi_gen_v2"]["sha256"])
        out["banner"] = banner_check()
        out["parser"] = parser_check()
    crit["K4_identity_base_settings"] = bool(all(T.get(out["identity"], t, "pass") for t in ("low_1", "low_2")))
    crit["K5_identity_production_settings"] = bool(T.get(out["identity"], "high", "pass"))
    crit["K6_pythia_reports_the_settings"] = bool(T.get(out, "banner", "pass"))
    crit["K7_reader"] = bool(T.get(out, "parser", "pass"))
    out["criteria"] = crit
    out["all_pass"] = bool(all(crit.values()))
    T.write_json(P_S1, out)
    if not out["all_pass"]:
        raise RuntimeError("S1 criteria not all passed: {}".format(crit))
    return {"json": P_S1, "summary": "七条判据全过；两个版本的输出逐字节相同（{} 行、{} 行、{} 行）".format(
        *[out["identity"][t]["jpsi_gen_v2"]["rows"] for t in ("low_1", "low_2", "high")])}


# ----------------------------------------------------------------------------- smoke and production
def load_batch(folder, tag, jobs):
    """All rows of the jobs of one step, with the seed of each row; row counts are checked against BATCH."""
    parts, seeds = [], []
    for seed in sorted(jobs):
        v = parse_csv(os.path.join(folder, "{}_{}.csv".format(tag, seed)))
        if int(v["m"].size) != int(jobs[seed]["stored"]):
            raise RuntimeError("seed {}: {} rows read but the generator stored {}".format(seed, v["m"].size, jobs[seed]["stored"]))
        parts.append(v)
        seeds.append(np.full(v["m"].size, seed, dtype=np.int64))
    v = {c: np.concatenate([p[c] for p in parts]) for c in COLS}
    v["seed"] = np.concatenate(seeds)
    return v


def job_totals(jobs, n_events):
    keys = ("events", "has", "two_mu", "stored", "sumw", "sumw2", "sumw_stored", "sumw2_stored", "user", "wall")
    tot = {k: float(sum(j[k] for j in jobs.values())) for k in keys if k != "wall"}
    tot["wall_max"] = float(max(j["wall"] for j in jobs.values()))
    tot["events_as_asked"] = bool(all(int(j["events"]) == n_events for j in jobs.values()))
    tot["every_event_has_the_state"] = bool(all(int(j["has"]) == n_events for j in jobs.values()))
    tot["sigma_gen_mb"] = [float(j["sigmaGen"]) for _, j in sorted(jobs.items())]
    return tot


def run_smoke():
    TASK.freeze_check(P_S1)
    seed = SEED0 + 9000
    d = os.path.join(P_WORK, "smoke")
    r = run_jobs(os.path.join(P_BIN, "jpsi_gen_v2"), P_SET, d, "smoke", N_SMOKE, seed, N_JOBS, 900)
    v = load_batch(d, "smoke", r["jobs"])
    tot = job_totals(r["jobs"], N_SMOKE)
    per_event = tot["wall_max"] / N_SMOKE
    out = {"step": "smoke", "sandbox": SANDBOX, "jobs": N_JOBS, "events_per_job": N_SMOKE, "first_seed": seed, "totals": tot,
           "sanity": check_rows(v), "shape": shape_counts(v), "wall_s": r["wall_s"],
           "projected_wall_of_a_G_step_s": per_event * N_EVENTS, "limit_s": STEP_WALL_MAX}
    crit = {"jobs_complete": bool(tot["events_as_asked"] and tot["every_event_has_the_state"]),
            "rows_sane": bool(all(out["sanity"].values()) and out["shape"]["rows_in_onia_cells"] > 0),
            "a_G_step_fits": bool(out["projected_wall_of_a_G_step_s"] <= STEP_WALL_MAX)}
    out["criteria"], out["all_pass"] = crit, bool(all(crit.values()))
    T.write_json(P_S2, out)
    if not out["all_pass"]:
        raise RuntimeError("smoke criteria not all passed: {}".format(crit))
    return {"json": P_S2, "summary": "{} 个作业各 {} 个事例：存下 {} 行，十二个格里 {} 行；一个 G 步骤预计 {:.0f} 秒".format(
        N_JOBS, N_SMOKE, out["shape"]["rows"], out["shape"]["rows_in_onia_cells"], out["projected_wall_of_a_G_step_s"])}


def g_name(k):
    return "G_{:02d}".format(k)


def run_g(k):
    TASK.freeze_check(P_S1)
    if not T.get(T.load_json(P_S2), "all_pass"):
        raise RuntimeError("the smoke step did not pass")
    name, p_json = g_name(k), TASK.path(g_name(k) + ".json")
    if k > 1 and not os.path.exists(TASK.path(g_name(k - 1) + ".json")):
        raise RuntimeError("{} has not been done".format(g_name(k - 1)))
    d, p_part = os.path.join(P_DATA, "csv", name), os.path.join(P_DATA, "part_{:02d}.npz".format(k))
    if os.path.exists(p_json) or os.path.exists(d) or os.path.exists(p_part):
        raise RuntimeError("{} has output already: it is not run twice".format(name))
    seed = SEED0 + 100 * k
    r = run_jobs(os.path.join(P_BIN, "jpsi_gen_v2"), P_SET, d, name, N_EVENTS, seed, N_JOBS, 1500)
    v = load_batch(d, name, r["jobs"])
    tot = job_totals(r["jobs"], N_EVENTS)
    sanity = check_rows(v)
    if not (tot["events_as_asked"] and tot["every_event_has_the_state"] and all(sanity.values())):
        raise RuntimeError("{}: jobs or rows not as required: {} {}".format(name, tot, sanity))
    np.savez_compressed(p_part, **v)
    out = {"step": name, "sandbox": SANDBOX, "jobs": N_JOBS, "events_per_job": N_EVENTS, "first_seed": seed,
           "seeds": sorted(r["jobs"]), "totals": tot, "sanity": sanity, "shape": shape_counts(v), "wall_s": r["wall_s"],
           "part": {"path": p_part, "sha256": T.sha256_file(p_part), "bytes": int(os.path.getsize(p_part))},
           "stored_per_seed": {str(s): int(j["stored"]) for s, j in sorted(r["jobs"].items())}}
    T.write_json(p_json, out)
    return {"json": p_json, "summary": "{}：{} 个事例，存下 {} 行，十二个格里 {} 行，用时 {:.0f} 秒".format(
        name, int(tot["events"]), out["shape"]["rows"], out["shape"]["rows_in_onia_cells"], r["wall_s"])}


# ----------------------------------------------------------------------------- merge and closing block
def run_merge():
    TASK.freeze_check(P_S1)
    steps = [T.load_json(TASK.path(g_name(k) + ".json")) for k in range(1, N_STEPS + 1)]
    seeds = [s for j in steps for s in j["seeds"]]
    tot = {k: float(sum(j["totals"][k] for j in steps)) for k in
           ("events", "has", "two_mu", "stored", "sumw", "sumw2", "sumw_stored", "sumw2_stored", "user")}
    parts, n_rows, first = [], 0, []
    grid_all = np.zeros((len(E_PT) - 1, len(E_Y) - 1), dtype=np.int64)
    grid_in = grid_all.copy()
    wmin, wmax, n_gamma = np.inf, 0.0, 0
    for j in steps:
        p = j["part"]["path"]
        same = bool(T.sha256_file(p) == j["part"]["sha256"])
        with np.load(p) as z:
            n = int(z["m"].size)
            first.append(np.stack([z["pt1"], z["eta1"], z["phi1"], z["pt2"]], axis=1))
            wmin, wmax = min(wmin, float(z["weight"].min())), max(wmax, float(z["weight"].max()))
            n_gamma += int((z["n_fsr_gamma"] > 0).sum())
        parts.append({"step": j["step"], "path": p, "sha256": j["part"]["sha256"], "bytes": j["part"]["bytes"], "rows": n,
                      "sha256_unchanged": same, "rows_as_recorded": bool(n == j["shape"]["rows"])})
        n_rows += n
        grid_all += np.array(j["shape"]["pt_absy_all"], dtype=np.int64)
        grid_in += np.array(j["shape"]["pt_absy_in_onia_cells"], dtype=np.int64)
    allrows = np.concatenate(first)
    n_unique = int(np.unique(allrows, axis=0).shape[0])
    sigma = np.array([s for j in steps for s in j["totals"]["sigma_gen_mb"]])
    out = {"step": "merge", "sandbox": SANDBOX, "generator": {"source": "jpsi_gen_v2.cc", "sha256": TASK.hashes()["jpsi_gen_v2.cc"],
           "base": "scripts/otus_fastsim/code/t4c_onia_bias_gen.cc", "settings": os.path.basename(P_SET),
           "settings_sha256": TASK.hashes()[os.path.basename(P_SET)], "pythia": "8.318 (WSL, ~/hep/pythia8)", "state": 443, "qed": 1},
           "data_dir": P_DATA, "columns": list(COLS) + ["seed"], "n_steps": len(steps), "jobs_per_step": N_JOBS,
           "events_per_job": N_EVENTS, "seeds": [min(seeds), max(seeds)], "n_seeds": len(seeds), "totals": tot,
           "rows": n_rows, "rows_in_onia_cells": int(sum(j["shape"]["rows_in_onia_cells"] for j in steps)),
           "rows_per_onia_cell": {str(c): int(sum(j["shape"]["rows_per_onia_cell"][str(c)] for j in steps)) for c in ONIA},
           "edges_pair_pt": list(E_PT), "edges_abs_pair_rapidity": list(E_Y), "pt_absy_all": grid_all,
           "pt_absy_in_onia_cells": grid_in, "weight_min": wmin, "weight_max": wmax,
           "share_of_rows_with_a_photon": n_gamma / max(n_rows, 1),
           "sigma_gen_mb": {"mean": float(sigma.mean()), "sd_over_jobs": float(sigma.std(ddof=1)), "n": int(sigma.size)},
           "cpu_hours": tot["user"] / 3600.0, "wall_s_sum_of_steps": float(sum(j["wall_s"] for j in steps)), "parts": parts}
    crit = {"all_steps_present": bool(len(steps) == N_STEPS), "seeds_distinct": bool(len(set(seeds)) == len(seeds) == N_STEPS * N_JOBS),
            "parts_unchanged": bool(all(p["sha256_unchanged"] and p["rows_as_recorded"] for p in parts)),
            "rows_add_up": bool(n_rows == int(tot["stored"])), "no_repeated_row": bool(n_unique == n_rows)}
    out["criteria"], out["all_pass"] = crit, bool(all(crit.values()))
    T.write_json(P_S3, out)
    if not out["all_pass"]:
        raise RuntimeError("merge criteria not all passed: {}".format(crit))
    return {"json": P_S3, "summary": "{} 个事例，存下 {} 行，十二个格里 {} 行，{:.1f} 个 CPU 小时；五条核对全过".format(
        int(tot["events"]), n_rows, out["rows_in_onia_cells"], out["cpu_hours"])}


def run_s5():
    s1 = T.load_json(P_S1) if os.path.exists(P_S1) else None
    s2 = T.load_json(P_S2) if os.path.exists(P_S2) else None
    s3 = T.load_json(P_S3) if os.path.exists(P_S3) else None
    done = [g_name(k) for k in range(1, N_STEPS + 1) if os.path.exists(TASK.path(g_name(k) + ".json"))]
    lines = ["JPG1：S1 判据 {}".format(T.get(s1, "criteria")),
             "冒烟：{}；一个 G 步骤预计 {} 秒".format(T.get(s2, "criteria"), T.cell(s2 is not None, T.get(s2, "projected_wall_of_a_G_step_s"), "{:.0f}")),
             "G 步骤完成 {} / {}：{}".format(len(done), N_STEPS, " ".join(done) if done else "-")]
    if s3 is not None:
        t = s3["totals"]
        lines.append("合并：{}".format(s3["criteria"]))
        lines.append("事例 {}；恰好两个 μ {}；存下 {} 行；十二个格里 {} 行；种子 {} 到 {}（{} 个）".format(
            int(t["events"]), int(t["two_mu"]), s3["rows"], s3["rows_in_onia_cells"], s3["seeds"][0], s3["seeds"][1], s3["n_seeds"]))
        lines.append("十二个格各自的行数：" + " ".join("{}:{}".format(c, s3["rows_per_onia_cell"][str(c)]) for c in ONIA))
        pt = np.array(s3["pt_absy_in_onia_cells"]).sum(axis=1)
        lines.append("十二个格里按 J/ψ 横动量的行数（下边界:行数）：" + " ".join(
            "{:g}:{}".format(E_PT[i], int(pt[i])) for i in range(len(pt)) if pt[i] > 0))
        lines.append("权重 {:.3g} 到 {:.3g}；带光子的行占 {:.3f}；CPU {:.1f} 小时；各步墙钟合计 {:.0f} 秒".format(
            s3["weight_min"], s3["weight_max"], s3["share_of_rows_with_a_photon"], s3["cpu_hours"], s3["wall_s_sum_of_steps"]))
        lines.append("数据目录 {}；{} 个分片；S3_manifest.json sha256 {}".format(s3["data_dir"], len(s3["parts"]), T.sha256_file(P_S3)))
    else:
        lines.append("合并：没有做")
    lines.append("修正次数 {}".format(TASK.fixes()["n"]))
    lines.append("OUT 下文件：{}".format(", ".join(TASK.out_files())))
    print(TASK.write_block(lines))
    return {"json": P_S1 if s1 is not None else None, "summary": "收尾块写出，共 {} 行".format(len(lines))}


EXPECT = {
    "S1": "输入的 sha256 相符；两个版本的生成器编译成功；同种子同设置下输出逐字节相同，且等于事先写定的 sha256（三个算例）；"
          "Pythia 报告 8 TeV，改动的设置恰好是预期的那些；手造的三行读对",
    "smoke": "28 个作业都跑完；行通过合理性检查；一个 G 步骤预计不超过 420 秒",
    "merge": "S3_manifest.json 写出：各步齐全、种子互不相同、分片没有变、行数对得上、没有重复的行",
    "S5": "JPG1_CLOSING_BLOCK.txt 写出",
}
STEPS = {"S1": run_s1, "smoke": run_smoke, "merge": run_merge, "S5": run_s5}
for _k in range(1, N_STEPS + 1):
    STEPS[g_name(_k)] = (lambda k=_k: run_g(k))
    EXPECT[g_name(_k)] = "28 个作业各 {} 个事例跑完，行通过合理性检查，存成一个分片".format(N_EVENTS)

if __name__ == "__main__":
    sys.exit(T.run_steps(TASK, STEPS, EXPECT))
