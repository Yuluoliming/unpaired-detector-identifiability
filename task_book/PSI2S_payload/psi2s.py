# -*- coding: utf-8 -*-
"""Task PSI2S, payload: checks and manifest for the psi(2S) model sample from the particle gun.

usage (from the project root, project interpreter):
  python -B task_book/PSI2S_payload/psi2s.py inputs | known_answer | smoke | manifest

Criteria, written before any formal output existed (2026-11-29, 08:10).  K1, K2 and S stop the task when they fail.
 K1  seed 73760002, 20,000 events, pT^-4 from 9 GeV, muons pT > 3.5 and |eta| < 2.4: 7,153 pairs stored and
     4,403 photons -- the counts of the probe probes/2026-11-29_psi2s_gun with the same source and settings.
 K2  the mass scale: the mean of the inserted onium's mass (column m_onium) is 3.68611 +- 0.02 MeV, and the
     median of the reconstructed dimuon mass is within 1.0 MeV of 3.68605 GeV (the probe's value; the pole is
     PDG 3.68610 and the 0.3 MeV width is what mSel samples).
 S   smoke, one job of 100,000 events for each part: failed = 0, two_mu = 100,000 for both, file size = 64 bytes
     x stored.  It also records the shares that F5 and F6 use.
 F1  formal: 50 + 200 jobs, each with events = 1,000,000, failed = 0, two_mu = 1,000,000.
 F2  each file's size is 64 bytes x its stored count.
 F3  the seeds are 74700001-50 and 74710001-200, and no two files have the same sha256.
 F4  the stored share of every job is within 5 binomial standard deviations of its part's pooled share.
 F5  pairs of the main part in the twelve onia cells, mass window [3.5661, 3.8061), softer muon >= 8 and harder
     muon >= 13 GeV: at least 0.9 x (the smoke's share x 200,000,000).
 F6  the share of stored rows with a photon is within 0.01 of the smoke's, for each part.
"""
import glob
import hashlib
import json
import os
import re
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
STUDY = os.path.join(ROOT, "studies", "PSI2S")
DATA = "D:/otus_program_data/PSI2S"
sys.path.insert(0, os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src"))
from otus_fastsim.anchors import cells as G  # noqa: E402

COLS = ("m", "pt", "y", "pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2", "m_onium",
        "n_fsr_gamma", "e_fsr_gamma_sum", "pt_onium", "y_onium")
PAYLOAD = ("psi2s_gun.cc", "run_psi2s.sh", "psi2s.py")
BORROWED = ("src/otus_fastsim/anchors/cells.py",)
PARTS = (("lo", 74700000, 50, 9.0), ("hi", 74710000, 200, 20.0))
WIN = (3.5661, 3.8061)
M_PDG = 3.68610
ONIA = tuple(sorted(G.cell_index(a, b) for a, b in G.cells_for("onia")))
STEPS = (8.0, 13.0)


def sha(path, normalise=False):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        if normalise:
            h.update(f.read().replace(b"\r\n", b"\n"))
        else:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
    return h.hexdigest()


def dump(name, obj):
    with open(os.path.join(STUDY, name), "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def batch(path):
    for line in open(path, encoding="utf-8", errors="replace"):
        if line.startswith("BATCH"):
            d = dict(re.findall(r"(\w+)=([^\s]+)", line))
            return {k: (int(v) if re.fullmatch(r"[-+]?\d+", v) else float(v)) for k, v in d.items()
                    if re.fullmatch(r"[-+0-9.eE]+", v)}
    return None


def read_bin(path):
    a = np.fromfile(path, dtype=np.float32).reshape(-1, 16).astype(np.float64)
    return {c: a[:, i] for i, c in enumerate(COLS)}


def masks(v):
    g = G.assign(v["pt1"], v["eta1"], v["pt2"], v["eta2"])
    inonia = np.isin(g["cell"], ONIA)
    win = (v["m"] >= WIN[0]) & (v["m"] < WIN[1])
    mu_lo = np.minimum(v["pt1"], v["pt2"])
    mu_hi = np.maximum(v["pt1"], v["pt2"])
    steps = (mu_lo >= STEPS[0]) & (mu_hi >= STEPS[1])
    return inonia, win, steps


def counts(path):
    """Rows of one file: in the twelve cells and the mass window; of those above the steps; with a photon."""
    v = read_bin(path)
    inonia, win, steps = masks(v)
    return {"rows": int(v["m"].size), "in_cells_and_window": int((inonia & win).sum()),
            "of_those_above_the_steps": int((inonia & win & steps).sum()),
            "with_a_photon": int((v["n_fsr_gamma"] > 0).sum())}


def step_inputs():
    os.makedirs(STUDY, exist_ok=True)
    out = {"payload": {n: sha(os.path.join(HERE, n), normalise=True) for n in PAYLOAD},
           "borrowed": {n: sha(os.path.join(ROOT, n), normalise=True) for n in BORROWED},
           "probe_note": "probes/2026-11-29_psi2s_gun/NOTE.md",
           "note": "sha256 of text files with CRLF replaced by LF"}
    dump("inputs_sha256.json", out)
    print(json.dumps(out, indent=1))


def step_known_answer():
    b1 = batch(os.path.join(STUDY, "logs", "k1_73760002.log"))
    v = read_bin(os.path.join(STUDY, "work", "k1_73760002.bin"))
    m_on = v["m_onium"]
    med = float(np.median(v["m"]))
    out = {
        "K1": {"stored": b1["stored"], "photons": b1["ngamma_tot"], "expected": [7153, 4403],
               "pass": bool(b1["stored"] == 7153 and b1["ngamma_tot"] == 4403)},
        "K2": {"m_onium_mean": float(m_on.mean()), "line_MeV_0.02": bool(abs(m_on.mean() - M_PDG) < 2e-5),
               "median_reconstructed": med, "probe_median": 3.68605,
               "line_MeV_1.0": bool(abs(med - 3.68605) < 1.0e-3),
               "pass": bool(abs(m_on.mean() - M_PDG) < 2e-5 and abs(med - 3.68605) < 1.0e-3)},
        "batch": b1,
    }
    out["all_pass"] = bool(out["K1"]["pass"] and out["K2"]["pass"])
    dump("S0_known_answer.json", out)
    print(json.dumps(out, indent=1))


def step_smoke():
    out = {"parts": {}}
    for tag in ("smoke_lo", "smoke_hi"):
        logs = sorted(glob.glob(os.path.join(STUDY, "logs", tag + "_*.log")))
        b = batch(logs[0])
        c = counts(logs[0].replace(os.path.join(STUDY, "logs"), os.path.join(STUDY, "work")).replace(".log", ".bin"))
        size = os.path.getsize(os.path.join(STUDY, "work", os.path.basename(logs[0]).replace(".log", ".bin")))
        out["parts"][tag] = {
            "batch": b, "counts": c,
            "size_ok": bool(size == 64 * c["rows"]),
            "two_mu_ok": bool(b["two_mu"] == b["events"]), "failed_ok": bool(b["failed"] == 0),
            "share_cells_window": c["in_cells_and_window"] / b["events"],
            "share_above_steps_of_cells_window": c["of_those_above_the_steps"] / max(c["in_cells_and_window"], 1),
            "share_with_a_photon": c["with_a_photon"] / c["rows"],
        }
        p = out["parts"][tag]
        p["pass"] = bool(p["size_ok"] and p["two_mu_ok"] and p["failed_ok"])
    out["all_pass"] = all(p["pass"] for p in out["parts"].values())
    dump("S1_smoke.json", out)
    print(json.dumps(out, indent=1))


def step_manifest():
    out = {"task": "PSI2S: psi(2S) model sample from the particle gun (2026-11-29)",
           "generator": {"program": "PYTHIA 8.318, ProcessLevel:all = off, a psi(2S) inserted and decayed to mu+ mu- with HadronLevel:QED = on",
                         "pt_spectrum_of_the_inserted_psi2s": "pT^-4 from ptMin to 150 GeV",
                         "rapidity": "uniform in |y| < 2.7",
                         "muon_selection": "pT > 3.5 GeV, |eta| < 2.4, after radiation"},
           "columns": COLS, "record": "16 float32 per pair", "parts": {}, "criteria": {}}
    smoke = json.load(open(os.path.join(STUDY, "S1_smoke.json"), encoding="utf-8"))
    f5_needed = 0.9 * smoke["parts"]["smoke_hi"]["share_above_steps_of_cells_window"] * smoke["parts"]["smoke_hi"]["counts"]["in_cells_and_window"] / 1e5 * 2e8
    for tag, first, jobs, ptmin in PARTS:
        files, tot = [], {"events": 0, "stored": 0, "in_cells_and_window": 0, "of_those_above_the_steps": 0,
                          "with_a_photon": 0, "bytes": 0}
        for i in range(1, jobs + 1):
            seed = first + i
            path = os.path.join(DATA, "%s_%d.bin" % (tag, seed))
            b = batch(os.path.join(STUDY, "logs", "%s_%d.log" % (tag, seed)))
            c = counts(path)
            f = {"seed": seed, "path": path, "bytes": os.path.getsize(path), "sha256": sha(path), "batch": b, "counts": c}
            files.append(f)
            for k in ("events", "stored"):
                tot[k] += b[k]
            for k in ("in_cells_and_window", "of_those_above_the_steps", "with_a_photon", "bytes"):
                tot[k] += c[k] if k != "bytes" else f["bytes"]
        tot["stored_share"] = tot["stored"] / tot["events"]
        tot["share_with_a_photon"] = tot["with_a_photon"] / tot["stored"]
        out["parts"][tag] = {"pt_min_GeV": ptmin, "jobs": jobs, "events_per_job": 1_000_000,
                             "seeds": [first + 1, first + jobs], "totals": tot, "files": files}
    crit = {}
    crit["F1"] = {"events_per_job_ok": all(f["batch"]["events"] == 1_000_000 for p in out["parts"].values() for f in p["files"]),
                  "failed_zero": all(f["batch"]["failed"] == 0 for p in out["parts"].values() for f in p["files"]),
                  "two_mu_full": all(f["batch"]["two_mu"] == f["batch"]["events"] for p in out["parts"].values() for f in p["files"]),
                  "jobs": sum(len(p["files"]) for p in out["parts"].values())}
    crit["F1"]["pass"] = bool(crit["F1"]["events_per_job_ok"] and crit["F1"]["failed_zero"] and crit["F1"]["two_mu_full"] and crit["F1"]["jobs"] == 250)
    bad = [(f["seed"], f["bytes"], 64 * f["counts"]["rows"]) for p in out["parts"].values() for f in p["files"] if f["bytes"] != 64 * f["counts"]["rows"]]
    crit["F2"] = {"mismatches": bad, "pass": bool(not bad)}
    shas = [f["sha256"] for p in out["parts"].values() for f in p["files"]]
    crit["F3"] = {"n_files": len(shas), "n_distinct": len(set(shas)), "pass": bool(len(shas) == len(set(shas)))}
    worst = []
    for tag, p in out["parts"].items():
        pbar = p["totals"]["stored_share"]
        n = p["events_per_job"]
        sd = (pbar * (1 - pbar) / n) ** 0.5
        for f in p["files"]:
            z = (f["batch"]["stored"] / f["batch"]["events"] - pbar) / sd
            worst.append((tag, f["seed"], z))
    crit["F4"] = {"max_abs_z": max(abs(z) for _, _, z in worst), "worst": max(worst, key=lambda w: abs(w[2])),
                  "pass": bool(max(abs(z) for _, _, z in worst) < 5.0)}
    f5 = out["parts"]["hi"]["totals"]["of_those_above_the_steps"]
    crit["F5"] = {"count": f5, "needed": f5_needed, "pass": bool(f5 >= f5_needed)}
    f6 = {}
    for tag, key in (("lo", "smoke_lo"), ("hi", "smoke_hi")):
        a = out["parts"][tag]["totals"]["share_with_a_photon"]
        b = smoke["parts"][key]["share_with_a_photon"]
        f6[tag] = {"formal": a, "smoke": b, "diff": a - b, "pass": bool(abs(a - b) < 0.01)}
    crit["F6"] = f6
    crit["F6"]["pass"] = bool(f6["lo"]["pass"] and f6["hi"]["pass"])
    out["criteria"] = crit
    out["F5_needed"] = f5_needed
    out["all_pass"] = bool(crit["F1"]["pass"] and crit["F2"]["pass"] and crit["F3"]["pass"] and crit["F4"]["pass"]
                           and crit["F5"]["pass"] and crit["F6"]["pass"])
    dump("S3_manifest.json", out)
    print(json.dumps({k: (v if k != "parts" else {t: {kk: vv for kk, vv in p.items() if kk != "files"} for t, p in v.items()}) for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    step = sys.argv[1]
    {"inputs": step_inputs, "known_answer": step_known_answer, "smoke": step_smoke, "manifest": step_manifest}[step]()
