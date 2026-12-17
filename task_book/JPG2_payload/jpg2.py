# -*- coding: utf-8 -*-
"""Task JPG2, payload: checks and manifest for the J/psi model sample from the particle gun.

usage (from the project root, project interpreter):
  python -B task_book/JPG2_payload/jpg2.py inputs | known_answer | smoke | manifest

Criteria, written before any formal output existed (2026-11-28, 02:30).  K1, K2 and S stop the task when they fail.
 K1  seed 73760001, 20,000 events, pT from 6 GeV uniform in log pT, muons pT > 2.5 and |eta| < 2.5: 13,625 pairs
     stored and 7,915 photons, the counts of jpsi_gun.cc and jpsi_gun_v2.cc in the probes of 2026-11-27.
 K2  against the first batch (studies/JPG1M-r, the full PYTHIA simulation; decision of 2026-11-27 and 28: it is
     the gun's known answer): 8 x 1,000,000 gun events over the same range, weighted to the first batch's rows in
     (pair pT before radiation as estimated from the photons, |y|, decay angle); the mean mass in the window
     [2.95, 3.25) GeV, gun minus first batch, is within 3 of its errors.  (Probe: +0.004 +- 0.012 MeV.)
 S   smoke (one job of 100,000 events for each part): failed = 0, every event has two muons, file size = 64 bytes
     x stored.  It also records the shares that F5 and F6 use.
 F1  formal: 50 + 200 jobs, each with events = 1,000,000, failed = 0, two_mu = 1,000,000.
 F2  each file's size is 64 bytes x its stored count.
 F3  the seeds are 74200001-50 and 74210001-200, and no two files have the same sha256.
 F4  the stored share of every job is within 5 binomial standard deviations of its part's pooled share.
 F5  pairs of the second part in the twelve cells, mass window, softer muon >= 8 and harder muon >= 13 GeV: at
     least 0.9 x (the smoke's share x 200,000,000).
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
STUDY = os.path.join(ROOT, "studies", "JPG2")
DATA = "D:/otus_program_data/JPG2"
sys.path.insert(0, os.path.join(ROOT, "probes", "2026-11-27_jpsi_gun"))
import compare_gun as C  # noqa: E402   (selection, the first batch's reader; itself uses probes/2026-11-27_jpsi_weighting)

P1, P2 = C.P1, C.P2
COLS = ("m", "pt", "y", "pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2", "m_onium", "n_fsr_gamma", "e_fsr_gamma_sum", "pt_onium", "y_onium")
PAYLOAD = ("jpsi_gun_v2.cc", "run_jpg2.sh", "jpg2.py")
BORROWED = ("probes/2026-11-27_jpsi_gun/compare_gun.py", "probes/2026-11-27_jpsi_weighting/weight_probe2.py", "probes/2026-11-27_jpsi_weighting/weight_probe.py")
PARTS = (("lo", 74200000, 50, 9.0), ("hi", 74210000, 200, 20.0))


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
            return {k: (int(v) if re.fullmatch(r"[-+]?\d+", v) else float(v)) for k, v in d.items() if re.fullmatch(r"[-+0-9.eE]+", v)}
    return None


def read_bin(path):
    a = np.fromfile(path, dtype=np.float32).reshape(-1, 16).astype(np.float64)
    return {c: a[:, i] for i, c in enumerate(COLS)}


def counts(path):
    """Rows of one file: in the twelve cells and the mass window; of those above the steps; with a photon."""
    v = read_bin(path)
    d = P1.derived(v)
    sel = np.isin(d["cell"], P1.ONIA) & (v["m"] >= 2.95) & (v["m"] < 3.25)
    return {"rows": int(v["m"].size), "in_cells_and_window": int(sel.sum()),
            "of_those_above_the_steps": int((sel & (d["mu_lo"] >= 8.0) & (d["mu_hi"] >= 13.0)).sum()), "with_a_photon": int((v["n_fsr_gamma"] > 0).sum())}


def step_inputs():
    os.makedirs(STUDY, exist_ok=True)
    out = {"payload": {n: sha(os.path.join(HERE, n), normalise=True) for n in PAYLOAD},
           "borrowed_from_the_probes": {n: sha(os.path.join(ROOT, n), normalise=True) for n in BORROWED},
           "first_batch_manifest": {"studies/JPG1M-r/S3_manifest.json": sha(os.path.join(ROOT, "studies", "JPG1M-r", "S3_manifest.json"))},
           "note": "sha256 of text files with CRLF replaced by LF; the manifest as it is on disk"}
    dump("inputs_sha256.json", out)
    print(json.dumps(out, indent=1))


def step_known_answer():
    b1 = batch(os.path.join(STUDY, "logs", "k1_73760001.log"))
    res = {"K1": {"stored": b1["stored"], "photons": b1["ngamma_tot"], "expected": [13625, 7915], "pass": bool(b1["stored"] == 13625 and b1["ngamma_tot"] == 7915)}}
    # K2
    full = C.load_full()
    parts = []
    for p in sorted(glob.glob(os.path.join(STUDY, "work", "k2_741800*.bin"))):
        v = read_bin(p)
        parts.append(C.select({k: v[k] for k in ("m", "pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2", "m_onium", "n_fsr_gamma", "e_fsr_gamma_sum")}))
    gun = {k: np.concatenate([d[k] for d in parts]) for k in parts[0]}
    for d in (full, gun):
        e_pair = np.sqrt(d["mass"] ** 2 + d["pt"] ** 2) * np.cosh(d["absy"])
        d["pt_before"] = d["pt"] * (1.0 + d["e_gamma"] / e_pair)
    s1 = P2.SCHEMES["S1_pt_absy_cos"]
    scheme = [("pt_before", s1[0][1]), s1[1], s1[2]]
    idx_f, nb = P2.index_nd(full, scheme)
    idx_g, _ = P2.index_nd(gun, scheme)
    tgt = np.bincount(idx_f, minlength=nb).astype(np.float64)
    rows = np.bincount(idx_g, minlength=nb).astype(np.float64)
    w = np.divide(tgt, rows, out=np.zeros(nb), where=rows > 0)[idx_g]
    win_f = (full["mass"] >= 2.95) & (full["mass"] < 3.25)
    win_g = (gun["mass"] >= 2.95) & (gun["mass"] < 3.25)
    mf = C.moment(1000.0 * full["mass"][win_f], np.ones(int(win_f.sum())))
    mg = C.moment(1000.0 * gun["mass"][win_g], w[win_g])
    diff, err = mg[0] - mf[0], float(np.hypot(mg[1], mf[1]))
    res["K2"] = {"first_batch_rows": int(full["mass"].size), "gun_rows": int(gun["mass"].size), "share_of_the_first_batch_in_bins_without_gun_rows": float(tgt[rows == 0].sum() / tgt.sum()),
                 "mean_mass_in_the_window_MeV": {"first_batch": float(mf[0]), "gun": float(mg[0])}, "gun_minus_first_batch_MeV": float(diff), "error_MeV": err,
                 "in_errors": float(diff / err), "pass": bool(abs(diff) < 3 * err)}
    res["pass"] = bool(res["K1"]["pass"] and res["K2"]["pass"])
    dump("S0_known_answer.json", res)
    print(json.dumps(res, indent=1))


def step_smoke():
    res = {"jobs": {}, "pass": True}
    for tag, seed in (("smoke_lo", 74190001), ("smoke_hi", 74190101)):
        bt = batch(os.path.join(STUDY, "logs", "%s_%d.log" % (tag, seed)))
        path = os.path.join(STUDY, "work", "%s_%d.bin" % (tag, seed))
        c = counts(path)
        ok = bool(bt and bt["failed"] == 0 and bt["two_mu"] == bt["events"] and os.path.getsize(path) == 64 * bt["stored"] and c["rows"] == bt["stored"])
        res["jobs"][tag] = {"batch": bt, "counts": c, "stored_share": bt["stored"] / bt["events"], "share_above_the_steps_per_event": c["of_those_above_the_steps"] / bt["events"],
                            "share_of_stored_rows_with_a_photon": c["with_a_photon"] / c["rows"], "pass": ok}
        res["pass"] = res["pass"] and ok
    dump("S1_smoke.json", res)
    print(json.dumps(res, indent=1))


def step_manifest():
    smoke = json.load(open(os.path.join(STUDY, "S1_smoke.json"), encoding="utf-8"))["jobs"]
    man = {"task": "JPG2", "generator": {"program": "PYTHIA 8.318, ProcessLevel:all = off, a J/psi inserted and decayed to mu+ mu- with HadronLevel:QED = on",
                                         "pt_spectrum_of_the_inserted_jpsi": "pT^-4 from ptMin to 150 GeV", "rapidity": "uniform in |y| < 2.7",
                                         "muon_selection": "pT > 3.5 GeV, |eta| < 2.4, after radiation"},
           "columns": list(COLS), "record": "16 float32 per pair", "parts": {}, "criteria": {}}
    all_sha, crit = [], {"F1": True, "F2": True, "F3": True, "F4": True, "F6": True}
    for tag, seed0, njob, ptmin in PARTS:
        rows, tot = [], {"events": 0, "stored": 0, "in_cells_and_window": 0, "of_those_above_the_steps": 0, "with_a_photon": 0, "bytes": 0}
        for k in range(1, njob + 1):
            seed = seed0 + k
            path = "%s/%s_%d.bin" % (DATA, tag, seed)
            bt = batch(os.path.join(STUDY, "logs", "%s_%d.log" % (tag, seed)))
            size = os.path.getsize(path)
            c = counts(path)
            rows.append({"seed": seed, "path": path.replace("/", "\\"), "bytes": size, "sha256": sha(path), "batch": bt, "counts": c})
            crit["F1"] &= bool(bt["events"] == 1000000 and bt["failed"] == 0 and bt["two_mu"] == 1000000 and bt["seed"] == seed)
            crit["F2"] &= bool(size == 64 * bt["stored"] and c["rows"] == bt["stored"])
            all_sha.append(rows[-1]["sha256"])
            tot["events"] += bt["events"]
            tot["stored"] += bt["stored"]
            tot["bytes"] += size
            for key in ("in_cells_and_window", "of_those_above_the_steps", "with_a_photon"):
                tot[key] += c[key]
        pooled = tot["stored"] / tot["events"]
        sd = np.sqrt(pooled * (1 - pooled) / 1.0e6)
        crit["F4"] &= bool(all(abs(r["batch"]["stored"] / 1.0e6 - pooled) < 5 * sd for r in rows))
        ph = tot["with_a_photon"] / tot["stored"]
        crit["F6"] &= bool(abs(ph - smoke["smoke_" + tag]["share_of_stored_rows_with_a_photon"]) < 0.01)
        man["parts"][tag] = {"pt_min_GeV": ptmin, "jobs": njob, "events_per_job": 1000000, "seeds": [seed0 + 1, seed0 + njob], "totals": dict(tot, stored_share=pooled, share_with_a_photon=ph), "files": rows}
    crit["F3"] = bool(len(set(all_sha)) == len(all_sha))
    need = 0.9 * smoke["smoke_hi"]["share_above_the_steps_per_event"] * 2.0e8
    crit["F5"] = bool(man["parts"]["hi"]["totals"]["of_those_above_the_steps"] >= need)
    man["F5_needed"] = need
    man["criteria"] = {"F1_all_jobs_complete": crit["F1"], "F2_sizes_match_the_stored_counts": crit["F2"], "F3_files_distinct": crit["F3"],
                       "F4_stored_share_of_every_job_within_5_sd": crit["F4"], "F5_enough_pairs_above_the_steps": crit["F5"], "F6_photon_share_as_in_the_smoke": crit["F6"]}
    man["all_pass"] = bool(all(man["criteria"].values()))
    dump("S3_manifest.json", man)
    print(json.dumps({"criteria": man["criteria"], "all_pass": man["all_pass"], "F5_needed": need,
                      "totals": {t: man["parts"][t]["totals"] for t in man["parts"]}}, indent=1))


if __name__ == "__main__":
    {"inputs": step_inputs, "known_answer": step_known_answer, "smoke": step_smoke, "manifest": step_manifest}[sys.argv[1]]()
