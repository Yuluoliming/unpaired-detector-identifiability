# -*- coding: utf-8 -*-
"""The planner's check of a JPG1 run (not a second session's recomputation; numbers from here are "my check").

Recomputes from the array files and from the generator's own text output, with code that shares nothing with
the driver except the list of columns:
  1. every part file has the sha256 the manifest records; its rows per seed equal the generator's BATCH lines;
  2. totals of events, two-muon events and stored rows from the BATCH lines equal the manifest;
  3. the seeds are the planned ones, all different; no row is repeated;
  4. for one job per step, the rows of the text file equal the rows of the array file exactly;
  5. mass, pair pT and pair rapidity recomputed from the two muons agree with the stored columns;
  6. rows by pair pT and |y| equal the manifest's table;
  7. what S1 recorded: the three identity cases and what Pythia reported.
Then, for information: the effective number of pairs after weighting the rows in the twelve cells to the data's
shares in (pair pT, |y|) (probes/2026-11-24_jpsi_sample/data_kinematics.json).

usage: verify_jpg1.py <name of the run folder under studies, e.g. JPG1-r2>
"""
import glob
import hashlib
import json
import os
import re
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
from otus_fastsim.anchors import cells as grid  # noqa: E402

COLS = ("m", "pt", "y", "pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2", "m_onium", "n_fsr_gamma", "e_fsr_gamma_sum", "weight")
ONIA = (1, 2, 3, 6, 7, 8, 11, 12, 13, 16, 17, 18)
M_MU = 0.10566        # the muon mass of Pythia 8.318 (the project elsewhere uses 0.1056583745; the stored mass is Pythia's)
SEED0, N_JOBS, N_EVENTS, N_STEPS = 20270000, 28, 24000, 30
PAYLOAD = {"jpg1.py": "50f6d14a79497bf9175f0d73c52a37707e328b9be7883f1ac7c26fc5ca7742e0",
           "jpsi_gen_v2.cc": "aed68133f897d264865f3547b98a96f962d82bc864b1cbd9dd3bc76a8acf465e",
           "run_jobs.sh": "bd99fff2f89b2fb58080b74288da69d53da3eeadb879f173bd16a0765d9a913c",
           "set_443_e8_min8_pow5_ref20.txt": "5bee08d448c2ada0941fa28dea66880f9c76b330346d1a617481cb0ef30209bf"}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def kin(v):
    def four(pt, eta, phi):
        px, py, pz = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)
        return np.sqrt(px * px + py * py + pz * pz + M_MU * M_MU), px, py, pz
    a, b = four(v["pt1"], v["eta1"], v["phi1"]), four(v["pt2"], v["eta2"], v["phi2"])
    e, px, py, pz = (a[i] + b[i] for i in range(4))
    return np.sqrt(np.clip(e * e - px * px - py * py - pz * pz, 0, None)), np.hypot(px, py), 0.5 * np.log((e + pz) / (e - pz))


def main(name):
    out_dir = os.path.join(ROOT, "studies", name)
    s1 = json.load(open(os.path.join(out_dir, "S1_checks.json"), encoding="utf-8"))
    global N_STEPS
    if os.path.exists(os.path.join(out_dir, "S3_manifest.json")):
        man = json.load(open(os.path.join(out_dir, "S3_manifest.json"), encoding="utf-8"))
    else:
        # the run stopped before its merge step: the same quantities from the records of the steps that finished
        steps = [json.load(open(q, encoding="utf-8")) for q in sorted(glob.glob(os.path.join(out_dir, "G_[0-9][0-9].json")))]
        N_STEPS = len(steps)
        man = {"sandbox": any(j["sandbox"] for j in steps), "data_dir": os.path.dirname(steps[0]["part"]["path"]),
               "edges_pair_pt": [0.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 23.0, 26.0, 30.0, 35.0, 40.0, 50.0, 60.0, 80.0, 1.0e4],
               "edges_abs_pair_rapidity": [0.0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1, 2.4, 10.0],
               "parts": [{"step": j["step"], "path": j["part"]["path"], "sha256": j["part"]["sha256"]} for j in steps],
               "totals": {"events": sum(j["totals"]["events"] for j in steps), "two_mu": sum(j["totals"]["two_mu"] for j in steps)},
               "rows": sum(j["shape"]["rows"] for j in steps),
               "pt_absy_all": sum(np.array(j["shape"]["pt_absy_all"]) for j in steps).tolist(),
               "pt_absy_in_onia_cells": sum(np.array(j["shape"]["pt_absy_in_onia_cells"]) for j in steps).tolist()}
        print("no manifest: checking the", N_STEPS, "steps that finished")
    data_dir = man["data_dir"]
    res = {"run": name, "checks": {}}
    ck = res["checks"]
    ck["payload_files_as_in_the_task_book"] = bool(all(sha(os.path.join(out_dir, f)) == h for f, h in PAYLOAD.items()))
    ck["s1_all_pass_and_not_sandbox"] = bool(s1["all_pass"] and not s1["sandbox"] and not man["sandbox"])
    ck["identity_three_cases"] = bool(all(c["pass"] and c["identical"] and c["as_expected"] for c in s1["identity"].values()))
    ck["pythia_reported_8_tev_and_only_the_expected_changes"] = bool(s1["banner"]["energy_line"] and s1["banner"]["no_other_change"]
                                                                   and s1["banner"]["changed_as_expected"])
    tot = {"events": 0, "two_mu": 0, "stored": 0}
    seeds, rows_all, n_rows, sha_ok, rows_ok, spot_ok, first = [], [], 0, True, True, True, []
    h_all = np.zeros((len(man["edges_pair_pt"]) - 1, len(man["edges_abs_pair_rapidity"]) - 1), dtype=np.int64)
    h_in = h_all.copy()
    md = {"m": 0.0, "pt": 0.0, "y": 0.0, "m_over_rounding_bound": 0.0, "m_in_onia_cells": 0.0}
    keep = {k: [] for k in ("pt", "y", "weight")}
    for k in range(1, N_STEPS + 1):
        part = [p for p in man["parts"] if p["step"] == "G_%02d" % k][0]
        sha_ok = sha_ok and (sha(part["path"]) == part["sha256"])
        with np.load(part["path"]) as z:
            v = {c: z[c] for c in COLS + ("seed",)}
        n_rows += v["m"].size
        logs = sorted(glob.glob(os.path.join(data_dir, "csv", "G_%02d" % k, "*.log")))
        per_seed = {}
        for lg in logs:
            txt = open(lg, encoding="utf-8", errors="replace").read()
            m = re.search(r"^BATCH \S+ seed=(\d+) events=(\d+) .*?two_mu=(\d+) stored=(\d+)", txt, flags=re.M)
            per_seed[int(m.group(1))] = int(m.group(4))
            tot["events"] += int(m.group(2)); tot["two_mu"] += int(m.group(3)); tot["stored"] += int(m.group(4))
        seeds += sorted(per_seed)
        u, c = np.unique(v["seed"], return_counts=True)
        rows_ok = rows_ok and (dict(zip(u.tolist(), c.tolist())) == {s: n for s, n in per_seed.items() if n > 0})
        s = sorted(per_seed)[(7 * k) % N_JOBS]                       # one job of the step, a different one each step
        raw = np.genfromtxt(os.path.join(data_dir, "csv", "G_%02d" % k, "G_%02d_%d.csv" % (k, s)), delimiter=",", skip_header=1,
                            usecols=range(1, 16), ndmin=2)
        sel = v["seed"] == s
        spot_ok = spot_ok and raw.shape[0] == int(sel.sum()) and all(np.array_equal(raw[:, i], v[c][sel]) for i, c in enumerate(COLS))
        mm, pp, yy = kin(v)
        md["m"] = max(md["m"], float(np.abs(mm - v["m"]).max())); md["pt"] = max(md["pt"], float(np.abs(pp - v["pt"]).max()))
        md["y"] = max(md["y"], float(np.abs(yy - v["y"]).max()))
        # the text output keeps six decimals: each of pT, eta, phi of the two muons and the stored mass is off by
        # at most 5e-7.  First-order bound of the effect on the recomputed mass, row by row (two collinear muons
        # of high momentum make the mass sensitive to the angles: the bound grows with pT1 pT2 / m)
        de, dp = v["eta1"] - v["eta2"], np.angle(np.exp(1j * (v["phi1"] - v["phi2"])))
        sens = (0.5 * mm * (1.0 / v["pt1"] + 1.0 / v["pt2"]) + 2.0 * v["pt1"] * v["pt2"] / mm * (np.abs(np.sinh(de)) + np.abs(np.sin(dp)))
                + 2.0 * v["pt1"] * v["pt2"] / mm * 1.0e-6)
        bound = 5.0e-7 * sens + 5.0e-7
        md["m_over_rounding_bound"] = max(md["m_over_rounding_bound"], float((np.abs(mm - v["m"]) / bound).max()))
        cell = np.asarray(grid.assign(v["pt1"], v["eta1"], v["pt2"], v["eta2"])["cell"])
        inc = np.isin(cell, ONIA)
        md["m_in_onia_cells"] = max(md["m_in_onia_cells"], float(np.abs(mm - v["m"])[inc].max()))
        h_all += np.histogram2d(v["pt"], np.abs(v["y"]), bins=[man["edges_pair_pt"], man["edges_abs_pair_rapidity"]])[0].astype(np.int64)
        h_in += np.histogram2d(v["pt"][inc], np.abs(v["y"][inc]), bins=[man["edges_pair_pt"], man["edges_abs_pair_rapidity"]])[0].astype(np.int64)
        first.append(np.stack([v["pt1"], v["eta1"], v["phi1"], v["pt2"], v["eta2"]], axis=1))
        for kk in keep:
            keep[kk].append(v[kk][inc])
    want = [SEED0 + 100 * k + j for k in range(1, N_STEPS + 1) for j in range(N_JOBS)]
    allrows = np.concatenate(first)
    ck["part_files_sha256"] = bool(sha_ok)
    ck["rows_per_seed_equal_batch_lines"] = bool(rows_ok)
    ck["text_rows_equal_array_rows_one_job_per_step"] = bool(spot_ok)
    ck["seeds_as_planned_all_different"] = bool(seeds == want and len(set(seeds)) == len(want))
    ck["totals_equal_manifest"] = bool(tot["events"] == int(man["totals"]["events"]) == N_STEPS * N_JOBS * N_EVENTS
                                       and tot["two_mu"] == int(man["totals"]["two_mu"]) and tot["stored"] == man["rows"] == n_rows)
    ck["no_repeated_row"] = bool(np.unique(allrows, axis=0).shape[0] == n_rows)
    ck["kinematics_recomputed_within_the_rounding_of_the_text_output"] = bool(md["m_over_rounding_bound"] <= 1.0 and md["pt"] < 2e-5 and md["y"] < 2e-5)
    ck["tables_equal_manifest"] = bool(np.array_equal(h_all, np.array(man["pt_absy_all"])) and np.array_equal(h_in, np.array(man["pt_absy_in_onia_cells"])))
    res.update({"totals": tot, "rows": int(n_rows), "rows_in_onia_cells": int(h_in.sum()), "max_abs_diff_recomputed": md,
                "all_pass": bool(all(ck.values()))})
    # for information: effective pairs after weighting to the data in (pair pT, |y|); the data's table uses its own edges
    dk = json.load(open(os.path.join(ROOT, "probes", "2026-11-24_jpsi_sample", "data_kinematics.json"), encoding="utf-8"))
    d2 = np.clip(np.array(dk["data"]["pt_absy"]), 0, None)
    d2 /= d2.sum()
    pt, ay = np.concatenate(keep["pt"]), np.abs(np.concatenate(keep["y"]))
    h = np.histogram2d(pt, ay, bins=[dk["edges"]["pt"], dk["edges"]["absy"]])[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(h > 0, d2 / (h / h.sum()), 0.0)
    neff = float((w * h).sum() ** 2 / (w * w * h).sum())
    res["information"] = {"effective_pairs_weighted_to_data_pt_absy": neff, "data_signal_pairs": float(dk["data_signal_total"]),
                          "ratio_to_data": neff / float(dk["data_signal_total"]), "data_share_in_bins_without_rows": float(d2[h == 0].sum()),
                          "largest_weight_over_mean": float(w.max() / ((w * h).sum() / h.sum())),
                          "rows_in_cells_by_pair_pt": {str(dk["edges"]["pt"][i]): int(h.sum(axis=1)[i]) for i in range(h.shape[0]) if h.sum(axis=1)[i] > 0},
                          "data_share_by_pair_pt": {str(dk["edges"]["pt"][i]): round(float(d2.sum(axis=1)[i]), 4) for i in range(h.shape[0]) if d2.sum(axis=1)[i] > 1e-4}}
    json.dump(res, open(os.path.join(HERE, "verify_%s.json" % name), "w", encoding="utf-8"), indent=1)
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1])
