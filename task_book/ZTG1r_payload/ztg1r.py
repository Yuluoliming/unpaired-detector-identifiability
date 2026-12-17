# -*- coding: utf-8 -*-
"""Task ZTG1-r, payload: checks and manifest for the Z truth sample of ZTG1 generated again with the muons before
radiation written too, and with the charge columns holding the charge.

usage (from the project root, project interpreter):
  python -B task_book/ZTG1r_payload/ztg1r.py inputs | known_answer | smoke | manifest

Record: 22 float32 per pair.  The 16 of ZTG1,
  m, pt, y, pt1, eta1, phi1, q1, pt2, eta2, phi2, q2, m_boson, n_fsr_gamma, e_fsr_gamma_sum, pt_boson, y_boson
then  ptm, etam, phim, ptp, etap, phip : the negative and the positive muon as the Z decays into them, before
radiation.  q1, q2 are the charges (ZTG1 wrote the sign of the PDG code, which is minus the charge).

Two parts.  "part": the seeds, settings and muon selection of ZTG1, so the events are the same ones.
            "full": 20 further jobs with no muon selection (the full phase space), for the angular coefficients.

Criteria, written before any formal output existed (2026-11-28, 05:15).  K and S stop the task when they fail.
 K1  known answer: seed 74100001, 1,000,000 events.  The file has as many rows as ZTG1's part_74100001.bin (whose
     sha256 is the one in ZTG1's manifest); the 14 columns other than q1, q2 are equal bit for bit; q1 and q2 are
     exactly minus ZTG1's.
 K2  in that file: the two muons before radiation give the boson's mass to a relative 1e-4 and its pT to
     1e-3 GeV + 1e-4 pT, in every row.
 K3  DEVIATION D1 (Ziqing, 2026-11-28: go on).  As first written: "rows without a radiated photon: the final muon
     of charge -1 has the pT of the negative muon before radiation to a relative 1e-5, except in fewer than 1e-3
     of those rows".  It failed at 2.68e-3; the line 1e-3 had no source, and the exceptions are events in which
     a radiated photon has itself split.  K3 now counts the one thing it is there to catch:
     (a) rows without a radiated photon in which the final muon of charge -1 equals the POSITIVE muon before
         radiation, bit for bit in pT, eta and phi: there must be none.  (With a correct program the expected
         number is below 1e-6 per file: a match in pT alone would happen by accident 0.02 times per file,
         measured on the known-answer file, and eta and phi must match too.)
     (b) control, the reading the check gives when the error is there: the same count with q1 and q2 flipped on
         purpose must equal the number of such rows whose final positive muon equals the positive muon before
         radiation bit for bit, and be above zero.
     The share of rows without a photon in which a muon differs is reported, not judged.
 K4  in that file: the forward-backward asymmetry (sign of the Collins-Soper cos(theta) of the negative muon
     before radiation, the quark along the pair's pz) for a boson mass of 93 to 101 GeV is positive by more than
     5 of its errors.  This is the sign the charge must have.
 S   smoke: 2 x 100,000 events with the selection (seeds 74090001-2) and 1 x 100,000 without (seed 74390001):
     failed = 0, no_boson = 0; file size = 88 bytes x stored; stored share 0.45 to 0.55 with the selection;
     stored = events - bad_decay without it.
 F0  the 73 files of ZTG1 used as the reference have the sha256 recorded in ZTG1's manifest.
 F1  "part": 73 jobs, each with events = 1,000,000, failed = 0, no_boson = 0.
 F2  each file's size is 88 bytes x its stored count.
 F3  the seeds are 74100001 to 74100073 and 74400001 to 74400020; no two files have the same sha256.
 F4  the stored share of every "part" job is within 5 binomial standard deviations of the pooled share.
 F5  bad decays below 1e-3 of all events.
 F6  at least 29,500,000 pairs in the six Z cells with pair mass 81 to 101 GeV.
 F7  the balance point of the boson mass is within 13 MeV of 91.1523 GeV.
 F8  every "part" file against ZTG1's file of the same seed: K1 holds.
 F9  every file: K2 holds.
 F10 "full": 20 jobs, each with events = 1,000,000, failed = 0, no_boson = 0, stored = events - bad_decay; the
     share of its events that pass the muon selection is within 5 standard deviations of the "part" stored share.
Reported, not judged: K3 and K4 over all files.

Deviation D1 was made after the known-answer step had been run once and before the smoke run and any formal
output.  The first result is kept as S0_known_answer_before_D1.json, the first hashes as inputs_sha256_before_D1.json.
"""
import hashlib
import json
import os
import re
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
STUDY = os.path.join(ROOT, "studies", "ZTG1-r")
DATA = "D:/otus_program_data/ZTG1-r"
OLD_DATA = "D:/otus_program_data/ZTG1"
OLD_MANIFEST = os.path.join(ROOT, "studies", "ZTG1", "S3_manifest.json")
sys.path.insert(0, os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src"))
from otus_fastsim.anchors import cells as grid  # noqa: E402

CELLS = (4, 8, 9, 13, 14, 19)
COLS = ("m", "pt", "y", "pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2", "m_boson", "n_fsr_gamma", "e_fsr_gamma_sum", "pt_boson", "y_boson",
        "ptm", "etam", "phim", "ptp", "etap", "phip")
NCOL = len(COLS)
SAME = [i for i in range(16) if i not in (6, 10)]
PAYLOAD = ("z_pythia_v3.cc", "z_8tev_fast.txt", "run_ztg1r.sh", "ztg1r.py")
MMU = 0.1056583745
PART_SEEDS = list(range(74100001, 74100074))
FULL_SEEDS = list(range(74400001, 74400021))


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
    if not os.path.exists(path):
        return None
    for line in open(path, encoding="utf-8", errors="replace"):
        if line.startswith("BATCH"):
            d = dict(re.findall(r"(\w+)=([^\s]+)", line))
            return {k: (int(v) if re.fullmatch(r"[-+]?\d+", v) else float(v)) for k, v in d.items() if re.fullmatch(r"[-+0-9.eE]+", v)}
    return None


def balance(m, w=1.5, lo=90.0, hi=92.4):
    m = np.sort(m)
    f = lambda c: (np.searchsorted(m, c) - np.searchsorted(m, c - w)) - (np.searchsorted(m, c + w) - np.searchsorted(m, c))
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def against_ztg1(new, old_path):
    """K1 / F8 for one file: new is the (rows, 22) float32 array."""
    old = np.fromfile(old_path, dtype=np.float32).reshape(-1, 16)
    out = {"rows": int(new.shape[0]), "rows_ztg1": int(old.shape[0])}
    same = new.shape[0] == old.shape[0]
    out["columns_equal_bit_for_bit"] = bool(same and np.array_equal(new[:, SAME].view(np.uint32), old[:, SAME].view(np.uint32)))
    out["charges_exactly_opposite"] = bool(same and np.array_equal(new[:, 6], -old[:, 6]) and np.array_equal(new[:, 10], -old[:, 10])
                                           and bool(np.all(np.abs(new[:, 6]) == 1)) and bool(np.all(new[:, 6] == -new[:, 10])))
    out["pass"] = bool(same and out["columns_equal_bit_for_bit"] and out["charges_exactly_opposite"])
    return out


def born(a):
    """K2, K3, K4 for one file."""
    v = a.astype(np.float64)

    def p4(pt, eta, phi):
        px, py, pz = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)
        return np.sqrt(px * px + py * py + pz * pz + MMU * MMU), px, py, pz
    em, xm, ym, zm = p4(v[:, 16], v[:, 17], v[:, 18])
    ep, xp, yp, zp = p4(v[:, 19], v[:, 20], v[:, 21])
    e, px, py, pz = em + ep, xm + xp, ym + yp, zm + zp
    m2 = np.clip(e * e - px * px - py * py - pz * pz, 1e-12, None)
    mass, qt2 = np.sqrt(m2), px * px + py * py
    d_m = float(np.max(np.abs(mass - v[:, 11]) / v[:, 11]))
    d_pt = float(np.max(np.abs(np.sqrt(qt2) - v[:, 14]) - 1e-4 * v[:, 14]))
    nog = a[:, 12] == 0

    def final(charge, flip=1.0):
        first = flip * a[:, 6] == charge
        return [np.where(first, a[:, i], a[:, i + 4]) for i in (3, 4, 5)]

    def equal(x, y):
        return (x[0] == y[0]) & (x[1] == y[1]) & (x[2] == y[2])
    b_neg, b_pos = [a[:, i] for i in (16, 17, 18)], [a[:, i] for i in (19, 20, 21)]
    n_swap = int((nog & equal(final(-1.0), b_pos)).sum())
    n_control = int((nog & equal(final(-1.0, flip=-1.0), b_pos)).sum())
    n_pos_same = int((nog & equal(final(1.0), b_pos)).sum())
    off = ~equal(final(-1.0), b_neg)
    share_off = float(off[nog].mean()) if nog.any() else float("nan")
    c = ((em + zm) * (ep - zp) - (em - zm) * (ep + zp)) / np.sqrt(m2 * (m2 + qt2)) * np.sign(pz)
    hi = (v[:, 11] >= 93.0) & (v[:, 11] < 101.0)
    s = np.sign(c[hi])
    afb, afb_err = float(s.mean()), float(s.std(ddof=1) / np.sqrt(s.size))
    return {"largest_relative_difference_of_the_mass": d_m, "largest_excess_of_the_pt_difference_GeV": d_pt, "K2_pass": bool(d_m < 1e-4 and d_pt < 1e-3),
            "rows_without_a_photon": int(nog.sum()), "share_of_those_where_the_negative_muon_differs": share_off,
            "K3a_rows_where_the_final_negative_muon_is_the_positive_one_before_radiation": n_swap,
            "K3b_the_same_count_with_the_charges_flipped_on_purpose": n_control, "K3b_rows_where_the_positive_muon_is_unchanged": n_pos_same,
            "K3_pass": bool(n_swap == 0 and n_control == n_pos_same and n_control > 0), "n_swap": n_swap,
            "afb_93_to_101": afb, "afb_error": afb_err, "K4_pass": bool(afb > 5 * afb_err), "sum_sign": float(s.sum()), "n_sign": int(s.size),
            "n_off": int(off[nog].sum())}


def window(a):
    v = a.astype(np.float64)
    cell = np.asarray(grid.assign(v[:, 3], v[:, 4], v[:, 7], v[:, 8])["cell"])
    sel = np.isin(cell, CELLS) & (v[:, 0] >= 81.0) & (v[:, 0] < 101.0)
    x = v[sel, 0]
    mb = v[:, 11]
    return int(sel.sum()), float(x.sum()), float(np.sum(x * x)), mb[(mb >= 87.0) & (mb < 95.5)].astype(np.float32)


def step_inputs():
    os.makedirs(STUDY, exist_ok=True)
    out = {"payload": {n: sha(os.path.join(HERE, n), normalise=True) for n in PAYLOAD},
           "settings_file_of_ZTG1": sha(os.path.join(ROOT, "task_book", "ZTG1_payload", "z_8tev_fast.txt"), normalise=True),
           "manifest_of_ZTG1": sha(OLD_MANIFEST), "note": "payload: sha256 of the files with CRLF replaced by LF"}
    out["settings_file_unchanged"] = bool(out["payload"]["z_8tev_fast.txt"] == out["settings_file_of_ZTG1"])
    dump("inputs_sha256.json", out)
    print(json.dumps(out, indent=1))


def step_known_answer():
    old_path = "%s/part_74100001.bin" % OLD_DATA
    with open(OLD_MANIFEST, encoding="utf-8") as f:
        rec = {p["seed"]: p["sha256"] for p in json.load(f)["parts"]}
    a = np.fromfile(os.path.join(STUDY, "work", "ka_74100001.bin"), dtype=np.float32).reshape(-1, NCOL)
    res = {"reference_is_the_recorded_file": bool(sha(old_path) == rec[74100001]), "K1": against_ztg1(a, old_path), "born": born(a),
           "batch": batch(os.path.join(STUDY, "logs", "ka_74100001.log"))}
    res["pass"] = bool(res["reference_is_the_recorded_file"] and res["K1"]["pass"] and res["born"]["K2_pass"] and res["born"]["K3_pass"] and res["born"]["K4_pass"])
    dump("S0_known_answer.json", res)
    print(json.dumps(res, indent=1))


def step_smoke():
    res = {"jobs": [], "pass": True}
    for tag, seed, cut in (("smoke", 74090001, True), ("smoke", 74090002, True), ("smokefull", 74390001, False)):
        bt = batch(os.path.join(STUDY, "logs", "%s_%d.log" % (tag, seed)))
        size = os.path.getsize(os.path.join(STUDY, "work", "%s_%d.bin" % (tag, seed)))
        ok = bool(bt and bt["failed"] == 0 and bt["no_boson"] == 0 and size == 4 * NCOL * bt["stored"])
        ok = ok and (0.45 < bt["stored"] / bt["events"] < 0.55 if cut else bt["stored"] == bt["events"] - bt["bad_decay"])
        res["jobs"].append({"tag": tag, "seed": seed, "batch": bt, "bytes": size, "pass": bool(ok)})
        res["pass"] = bool(res["pass"] and ok)
    dump("S1_smoke.json", res)
    print(json.dumps(res, indent=1))


def step_manifest():
    with open(OLD_MANIFEST, encoding="utf-8") as f:
        old_man = json.load(f)
    rec = {p["seed"]: p["sha256"] for p in old_man["parts"]}
    parts, n_sel, s1, s2, near = [], 0, 0.0, 0.0, []
    ref_ok, f8, f9 = True, True, True
    k3 = {"n_off": 0, "rows": 0, "n_swap": 0, "n_control": 0}
    k4 = {"sum": 0.0, "n": 0}
    for tag, seeds in (("part", PART_SEEDS), ("full", FULL_SEEDS)):
        for seed in seeds:
            path = "%s/%s_%d.bin" % (DATA, tag, seed)
            bt = batch(os.path.join(STUDY, "logs", "%s_%d.log" % (tag, seed)))
            size = os.path.getsize(path) if os.path.exists(path) else -1
            row = {"part": tag, "seed": seed, "path": path.replace("/", "\\"), "bytes": size, "sha256": sha(path) if size >= 0 else None, "batch": bt}
            if size >= 0 and size % (4 * NCOL) == 0:
                a = np.fromfile(path, dtype=np.float32).reshape(-1, NCOL)
                b = born(a)
                row["born"] = {k: b[k] for k in ("largest_relative_difference_of_the_mass", "largest_excess_of_the_pt_difference_GeV", "K2_pass")}
                f9 = f9 and b["K2_pass"]
                k3["n_off"] += b["n_off"]
                k3["rows"] += b["rows_without_a_photon"]
                k3["n_swap"] += b["n_swap"]
                k3["n_control"] += b["K3b_the_same_count_with_the_charges_flipped_on_purpose"]
                if tag == "part":
                    old_path = "%s/part_%d.bin" % (OLD_DATA, seed)
                    ref_ok = ref_ok and (sha(old_path) == rec[seed])
                    row["against_ZTG1"] = against_ztg1(a, old_path)
                    f8 = f8 and row["against_ZTG1"]["pass"]
                    k4["sum"] += b["sum_sign"]
                    k4["n"] += b["n_sign"]
                    n, x1, x2, nr = window(a)
                    n_sel, s1, s2 = n_sel + n, s1 + x1, s2 + x2
                    near.append(nr)
                else:
                    v = a.astype(np.float64)
                    row["pass_the_muon_selection"] = int(((v[:, 3] > 3.5) & (v[:, 7] > 3.5) & (np.abs(v[:, 4]) < 2.4) & (np.abs(v[:, 8]) < 2.4)).sum())
                del a
            else:
                f8, f9 = False, False
            parts.append(row)
            print("%s %d rows %s" % (tag, seed, "?" if size < 0 else size // (4 * NCOL)), flush=True)
    pp = [p for p in parts if p["part"] == "part"]
    fp = [p for p in parts if p["part"] == "full"]
    ok_bt = lambda p: bool(p["batch"] and p["batch"]["events"] == 1000000 and p["batch"]["failed"] == 0 and p["batch"]["no_boson"] == 0)
    ev = sum(p["batch"]["events"] for p in pp if p["batch"])
    st = sum(p["batch"]["stored"] for p in pp if p["batch"])
    pooled = st / ev
    sd = np.sqrt(pooled * (1 - pooled) / 1.0e6)
    near = np.concatenate(near)
    bp = balance(near)
    rng = np.random.default_rng(74100999)
    sub = [balance(near[rng.integers(0, near.size, near.size // 20)]) for _ in range(20)]
    mean = s1 / n_sel
    full_ev = sum(p["batch"]["events"] for p in fp if p["batch"])
    full_acc = sum(p.get("pass_the_muon_selection", 0) for p in fp) / full_ev
    full_sd = np.sqrt(pooled * (1 - pooled) / full_ev + pooled * (1 - pooled) / ev)
    crit = {
        "F0_reference_files_are_the_recorded_ones": bool(ref_ok),
        "F1_all_part_jobs_complete": bool(all(ok_bt(p) for p in pp)),
        "F2_sizes_match_the_stored_counts": bool(all(p["batch"] and p["bytes"] == 4 * NCOL * p["batch"]["stored"] for p in parts)),
        "F3_seeds_and_files_distinct": bool(len({p["sha256"] for p in parts}) == len(parts) and [p["batch"]["seed"] for p in parts if p["batch"]] == PART_SEEDS + FULL_SEEDS),
        "F4_stored_share_of_every_part_job_within_5_sd": bool(all(abs(p["batch"]["stored"] / 1.0e6 - pooled) < 5 * sd for p in pp)),
        "F5_bad_decays_below_1e-3": bool(sum(p["batch"]["bad_decay"] for p in parts) < 1e-3 * (ev + full_ev)),
        "F6_at_least_29.5_million_pairs_in_cells_and_window": bool(n_sel >= 29500000),
        "F7_balance_point_within_13_MeV_of_91.1523": bool(abs(bp - 91.1523) < 0.013),
        "F8_every_part_file_equals_ZTG1_apart_from_the_charge_sign": bool(f8),
        "F9_muons_before_radiation_add_up_to_the_boson_in_every_file": bool(f9),
        "F10_full_part_complete_and_consistent": bool(all(ok_bt(p) and p["batch"]["stored"] == p["batch"]["events"] - p["batch"]["bad_decay"] for p in fp)
                                                      and abs(full_acc - pooled) < 5 * full_sd)}
    afb = k4["sum"] / k4["n"]
    man = {"task": "ZTG1-r", "generator": {"program": "PYTHIA 8.318", "process": "WeakSingleBoson:ffbar2gmZ, Z/gamma* -> mu+ mu-", "energy_TeV": 8,
                                           "mass_range_GeV": [50, 150], "settings_file": "task_book/ZTG1r_payload/z_8tev_fast.txt",
                                           "muon_selection": {"part": "pT > 3.5 GeV, |eta| < 2.4, after radiation", "full": "none"}},
           "columns": list(COLS), "record": "22 float32 per pair; q1, q2 are the charges", "jobs": {"part": 73, "full": 20}, "events_per_job": 1000000,
           "seeds": {"part": [PART_SEEDS[0], PART_SEEDS[-1]], "full": [FULL_SEEDS[0], FULL_SEEDS[-1]]},
           "totals": {"part": {"events": ev, "stored": st, "stored_share": pooled, "bytes": sum(p["bytes"] for p in pp)},
                      "full": {"events": full_ev, "stored": sum(p["batch"]["stored"] for p in fp if p["batch"]), "bytes": sum(p["bytes"] for p in fp),
                               "share_passing_the_muon_selection": full_acc},
                      "bad_decay": sum(p["batch"]["bad_decay"] for p in parts), "mismatch": sum(p["batch"]["mismatch"] for p in parts)},
           "readings": {"pairs_in_cells_and_window": n_sel, "mean_mass_GeV": mean, "mean_mass_error_GeV": float(np.sqrt((s2 / n_sel - mean ** 2) / n_sel)),
                        "balance_point_of_the_boson_mass_GeV": bp, "balance_point_error_GeV": float(np.std(sub, ddof=1) / np.sqrt(20.0)),
                        "ZTG1_pairs_in_cells_and_window": old_man["readings"]["pairs_in_cells_and_window"], "ZTG1_mean_mass_GeV": old_man["readings"]["mean_mass_GeV"]},
           "reported_not_judged": {"K3_share_of_rows_without_a_photon_where_the_negative_muon_differs": k3["n_off"] / max(k3["rows"], 1),
                                   "K3a_rows_where_the_final_negative_muon_is_the_positive_one_before_radiation_all_files": k3["n_swap"],
                                   "K3b_the_same_count_with_the_charges_flipped_on_purpose_all_files": k3["n_control"],
                                   "mismatch_counter_of_the_program_over_all_events": sum(p["batch"]["mismatch"] for p in parts) / (ev + full_ev),
                                   "K4_forward_backward_asymmetry_93_to_101_part": [afb, float(np.sqrt((1 - afb * afb) / k4["n"]))]},
           "criteria": crit, "all_pass": bool(all(crit.values())), "parts": parts}
    dump("S3_manifest.json", man)
    print(json.dumps({k: v for k, v in man.items() if k != "parts"}, indent=1))


if __name__ == "__main__":
    {"inputs": step_inputs, "known_answer": step_known_answer, "smoke": step_smoke, "manifest": step_manifest}[sys.argv[1]]()
