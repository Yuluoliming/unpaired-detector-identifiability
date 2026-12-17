# -*- coding: utf-8 -*-
"""S6: the comparison with the record, written only after S5's numbers were saved (README section 7).

Tolerance: a statistic 1e-9 relative, a pull 1e-6, a recovered parameter 1e-6 of its error; a boolean must agree
exactly.  Nothing here changes the code that produced the numbers.
"""
import collections
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import driver as D

REC = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\G3-r"
D.setup()
rows, diffs = [], []


def rec_key(what, mine, theirs, diff, tol, ok):
    rows.append({"what": what, "mine": mine, "record": theirs, "difference": diff, "tolerance": tol,
                 "agree": bool(ok)})
    if not ok:
        diffs.append({"what": what, "mine": mine, "record": theirs, "difference": diff, "tolerance": tol})


def rel(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return None, "shape %s vs %s" % (a.shape, b.shape)
    d = np.abs(a - b) / np.maximum(np.abs(b), 1e-300)
    if d.size == 0:
        return 0.0, None
    return float(np.max(d)), None


def cmp_arr(what, mine, theirs, tol):
    d, err = rel(mine, theirs)
    if err:
        rec_key(what, "shape", err, None, tol, False)
        return
    rec_key(what, "worst relative", "worst relative", d, tol, d <= tol)


def cmp_num(what, mine, theirs, tol):
    d = abs(float(mine) - float(theirs))
    rec_key(what, float(mine), float(theirs), d, tol, d <= tol)


def cmp_bool(what, mine, theirs):
    rec_key(what, bool(mine), bool(theirs), 0 if bool(mine) == bool(theirs) else 1, "exact",
            bool(mine) == bool(theirs))


# ---------------------------------------------------------------- A. the configurations (6.1, 6.3, 6.4)
MINE = {name: (D.build_F() if name == "F" else D.build(name)) for name in ("K", "Z", "S", "D", "F")}
rec = json.load(open(os.path.join(REC, "S3_assemble.json"), encoding="utf-8"))
for name, cfg in MINE.items():
    npz = os.path.join(REC, "parts", "config_%s.npz" % name)
    if not os.path.exists(npz):
        diffs.append({"what": "config file " + name, "mine": "present", "record": "absent"})
        continue
    with np.load(npz) as z:
        R = {k: z[k] for k in z.files}
    pairs = (("J", cfg["J"]), ("J2", cfg["J2"]), ("C", cfg["C"]), ("A", cfg["alg"]["A"]),
             ("Ainv", cfg["alg"]["Ainv"]), ("Pinv", cfg["alg"]["Pinv"]), ("V_stat", cfg["alg"]["V_stat"]),
             ("V_prior", cfg["alg"]["V_prior"]), ("V_m", cfg["alg"]["V_m"]), ("V_tot", cfg["alg"]["V_tot"]),
             ("delivered", cfg["delivered"]), ("rho", np.minimum(cfg["delivered"] / cfg["prior"], 1.0)), ("err", cfg["err"]),
             ("prior", cfg["prior"]))
    for key, mine in pairs:
        if key not in R:
            continue
        cmp_arr("config %s %s (worst relative)" % (name, key), mine, R[key], 1e-9)
    if "used_Z" in R:
        same = np.array_equal(np.asarray(cfg["used"].get("Z", [])), R["used_Z"].astype(bool))
        rec_key("config %s used_Z (mask identical)" % name, int(np.count_nonzero(cfg["used"].get("Z", []))),
                int(np.count_nonzero(R["used_Z"])), 0 if same else 1, "exact", same)
    if "used_J" in R:
        same = np.array_equal(np.asarray(cfg["used"].get("J", [])), R["used_J"].astype(bool))
        rec_key("config %s used_J (mask identical)" % name, int(np.count_nonzero(cfg["used"].get("J", []))),
                int(np.count_nonzero(R["used_J"])), 0 if same else 1, "exact", same)
    for res in ("Z", "J"):
        ek = "expect_" + res
        if ek in R and res in cfg["expect"]:
            cmp_arr("config %s %s (worst relative)" % (name, ek), cfg["expect"][res], R[ek], 1e-9)

rc = rec["configurations"]
for name, cfg in MINE.items():
    r = rc.get(name)
    if not isinstance(r, dict):
        continue
    same = cfg["J"].shape[0] == r["n_stat"]
    rec_key("S3 %s n_stat" % name, cfg["J"].shape[0], r["n_stat"], 0 if same else 1, "exact", same)
    cmp_num("S3 %s nu" % name, cfg["J"].shape[0] - 12, r["nu"], 0)
    for res in cfg["which"]:
        if isinstance(r.get("bins"), dict) and res in r["bins"]:
            same = cfg["n_stat"][res] == r["bins"][res]
            rec_key("S3 %s bins.%s" % (name, res), cfg["n_stat"][res], r["bins"][res], 0 if same else 1,
                    "exact", same)
        if isinstance(r.get("fewest_expected_pairs"), dict) and res in r["fewest_expected_pairs"]:
            d, _ = rel([np.min(cfg["expect"][res][cfg["used"][res]])], [r["fewest_expected_pairs"][res]])
            rec_key("S3 %s fewest_expected_pairs.%s" % (name, res),
                    float(np.min(cfg["expect"][res][cfg["used"][res]])), r["fewest_expected_pairs"][res],
                    d, 1e-9, d is not None and d <= 1e-9)
    cmp_arr("S3 %s ratio_tot_over_stat (worst relative)" % name, cfg["ratio"], r["ratio_tot_over_stat"], 1e-9)
    cmp_arr("S3 %s sqrt_V_tot (worst relative)" % name, np.sqrt(np.diag(cfg["alg"]["V_tot"])), r["sqrt_V_tot"],
            1e-9)
    cmp_arr("S3 %s sqrt_V_m (worst relative)" % name, np.sqrt(np.diag(cfg["alg"]["V_m"])), r["sqrt_V_m"], 1e-9)
    cmp_arr("S3 %s delivered (worst relative)" % name, cfg["delivered"], r["delivered"], 1e-9)
    cmp_arr("S3 %s rho (worst relative)" % name, np.minimum(cfg["delivered"] / cfg["prior"], 1.0), r["rho"], 1e-9)
mine0f = json.load(open(os.path.join(D.OUT, "S2_configs.json"), encoding="utf-8"))
rec_key("known_answer_0f (my largest difference, the record's largest difference)",
        mine0f["configurations"]["K"]["known_answer_0f"]["max_rel_diff"],
        rec["known_answer_0f"]["largest_relative_difference"], 0.0, 0.02,
        mine0f["configurations"]["K"]["known_answer_0f"]["max_rel_diff"] <= 0.02
        and rec["known_answer_0f"]["largest_relative_difference"] <= 0.02)
cmp_arr("S3 noise_of_J T_diag_over_F_diag (worst relative)",
        np.diag(MINE["K"]["T"]) / np.diag(MINE["K"]["alg"]["F"]),
        rec["noise_of_J"]["T_diag_over_F_diag"], 1e-9)
from scipy import linalg as sla
cmp_num("S3 noise_of_J largest eigenvalue of F^-1 T",
        float(sla.eigvalsh(MINE["K"]["T"], MINE["K"]["alg"]["F"]).max()),
        rec["noise_of_J"]["largest_eigenvalue_of_F_inv_T"], 1e-9)
Q = MINE["K"]["alg"]["F"] - MINE["K"]["T"] + np.diag(1.0 / MINE["K"]["prior"] ** 2)
cmp_arr("S3 noise_of_J err_F_minus_T (worst relative)", np.sqrt(np.diag(np.linalg.inv(Q))),
        rec["noise_of_J"]["err_F_minus_T"], 1e-9)

# ---------------------------------------------------------------- B. the runs table (S4)
CENT = json.load(open(os.path.join(D.OUT, "centres.json"), encoding="utf-8"))
R4 = json.load(open(os.path.join(REC, "S4_runs.json"), encoding="utf-8"))
rr = R4["runs"]
for name, m in CENT["runs"].items():
    r = rr.get(name)
    if not isinstance(r, dict):
        if m["active"]:
            diffs.append({"what": "run " + name, "mine": "present and active", "record": "absent"})
        continue
    cmp_bool("S4 %s active" % name, m["active"], r["active"])
    if int(m["seed"]) != int(r["seed"]):
        rec_key("S4 %s seed" % name, int(m["seed"]), int(r["seed"]), 1, "exact", False)
    if not m["active"]:
        continue
    cmp_arr("S4 %s theta (worst relative)" % name, m["theta"], r["theta"], 1e-12)
    e = np.asarray(MINE[m["config"]]["err"])
    d = float(np.max(np.abs(np.asarray(m["m"]) - np.asarray(r["m"])) / e))
    rec_key("S4 %s m (worst, in units of the error)" % name, None, None, d, 1e-6, d <= 1e-6)
    if "centre_fits" in r and m["centre_fits"] != r["centre_fits"]:
        rec_key("S4 %s centre_fits" % name, m["centre_fits"], r["centre_fits"], 1, "exact", False)
    if "centre_is_a_midpoint" in r:
        cmp_bool("S4 %s centre_is_a_midpoint" % name, m["centre_is_a_midpoint"], r["centre_is_a_midpoint"])
    if "centre_half_distance" in r:
        dh = abs(m["centre_half_distance"] - r["centre_half_distance"])
        if dh > 1e-6:
            rec_key("S4 %s centre_half_distance" % name, m["centre_half_distance"], r["centre_half_distance"],
                    dh, 1e-6, False)
    else:
        rec_key("S4 %s centre_fits not quoted by the record (zero injection, m set to zero)" % name,
                m["centre_fits"], None, 0, "reported", True)
mine_far = sorted(n.replace("FAR_", "") for n in CENT["far_from_zero_list"])
rec_key("far_from_zero_list", mine_far, sorted(R4["far_from_zero_list"]), 0 if mine_far == sorted(
    R4["far_from_zero_list"]) else 1, "exact", mine_far == sorted(R4["far_from_zero_list"]))
mine_mid = sorted(CENT["centres_taken_as_midpoints"])
rec_mid = sorted(d.get("label") for d in R4["centres_taken_as_midpoints"])
rec_key("centres_taken_as_midpoints", mine_mid, rec_mid, 0 if mine_mid == rec_mid else 1, "exact",
        mine_mid == rec_mid)

# ---------------------------------------------------------------- C. the pseudo-experiments
pe_dir = os.path.join(REC, "parts")
for name, m in CENT["runs"].items():
    if not m["active"]:
        continue
    with np.load(os.path.join(D.OUT, "pe", name + ".npz")) as z:
        mine = {k: z[k] for k in z.files}
    files = sorted([f for f in os.listdir(pe_dir) if f.startswith("pe_" + name + "_")],
                   key=lambda f: int(f.rsplit("_", 2)[-2]))
    if not files:
        diffs.append({"what": "pe " + name, "mine": "present", "record": "absent"})
        continue
    parts = []
    for f in files:
        with np.load(os.path.join(pe_dir, f)) as z:
            parts.append({k: z[k] for k in z.files})
    per_file_arrays = ("b", "theta_hat", "chi2", "n_fits", "converged", "recomputed", "n_dropped", "err")
    rec_pe = {k: (np.concatenate([p[k] for p in parts], axis=0) if k in per_file_arrays else parts[0][k])
              for k in parts[0]}
    n = int(mine["b"].size)
    if rec_pe["b"].size != n:
        rec_key("pe %s number of pseudo-experiments" % name, n, int(rec_pe["b"].size), 1, "exact", False)
        continue
    d = float(np.max(np.abs(mine["theta_hat"] - rec_pe["theta_hat"]) / mine["err"]))
    rec_key("pe %s theta_hat (worst, in units of the error)" % name, None, None, d, 1e-6, d <= 1e-6)
    for key in ("chi2", "err"):
        d, err = rel(mine[key], rec_pe[key])
        ok = err is None and d <= 1e-9
        if not ok:
            rec_key("pe %s %s (worst relative)" % (name, key), None, None, d if err is None else None, 1e-9, ok)
    for key in ("n_fits", "n_dropped"):
        if not np.array_equal(mine[key], rec_pe[key]):
            rec_key("pe %s %s" % (name, key), "differs", "differs", 1, "exact", False)
    for key in ("converged", "recomputed"):
        if not np.array_equal(mine[key].astype(bool), rec_pe[key].astype(bool)):
            rec_key("pe %s %s" % (name, key), int(np.count_nonzero(mine[key])),
                    int(np.count_nonzero(rec_pe[key])), 1, "exact", False)
    p_mine = (mine["theta_hat"] - mine["m"]) / mine["err"]
    p_rec = (rec_pe["theta_hat"] - np.asarray(rec_pe["m"])) / rec_pe["err"]
    d = float(np.max(np.abs(p_mine - p_rec)))
    rec_key("pe %s pull (worst absolute, each side's own m and error)" % name, None, None, d, 1e-6, d <= 1e-6)

# ---------------------------------------------------------------- D. the verdict
V = json.load(open(os.path.join(D.OUT, "verdict.json"), encoding="utf-8"))["verdict_items"]
RV = json.load(open(os.path.join(REC, "S9_verdict.json"), encoding="utf-8"))
rvi, rkw = RV["verdict_items"], RV["kernel_world"]
s1 = json.load(open(os.path.join(D.OUT, "S1_known_answers.json"), encoding="utf-8"))
s2j = json.load(open(os.path.join(D.OUT, "S2_configs.json"), encoding="utf-8"))
mine_top = {"0_abcd": bool(s1["all_pass"]),
            "0_e": bool(V["0e_K_zero"]["pass"] and V["0e_S_zero"]["pass"]),
            "0_f": bool(s2j["configurations"]["K"]["known_answer_0f"]["pass"]),
            "criterion_1": bool(all(v["pass"] for v in V["criterion_1"].values())),
            "small_sample": bool(all(v["pass"] for v in V["small_sample_criterion_1"].values())),
            "far_from_zero": bool(all(v["pass"] for v in V["far_from_zero"].values())),
            "criterion_2": bool(V["criterion_2"]["pass"]),
            "criterion_3": bool(all(v["pass"] for v in V["criterion_3"].values()))}
for k, mine_bool in mine_top.items():
    cmp_bool("verdict item %s (top-level boolean)" % k, mine_bool, rvi.get(k))
for key in ("0e_K_zero", "0e_S_zero"):
    cmp_num("0(e) %s value" % key, V[key]["N_times_pbar_Rinv_pbar"], rkw[key]["value"], 1e-6)
    cmp_arr("0(e) %s mean pulls (worst)" % key, V[key]["pbar"], rkw[key]["mean_pull"], 1e-6)
    cmp_bool("0(e) %s pass" % key, V[key]["pass"], rkw[key].get("pass", True))
for pname, r in rkw["criterion_1"].items():
    mine = V["criterion_1"].get(pname)
    if mine is None or not isinstance(r, dict):
        continue
    cmp_num("criterion 1 %s mean" % pname, mine["mean"], r["mean"], 1e-6)
    cmp_num("criterion 1 %s signed mean" % pname, mine["mean_of_signed_pull"], r["signed_mean"], 1e-6)
    cmp_num("criterion 1 %s in1" % pname, mine["in1"], r["in1"], 0)
    cmp_num("criterion 1 %s in196" % pname, mine["in196"], r["in196"], 0)
    cmp_bool("criterion 1 %s pass" % pname, mine["pass"], r.get("pass", True))
small_r = rkw.get("small_sample", {})
if isinstance(small_r, dict):
    for pname, r in small_r.items():
        if pname == "0e_S_zero" or not isinstance(r, dict):
            continue
        mine = V["small_sample_criterion_1"].get(pname)
        if mine is None:
            continue
        cmp_num("small sample %s mean" % pname, mine["mean"], r["mean"], 1e-6)
        cmp_num("small sample %s signed mean" % pname, mine["mean_of_signed_pull"],
                r.get("signed_mean", r["mean"]), 1e-6)
        cmp_num("small sample %s in1" % pname, mine["in1"], r["in1"], 0)
        cmp_bool("small sample %s pass" % pname, mine["pass"], r.get("pass", True))
for pname, r in rkw["far_from_zero"].items():
    mine = V["far_from_zero"].get("FAR_" + pname)
    if mine is None or not isinstance(r, dict):
        continue
    cmp_num("far from zero %s mean" % pname, mine["mean"], r["mean"], 1e-6)
    cmp_num("far from zero %s in1" % pname, mine["in1"], r["in1"], 0)
    cmp_num("far from zero %s in196" % pname, mine["in196"], r["in196"], 0)
    cmp_bool("far from zero %s pass" % pname, mine["pass"], r.get("pass", True))
for pname, r in rkw["criterion_2"].items():
    mine = V["criterion_2"].get(pname)
    if mine is None or not isinstance(mine, dict) or not isinstance(r, dict):
        continue
    cmp_num("criterion 2 %s mean" % pname, mine["mean"], r["mean"], 1e-6)
    cmp_num("criterion 2 %s in1" % pname, mine["in1"], r["in1"], 0)
    cmp_bool("criterion 2 %s pass" % pname, mine["pass"], r.get("pass", True))
for gkey, name, ips in (("a", "BEY_a", (0, 6)), ("kappa", "BEY_kappa", (1, 7))):
    r = rkw["criterion_3"].get(gkey)
    mine = V["criterion_3"].get(name)
    if r is None or mine is None:
        continue
    cmp_num("criterion 3 %s not converged" % name, mine["non_converged"], r["not_converged"], 0)
    cmp_num("criterion 3 %s recomputed" % name, mine["recomputed"], r["recomputed"], 0)
    for ip in ips:
        par = D.NAMES[ip]
        if par in r and isinstance(r[par], dict) and par in mine["parameters"]:
            cmp_num("criterion 3 %s %s mean pull" % (name, par), mine["parameters"][par]["mean"],
                    r[par]["mean_pull"], 1e-6)
    cmp_bool("criterion 3 %s pass" % name, mine["pass"], r.get("pass", True))
T, RT = V["totals"], RV["totals"]
for key, short in (("non_converged", "not_converged"), ("recomputed", "recomputed")):
    same = T[key] == RT[short]
    rec_key("totals %s" % short, T[key], RT[short], 0 if same else 1, "exact", same)
rec_key("pseudo-experiments (this task ran %d; the record quotes the planned %d, which includes the four OOF "
        "runs of the follow-up)" % (T["pe_total"], R4["pseudo_experiments"]), T["pe_total"],
        R4["pseudo_experiments"], int(R4["pseudo_experiments"]) - int(T["pe_total"]), "exact",
        int(R4["pseudo_experiments"]) - int(T["pe_total"]) == 200)

# ---------------------------------------------------------------- the two readings of the full-simulation
# configuration, and the statistical relation of the pseudo-experiments
mine2 = json.load(open(os.path.join(D.OUT, "S2_configs.json"), encoding="utf-8"))
first = mine2.get("config_F_first_reading")
if first:
    rec_key("config F: my first reading (ref1/ref2, a table of its own) against the configuration 6.2 names",
            first["max_rel_diff_to_the_named_configuration"], 0.0, first["max_rel_diff_to_the_named_configuration"],
            1e-9, first["max_rel_diff_to_the_named_configuration"] <= 1e-9)
rec_key("config D: the record takes the bins of K (their note: 'the bins of K (see the comment in run_asm)'); "
        "this implementation builds the fourth table of 6.1 with the rule applied to the data sample size",
        MINE["D"]["n_stat"], rc["D"]["bins"], None, "reported", True)

chi2_rows = []
for name in ("K_zero", "S_zero"):
    with np.load(os.path.join(D.OUT, "pe", name + ".npz")) as z:
        mine = {k: z[k] for k in z.files}
    files = sorted([f for f in os.listdir(pe_dir) if f.startswith("pe_" + name + "_")],
                   key=lambda f: int(f.rsplit("_", 2)[-2]))
    parts = []
    for f in files:
        with np.load(os.path.join(pe_dir, f)) as z:
            parts.append({k: z[k] for k in z.files})
    per_file = ("b", "theta_hat", "chi2", "n_fits", "converged", "recomputed", "n_dropped", "err")
    rec_pe = {k: (np.concatenate([p[k] for p in parts], axis=0) if k in per_file else parts[0][k])
              for k in parts[0]}
    pm = (mine["theta_hat"] - mine["m"]) / mine["err"]
    pr = (rec_pe["theta_hat"] - np.asarray(rec_pe["m"])) / rec_pe["err"]
    d_mean = float(np.max(np.abs(pm.mean(axis=0) - pr.mean(axis=0))))
    d_sd = float(np.max(np.abs(pm.std(axis=0, ddof=1) - pr.std(axis=0, ddof=1))))
    n = int(mine["chi2"].size)
    d_chi2 = float(mine["chi2"].mean() - rec_pe["chi2"].mean())
    sd_chi2 = float(np.sqrt(2.0 * mine["chi2"].mean() / n))
    chi2_rows.append({"run": name, "n": n, "chi2_mean_mine": float(mine["chi2"].mean()),
                      "chi2_mean_record": float(rec_pe["chi2"].mean()),
                      "chi2_difference_in_its_own_sd": d_chi2 / sd_chi2,
                      "pull_mean_worst_absolute_difference": d_mean,
                      "pull_sd_worst_absolute_difference": d_sd,
                      "pull_sd_mine": float(np.mean(pm.std(axis=0, ddof=1))),
                      "pull_sd_record": float(np.mean(pr.std(axis=0, ddof=1)))})
    rec_key("statistical relation of the pseudo-experiments, %s: the worst difference of the mean pull between "
            "the two (different draws)" % name, d_mean, None, d_mean, "reported", True)
    rec_key("statistical relation of the pseudo-experiments, %s: the worst difference of the pull width" % name,
            d_sd, None, d_sd, "reported", True)
    rec_key("statistical relation of the pseudo-experiments, %s: the difference of the mean chi-square in "
            "units of its own statistical error" % name, float(mine["chi2"].mean()),
            float(rec_pe["chi2"].mean()), d_chi2 / sd_chi2, "reported (expected order 1)", True)

# ---------------------------------------------------------------- the summary
num_rows = [r for r in rows if isinstance(r["difference"], (int, float))]
out = {"tolerance": {"statistic_relative": 1e-9, "pull": 1e-6, "recovered_parameter_in_errors": 1e-6,
                     "boolean": "exact"},
       "n_compared": len(rows), "n_disagreements": len(diffs),
       "largest_difference": float(max(r["difference"] for r in num_rows)) if num_rows else None,
       "disagreements": diffs, "table": rows,
       "pseudo_experiment_statistics": chi2_rows,
       "note": "nothing was changed to close a disagreement; where the record's drawing code is not the frozen "
               "library's, the draws cannot be the same and only the statistics can be compared"}
with open(os.path.join(D.OUT, "GDRV2_comparison.json"), "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=1)
print("compared", len(rows), "disagreements", len(diffs))
c = collections.Counter()
for d in diffs:
    p = d["what"].split()
    c[p[0] + " " + (p[1] if len(p) > 1 else "")] += 1
print(dict(c))
for d in diffs[:30]:
    print("  DIFF", d["what"], "|", d["mine"], "|", d["record"], "|", d["difference"])





