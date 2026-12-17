# -*- coding: utf-8 -*-
"""S5: the judging with the lines of the frozen text only (README section 4, S5)."""
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import driver as D

with open(os.path.join(D.OUT, "centres.json"), encoding="utf-8") as fh:
    CENT = json.load(fh)
RUNS = CENT["runs"]
D.setup()
CFG = {}


def config_of(name):
    c = RUNS[name]["config"]
    if c not in CFG:
        CFG[c] = D.build(c)
    return CFG[c]


def load(name):
    with np.load(os.path.join(D.OUT, "pe", name + ".npz")) as z:
        return {k: z[k] for k in z.files}


def pulls(name):
    z = load(name)
    th = np.asarray(RUNS[name]["theta"])
    m = np.asarray(RUNS[name]["m"])
    return (z["theta_hat"] - m) / z["err"], z


LINES = {"200": {"mean": 0.30, "in1": [108, 163], "in196": 175},
         "50": {"mean": 0.60, "in1": [20, 47], "in196": 39}}
ITEMS = {}


def three_lines(p, n, tag):
    ln = LINES[str(n)]
    c1 = int(np.count_nonzero(np.abs(p) <= 1.0))
    c196 = int(np.count_nonzero(np.abs(p) <= 1.96))
    ok = bool(abs(float(np.mean(p))) <= ln["mean"] and ln["in1"][0] <= c1 <= ln["in1"][1] and c196 >= ln["in196"])
    return {"n": int(n), "mean": float(np.mean(p)), "in1": c1, "in196": c196, "lines": ln, "pass": ok,
            "tag": tag}


# ---------------------------------------------------------------- 0(e) of 6.6
for zero, cfgname in (("K_zero", "K"), ("S_zero", "S")):
    p, z = pulls(zero)
    pbar = p.mean(axis=0)
    V = CFG.setdefault(cfgname, D.build(cfgname))["alg"]["V_tot"]
    R = V / np.sqrt(np.outer(np.diag(V), np.diag(V)))
    N = p.shape[0]
    q = float(N * pbar @ np.linalg.solve(R, pbar))
    ITEMS["0e_" + zero] = {"N_times_pbar_Rinv_pbar": q, "limit": 29.8, "N": int(N),
                           "pbar": pbar.tolist(), "pass": bool(q <= 29.8)}
    print("0(e)", zero, "N pbar R^-1 pbar =", round(q, 3), "pass", q <= 29.8)

# ---------------------------------------------------------------- criterion 1 (each parameter, 200 pulls)
merged = []
crit1 = {}
for ip, pname in enumerate(D.NAMES):
    rs = [nm for nm in RUNS if nm.startswith("K_") and not nm.startswith("K_zero")
          and nm.split("_")[1] + "_" + nm.split("_")[2] == pname]
    rs = sorted(rs, key=lambda nm: int(nm.split("_")[-1]))
    if len(rs) != 4:
        print("parameter", pname, "has runs", rs)
        continue
    P, S = [], []
    for nm in rs:
        p, z = pulls(nm)
        P.append(p[:, ip])
        S.append(np.sign(RUNS[nm]["theta"][ip]) * p[:, ip])
    P, S = np.concatenate(P), np.concatenate(S)
    merged.append(P)
    c1 = int(np.count_nonzero(np.abs(P) <= 1.0))
    c196 = int(np.count_nonzero(np.abs(P) <= 1.96))
    ok = bool(abs(float(P.mean())) <= 0.30 and abs(float(S.mean())) <= 0.30
              and 108 <= c1 <= 163 and c196 >= 175)
    crit1[pname] = {"mean": float(P.mean()), "mean_of_signed_pull": float(S.mean()), "in1": c1, "in196": c196,
                    "n": int(P.size), "runs": rs, "pass": ok}
    print("crit1 %-9s mean %+.3f signed %+.3f in1 %3d in196 %3d  pass %d" %
          (pname, P.mean(), S.mean(), c1, c196, ok))
ITEMS["criterion_1"] = crit1
merged = np.concatenate(merged)
mi = int(np.count_nonzero(np.abs(merged) <= 1.0))
ITEMS["criterion_1_merged"] = {"n": int(merged.size), "in1": mi, "range": [1541, 1734],
                               "pass": bool(1541 <= mi <= 1734)}
print("crit1 merged:", merged.size, "in +-1:", mi, "pass", 1541 <= mi <= 1734)

# ---------------------------------------------------------------- small sample (criterion 1 on 200 pulls)
small = {}
for pname in ("kappa_g0", "d_g0"):
    ip = D.NAMES.index(pname)
    rs = sorted([nm for nm in RUNS if nm.startswith("S_") and not nm.startswith("S_zero") and pname in nm],
                key=lambda nm: int(nm.split("_")[-1]))
    P, S = [], []
    for nm in rs:
        p, z = pulls(nm)
        P.append(p[:, ip])
        S.append(np.sign(RUNS[nm]["theta"][ip]) * p[:, ip])
    P, S = np.concatenate(P), np.concatenate(S)
    small[pname] = {"runs": rs, "mean": float(P.mean()), "mean_of_signed_pull": float(S.mean()),
                    "in1": int(np.count_nonzero(np.abs(P) <= 1.0)),
                    "in196": int(np.count_nonzero(np.abs(P) <= 1.96)), "n": int(P.size),
                    "pass": bool(abs(P.mean()) <= 0.30 and abs(S.mean()) <= 0.30
                                 and 108 <= np.count_nonzero(np.abs(P) <= 1.0) <= 163
                                 and np.count_nonzero(np.abs(P) <= 1.96) >= 175)}
    print("small %-9s mean %+.3f signed %+.3f in1 %d" % (pname, P.mean(), S.mean(),
                                                         np.count_nonzero(np.abs(P) <= 1.0)))
ITEMS["small_sample_criterion_1"] = small

# ---------------------------------------------------------------- far from zero
far = {}
for nm in CENT["far_from_zero_list"]:
    ip = RUNS[nm]["theta"].index(max(RUNS[nm]["theta"], key=abs))
    p, z = pulls(nm)
    far[nm] = three_lines(p[:, ip], p.shape[0], "far from zero, the injected parameter " + D.NAMES[ip])
    print("far", nm, "mean %+.3f in1 %d pass %d" % (far[nm]["mean"], far[nm]["in1"], far[nm]["pass"]))
ITEMS["far_from_zero"] = far

# ---------------------------------------------------------------- criterion 2 (the Z alone, eps at one prior width)
p, z = pulls("Z_eps_g0_prior")
crit2 = {}
for ip, pname in enumerate(D.NAMES):
    crit2[pname] = three_lines(p[:, ip], p.shape[0], "criterion 2, parameter " + pname)
crit2["eps_g0_recovery_mean"] = float(np.mean(z["theta_hat"][:, 5]))
crit2["pass"] = bool(all(crit2[n]["pass"] for n in D.NAMES))
ITEMS["criterion_2"] = crit2
print("crit2 pass", crit2["pass"], {n: round(crit2[n]["mean"], 3) for n in D.NAMES})

# ---------------------------------------------------------------- criterion 3 (beyond the prior)
crit3 = {}
for nm, ips in (("BEY_a", (0, 6)), ("BEY_kappa", (1, 7))):
    p, z = pulls(nm)
    rec = {"runs": nm, "parameters": {}}
    for ip in ips:
        rec["parameters"][D.NAMES[ip]] = three_lines(p[:, ip], p.shape[0], "criterion 3, " + D.NAMES[ip])
    rec["non_converged"] = int(np.count_nonzero(~z["converged"]))
    rec["recomputed"] = int(np.count_nonzero(z["recomputed"]))
    rec["pass"] = bool(all(rec["parameters"][D.NAMES[ip]]["pass"] for ip in ips) and rec["non_converged"] <= 5)
    crit3[nm] = rec
    print("crit3", nm, "non-converged", rec["non_converged"], "pass", rec["pass"])
ITEMS["criterion_3"] = crit3

# ---------------------------------------------------------------- totals
tot = {"pe_total": 0, "non_converged": 0, "recomputed": 0, "by_class": {}, "time_s": 0.0}
classes = {}
for nm, rec in RUNS.items():
    if not rec["active"]:
        continue
    try:
        z = load(nm)
    except FileNotFoundError:
        continue
    cls = ("K_zero" if nm == "K_zero" else "S_zero" if nm == "S_zero"
           else "criterion_1" if nm.startswith("K_") else "small_sample" if nm.startswith("S_")
           else "far_from_zero" if nm.startswith("FAR") else "criterion_2" if nm.startswith("Z_")
           else "criterion_3")
    c = classes.setdefault(cls, {"runs": 0, "pe": 0, "non_converged": 0, "recomputed": 0, "fits": 0, "time_s": 0.0})
    c["runs"] += 1
    c["pe"] += int(z["b"].size)
    c["non_converged"] += int(np.count_nonzero(~z["converged"]))
    c["recomputed"] += int(np.count_nonzero(z["recomputed"]))
    tot["pe_total"] += int(z["b"].size)
    tot["non_converged"] += int(np.count_nonzero(~z["converged"]))
    tot["recomputed"] += int(np.count_nonzero(z["recomputed"]))
    if "time" in z:
        c["time_s"] += float(np.sum(z["time"]))
        tot["time_s"] += float(np.sum(z["time"]))
tot["by_class"] = classes
ITEMS["totals"] = tot
print("totals", json.dumps(tot, indent=1)[:600])

missing = [nm for nm, rec in RUNS.items() if rec["active"] and not os.path.exists(os.path.join(D.OUT, "pe", nm + ".npz"))]
out = {"verdict_items": ITEMS, "missing_runs": missing,
       "out_of_scope": ["criterion 4 and the four out-of-family forms (the runs OOF_*), and everything of the "
                        "full-simulation world: a follow-up task; not computed, not invented here",
                        "6.6 item 0(g) (only reported, needs the FND6b numbers; not part of this task)",
                        "6.6 item 0(f) is in S2_configs.json",
                        "6.6 items 0(a) to 0(d) are in S1_known_answers.json"],
       "lines": LINES}
with open(os.path.join(D.OUT, "verdict.json"), "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=1)
print("wrote verdict.json; missing runs", missing)
