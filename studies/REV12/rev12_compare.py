import sys, os, json
sys.stdout.reconfigure(encoding="utf-8")
OUT = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\REV12"
V = json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\G3-r\S9_verdict.json", encoding="utf-8"))
N = json.load(open(os.path.join(OUT, "REV12_numbers.json"), encoding="utf-8"))
PN = ["a_g0","kappa_g0","c_g0","s_g0","d_g0","eps_g0","a_g1","kappa_g1","c_g1","s_g1","d_g1","eps_g1"]
tot = 0; bad = []
def cmp(path, mine, theirs):
    global tot
    tot += 1
    if isinstance(mine, bool) or isinstance(theirs, bool) or isinstance(mine, int) and isinstance(theirs, int):
        ok = (mine == theirs)
    else:
        ok = abs(mine - theirs) <= 1e-9 or abs(mine - theirs) <= 1e-9 * max(abs(mine), abs(theirs))
    if not ok: bad.append((path, theirs, mine))
kw = V["kernel_world"]
cmp("kernel_world/0e_K_zero/value", N["e_K"], kw["0e_K_zero"]["value"]); cmp("kernel_world/0e_K_zero/pass", N["items"]["0e_K"], kw["0e_K_zero"]["pass"])
cmp("kernel_world/0e_S_zero/value", N["e_S"], kw["0e_S_zero"]["value"]); cmp("kernel_world/0e_S_zero/pass", N["items"]["0e_S"], kw["0e_S_zero"]["pass"])
for p in PN:
    a = N["crit1"][p]; b = kw["criterion_1"]["K_" + p]; q = "kernel_world/criterion_1/K_" + p + "/"
    for k_mine, k_th in [("mean","mean"),("smean","signed_mean"),("n1","in1"),("n196","in196"),("ok","pass")]:
        cmp(q + k_th, a[k_mine], b[k_th])
    cmp(q + "n", 200, b["n"])
for k, key in [("kappa_g0","S_kappa_g0"),("d_g0","S_d_g0")]:
    a = N["small"][k]; b = kw["criterion_1"][key]; q = "kernel_world/criterion_1/" + key + "/"
    for k_mine, k_th in [("mean","mean"),("smean","signed_mean"),("n1","in1"),("n196","in196"),("ok","pass")]:
        cmp(q + k_th, a[k_mine], b[k_th])
cmp("kernel_world/criterion_1/merged/in1", N["crit1_combined"], kw["criterion_1"]["merged"]["in1"])
cmp("kernel_world/criterion_1/merged/pass", N["crit1_combined_ok"], kw["criterion_1"]["merged"]["pass"])
for p, a in N["far"].items():
    b = kw["far_from_zero"][p[4:]]; q = "kernel_world/far_from_zero/" + p[4:] + "/"
    cmp(q + "mean", a["mean"], b["mean"]); cmp(q + "in1", a["n1"], b["in1"]); cmp(q + "in196", a["n196"], b["in196"]); cmp(q + "pass", a["ok"], b["pass"])
print("far_from_zero keys in verdict:", list(kw["far_from_zero"].keys()), "| mine:", list(N["far"].keys()))
for p in PN:
    a = N["crit2"][p]; b = kw["criterion_2"][p]; q = "kernel_world/criterion_2/" + p + "/"
    cmp(q + "mean", a["mean"], b["mean"]); cmp(q + "in1", a["n1"], b["in1"]); cmp(q + "in196", a["n196"], b["in196"]); cmp(q + "pass", a["ok"], b["pass"])
cmp("kernel_world/criterion_2/eps_g0_mean_of_the_recovered_value", N["crit2_eps_mean"], kw["criterion_2"]["eps_g0_mean_of_the_recovered_value"])
cmp("kernel_world/criterion_2/eps_g0_injected", N["crit2_eps_theta"], kw["criterion_2"]["eps_g0_injected"])
for key, run, pars in [("a","BEY_a",("a_g0","a_g1")), ("kappa","BEY_kappa",("kappa_g0","kappa_g1"))]:
    a = N["crit3"][run]; b = kw["criterion_3"][key]; q = "kernel_world/criterion_3/" + key + "/"
    cmp(q + "not_converged", a["nonconv"], b["not_converged"])
    cmp(q + pars[0] + "/mean_pull", a["means"][0], b[pars[0]]["mean_pull"]); cmp(q + pars[1] + "/mean_pull", a["means"][1], b[pars[1]]["mean_pull"])
    cmp(q + "pass", a["ok"], b["pass"])
    cmp(q + "n", 50, b["n"]);
cmp("kernel_world/criterion_3/a/recomputed", 50, kw["criterion_3"]["a"]["recomputed"]); cmp("kernel_world/criterion_3/kappa/recomputed", 50, kw["criterion_3"]["kappa"]["recomputed"])
c = kw["counts"]
cmp("kernel_world/counts/not_converged (sum)", N["nonconv"], sum(c["not_converged"].values()))
cmp("kernel_world/counts/recomputed (sum)", N["recomputed"], sum(c["recomputed"].values()))
cmp("kernel_world/counts/dropped (sum)", N["n_dropped"], sum(c["dropped"].values()))
cmp("totals/not_converged", N["nonconv"], V["totals"]["not_converged"]); cmp("totals/recomputed", N["recomputed"], V["totals"]["recomputed"])
cmp("totals/statistics_dropped", N["n_dropped"], V["totals"]["statistics_dropped"])
fs = V["full_simulation"]; c4 = fs["criterion_4"]
for r in N["crit4_rows"]:
    b = c4[r["inj"] + ":" + r["par"]]; q = "full_simulation/criterion_4/%s:%s/" % (r["inj"], r["par"])
    for km, kt in [("theta","theta_star"),("D","D"),("e","e"),("m","m"),("tol","tolerance"),("judged","judged"),("ok","pass")]:
        cmp(q + kt, r[km], b[kt])
cmp("full_simulation/criterion_4 (number of items)", N["crit4_items"], len(c4))
c5 = fs["criterion_5_reported_not_judged"]
for r in N["crit5"]:
    b = c5[r["par"]]; q = "full_simulation/criterion_5_reported_not_judged/" + r["par"] + "/"
    cmp(q + "mean", r["mean"], b["mean"]); cmp(q + "error", r["err"], b["error"]); cmp(q + "in_errors", r["ratio"], b["in_errors"]); cmp(q + "beyond_the_line", abs(r["ratio"]) > 5.68, b["beyond_the_line"])
cmp("full_simulation/criterion_5 (number of parameters)", len(N["crit5"]), len(c5))
print("full_simulation keys:", list(fs.keys()))
for f, run in zip("abcd", ["OOF_a","OOF_b","OOF_c","OOF_d"]):
    a = N["forms"][run]; b = V["forms"][f]; q = "forms/" + f + "/"
    cmp(q + "largest_mean_shift", a["max_off"], b["largest_mean_shift"]); cmp(q + "median_p", a["med_p"], b["median_p"])
    cmp(q + "n_p_below_0p05", a["n05"], b["n_p_below_0p05"]); cmp(q + "not_passed", a["fail"], b["not_passed"]); cmp(q + "n", 50, b["n"])
vi = V["verdict_items"]
cmp("verdict_items/0_e (K and S both)", N["items"]["0e_K"] and N["items"]["0e_S"], vi["0_e"])
cmp("verdict_items/criterion_1 (12 params + merged)", N["items"]["crit1_all_12"] and N["items"]["crit1_combined"], vi["criterion_1"])
cmp("verdict_items/small_sample", N["items"]["small_kappa_g0"] and N["items"]["small_d_g0"], vi["small_sample"])
cmp("verdict_items/far_from_zero", N["items"]["far_all"], vi["far_from_zero"]); cmp("verdict_items/criterion_2", N["items"]["crit2_all"], vi["criterion_2"])
cmp("verdict_items/criterion_3", N["items"]["crit3_both"], vi["criterion_3"]); cmp("verdict_items/criterion_4", N["items"]["crit4_judged_all"], vi["criterion_4"])
cmp("verdict_items/forms", N["items"]["forms_none_fail"], vi["forms"])
cmp("G3_passed", N["G3"], V["G3_passed"])
print("verdict_items keys not compared (outside my scope):", [k for k in vi if k in ("0_abcd", "0_f", "0_e_small_sample")])
print("compared:", tot, "| mismatches:", len(bad))
for p, th, mine in bad: print("MISMATCH", p, "verdict:", th, "mine:", mine)
