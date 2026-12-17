import sys, json, os

sys.stdout.reconfigure(encoding="utf-8")
ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
OUT = os.path.join(ROOT, "studies", "REV11")

mine = json.load(open(os.path.join(OUT, "REV11_numbers.json"), encoding="utf-8"))
theirs = json.load(open(os.path.join(ROOT, "studies", "G3-r", "S9_verdict.json"),
                       encoding="utf-8"))

rows = []
missing = []

def add(key, a, b, kind="num"):
    if isinstance(a, list) and isinstance(b, list):
        ok = len(a) == len(b) and all(
            (abs(float(x) - float(y)) <= 1e-9) for x, y in zip(a, b))
        rows.append((key, a, b, ok, kind))
        return
    if isinstance(a, bool) or isinstance(b, bool):
        ok = (bool(a) == bool(b)) and isinstance(a, bool) == isinstance(b, bool)
    elif isinstance(a, int) and isinstance(b, int):
        ok = a == b
    else:
        x = float(a); y = float(b)
        d = abs(x - y)
        ok = (d <= 1e-9) or (d / max(abs(x), 1e-300) <= 1e-9)
    rows.append((key, a, b, ok, kind))

def need(obj, key):
    if isinstance(obj, dict) and key in obj:
        return True
    missing.append(key)
    return False

kw = theirs["kernel_world"]
M0 = mine["criterion0e"]
for name, mkey in (("0e_K_zero", "K_zero"), ("0e_S_zero", "S_zero")):
    t = kw[name]; m = M0[mkey]
    add("kernel_world/{}/value".format(name), t["value"], m["quantity"])
    add("kernel_world/{}/n".format(name), t["n"], m["N"])
    add("kernel_world/{}/pass".format(name), t["pass"], m["pass"])
    add("kernel_world/{}/limit vs task line".format(name), t["limit"], 29.8, "line")

rowmap = mine["criterion1"]["rows"]
for name, t in kw["criterion_1"].items():
    if name == "merged":
        add("kernel_world/criterion_1/merged/in1", t["in1"], mine["criterion1"]["combined_n1"])
        add("kernel_world/criterion_1/merged/pass", t["pass"], mine["criterion1"]["combined_pass"])
        add("kernel_world/criterion_1/merged/limits vs task line", t["limits"], [1541, 1734], "line")
        continue
    m = rowmap[name[2:] if name.startswith("K_") else name]
    add("kernel_world/criterion_1/{}/mean".format(name), t["mean"], m["mean"])
    add("kernel_world/criterion_1/{}/signed_mean".format(name), t["signed_mean"], m["signed_mean"])
    add("kernel_world/criterion_1/{}/in1".format(name), t["in1"], m["n1"])
    add("kernel_world/criterion_1/{}/in196".format(name), t["in196"], m["n196"])
    add("kernel_world/criterion_1/{}/pass".format(name), t["pass"], m["pass"])
    missing.append("kernel_world/criterion_1/{}/n (not stored)".format(name))

farm = mine["far"]
for p, t in kw["far_from_zero"].items():
    m = farm["FAR_" + p]
    add("kernel_world/far_from_zero/{}/mean".format(p), t["mean"], m["mean"])
    add("kernel_world/far_from_zero/{}/in1".format(p), t["in1"], m["n1"])
    add("kernel_world/far_from_zero/{}/in196".format(p), t["in196"], m["n196"])
    add("kernel_world/far_from_zero/{}/pass".format(p), t["pass"], m["pass"])

for p, t in kw["criterion_2"].items():
    if p in ("eps_g0_mean_of_the_recovered_value", "eps_g0_injected"):
        continue
    m = mine["criterion2"]["rows"][p]
    add("kernel_world/criterion_2/{}/mean".format(p), t["mean"], m["mean"])
    add("kernel_world/criterion_2/{}/in1".format(p), t["in1"], m["n1"])
    add("kernel_world/criterion_2/{}/in196".format(p), t["in196"], m["n196"])
    add("kernel_world/criterion_2/{}/pass".format(p), t["pass"], m["pass"])
add("kernel_world/criterion_2/eps_g0_mean_of_the_recovered_value",
    kw["criterion_2"]["eps_g0_mean_of_the_recovered_value"], mine["criterion2"]["eps_g0_mean"])
add("kernel_world/criterion_2/eps_g0_injected",
    kw["criterion_2"]["eps_g0_injected"], mine["criterion2"]["eps_g0_injected"])

rec = dict(mine["counts"]["rec_runs"])
for tag, t in kw["criterion_3"].items():
    run = "BEY_" + tag
    for p, tt in t.items():
        if isinstance(tt, dict):
            add("kernel_world/criterion_3/{}/{}/mean_pull".format(tag, p), tt["mean_pull"],
                dict(mine["criterion3"]["rows"][run]["means"])[p])
            add("kernel_world/criterion_3/{}/{}/pass".format(tag, p), tt["pass"], True)
    add("kernel_world/criterion_3/{}/not_converged".format(tag), t["not_converged"],
        mine["criterion3"]["rows"][run]["converged_false"])
    add("kernel_world/criterion_3/{}/recomputed".format(tag), t["recomputed"], rec.get(run, 0))
    add("kernel_world/criterion_3/{}/pass".format(tag), t["pass"],
        mine["criterion3"]["rows"][run]["pass"])

add("totals/not_converged", theirs["totals"]["not_converged"], mine["counts"]["conv_false"])
add("totals/recomputed", theirs["totals"]["recomputed"], mine["counts"]["rec_true"])
add("totals/statistics_dropped", theirs["totals"]["statistics_dropped"], mine["counts"]["dropped"])

c4 = mine["criterion4"]["items"]
for name, t in theirs["full_simulation"]["criterion_4"].items():
    inj, par = name.split(":")
    it = [x for x in c4 if x["inj"] == inj and x["param"] == par][0]
    add("full_simulation/criterion_4/{}/theta_star".format(name), t["theta_star"], it["theta_star"])
    add("full_simulation/criterion_4/{}/D".format(name), t["D"], it["D"])
    add("full_simulation/criterion_4/{}/e".format(name), t["e"], it["e"])
    add("full_simulation/criterion_4/{}/m".format(name), t["m"], it["m"])
    add("full_simulation/criterion_4/{}/tolerance".format(name), t["tolerance"], it["tol"])
    add("full_simulation/criterion_4/{}/judged".format(name), t["judged"], it["judged"])
    if it["judged"]:
        add("full_simulation/criterion_4/{}/pass".format(name), t["pass"], it["pass"])

for p, t in theirs["full_simulation"]["criterion_5_reported_not_judged"].items():
    m = mine["criterion5"]["rows"][p]
    add("full_simulation/criterion_5/{}/mean".format(p), t["mean"], m["mean"])
    add("full_simulation/criterion_5/{}/error".format(p), t["error"], m["err"])
    add("full_simulation/criterion_5/{}/in_errors".format(p), t["in_errors"], m["ratio"])
    add("full_simulation/criterion_5/{}/beyond_the_line (from my ratio)".format(p),
        t["beyond_the_line"], bool(abs(m["ratio"]) > 5.68), "derived")

formmap = {"a": "OOF_a", "b": "OOF_b", "c": "OOF_c", "d": "OOF_d"}
for tag, run in formmap.items():
    t = theirs["forms"][tag]; m = mine["forms"]["rows"][run]
    add("forms/{}/largest_mean_shift (|mine|)".format(tag), abs(t["largest_mean_shift"]),
        abs(m["max_abs_offset"]))
    add("forms/{}/median_p".format(tag), t["median_p"], m["median_p"])
    add("forms/{}/n_p_below_0p05".format(tag), t["n_p_below_0p05"], m["n_below_005"])
    add("forms/{}/not_passed".format(tag), t["not_passed"], m["fail"])

vi = theirs["verdict_items"]
vmap = {"0_e": ("criterion0e_K",), "0_e_small_sample": ("criterion0e_S",),
        "criterion_1": ("criterion1",), "small_sample": ("small_sample",),
        "far_from_zero": ("far_from_zero",), "criterion_2": ("criterion2",),
        "criterion_3": ("criterion3",), "criterion_4": ("criterion4",),
        "forms": ("forms",)}
for k, t in vi.items():
    if k in vmap:
        add("verdict_items/" + k, t, mine["verdict"]["items"][vmap[k][0]])
add("G3_passed", theirs["G3_passed"], mine["verdict"]["G3_passed"])

nok = sum(1 for r in rows if r[3])
nbad = len(rows) - nok
print("与原判定文件比了 {} 个数/真假：一致 {}，不一致 {}".format(len(rows), nok, nbad))
for key, a, b, ok, kind in rows:
    print("  {:<5s} {:<62s} theirs={!r:<24.24} mine={!r:<24.24}".format(
        "OK" if ok else "DIFF", key + (" [" + kind + "]" if kind != "num" else ""), a, b))
if missing:
    print("\n判定文件里有、我的结果文件里没有、因而没有比的项（{} 条）：".format(len(missing)))
    for x in missing:
        print("  -", x)
print("\n不一致：", nbad)
print("判定文件里我没有核对过的键："
      "verdict_items/0_abcd、verdict_items/0_f、judged_with_the_lines_of_the_task、"
      "seeds_of_the_task、kernel_world/*/mean_pull 列表、kernel_world/counts 下各运行的逐项计数、"
      "full_simulation/not_converged、full_simulation/recomputed、forms/*/amplitude、"
      "forms/*/mean_shift、forms/*/noise_free_shift、forms/*/n")
