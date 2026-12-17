# REV2: independent recomputation of the IDN-B4 readings.
# Reads only studies/IDN-B4/S2_runs.json.
import sys
import json
import math

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
from scipy import stats

ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
SRC = ROOT + r"\studies\IDN-B4\S2_runs.json"

CL = 0.997
IMPORTANT_W = 0.033
IMPORTANT_C = 0.066
UNPAIRED = ["swd", "w1_hl", "w1_hl+anc"]
PROBE_KEYS = ["med_m", "s68_m", "mcos", "msin", "asym_pt"]


def fnum(x):
    if x is None:
        return "null"
    return format(float(x), ".10g")


def is_finite_num(x):
    if x is None:
        return False
    try:
        v = float(x)
    except (TypeError, ValueError):
        return False
    return math.isfinite(v)


def readings(run):
    """All sample-only readings of one training: list of (key, value)."""
    out = []
    for k, v in run.get("loss_t", {}).items():
        if v is not None and is_finite_num(v):
            out.append(("loss_t." + k, float(v)))
    for k in PROBE_KEYS:
        v = run.get("probe_z", {}).get(k)
        if v is not None and is_finite_num(v):
            out.append(("probe_z." + k, float(v)))
    return out


def max_abs_z(run):
    rd = readings(run)
    if not rd:
        return None, None
    best = max(rd, key=lambda kv: abs(kv[1]))
    return abs(best[1]), best[0]


def sample_pass(run):
    """Sample check: max|z| <= t quantile (19 dof) at 1-(1-0.997)/n/2."""
    rd = readings(run)
    n = len(rd)
    if n == 0:
        return False, n, None, None
    m = max(abs(v) for _, v in rd)
    p = 1.0 - (1.0 - CL) / n / 2.0
    line = float(stats.t.ppf(p, 19))
    t = run.get("test", {})
    if not (is_finite_num(t.get("width_ratio")) and is_finite_num(t.get("corr_pm"))):
        return False, n, m, line
    return (m <= line), n, m, line


def mean_sd(vals, ddof):
    a = np.asarray(vals, dtype=float)
    if a.size < 1 + ddof:
        return float(np.mean(a)) if a.size else float("nan"), float("nan")
    return float(np.mean(a)), float(np.std(a, ddof=ddof))


def welch(a, b):
    """Welch comparison of group a (unpaired passes) vs b (reference)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    na, nb = a.size, b.size
    ma, mb = float(np.mean(a)), float(np.mean(b))
    va, vb = float(np.var(a, ddof=1)), float(np.var(b, ddof=1))
    se2 = va / na + vb / nb
    denom = (va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1)
    dof = se2 ** 2 / denom
    tc = float(stats.t.ppf(1.0 - (1.0 - CL) / 2.0, dof))
    diff = ma - mb
    half = tc * math.sqrt(se2)
    return ma, mb, diff, half, dof, tc


def judge(diff, half, important):
    if abs(diff) > half and abs(diff) > important:
        return "different"
    if abs(diff) + half < important:
        return "same"
    return "undetermined"


def main():
    with open(SRC, "r", encoding="utf-8") as f:
        data = json.load(f)
    runs = data["runs"]

    def group(arch, tr):
        return [r for r in runs if r["arch"] == arch and r["training"] == tr]

    archs = sorted({r["arch"] for r in runs})
    trainings = sorted({r["training"] for r in runs})

    print("=== (i) overview ===")
    print("total trainings:", len(runs))
    for a in archs:
        for t in trainings:
            g = group(a, t)
            if g:
                print("group", a, t, "n =", len(g))
    seeds = sorted({r["seed"] for r in runs})
    print("seeds:", seeds)
    print("steps values:", sorted({r["steps"] for r in runs}))
    print("max n_invalid:", max(r["n_invalid"] for r in runs))
    print("sum seconds:", format(math.fsum(r["seconds"] for r in runs), ".10g"))

    print()
    print("=== (ii) per (arch, training): 10-seed stats ===")
    header = ("arch", "training", "wr_mean", "wr_sd_n", "wr_sd_n1", "corr_mean",
              "mwr_mean", "maxZ_median", "maxZ_max", "n_pass", "n_wr_null?", "n_corr_null?")
    print("\t".join(header))
    grp_pass = {}
    grp_passvals = {}
    for a in archs:
        for t in trainings:
            g = group(a, t)
            if not g:
                continue
            pas = [r for r in g if sample_pass(r)[0]]
            grp_pass[(a, t)] = pas
            grp_passvals[(a, t)] = {k: [float(r["test"][k]) for r in pas] for k in ("width_ratio", "corr_pm")}
            wrs = [float(r["test"]["width_ratio"]) for r in g]
            cors = [float(r["test"]["corr_pm"]) for r in g]
            mwrs = [float(r["test"]["mass_width_ratio"]) for r in g]
            mz = [max_abs_z(r)[0] for r in g]
            m1, s0 = mean_sd(wrs, 0)
            _, s1 = mean_sd(wrs, 1)
            mc, _ = mean_sd(cors, 0)
            mm, _ = mean_sd(mwrs, 0)
            nnull_wr = sum(1 for r in g if not is_finite_num(r["test"].get("width_ratio")))
            nnull_c = sum(1 for r in g if not is_finite_num(r["test"].get("corr_pm")))
            print("\t".join([a, t, fnum(m1), fnum(s0), fnum(s1), fnum(mc), fnum(mm),
                             fnum(float(np.median(mz))), fnum(max(mz)), str(len(pas)),
                             str(nnull_wr), str(nnull_c)]))

    print()
    print("=== (iii) 15 unpaired groups vs paired reference ===")
    hdr = ("arch", "training", "n_pass", "n_ref", "verdict",
           "wr_mean_unp", "wr_mean_ref", "wr_diff", "wr_half", "wr_dof", "wr_judge",
           "c_mean_unp", "c_mean_ref", "c_diff", "c_half", "c_dof", "c_judge")
    print("\t".join(hdr))
    verdicts = {}
    for a in archs:
        for t in UNPAIRED:
            if not group(a, t):
                continue
            pas = grp_pass[(a, t)]
            ref = group(a, "paired")
            n_pass = len(pas)
            if n_pass < 3:
                print("\t".join([a, t, str(n_pass), str(len(ref)), "not_a_test"] +
                                ["-"] * 12))
                verdicts[(a, t)] = "not_a_test"
                continue
            row = [a, t, str(n_pass), str(len(ref))]
            judg = []
            det = []
            for key, imp, tag in (("width_ratio", IMPORTANT_W, "wr"), ("corr_pm", IMPORTANT_C, "c")):
                ua = grp_passvals[(a, t)][key]
                rb = [float(r["test"][key]) for r in ref]
                ma, mb, diff, half, dof, _ = welch(ua, rb)
                j = judge(diff, half, imp)
                judg.append(j)
                row_b = [fnum(ma), fnum(mb), fnum(diff), fnum(half), fnum(dof), j]
                row.append(row_b)
            wr_row = row[4]
            c_row = row[5]
            if "different" in judg:
                v = "response_not_found"
            elif all(j == "same" for j in judg):
                v = "response_found"
            else:
                v = "undetermined"
            print("\t".join(row[0:4] + [v] + wr_row + c_row))
            verdicts[(a, t)] = v

    print()
    print("=== (iv) w1_hl trainings: key of the largest |reading| ===")
    from collections import Counter
    cnt = Counter()
    for r in [r for r in runs if r["training"] == "w1_hl"]:
        m, k = max_abs_z(r)
        cnt[k] += 1
    n_w1 = sum(1 for r in runs if r["training"] == "w1_hl")
    print("n w1_hl trainings:", n_w1)
    for k, v in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0])):
        print("  ", k, v)

    print()
    print("=== (v) bar/end width ratios, paired and w1_hl+anc ===")
    print("\t".join(["arch", "training", "field", "mean", "sd_n1"]))
    for a in archs:
        for t in ("paired", "w1_hl+anc"):
            g = group(a, t)
            if not g:
                continue
            for f in ("width_ratio_pos_bar", "width_ratio_neg_bar", "width_ratio_pos_end", "width_ratio_neg_end"):
                vals = [float(r["test"][f]) for r in g if is_finite_num(r["test"].get(f))]
                m, s = mean_sd(vals, 1)
                print("\t".join([a, t, f, fnum(m), fnum(s)]))

    print()
    print("=== (vi) mean |loss_t.w1_pt_pos|, paired and w1_hl+anc ===")
    for a in archs:
        for t in ("paired", "w1_hl+anc"):
            g = group(a, t)
            if not g:
                continue
            vals = [abs(float(r["loss_t"]["w1_pt_pos"])) for r in g if is_finite_num(r["loss_t"].get("w1_pt_pos"))]
            print("\t".join([a, t, str(len(vals)), fnum(float(np.mean(vals)))]))

    print()
    print("=== (vii) flow_m w1_hl+anc width_ratio min/max ===")
    g = group("flow_m", "w1_hl+anc")
    vals = [float(r["test"]["width_ratio"]) for r in g]
    print("min", fnum(min(vals)), "max", fnum(max(vals)), "n", len(vals))

    print()
    print("=== (viii) sd(unpaired) / sd(paired) per arch, all 3 unpaired trainings ===")
    ratios = []
    for a in archs:
        ref = [float(r["test"]["width_ratio"]) for r in group(a, "paired")]
        if len(ref) < 2:
            continue
        _, sd_ref = mean_sd(ref, 1)
        for t in UNPAIRED:
            g = group(a, t)
            if len(g) < 2:
                continue
            vals = [float(r["test"]["width_ratio"]) for r in g]
            _, sd_u = mean_sd(vals, 1)
            ratios.append((sd_u / sd_ref, a, t, sd_u, sd_ref))
    ratios.sort(key=lambda x: -x[0])
    for r in ratios:
        print("\t".join([fnum(r[0]), r[1], r[2], fnum(r[3]), fnum(r[4])]))

    print()
    print("=== extras for cross-check ===")
    print("-- significance of width_ratio/corr shifts in units of half-width (unpaired passes vs paired) --")
    for a in archs:
        for t in UNPAIRED:
            if not group(a, t) or len(grp_pass[(a, t)]) < 3:
                continue
            ref = group(a, "paired")
            for key in ("width_ratio", "corr_pm"):
                ua = grp_passvals[(a, t)][key]
                rb = [float(r["test"][key]) for r in ref]
                ma, mb, diff, half, dof, tc = welch(ua, rb)
                se = half / tc
                print("\t".join(["sig", a, t, key, fnum(diff), fnum(se),
                                 fnum(abs(diff) / se), fnum(half)]))
    print("-- per-seed width_ratio for flow_m w1_hl+anc --")
    for r in sorted(group("flow_m", "w1_hl+anc"), key=lambda r: r["seed"]):
        print("\t".join(["seed", str(r["seed"]), fnum(r["test"]["width_ratio"]),
                         fnum(r["test"]["corr_pm"]), "pass" if sample_pass(r)[0] else "fail"]))
    print("-- number of finite loss_t readings per training (distribution) --")
    print(sorted({len([1 for v in r["loss_t"].values() if v is not None]) for r in runs}))
    print("-- n readings per training (loss_t + probe) distribution --")
    print(sorted({len(readings(r)) for r in runs}))
    print("-- max|z| and line per training type --")
    for t in trainings:
        g = [r for r in runs if r["training"] == t]
        lines = sorted({fnum(sample_pass(r)[3]) for r in g})
        mz = [max_abs_z(r)[0] for r in g]
        print("\t".join([t, str(len(g)), "median_maxZ", fnum(float(np.median(mz))),
                         "max", fnum(max(mz)), "lines", ",".join(lines),
                         "npass", str(sum(1 for r in g if sample_pass(r)[0]))]))
    print("-- probe_z means per (arch, training) --")
    for a in archs:
        for t in trainings:
            g = group(a, t)
            if not g:
                continue
            row = [a, t]
            for k in PROBE_KEYS:
                vals = [float(r["probe_z"][k]) for r in g if is_finite_num(r["probe_z"].get(k))]
                row.append(k + "=" + fnum(float(np.mean(vals))))
            print("\t".join(row))


main()
