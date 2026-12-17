"""
REV10: independent recomputation of the IDN-S1 and IDN-B6 readings.

Reads only the four JSON files listed in the task book.
Writes nothing; prints everything to stdout.
"""
import sys
import json
import math

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
from scipy import stats

ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
F_S3 = ROOT + r"\studies\IDN-S1\S3_models.json"
F_S2 = ROOT + r"\studies\IDN-S1\S2_injections.json"
F_B6P = ROOT + r"\studies\IDN-B6\S2_paired_runs.json"
F_B6U = ROOT + r"\studies\IDN-B6\S4_unpaired_runs.json"

ALPHA = 0.997
DF = 19
GROUP_ALPHA = 0.003


# ---------------------------------------------------------------- helpers
def line_value(alpha=ALPHA, m=16, df=DF):
    """Student-t quantile at 1 - (1-alpha)/m/2."""
    p = 1.0 - (1.0 - alpha) / m / 2.0
    return float(stats.t.ppf(p, df))


def binomial_verdict(n, k, kind, alpha=GROUP_ALPHA):
    """kind='ge' for 'seen' test (P(X>=k)); kind='le' for success test."""
    if kind == "ge":
        p_ge = stats.binom.sf(k - 1, n, 0.5)  # P(X >= k)
        p_le = stats.binom.cdf(k, n, 0.5)     # P(X <= k)
        if p_ge < alpha:
            return "seen", p_ge, p_le
        if p_le < alpha:
            return "not_seen", p_ge, p_le
        return "undetermined", p_ge, p_le
    else:  # success count
        p_le = stats.binom.cdf(k, n, 0.5)
        p_ge = stats.binom.sf(k - 1, n, 0.5)
        if p_le < alpha:
            return "response_not_found", p_le, p_ge
        if p_ge < alpha:
            return "response_found", p_le, p_ge
        return "undetermined", p_le, p_ge


def family_of(key):
    if key.startswith("pmc_"):
        return "A2"
    if key.startswith("pm_"):
        return "A"
    if key.startswith("w1pt_"):
        return "B"
    if key.startswith("mw_"):
        return "C"
    return "?"


def make_band(grids, n, cells=None):
    """Return (centers, stds, halfwidths) for 4 cells from n runs' 4 values."""
    t = stats.t.ppf(1.0 - (1.0 - ALPHA) / 4.0 / 2.0, n - 1)
    F = t * math.sqrt(1.0 + 1.0 / double_safe(n))
    centers, stds, hws = {}, {}, {}
    for c in cells:
        v = np.asarray([r[c] for r in grids], dtype=float)
        ctr = float(np.mean(v))
        sd = float(np.std(v, ddof=1))
        centers[c] = ctr
        stds[c] = sd
        hws[c] = 0.033 + F * sd
    return centers, stds, hws, F


def double_safe(n):
    return n


def in_band(vals, centers, hws):
    for c in centers:
        x = vals[c]
        if x is None or not math.isfinite(x):
            return False
        if abs(x - centers[c]) > hws[c]:
            return False
    return True


def fmt(x):
    return "null" if x is None else "{:.6f}".format(x)


def median(xs):
    return float(np.median(np.asarray(xs, dtype=float))) if len(xs) else float("nan")


def mean_sd(xs):
    a = np.asarray(xs, dtype=float)
    return float(np.mean(a)), float(np.std(a, ddof=1))


# ---------------------------------------------------------------- self tests
def self_tests():
    print("=" * 70)
    print("SELF TESTS")
    print("=" * 70)

    print("-- 甲 group verdict (binomial n=10 and n=30, alpha=0.5, thr=0.003) --")
    cases = [(10, 0, "not_seen"), (10, 1, "undetermined"), (10, 9, "undetermined"),
             (10, 10, "seen"), (30, 7, "not_seen"), (30, 8, "undetermined"),
             (30, 22, "undetermined"), (30, 23, "seen")]
    for n, k, exp in cases:
        got, pg, pl = binomial_verdict(n, k, "ge")
        print("n={:d} k={:d}  P(X>=k)={:.3e} P(X<=k)={:.3e}  expected={}  got={}  {}".format(
            n, k, pg, pl, exp, got, "OK" if got == exp else "MISMATCH"))

    print("-- 乙 success verdict (same numbers, kind='le') --")
    exp_le = {(10, 0): "response_not_found", (10, 1): "undetermined",
              (10, 9): "undetermined", (10, 10): "response_found",
              (30, 7): "response_not_found", (30, 8): "undetermined",
              (30, 22): "undetermined", (30, 23): "response_found"}
    for (n, k), exp in exp_le.items():
        got, pl, pg = binomial_verdict(n, k, "le")
        print("n={:d} k={:d}  P(X<=k)={:.3e} P(X>=k)={:.3e}  expected={}  got={}  {}".format(
            n, k, pl, pg, exp, got, "OK" if got == exp else "MISMATCH"))

    print("-- 乙 band with n=10, each cell = 0.99,0.995,1.0,1.005,1.01 (x2) --")
    vals = [0.99, 0.995, 1.0, 1.005, 1.01, 0.99, 0.995, 1.0, 1.005, 1.01]
    grids = [{"x": v} for v in vals]
    centers, stds, hws, F = make_band(grids, 10, ["x"])
    t10 = stats.t.ppf(1.0 - (1.0 - ALPHA) / 8.0, 9)
    Fexp = t10 * math.sqrt(1.0 + 1.0 / 10.0)
    sdexp = float(np.std(np.asarray(vals), ddof=1))
    hwexp = 0.033 + Fexp * sdexp
    print("t(9, p={:.6f}) = {:.6f}".format(1.0 - (1.0 - ALPHA) / 8.0, t10))
    print("F expected = {:.6f}  got = {:.6f}  {}".format(Fexp, F, "OK" if abs(F - Fexp) < 1e-12 else "MISMATCH"))
    print("center expected = 1.000000  got = {:.6f}  {}".format(centers["x"], "OK" if abs(centers["x"] - 1.0) < 1e-12 else "MISMATCH"))
    print("sd(ddof=1) expected = {:.10f}  got = {:.10f}  {}".format(sdexp, stds["x"], "OK" if abs(sdexp - stds["x"]) < 1e-15 else "MISMATCH"))
    print("halfwidth expected = 0.033 + F*sd = {:.6f}  got = {:.6f}  {}".format(hwexp, hws["x"], "OK" if abs(hwexp - hws["x"]) < 1e-12 else "MISMATCH"))
    print("sd(ddof=0) would be {:.10f} (not used)".format(float(np.std(np.asarray(vals)))))
    # band containment check at the boundary
    ok_b = in_band({"x": centers["x"] + hws["x"]}, centers, hws)
    ok_in = in_band({"x": centers["x"] + hws["x"] * 1.0000001}, centers, hws)
    print("boundary point inside band: expected=True got={}  {}; just outside: expected=False got={}  {}".format(
        ok_b, "OK" if ok_b else "MISMATCH", ok_in, "OK" if not ok_in else "MISMATCH"))

    print("-- sample check line, m values --")
    for m in (16, 5, 9):
        print("m={:d} line = {:.6f}".format(m, line_value(ALPHA, m, DF)))
    print()


# ---------------------------------------------------------------- 甲
def part_jia():
    print("=" * 70)
    print("甲  IDN-S1")
    print("=" * 70)
    with open(F_S3, "r", encoding="utf-8") as fh:
        s3 = json.load(fh)
    with open(F_S2, "r", encoding="utf-8") as fh:
        s2 = json.load(fh)

    rows = s3["rows"]
    LINE = line_value(ALPHA, 16, DF)
    print("(i) line = {:.6f}   (df={}, m=16, alpha={})".format(LINE, DF, ALPHA))
    keys = list(rows[0]["new"]["value"].keys())
    print("    n readings = {:d}; families: A={:d} A2={:d} B={:d} C={:d}".format(
        len(keys),
        sum(1 for k in keys if family_of(k) == "A"),
        sum(1 for k in keys if family_of(k) == "A2"),
        sum(1 for k in keys if family_of(k) == "B"),
        sum(1 for k in keys if family_of(k) == "C")))
    print()

    def analyse(values):
        absv = {k: abs(values[k]) for k in keys}
        top = max(keys, key=lambda k: absv[k])
        fams = {f: any(absv[k] > LINE for k in keys if family_of(k) == f)
                for f in ("A", "A2", "B", "C")}
        return top, absv[top], absv[top] > LINE, fams

    # (ii) groups in order of first appearance
    groups = []
    for r in rows:
        g = (r["arch"], r["training"])
        if g not in groups:
            groups.append(g)
    print("(ii) groups (n, k, verdict, family hits A/A2/B/C, old_pass true, median & min of max|reading|, top reading)")
    for g in groups:
        sub = [r for r in rows if (r["arch"], r["training"]) == g]
        n = len(sub)
        k = 0
        fam_hits = {"A": 0, "A2": 0, "B": 0, "C": 0}
        oldp = 0
        tops = []
        maxabs = []
        for r in sub:
            top, val, seen, fams = analyse(r["new"]["value"])
            tops.append(top)
            maxabs.append(val)
            if seen:
                k += 1
            for f in fam_hits:
                if fams[f]:
                    fam_hits[f] += 1
            if r["old_pass"]:
                oldp += 1
        verd, pg, pl = binomial_verdict(n, k, "ge")
        cnt = {}
        for t in tops:
            cnt[t] = cnt.get(t, 0) + 1
        most = max(sorted(cnt), key=lambda t: cnt[t])
        print("     arch={} training={}  n={:d} k={:d} verdict={} (P(X>=k)={:.3e}, P(X<=k)={:.3e})".format(
            g[0], g[1], n, k, verd, pg, pl))
        print("       family hits: A={:d} A2={:d} B={:d} C={:d};  old_pass true = {:d}".format(
            fam_hits["A"], fam_hits["A2"], fam_hits["B"], fam_hits["C"], oldp))
        print("       max|reading| median={:.6f} min={:.6f} max={:.6f}".format(
            median(maxabs), float(np.min(maxabs)), float(np.max(maxabs))))
        print("       most frequent top reading: {} ({} times){}".format(
            most, cnt[most], "" if len(cnt) == 1 else "; counts=" + str(dict(sorted(cnt.items(), key=lambda kv: -kv[1])))))
    print()

    # (iv) unpaired aggregate
    print("(iv) unpaired runs")
    unp = [r for r in rows if r["training"] == "unpaired"]
    kup = 0
    kC = 0
    for r in unp:
        top, val, seen, fams = analyse(r["new"]["value"])
        if seen:
            kup += 1
        if top.startswith("mw_"):
            kC += 1
    print("     n unpaired = {:d}; seen = {:d}; top reading in family C = {:d}".format(len(unp), kup, kC))
    archs = []
    for r in rows:
        if r["arch"] not in archs:
            archs.append(r["arch"])
    mw_keys = [k for k in keys if k.startswith("mw_")]
    pm_keys = [k for k in keys if k.startswith("pm_")]
    print("     median rel per reading, unpaired, by arch:")
    for a in archs:
        sub = [r for r in unp if r["arch"] == a]
        if not sub:
            continue
        print("       arch={} (n={:d})".format(a, len(sub)))
        for k in mw_keys + pm_keys:
            vals = [r["new"]["rel"][k] for r in sub]
            print("         {} median rel = {:.6f}   (min {:.6f}, max {:.6f})".format(
                k, median(vals), float(np.min(vals)), float(np.max(vals))))
    print()

    # (iii) injections
    print("(iii) injections")
    inj = s2["rows"]
    for name in inj:
        d = inj[name]
        values = d["new"]["value"]
        rel = d["new"]["rel"]
        top, val, seen, fams = analyse(values)
        oldz = d.get("old_z_max")
        oldline = d.get("old_line")
        if name == "I0_true":
            passes = True
        else:
            passes = (oldz is not None and oldline is not None and oldz <= oldline)
        tr = d.get("truth", {})
        print("     ---- {}".format(name))
        print("       max|reading| = {:.6f}  name = {}  seen = {}  (line {:.6f})".format(val, top, seen, LINE))
        print("       families over line: " + (", ".join("{}({:.4f})".format(f, max(abs(values[k]) for k in keys if family_of(k) == f)) for f in ("A", "A2", "B", "C") if fams[f]) or "none"))
        print("       old_z_max = {}  old_line = {}  passes old check = {}".format(oldz, oldline, passes))
        w = tr.get("width")
        print("       truth.width = {}".format(w))
        print("       truth.corr_pm = {}  truth.mass_width_ratio = {}".format(tr.get("corr_pm"), tr.get("mass_width_ratio")))
        print("       mw_ rel: " + ", ".join("{}={:.6f}".format(k, rel[k]) for k in mw_keys))
        print("       pm_ rel: " + ", ".join("{}={:.6f}".format(k, rel[k]) for k in pm_keys))
    print()


# ---------------------------------------------------------------- 乙
CELLS = ["width_ratio_pos_bar", "width_ratio_neg_bar", "width_ratio_pos_end", "width_ratio_neg_end"]


def part_yi():
    print("=" * 70)
    print("乙  IDN-B6")
    print("=" * 70)
    with open(F_B6P, "r", encoding="utf-8") as fh:
        P = json.load(fh)["runs"]
    with open(F_B6U, "r", encoding="utf-8") as fh:
        U = json.load(fh)["runs"]

    def info(runs, label):
        archs = sorted(set(r["arch"] for r in runs))
        seeds = [r["seed"] for r in runs]
        steps = sorted(set(r["steps"] for r in runs))
        ninv = max(r["n_invalid"] for r in runs)
        secs = sum(r["seconds"] for r in runs)
        trs = sorted(set(r["training"] for r in runs))
        print("     {}: runs={} archs={} seeds={}..{} steps={} max n_invalid={} sum seconds={:.1f} ({:.2f} min) trainings={}".format(
            label, len(runs), archs, min(seeds), max(seeds), steps, ninv, secs, secs / 60.0, trs))
        by = {}
        for r in runs:
            by.setdefault(r["training"], []).append(r)
        for t in sorted(by):
            print("       training={} count={} seeds={}..{}".format(t, len(by[t]),
                  min(x["seed"] for x in by[t]), max(x["seed"] for x in by[t])))

    print("(i) inventory")
    info(P, "S2_paired_runs")
    info(U, "S4_unpaired_runs")
    print()

    nP = len(P)
    nU = len(U)
    # (ii) band
    gridsP = [r["test"] for r in P]
    centers, stds, hws, F = make_band(gridsP, nP, CELLS)
    print("(ii) band from {} paired runs; F(n={}) = {:.6f}".format(nP, nP, F))
    for c in CELLS:
        print("     {:22s} center={:.4f} sd={:.4f} halfwidth={:.4f}".format(c, centers[c], stds[c], hws[c]))
    print()

    # (iii) successes
    gridsU = [r["test"] for r in U]
    okP_true = sum(1 for g in gridsP if in_band(g, {c: 1.0 for c in CELLS}, hws))
    okU_true = sum(1 for g in gridsU if in_band(g, {c: 1.0 for c in CELLS}, hws))
    okU_band = sum(1 for g in gridsU if in_band(g, centers, hws))
    okP_band = sum(1 for g in gridsP if in_band(g, centers, hws))
    vP_true, pp1, pp2 = binomial_verdict(nP, okP_true, "le")
    vU_true, pu1, pu2 = binomial_verdict(nU, okU_true, "le")
    vU_band, pb1, pb2 = binomial_verdict(nU, okU_band, "le")
    vP_band, pc1, pc2 = binomial_verdict(nP, okP_band, "le")
    print("(iii) in-band counts")
    print("     paired   in TRUE band (center 1.0): {}/{}  verdict={} (P(X<=k)={:.3e}, P(X>=k)={:.3e})".format(
        okP_true, nP, vP_true, pp1, pp2))
    print("     unpaired in TRUE band (center 1.0): {}/{}  verdict={} (P(X<=k)={:.3e}, P(X>=k)={:.3e})".format(
        okU_true, nU, vU_true, pu1, pu2))
    print("     unpaired in data band (paired centers): {}/{}  verdict={} (P(X<=k)={:.3e}, P(X>=k)={:.3e})".format(
        okU_band, nU, vU_band, pb1, pb2))
    print("     paired   in data band (paired centers): {}/{}  verdict={} (P(X<=k)={:.3e}, P(X>=k)={:.3e})".format(
        okP_band, nP, vP_band, pc1, pc2))
    for c in CELLS:
        kc = sum(1 for g in gridsU if g[c] is not None and math.isfinite(g[c]) and abs(g[c] - centers[c]) <= hws[c])
        kt = sum(1 for g in gridsU if g[c] is not None and math.isfinite(g[c]) and abs(g[c] - 1.0) <= hws[c])
        print("     cell {:22s} unpaired in cell band: {}/{}; in cell band around 1.0: {}/{}".format(c, kc, nU, kt, nU))
    print()

    # (iv) max normalised deviation, unpaired
    devs = []
    for g in gridsU:
        ds = [abs(g[c] - centers[c]) / hws[c] for c in CELLS if g[c] is not None and math.isfinite(g[c])]
        if len(ds) < 4:
            devs.append(float("nan"))
        else:
            devs.append(max(ds))
    dv = np.asarray(devs, dtype=float)
    print("(iv) unpaired max over cells of |x-center|/halfwidth: min={:.6f} median={:.6f} max={:.6f}  (n={})".format(
        float(np.nanmin(dv)), float(np.nanmedian(dv)), float(np.nanmax(dv)), nU))
    finite_devs = np.sort(dv[np.isfinite(dv)])
    print("     all values sorted: " + ", ".join("{:.3f}".format(x) for x in finite_devs))
    print("     fraction of unpaired runs with max deviation <= 1: {:.4f}".format(float(np.mean(finite_devs <= 1.0))))
    print()

    # (v) statistics
    print("(v) statistics")
    def col(runs, c):
        return [r["test"][c] for r in runs]

    def report_block(runs, label):
        a, s = mean_sd(col(runs, "width_ratio"))
        print("     [{}] width_ratio        mean={:.6f} sd(ddof=1)={:.6f}".format(label, a, s))
        a, s = mean_sd(col(runs, "mass_width_ratio"))
        print("     [{}] mass_width_ratio   mean={:.6f} sd(ddof=1)={:.6f}".format(label, a, s))
        a, s = mean_sd(col(runs, "corr_pm"))
        print("     [{}] corr_pm             mean={:.6f} sd(ddof=1)={:.6f}".format(label, a, s))
        d1 = [r["test"]["width_ratio_pos_bar"] - r["test"]["width_ratio_neg_bar"] for r in runs]
        d2 = [r["test"]["width_ratio_pos_end"] - r["test"]["width_ratio_neg_end"] for r in runs]
        dm = []
        for r in runs:
            t = r["test"]
            dm.append(0.5 * (t["width_ratio_pos_bar"] + t["width_ratio_neg_bar"])
                      - 0.5 * (t["width_ratio_pos_end"] + t["width_ratio_neg_end"]))
        print("     [{}] pos-neg (bar)      mean={:.6f} max|.|={:.6f}".format(label, float(np.mean(d1)), float(np.max(np.abs(d1)))))
        print("     [{}] pos-neg (end)      mean={:.6f} max|.|={:.6f}".format(label, float(np.mean(d2)), float(np.max(np.abs(d2)))))
        print("     [{}] barrel-end mean diff: median={:.6f} mean={:.6f} (min {:.6f}, max {:.6f})".format(
            label, median(dm), float(np.mean(dm)), float(np.min(dm)), float(np.max(dm))))

    report_block(U, "unpaired")
    report_block(P, "paired")
    print()

    # (vi) sample check
    m_list = []
    ks = 0
    lines_used = set()
    for r in U:
        vals = [v for v in r["loss_t"].values() if v is not None] + list(r["probe_z"].values())
        m = len(vals)
        m_list.append(m)
        L = line_value(ALPHA, m, DF)
        lines_used.add((m, round(L, 6)))
        if max(abs(v) for v in vals) <= L:
            ks += 1
    print("(vi) sample check on unpaired runs: passed {}/{}".format(ks, nU))
    print("     m values: distinct = {}".format(sorted(set(m_list))))
    for (m, L) in sorted(lines_used):
        print("     m={} line={:.6f}".format(m, L))
    maxabs_all = []
    for r in U:
        vals = [v for v in r["loss_t"].values() if v is not None] + list(r["probe_z"].values())
        maxabs_all.append(max(abs(v) for v in vals))
    print("     max|value| over runs: median={:.6f} min={:.6f} max={:.6f}".format(
        median(maxabs_all), float(np.min(maxabs_all)), float(np.max(maxabs_all))))
    print("     loss_t key count: {}".format(sorted(set(len(r["loss_t"]) for r in U))))
    print("     probe_z key count: {}".format(sorted(set(len(r["probe_z"]) for r in U))))
    # same for paired runs, informational
    ksP = 0
    for r in P:
        vals = [v for v in r["loss_t"].values() if v is not None] + list(r["probe_z"].values())
        L = line_value(ALPHA, len(vals), DF)
        if max(abs(v) for v in vals) <= L:
            ksP += 1
    print("     (informational) paired runs passing the same check: {}/{}".format(ksP, nP))
    print()

    # extra: unpaired per-cell values sorted, compact
    print("(extra) unpaired width_ratio values sorted (fraction of 1):")
    print("     " + ", ".join("{:.4f}".format(x) for x in sorted(col(U, "width_ratio"))))
    print("(extra) paired width_ratio values sorted (fraction of 1):")
    print("     " + ", ".join("{:.4f}".format(x) for x in sorted(col(P, "width_ratio"))))
    print()


if __name__ == "__main__":
    self_tests()
    part_jia()
    part_yi()
