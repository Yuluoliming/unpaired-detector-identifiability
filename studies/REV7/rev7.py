import sys, json, math, statistics, itertools
import numpy as np
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8")

ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
P2 = ROOT + r"\studies\IDN-B5\S2_paired_runs.json"
P4 = ROOT + r"\studies\IDN-B5\S4_unpaired_runs.json"

CELLS = ["width_ratio_pos_bar", "width_ratio_neg_bar", "width_ratio_pos_end", "width_ratio_neg_end"]
PROB = 0.997


def band(values_by_cell, n):
    t = stats.t.ppf(1.0 - (1.0 - PROB) / 4.0 / 2.0, n - 1)
    F = t * math.sqrt(1.0 + 1.0 / n)
    out = {}
    for c in CELLS:
        v = list(values_by_cell[c])
        mu = float(np.mean(v))
        sd = float(np.std(v, ddof=1))
        out[c] = (mu, sd, 0.033 + F * sd)
    return out


def in_band(run, band_dict, center_mode):
    t = run["test"]
    for c in CELLS:
        v = t.get(c)
        if v is None:
            return False
        v = float(v)
        if not math.isfinite(v):
            return False
        center = band_dict[c][0] if center_mode == "band" else 1.0
        hw = band_dict[c][2]
        if abs(v - center) > hw + 1e-15:
            return False
    return True


def decide(n, k):
    pb = stats.binom.cdf(k, n, 0.5)
    pa = stats.binom.sf(k - 1, n, 0.5)
    if pb < 0.003:
        return "response_not_found"
    if pa < 0.003:
        return "response_found"
    return "undetermined"


def sample_check(run):
    zs = [v for v in run["loss_t"].values() if v is not None]
    zs += [run["probe_z"][k] for k in ["med_m", "s68_m", "mcos", "msin", "asym_pt"]]
    zs = [float(z) for z in zs if math.isfinite(float(z))]
    m = len(zs)
    maxabs = max(abs(z) for z in zs)
    line = stats.t.ppf(1.0 - (1.0 - PROB) / m / 2.0, 19)
    return m, maxabs, line, maxabs <= line


def seed_sd(v):
    v = [float(x) for x in v]
    return float(np.std(v, ddof=1)) if len(v) > 1 else float("nan")


# ---------- self-check ----------
print("=" * 70)
print("SELF-CHECK")
print("=" * 70)
ex = [0.99, 0.995, 1.0, 1.005, 1.01]
print("example values:", ex)
for n in (5, 10):
    B = band({c: ex for c in CELLS}, n)
    c0 = B[CELLS[0]]
    t = stats.t.ppf(1.0 - (1.0 - PROB) / 4.0 / 2.0, n - 1)
    F = t * math.sqrt(1.0 + 1.0 / n)
    print("  n =", n, "t =", round(t, 6), "F =", round(F, 6))
    print("  expected center 1.0      got", "%.10f" % c0[0])
    print("  expected sd   =", "%.10f" % float(np.std(ex, ddof=1)), " got", "%.10f" % c0[1])
    print("  expected halfwidth 0.033 +", "%.6f" % F, "*", "%.10f" % float(np.std(ex, ddof=1)),
          "=", "%.10f" % (0.033 + F * float(np.std(ex, ddof=1))), " got", "%.10f" % c0[2])
    vals = {c: [0.86] * n for c in CELLS}
    Bh = band(vals, n)
    print("  (degenerate example, all cells equal to 0.86) sd =", "%.6f" % Bh[CELLS[0]][1],
          " halfwidth =", "%.6f" % Bh[CELLS[0]][2])
    Bw = {c: (1.0, 0.0, 0.05) for c in CELLS}
    r = {"test": dict(zip(CELLS, [0.95, 1.0, 1.04, 1.05]))}
    print("  in-band example (all 1.0, hw 0.05, values 0.95/1.0/1.04/1.05) expected True got", in_band(r, Bw, "band"))
    r = {"test": dict(zip(CELLS, [0.95, 1.0, 1.04, 1.0501]))}
    print("  (one cell 1.0501) expected False got", in_band(r, Bw, "band"))
    r2 = {"test": dict(zip(CELLS, [1.02, 0.99, 1.02, 1.05]))}
    Bw2 = {c: (1.02, 0.0, 0.03) for c in CELLS}
    print("  in-band example (center 1.02, hw 0.03, values 1.02/0.99/1.02/1.05) expected True vs band-center got",
          in_band(r2, Bw2, "band"), "; expected False vs true 1.0 got", in_band(r2, Bw2, "one"))

print("decision checks (threshold 0.003): expected 0/10 -> response_not_found, 1/10 -> undetermined, "
      "10/10 -> response_found, 7/30 -> response_not_found, 8/30 -> undetermined")
for n, k in [(10, 0), (10, 1), (10, 10), (30, 7), (30, 8)]:
    pb = stats.binom.cdf(k, n, 0.5)
    pa = stats.binom.sf(k - 1, n, 0.5)
    print("  n =", n, "k =", k, "P(X<=k) = %.6e" % pb, "P(X>=k) = %.6e" % pa, "->", decide(n, k))
print("  sample-check example: m = 20 -> line =", "%.6f" % stats.t.ppf(1.0 - (1.0 - PROB) / 20.0 / 2.0, 19))

# ---------- load ----------
runs2 = json.load(open(P2, encoding="utf-8"))["runs"]
runs4 = json.load(open(P4, encoding="utf-8"))["runs"]
ARCHS = ["mlp_s", "mlp_m", "mlp_l", "fac_m", "flow_m"]
ARCS = ["mlp_s", "mlp_m", "mlp_l", "fac_m", "flow_m"]


def summarize(name, runs):
    secs = sum(float(r["seconds"]) for r in runs)
    print("\n" + "=" * 70)
    print("(i) FILE", name, "  runs:", len(runs))
    print("=" * 70)
    groups = {}
    for r in runs:
        groups.setdefault((r["arch"], r["training"]), []).append(r)
    order = [(a, "paired") for a in ARCHS] + [("flow_m", "paired_nll")] + [(a, "unpaired") for a in ARCHS]
    for key in [k for k in order if k in groups]:
        rs = groups[key]
        seeds = sorted(int(r["seed"]) for r in rs)
        print("  arch =%-6s training = %-10s n = %2d  seeds %d..%d  steps %s  batch %s  n_invalid max %d"
              % (key[0], key[1], len(rs), seeds[0], seeds[-1],
                 sorted(set(r["steps"] for r in rs)), sorted(set(r["batch"] for r in rs)),
                 max(int(r["n_invalid"]) for r in rs)))
    allseeds = [int(r["seed"]) for r in runs]
    print("  seeds overall min/max:", min(allseeds), "/", max(allseeds))
    print("  steps values:", sorted(set(r["steps"] for r in runs)), " batch values:", sorted(set(r["batch"] for r in runs)))
    print("  max n_invalid:", max(int(r["n_invalid"]) for r in runs))
    print("  sum seconds = %.1f = %.2f minutes" % (secs, secs / 60.0))
    return groups


g2 = summarize("S2_paired_runs.json", runs2)
g4 = summarize("S4_unpaired_runs.json", runs4)
print("\n  (总) sum seconds = %.1f = %.2f minutes"
      % (sum(float(r["seconds"]) for r in runs2) + sum(float(r["seconds"]) for r in runs4),
         (sum(float(r["seconds"]) for r in runs2) + sum(float(r["seconds"]) for r in runs4)) / 60.0))

# (ii)
print("\n" + "=" * 70)
print("(ii) F at n = 10")
n = 10
t = stats.t.ppf(1.0 - (1.0 - PROB) / 4.0 / 2.0, n - 1)
F10 = t * math.sqrt(1.0 + 1.0 / n)
print("  t(9, upper tail (1-0.997)/4/2) =", "%.6f" % t, "  F =", "%.6f" % F10)
print("  (reference n = 30) t =", "%.6f" % stats.t.ppf(1.0 - (1.0 - PROB) / 4.0 / 2.0, 29),
      " F =", "%.6f" % (stats.t.ppf(1.0 - (1.0 - PROB) / 4.0 / 2.0, 29) * math.sqrt(1 + 1 / 30)))


def build_band(runs, arch, training):
    sel = [r for r in runs if r["arch"] == arch and r["training"] == training]
    n = len(sel)
    vals = {c: [float(r["test"][c]) for r in sel] for c in CELLS}
    return sel, n, band(vals, n)


print("\n" + "=" * 70)
print("(iii) bands (center, sd ddof=1, halfwidth)")
print("=" * 70)
bands = {}
for arch in ARCHS:
    sel, n, B = build_band(runs2, arch, "paired")
    bands[(arch, "paired")] = B
    print("  arch =%-6s band from paired, n = %d  centers %.4f %.4f %.4f %.4f"
          % (arch, n, *[B[c][0] for c in CELLS]))
    print("      sd        %.4f %.4f %.4f %.4f" % tuple(B[c][1] for c in CELLS))
    print("      halfwidth %.4f %.4f %.4f %.4f" % tuple(B[c][2] for c in CELLS))
    print("      (pos_bar dev from 1: %+.4f, neg_bar %+.4f, pos_end %+.4f, neg_end %+.4f)"
          % tuple(B[c][0] - 1.0 for c in CELLS))
sel, n, B = build_band(runs2, "flow_m", "paired_nll")
bands[("flow_m", "paired_nll")] = B
print("  arch = flow_m band from paired_nll, n = %d" % n)
print("      centers   %.4f %.4f %.4f %.4f" % tuple(B[c][0] for c in CELLS))
print("      sd        %.4f %.4f %.4f %.4f" % tuple(B[c][1] for c in CELLS))
print("      halfwidth %.4f %.4f %.4f %.4f" % tuple(B[c][2] for c in CELLS))
print("  halfwidth range over all 6 bands: %.4f .. %.4f"
      % (min(b[c][2] for b in bands.values() for c in CELLS), max(b[c][2] for b in bands.values() for c in CELLS)))

# (iv)
print("\n" + "=" * 70)
print("(iv) counts in band + decision")
print("=" * 70)
for arch in ARCHS:
    Bp = bands[(arch, "paired")]
    rp = [r for r in runs2 if r["arch"] == arch and r["training"] == "paired"]
    ru = [r for r in runs4 if r["arch"] == arch and r["training"] == "unpaired"]
    np_, nu = len(rp), len(ru)
    kp_one = sum(in_band(r, Bp, "one") for r in rp)
    ku_band = sum(in_band(r, Bp, "band") for r in ru)
    ku_one = sum(in_band(r, Bp, "one") for r in ru)
    print("  arch =%-6s paired in TRUE-value band k = %d/%d -> %s" % (arch, kp_one, np_, decide(np_, kp_one)))
    print("  %14s unpaired in paired-band k = %d/%d -> %s" % ("", ku_band, nu, decide(nu, ku_band)))
    print("  %14s (extra, unpaired in TRUE-value band k = %d/%d -> %s)"
          % ("", ku_one, nu, decide(nu, ku_one)))
Bn = bands[("flow_m", "paired_nll")]
rn = [r for r in runs2 if r["arch"] == "flow_m" and r["training"] == "paired_nll"]
ru = [r for r in runs4 if r["arch"] == "flow_m" and r["training"] == "unpaired"]
nn_, nu = len(rn), len(ru)
kn_one = sum(in_band(r, Bn, "one") for r in rn)
ku_b = sum(in_band(r, Bn, "band") for r in ru)
ku_o = sum(in_band(r, Bn, "one") for r in ru)
print("  flow_m (paired_nll band): paired_nll in TRUE-value band k = %d/%d -> %s"
      % (kn_one, nn_, decide(nn_, kn_one)))
print("  %28s unpaired in paired_nll-band k = %d/%d -> %s" % ("", ku_b, nu, decide(nu, ku_b)))
print("  %28s (extra, unpaired in TRUE-value band k = %d/%d -> %s)"
      % ("", ku_o, nu, decide(nu, ku_o)))

# (v)
print("\n" + "=" * 70)
print("(v) unpaired: per-run max over cells of |x - center| / halfwidth (paired band)")
print("=" * 70)
for arch in ARCHS:
    Bp = bands[(arch, "paired")]
    ru = [r for r in runs4 if r["arch"] == arch and r["training"] == "unpaired"]
    mvals = np.array([max(abs(float(r["test"][c]) - Bp[c][0]) / Bp[c][2] for c in CELLS) for r in ru])
    print("  arch =%-6s n = %2d  min = %.4f  median = %.4f  max = %.4f" % (arch, len(mvals), mvals.min(), float(np.median(mvals)), mvals.max()))
    print("      per run:", " ".join("%.3f" % v for v in mvals))
print("  flow_m extra (vs paired_nll band): ", end="")
Bn = bands[("flow_m", "paired_nll")]
mvals = np.array([max(abs(float(r["test"][c]) - Bn[c][0]) / Bn[c][2] for c in CELLS) for r in
                  [r for r in runs4 if r["arch"] == "flow_m"]])
print("min %.4f median %.4f" % (mvals.min(), float(np.median(mvals))))

# (vi)
print("\n" + "=" * 70)
print("(vi) summary of test quantities")
print("=" * 70)
for arch in ARCHS:
    ru = [r for r in runs4 if r["arch"] == arch and r["training"] == "unpaired"]
    n = len(ru)
    print("  arch =%-6s unpaired n = %d" % (arch, n))
    for c in CELLS:
        v = [float(r["test"][c]) for r in ru]
        print("      %-20s mean = %.4f  sd(ddof=1) = %.4f  sd(ddof=0) = %.4f" % (c, float(np.mean(v)), seed_sd(v), float(np.std(v, ddof=0))))
    w = [float(r["test"]["width_ratio"]) for r in ru]
    print("      width_ratio          mean = %.4f  sd(ddof=0) = %.4f  sd(ddof=1) = %.4f"
          % (float(np.mean(w)), float(np.std(w, ddof=0)), seed_sd(w)))
    cp = [float(r["test"]["corr_pm"]) for r in ru]
    print("      corr_pm              mean = %.4f  sd(ddof=1) = %.4f" % (float(np.mean(cp)), seed_sd(cp)))
    mw = [float(r["test"]["mass_width_ratio"]) for r in ru]
    print("      mass_width_ratio     mean = %.4f" % float(np.mean(mw)))
    d = np.array([0.5 * (float(r["test"]["width_ratio_pos_bar"]) + float(r["test"]["width_ratio_neg_bar"]))
                  - 0.5 * (float(r["test"]["width_ratio_pos_end"]) + float(r["test"]["width_ratio_neg_end"])) for r in ru])
    print("      bar mean - end mean  mean = %.4f  sd(ddof=1) = %.4f  (min %.4f max %.4f)"
          % (d.mean(), seed_sd(d), d.min(), d.max()))
    d2 = np.array([float(r["test"]["width_ratio_pos_bar"]) - float(r["test"]["width_ratio_neg_bar"]) for r in ru])
    print("      pos_bar - neg_bar    mean = %.4f  sd(ddof=1) = %.4f  (min %.4f max %.4f)"
          % (d2.mean(), seed_sd(d2), d2.min(), d2.max()))
print("\n  paired:")
for arch in ARCHS + ["paired_nll"]:
    rp = [r for r in runs2 if r["arch"] == "flow_m" and r["training"] == arch] if arch == "paired_nll" \
        else [r for r in runs2 if r["arch"] == arch and r["training"] == "paired"]
    cp = [float(r["test"]["corr_pm"]) for r in rp]
    mw = [float(r["test"]["mass_width_ratio"]) for r in rp]
    print("  arch =%-10s n = %d  corr_pm mean = %.4f  mass_width_ratio mean = %.4f"
          % (arch if arch != "paired_nll" else "flow_m/paired_nll", len(rp), float(np.mean(cp)), float(np.mean(mw))))
allp = [float(r["test"]["corr_pm"]) for r in runs2]
print("  all 60 paired runs corr_pm: min %.4f max %.4f" % (min(allp), max(allp)))

# (vii)
print("\n" + "=" * 70)
print("(vii) unpaired: sample check")
print("=" * 70)
for arch in ARCHS:
    ru = [r for r in runs4 if r["arch"] == arch and r["training"] == "unpaired"]
    res = [sample_check(r) for r in ru]
    print("  arch =%-6s n = %2d  pass = %d  m = %s  line = %s  max|z| in [%.3f, %.3f]"
          % (arch, len(ru), sum(1 for x in res if x[3]), sorted(set(x[0] for x in res)),
             ["%.6f" % l for l in sorted(set(x[2] for x in res))],
             min(x[1] for x in res), max(x[1] for x in res)))
tot = sum(sample_check(r)[3] for r in runs4)
print("  unpaired total pass = %d / %d" % (tot, len(runs4)))
print("  paired (extra) pass:")
for arch in ARCHS + ["paired_nll"]:
    rp = [r for r in runs2 if r["arch"] == "flow_m" and r["training"] == arch] if arch == "paired_nll" \
        else [r for r in runs2 if r["arch"] == arch and r["training"] == "paired"]
    res = [sample_check(r) for r in rp]
    print("     %-18s pass = %d / %d  max|z| max = %.3f" % (arch, sum(1 for x in res if x[3]), len(res), max(x[1] for x in res)))

print("\nEXTRA: loss_t keys:", list(runs2[0]["loss_t"].keys()), " count:", len(runs2[0]["loss_t"]))
print("EXTRA: probe_z keys:", list(runs2[0]["probe_z"].keys()))
print("EXTRA: null loss_t entries: S2 = %d, S4 = %d"
      % (sum(1 for r in runs2 for v in r["loss_t"].values() if v is None),
         sum(1 for r in runs4 for v in r["loss_t"].values() if v is None)))
