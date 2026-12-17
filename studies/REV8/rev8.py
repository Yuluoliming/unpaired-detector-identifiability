import json, sys, statistics
from math import comb
from collections import Counter
from scipy import stats
D = r"C:\Users\AhrixMarin\Desktop\otus_program\studies"
ALPHA = 0.003
LINE = float(stats.t.ppf(1 - (1 - 0.997) / 16 / 2, 19))
FAMS = [("A", "pm_"), ("A2", "pmc_"), ("B", "w1pt_"), ("C", "mw_")]

def fam_of(name):
    # longest prefix first: pmc_ before pm_ (they do not overlap since 'pm_' != 'pmc'), safe anyway
    for f, p in sorted(FAMS, key=lambda x: -len(x[1])):
        if name.startswith(p):
            return f
    raise ValueError(name)

def verdict(k, n):
    ge = sum(comb(n, j) for j in range(k, n + 1)) / 2**n
    le = sum(comb(n, j) for j in range(0, k + 1)) / 2**n
    if ge < ALPHA: return "seen"
    if le < ALPHA: return "not_seen"
    return "undetermined"

def analyse(vals, line=None):
    line = LINE if line is None else line
    absd = {k: abs(v) for k, v in vals.items()}
    top = max(absd, key=absd.get)
    mx = absd[top]
    fams = sorted({fam_of(k) for k, v in absd.items() if v > line}, key=lambda f: [x[0] for x in FAMS].index(f))
    return mx, top, mx > line, fams

# made-up checks
exp = {(10,10):"seen",(9,10):"undetermined",(0,10):"not_seen",(1,10):"undetermined",
       (23,30):"seen",(22,30):"undetermined",(7,30):"not_seen",(8,30):"undetermined"}
for (k, n), e in exp.items():
    g = verdict(k, n)
    print("check", k, "of", n, "expected", e, "obtained", g, "OK" if g == e else "FAIL")
toy = {}
for f, p in FAMS:
    for i in range(4):
        toy[p + "r%d" % i] = 1.0
toy["w1pt_r2"] = -(LINE + 0.5)
mx, top, seen, fams = analyse(toy)
print("toy: expected max=%.4f top=w1pt_r2 seen=True fams=['B']" % (LINE + 0.5), "obtained", round(mx, 4), top, seen, fams)
assert top == "w1pt_r2" and seen and fams == ["B"]
for k, n in exp:
    assert verdict(k, n) == exp[(k, n)]

rows = json.load(open(D + r"\IDN-S1\S3_models.json", encoding="utf-8"))["rows"]
inj = json.load(open(D + r"\IDN-S1\S2_injections.json", encoding="utf-8"))["rows"]
groups = {}
for r in rows:
    groups.setdefault((r["arch"], r["training"]), []).append(r)
out_groups = []
un_tot = un_seen = un_C = 0
for (arch, tr), rs in groups.items():
    n = len(rs); k = 0
    fc = Counter(); tops = Counter(); mxs = []; op = 0
    for r in rs:
        mx, top, seen, fams = analyse(r["new"]["value"])
        mxs.append(mx); tops[top] += 1
        k += seen
        for f in fams: fc[f] += 1
        op += bool(r["old_pass"])
        if tr == "unpaired":
            un_tot += 1; un_seen += seen
            if fam_of(top) == "C": un_C += 1
    t, c = tops.most_common(1)[0]
    out_groups.append({"arch": arch, "training": tr, "n": n, "k_seen": k, "verdict": verdict(k, n),
        "seen_by_family": {f: fc[f] for f, _ in FAMS}, "old_pass": op,
        "max_abs_median": statistics.median(mxs), "max_abs_min": min(mxs),
        "top_reading": {"name": t, "count": c}})
out_inj = {}
for name, rec in inj.items():
    mx, top, seen, fams = analyse(rec["new"]["value"])
    op = (name == "I0_true") or rec["old_z_max"] <= rec["old_line"]
    out_inj[name] = {"max_abs": mx, "top_reading": top, "seen": seen, "families_above": fams,
                     "old_z_max": rec["old_z_max"], "old_pass": bool(op)}
res = {"line": LINE, "groups": out_groups, "injections": out_inj, "unpaired_runs_total": un_tot,
       "unpaired_runs_seen": un_seen, "unpaired_runs_whose_top_reading_is_in_family_C": un_C}
json.dump(res, open(D + r"\REV8\REV8_result.json", "w", encoding="utf-8"), indent=1)
print("line %.6f" % LINE)
for g in out_groups:
    s = g["seen_by_family"]
    print("%s/%s n=%d k=%d %s A=%d A2=%d B=%d C=%d old=%d med=%.2f min=%.2f top=%s x%d" % (g["arch"], g["training"], g["n"], g["k_seen"], g["verdict"], s["A"], s["A2"], s["B"], s["C"], g["old_pass"], g["max_abs_median"], g["max_abs_min"], g["top_reading"]["name"], g["top_reading"]["count"]))
for name, rec in inj.items():
    o = out_inj[name]
    print("%s max=%.2f top=%s seen=%s fams=%s old_z=%.3f line=%.3f oldpass=%s truth w=%s corr_pm=%s mwr=%s" % (name, o["max_abs"], o["top_reading"], o["seen"], o["families_above"], o["old_z_max"], rec["old_line"], o["old_pass"], rec["truth"]["width"], rec["truth"].get("corr_pm"), rec["truth"].get("mass_width_ratio")))
print("totals", un_tot, un_seen, un_C)
# surprises
print("n_rows", len(rows), "keys16", {len(r["new"]["value"]) for r in rows}, "inj", len(inj))
print("old_line set", {rec["old_line"] for rec in inj.values()})
