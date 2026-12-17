import sys
import json
import math
import statistics as st

sys.stdout.reconfigure(encoding="utf-8")

ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
F_CUR = ROOT + r"\studies\IDN-B3-r\S2_runs.json"
F_PREV = ROOT + r"\studies\IDN-B3\S2_runs.json"

REF = {"a": 7.0e-5, "kappa": 1.1e-2, "c": 1.0e-4, "s": 1.0e-4, "d": 5.0e-4}
PARAMS = ["a", "kappa", "c", "s", "d"]
SLOTS = ["barrel", "endcap"]


def load(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def fmt(x, nd=4):
    if x is None:
        return "None"
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return str(x)
    return format(x, "." + str(nd) + "g")


def key_of(r):
    return (r["config"], r.get("batch"), r["seed"], r["start"], r["steps"])


def theta_val(r, p, slot):
    v = r["theta"][p]
    return v[SLOTS.index(slot)]


def fileenc(fh):
    try:
        fh.reconfigure(encoding="utf-8", newline="\n")
    except Exception:
        pass


def main():
    cur = load(F_CUR)
    runs = cur["runs"]
    fileenc(sys.stdout)
    print("=" * 78)
    print("REV1 independent recomputation of IDN-B3-r")
    print("source:", F_CUR)
    print("n runs:", len(runs))
    print("top-level keys:", sorted(cur.keys()))
    print("run keys:", sorted(runs[0].keys()))
    print("=" * 78)

    groups = {}
    for r in runs:
        groups.setdefault((r["config"], r["steps"]), []).append(r)
    gkeys = sorted(groups.keys(), key=lambda k: (k[0], k[1]))

    # (v) counts
    print()
    print("-" * 78)
    print("(v) training counts")
    print("total trainings:", len(runs))
    cnt = {}
    for r in runs:
        cnt[(r["config"], r["steps"], r["start"])] = cnt.get((r["config"], r["steps"], r["start"]), 0) + 1
    for k in sorted(cnt.keys(), key=lambda k: (k[0], k[1], k[2])):
        print("  config=" + k[0] + "  steps=" + str(k[1]) + "  start=" + k[2] + "  n=" + str(cnt[k]))
    bcnt = {}
    for r in runs:
        bcnt[r.get("batch")] = bcnt.get(r.get("batch"), 0) + 1
    print("  by batch:", dict(sorted(bcnt.items(), key=lambda kv: str(kv[0]))))
    print("  distinct configs:", len(sorted(set(r["config"] for r in runs))))
    print("  distinct steps:", sorted(set(r["steps"] for r in runs)))
    print("  distinct start:", sorted(set(r["start"] for r in runs)))
    print("  distinct seeds:", sorted(set(r["seed"] for r in runs)))

    def sel(g, start=None):
        out = []
        for r in g:
            if start is None or r["start"] == start:
                out.append(r)
        return out

    def mean_theta(g, start):
        gs = sel(g, start)
        res = {}
        for p in PARAMS:
            for s in SLOTS:
                vals = [theta_val(r, p, s) for r in gs]
                res[(p, s)] = st.mean(vals) if vals else None
        return res, len(gs)

    # (i)(ii)
    print()
    print("-" * 78)
    print("(i) distance from correct value: mean(theta | start=zero) / ref")
    print("(ii) difference of the two starts: |mean(moved) - mean(zero)| / ref")
    print("  columns: barrel / endcap")
    for (cfg, steps) in gkeys:
        g = groups[(cfg, steps)]
        mz, nz = mean_theta(g, "zero")
        mm, nm = mean_theta(g, "moved")
        print()
        print("  config=" + cfg + "  steps=" + str(steps) + "  (n_zero=" + str(nz) + ", n_moved=" + str(nm) + ")")
        for p in PARAMS:
            row("    (i)  " + p.ljust(6), [mz[(p, s)] / REF[p] if mz[(p, s)] is not None else None for s in SLOTS])
        for p in PARAMS:
            row("    (ii) " + p.ljust(6),
                [(abs(mm[(p, s)] - mz[(p, s)]) / REF[p]) if (mm[(p, s)] is not None and mz[(p, s)] is not None) else None
                 for s in SLOTS])

    # (iii)
    print()
    print("-" * 78)
    print("(iii) seed scatter: std(theta | start=zero) / ref; largest per config at 3000 steps")
    print("  (std: sample std, ddof=1; also reporting ddof=0 max for comparison)")
    best = []
    for (cfg, steps) in gkeys:
        if steps != 3000:
            continue
        g = sel(groups[(cfg, steps)], "zero")
        n = len(g)
        mx1 = None
        mx0 = None
        loc1 = None
        loc0 = None
        for p in PARAMS:
            for s in SLOTS:
                vals = [theta_val(r, p, s) for r in g]
                if n >= 2:
                    sd1 = st.stdev(vals) / REF[p]
                    sd0 = st.pstdev(vals) / REF[p]
                else:
                    sd1 = None
                    sd0 = None
                if sd1 is not None and (mx1 is None or sd1 > mx1):
                    mx1 = sd1
                    loc1 = (p, s)
                if sd0 is not None and (mx0 is None or sd0 > mx0):
                    mx0 = sd0
                    loc0 = (p, s)
        print("  config=" + cfg + "  n_zero=" + str(n) + "  max std/ref=" + fmt(mx1) + " at " + str(loc1)
              + "  (ddof=0: " + fmt(mx0) + " at " + str(loc0) + ")")
        best.append((cfg, mx1))

    # (iv)
    print()
    print("-" * 78)
    print("(iv) config containing both 'w1_hl' and 'anc', 3000 steps: test/probe extremes")
    tgt = [c for c in sorted(set(r["config"] for r in runs)) if ("w1_hl" in c and "anc" in c)]
    print("  matching configs:", tgt)
    for cfg in tgt:
        g = [r for r in runs if r["config"] == cfg and r["steps"] == 3000]
        print("  config=" + cfg + "  n=" + str(len(g)) + "  starts=" + str(sorted(set(r["start"] for r in g))))
        for fld in ["width_ratio", "corr_pm", "mass_width_ratio"]:
            vals = [r["test"][fld] for r in g if r["test"].get(fld) is not None]
            if vals:
                print("    test." + fld.ljust(18) + " min=" + fmt(min(vals)) + "  max=" + fmt(max(vals))
                      + "  n=" + str(len(vals)))
            else:
                print("    test." + fld.ljust(18) + " (no non-null values)")
        pk = {}
        for r in g:
            for k, v in (r.get("probe_z") or {}).items():
                if v is None:
                    continue
                pk.setdefault(k, []).append(abs(v))
        for k in sorted(pk.keys()):
            print("    probe_z." + k.ljust(24) + " max|.|=" + fmt(max(pk[k])) + "  n=" + str(len(pk[k])))
        # also show test keys present
        print("    test keys:", sorted(g[0]["test"].keys()))
        print("    probe_z keys:", sorted((g[0].get("probe_z") or {}).keys()))

    # (vi)
    print()
    print("-" * 78)
    print("(vi) b4k -> b16k shrink of |mean kappa| (w1_hl only, 3000 steps, start=zero)")
    w1 = [c for c in sorted(set(r["config"] for r in runs)) if ("w1_hl" in c and "anc" not in c)]
    print("  w1_hl-only configs:", w1)
    b4 = [c for c in w1 if c.endswith("b4k")]
    b16 = [c for c in w1 if c.endswith("b16k")]
    print("  b4k:", b4)
    print("  b16k:", b16)
    for s in SLOTS:
        a4 = mean_theta(sel(groups[(b4[0], 3000)], "zero"), "zero")[0][("kappa", s)] if b4 else None
        a16 = mean_theta(sel(groups[(b16[0], 3000)], "zero"), "zero")[0][("kappa", s)] if b16 else None
        if a4 is not None and a16 is not None:
            shrink = (abs(a4) - abs(a16)) / abs(a4) * 100.0
            print("  " + s.ljust(6) + " mean_kappa(b4k)=" + fmt(a4) + "  mean_kappa(b16k)=" + fmt(a16)
                  + "  |.| shrink = " + fmt(shrink) + " percent")
            print("         in ref units: b4k=" + fmt(a4 / REF["kappa"]) + "  b16k=" + fmt(a16 / REF["kappa"]))

    # (vii)
    print()
    print("-" * 78)
    print("(vii) w1_hl b16k config, smallest seed, start=zero: c at 3000 and 12000 steps (natural units, and /ref)")
    if b16:
        cfg = b16[0]
        seeds = sorted(set(r["seed"] for r in runs if r["config"] == cfg and r["start"] == "zero"))
        print("  seeds available (zero):", seeds)
        s0 = seeds[0]
        for steps in sorted(set(r["steps"] for r in runs)):
            g = [r for r in runs if r["config"] == cfg and r["start"] == "zero" and r["seed"] == s0 and r["steps"] == steps]
            if not g:
                print("  steps=" + str(steps) + "  (missing)")
                continue
            r = g[0]
            print("  steps=" + str(steps) + "  seed=" + str(s0) + "  batch=" + str(r.get("batch"))
                  + "  c(barrel)=" + fmt(theta_val(r, "c", "barrel"))
                  + "  c(endcap)=" + fmt(theta_val(r, "c", "endcap"))
                  + "  | in ref: " + fmt(theta_val(r, "c", "barrel") / REF["c"])
                  + " / " + fmt(theta_val(r, "c", "endcap") / REF["c"]))
        print("  all c values for this config (zero), for context:")
        for r in sorted([r for r in runs if r["config"] == cfg and r["start"] == "zero"], key=lambda r: (r["steps"], r["seed"])):
            print("    steps=" + str(r["steps"]) + " seed=" + str(r["seed"]) + " c="
                  + fmt(theta_val(r, "c", "barrel")) + " / " + fmt(theta_val(r, "c", "endcap")))

    # (viii)
    print()
    print("-" * 78)
    print("(viii) pairing with previous round: " + F_PREV)
    prev = load(F_PREV)
    pruns = prev["runs"]
    print("  previous n runs:", len(pruns))
    print("  previous configs:", sorted(set(r["config"] for r in pruns)))
    print("  previous steps:", sorted(set(r["steps"] for r in pruns)))
    print("  previous starts:", sorted(set(r["start"] for r in pruns)))
    cmap = {}
    for r in runs:
        cmap[key_of(r)] = r
    pmap = {}
    for r in pruns:
        pmap[key_of(r)] = r
    matched = [k for k in pmap.keys() if k in cmap]
    print("  matched keys:", len(matched), "of", len(pmap))
    for k in sorted(pmap.keys(), key=lambda k: (k[0], k[2])):
        tag = "MATCH  " if k in cmap else "NOMATCH"
        print("  " + tag + " config=" + k[0] + " batch=" + str(k[1]) + " seed=" + str(k[2]) + " start=" + k[3] + " steps=" + str(k[4]))
    worst = 0.0
    worst_where = None
    print("  per-training max |dtheta| over all components:")
    for k in sorted(matched, key=lambda k: (k[0], k[2], k[3], k[4])):
        a = cmap[k]
        b = pmap[k]
        mx = 0.0
        where = None
        for p in PARAMS:
            for i in range(2):
                dv = abs(a["theta"][p][i] - b["theta"][p][i])
                if dv > mx:
                    mx = dv
                    where = (p, SLOTS[i])
        if mx > worst:
            worst = mx
            worst_where = (k, where)
        print("    config=" + k[0] + " batch=" + str(k[1]) + " seed=" + str(k[2]) + " start=" + k[3]
              + " steps=" + str(k[4]) + "  max|dtheta|=" + fmt(mx, 6) + " at " + str(where))
    print("  OVERALL max |dtheta| =", fmt(worst, 6), "at", str(worst_where))
    print()
    print("=" * 78)


def row(label, vals):
    print(label + "  barrel=" + fmt(vals[0]) + "  endcap=" + fmt(vals[1]))


if __name__ == "__main__":
    main()
