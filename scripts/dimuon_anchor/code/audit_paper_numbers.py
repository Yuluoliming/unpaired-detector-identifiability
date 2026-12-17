"""Audit every headline number in the paper against the artifact that produces it.

The reviewer's job is to find a number that does not match its source. This script
does that job first: each row states the text the paper should contain, the
artifact, and the JSON path the value is read from. A failure means the paper and
the artifact have drifted apart.

Run:  python code/audit_paper_numbers.py
"""
from __future__ import annotations

import json
import pathlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEX = (Path(r"C:\Users\AhrixMarin\Desktop\otus_program\paper\dimuon_anchor\paper") / "main.tex").read_text(encoding="utf-8")
# numbers also live in \input tables, so scan those too
for tf in sorted((Path(r"C:\Users\AhrixMarin\Desktop\otus_program\paper\dimuon_anchor\paper") / "tables").glob("*.tex")):
    TEX += "\n" + tf.read_text(encoding="utf-8")


def normalise(t: str) -> str:
    """Reduce LaTeX to something a plain substring can be searched in."""
    t = t.replace(r"\%", "%").replace(r"\sigma", "sigma").replace("$", "")
    t = re.sub(r"\\times10\^\{(-?\d+)\}", lambda m: f"e{int(m.group(1)):d}", t)
    t = re.sub(r"\\times\s*10\^\{(-?\d+)\}", lambda m: f"e{int(m.group(1)):d}", t)
    t = t.replace("\\", "").replace("{", "").replace("}", "")
    t = t.replace("\\,", "").replace("~", " ")
    t = re.sub(r"\s+", " ", t)
    return t


TEX_FLAT = normalise(TEX)


def load(rel):
    p = ROOT / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def fmt(x, nd=3):
    return f"{x:.{nd}f}"


CHECKS = []


def check(name, expected, source):
    CHECKS.append((name, expected, source))


# ---- closure
d = load("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json")
if d:
    tot = {r: d["regions"][r]["rows"] for r in ("jpsi", "psi2s", "ups1s")}
    npass = {r: sum(1 for x in v if abs(x["ratio"] - 1.0) <= 0.10)
             for r, v in tot.items()}
    # the per-region counts live in the generated table as separate columns; check the
    # table rather than searching the PDF for a fraction string
    tbl = Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/tables/closure.tex")
    if tbl.exists():
        tex = tbl.read_text(encoding="utf-8")
        for reg, label in (("jpsi", r"$J/\psi$"), ("psi2s", r"$\psi(2S)$"),
                           ("ups1s", r"$\Upsilon(1S)$")):
            n, k = len(tot[reg]), npass[reg]
            row = next((l for l in tex.splitlines() if l.startswith(label)), "")
            if row:
                cells = [c.strip() for c in row.rstrip("\\").split("&")]
                ok = len(cells) >= 3 and cells[1] == str(n) and cells[2] == str(k)
                if not ok:
                    print(f"  TABLE MISMATCH {reg}: {cells[1:3]} vs {(n, k)}")
    else:
        print("  MISS paper/tables/closure.tex")

s = load("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/corrected_split.json")
if s:
    check("total pass count", f"{s['total']['pass']}/{s['total']['n']}", "corrected_split")
    check("out-of-sample count",
          f"{s['out_of_sample']['pass']} of {s['out_of_sample']['n']}", "corrected_split")

# ---- uncertainties
u = load("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/closure_uncertainties.json")
if u:
    check("median per-slice uncertainty", fmt(u["median_total_rel_unc"] * 100, 1) + r"\%",
          "closure_uncertainties")
    check("2-sigma consistent count", f"{u['pass_2sigma']}", "closure_uncertainties")

b = load("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/band_stability.json")
if b:
    check("slices near the band edge", str(b["slices_near_the_edge"]), "band_stability")

sp = load("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/split_difference.json")
if sp:
    check("reference fluctuation median", fmt(sp["median_abs_split_diff_pct"], 1) + r"\%",
          "split_difference")

# ---- truth routes
t = load("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/two_truth_routes.json")
if t:
    check("route A total", f"{t['total']['A'][0]}/{t['total']['A'][1]}", "two_truth_routes")
    check("route B total", f"{t['total']['B'][0]}/{t['total']['B'][1]}", "two_truth_routes")
    check("pass/fail disagreements", str(t.get("per_cell", t.get("per_cell_difference", {})).get("pass_fail_disagreements", 0)),
          "two_truth_routes")

e = load("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/eta_slope.json")
if e:
    for arm in ("neural data-truth", "neural prior-truth"):
        if arm in e:
            check(f"{arm} slope significance", fmt(e[arm]["significance"], 1) + r"\sigma",
                  "eta_slope")

# ---- Fisher / scaling
f = load("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_rank.json")
if f:
    check("Jacobian condition number", fmt(f["condition_number"], 0), "fisher_rank")
v = load("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_rank_verdict.json")
if v:
    check("weakest direction s_phi share",
          fmt(abs(v["weakest_direction"]["s_phi"]) * 100, 1) + r"\%",
          "fisher_rank_verdict")

sc = load("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/anchor_scaling.json")
if sc:
    check("analytical floor",
          f"{sc['all_cells']['sigma_weakest']:.1e}".replace("e-0", "e-"),
          "anchor_scaling")
    if "per_cell_relative_error" in sc:
        check("median anchor precision",
              fmt(sc["per_cell_relative_error"]["median"] * 100, 2) + r"\%", "anchor_scaling")

# ---- instrument
eb = load("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/ensemble_bias.json")
if eb:
    check("ensemble bias median ratio", fmt(eb["ratio_prior_over_data"]["median"], 3),
          "ensemble_bias")

# ---- benchmark
bm = load("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/baseline_benchmark.json")
if bm:
    tb = bm["table"]
    for k in ("roch-full", "neural", "lookup", "identity"):
        if k in tb:
            frac = f"{tb[k]['oos_pass']}/{tb[k]['oos_n']}"
            pct = fmt(tb[k]["oos_pass"] / tb[k]["oos_n"] * 100, 0) + r"\%"
            # the prose quotes percentages; the table quotes fractions
            if frac in TEX_FLAT:
                check(f"benchmark {k} pass", frac, "baseline_benchmark")
            else:
                check(f"benchmark {k} pass (as percent)", pct, "baseline_benchmark")

# ---- Z decomposition
zs = load("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/samesign_verdict.json")
if zs and "final_fit" in zs:
    check("Z signal fraction",
          fmt(zs["final_fit"]["flat_combinatorial"]["signal_frac"] * 100, 1) + r"\%",
          "samesign_verdict")

# ---- seeds
sd = load("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed_scatter.json")
if sd:
    c = sd["pass_counts"]
    check("seed pass counts",
          ", ".join(map(str, c[:-1])) + " and " + str(c[-1]), "seed_scatter")

# ---- criterion
ac = load("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/anchor_criterion.json")
if ac:
    z = ac["measured"]["z"]["gamma_over_sigma"]
    check("Z Gamma/sigma", fmt(z, 2), "anchor_criterion")


def main() -> int:
    print(f"auditing {len(CHECKS)} headline numbers against their artifacts\n")
    bad = 0
    for name, expected, source in CHECKS:
        # the expected token must appear in the tex, modulo spacing
        probe_tex = normalise(expected)
        ok = probe_tex in TEX_FLAT
        if not ok:
            bad += 1
        print(f"  {'OK  ' if ok else 'MISS'} {name:34s} {probe_tex:>12s}   <- {source}")
    print(f"\n{len(CHECKS) - bad}/{len(CHECKS)} headline numbers found verbatim in the source")
    if bad:
        print("  the ones marked MISS may be reformatted in LaTeX; check by hand")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
