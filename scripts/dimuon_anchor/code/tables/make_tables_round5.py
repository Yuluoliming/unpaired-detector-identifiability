"""Anchor and closure tables for the release.

Writes:
  results/tables/anchors_jpsi_v1.csv
  results/tables/closure_v26_v1.csv
  paper/snippets/anchor_table.tex
  paper/snippets/closure_table.tex

The LaTeX snippets are standalone table fragments and are NOT inserted into the
paper by this script.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results")
OUT_TABLES = RES / "tables"
OUT_SNIPPETS = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\paper\dimuon_anchor\paper") / "snippets"

ETA_EDGES = np.array([0.0, 0.6, 1.2, 1.8, 2.4])
PT_EDGES = np.array([3.5, 5.0, 8.0, 15.0, 40.0, 200.0])
M0 = 3.0969
TOL = 0.10


def _relpath(path):
    """Repo-relative POSIX path, or absolute path when outside the repo root."""
    path = Path(path)
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def cell_index(s):
    ie = int(np.clip(np.searchsorted(ETA_EDGES, 0.5 * sum(s["abseta"]),
                                     side="right") - 1, 0, 3))
    ip = int(np.clip(np.searchsorted(PT_EDGES, 0.5 * sum(s["apt"]),
                                     side="right") - 1, 0, 4))
    return ie, ip


def set_membership(ie, ip):
    out = []
    if ip in (1, 2, 3):
        out.append("training")
    if ip <= 3:
        out.append("jpsi_closure")
    if (ie, ip) in (set((e, p) for e in range(4) for p in (1, 2, 3))
                    | {(1, 0)}):
        out.append("gaussianity")
    if ip in (1, 2, 3) or (ie, ip) in ((2, 0), (3, 0)):
        out.append("indomain_benchmark")
    return ";".join(out)


def failure_reason(q):
    parts = []
    if not q.get("rel_sigma_err_ok", False):
        parts.append("rel_sigma_err_ok (relative width error <25%)")
    if not q.get("yield_ok", False):
        parts.append("yield_ok (yield >200 events)")
    if not q.get("mu_pdg_ok", False):
        parts.append("mu_pdg_ok (peak within 3 sigma of PDG)")
    if not q.get("tail_sane", True):
        parts.append("tail_sane")
    return "; ".join(parts)


def anchor_tables():
    d = json.loads((RES / "anchoring" / "summary.json").read_text(encoding="utf-8"))
    slices = d["regions"]["jpsi"]["slices"]
    rows = []
    for s in slices:
        ie, ip = cell_index(s)
        f = s["fit"]
        rows.append({
            "ieta": ie, "ipt": ip,
            "eta_lo": ETA_EDGES[ie], "eta_hi": ETA_EDGES[ie + 1],
            "pt_lo": PT_EDGES[ip], "pt_hi": PT_EDGES[ip + 1],
            "n_window": int(s["n_window"]),
            "sigma_MeV": float(f["sigma"]) * 1000.0,
            "sigma_err_MeV": float(f["sigma_err"]) * 1000.0,
            "mu_MeV": float(f["mu"]) * 1000.0,
            "mu_minus_pdg_MeV": (float(f["mu"]) - M0) * 1000.0,
            "yield": float(f["yield_events"]),
            "tail_frac_3sig": float(f["tail_frac_3sig"]),
            "usable": bool(s["usable"]),
            "sets": set_membership(ie, ip),
            "reason": "" if s["usable"] else failure_reason(s["quality"]),
        })
    rows.sort(key=lambda r: (r["ieta"], r["ipt"]))
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    csv_path = OUT_TABLES / "anchors_jpsi_v1.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["ieta", "ipt", "abseta_lo", "abseta_hi", "apt_lo", "apt_hi",
                    "n_window", "sigma_MeV", "sigma_err_MeV", "mu_MeV",
                    "mu_minus_pdg_MeV", "yield", "tail_frac_3sig", "usable",
                    "sets", "reason"])
        for r in rows:
            w.writerow([r["ieta"], r["ipt"], r["eta_lo"], r["eta_hi"],
                        r["pt_lo"], r["pt_hi"], r["n_window"],
                        f'{r["sigma_MeV"]:.6f}', f'{r["sigma_err_MeV"]:.6f}',
                        f'{r["mu_MeV"]:.6f}', f'{r["mu_minus_pdg_MeV"]:.6f}',
                        f'{r["yield"]:.6f}', f'{r["tail_frac_3sig"]:.8f}',
                        int(r["usable"]), r["sets"], r["reason"]])

    lines = []
    lines.append("% A4 anchor table fragment; not inserted into main.tex")
    lines.append("\\begin{table*}[t]")
    lines.append("\\centering")
    lines.append("\\footnotesize")
    lines.append("\\setlength{\\tabcolsep}{3.5pt}")
    lines.append("\\begin{tabular}{@{}llrrrrl@{}}")
    lines.append("\\toprule")
    lines.append("$|\\eta|$ & $p_T$ [GeV] & $n_{\\rm window}$ & $\\sigma_m$ [MeV] & $\\sigma_{\\rm err}$ [MeV] & $\\mu-m_{\\rm PDG}$ [MeV] & role \\\\")
    lines.append("\\midrule")
    for r in rows:
        role = "training" if r["usable"] and r["ipt"] in (1, 2, 3) else (
            "in-domain" if r["usable"] and r["ipt"] == 0 else (
                "usable" if r["usable"] else "unusable"))
        if r["usable"] and "gaussianity" in r["sets"] and "training" not in r["sets"]:
            role = "in-domain"
        lines.append(
            f'{r["eta_lo"]:.1f}--{r["eta_hi"]:.1f} & '
            f'{r["pt_lo"]:.1f}--{r["pt_hi"]:.1f} & '
            f'{r["n_window"]:,d} & '
            f'{r["sigma_MeV"]:.1f} & {r["sigma_err_MeV"]:.1f} & '
            f'{r["mu_minus_pdg_MeV"]:+.1f} & {role} \\\\')
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\caption{Per-cell $J/\\psi$ anchors. The cell with "
                 "$1.8<\\overline{|\\eta|}<2.4$, $40<\\overline{p_T}<200$~GeV "
                 "has no usable peak (it fails the relative width-error ($<25\\%$), "
                 "yield ($>200$ events) and peak-compatibility ($<3\\sigma$) "
                 "criteria) and is listed for completeness.}")
    lines.append("\\label{tab:anchors}")
    lines.append("\\end{table*}")
    (OUT_SNIPPETS / "anchor_table.tex").write_text("\n".join(lines) + "\n",
                                                   encoding="utf-8")
    return rows, csv_path


def closure_tables():
    h = json.loads((RES / "ml" / "v26_meanlim" / "hist_validation.json").read_text(encoding="utf-8"))
    s = json.loads((RES / "ml" / "same_estimator_rerun.json").read_text(encoding="utf-8"))
    srows = {(r["region"], int(r["ieta"]), int(r["ipt"])): r for r in s["rows"]}
    rows = []
    for region in ("jpsi", "psi2s", "ups1s"):
        for hr in h["regions"][region]["rows"]:
            key = (region, int(hr["ieta"]), int(hr["ipt"]))
            sr = srows[key]
            ie, ip = key[1], key[2]
            if region == "jpsi":
                role = "trained" if ip in (1, 2, 3) else "in-domain"
            else:
                role = "held-out"
            hist_ratio = float(hr["ratio"])
            soft_ratio = float(sr["ratio_soft_fit"])
            rows.append({
                "region": region, "ieta": ie, "ipt": ip, "role": role,
                "hist_ratio": hist_ratio, "hist_err": "",
                "soft_ratio": soft_ratio,
                "hist_pass": bool(abs(hist_ratio - 1.0) <= TOL),
                "soft_pass": bool(abs(soft_ratio - 1.0) <= TOL),
            })
    rows.sort(key=lambda r: (r["region"], r["ieta"], r["ipt"]))
    csv_path = OUT_TABLES / "closure_v26_v1.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["region", "ieta", "ipt", "role", "hist_ratio",
                    "hist_ratio_err", "soft_ratio", "hist_pass", "soft_pass"])
        for r in rows:
            w.writerow([r["region"], r["ieta"], r["ipt"], r["role"],
                        f'{r["hist_ratio"]:.8f}', "", f'{r["soft_ratio"]:.8f}',
                        int(r["hist_pass"]), int(r["soft_pass"])])

    n_hist = sum(r["hist_pass"] for r in rows)
    n_soft = sum(r["soft_pass"] for r in rows)
    by = {}
    for region in ("jpsi", "psi2s", "ups1s"):
        by[region] = (sum(r["hist_pass"] for r in rows if r["region"] == region),
                      sum(r["soft_pass"] for r in rows if r["region"] == region))
    assert len(rows) == 36, len(rows)
    assert n_hist == 21 and n_soft == 30, (n_hist, n_soft)
    assert by == {"jpsi": (10, 15), "psi2s": (5, 8), "ups1s": (6, 7)}, by

    lines = []
    lines.append("% A4 closure table fragment; not inserted into main.tex")
    lines.append("\\begin{table*}[t]")
    lines.append("\\centering")
    lines.append("\\footnotesize")
    lines.append("\\begin{tabular}{@{}llcrrrcc@{}}")
    lines.append("\\toprule")
    lines.append("region & cell & role & histogram ratio & soft ratio & hist. pass & soft pass \\\\")
    lines.append("\\midrule")
    for r in rows:
        cell = f'({r["ieta"]},{r["ipt"]})'
        lines.append(
            f'{r["region"]} & {cell} & {r["role"]} & '
            f'{r["hist_ratio"]:.3f} & {r["soft_ratio"]:.3f} & '
            f'{"Y" if r["hist_pass"] else "N"} & '
            f'{"Y" if r["soft_pass"] else "N"} \\\\')
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\caption{Closure of the delivered model on 36 slices. "
                 "The histogram ratio uses the fit-based width estimator; the "
                 "soft ratio uses the training estimator. A slice passes if "
                 "the ratio is within $10\\%$. No ratio uncertainty is stored "
                 "in the source artifacts, so none is quoted.}")
    lines.append("\\label{tab:closure-v26}")
    lines.append("\\end{table*}")
    (OUT_SNIPPETS / "closure_table.tex").write_text("\n".join(lines) + "\n",
                                                    encoding="utf-8")
    return rows, csv_path, (n_hist, n_soft, by)


def main():
    arows, acsv = anchor_tables()
    crows, ccsv, counts = closure_tables()
    print(json.dumps({
        "anchors_csv": _relpath(acsv),
        "anchors_rows": len(arows),
        "anchors_usable": sum(r["usable"] for r in arows),
        "closure_csv": _relpath(ccsv),
        "closure_rows": len(crows),
        "closure_hist_pass": counts[0],
        "closure_soft_pass": counts[1],
        "closure_by_region": {k: list(v) for k, v in counts[2].items()},
        "anchor_snippet": "C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/snippets/anchor_table.tex",
        "closure_snippet": "C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/snippets/closure_table.tex",
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
