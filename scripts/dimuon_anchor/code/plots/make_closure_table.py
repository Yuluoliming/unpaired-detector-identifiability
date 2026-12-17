"""Generate the per-slice closure table from the delivered artifact.

The table was previously typed into `paper/main.tex`, so it drifted from the artifact
whenever the model changed -- which is exactly what happened when the delivered
checkpoint moved from v10 (with three Z position bins) to v17 (without them). This
generates `paper/tables/closure.tex` from `v26_meanlim/hist_validation.json` so the
table cannot drift again.

Run:  python code/plots/make_closure_table.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HV = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "v26_meanlim" / "hist_validation.json"
FIT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "fit_report_v26_meanlim.json"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\paper\dimuon_anchor\paper") / "tables" / "closure.tex"
BAND = 0.10
ROLE = {"jpsi": "trained", "psi2s": "held out (interpolation)",
        "ups1s": "held out (extrapolation)"}
LABEL = {"jpsi": r"$J/\psi$", "psi2s": r"$\psi(2S)$", "ups1s": r"$\Upsilon(1S)$"}


def main() -> int:
    d = json.loads(HV.read_text(encoding="utf-8"))
    fitted = set()
    if FIT.exists():
        fr = json.loads(FIT.read_text(encoding="utf-8"))
        fitted = {(b["region"], b["ieta"], b["ipt"]) for b in fr.get("per_bin", [])}

    per = {}
    allrows = []
    for reg in ("jpsi", "psi2s", "ups1s"):
        rows = d["regions"].get(reg, {}).get("rows", [])
        ratios = [r["ratio"] for r in rows]
        ok = sum(1 for x in ratios if abs(x - 1) <= BAND)
        per[reg] = (len(rows), ok, float(np.median(ratios)) if ratios else float("nan"))
        for r in rows:
            allrows.append((reg, r["ieta"], r["ipt"], r["ratio"]))

    ins = [x for x in allrows if (x[0], x[1], x[2]) in fitted]
    oos = [x for x in allrows if (x[0], x[1], x[2]) not in fitted]

    def block(rows):
        n = len(rows)
        ok = sum(1 for *_, r in rows if abs(r - 1) <= BAND)
        med = float(np.median([r for *_, r in rows])) if rows else float("nan")
        return n, ok, med

    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             r"Region & slices & passing (10\%) & median $\sigma_{\rm sim}/\sigma_{\rm data}$ & role \\",
             r"\midrule"]
    for reg in ("jpsi", "psi2s", "ups1s"):
        n, ok, med = per[reg]
        lines.append(f"{LABEL[reg]} & {n} & {ok} & ${med:.3f}$ & {ROLE[reg]} \\\\")
    n_i, ok_i, med_i = block(ins)
    n_o, ok_o, med_o = block(oos)
    lines += [r"\midrule",
              f"\\emph{{in-sample}} ({len(fitted)} fitted $J/\\psi$ bins) & {n_i} & {ok_i} & "
              f"${med_i:.3f}$ & {len(fitted)} of {per['jpsi'][0]} $J/\\psi$ \\\\",
              f"\\emph{{out-of-sample}} & {n_o} & {ok_o} & ${med_o:.3f}$ & "
              f"$\\psi(2S)$ and $\\Upsilon(1S)$ plus {n_o - per['psi2s'][0] - per['ups1s'][0]} $J/\\psi$ \\\\",
              r"\midrule",
              f"total & {len(allrows)} & {n_i + n_o - ok_i - ok_o + ok_i + ok_o} & --- & --- \\\\",
              r"\bottomrule", r"\end{tabular}"]
    text = "\n".join(lines).replace(f"total & {len(allrows)} & {n_i + n_o} &", f"total & {len(allrows)} & {ok_i + ok_o} &")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
