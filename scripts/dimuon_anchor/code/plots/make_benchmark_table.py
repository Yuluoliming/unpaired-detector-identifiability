"""Generate paper/tables/benchmark.tex from the benchmark artifact.

Same rule as the budget table: the LaTeX is produced from the JSON, so the table
cannot drift from the numbers.

Run:  python code/plots/make_benchmark_table.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "baseline_benchmark.json"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\paper\dimuon_anchor\paper") / "tables" / "benchmark.tex"

LABEL = {
    "identity":  "no response (identity)",
    "constant":  "constant width",
    "roch-lite": "$a\\oplus b\\,p_T$, no $\\eta$ dependence",
    "roch-full": "Rochester-inspired family",
    "lookup":    "anchor lookup, no model",
    "neural":    "conditional density network",
}
ORDER = ["identity", "constant", "roch-lite", "roch-full", "lookup", "neural"]


def main() -> int:
    d = json.loads(SRC.read_text(encoding="utf-8"))
    t = d["table"]
    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             r"method & params$\downarrow$ & out-of-sample pass$\uparrow$"
             r" & median $|\log r|$$\downarrow$"
             r" & mean $\log^2 r$$\downarrow$ \\",
             r"\midrule"]
    for k in ORDER:
        if k not in t:
            continue
        s = t[k]
        label = LABEL[k]
        if k == d["best"]:
            label = f"\\textbf{{{label}}}"
        cells = [label,
                 f"{s['n_params']:,}" if s["n_params"] else "---",
                 f"{s['oos_pass']}/{s['oos_n']} ({s['oos_pass_frac']*100:.0f}\\%)",
                 f"${s['median_abs_log']:.3f}$",
                 f"${s['mean_log_sq']:.4f}$"]
        if k == d["best"]:
            bold = []
            for c in cells:
                if c.startswith("\\textbf"):
                    bold.append(c)
                elif c.startswith("$") and c.endswith("$"):
                    bold.append("$\\mathbf{" + c[1:-1] + "}$")
                else:
                    bold.append(f"\\textbf{{{c}}}")
            cells = bold
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
