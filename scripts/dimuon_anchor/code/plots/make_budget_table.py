"""Render the systematic-budget table straight from the artifact.

The paper's budget table was hand-written and silently drifted: it carried 10
rows against the artifact's 11, and one of its numbers had been stale for
several rounds. Generating it removes the whole failure mode.

Run:  python code/plots/make_budget_table.py
      -> paper/tables/budget.tex   (\input from main.tex)
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUD = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "systematics" / "budget.json"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\paper\dimuon_anchor\paper") / "tables" / "budget.tex"

ESC = {
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
    "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
    "~": r"$\sim$", "^": r"$\hat{}$", "|": r"$|$",
}


def esc(s: str) -> str:
    out = []
    for ch in str(s):
        out.append(ESC.get(ch, ch))
    t = "".join(out)
    # typography: the artifact text uses ASCII maths, the table needs typeset maths
    t = (t.replace("+/-", r"$\pm$").replace(" +/- ", r"$\pm$")
          .replace(" -> ", r" $\to$ ").replace("->", r"$\to$")
          .replace(">=", r"$\geq$").replace("<=", r"$\leq$")
          .replace(">", r"$>$").replace("<", r"$<$"))
    # an ASCII hyphen between two numbers is a range, not a subtraction
    t = re.sub(r"(?<=\d)-(?=\d)", "--", t)
    return t


def main() -> int:
    d = json.loads(BUD.read_text(encoding="utf-8"))
    rows = d.get("rows") or d.get("entries") or []
    lines = [r"\begin{tabular}{p{0.40\textwidth}p{0.38\textwidth}p{0.13\textwidth}}",
             r"\toprule", r"source & size & status \\", r"\midrule"]
    n_meas = sum(1 for r in rows if r.get("status") == "measured")
    n_not = sum(1 for r in rows if r.get("status") == "not measured")
    n_est = sum(1 for r in rows if r.get("status") == "not established")
    for r in rows:
        st = r.get("status") or "measured"
        status = {"measured": "measured",
                  "not measured": r"\textbf{not measured}",
                  "not established": r"\textbf{not established}"}[st]
        lines.append(f"{esc(r.get('source', ''))} & {esc(r.get('size', ''))} & {status} \\\\")
    total = len(rows)
    foot = (f"{n_meas} of {total} entries measured, {n_not} not measured, "
            f"{n_est} not established (withdrawn).")
    lines += [r"\midrule",
              rf"\multicolumn{{3}}{{l}}{{{foot}}} \\",
              r"\bottomrule", r"\end{tabular}"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUT}  ({len(rows)} rows: {n_meas} measured, {n_not} not measured, {n_est} withdrawn)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
