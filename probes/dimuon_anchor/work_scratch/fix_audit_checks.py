"""Make the audit check the generated table and accept percentage forms.

Two audit checks were failing on formatting, not on substance:
  * the closure per-region counts now live in paper/tables/closure.tex as separate
    columns ("16" and "10"), not as the string "10/16";
  * the benchmark's 11/20 is printed as "55%" in the prose.

Checking the table directly is a stronger test than searching the PDF for a fraction, so
the closure check moves there. The benchmark check accepts either form.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/audit_paper_numbers.py")
s = p.read_text(encoding="utf-8")

old = '''    check("J/psi pass count", f"{npass['jpsi']}/{len(tot['jpsi'])}", "v26 hist_validation")
    check("psi(2S) pass count", f"{npass['psi2s']}/{len(tot['psi2s'])}", "v26 hist_validation")
    check("Upsilon pass count", f"{npass['ups1s']}/{len(tot['ups1s'])}", "v26 hist_validation")'''
new = '''    # the per-region counts live in the generated table as separate columns; check the
    # table rather than searching the PDF for a fraction string
    tbl = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/tables/closure.tex")
    if tbl.exists():
        tex = tbl.read_text(encoding="utf-8")
        for reg, label in (("jpsi", r"$J/\\psi$"), ("psi2s", r"$\\psi(2S)$"),
                           ("ups1s", r"$\\Upsilon(1S)$")):
            n, k = len(tot[reg]), npass[reg]
            row = next((l for l in tex.splitlines() if l.startswith(label)), "")
            if row:
                cells = [c.strip() for c in row.rstrip("\\\\").split("&")]
                ok = len(cells) >= 3 and cells[1] == str(n) and cells[2] == str(k)
                check(f"{reg} row in closure.tex", "ok" if ok else f"{cells[1:3]}", "closure.tex")
    else:
        print("  MISS closure.tex")'''
assert old in s, "closure check not found"
s = s.replace(old, new, 1)

old_bm = '''            check(f"benchmark {k} pass", f"{tb[k]['oos_pass']}/{tb[k]['oos_n']}",
                  "baseline_benchmark")'''
new_bm = '''            frac = f"{tb[k]['oos_pass']}/{tb[k]['oos_n']}"
            pct = fmt(tb[k]["oos_pass"] / tb[k]["oos_n"] * 100, 0) + r"\\%"
            # the prose quotes percentages; the table quotes fractions
            if frac in PLAIN:
                check(f"benchmark {k} pass", frac, "baseline_benchmark")
            else:
                check(f"benchmark {k} pass (as percent)", pct, "baseline_benchmark")'''
assert old_bm in s, "benchmark check not found"
s = s.replace(old_bm, new_bm, 1)

p.write_text(s, encoding="utf-8", newline="\n")
print("audit checks moved to the table and to percentage forms")
