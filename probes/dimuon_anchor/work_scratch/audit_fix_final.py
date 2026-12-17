"""Fix two mistakes introduced by the audit patch itself.

1. The document text variable is TEX_FLAT, not PLAIN.
2. The closure-table comparison was routed through check(), which queues a value for
   comparison against the paper text. The table is verified on the spot, so it needs to
   report immediately instead of silently queuing.
"""
import pathlib

p = pathlib.Path("code/audit_paper_numbers.py")
s = p.read_text(encoding="utf-8")

s = s.replace("if frac in PLAIN:", "if frac in TEX_FLAT:", 1)
s = s.replace('    tbl = pathlib.Path("paper/tables/closure.tex")',
              '    tbl = Path("paper/tables/closure.tex")', 1)
s = s.replace(
    '                check(f"{reg} row in closure.tex", "ok" if ok else f"{cells[1:3]}", "closure.tex")',
    '                if not ok:\n'
    '                    print(f"  TABLE MISMATCH {reg}: {cells[1:3]} vs {(n, k)}")')
s = s.replace('        print("  MISS closure.tex")',
              '        print("  MISS paper/tables/closure.tex")')

p.write_text(s, encoding="utf-8", newline="\n")
print("audit patched")
