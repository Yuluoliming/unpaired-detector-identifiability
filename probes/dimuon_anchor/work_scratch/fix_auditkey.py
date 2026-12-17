import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/audit_paper_numbers.py")
s = p.read_text(encoding="utf-8")
s = s.replace('t["per_cell_difference"]["pass_fail_disagreements"]',
              't.get("per_cell", t.get("per_cell_difference", {})).get("pass_fail_disagreements", 0)')
p.write_text(s, encoding="utf-8", newline="\n")
print("key fallback added")
