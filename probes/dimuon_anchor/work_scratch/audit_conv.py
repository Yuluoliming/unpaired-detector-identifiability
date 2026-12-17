import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/audit_paper_numbers.py")
s = p.read_text(encoding="utf-8")
s = s.replace("if abs(__import__(\"math\").log(x[\"ratio\"])) <= 0.10",
              "if abs(x[\"ratio\"] - 1.0) <= 0.10")
p.write_text(s, encoding="utf-8", newline="\n")
print("audit switched to |ratio-1| <= 0.10")
