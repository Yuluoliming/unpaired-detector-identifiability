import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/baseline_matched.py")
s = p.read_text(encoding="utf-8")
s = s.replace("ROOT = Path(__file__).resolve().parents[1]",
              "ROOT = Path(__file__).resolve().parents[2]")
p.write_text(s, encoding="utf-8", newline="\n")
print("ROOT fixed")
