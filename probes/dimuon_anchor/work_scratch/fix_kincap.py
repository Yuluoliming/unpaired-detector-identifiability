import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_hist.py")
s = p.read_text(encoding="utf-8")
s = s.replace("def load_kinematics(cap=KIN_LOAD_CAP, m_lo, m_hi)",
              "def load_kinematics(m_lo, m_hi, cap=KIN_LOAD_CAP)")
s = s.replace("kin = load_kinematics(args.kin_cap, float(edges[0]), float(edges[-1]))",
              "kin = load_kinematics(float(edges[0]), float(edges[-1]), args.kin_cap)")
p.write_text(s, encoding="utf-8", newline="\n")
import re
print("signature:", re.search(r"def load_kinematics\([^)]*\)", s).group(0))
for line in s.splitlines():
    if "load_kinematics(" in line and "def " not in line: print("call:", line.strip())
