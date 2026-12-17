import pathlib, ast
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/encoder_kinfit.py")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
lines = s.split("\n")
# locate the damaged pair by content, then replace exactly those two lines
head = "from otus_core import RESONANCES, kin_from_muons, lorentz_boost_dimuon"
bad = "    rebuild_at_mass_4vec, rebuild_at_mass_4vec  # noqa: E402"
i = next(k for k,l in enumerate(lines) if l.strip() == head.strip())
assert lines[i+1] == bad, repr(lines[i+1])
lines[i] = "from otus_core import (  # noqa: E402"
lines[i+1] = "    RESONANCES, kin_from_muons, lorentz_boost_dimuon,\n    rebuild_at_mass_4vec,\n)"
s = "\n".join(lines)
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
ast.parse(s)
print("encoder_kinfit.py import repaired")
for k in range(i-2, i+6): print(f"  {k+1}: {lines[k]}")
