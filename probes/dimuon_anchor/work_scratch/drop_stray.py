import pathlib, ast
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/encoder_kinfit.py")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
lines = raw.decode("utf-8-sig").split("\n")
stray = "from otus_core import rebuild_at_mass_4vec  # corrected inverse boost"
n = len(lines)
lines = [l for l in lines if l.strip() != stray]
print(f"removed {n - len(lines)} stray line(s)")
s = "\n".join(lines)
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
ast.parse(s)
print("syntax OK")
for k in range(45, 52): print(f"  {k+1}: {lines[k]}")
