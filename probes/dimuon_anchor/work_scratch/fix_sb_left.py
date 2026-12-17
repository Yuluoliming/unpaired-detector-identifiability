import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
old = """signal dominated at $S/B\\simeq3.3$, and that statement does not depend on the
background model. This supersedes the $S/B=0.03$ figure quoted earlier, which came
from a quadratic background absorbing the $Z$ peak itself."""
new = """signal dominated at $S/B\\simeq3.3$, and that statement does not depend on the
background model. It is also what a polynomial background cannot deliver: over a
$40$~GeV window a quadratic can mimic a $4.5$~GeV-wide Breit--Wigner and so
describes the $Z$ peak itself as background."""
assert old in s
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
print("removed the leftover 'supersedes S/B=0.03' sentence")
