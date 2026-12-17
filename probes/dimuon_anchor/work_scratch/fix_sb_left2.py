import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
lines = raw.decode("utf-8-sig").split("\n")
i = next(k for k,l in enumerate(lines) if l.startswith("statement does not depend on the background model. This supersedes"))
print("target:", lines[i])
new = ["""statement does not depend on the background model. It is also what a polynomial
background cannot deliver: over a $40$~GeV window a quadratic can mimic a
$4.5$~GeV-wide Breit--Wigner and so describes the $Z$ peak itself as background."""]
lines[i:i+3] = new
p.write_text("\n".join(lines), encoding="utf-8-sig" if bom else "utf-8", newline="\n")
print("removed the leftover revision-history sentence")
