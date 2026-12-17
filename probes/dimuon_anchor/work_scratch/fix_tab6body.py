import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
old = """the same-sign shape. The signal fraction moves from $76.8\\%$ to $76.3\\%$ --- a
$0.5\\%$ change --- while the individual background fractions move by tens of"""
new = """the same-sign shape. The signal fraction moves from $76.8\\%$ to $76.3\\%$ --- half a
percentage point, or $0.7\\%$ in relative terms --- while the individual background
fractions move by tens of"""
assert old in s
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
print("body wording made precise")
