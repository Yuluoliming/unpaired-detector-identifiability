import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
old = """direction but one combination is constrained about 96 times worse than the best.
What that fixes is not the individual resolutions. An earlier version reported a
$0.87\\%$ width agreement for a factor-2 momentum change as an identifiability
boundary; that used one inclusive width and is superseded, and the identified
quantity is a
mass direction rather than the individual components."""
new = """direction but one combination is constrained about 96 times worse than the best.
What is identified is therefore a projection of the response onto the mass
direction, not its individual components."""
assert old in s
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
print("abstract history removed; 'superseded' remaining:", s.count("superseded"))
