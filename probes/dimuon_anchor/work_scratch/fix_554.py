import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
assert r"reproduces all $555$ recorded values" in s
s = s.replace(r"reproduces all $555$ recorded values",
              r"reproduces all $554$ recorded values", 1)
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
print("555 -> 554")
