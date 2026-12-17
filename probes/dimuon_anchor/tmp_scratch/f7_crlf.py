from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
b = p.read_bytes()
assert b"\r\n" not in b, b.count(b"\r\n")
b2 = b.replace(b"\n", b"\r\n")
p.write_bytes(b2)
print("bytes", len(b2), "crlf", b2.count(b"\r\n"))
