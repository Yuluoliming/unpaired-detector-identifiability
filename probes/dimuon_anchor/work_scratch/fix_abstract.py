import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
old = """bin), the learned response reproduces the per-slice mass resolution in 29 of 36
kinematic slices within 10\\%; 12 of those are the slices the model was fitted
on, and of the 24 genuinely out-of-sample slices 13 close within 10\\%."""
new = """bin), the learned response reproduces the per-slice mass resolution in 22 of 36
kinematic slices within 10\\%; 9 of those are the slices the model was fitted
on, and of the 24 genuinely out-of-sample slices 13 close within 10\\%."""
assert old in s
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
print("abstract sentence corrected")
