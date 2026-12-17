import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
old = """kinematic slices within 10\\%; 9 of those are the slices the model was fitted
on, and of the 24 genuinely out-of-sample slices 13 close within 10\\%. The"""
new = """kinematic slices within 10\\%; 9 of those are the slices the model was fitted
on, and of the 24 held-out slices 13 close within 10\\%. That count is an
acceptance statistic rather than a measurement: the reference widths themselves
move by a median $2\\%$ between disjoint event halves, and 8 of the 36 slices sit
within one such fluctuation of the band edge. The"""
assert old in s
s = s.replace(old, new, 1)
# also replace the remaining "genuinely out-of-sample" wording (review item 4)
s = s.replace("genuinely out-of-sample", "held-out")
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
print("abstract qualified; 'genuinely out-of-sample' -> 'held-out'")
print("remaining occurrences of 'genuinely':", s.count("genuinely"))
