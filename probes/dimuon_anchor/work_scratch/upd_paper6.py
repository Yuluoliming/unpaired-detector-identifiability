import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
s = p.read_text(encoding="utf-8")
subs = [
 ("reproduces the per-slice mass resolution in 28 of 36 kinematic slices within",
  "reproduces the per-slice mass resolution in 29 of 36 kinematic slices within"),
 ("rather than as a single number: 28 of 36 kinematic slices close within 10\\%, the",
  "rather than as a single number: 29 of 36 kinematic slices close within 10\\%, the"),
 ("per-slice mass closure scatter & 10\\% (tolerance), median ratios 0.964-0.984 & measured \\\\",
  "per-slice mass closure scatter & 10\\% (tolerance), median ratios 1.004-1.023 & measured \\\\"),
 ("$\\Upsilon(1S)$ (1.668\\% to 1.204\\%, a factor 0.72), while the encoded mass",
  "$\\Upsilon(1S)$ (1.170\\% to 0.843\\%, a factor 0.72), while the encoded mass"),
]
for old, new in subs:
    if old not in s:
        print("MISS:", old[:52])
    s = s.replace(old, new)
p.write_text(s, encoding="utf-8", newline="\n")
print("done")
