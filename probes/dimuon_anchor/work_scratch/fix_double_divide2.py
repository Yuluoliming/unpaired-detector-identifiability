"""Replace `<log expr> / 5` with `<log expr>` in the sample() argument.

The earlier regex could not handle the nested parentheses of
``np.log(np.maximum(pt, 1e-6))``. This matches the exact literal instead, in every
file that passes it.
"""
import pathlib

LITERALS = [
    ("np.log(np.maximum(pt, 1e-6))", "np.log(np.maximum(pt, 1e-6))"),
    ("np.log(pt)", "np.log(pt)"),
    ("torch.log(pt_t.clamp_min(1e-3))", "torch.log(pt_t.clamp_min(1e-3))"),
    ("torch.log(pt)", "torch.log(pt)"),
]

fixed = []
for f in sorted(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml").glob("*.py")) + sorted(pathlib.Path("work").glob("*.py")):
    s = f.read_text(encoding="utf-8")
    if "sample(" not in s:
        continue
    orig = s
    for old, new in LITERALS:
        if old in s:
            s = s.replace(old, new)
    if s != orig:
        f.write_text(s, encoding="utf-8", newline="\n")
        fixed.append(f.as_posix())
print(f"fixed {len(fixed)} files")
for x in fixed:
    print("  ", x)
