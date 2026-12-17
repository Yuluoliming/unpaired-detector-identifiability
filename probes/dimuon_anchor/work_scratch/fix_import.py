import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py")
s = p.read_text(encoding="utf-8")
old = "from ml.shape_objective import load_shape_targets  # noqa: E402"
new = ("from ml.shape_objective import (load_position_targets,  # noqa: E402\n"
       "                               load_shape_targets)")
assert old in s
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("import fixed")
