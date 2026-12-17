import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py")
s = p.read_text(encoding="utf-8")
old = '''    rep = {"regions": regions, "anchor_bins": n_bins, "bins_used": used,'''
new = '''    # record what was ACTUALLY used, split by kind: a single "anchor_bins"
    # number hid the fact that the Z contributed only position constraints.
    rep = {"regions": regions, "shape_bins_available": n_shape,
           "position_bins_available": n_pos, "bins_used": used,'''
assert old in s, "report anchor missing"
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("report dict fixed")
