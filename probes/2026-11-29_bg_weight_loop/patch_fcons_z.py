# -*- coding: utf-8 -*-
import io
p = r"probes/2026-11-29_bg_weight_loop/fcons_z.py"
s = io.open(p, encoding="utf-8").read()
old = """    c = lambda i, j: a[:, [i, j]].astype(np.float64)"""
new = """    c = lambda i, j: np.concatenate([a[:, i], a[:, j]]).astype(np.float64)"""
assert old in s
s = s.replace(old, new, 1)
io.open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched")