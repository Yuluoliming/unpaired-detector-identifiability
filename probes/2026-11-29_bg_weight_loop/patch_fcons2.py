import io
p = r"probes/2026-11-29_bg_weight_loop/fcons.py"
s = io.open(p, encoding="utf-8").read()
s = s.replace('c, win, lo, hi = B.masks("J")', 'c, win, lo, hi, _x = B.masks("J")', 1)
io.open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched")
