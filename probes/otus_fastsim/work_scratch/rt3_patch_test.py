import io
p = r"C:/Users/AhrixMarin/Desktop/otus_program/tests/otus_fastsim/unit/test_closure_keyedchain.py"
s = io.open(p, encoding="utf-8").read()
i = s.index("def test_grid_outside_is_dropped_never_clipped():")
new = io.open(r"C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/work_scratch/rt3_grid_test.txt", encoding="utf-8").read()
io.open(p, "w", encoding="utf-8", newline="\n").write(s[:i] + new)
print("ok")