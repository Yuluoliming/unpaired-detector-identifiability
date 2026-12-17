import io
p = r"C:\Users\AhrixMarin\Desktop\otus_program\tests\otus_fastsim\unit\test_anchors_fit.py"
s = io.open(p, encoding="utf-8").read()
q = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure\v4_tests_fragment.py"
frag = io.open(q, encoding="utf-8").read()
assert s.count("    floor = 1e-6 * 10.0") == 1
s = s.replace("    floor = 1e-6 * 10.0", "    floor = 1e-6 * 8.0")
i = s.index("def _psi2s_1e5_toy")
s = s[:i] + frag + "\n"
io.open(p, "w", encoding="utf-8", newline="\n").write(s)
print("ok")