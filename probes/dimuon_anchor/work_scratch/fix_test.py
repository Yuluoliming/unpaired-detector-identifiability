import pathlib, ast
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/rebuild_verification_4vec.py")
s = p.read_text(encoding="utf-8")
# 1. y must be compared in ABSOLUTE terms (y_before is ~1e-17, a relative test is meaningless)
s = s.replace('        ey = rel(r["y_after"], r["y_before"])',
              '        ey = abs(r["y_after"] - r["y_before"])   # absolute: y_before can be ~0')
s = s.replace('        ok = e1 < 1e-10 and e2 < 1e-10 and ep < 1e-10 and ey < 1e-10',
              '        ok = e1 < 1e-10 and e2 < 1e-10 and ep < 1e-10 and ey < 1e-10')
s = s.replace('f"err {e1:.1e}/{e2:.1e}  pairPt {ep:.1e}  y {ey:.1e}  {\'OK\' if ok else \'FAIL\'}")',
              'f"err {e1:.1e}/{e2:.1e}  pairPt {ep:.1e}  |dy| {ey:.1e}  {\'OK\' if ok else \'FAIL\'}")')
# 2. a rotation about the beam axis must rotate BOTH the pair phi and the rest-frame azimuth
s = s.replace('    rot = case(25.0, 0.0, 0.3 + np.pi / 2, 0.0, np.pi / 2, M0, M0)',
              '    # rotating the event rotates phi_pair AND the rest-frame azimuth by the\n'
              '    # same amount; rotating only one of them is a different configuration\n'
              '    rot = case(25.0, 0.0, 0.3 + np.pi / 2, 0.0, np.pi / 2 + np.pi / 2, M0, M0)')
p.write_text(s, encoding="utf-8", newline="\n")
ast.parse(s)
print("test fixed: absolute y comparison, and the rotation now rotates phi* too")
