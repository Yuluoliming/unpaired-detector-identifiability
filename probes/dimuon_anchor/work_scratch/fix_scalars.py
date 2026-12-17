import pathlib, ast, re
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/boost_roundtrip.py")
s = p.read_text(encoding="utf-8")
# make every kinematic value a python float as soon as it is extracted
s = s.replace('    k1, k2 = kin_from_muons(mu1), kin_from_muons(mu2)\n    obs0 =',
              '    k1, k2 = kin_from_muons(mu1), kin_from_muons(mu2)\n'
              '    for _k in (k1, k2):\n'
              '        for _n in list(_k):\n'
              '            _k[_n] = float(np.asarray(_k[_n]).reshape(-1)[0])\n    obs0 =')
s = s.replace('    n1, n2 = kin_from_muons(r1), kin_from_muons(r2)\n    obs1 =',
              '    n1, n2 = kin_from_muons(r1), kin_from_muons(r2)\n'
              '    for _k in (n1, n2):\n'
              '        for _n in list(_k):\n'
              '            _k[_n] = float(np.asarray(_k[_n]).reshape(-1)[0])\n    obs1 =')
s = s.replace('    m1r, m2r = kin_from_muons(r1r), kin_from_muons(r2r)',
              '    m1r, m2r = kin_from_muons(r1r), kin_from_muons(r2r)\n'
              '    for _k in (m1r, m2r):\n'
              '        for _n in list(_k):\n'
              '            _k[_n] = float(np.asarray(_k[_n]).reshape(-1)[0])')
p.write_text(s, encoding="utf-8", newline="\n")
ast.parse(s)
print("scalars coerced to float")
