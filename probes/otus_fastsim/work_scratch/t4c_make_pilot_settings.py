import sys, os
sys.path.insert(0, os.path.abspath("code"))
import t4c_settings as S
PARAMS = [(0, 0), (1, 4), (2, 4), (2, 6), (3, 6), (4, 8)]
os.makedirs("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t4c_k3_pilot", exist_ok=True)
for st in (443, 100443, 553):
    for (p, r) in PARAMS:
        tag = "pow%g_ref%g" % (p, r) if p else "unbiased"
        path = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t4c_k3_pilot/set_%d_%s.txt" % (st, tag)
        S.write_settings(path, st, p, r)
        print("wrote", path)
