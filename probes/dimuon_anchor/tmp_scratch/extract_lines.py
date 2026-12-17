# -*- coding: utf-8 -*-
specs=[('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/deliverables/00_QUESTIONS_unanswerable.md',['0.33','12','7','68%']),
('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/FIVE_ACCEPTED_2026-11-04.md',['11,368','2,358','3.0–3.2']),
('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/mc/00_mg5_pythia_setup.md',['90.791','90.808','8.318']),
('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/CHECK_75p4MeV_2026-11-04.md',['6.00','69.92']),
('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/deliverables/00_SAME_ESTIMATOR_RERUN_2026-11-03.md',['McNemar']),
('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/CURRENT_VALUES.md',['0.965'])]
for f,keys in specs:
    print('###',f)
    for i,l in enumerate(open(f,encoding='utf-8').read().splitlines(),1):
        if any(k in l for k in keys): print(i,repr(l))
