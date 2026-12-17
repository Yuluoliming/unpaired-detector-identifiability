from pathlib import Path
for rel in ['C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/figures/paper_figure_index.json','D:/otus_program_data/dimuon_anchor/datasets/dimuon_pairs_v1/manifest.json','D:/otus_program_data/dimuon_anchor/datasets/dimuon_pairs_ss_v1/manifest.json','C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_isolation.json']:
    t=Path(rel).read_text(encoding='utf-8')
    print('==',rel,len(t))
    for key in ['AhrixMarin','ahrixmarin','otus_rebirth','miktex','MikTeX']:
        i=t.find(key)
        if i>=0: print(key, repr(t[max(0,i-80):i+120]))
