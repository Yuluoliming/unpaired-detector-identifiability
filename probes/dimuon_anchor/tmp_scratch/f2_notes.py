import yaml,json
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
notes=['C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/deliverables/00_QUESTIONS_unanswerable.md','C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/FIVE_ACCEPTED_2026-11-04.md','C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/mc/00_mg5_pythia_setup.md','C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/CHECK_75p4MeV_2026-11-04.md','C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/deliverables/00_SAME_ESTIMATOR_RERUN_2026-11-03.md','C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/CURRENT_VALUES.md']
for qid,q in d['quantities'].items():
    s=q.get('source') or {}
    if s.get('file') in notes:
        print('='*70)
        print(qid)
        print(json.dumps(q,indent=1,ensure_ascii=False))
        print('occurrences:',[(o['text'],o['section']) for o in d['occurrences'] if o['quantity']==qid])
