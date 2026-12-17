from pathlib import Path
for f in ['C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/STATUS_FOLLOWUP.md','C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/REPORT_FOLLOWUP_2026-11-04.md','C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/RESPONSE_NOTES_ROUND3_2026-11-04.md','C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/analysis/DATA_WIDTH_ESTIMATORS_2026-11-04.md']:
    t=Path(f).read_text(encoding='utf-8')
    print(f,len(t),'sections',t.count('## '),'E1' if '### E1' in t else '')
print('STATUS tail:')
print(Path('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/STATUS_FOLLOWUP.md').read_text(encoding='utf-8')[-600:])
