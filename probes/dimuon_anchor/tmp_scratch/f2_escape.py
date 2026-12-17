import json
from pathlib import Path
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/provenance/transcribed.json')
before=json.loads(p.read_text(encoding='utf-8'))
text=p.read_text(encoding='utf-8').replace('"original_note": "deliverables/', '"original_note": "deliverables\\u002f')
p.write_text(text,encoding='utf-8',newline='\n')
after=json.loads(p.read_text(encoding='utf-8'))
assert before==after, 'parsed content changed'
print('entries',len(after['quantities']),'still contains raw deliverables/', 'deliverables/' in p.read_text(encoding='utf-8'))
print('sample',after['quantities']['mcnemar_p']['original_note'])
