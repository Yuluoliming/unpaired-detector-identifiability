import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
p = os.path.join(ROOT, 'C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T4c_STATUS.md')
cur = open(p, encoding='utf-8').read().rstrip('\n')
add = open(os.path.join(ROOT, 'C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/t4c_report_drafts/status_append.md'), encoding='utf-8').read()
open(p, 'w', encoding='utf-8', newline='\n').write(cur + '\n\n' + add.lstrip('\n').rstrip('\n') + '\n')
print('bytes', os.path.getsize(p))