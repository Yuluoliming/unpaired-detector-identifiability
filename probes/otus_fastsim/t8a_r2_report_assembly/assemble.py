import os,sys
sys.stdout.reconfigure(encoding='utf-8')
base=r'C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim\t8a_r2_report_assembly'
out=r'C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\docs\T8a-r2_REPORT.md'
parts=[]
for i in range(0,10):
    p=os.path.join(base,f'sec{i}.md')
    if not os.path.exists(p):
        print('MISSING', p); continue
    with open(p,encoding='utf-8') as f: t=f.read().strip()
    parts.append(t)
    print(f'sec{i}.md', len(t), 'chars, starts:', t.splitlines()[0][:60])
doc='\n\n'.join(parts)+'\n'
with open(out,'w',encoding='utf-8',newline='\n') as f: f.write(doc)
print('WROTE', out, len(doc), 'chars')
import re
for line in doc.splitlines():
    if line.startswith('## '): print('  SECTION', line)