import re
from pathlib import Path
ROOT=Path('.').resolve()
roots=[ROOT/'release_src',ROOT/'release_artifacts',ROOT/'paper'/'snippets']
extra=[ROOT/'docs'/'paper_numbers'/'number_map.yaml',ROOT/'docs'/'paper_numbers'/'GENERATORS.yaml',ROOT/'docs'/'paper_numbers'/'checkpoint_arch_v26.json']
pats={
 'claude':re.compile(r'(?i)\bclaude\b'),
 'deepseek':re.compile(r'(?i)\bdeepseek\b'),
 'roundN':re.compile(r'(?i)\bround[ _-]?[0-9]+\b'),
 'Fnum':re.compile(r'\bF[0-9]+\)'),
 'RESPONSE_NOTES':re.compile(r'(?i)RESPONSE_NOTES|REVIEW_ROUND'),
 'deliverables':re.compile(r'deliverables/'),
 'cjk':re.compile(r'[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]'),
}
BIN={'.npz','.png','.pdf','.pt','.onnx','.gz','.zip','.root'}
files=[]
for root in roots:
    if root.is_file(): files.append(root)
    else:
        for p in root.rglob('*'):
            if p.is_file() and p.suffix.lower() not in BIN and '.git' not in p.parts: files.append(p)
files+=extra
cnt={k:[] for k in pats}
for p in files:
    try: lines=p.read_text(encoding='utf-8').splitlines()
    except Exception: continue
    for i,line in enumerate(lines,1):
        for k,rx in pats.items():
            if rx.search(line): cnt[k].append(f'{p.relative_to(ROOT)}:{i}: {line.strip()[:180]}')
for k,v in cnt.items():
    print(k,len(v))
    for h in v[:12]: print('  ',h)
print('files',len(files))