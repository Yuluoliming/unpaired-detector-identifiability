from pathlib import Path
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex'); s=p.read_text(encoding='utf-8')
start=s.index('The same conclusion follows from the calibration-level posterior')
end=s.index('\n\n', s.index('with a correlation of $-0.77$'))+2
old=s[start:end]
print('LEN',len(old)); print(repr(old[-80:]))
assert '1.4' in old and '-0.77' in old and old.count('The same conclusion')==1
s=s[:start]+s[end:]
p.write_text(s,encoding='utf-8')
print('deleted',len(old))
