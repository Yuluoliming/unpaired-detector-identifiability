from pathlib import Path
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex')
s=p.read_text(encoding='utf-8')
assert s.count('0.0073')==1, s.count('0.0073')
s=s.replace('0.0073','0.0074',1)
p.write_text(s,encoding='utf-8',newline='\n')
print('ok')
