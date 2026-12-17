from pathlib import Path
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex')
b=p.read_bytes()
edits=[(b'$+0.1062$',b'$+0.1056$'),
       (b'$[+0.0088,+0.282]$',b'$[+0.0091,+0.277]$'),
       (b'The $9.9\\times$ family advantage and $p=0.023$',b'The $9.9\\times$ family advantage and $p=0.021$')]
for old,new in edits:
    n=b.count(old)
    print(old[:40], 'count', n)
    assert n==1, (old,n)
    b=b.replace(old,new)
p.with_suffix('.tex.bak_g1b').write_bytes(p.read_bytes())
p.write_bytes(b)
print('written')
