
s=open('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex',encoding='utf-8').read()
for a in [r'fix only $a_0^2+2', r'widths fix only $a_0^2+2']:
    print(repr(a), s.count(a))
    import re
    for m in re.finditer(re.escape(a),s):
        print('...',s[max(0,m.start()-60):m.end()+40].replace('\n',' '))
