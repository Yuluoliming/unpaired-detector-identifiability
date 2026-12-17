# -*- coding: utf-8 -*-
s=open('C:/Users/AhrixMarin/Desktop/otus_program/archive/dimuon_anchor/release_outputs/tools/build_release.py',encoding='utf-8').read()
i=s.find('"check_paper_numbers.py": [')
print(s[i:i+3500])
print('='*40,'COPY LISTS')
for key in ['PAPER_NUMBERS','paper_numbers','release_src','release_artifacts','def copy']:
    j=s.find(key)
    print('---',key,j)
    if j>0: print(s[max(0,j-300):j+800])
