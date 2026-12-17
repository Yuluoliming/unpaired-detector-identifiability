# -*- coding: utf-8 -*-
t=open('C:/Users/AhrixMarin/Desktop/otus_program/archive/dimuon_anchor/release_outputs/tools/build_release.py',encoding='utf-8').read()
for name in ['check_paper_numbers.py','extract_paper_numbers.py']:
    i=t.find('"'+name+'"')
    print('====',name,'at',i)
    print(t[i:i+4000])
