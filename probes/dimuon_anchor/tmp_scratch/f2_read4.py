# -*- coding: utf-8 -*-
s=open('C:/Users/AhrixMarin/Desktop/otus_program/archive/dimuon_anchor/release_outputs/tools/build_release.py',encoding='utf-8').read()
for term in ['GENERATORS','derive_checkpoint','paper_numbers/','sources']:
    print('='*20,term)
    start=0
    while True:
        i=s.find(term,start)
        if i<0: break
        print('---at',i)
        print(s[max(0,i-400):i+700])
        start=i+1
