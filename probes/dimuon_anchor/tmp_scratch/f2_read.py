# -*- coding: utf-8 -*-
for path,rng in [('C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/tools/check_paper_numbers.py',(1,150)),('C:/Users/AhrixMarin/Desktop/otus_program/archive/dimuon_anchor/release_outputs/tools/build_release.py',None)]:
    print('='*30,path)
    if rng:
        lines=open(path,encoding='utf-8').read().splitlines()
        for n in range(rng[0]-1,min(rng[1],len(lines))): print(f'{n+1:4d} {lines[n]}')
    else:
        s=open(path,encoding='utf-8').read()
        i=s.find('PATCHES')
        print(s[i:i+4200])
