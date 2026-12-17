# -*- coding: utf-8 -*-
import glob,os
for f in sorted(glob.glob("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/*z*.json")): print(os.path.basename(f),os.path.getsize(f))
