# -*- coding: utf-8 -*-
p="C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/STATUS.md"
s=open(p,encoding="utf-8").read()
s=s.replace("| N9 | Few-percent instrument / Two truth ensembles | TODO |","| N9 | Few-percent instrument / Two truth ensembles | DONE |")
s=s.rstrip()+"\n"+open("C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/n9_block.md",encoding="utf-8").read()
open(p,"w",encoding="utf-8").write(s)
print(len(s))
