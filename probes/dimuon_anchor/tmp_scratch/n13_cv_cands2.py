
exec(open('C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/n13_cv_cands.py').read().split("print('total candidates'")[0])
for k,(qid,v,f,hits) in enumerate(cands):
    if k<4: continue
    print('###',qid,v,f,'|',qs[qid].get('description','')[:100])
    for i,s,cells in hits: print(' row',i,cells[0],'|',cells[1][:180])
