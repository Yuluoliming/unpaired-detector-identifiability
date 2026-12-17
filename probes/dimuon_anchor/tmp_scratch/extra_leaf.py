import json,sys
sys.path.insert(0,'C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml')
from compare_closure_repro import walk
o=dict(walk(json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json'))))
n=dict(walk(json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/r3_closure_repro16m/hist_validation.json'))))
print([(k,n[k]) for k in n if k not in o])
print('old-only',[(k,o[k]) for k in o if k not in n])
