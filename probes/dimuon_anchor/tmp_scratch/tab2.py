
import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/anchor_mixture_fwhm.json'))
cells=[c for c in d['cells'] if c['in_train12']]
cells.sort(key=lambda c:(c['ieta'],c['ipt']))
tot=sum(c['yield_events'] for c in cells)
eta3=sum(c['yield_events'] for c in cells if c['ieta']==3)
for c in cells:
    print('| %d (%.1f–%.1f) | %d (%.0f–%.0f) | %s | %.2f |'%(c['ieta'],c['abseta'][0],c['abseta'][1],c['ipt'],c['apt'][0],c['apt'][1],format(c['yield_events'],',.1f'),c['sigma']*1000))
print('total yield',format(tot,',.1f'),'eta3 share %.2f%%'%(100*eta3/tot))
print('counts',d['cell_counts'])
