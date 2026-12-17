# -*- coding: utf-8 -*-
import sys, json, os
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\src"))
import numpy as np
from otus_fastsim.anchors import fit as af, cells as cellgrid

W = {'jpsi': (2.6, 3.55, 0.0005), 'psi2s': (3.5, 4.05, 0.001), 'ups': (8.5, 11.0, 0.001)}
OUT = {}

def load_chain(path, region):
    d = np.load(path)
    p = region + '__'
    if region + '__global_bin' in d.files:
        return d[p+'global_bin'], d[p+'event_index'], d[p+'weight']
    return d['global_bin'], d['event_index'], d['weight']

def hist(gb, w, region, drop):
    lo, hi, bw = W[region]
    nb = int(round((hi-lo)/bw))
    cell = gb // nb; b = gb % nb
    keep = np.array([cellgrid.cell_index(i,j) for i,j in cellgrid.cells_for('onia') if cellgrid.cell_index(i,j) not in drop])
    m = np.isin(cell, keep)
    c = np.bincount(b[m], weights=w[m], minlength=nb).astype(float)
    c2 = np.bincount(b[m], weights=w[m]**2, minlength=nb).astype(float)
    return c, c2, keep

# psi2s alpha/n
v2 = json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V2_alpha_n.json', encoding='utf-8'))
alpha = v2['states']['psi2s']['final']['alpha']; nn = v2['states']['psi2s']['final']['n']
res = {'alpha': alpha, 'n': nn, 'psi2s': {}}
o_gb,o_ev,o_w = load_chain('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/chain_o_conia_psi2s.npz','psi2s')
e_gb,e_ev,e_w = load_chain('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/chain_e_psi2s_v7_nominal_nominal.npz','psi2s')
for leg,(gb,w) in {'O':(o_gb,o_w),'E':(e_gb,e_w)}.items():
    c,c2,_ = hist(gb,w,'psi2s',{16})
    rows=[]
    for s0 in (0.02,0.025,0.03,0.035,0.04,0.05):
        r = af.fit_weighted_sim(c,c2,'psi2s',alpha=alpha,n=nn,background='quadratic',sigma0=s0)
        rows.append({'sigma0':s0,'A':float(r.params[0]),'mu':float(r.params[1]),'sigma':float(r.params[2]),
                     'b0':float(r.params[3]),'b1':float(r.params[4]),'b2':float(r.params[5]),
                     'objective':float(r.objective),'chi2_ndf':float(r.chi2_ndf),'converged':bool(r.converged)})
    res['psi2s'][leg]=rows

# biased_v1 m stats
for state in ('jpsi','psi2s','ups1s'):
    for tag in ('fsr','nofsr'):
        d = np.load(f'D:/otus_program_data/otus_fastsim/priors/biased_v1/{state}_{tag}_biased_v1.npz')
        m = d['m']; w = d['weight']
        mm = d['m_onium']; pt = d['pt']
        # pair pt from muons
        px = d['pt1']*np.cos(d['phi1']) + d['pt2']*np.cos(d['phi2'])
        py = d['pt1']*np.sin(d['phi1']) + d['pt2']*np.sin(d['phi2'])
        ptpair = np.hypot(px,py)
        res[f'{state}_{tag}'] = {'n':int(m.size),'m_min':float(m.min()),'m_max':float(m.max()),
            'm_onium_min':float(mm.min()),'m_onium_max':float(mm.max()),'m_onium_mean':float(mm.mean()),
            'm_onium_std':float(mm.std()), 'pt_ptpair_maxdiff':float(np.abs(pt-ptpair).max()),
            'pt_mean':float(pt.mean())}
json.dump(res, open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r3_l7l8/probe_psi2s_sigma0.json','w',encoding='utf-8'), indent=1, ensure_ascii=False)
print(json.dumps(res, indent=1))
