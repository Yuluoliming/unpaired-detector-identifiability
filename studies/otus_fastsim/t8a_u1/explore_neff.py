
import numpy as np, os, sys, json
sys.path.insert(0, os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code"))
import t4c_k6_common as K, t4c_k6_run as R
CACHE=os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t4c_k56",'cache')
def load_sd(state,kind,side):
    tag='%s_%s_%s'%(kind,state,side)
    with np.load(os.path.join(CACHE,tag+'.npz')) as z:
        sd={k:z[k] for k in z.files}
    sd['meta']=json.load(open(os.path.join(CACHE,tag+'.json'),encoding='utf-8'))
    return sd
def gen_mask(state,kind,side):
    paths=R.side_paths(state,kind,side)
    p=K.load_priors(paths,state,with_weight=(kind=='biased'),need_weight=(kind=='biased'))
    m=((p['pt1']>2.5)&(np.abs(p['eta1'])<2.5)&(p['pt2']>2.5)&(np.abs(p['eta2'])<2.5))
    return m,p
for state in ('jpsi','psi2s','ups1s'):
  for side in ('noFSR','FSR'):
    for kind in ('ref','biased'):
        sd=load_sd(state,kind,side); m,p=gen_mask(state,kind,side)
        assert sd['m_reco'].size==m.size, (state,kind,side,sd['m_reco'].size,m.size)
        ieta=sd['ieta']; ipt=sd['ipt']; w=sd['w']
        print('%s %s %-6s n=%6d pass=%.4f  n_pass=%d'%(state,side,kind,m.size,m.mean(),m.sum()))
        if kind=='ref':
            # per-cell n_eff after mask, in fit window
            spec=K.REF_STATES[state]['region']
            cid=ieta.astype(np.int32)*5+ipt.astype(np.int32)
            neff_pass=[]; neff_raw=[]
            for c in range(20):
                idx=np.flatnonzero(cid==c)
                h,sw2=K.hist_w(sd['m_reco'][idx],w[idx],spec)
                ws=K.window_stats(h,sw2,spec)
                neff_raw.append(round(ws['n_eff'],0))
                idx2=idx[m[idx]]
                h2,sw22=K.hist_w(sd['m_reco'][idx2],w[idx2],spec)
                ws2=K.window_stats(h2,sw22,spec)
                neff_pass.append(round(ws2['n_eff'],0))
            print('   ref n_eff per cell raw     ', neff_raw)
            print('   ref n_eff per cell masked  ', neff_pass)
