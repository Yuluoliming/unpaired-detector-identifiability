import json, glob, sys, numpy as np
from pathlib import Path
from scipy import optimize
from dimuon_anchor.measure_anchor import fit_slice
from dimuon_anchor.paths import DATA, OUT

def main():
    ETA=[0.0,0.6,1.2,1.8]
    PTLO,PTHI=40.0,200.0
    JLO,JHI=2.80,3.30
    ZLO,ZHI=78.0,102.0
    ptbins=np.linspace(PTLO,PTHI,41)
    jmass=np.linspace(JLO,JHI,251)
    zmass=np.linspace(ZLO,ZHI,121)
    max_shards=int(sys.argv[1]) if len(sys.argv)>1 else 99
    files=sorted(glob.glob(str(DATA / 'datasets' / 'dimuon_pairs_v1' / 'part-*.npz')))[:max_shards]
    Jm={i:[] for i in range(3)}; Jp={i:[] for i in range(3)}
    Zm={i:[] for i in range(3)}; Zp={i:[] for i in range(3)}
    for fn in files:
        z=np.load(fn)
        m=z['m']; apt=0.5*(z['pt1']+z['pt2']); ae=0.5*(np.abs(z['eta1'])+np.abs(z['eta2']))
        base=(apt>=PTLO)&(apt<PTHI)&(ae>=ETA[0])&(ae<ETA[-1])
        for i in range(3):
            sel=base&(ae>=ETA[i])&(ae<ETA[i+1])
            js=sel&(m>=JLO)&(m<JHI); zs=sel&(m>=ZLO)&(m<ZHI)
            if js.any(): Jm[i].append(m[js].astype(np.float64)); Jp[i].append(apt[js].astype(np.float64))
            if zs.any(): Zm[i].append(m[zs].astype(np.float64)); Zp[i].append(apt[zs].astype(np.float64))
        print(fn,'ok',flush=True)

    def fit_gauss_bkg(x, y, tag):
        y=np.asarray(y,float); x=np.asarray(x,float)
        x0=float(np.mean(x)); d=x-x0
        f=lambda xx,A,mu,sig,b0,b1,b2: A*np.exp(-0.5*((xx-mu)/sig)**2)+b0+b1*(xx-x0)+b2*(xx-x0)**2
        base=float(np.median(np.sort(y)[:max(3,len(y)//6)]))
        peak=float(max(y.max()-base,1.0))
        p0=[peak,float(x[np.argmax(y)]),1.0,base,0.0,0.0]
        bnd=([0,x[0],0.05,0,-np.inf,-np.inf],[np.inf,x[-1],10.0,np.inf,np.inf,np.inf])
        sig=np.sqrt(np.clip(y,1,None))
        popt,pcov=optimize.curve_fit(f,x,y,p0=p0,bounds=bnd,sigma=sig,absolute_sigma=True,maxfev=200000)
        perr=np.sqrt(np.clip(np.diag(pcov),0,None))
        return {'mu':float(popt[1]),'mu_err':float(perr[1]),'sigma':float(popt[2]),'sigma_err':float(perr[2]),'rel_sigma':float(popt[2]/popt[1]),'n':float(y.sum()),'tag':tag}

    def hist_of(vals,bins): return np.histogram(np.concatenate(vals),bins=bins)[0].astype(float) if vals else np.zeros(len(bins)-1)
    out={'bins':{'eta':ETA,'pt':[PTLO,PTHI],'jpsi_mass':[JLO,JHI],'z_mass':[ZLO,ZHI]},'cells':[]}
    jcent=0.5*(jmass[1:]+jmass[:-1]); zcent=0.5*(zmass[1:]+zmass[:-1])
    for i in range(3):
        jm=np.concatenate(Jm[i]); jpt=np.concatenate(Jp[i]); zm=np.concatenate(Zm[i]); zpt=np.concatenate(Zp[i])
        jh=np.histogram(jm,bins=jmass)[0].astype(float)
        jr=fit_slice(jh,jcent,{'fit':[JLO,JHI],'sb':((2.80,2.90),(3.20,3.30)),'natural':0.0},kind='gauss',tag=f'jpsi{i}')
        zraw=np.histogram(zm,bins=zmass)[0].astype(float)
        zr=fit_gauss_bkg(zcent,zraw,f'zraw{i}')
        jp=np.histogram(jpt,bins=ptbins)[0].astype(float); zp=np.histogram(zpt,bins=ptbins)[0].astype(float)
        jpdf=jp/max(jp.sum(),1); zpdf=zp/max(zp.sum(),1)
        ratio=np.where(zp>0,jpdf/np.maximum(zpdf,1e-12),0.0)
        norm=float(np.sum(ratio*zp))
        if norm>0: ratio=ratio/norm
        # weights per Z event
        ib=np.clip(np.digitize(zpt,ptbins)-1,0,len(ratio)-1)
        w=ratio[ib]
        zw=np.histogram(zm,bins=zmass,weights=w)[0]
        zrw=fit_gauss_bkg(zcent,zw,f'zrw{i}')
        out['cells'].append({'ieta':i,'eta':[ETA[i],ETA[i+1]],'n_jpsi':int(jm.size),'n_z':int(zm.size),
            'jpsi_fit':jr.get('fit'),'z_raw_fit':zr,'z_weighted_fit':zrw,
            'jpsi_pT_hist':jp.tolist(),'z_pT_hist':zp.tolist(),'z_pT_weight':ratio.tolist(),
            'z_mass_raw':zraw.tolist(),'z_mass_weighted':zw.tolist(),'z_mass_centers':zcent.tolist()})
    (OUT / 'ml').mkdir(parents=True, exist_ok=True)
    (OUT / 'ml' / 'matched_pt_jpsi_z_raw.json').write_text(json.dumps(out,allow_nan=False),encoding='utf-8')
    for c in out['cells']:
        print('cell',c['ieta'],'nJ',c['n_jpsi'],'nZ',c['n_z'])
        for k in ('jpsi_fit','z_raw_fit','z_weighted_fit'):
            f=c[k]
            if f: print(' ',k,'sigma',round(f['sigma'],4),'mu',round(f['mu'],3),'rel',f['rel_sigma'])
    print('wrote', OUT / 'ml' / 'matched_pt_jpsi_z_raw.json')

if __name__ == "__main__":
    main()
