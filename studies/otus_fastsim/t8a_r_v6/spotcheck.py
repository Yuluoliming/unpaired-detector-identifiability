import json, sys, os, numpy as np, glob, hashlib
sys.stdout.reconfigure(encoding="utf-8")
for reg in ["jpsi","psi2s","ups1s","z"]:
    d=json.load(open("D:/otus_program_data/otus_fastsim/truth/embed_v1/manifest_%s.json"%reg,encoding="utf-8"))
    print("==",reg,"seed_base",d["seed_base"],"max_peak",d["max_peak_pairs"],"store",d["storage"]["root"])
    print("  sigma_source",json.dumps(d.get("sigma_source"),ensure_ascii=False)[:400])
    print("  variant_windows",json.dumps(d["variant_windows"],ensure_ascii=False)[:500])
    if d.get("z_mass_sampling"): print("  z_mass_sampling",json.dumps(d["z_mass_sampling"],ensure_ascii=False)[:400])
    print("  storage",json.dumps({k:v for k,v in d["storage"].items() if k!="store_order"},ensure_ascii=False)[:500])
    lab=sorted(d["cells"])[0]; ent=d["cells"][lab]; e=ent["nominal"]
    path=os.path.join(".",e["file"])
    with np.load(path) as f:
        keys=set(f.files)
        cell=np.asarray(f["cell"]); w=np.asarray(f["weight"]); sh=np.asarray(f["shard"]); row=np.asarray(f["row"]); ev=np.asarray(f["event_id"])
        f32=[k for k in ("pt1","eta1","phi1","pt2","eta2","phi2")]
        ranks=[]
        for k in f32:
            a=np.asarray(f[k]); ranks.append((k,str(a.dtype),float(np.nanmin(a)),float(np.nanmax(a))))
        q1=np.asarray(f["q1"]); q2=np.asarray(f["q2"])
    n=cell.size; kept=e["peak_kept"]
    print("  ",lab,"n",n,"peak_kept",kept,"celluniq",np.unique(cell).tolist(),"cell_dtype",cell.dtype,
          "w1",int(np.count_nonzero(w==1.0)),"wneg",int(np.count_nonzero(w<0)),"keys_extra",sorted(keys-{"cell","weight","pt1","eta1","phi1","pt2","eta2","phi2","q1","q2","shard","row","event_id"}))
    # sha256 order check on the peak block (first kept entries)
    m=min(2000,kept)
    idb=np.stack([sh[:m].astype(np.int16),row[:m],ev[:m]],axis=1).tobytes()
    digs=[hashlib.sha256(idb[i*14:(i+1)*14]).digest() for i in range(m)]
    print("   sha256 strictly ascending (first %d):"%m, all(digs[i]<digs[i+1] for i in range(m-1)))
    print("   q1",np.unique(q1).tolist(),"q2",np.unique(q2).tolist(),"shard range",int(sh.min()),int(sh.max()),"row range",int(row.min()),int(row.max()),
          "dtypes sh/row/ev",str(sh.dtype),str(row.dtype),str(ev.dtype))
    print("   fields4vec",[(k,t,round(a,4),round(b,4)) for k,t,a,b in ranks])
