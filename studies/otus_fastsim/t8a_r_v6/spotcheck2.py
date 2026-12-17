import json, sys, os, numpy as np, hashlib, struct
sys.stdout.reconfigure(encoding="utf-8")
def keys_bytes(sh,row,ev):
    return b"".join(struct.pack("<hiq", int(s), int(r), int(e)) for s,r,e in zip(sh,row,ev))
for reg,lab in [("jpsi","e0_p1"),("z","e0_p3"),("psi2s","e3_p3"),("ups1s","e0_p2")]:
    d=json.load(open("D:/otus_program_data/otus_fastsim/truth/embed_v1/manifest_%s.json"%reg,encoding="utf-8"))
    for var in ("nominal","variation"):
        e=d["cells"][lab][var]
        with np.load(e["file"]) as f:
            keys=set(f.files)
            w=np.asarray(f["weight"]); sh=np.asarray(f["shard"]); row=np.asarray(f["row"]); ev=np.asarray(f["event_id"])
            extra=sorted(keys-{"cell","weight","pt1","eta1","phi1","pt2","eta2","phi2","q1","q2","shard","row","event_id"})
        kept=int(e["peak_kept"]); n=int(w.size)
        m=min(3000,kept)
        b=keys_bytes(sh[:m],row[:m],ev[:m])
        digs=[hashlib.sha256(b[i*14:(i+1)*14]).digest() for i in range(m)]
        asc=all(digs[i]<digs[i+1] for i in range(m-1))
        # sideband block order
        sb=n-kept
        ok_sb=True
        if sb>1:
            k=min(3000,sb)
            b2=keys_bytes(sh[kept:kept+k],row[kept:kept+k],ev[kept:kept+k])
            d2=[hashlib.sha256(b2[i*14:(i+1)*14]).digest() for i in range(k)]
            ok_sb=all(d2[i]<d2[i+1] for i in range(k-1))
        print(reg,lab,var,"n",n,"kept",kept,"sb",sb,"peak_sha_asc",asc,"sb_sha_asc",ok_sb,"extra",extra)
        if reg=="z":
            with np.load(e["file"]) as f:
                m0=np.asarray(f["m0"])
            print("   z m0:",m0.dtype,"n",m0.size,"min",float(m0.min()),"max",float(m0.max()),"mean",float(m0.mean()),
                  "median",float(np.median(m0)),"frac_81_101",float(np.mean((m0>=81)&(m0<101))))
