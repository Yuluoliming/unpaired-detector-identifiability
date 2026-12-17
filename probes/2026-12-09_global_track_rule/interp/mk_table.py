import json
A=json.load(open('gi_fit_results_kb1.json'))['configurations']; B=json.load(open('gi_fit_results_p1.json'))['configurations']
rows=[("J/psi","Jpsi|rule, SS all","rule on OS, SS all","N","N"),("psi(2S)","psi2S|rule, SS all","rule on OS, SS all","N","N"),
("Upsilon x3","Ups|all|weighted, reference N","all (12-04)","Nnp","Nnp"),("Upsilon x3","Ups|glob|weighted, reference N","rule, both signs","Nnp","N"),("Upsilon x3","Ups|glob, SS all|weighted, reference N","rule OS, SS all","Nnp","N"),
("Z","Z|all","all (12-04)","Nnp","Nnp"),("Z","Z|glob","rule, both signs","Nnp","N"),("Z","Z|glob, SS all","rule OS, SS all","Nnp","N")]
def f(R,cfg,v):
    r=R[cfg]['variants'][v];d=r['combined_delta1e4'];s=r['combined_s']
    return "%+.2f +- %.2f | %.4f +- %.4f | %.0f/%d" % (d['mean'],d['err'],s['mean'],s['err'],r['sum_fixed_chi2'],r['sum_fixed_ndf'])
print("| region | data | excl. | 12-04 fields: delta | s | chi2/bins | new fields (model N, pass-weighted): delta | s | chi2/bins |")
for lab,cfg,dn,va,vb in rows:
    ex=",".join(B[cfg]['excluded_cells']) or "-"; ex0=",".join(A[cfg]['excluded_cells']) or "-"
    print("| %s | %s | %s (12-04 fields: %s) | %s | %s |"%(lab,dn,ex,ex0,f(A,cfg,va),f(B,cfg,vb)))
print()
print("new fields, unweighted Nnp:")
for lab,cfg,dn,va,vb in rows[2:]:
    print(lab,dn,f(B,cfg,"Nnp"))
