import re, sys, io
sys.stdout.reconfigure(encoding="utf-8")
def rd(p):
    raw = open(p, "rb").read()
    for enc in ("utf-8", "utf-16"):
        try:
            return raw.decode(enc).splitlines()
        except Exception:
            pass
A, B = rd("a/REV3_table.txt"), rd("b/table_b.txt")
tok = re.compile(r"([A-Za-z_0-9]+)=(-?[0-9.]+(?:e[-+]?\d+)?)")
def vals(line):
    return [(k, float(v)) for k, v in tok.findall(line)]
def find(lines, *parts):
    hit = [l for l in lines if all(p in l for p in parts)]
    assert len(hit) == 1, (parts, len(hit))
    return hit[0]
worst = 0.0; n = 0
zmap = {"Zonly": "R7a Z ", "Jonly": "R7a J ", "ZplusJ": "R7a both "}
for za, zb in zmap.items():
    for ca, cb in (("charge", "withQ"), ("nocharge", "noQ")):
        for k in (2, 1, 0):
            la = find(A, "R7(a) k={} {} {} rho".format(k, za, ca))
            lb = find(B, zb + cb + " k={} rho".format(k))
            va, vb = vals(la), vals(lb)
            va = [x for x in va if x[0] != "k"]; vb = [x for x in vb if x[0] != "k"]
            assert [x[0] for x in va] == [x[0] for x in vb], (va, vb)
            d = max(abs(x[1] - y[1]) for x, y in zip(va, vb)); worst = max(worst, d); n += len(va)
            if k == 2 or d > 2e-4:
                print("{:7s} {:8s} k={} maxdiff {:.4f} | ".format(za, ca, k, d) + " ".join("{:.3f}".format(x[1]) for x in vb))
print("R7(a): numbers compared", n, "worst", worst)
# floors
fa = [l for l in A if l.startswith("R7(c) floor_p")]
fb = [l for l in B if re.match(r"^[0-9.e-]+ [0-9.]+ \|", l)]
print("floor rows", len(fa), len(fb))
w = 0.0
for la, lb in zip(fa, fb):
    va = dict(vals(la)); xb = [float(x) for x in lb.split("|")[1].split()]
    xa = [va[k] for k in ("a_g0", "eps_g0", "kappa_g0", "a_g1", "eps_g1", "kappa_g1")]
    w = max(w, max(abs(p - q) for p, q in zip(xa, xb)))
print("R7(c) worst", w)
for key in ("R7b", "negative", "自查", "R8a Z Z=split noQ", "R8b sigQ=0.001 both", "R8b sigQ=0.003 both", "R8c", "R7e", "R7h P1 k=2 median", "R7f k=2 G=0 pT=200", "R7d"):
    for l in B:
        if key in l:
            print(l[:250])
