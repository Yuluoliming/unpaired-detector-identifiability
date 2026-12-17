import json, math, sys, statistics as st
import numpy as np
from scipy import stats
sys.stdout.reconfigure(encoding="utf-8")
ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program\studies"
CELLS = ["width_ratio_pos_bar","width_ratio_neg_bar","width_ratio_pos_end","width_ratio_neg_end"]
CONF = 0.997

def band(paired):
    n = len(paired)
    t = stats.t.ppf(1 - (1-CONF)/4/2, n-1)
    F = t*math.sqrt(1+1/n)
    out = {}
    for c in CELLS:
        v = np.array([r["test"][c] for r in paired], float)
        cen = float(v.mean()); sd = float(v.std(ddof=1))
        out[c] = dict(centre=cen, sd=sd, half=0.033+F*sd)
    return F, out

def in_band(r, b, ref=None):
    for c in CELLS:
        x = r["test"][c]
        if x is None or not math.isfinite(x): return False
        cen = b[c]["centre"] if ref is None else ref
        if abs(x-cen) > b[c]["half"]: return False
    return True

def verdict(k, n):
    if stats.binom.cdf(k, n, 0.5) < 0.003: return "response_not_found"
    if stats.binom.sf(k-1, n, 0.5) < 0.003: return "response_found"
    return "undetermined"

def readings(r):
    v = [x for x in r["loss_t"].values() if x is not None]
    v += [r["probe_z"][k] for k in ["med_m","s68_m","mcos","msin","asym_pt"]]
    return v

def passes(r):
    v = readings(r); m = len(v)
    thr = stats.t.ppf(1-(1-CONF)/m/2, 19)
    return max(abs(x) for x in v) <= thr, m, thr

# ---- made-up checks
fake = [{"test": {c: x for c in CELLS}} for x in [0.99,0.995,1.0,1.005,1.01]]
F5, b5 = band(fake)
t4 = stats.t.ppf(1-0.003/8, 4)
sd = float(np.std([0.99,0.995,1.0,1.005,1.01], ddof=1))
print("fake: sd obtained", sd, "expected 0.0079057; centre", b5[CELLS[0]]["centre"], "expected 1.0")
print("fake: F obtained", F5, "expected", t4*math.sqrt(1.2), " half", b5[CELLS[0]]["half"], "expected", 0.033+t4*math.sqrt(1.2)*sd)
vchk = {}
exp = {(0,10):"response_not_found",(1,10):"response_not_found",(10,10):"response_found"}
# hand: P(X<=0)=1/1024=0.00098<0.003 ->not_found; P(X<=1)=11/1024=0.0107 -> not; P(X>=1)... k=1: sf(0)=0.999 -> undetermined
exp = {(0,10):"response_not_found",(1,10):"undetermined",(10,10):"response_found",
       (7,30):"response_not_found",(8,30):"undetermined",(23,30):"undetermined"}
# 7/30: P(X<=7)=0.0026<0.003 -> not_found ; 8: 0.0081 ; 23: P(X>=23)=0.0026 -> found
exp[(23,30)] = "response_found"
for (k,n),e in exp.items():
    g = verdict(k,n)
    print("verdict", k, "of", n, "expected", e, "obtained", g, "OK" if g==e else "MISMATCH")
    vchk[f"{k}_of_{n}"] = dict(expected=e, obtained=g, p_le=float(stats.binom.cdf(k,n,.5)), p_ge=float(stats.binom.sf(k-1,n,.5)))
# in-band check on fake
print("fake in band run at 1.0:", in_band(fake[2], b5), " run at 1.2:", in_band({"test":{c:1.2 for c in CELLS}}, b5))

# ---- real
P = json.load(open(ROOT+r"\IDN-B6\S2_paired_runs.json", encoding="utf-8"))["runs"]
U = json.load(open(ROOT+r"\IDN-B6\S4_unpaired_runs.json", encoding="utf-8"))["runs"]
res = {"made_up_checks": vchk}
def info(R):
    return dict(n=len(R), archs=sorted(set(r["arch"] for r in R)), trainings=sorted(set(r["training"] for r in R)),
                seed_min=min(r["seed"] for r in R), seed_max=max(r["seed"] for r in R),
                steps=sorted(set(r["steps"] for r in R)), n_invalid=[r["n_invalid"] for r in R])
res["paired_info"]=info(P); res["unpaired_info"]=info(U)
F, b = band(P)
res["F"]=F; res["band"]=b
nP=len(P)
kt = sum(in_band(r,b,ref=1.0) for r in P)
res["paired_at_truth"]=dict(k=kt,n=nP,verdict=verdict(kt,nP))
kb = sum(in_band(r,b) for r in U); nU=len(U)
res["unpaired_in_band"]=dict(k=kb,n=nU,verdict=verdict(kb,nU))
res["unpaired_per_cell_inside"]={c: sum(1 for r in U if abs(r["test"][c]-b[c]["centre"])<=b[c]["half"]) for c in CELLS}
mx=[max(abs(r["test"][c]-b[c]["centre"])/b[c]["half"] for c in CELLS) for r in U]
res["unpaired_max_norm_dev"]=dict(per_run=mx,min=min(mx),median=float(np.median(mx)),max=max(mx))
def ms(a): a=np.array(a,float); return float(a.mean()), float(a.std(ddof=1))
res["unpaired_cell_mean_sd"]={c: dict(zip(["mean","sd"],ms([r["test"][c] for r in U]))) for c in CELLS}
def wr(R):
    w=[r["test"]["width_ratio"] for r in R]; m,s=ms(w)
    mm,ms_=ms([r["test"]["mass_width_ratio"] for r in R])
    return dict(wr_mean=m,wr_sd=s,wr_min=min(w),wr_max=max(w),mwr_mean=mm,mwr_sd=ms_)
res["width_unpaired"]=wr(U); res["width_paired"]=wr(P)
cu=np.array([r["test"]["corr_pm"] for r in U],float); cp=np.array([r["test"]["corr_pm"] for r in P],float)
res["corr_pm"]=dict(unp_mean=float(cu.mean()),unp_absmean=float(abs(cu).mean()),unp_absmax=float(abs(cu).max()),pair_mean=float(cp.mean()))
def diffs(R):
    a=np.array([r["test"][CELLS[0]]-r["test"][CELLS[1]] for r in R]); e=np.array([r["test"][CELLS[2]]-r["test"][CELLS[3]] for r in R])
    return a,e
a,e=diffs(U); ap,ep=diffs(P)
res["charge_diff"]=dict(unp_bar_mean=float(a.mean()),unp_bar_absmax=float(abs(a).max()),unp_end_mean=float(e.mean()),unp_end_absmax=float(abs(e).max()),
                        pair_bar_mean=float(ap.mean()),pair_end_mean=float(ep.mean()))
def be(R): return float(np.median([(r["test"][CELLS[0]]+r["test"][CELLS[1]])/2-(r["test"][CELLS[2]]+r["test"][CELLS[3]])/2 for r in R]))
res["median_bar_minus_end"]=dict(unpaired=be(U),paired=be(P))
pr=[passes(r) for r in U]
res["sample_checks"]=dict(n_pass=sum(p[0] for p in pr),n=nU,m_values=sorted(set(p[1] for p in pr)),thr_values=sorted(set(float(p[2]) for p in pr)),
    max_abs_per_run=[max(abs(x) for x in readings(r)) for r in U])
# data oddities
odd=[]
for nm,R in (("P",P),("U",U)):
    for i,r in enumerate(R):
        for k in ("arch","training","seed","steps","n_invalid","seconds","test","loss_t","probe_z"):
            if k not in r: odd.append((nm,i,"missing",k))
        for c in CELLS+["width_ratio","corr_pm","mass_width_ratio"]:
            v=r["test"].get(c)
            if v is None or not math.isfinite(v): odd.append((nm,i,"nonfinite",c))
        for k,v in r["loss_t"].items():
            if v is None: odd.append((nm,i,"null loss_t",k))
res["oddities"]=odd
json.dump(res,open(ROOT+r"\REV9\REV9_result.json","w",encoding="utf-8"),indent=1,default=lambda o: o.item() if hasattr(o,"item") else str(o))
def p(k): print(k, json.dumps(res[k], default=str))
for k in ["paired_info","unpaired_info","F","band","paired_at_truth","unpaired_in_band","unpaired_per_cell_inside","width_unpaired","width_paired","corr_pm","charge_diff","median_bar_minus_end","unpaired_cell_mean_sd","oddities"]: p(k)
mm=res["unpaired_max_norm_dev"]; print("maxdev", mm["min"],mm["median"],mm["max"])
print("maxdev per run", [round(x,3) for x in mx])
sc=dict(res["sample_checks"]); sc.pop("max_abs_per_run"); print("sample", sc, "max of max", max(res["sample_checks"]["max_abs_per_run"]))
