import sys, json
from pathlib import Path
import numpy as np, torch
from scipy.optimize import least_squares
REPO = Path(".").resolve()
for d in ("scripts","scripts_joint","scripts_sota","C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/upsilon","C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts/paired"):
    sys.path.insert(0, str(REPO/d))
import structured_width_ladder as ladder
WINDOW = {"jpsi": (3.0369, 3.1569), "z": (70.0, 110.0)}

def rhw(v):
    q16,q84 = np.quantile(v,[0.16,0.84]); return float((q84-q16)/2)

model, ck, cfg = ladder.load_frozen_model("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_A_inDomainCalib/best_model.pt", torch.device("cpu"))
model.eval()
res = ladder.resolve_joint_config(cfg)
arrays,_,_,_ = ladder.load_joint_regions(res, num_samples=None, use_cache=True, log=lambda m: None)

def muon_kin(values):
    pt = np.stack([np.hypot(values[:,0],values[:,1]), np.hypot(values[:,4],values[:,5])],axis=1)
    eta = np.abs(np.arcsinh(values[:,[2,6]]/np.maximum(pt,1e-12)))
    return pt, eta

# ---- J/psi pooled background fit: gaussian + linear over window
x = ladder.mass8(np.asarray(arrays["jpsi"]["x_test"],dtype=np.float64))
lo,hi = WINDOW["jpsi"]
x = x[(x>=lo)&(x<=hi)]
counts, edges = np.histogram(x, bins=24)
centers = 0.5*(edges[1:]+edges[:-1])
def model_shape(p, c):
    amp, mu, sig, b0, b1 = p
    g = amp*np.exp(-0.5*((c-mu)/sig)**2)
    bg = b0 + b1*(c-mu)
    return g+bg
p0 = [counts.max(), 3.0969, 0.025, np.median(counts[:3]), 0.0]
sol = least_squares(lambda p: (model_shape(p,centers)-counts)/np.sqrt(np.maximum(counts,1.0)), p0,
                    bounds=([0,3.08,0.005,0,-1e5],[1e5,3.11,0.1,1e4,1e5]))
amp,mu,sig,b0,b1 = sol.x
gauss_int = amp*sig*np.sqrt(2*np.pi)
bg_int = (b0)*60.0
print(f"J/psi pooled: mu={mu:.4f} sig={sig*1e3:.1f} MeV, gauss_int={gauss_int:.0f}, bg_int={bg_int:.0f}, f_bg={bg_int/(gauss_int+bg_int):.3f}")

# per-cell f_bg with same procedure
pt, eta = muon_kin(np.asarray(arrays["jpsi"]["x_test"],dtype=np.float64))
pair_pt, pair_eta = pt.mean(axis=1), eta.mean(axis=1)
cell = json.loads(Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/resolution_kernel/kernel_spec_recommended.json").read_text())["provenance"]["cell_table"]
print("\nper-cell J/psi background fractions:")
for c in cell:
    if c["region"]!="jpsi": continue
    m = (pair_eta>=c["eta_range"][0])&(pair_eta<c["eta_range"][1])&(pair_pt>=c["pt_range"][0])&(pair_pt<c["pt_range"][1])
    vals = x[m & (x>=lo) & (x<=hi)] if False else ladder.mass8(np.asarray(arrays["jpsi"]["x_test"],dtype=np.float64))[m]
    vals = vals[(vals>=lo)&(vals<=hi)]
    if len(vals)<200: continue
    cnt, edg = np.histogram(vals, bins=24)
    cen = 0.5*(edg[1:]+edg[:-1])
    try:
        s = least_squares(lambda p:(model_shape(p,cen)-cnt)/np.sqrt(np.maximum(cnt,1)), 
                          [cnt.max(),3.0969,0.025,np.median(cnt[:3]),0.0],
                          bounds=([0,3.08,0.005,0,-1e5],[1e5,3.11,0.1,1e4,1e5]), max_nfev=200)
        a,mu2,sg,b02,_ = s.x
        fbg = (b02*60.0)/max(a*sg*np.sqrt(2*np.pi)+b02*60.0,1.0)
    except Exception:
        fbg = float("nan")
    print(f"  eta {c['eta_range'][0]:.1f}-{c['eta_range'][1]:.1f} pT {c['pt_range'][0]:.0f}-{c['pt_range'][1]:.0f}: n={len(vals)}, f_bg={fbg:.3f}, sig={sg*1e3:.1f} MeV")

# ---- Z diagnostics
xz = ladder.mass8(np.asarray(arrays["z"]["x_test"],dtype=np.float64))
lz,hz = WINDOW["z"]
xz = xz[(xz>=lz)&(xz<=hz)]
zz = ladder.mass8(np.asarray(arrays["z"]["z_test"],dtype=np.float64))
zz = zz[(zz>=lz)&(zz<=hz)]
print(f"\nZ: n_x={len(xz)}, n_z={len(zz)}")
print(f"Z data x: median {np.median(xz):.3f}, robust {rhw(xz)*1e3:.1f} MeV, std {np.std(xz)*1e3:.1f} MeV")
print(f"Z prior z: median {np.median(zz):.3f}, robust {rhw(zz)*1e3:.1f} MeV, std {np.std(zz)*1e3:.1f} MeV")
print(f"Z required_std = sqrt(var_x - var_z) = {np.sqrt(max(np.var(xz)-np.var(zz),0))*1e3:.1f} MeV")
print(f"Z required_robust = sqrt(rhw_x^2 - rhw_z^2) = {np.sqrt(max(rhw(xz)**2-rhw(zz)**2,0))*1e3:.1f} MeV")
# DY sideband estimate: regions 70-80 and 100-110
sb_lo = xz[(xz>=70)&(xz<=80)]; sb_hi = xz[(xz>=100)&(xz<=110)]
peak = xz[(xz>=80)&(xz<=100)]
print(f"Z windows: sideband_lo n={len(sb_lo)}, sideband_hi n={len(sb_hi)}, peak n={len(peak)}")
print(f"approx DY fraction under peak (linear bg) = {(len(sb_lo)+len(sb_hi))/2 * 20/len(peak):.3f}")
