import sys, json
from pathlib import Path
import numpy as np, torch
REPO = Path(".").resolve()
for d in ("scripts","scripts_joint","scripts_sota","C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/upsilon","C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts/paired"):
    sys.path.insert(0, str(REPO/d))
import structured_width_ladder as ladder
WINDOW = {"jpsi": (3.0369, 3.1569), "z": (70.0, 110.0)}
cell = json.loads(Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/resolution_kernel/kernel_spec_recommended.json").read_text())["provenance"]["cell_table"]
def rhw(v):
    q16, q84 = np.quantile(v, [0.16, 0.84]); return float((q84-q16)/2)
model, ck, cfg = ladder.load_frozen_model("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_A_inDomainCalib/best_model.pt", torch.device("cpu"))
model.eval()
res = ladder.resolve_joint_config(cfg)
arrays,_,_,_ = ladder.load_joint_regions(res, num_samples=None, use_cache=True, log=lambda m: None)
print(f"{'region':5s} {'eta':9s} {'pT':10s} {'data_rob':>8s} {'model_win':>9s} {'ratio':>6s} | {'model_nowin':>10s} {'ratio':>6s}")
for region in ("jpsi","z"):
    z = np.asarray(arrays[region]["z_test"], dtype=np.float64)
    pt = np.stack([np.hypot(z[:,0],z[:,1]), np.hypot(z[:,4],z[:,5])], axis=1)
    eta = np.abs(np.arcsinh(z[:,[2,6]]/np.maximum(pt,1e-12)))
    pair_pt, pair_eta = pt.mean(axis=1), eta.mean(axis=1)
    m8 = ladder.mass8(z)
    matrix, _ = ladder.decode_with_sigma(model, z, draws=16, batch_size=8192, device=torch.device("cpu"), seed=20261019)
    lo, hi = WINDOW[region]
    for c in cell:
        if c["region"] != region: continue
        mask = ((pair_eta>=c["eta_range"][0])&(pair_eta<c["eta_range"][1])&(pair_pt>=c["pt_range"][0])&(pair_pt<c["pt_range"][1]))
        if mask.sum() < 30: continue
        dec = matrix[mask]
        dec_win = dec[(dec>=lo)&(dec<=hi)]
        if len(dec_win) < 50: continue
        data_rob = rhw(np.asarray([0.0])) if False else float(c["sigma_res_physical"])
        win_rob = rhw(dec_win); nowin_rob = rhw(dec.reshape(-1))
        print(f"{region:5s} {c['eta_range'][0]:.1f}-{c['eta_range'][1]:.1f} {c['pt_range'][0]:.0f}-{c['pt_range'][1]:.0f} {data_rob*1e3:8.1f} {win_rob*1e3:9.1f} {win_rob/data_rob:6.3f} | {nowin_rob*1e3:10.1f} {nowin_rob/data_rob:6.3f}")
