"""D1: D4-grid (|eta| x pT) muon counts for every paired gen-reco dataset present locally.

Grid: |eta| edges 0/0.6/1.2/1.8/2.4 ; pT edges 3.5/5/8/15/40/200 GeV (4x5 = 20 cells).
Underflow pT<3.5, overflow pT>=200, |eta|>=2.4 counted separately (abseta_overflow).
Every four-vector is (px,py,pz,E) in GeV; pT = hypot(px,py); eta = 0.5*ln((E+pz)/(E-pz)).
"""
import json, math, os
from pathlib import Path
import numpy as np

RAW = Path(r"D:\otus_program_data\otus_fastsim\data_inventory\raw")
RAW.mkdir(parents=True, exist_ok=True)

ETA_EDGES = [0.0, 0.6, 1.2, 1.8, 2.4]
PT_EDGES = [3.5, 5.0, 8.0, 15.0, 40.0, 200.0]


def kin(v):
    """v: (...,4) float -> (pt, eta, valid).

    eta is computed as arcsinh(pz/pT) (pseudorapidity), NOT 0.5*ln((E+pz)/(E-pz)):
    the truth/reco four-vectors are stored as float32, and for a high-pT muon the
    float32 rounding of E-pz swamps the real value (an E=600 GeV muon has
    E-pz ~ m^2/(2E) ~ 1e-5 GeV while float32 spacing at 600 is ~6e-5), which
    spuriously produced |eta| up to 6.9.  For |pdgId|=13 with pT >= 2 GeV the
    difference between pseudorapidity and rapidity is O((m/pT)^2) < 3e-3, i.e.
    below the coarseness of the D4 grid.
    """
    px, py, pz, e = v[..., 0].astype(np.float64), v[..., 1].astype(np.float64), \
                    v[..., 2].astype(np.float64), v[..., 3].astype(np.float64)
    pt = np.hypot(px, py)
    valid = (pt > 0) & (e > 0) & np.isfinite(pt) & np.isfinite(e) & np.isfinite(pz)
    eta = np.arcsinh(np.divide(pz, pt, out=np.zeros_like(pt), where=pt > 0))
    return pt, eta, valid


def grid(pt, eta, valid):
    pt = np.asarray(pt)[valid]
    ab = np.abs(np.asarray(eta)[valid])
    counts = [[0] * 5 for _ in range(4)]
    ab_ov = int(np.count_nonzero(ab >= ETA_EDGES[-1]))
    under = int(np.count_nonzero(pt < PT_EDGES[0]))
    over = int(np.count_nonzero(pt >= PT_EDGES[-1]))
    for i in range(4):
        in_eta = (ab >= ETA_EDGES[i]) & (ab < ETA_EDGES[i + 1])
        for j in range(5):
            in_pt = (pt >= PT_EDGES[j]) & (pt < PT_EDGES[j + 1])
            counts[i][j] = int(np.count_nonzero(in_eta & in_pt))
    rng_pt = [float(pt.min()), float(pt.max())] if pt.size else [None, None]
    rng_ab = [float(ab.min()), float(ab.max())] if ab.size else [None, None]
    return counts, under, over, ab_ov, rng_pt, rng_ab


def write(name, payload):
    p = RAW / f"D1_cells_{name}.json"
    p.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    return p


def one(name, dataset, path, truth, reco, status=None, matched_mask=None,
        truth_fields=None, reco_fields=None, method="", extra=None):
    tpt, teta, tval = kin(truth)
    rpt, reta, rval = kin(reco)
    if matched_mask is None:
        matched_mask = np.ones(len(tpt), dtype=bool)
    # truth: every valid generator muon (all rows)
    c_ta, u_ta, o_ta, a_ta, r_ta, ra_ta = grid(tpt, teta, tval)
    # truth muons restricted to matched rows
    c_tm, u_tm, o_tm, a_tm, r_tm, ra_tm = grid(tpt[matched_mask], teta[matched_mask], tval[matched_mask])
    # reco muons restricted to matched rows
    c_rm, u_rm, o_rm, a_rm, r_rm, ra_rm = grid(rpt[matched_mask], reta[matched_mask], rval[matched_mask])
    payload = {
        "dataset": dataset,
        "path": str(path),
        "n_rows": int(truth.shape[0]),
        "eta_edges": ETA_EDGES,
        "pt_edges": PT_EDGES,
        "counts": c_tm,
        "underflow_pt": u_tm, "overflow_pt": o_tm, "abseta_overflow": a_tm,
        "pt_range": r_tm, "abseta_range": ra_tm,
        "gen_fields": truth_fields or ["truth(px,py,pz,E) GeV"],
        "reco_fields": reco_fields or ["reco(px,py,pz,E) GeV"],
        "method": method,
        "counts_semantics": "counts = generator(truth) muons from matched rows (match_status==0)",
        "counts_reco": c_rm, "underflow_pt_reco": u_rm, "overflow_pt_reco": o_rm,
        "abseta_overflow_reco": a_rm, "pt_range_reco": r_rm, "abseta_range_reco": ra_rm,
        "counts_truth_all_rows": c_ta, "underflow_pt_truth_all_rows": u_ta,
        "overflow_pt_truth_all_rows": o_ta, "abseta_overflow_truth_all_rows": a_ta,
        "pt_range_truth_all_rows": r_ta, "abseta_range_truth_all_rows": ra_ta,
    }
    if extra:
        payload.update(extra)
    write(name, payload)
    tot = sum(map(sum, c_tm))
    print(f"{name:44s} rows={truth.shape[0]:>9d} gen_mu={tot:>9d} reco_mu={sum(map(sum,c_rm)):>9d} "
          f"gen pt[{r_tm[0]:.2f},{r_tm[1]:.1f}] |eta|max={ra_tm[1]:.3f}")
    return payload


# ---------------- 1) Delphes pilot pairs (P1a) ----------------
import h5py

P = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes\paired\delphes_pilot_pairs.h5"
print("### delphes_pilot_pairs.h5")
with h5py.File(P, "r") as f:
    for g in ("jpsi", "upsilon1s", "z"):
        truth = f[g]["truth"][:]; reco = f[g]["reco"][:]
        st = f[g]["match_status"][:]
        one(f"delphes_pilot_pairs_{g}", f"delphes_pilot_pairs[{g}]", P, truth, reco, st,
            matched_mask=(st == 0),
            truth_fields=["truth(px,py,pz,E) GeV", "match_status", "delta_r", "row_index", "split", "component_id"],
            reco_fields=["reco(px,py,pz,E) GeV"],
            method="uproot-free h5py read; truth/reco arrays (N,2,4) float32, slot order mu- then mu+; "
                   "matched rows = match_status==0 (both muons matched, charge exact + DeltaR<0.1)",
            extra={"match_status_counts": {str(k): int(v) for k, v in zip(*np.unique(st, return_counts=True))}})
    for g in ("misspec_jpsi", "misspec_z"):
        truth = f[g]["truth"][:]; reco = f[g]["reco"][:]; st = f[g]["match_status"][:]
        one(f"delphes_pilot_pairs_{g}", f"delphes_pilot_pairs[{g}]", P, truth, reco, st,
            matched_mask=(st == 0),
            method="same schema; misspecified-card control sample (NOT a physics sample)",
            extra={"match_status_counts": {str(k): int(v) for k, v in zip(*np.unique(st, return_counts=True))}})
    for g in ("replay_jpsi", "replay_upsilon1s", "replay_z"):
        truth = f[g]["truth"][:]; reco = f[g]["reco"][:]          # reco (64,1000,2,4)
        st = f[g]["match_status"][:]                              # (64,1000)
        # align with status.reshape(-1) = replica*1000 + row  ->  (64,1000,...) ordering
        t_flat = np.broadcast_to(truth[None, ...], (reco.shape[0],) + truth.shape).reshape(-1, 2, 4)
        r_flat = reco.reshape(-1, 2, 4)
        s_flat = st.reshape(-1)
        one(f"delphes_pilot_pairs_{g}", f"delphes_pilot_pairs[{g}]", P, t_flat, r_flat, s_flat,
            matched_mask=(s_flat == 0),
            method="replica stack flattened: truth duplicated x64, reco (64,1000,2,4)->(64000,2,4); "
                   "replicas identified by run index + output sha256 (no detector seed recorded)")

# ---------------- 2) Delphes calibration pairs ----------------
C = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes\calibration\delphes_pairs_calib.h5"
print("### delphes_pairs_calib.h5")
with h5py.File(C, "r") as f:
    for g in ("jpsi", "upsilon1s", "z", "misspec_jpsi", "misspec_z"):
        truth = f[g]["truth"][:]; reco = f[g]["reco"][:]; st = f[g]["match_status"][:]
        one(f"delphes_pairs_calib_{g}", f"delphes_pairs_calib[{g}]", C, truth, reco, st,
            matched_mask=(st == 0),
            method="same schema as P1a; Delphes 3.5.1 + pinned low-mass card, seed 20261018; "
                   "2500 events per region",
            extra={"match_status_counts": {str(k): int(v) for k, v in zip(*np.unique(st, return_counts=True))}})

# ---------------- 3) CMS Open Data 12353 derived pairs ----------------
D = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes\opendata\DYJetsToLL_pairs_1m.h5"
print("### DYJetsToLL_pairs_1m.h5")
with h5py.File(D, "r") as f:
    g = "DYJetsToLL"
    truth = f[g]["truth"][:]; reco = f[g]["reco"][:]; st = f[g]["match_status"][:]
    one("DYJetsToLL_pairs_1m", g, D, truth, reco, st, matched_mask=(st == 0),
        truth_fields=["truth(px,py,pz,E) GeV", "gen_index", "match_status", "extra_reco_muons"],
        reco_fields=["reco(px,py,pz,E) GeV"],
        method="real CMS full-simulation reduced NanoAOD (record 12353); 1,000,000 events adapted, "
               "pair = leading two generator muons |pdgId|=13 status 1; matched rows = match_status==0 (both)",
        extra={"match_status_counts": {str(k): int(v) for k, v in zip(*np.unique(st, return_counts=True))},
               "source_file": str(f[g].attrs.get("source_file", ""))})

# ---------------- 4) jpsi_reco.npz (otus_rebirth) ----------------
J = r"C:\Users\AhrixMarin\Desktop\otus_rebirth\work\sim\jpsi_reco.npz"
print("### jpsi_reco.npz")
z = np.load(J)
tp = np.stack([np.stack([np.zeros(len(z["truth_pt1"])), np.zeros(len(z["truth_pt1"]))], 1)], 0)  # placeholder unused
# build cartesian four-vectors is impossible (no phi for truth_pt2/eta2); use (pt,eta) directly
t_pt = np.stack([z["truth_pt1"], z["truth_pt2"]], axis=1).astype(np.float64)
t_eta = np.stack([z["truth_eta1"], z["truth_eta2"]], axis=1).astype(np.float64)
r_pt = np.stack([z["reco_pt1"], z["reco_pt2"]], axis=1).astype(np.float64)
r_eta = np.stack([z["reco_eta1"], z["reco_eta2"]], axis=1).astype(np.float64)

def grid_pteta(pt, eta):
    return grid(pt.ravel(), eta.ravel(), np.ones(pt.size, dtype=bool))

c_t, u_t, o_t, a_t, r_t, ra_t = grid_pteta(t_pt, t_eta)
c_r, u_r, o_r, a_r, r_r, ra_r = grid_pteta(r_pt, r_eta)
payload = {
    "dataset": "jpsi_reco", "path": J, "n_rows": int(len(t_pt)),
    "eta_edges": ETA_EDGES, "pt_edges": PT_EDGES,
    "counts": c_t, "underflow_pt": u_t, "overflow_pt": o_t, "abseta_overflow": a_t,
    "pt_range": r_t, "abseta_range": ra_t,
    "gen_fields": ["truth_m(GeV)", "truth_pt(GeV)", "truth_y", "truth_pt1", "truth_eta1", "truth_pt2", "truth_eta2"],
    "reco_fields": ["reco_m(GeV)", "reco_pt", "reco_y", "reco_phi", "reco_pt1", "reco_eta1", "reco_phi1",
                    "reco_pt2", "reco_eta2", "reco_phi2"],
    "method": "npz stores pT and eta directly per muon (no four-vectors); every row is a matched J/psi "
              "gen-reco pair, so no match_status cut is needed",
    "counts_semantics": "counts = generator(truth) muons, all rows",
    "counts_reco": c_r, "underflow_pt_reco": u_r, "overflow_pt_reco": o_r,
    "abseta_overflow_reco": a_r, "pt_range_reco": r_r, "abseta_range_reco": ra_r,
}
write("jpsi_reco", payload)
print(f"{'jpsi_reco':44s} rows={len(t_pt):>9d} gen_mu={sum(map(sum,c_t)):>9d} reco_mu={sum(map(sum,c_r)):>9d} "
      f"gen pt[{r_t[0]:.2f},{r_t[1]:.1f}] |eta|max={ra_t[1]:.3f}")
print("DONE ->", RAW)
