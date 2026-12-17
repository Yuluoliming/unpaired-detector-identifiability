import sys, os, json, time
sys.path.insert(0, "code")
import numpy as np
import t4b_g4_common as C
import t4b_g4_run as R

t0 = time.time()
p_zp = C.load_npz_prior(R.ZPRIOR, "ups1s")
p_e5 = C.load_npz_prior(R.UPS1S_V1, "ups1s")
p_no = C.concat_priors([p_zp, p_e5])
p_fs = p_e5  # structural stand-in only for this smoke test
spec = C.REGIONS["ups1s"]
sm_no = C.smear_prior(p_no, C.DEFAULT_SEED)
sm_fs = C.smear_prior(p_fs, C.DEFAULT_SEED)
k_no = C.kinematics(p_no, sm_no)
k_fs = C.kinematics(p_fs, sm_fs)
tm_no = R._tier_masks(k_no)
tm_fs = R._tier_masks(k_fs)
print("noFSR n", p_no["n"], "acc", int(np.count_nonzero(R._accept(k_no))), "FSRstandin n", p_fs["n"], "acc", int(np.count_nonzero(R._accept(k_fs))))
for tier in ("all", "eta_acc", "anchor_acc"):
    rec = R._tier_record(tier, k_no, k_fs, spec, tm_no[tier], tm_fs[tier], "probe_" + tier)
    print(tier, "n", rec["n_pairs_noFSR"], rec["n_pairs_FSR"], "status", rec["status"])
    for m in R.MODELS:
        print("  ", m, "dmu", rec["dmu_over_mu"][m], "dsig", rec["dsigma_over_sigma"][m])

# zprior-only variant block (normally inside analyse_state)
sm_zp = C.smear_prior(p_zp, C.DEFAULT_SEED)
k_zp = C.kinematics(p_zp, sm_zp)
tm_zp = R._tier_masks(k_zp)
for tier in ("all", "eta_acc", "anchor_acc"):
    zr = R._tier_record(tier, k_zp, k_fs, spec, tm_zp[tier], tm_fs[tier], "probe_zp_" + tier)
    print("zprior-only", tier, "n", zr["n_pairs_noFSR"], zr["n_pairs_FSR"], "status", zr["status"],
          "dmuA", zr["dmu_over_mu"]["modelA"], "dsigA", zr["dsigma_over_sigma"]["modelA"])

# OTUS reference with ups1s spec (target = our noFSR as stand-in)
basis = {"k_no": k_no, "k_fs": k_fs, "mask_no": tm_no["anchor_acc"], "mask_fs": tm_fs["anchor_acc"]}
ot = R.otus_reference(basis, spec, C.DEFAULT_SEED, "probe")
print("otus status", ot.get("status"), "n", ot.get("n_pairs_total"), "elapsed", round(time.time()-t0,1))
for v, sec in (ot.get("variants") or {}).items():
    print("variant", v, "n", sec["n_pairs"])
    for comp, zrec in sec["pooled"].items():
        print("   ", comp, "n", zrec["n_pairs_noFSR"], zrec["n_pairs_FSR"], "status", zrec["status"])
        for m in R.MODELS:
            print("      ", m, "dmu", zrec["dmu_over_mu"][m], "dsig", zrec["dsigma_over_sigma"][m])
ok = 0
for v, sec in (ot.get("variants") or {}).items():
    for key in ("per_cell_vs_our_FSR", "per_cell_vs_our_noFSR"):
        ok += sum(1 for c in sec[key] if c.get("status") == "ok")
print("otus ok cell blocks", ok)
