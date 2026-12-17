import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
sys.path.insert(0, "code")
import t4b_g4_common as C
import t4b_g4_run as R

t0 = time.time()
p = C.load_npz_prior(R.ZPRIOR, "jpsi")
sm = C.smear_prior(p, C.DEFAULT_SEED)
k = C.kinematics(p, sm)
mask = R._accept(k)
basis = {"k_no": k, "k_fs": k, "mask_no": mask, "mask_fs": mask}
spec = C.REGIONS["jpsi"]
out = R.otus_reference(basis, spec, C.DEFAULT_SEED, "smoke")
print("elapsed", round(time.time()-t0,1))
print("status", out.get("status"), "n_total", out.get("n_pairs_total"))
for v in out.get("variants", {}):
    sec = out["variants"][v]
    print(v, "n_pairs", sec["n_pairs"], "pooled keys", list(sec["pooled"]))
    pr = sec["pooled"]["vs_our_FSR"]
    print("  pooled vs_our_FSR n", pr["n_pairs_noFSR"], pr["n_pairs_FSR"],
          "dmu A", pr["dmu_over_mu"]["modelA"],
          "dsig A", pr["dsigma_over_sigma"]["modelA"])
bad = 0
for v in out.get("variants", {}):
    for key in ("per_cell_vs_our_FSR", "per_cell_vs_our_noFSR"):
        for c in out["variants"][v][key]:
            if c.get("status") != "ok":
                bad += 1
print("non-ok otus cell blocks:", bad)
print("json size", len(json.dumps(C.json_clean(out))))
