# -*- coding: utf-8 -*-
import os, sys, json
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code"))
sys.path.insert(0, os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t4c_k56"))
import e2e_lowstat as E
import t4c_k6_run as R
FAKE = E.FAKE
no = os.path.join(FAKE, "jpsi_nofsr_biased_v1.npz")
fs = os.path.join(FAKE, "jpsi_fsr_biased_v1.npz")
E.patch(no, fs)
rec = R.run_k6_state("jpsi", use_cache=True, bootstrap=20, bootstrap_seed=20261109)
for c in rec["cells"]:
    if c["label"] in ("e3p0", "e3p1", "e3p2"):
        print(c["label"], "status", c["status"], "n_eff", c["n_eff_noFSR"], c["n_eff_FSR"])
        print("  bootstrap:", json.dumps(c.get("bootstrap"), default=str)[:300])
        print("  err_paired_boot A mu:", c["dmu_over_mu"]["modelA"].get("err_paired_boot"))
        print("  err_paired_moments A mu:", c["dmu_over_mu"]["modelA"].get("err_paired_moments"))
print("summary moments:", rec["summary"].get("paired_err_available_moments"))
