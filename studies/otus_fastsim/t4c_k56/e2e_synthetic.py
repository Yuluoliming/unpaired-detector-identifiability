# -*- coding: utf-8 -*-
"""End-to-end functional test of the K6/K5 code on synthetic weighted data.

Creates fake "biased" npz + manifest + batches files under
work/t4c_k56_work/fake_biased/ (4 batches per side, same seeds on both sides)
and patches the BIAS_* module globals so the production code paths run
unchanged.  No file outside work/t4c_k56_work/ is written.
"""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "code"))
import t4c_k6_common as K
import t4c_k6_run as R
import t4c_k5_run as K5
import t4b_g4_common as C

FAKE = os.path.join(HERE, "fake_biased")
os.makedirs(FAKE, exist_ok=True)
STATE = "jpsi"
N_BATCH = 4
SEED0 = 20261501
COLS = ("m", "pt", "y", "pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2",
        "m_onium", "n_fsr_gamma", "e_fsr_gamma_sum")


def make_fake(subset, ref_path, n_total=60000):
    p = K.load_prior(ref_path, STATE)
    idx = np.linspace(0, p["n"] - 1, n_total).astype(np.int64)
    cols = {}
    for c in COLS:
        if c in p:
            cols[c] = np.asarray(p[c], dtype=np.float64)[idx]
    # zprior carries only the 11 prior columns; synthesise the K4 extras
    if "m_onium" not in cols:
        cols["m_onium"] = cols["m"].copy()
    if "n_fsr_gamma" not in cols:
        cols["n_fsr_gamma"] = np.zeros(n_total)
    if "e_fsr_gamma_sum" not in cols:
        cols["e_fsr_gamma_sum"] = np.zeros(n_total)
    # weight depends on kinematics so the weighted fit is not trivial
    w = np.exp(0.08 * (cols["pt"] - 3.0)) * (1.0 + 0.2 * np.abs(cols["y"]))
    save = {}
    for c in COLS:
        save[c] = cols[c]
        save["%s__%s" % (STATE, c)] = cols[c]
    save["weight"] = w
    save["%s__weight" % STATE] = w
    npz = os.path.join(FAKE, "%s_%s_biased_v1.npz" % (STATE, subset))
    np.savez_compressed(npz, **save)
    n = n_total // N_BATCH
    rows = []
    for i in range(N_BATCH):
        tag = "t4c_%s_%s_%08d" % (subset, STATE, SEED0 + i)
        rows.append({"tag": tag, "seed": SEED0 + i, "events": n,
                     "csv": "D:/otus_program_data/otus_fastsim/priors/biased_v1/raw/%s_%s/%s.csv" % (STATE, subset, tag),
                     "csv_rows": n})
    bl = {"task": "T4c K4", "state": STATE, "fsr": subset == "fsr", "batches": rows}
    with open(os.path.join(FAKE, "%s_%s_biased_v1_batches.json" % (STATE, subset)), "w") as f:
        json.dump(bl, f)
    man = {"task": "T4c K4", "state": STATE, "fsr": subset == "fsr",
           "qc": {"n_rows": n_total}, "production": {"n_batches": N_BATCH,
           "seeds": [SEED0, SEED0 + N_BATCH - 1]},
           "npz": {"path": npz, "sha256": K.sha256_file(npz)}}
    with open(os.path.join(FAKE, "%s_%s_biased_v1_manifest.json" % (STATE, subset)), "w") as f:
        json.dump(man, f)
    print("fake", subset, npz, "rows", save["m"].size, "sum_w", float(w.sum()))
    return npz


nofsr = make_fake("nofsr", K.ZPRIOR)
fsr = make_fake("fsr", os.path.join(K.FSR_DIR, "jpsi_fsr_v1.npz"))

# patch production globals to the fake products
K.BIAS_DIR = FAKE
R.K.BIAS_DIR = FAKE
K.BIAS_STATES[STATE] = {"label": "J/psi", "noFSR": [nofsr], "FSR": [fsr],
                        "region": K.REF_STATES[STATE]["region"]}
print("patched K.BIAS_DIR ->", FAKE)

t0 = time.time()
print("== K6 ==")
rec = R.run_k6_state(STATE, use_cache=True)
print("status", rec.get("status"))
print("n_events", rec.get("n_events_noFSR"), rec.get("n_events_FSR"))
print("cell statuses", rec["summary"]["cell_status_counts"])
print("paired err available", rec["summary"]["paired_err_available"])
c0 = rec["cells"][0]
print("cell0", c0["label"], c0["status"], "n_eff", round(c0["n_eff_noFSR"], 1),
      round(c0["n_eff_FSR"], 1))
for m in R.MODELS:
    d = c0["dmu_over_mu"][m]
    print(" ", m, "dmu", None if d["value"] is None else round(d["value"], 6),
          "err", None if d["err"] is None else round(d["err"], 6),
          "paired", d.get("err_paired"), d["paired"].get("n_batches"))
fig = R.make_figure(STATE, rec)
print("figure", fig, os.path.getsize(fig))
out6 = {"resonances": {STATE: rec}}
K.write_json(os.path.join(HERE, "e2e_K6.json"), out6)
print("== K5 ==")
ks = K5.run_ks_state(STATE)
print("ks", json.dumps({s: {v: {k: ks["sides"][s]["variables"][v][k] for k in ("D",)}
      for v in ("onium_pt", "abs_y", "mu_pt", "abs_mu_eta")} for s in ("noFSR", "FSR")}))
pk = K5.run_peaks_state(STATE)
print("peaks status", pk.get("status"))
print("peak summary", json.dumps(pk.get("summary", {}) if pk.get("status") == "ok" else {}, default=str)[:400])
K.write_json(os.path.join(HERE, "e2e_K5.json"), {"kinematics": {STATE: ks}, "peaks": {STATE: pk}})
print("e2e OK %.1fs" % (time.time() - t0))
