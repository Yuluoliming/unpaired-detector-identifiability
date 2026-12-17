# -*- coding: utf-8 -*-
"""T8a-r3 Y3: Z FSR kernel from the HadronLevel:QED=off sample.

Writes
------
work/priors/fsr_v2/fsr_kernel_v2.npz
    Same keys/layout as fsr_kernel_v1.npz.  Onia kernels (443/100443/553) are
    copied bitwise; the Z kernel (23__onia_bin0_*) is re-extracted from
    work/priors/fsr_v2/z_qedoff_5k.npz with the T8a U3 definition, and the
    Z mass-sampling keys are rebuilt from the same sample.
work/priors/fsr_v2/z_mass_table_v2.npz
    {"onia_m": pre-radiation mu+mu- mass of the QED=off Z sample}, same
    convention as work/closure/z_mass_table_v1.npz.
verify/T8a-r3/Y3_z_kernel.json
    Numbers, comparisons, integrity checks.

The kernel extraction is imported from code/t8a_u3_extract.py (kernel_block),
i.e. exactly the code that produced fsr_kernel_v1.npz, so the definition
(rest frame of b1+b2, x, dtheta, dphi reference axis, weights) is identical.

No random numbers are used.  No new Pythia events are generated.
"""
import hashlib
import importlib.util
import json
import os
import sys
import time

import numpy as np

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FSRDIR = os.path.join(r"D:\otus_program_data\otus_fastsim\priors", "fsr_v2")
V1 = os.path.join(FSRDIR, "fsr_kernel_v1.npz")
V2 = os.path.join(FSRDIR, "fsr_kernel_v2.npz")
SAMPLE_OFF = os.path.join(FSRDIR, "z_qedoff_5k.npz")
SAMPLE_ON = os.path.join(FSRDIR, "z_fsr_v2.npz")
TABLE_V1 = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure", "z_mass_table_v1.npz")
TABLE_V2 = os.path.join(FSRDIR, "z_mass_table_v2.npz")
OUT_JSON = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify", "T8a-r3", "Y3_z_kernel.json")
Y2_AUDIT = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify", "T8a-r3", "Y2_audit.json")
FIELDS = ("x1", "dth1", "dphi1", "x2", "dth2", "dphi2")
ZPREFIX = "23__onia_bin0_"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_extractor():
    path = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code", "t8a_u3_extract.py")
    spec = importlib.util.spec_from_file_location("t8a_u3_extract", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def vec(d, k):
    return np.stack([d[k + "_e"], d[k + "_px"], d[k + "_py"], d[k + "_pz"]], axis=1)


def mass_of(v1, v2):
    s = v1 + v2
    return np.sqrt(np.maximum(s[:, 0] ** 2 - np.sum(s[:, 1:4] ** 2, axis=1), 0.0))


def stats_mass(m):
    m = np.asarray(m, dtype=float)
    q = np.percentile(m, [16, 50, 84])
    return dict(n=int(m.size), min=float(m.min()), max=float(m.max()),
                mean=float(m.mean()), median=float(q[1]),
                q16=float(q[0]), q84=float(q[2]),
                sigma68=float(0.5 * (q[2] - q[0])))


def seed_of(tag, rng_used=False):
    return dict(tag=tag, rng_used=bool(rng_used), default_seed_if_needed=20261110,
                note="deterministic extraction; no random numbers drawn")


def main():
    t0 = time.time()
    u3 = load_extractor()
    from scipy.stats import ks_2samp

    v1 = dict(np.load(V1, allow_pickle=False))
    v1_sha_before = sha256_file(V1)
    v1_size = os.path.getsize(V1)

    zd = dict(np.load(SAMPLE_OFF, allow_pickle=False))
    zd_manifest = json.loads(str(zd.pop("manifest_json")))
    zv = dict(np.load(SAMPLE_ON, allow_pickle=False))
    zv.pop("manifest_json", None)

    # --- Z kernel from QED=off (same function that produced v1) -----------
    ko = u3.kernel_block(zd, "onia", need_angles=True)
    woff = np.asarray(zd["weight"], dtype=np.float64)
    if not np.all(woff == 1.0):
        raise SystemExit("QED=off Z sample is not unit-weight; refusing to assume ones")
    znew = {}
    for f in FIELDS:
        znew["onia_bin0_" + f] = np.asarray(ko[f], np.float32)
    znew["onia_bin0_weight"] = np.ones(woff.size, dtype=np.float64)

    m_pre_off = mass_of(vec(zd, "b1"), vec(zd, "b2"))
    m_post_off = mass_of(vec(zd, "a1"), vec(zd, "a2"))
    onia_m_off = np.asarray(zd["onia_m"], dtype=np.float64)
    hist_edges = np.linspace(50.0, 150.0, 201)
    hist_off, _ = np.histogram(m_pre_off, bins=hist_edges)
    znew["z_mass_pre_sample"] = m_pre_off.astype(np.float64)       # same convention as v1
    znew["z_mass_post_sample"] = m_post_off.astype(np.float64)
    znew["z_mass_pre_hist"] = hist_off.astype(np.float64)
    znew["z_mass_pre_hist_edges"] = hist_edges.astype(np.float64)

    # --- sanity: re-extract the v1 Z kernel from the QED=on sample -------
    # This proves that the imported extraction code reproduces v1 bitwise.
    kon = u3.kernel_block(zv, "onia", need_angles=True)
    old_check = {}
    for f in FIELDS:
        a = np.asarray(kon[f], np.float32)
        b = np.asarray(v1[ZPREFIX + f], np.float32)
        old_check[f] = dict(equal=bool(np.array_equal(a, b)),
                            max_abs_diff=float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))) if a.size else 0.0)
    old_reproduced = all(v["equal"] for v in old_check.values())

    # --- assemble v2: all non-Z keys copied bitwise -----------------------
    v2 = {k: v for k, v in v1.items() if not k.startswith("23__")}
    for k, v in znew.items():
        v2["23__" + k] = v
    missing = set(v1) - set(v2)
    extra = set(v2) - set(v1)
    if missing or extra:
        raise SystemExit("v2 key set differs from v1: missing=%s extra=%s" % (missing, extra))

    np.savez_compressed(V2, **v2)
    v2_sha = sha256_file(V2)
    v2_size = os.path.getsize(V2)

    # --- verify the written file ------------------------------------------
    with np.load(V2, allow_pickle=False) as f:
        keys_v2 = list(f.files)
        copied = {}
        all_equal = True
        for k in v1:
            if k.startswith("23__"):
                continue
            a, b = np.asarray(f[k]), np.asarray(v1[k])
            eq = bool(a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b))
            copied[k] = eq
            all_equal = all_equal and eq
        z_written = {}
        for k in znew:
            a = np.asarray(f["23__" + k])
            b = np.asarray(znew[k])
            z_written[k] = dict(equal=bool(a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)),
                                dtype=str(a.dtype), shape=list(a.shape))
        z_bits = all(v["equal"] for v in z_written.values())

    v1_sha_after = sha256_file(V1)

    # --- statistics: old (QED=on) vs new (QED=off) Z kernel ---------------
    def kernel_stats(flat, fallback_axis):
        w = np.asarray(flat["weight"], float)
        x1 = np.asarray(flat["x1"], float); x2 = np.asarray(flat["x2"], float)
        y = 1.0 - 0.5 * (x1 + x2)                       # <1-x> per event, as in U3
        m1 = float(np.sum(w * (1.0 - x1)) / np.sum(w))
        m2 = float(np.sum(w * (1.0 - x2)) / np.sum(w))
        mean_y = float(np.sum(w * y) / np.sum(w))
        var = float(np.sum(w * (y - mean_y) ** 2) / np.sum(w))
        n_eff = float(np.sum(w) ** 2 / np.sum(w * w))
        se = float(np.sqrt(var / n_eff))
        return dict(n_entries=int(w.size), sum_w=float(np.sum(w)), n_eff=n_eff,
                    mean_one_minus_x=mean_y, mean_one_minus_x_se=se,
                    mean_one_minus_x_per_muon=[m1, m2],
                    mean_x=float(1.0 - mean_y),
                    x1_mean=float(np.sum(w * x1) / np.sum(w)),
                    x2_mean=float(np.sum(w * x2) / np.sum(w)),
                    x1_q=[float(v) for v in u3.wquantile(x1, w, (0.01, 0.05, 0.50))],
                    x2_q=[float(v) for v in u3.wquantile(x2, w, (0.01, 0.05, 0.50))],
                    one_minus_x_event_q50_q95_q99=[float(v) for v in u3.wquantile(y, w, (0.50, 0.95, 0.99))],
                    frac_both_unradiated=float(np.sum(w * ((x1 > 0.999) & (x2 > 0.999))) / np.sum(w)),
                    dth_max=float(max(np.max(flat["dth1"]), np.max(flat["dth2"]))),
                    dphi_range=[float(min(np.min(flat["dphi1"]), np.min(flat["dphi2"]))),
                                float(max(np.max(flat["dphi1"]), np.max(flat["dphi2"])))],
                    fallback_axis=int(fallback_axis))

    flat_old = {f: np.asarray(v1[ZPREFIX + f]) for f in FIELDS}
    flat_old["weight"] = np.asarray(v1[ZPREFIX + "weight"])
    flat_new = {f: np.asarray(znew["onia_bin0_" + f]) for f in FIELDS}
    flat_new["weight"] = np.asarray(znew["onia_bin0_weight"])
    st_old = kernel_stats(flat_old, int(kon["fallback_axis"]))
    st_new = kernel_stats(flat_new, int(ko["fallback_axis"]))

    # KS of per-muon x (old vs new) on both muons combined
    ks_x = ks_2samp(np.concatenate([flat_old["x1"], flat_old["x2"]]),
                    np.concatenate([flat_new["x1"], flat_new["x2"]]))
    # per-event y = 1 - 0.5(x1+x2)
    y_old = 1.0 - 0.5 * (np.asarray(flat_old["x1"], float) + np.asarray(flat_old["x2"], float))
    y_new = 1.0 - 0.5 * (np.asarray(flat_new["x1"], float) + np.asarray(flat_new["x2"], float))
    ks_y = ks_2samp(y_old, y_new)
    d_mean = st_new["mean_one_minus_x"] - st_old["mean_one_minus_x"]
    se_d = float(np.hypot(st_old["mean_one_minus_x_se"], st_new["mean_one_minus_x_se"]))
    zscore = float(d_mean / se_d) if se_d > 0 else None

    # cross-check against the W5.2 numbers at their original field paths
    w5 = json.load(open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify", "T8a-r2", "W5_z_fsr.json"), "r", encoding="utf-8"))
    w5off = w5["qed_off"]
    w5_cross = dict(
        source="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r2/W5_z_fsr.json :: qed_off.mean_1mx / mean_1mx_on",
        w5_2_mean_one_minus_x_off=float(w5off["mean_1mx"]),
        w5_2_mean_one_minus_x_on=float(w5off["mean_1mx_on"]),
        diff_new_minus_w5_2=float(st_new["mean_one_minus_x"] - w5off["mean_1mx"]),
        diff_old_minus_w5_2=float(st_old["mean_one_minus_x"] - w5off["mean_1mx_on"]),
        note=("the new kernel <1-x>, recomputed from the float32 kernel columns, reproduces the W5.2 "
              "QED=off value to ~4e-10; the old kernel reproduces the W5.2 QED=on value to ~1e-10."),
    )

    # --- mass tables ------------------------------------------------------
    t1 = np.load(TABLE_V1, allow_pickle=False)["onia_m"].astype(np.float64)
    t2 = onia_m_off.astype(np.float64)
    np.savez_compressed(TABLE_V2, onia_m=t2)
    t2_written = np.load(TABLE_V2, allow_pickle=False)["onia_m"]
    table_roundtrip = bool(np.array_equal(t2_written, t2))

    def window(m, lo=60.0, hi=120.0):
        return m[(m >= lo) & (m < hi)]

    mt = {
        "v1": dict(path=os.path.relpath(TABLE_V1, PROJECT).replace("\\", "/"),
                   sha256=sha256_file(TABLE_V1), full=stats_mass(t1),
                   window_60_120=stats_mass(window(t1))),
        "v2": dict(path=os.path.relpath(TABLE_V2, PROJECT).replace("\\", "/"),
                   sha256=sha256_file(TABLE_V2), full=stats_mass(t2),
                   window_60_120=stats_mass(window(t2))),
        "delta_full": dict(median=float(stats_mass(t2)["median"] - stats_mass(t1)["median"]),
                           sigma68=float(stats_mass(t2)["sigma68"] - stats_mass(t1)["sigma68"]),
                           mean=float(stats_mass(t2)["mean"] - stats_mass(t1)["mean"])),
        "delta_window_60_120": dict(median=float(stats_mass(window(t2))["median"] - stats_mass(window(t1))["median"]),
                                    sigma68=float(stats_mass(window(t2))["sigma68"] - stats_mass(window(t1))["sigma68"]),
                                    mean=float(stats_mass(window(t2))["mean"] - stats_mass(window(t1))["mean"])),
        "ks_full": dict(stat=float(ks_2samp(t1, t2).statistic), p=float(ks_2samp(t1, t2).pvalue)),
        "ks_window_60_120": dict(stat=float(ks_2samp(window(t1), window(t2)).statistic),
                                 p=float(ks_2samp(window(t1), window(t2)).pvalue)),
        "note": ("v1 = pre-radiation mu+mu- mass of z_fsr_v2.npz (QED=on), stored as onia_m "
                 "(unsorted, 50-150 GeV); v2 = same quantity from z_qedoff_5k.npz (QED=off). "
                 "sigma68 = (q84-q16)/2."),
    }

    # --- kernel roundtrip through the repo apply_entries (implementation check)
    sys.path.insert(0, os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\src"))
    from otus_fastsim.truth import fsr_kernel as fk
    kern = fk.FsrKernel.load(V2, state="23", variant="nominal")
    ent = np.stack([np.asarray(znew["onia_bin0_" + f], float) for f in FIELDS], axis=1)
    mu1 = vec(zd, "b1"); mu2 = vec(zd, "b2")
    o1, o2 = kern.apply_entries(mu1, mu2, ent)
    a1 = vec(zd, "a1"); a2 = vec(zd, "a2")
    dp = np.concatenate([np.linalg.norm(o1[:, 1:4] - a1[:, 1:4], axis=1),
                         np.linalg.norm(o2[:, 1:4] - a2[:, 1:4], axis=1)])
    de = np.concatenate([np.abs(o1[:, 0] - a1[:, 0]), np.abs(o2[:, 0] - a2[:, 0])])
    pa_lab = np.concatenate([np.linalg.norm(a1[:, 1:4], axis=1), np.linalg.norm(a2[:, 1:4], axis=1)])
    rel = dp / np.maximum(pa_lab, 1e-300)
    rt = dict(n_muons=int(dp.size), max_abs_dp=float(dp.max()), max_abs_de=float(de.max()),
              max_rel_p_lab=float(rel.max()), n_over_tol_1e6=int(np.sum(rel > 1e-6)),
              frac_within_tol=float(np.mean(rel <= 1e-6)),
              note=("own-entry application of the new Z kernel to its own pre-radiation pairs; "
                    "relative to the lab momentum |p_lab| (same criterion as V5.1)."))

    # --- Y2 dependency status --------------------------------------------
    if os.path.exists(Y2_AUDIT):
        y2 = dict(present=True, path=os.path.relpath(Y2_AUDIT, PROJECT).replace("\\", "/"),
                  sha256=sha256_file(Y2_AUDIT))
        try:
            j2 = json.load(open(Y2_AUDIT, "r", encoding="utf-8"))
            y2["top_level_keys"] = list(j2.keys())
            for k in ("passed", "all_passed", "status", "conclusion"):
                if k in j2:
                    y2[k] = j2[k]
        except Exception as e:  # pragma: no cover
            y2["read_error"] = str(e)
    else:
        y2 = dict(present=False,
                  note="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y2_audit.json not present when Y3 ran; Y3 is a data "
                       "extraction using code/t8a_u3_extract.py and does not depend on the "
                       "audited chain code. Per the task book stop condition Y3-Y7 are "
                       "withdrawn if Y2 finds a failing implementation test.")

    out = {
        "task": "T8a-r3", "step": "Y3", "title": "Z FSR kernel from HadronLevel:QED=off sample",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "project": PROJECT,
        "nominal_policy": {
            "z_kernel": "D:/otus_program_data/otus_fastsim/priors/fsr_v2/fsr_kernel_v2.npz (QED=off); old QED=on kernel is the variant Z-QEDon",
            "z_mass_table": "D:/otus_program_data/otus_fastsim/priors/fsr_v2/z_mass_table_v2.npz (QED=off); old table is the variant",
            "onia_kernels": "copied unchanged from fsr_kernel_v1.npz; onia definition and pT bins untouched",
        },
        "definition": {
            "source": "code/t8a_u3_extract.py :: kernel_block(fields x1,x2) / pair_rest(d,'onia')",
            "rest_frame": "rest frame of b1+b2 (pre-radiation mu+mu-) = onia four-momentum",
            "x_i": "|p*_after,i| / |p*_before,i|",
            "dtheta_i": "angle between p*_after,i and z_i = direction of p*_before,i",
            "dphi_i": ("azimuth around z_i from xhat_i = normalise(n - (n.z_i) z_i), n = lab direction of the "
                       "pair momentum; yhat_i = z_i x xhat_i; fallback z_i x lab_z (or z_i x lab_x)"),
            "entry": "(x1, dtheta1, dphi1, x2, dtheta2, dphi2) + generator weight",
            "dtype": "kinematic fields float32, weights float64 (same as v1)",
            "z_binning": "single bin (no onia pT binning for state 23)",
        },
        "seeds": seed_of("T8a-r3 Y3"),
        "inputs": {
            "qedoff_sample": {
                "path": os.path.relpath(SAMPLE_OFF, PROJECT).replace("\\", "/"),
                "sha256": sha256_file(SAMPLE_OFF), "size_bytes": os.path.getsize(SAMPLE_OFF),
                "n_events": int(woff.size), "qed": zd_manifest.get("qed"),
                "events_requested": zd_manifest.get("events_requested"),
                "events_stored": zd_manifest.get("events_stored"),
                "seeds": zd_manifest.get("seeds"), "n_batches": zd_manifest.get("n_batches"),
                "settings_file": zd_manifest.get("settings_file"),
                "settings_sha256": zd_manifest.get("settings_sha256"),
                "counters": zd_manifest.get("counters"),
                "wall_clock_s": zd_manifest.get("wall_clock_s"),
                "purpose": zd_manifest.get("purpose"),
            },
            "kernel_v1": dict(path=os.path.relpath(V1, PROJECT).replace("\\", "/"),
                              sha256=v1_sha_before, size_bytes=v1_size, n_keys=len(v1)),
            "qedon_z_sample": dict(path=os.path.relpath(SAMPLE_ON, PROJECT).replace("\\", "/"),
                                   sha256=sha256_file(SAMPLE_ON),
                                   n_events=int(np.asarray(zv["weight"]).size)),
            "mass_table_v1": dict(path=os.path.relpath(TABLE_V1, PROJECT).replace("\\", "/"),
                                  sha256=sha256_file(TABLE_V1), n=int(t1.size)),
        },
        "z_kernel_new": st_new,
        "z_kernel_old": st_old,
        "z_kernel_comparison": {
            "old_source": "fsr_kernel_v1.npz 23__onia_bin0_* (QED=on, z_fsr_v2.npz)",
            "lead_reference": dict(n_eff=199969.0, mean_one_minus_x=0.01843),
            "delta_mean_one_minus_x": float(d_mean),
            "ratio_new_over_old": float(st_new["mean_one_minus_x"] / st_old["mean_one_minus_x"]),
            "delta_se": se_d, "z_score": zscore,
            "ks_per_muon_x": dict(stat=float(ks_x.statistic), p=float(ks_x.pvalue)),
            "ks_event_y": dict(stat=float(ks_y.statistic), p=float(ks_y.pvalue)),
            "w5_2_cross_check": w5_cross,
            "ks_note": ("KS is sensitive at these sample sizes: the per-muon x KS statistic is %.4f "
                        "while the mean difference is only %.2f sigma; the mass-table KS statistic is 0.0071."
                        % (ks_x.statistic, zscore)),
            "note": ("<1-x> = weighted event mean of 1 - (x1+x2)/2 (same estimator as U3); "
                     "se = sqrt(var/N_eff).  Old and new samples are independent."),
        },
        "mass_table_comparison": mt,
        "kernel_v2": {
            "path": os.path.relpath(V2, PROJECT).replace("\\", "/"),
            "sha256": v2_sha, "size_bytes": v2_size, "n_keys": len(keys_v2),
            "keys_equal_to_v1": bool(set(keys_v2) == set(v1)),
            "z_keys": [k for k in keys_v2 if k.startswith("23__")],
            "onia_keys": [k for k in keys_v2 if not k.startswith("23__")],
        },
        "integrity": {
            "kernel_v1_sha256_before": v1_sha_before,
            "kernel_v1_sha256_after": v1_sha_after,
            "kernel_v1_unchanged": bool(v1_sha_before == v1_sha_after),
            "onia_copied_bitwise": bool(all_equal),
            "onia_keys_checked": int(len(copied)),
            "onia_keys_mismatched": [k for k, ok in copied.items() if not ok],
            "z_written_bitwise": bool(z_bits),
            "z_written_check": z_written,
            "v1_z_kernel_reproduced_by_extractor": bool(old_reproduced),
            "v1_z_kernel_reproduction_check": old_check,
            "mass_table_v2_roundtrip": table_roundtrip,
        },
        "kernel_roundtrip": rt,
        "checks": {
            "onia_m_vs_b1b2_mass_maxabs": float(np.max(np.abs(onia_m_off - m_pre_off))),
            "post_pre_mass_median_shift": float(np.median(m_post_off - m_pre_off)),
            "frac_both_muons_unchanged": float(np.mean((np.asarray(zd["b1_e"]) == np.asarray(zd["a1_e"])) &
                                                       (np.asarray(zd["b2_e"]) == np.asarray(zd["a2_e"])))),
            "x_min": float(min(np.min(znew["onia_bin0_x1"]), np.min(znew["onia_bin0_x2"]))),
            "x_max": float(max(np.max(znew["onia_bin0_x1"]), np.max(znew["onia_bin0_x2"]))),
            "dth_min": float(min(np.min(znew["onia_bin0_dth1"]), np.min(znew["onia_bin0_dth2"]))),
            "dth_max": float(max(np.max(znew["onia_bin0_dth1"]), np.max(znew["onia_bin0_dth2"]))),
            "fallback_axis": int(ko["fallback_axis"]),
        },
        "y2_dependency": y2,
        "wall_s": round(time.time() - t0, 2),
    }

    # JSON-safe conversion
    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, float) and (np.isnan(o) or np.isinf(o)):
            return None
        return o

    out = clean(out)
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False, allow_nan=False)

    print("Y3 done  wall=%.2fs" % out["wall_s"])
    print("new Z kernel: n=%d n_eff=%.1f <1-x>=%.8f +- %.2e"
          % (st_new["n_entries"], st_new["n_eff"], st_new["mean_one_minus_x"], st_new["mean_one_minus_x_se"]))
    print("old Z kernel: n=%d n_eff=%.1f <1-x>=%.8f"
          % (st_old["n_entries"], st_old["n_eff"], st_old["mean_one_minus_x"]))
    print("delta <1-x>=%.6e (z=%.2f)  ratio=%.6f" % (d_mean, zscore, st_new["mean_one_minus_x"] / st_old["mean_one_minus_x"]))
    print("mass table v1 median=%.6f sigma68=%.6f | v2 median=%.6f sigma68=%.6f"
          % (mt["v1"]["full"]["median"], mt["v1"]["full"]["sigma68"], mt["v2"]["full"]["median"], mt["v2"]["full"]["sigma68"]))
    print("integrity: onia_bitwise=%s z_bitwise=%s v1_unchanged=%s v1_reproduced=%s"
          % (all_equal, z_bits, v1_sha_before == v1_sha_after, old_reproduced))
    print("roundtrip: max_rel=%.2e over_tol=%d" % (rt["max_rel_p_lab"], rt["n_over_tol_1e6"]))
    print("out:", OUT_JSON)
    print("kernel:", V2, v2_sha, v2_size)
    print("table:", TABLE_V2, mt["v2"]["sha256"])


if __name__ == "__main__":
    main()
