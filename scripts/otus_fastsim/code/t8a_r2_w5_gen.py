# -*- coding: utf-8 -*-
"""T8a-r2 W5.2: generate 50k Pythia 8 Z events with HadronLevel:QED = off.

Settings are identical to the fsr_v2 Z sample (work/priors/fsr_v2/settings/z_mumu.txt)
except HadronLevel:QED, which the generator sets from its last CLI argument (0 = off).
Seeds 20271701..20271705, five batches of 10,000 events; batches are checkpointed
with a .done marker so an interrupted run resumes without redoing finished batches.
The batch CSVs are merged into work/priors/fsr_v2/z_qedoff_5k.npz with exactly the
same fields as z_fsr_v2.npz.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

PROJECT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
GENBIN = "/home/ahrixmarin/t8a_work/t8a_fsr_v2_gen"
SETTINGS = os.path.join(PROJECT, "work", "priors", "fsr_v2", "settings", "z_mumu.txt")
OUTDIR = os.path.join(PROJECT, "work", "priors", "fsr_v2", "z_qedoff_raw")
LOGDIR = os.path.join(OUTDIR, "logs")
OUTNPZ = os.path.join(PROJECT, "work", "priors", "fsr_v2", "z_qedoff_5k.npz")
OUTMAN = os.path.join(PROJECT, "work", "priors", "fsr_v2", "manifest_z_qedoff.json")

SEED_BASE = 20271701
N_BATCH = 5
BATCH_EVENTS = 10000
TAG = "zqedoff"
STATE = 23
QED = 0

COLS = ("source,weight,onia_m,onia_pt,onia_y,onia_phi,b1_m,b1_pt,b1_y,b1_phi,b2_m,b2_pt,b2_y,b2_phi,"
        "a1_m,a1_pt,a1_y,a1_phi,a2_m,a2_pt,a2_y,a2_phi,ng1,g1_e,g1_px,g1_py,g1_pz,"
        "ng2,g2_e,g2_px,g2_py,g2_pz,ngam_decaychain,ngam_other,flag_other_qed,n_extra_mu,n_onia,n_hard_cand").split(",")
NUMCOLS = COLS[1:]
CI = {c: i for i, c in enumerate(NUMCOLS)}
BATCH_RE = re.compile(r"^BATCH .* seed=(\d+) events=(\d+) state=(\d+) qed=(-?\d+) has=(\d+) stored=(\d+) "
                      r"no_pair=(\d+) multi_pair=(\d+) charge=(\d+) momentum=(\d+) nonfinite=(\d+) "
                      r"multi_hard=(\d+) extra_mu_ev=(\d+) other_qed_ev=(\d+) sumw=([\d.eE+-]+) "
                      r"sumw2=([\d.eE+-]+) sigmaGen=([\d.eE+-]+) sigmaErr=([\d.eE+-]+)")


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def wsl_sha(path):
    out = subprocess.run(["wsl.exe", "-e", "sha256sum", path], capture_output=True, text=True)
    if out.returncode != 0:
        return "n/a"
    return out.stdout.split()[0]


def wslpath(p):
    p = os.path.abspath(p)
    drive, rest = os.path.splitdrive(p)
    return "/mnt/" + drive[0].lower() + rest.replace(os.sep, "/")


def parse_batch(logp):
    if not os.path.exists(logp):
        return None
    with open(logp, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = BATCH_RE.match(line)
            if m:
                return m
    return None


def run_batch(i):
    seed = SEED_BASE + i
    csv = os.path.join(OUTDIR, "batch_%03d.csv" % i)
    donep = csv + ".done"
    logp = os.path.join(LOGDIR, "batch_%03d.log" % i)
    os.makedirs(LOGDIR, exist_ok=True)
    if os.path.exists(donep) and os.path.exists(csv):
        m = parse_batch(logp)
        if m is not None and int(m.group(1)) == seed:
            return dict(batch=i, seed=seed, csv=csv, log=logp, cached=True,
                        wall_s=os.path.getmtime(donep) - os.path.getctime(csv),
                        groups=m.groups())
        raise SystemExit("batch %d done marker present but log/seed mismatch" % i)
    cmd = ["wsl.exe", "-e", GENBIN, str(BATCH_EVENTS), str(seed), wslpath(csv),
           TAG, str(STATE), wslpath(SETTINGS), str(QED)]
    print("RUN", " ".join(cmd), flush=True)
    t0 = time.time()
    with open(logp, "w", encoding="utf-8") as fh:
        proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise SystemExit("generator failed for batch %d (exit %d), see %s" % (i, proc.returncode, logp))
    wall = time.time() - t0
    m = parse_batch(logp)
    if m is None:
        raise SystemExit("no BATCH line in %s" % logp)
    if int(m.group(1)) != seed:
        raise SystemExit("seed mismatch in %s" % logp)
    rows = int(np.loadtxt(csv, delimiter=",", skiprows=1, usecols=[1], ndmin=2).shape[0])
    if rows != int(m.group(6)):
        raise SystemExit("row count %d != stored %s in %s" % (rows, m.group(6), csv))
    with open(donep, "w", encoding="utf-8") as fh:
        fh.write("seed=%d events=%d wall_s=%.1f\n" % (seed, BATCH_EVENTS, wall))
    return dict(batch=i, seed=seed, csv=csv, log=logp, cached=False, wall_s=wall, groups=m.groups())


def four(m, pt, y, phi):
    px = pt * np.cos(phi)
    py = pt * np.sin(phi)
    mt = np.sqrt(m * m + pt * pt)
    pz = mt * np.sinh(y)
    e = mt * np.cosh(y)
    with np.errstate(divide="ignore", invalid="ignore"):
        eta = 0.5 * np.log((e + pz) / (e - pz))
    eta = np.where(np.isfinite(eta), eta, 0.0)
    return e, px, py, pz, eta


def mass_of(px, py, pz, e):
    return np.sqrt(np.maximum(e * e - px * px - py * py - pz * pz, 0.0))


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    batches = [run_batch(i) for i in range(N_BATCH)]
    arrs = [np.loadtxt(b["csv"], delimiter=",", skiprows=1, dtype=np.float64, ndmin=2,
                       usecols=range(1, len(COLS))) for b in batches]
    a = np.concatenate(arrs, axis=0)
    del arrs
    n = a.shape[0]
    d = {}
    d["weight"] = a[:, CI["weight"]]
    d["onia_m"], d["onia_pt"], d["onia_y"], d["onia_phi"] = (a[:, CI["onia_m"]], a[:, CI["onia_pt"]],
                                                             a[:, CI["onia_y"]], a[:, CI["onia_phi"]])
    d["onia_e"] = np.sqrt(d["onia_m"] ** 2 + d["onia_pt"] ** 2) * np.cosh(d["onia_y"])
    for mu in ("b1", "b2", "a1", "a2"):
        e, px, py, pz, eta = four(a[:, CI[mu + "_m"]], a[:, CI[mu + "_pt"]],
                                  a[:, CI[mu + "_y"]], a[:, CI[mu + "_phi"]])
        d[mu + "_m"] = a[:, CI[mu + "_m"]].astype(np.float32)
        d[mu + "_pt"], d[mu + "_y"], d[mu + "_phi"], d[mu + "_eta"] = (a[:, CI[mu + "_pt"]], a[:, CI[mu + "_y"]],
                                                                     a[:, CI[mu + "_phi"]], eta)
        d[mu + "_e"], d[mu + "_px"], d[mu + "_py"], d[mu + "_pz"] = e, px, py, pz
    for g in ("1", "2"):
        d["ng" + g] = a[:, CI["ng" + g]].astype(np.int16)
        d["g" + g + "_e"], d["g" + g + "_px"] = a[:, CI["g" + g + "_e"]], a[:, CI["g" + g + "_px"]]
        d["g" + g + "_py"], d["g" + g + "_pz"] = a[:, CI["g" + g + "_py"]], a[:, CI["g" + g + "_pz"]]
    d["ngam_decaychain"] = a[:, CI["ngam_decaychain"]].astype(np.int16)
    d["ngam_other"] = a[:, CI["ngam_other"]].astype(np.int16)
    d["flag_other_qed"] = a[:, CI["flag_other_qed"]].astype(np.int8)
    d["n_extra_mu"] = a[:, CI["n_extra_mu"]].astype(np.int16)
    d["n_onia"] = a[:, CI["n_onia"]].astype(np.int16)
    d["n_hard_cand"] = a[:, CI["n_hard_cand"]].astype(np.int16)
    del a

    # --- diag: pre/post muon equality and radiation strength in the pair rest frame
    def eq_frac(mu):
        dp = np.sqrt((d[mu + "_px"] - d["a" + mu[1] + "_px"]) ** 2 + (d[mu + "_py"] - d["a" + mu[1] + "_py"]) ** 2 +
                     (d[mu + "_pz"] - d["a" + mu[1] + "_pz"]) ** 2 + (d[mu + "_e"] - d["a" + mu[1] + "_e"]) ** 2)
        p = np.sqrt(d[mu + "_px"] ** 2 + d[mu + "_py"] ** 2 + d[mu + "_pz"] ** 2)
        return float(np.mean(dp == 0.0)), float(np.mean(dp <= 1e-9 * np.maximum(p, 1e-9)))

    def one_minus_x(bmu, amu):
        # pair rest frame from the pre-radiation muons (onia four-momentum)
        P = np.stack([d["b1_e"] + d["b2_e"], d["b1_px"] + d["b2_px"],
                      d["b1_py"] + d["b2_py"], d["b1_pz"] + d["b2_pz"]], axis=1)
        beta = P[:, 1:4] / P[:, [0]]
        b2 = np.sum(beta * beta, axis=1)
        gamma = 1.0 / np.sqrt(1.0 - b2)
        def boost_to_rest(v):
            vp = v[:, 1:4]
            ep = v[:, 0]
            bdotp = np.sum(beta * vp, axis=1)
            fac = np.where(b2 > 0, (gamma - 1.0) / np.maximum(b2, 1e-300), 0.0)
            pp = vp + (fac * bdotp - gamma * ep)[:, None] * beta
            ee = gamma * (ep - bdotp)
            return ee, pp
        e_b, p_b = boost_to_rest(np.stack([d[bmu + "_e"], d[bmu + "_px"], d[bmu + "_py"], d[bmu + "_pz"]], axis=1))
        e_a, p_a = boost_to_rest(np.stack([d[amu + "_e"], d[amu + "_px"], d[amu + "_py"], d[amu + "_pz"]], axis=1))
        norm_b = np.sqrt(np.sum(p_b * p_b, axis=1))
        norm_a = np.sqrt(np.sum(p_a * p_a, axis=1))
        return 1.0 - norm_a / np.maximum(norm_b, 1e-12)

    m1 = one_minus_x("b1", "a1")
    m2 = one_minus_x("b2", "a2")
    pre_m = mass_of(d["b1_px"] + d["b2_px"], d["b1_py"] + d["b2_py"], d["b1_pz"] + d["b2_pz"], d["b1_e"] + d["b2_e"])
    post_m = mass_of(d["a1_px"] + d["a2_px"], d["a1_py"] + d["a2_py"], d["a1_pz"] + d["a2_pz"], d["a1_e"] + d["a2_e"])
    sel = (post_m >= 60.0) & (post_m <= 120.0)
    q16, q50, q84 = np.percentile(post_m[sel], [16, 50, 84])
    sig68 = 0.5 * (q84 - q16)
    eq1 = eq_frac("b1")
    eq2 = eq_frac("b2")
    counters = dict(has=0, stored=0, no_pair=0, multi_pair=0, charge=0, momentum=0, nonfinite=0,
                    multi_hard=0, extra_mu_ev=0, other_qed_ev=0)
    sumw = sumw2 = 0.0
    for b in batches:
        g = b["groups"]
        for k, idx in zip(["has", "stored", "no_pair", "multi_pair", "charge", "momentum", "nonfinite",
                           "multi_hard", "extra_mu_ev", "other_qed_ev"], range(4, 14)):
            counters[k] += int(g[idx])
        sumw += float(g[14]); sumw2 += float(g[15])
    wall = float(sum(b["wall_s"] for b in batches))
    manifest = dict(
        task="T8a-r2", step="W5.2", sample="z_qedoff", state=23, qed=0,
        purpose="HadronLevel:QED = off check: is the fsr_v2 Z radiated twice?",
        settings_file=os.path.relpath(SETTINGS, PROJECT), settings_sha256=sha256_file(SETTINGS),
        settings_text=open(SETTINGS, encoding="utf-8").read(),
        generator_binary=GENBIN, generator_binary_sha256=wsl_sha(GENBIN),
        cli="wsl.exe -e %s %d <seed> <csv> %s %d %s 0" % (GENBIN, BATCH_EVENTS, TAG, STATE, wslpath(SETTINGS)),
        seeds=[b["seed"] for b in batches], n_batches=N_BATCH, batch_size=BATCH_EVENTS,
        events_requested=N_BATCH * BATCH_EVENTS, events_generated=counters["has"], events_stored=n,
        counters=counters, anomaly_counts={k: counters[k] for k in ("no_pair", "multi_pair", "charge", "momentum", "nonfinite")},
        sumw=float(sumw), sumw2=float(sumw2), wall_clock_s=wall, wall_clock_h=wall / 3600.0,
        diag=dict(frac_mu1_exactly_equal=eq1[0], frac_mu2_exactly_equal=eq2[0],
                  frac_mu1_equal_within_1e9=eq1[1], frac_mu2_equal_within_1e9=eq2[1],
                  mean_one_minus_x1=float(np.mean(m1)), mean_one_minus_x2=float(np.mean(m2)),
                  mean_one_minus_x=float(0.5 * (np.mean(m1) + np.mean(m2))),
                  frac_both_muons_unchanged=float(np.mean((m1 == 0.0) & (m2 == 0.0))),
                  post_mass_median_60_120=float(q50), post_mass_sigma68_60_120=float(sig68),
                  n_events_post_mass_60_120=int(np.count_nonzero(sel))),
        note="唯一相对 fsr_v2 z 设置的改动：HadronLevel:QED=off（生成器第 8 个参数 qed=0）；Z 的硬过程为 23，"
             "辐射前 μ 取 iTopCopyId()，辐射后取末态；输出字段与 z_fsr_v2.npz 相同。",
        source_columns=COLS,
    )
    def safe(o):
        if isinstance(o, dict):
            return {str(k): safe(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [safe(v) for v in o]
        if isinstance(o, np.ndarray):
            return safe(o.tolist())
        if isinstance(o, (np.floating, float)):
            v = float(o)
            return v if np.isfinite(v) else None
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, (np.bool_, bool)):
            return bool(o)
        return o
    safe_m = safe(manifest)
    d["manifest_json"] = np.array(json.dumps(safe_m, ensure_ascii=False, allow_nan=False))
    np.savez_compressed(OUTNPZ, **d)
    with open(OUTMAN, "w", encoding="utf-8") as fh:
        json.dump(safe_m, fh, ensure_ascii=False, indent=1, allow_nan=False)
    print(json.dumps(dict(n=n, npz=OUTNPZ, size=os.path.getsize(OUTNPZ), mean_one_minus_x=manifest["diag"]["mean_one_minus_x"],
                          frac_both_unchanged=manifest["diag"]["frac_both_muons_unchanged"], wall_s=wall), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())