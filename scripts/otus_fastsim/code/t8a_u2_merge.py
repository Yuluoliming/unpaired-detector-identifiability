
"""T8a U2: merge batch CSVs into per-sample npz + manifest.

Usage: python code/t8a_u2_merge.py [sample ...]      (default: all planned samples)
Skips samples whose batches are not all complete (prints progress).
"""
import hashlib, json, os, re, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLAN = json.load(open(os.path.join(ROOT, "D:/otus_program_data/otus_fastsim/priors/fsr_v2/plan.json"), encoding="utf-8"))
OUTDIR = os.path.join(ROOT, "D:/otus_program_data/otus_fastsim/priors/fsr_v2")
COLS = ("source,weight,onia_m,onia_pt,onia_y,onia_phi,b1_m,b1_pt,b1_y,b1_phi,b2_m,b2_pt,b2_y,b2_phi,"
        "a1_m,a1_pt,a1_y,a1_phi,a2_m,a2_pt,a2_y,a2_phi,ng1,g1_e,g1_px,g1_py,g1_pz,"
        "ng2,g2_e,g2_px,g2_py,g2_pz,ngam_decaychain,ngam_other,flag_other_qed,n_extra_mu,n_onia,n_hard_cand").split(",")
NUMCOLS = COLS[1:]  # column 0 is the sample name (string)
CI = {c: i for i, c in enumerate(NUMCOLS)}
BATCH_RE = re.compile(r"^BATCH .* seed=(\d+) events=(\d+) .* has=(\d+) stored=(\d+) no_pair=(\d+) multi_pair=(\d+) "
                      r"charge=(\d+) momentum=(\d+) nonfinite=(\d+) multi_hard=(\d+) extra_mu_ev=(\d+) other_qed_ev=(\d+) "
                      r"sumw=([\d.eE+-]+) sumw2=([\d.eE+-]+) sigmaGen=([\d.eE+-]+) sigmaErr=([\d.eE+-]+)")

def json_safe(obj):
    """Recursively replace non-finite floats by None so the JSON is standards-compliant."""
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if np.isfinite(v) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def four(m, pt, y, phi):
    px = pt * np.cos(phi); py = pt * np.sin(phi)
    mt = np.sqrt(m * m + pt * pt)
    pz = mt * np.sinh(y); e = mt * np.cosh(y)
    with np.errstate(divide="ignore", invalid="ignore"):
        eta = 0.5 * np.log((e + pz) / (e - pz))
    eta = np.where(np.isfinite(eta), eta, 0.0)
    return e, px, py, pz, eta

def merge_sample(s):
    name = s["name"]
    bfiles, logs, missing, rows, wall = [], [], [], [], 0.0
    counters = dict(has=0, stored=0, no_pair=0, multi_pair=0, charge=0, momentum=0, nonfinite=0,
                    multi_hard=0, extra_mu_ev=0, other_qed_ev=0)
    sumw = sumw2 = 0.0
    sigma_gen = sigma_err = float("nan")
    seeds = []
    for ch in s["chain_list"]:
        for b in ch["batches"]:
            csvp = os.path.join(ROOT, b["csv"])
            donep = csvp + ".done"
            logp = os.path.join(ROOT, b["log"])
            if not (os.path.exists(donep) and os.path.exists(csvp)):
                missing.append(csvp); continue
            m = None
            with open(logp, encoding="utf-8", errors="replace") as f:
                for line in f:
                    mm = BATCH_RE.match(line)
                    if mm: m = mm
            if m is None:
                missing.append(csvp + " (no BATCH line)"); continue
            g = m.groups()
            if int(g[0]) != b["seed"]:
                raise SystemExit("seed mismatch %s: log %s vs plan %s" % (csvp, g[0], b["seed"]))
            for k, idx in zip(["has", "stored", "no_pair", "multi_pair", "charge", "momentum", "nonfinite",
                               "multi_hard", "extra_mu_ev", "other_qed_ev"], range(2, 12)):
                counters[k] += int(g[idx])
            sumw += float(g[12]); sumw2 += float(g[13]); sigma_gen = float(g[14]); sigma_err = float(g[15])
            arr = np.loadtxt(csvp, delimiter=",", skiprows=1, dtype=np.float64, ndmin=2,
                             usecols=range(1, len(COLS)))
            if arr.shape[0] != int(g[3]):
                raise SystemExit("row count mismatch %s: %d rows vs stored=%s" % (csvp, arr.shape[0], g[3]))
            bfiles.append(arr); rows.append(arr.shape[0])
            wall += os.path.getmtime(donep) - os.path.getctime(csvp)
            seeds.append(b["seed"])
    if missing:
        return dict(name=name, ok=False, missing=missing, n_batches_done=len(bfiles), n_batches=len(seeds) + len(missing))
    a = np.concatenate(bfiles, axis=0)
    del bfiles
    n = a.shape[0]
    d = {}
    d["weight"] = a[:, CI["weight"]]
    d["onia_m"], d["onia_pt"], d["onia_y"], d["onia_phi"] = a[:, CI["onia_m"]], a[:, CI["onia_pt"]], a[:, CI["onia_y"]], a[:, CI["onia_phi"]]
    d["onia_e"] = np.sqrt(d["onia_m"] ** 2 + d["onia_pt"] ** 2) * np.cosh(d["onia_y"])
    for mu in ("b1", "b2", "a1", "a2"):
        e, px, py, pz, eta = four(a[:, CI[mu + "_m"]], a[:, CI[mu + "_pt"]], a[:, CI[mu + "_y"]], a[:, CI[mu + "_phi"]])
        d[mu + "_m"] = a[:, CI[mu + "_m"]].astype(np.float32)
        d[mu + "_pt"], d[mu + "_y"], d[mu + "_phi"], d[mu + "_eta"] = a[:, CI[mu + "_pt"]], a[:, CI[mu + "_y"]], a[:, CI[mu + "_phi"]], eta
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
    pre = np.stack([d["b1_e"] + d["b2_e"]], 1)  # placeholder, replaced below
    del a
    # --- validation: four-momentum bookkeeping (post muons + associated photons == pre pair)
    tot_post = np.stack([d["a1_e"] + d["a2_e"] + d["g1_e"] + d["g2_e"],
                         d["a1_px"] + d["a2_px"] + d["g1_px"] + d["g2_px"],
                         d["a1_py"] + d["a2_py"] + d["g1_py"] + d["g2_py"],
                         d["a1_pz"] + d["a2_pz"] + d["g1_pz"] + d["g2_pz"]], 1)
    tot_pre = np.stack([d["b1_e"] + d["b2_e"], d["b1_px"] + d["b2_px"],
                        d["b1_py"] + d["b2_py"], d["b1_pz"] + d["b2_pz"]], 1)
    rel = np.abs(tot_post[:, 0] - tot_pre[:, 0]) / np.maximum(tot_pre[:, 0], 1e-12)
    onia_rel = np.abs(d["onia_e"] - tot_pre[:, 0]) / np.maximum(tot_pre[:, 0], 1e-12)
    validation = dict(post_plus_photons_minus_pre_energy_rel=dict(
                          median=float(np.median(rel)), p99=float(np.percentile(rel, 99)), max=float(rel.max())),
                      onia_e_minus_pair_energy_rel_max=float(onia_rel.max()),
                      frac_events_with_muon_radiation=float(np.mean((d["ng1"] + d["ng2"]) > 0)),
                      frac_events_extra_mu=float(np.mean(d["n_extra_mu"] > 0)))
    del tot_post, tot_pre, pre
    w = d["weight"]; pt = d["onia_pt"]
    bins = [0.0, 8.0, 15.0, np.inf]
    ptn = np.histogram(pt, bins=bins)[0].tolist()
    ptw = [float(np.sum(w[(pt >= bins[i]) & (pt < bins[i + 1])])) for i in range(3)]
    neff = [float(np.sum(w[(pt >= bins[i]) & (pt < bins[i + 1])]) ** 2 /
                  max(np.sum(w[(pt >= bins[i]) & (pt < bins[i + 1])] ** 2), 1e-300)) for i in range(3)]
    anomalies = {k: counters[k] for k in ("no_pair", "multi_pair", "charge", "momentum", "nonfinite")}
    manifest = dict(
        sample=name, state=s["state"], physics=s["physics"], created=time.strftime("%Y-%m-%dT%H:%M:%S"),
        settings_file=s["settings"], settings_sha256=s["settings_sha256"],
        settings_text=open(os.path.join(ROOT, s["settings"]), encoding="utf-8").read(),
        qed=1, chains=s["chains"], n_batches=s["n_batches"], batch_size=s["batch_size"],
        seeds=seeds, events_requested=s["n_events"], events_generated=counters["has"], events_stored=n,
        counters=counters,
        anomaly_counts=anomalies,
        anomaly_ratio=float(sum(anomalies.values()) / max(counters["has"], 1)),
        multi_hard_count=counters["multi_hard"], multi_hard_ratio=float(counters["multi_hard"] / max(counters["has"], 1)),
        anomaly_definition="辐射前 μ对无法唯一确定（no_pair/multi_pair/charge/momentum/nonfinite）；multi_hard（事例中另有一个硬产生 onium）不算异常，只记 n_hard_cand=2",
        sumw=float(sumw), sumw2=float(sumw2), mean_weight=float(sumw / max(n, 1)),
        sigmaGen=sigma_gen, sigmaErr=sigma_err,
        wall_clock_s=float(wall), wall_clock_h=float(wall / 3600.0),
        pt_bins_edges=[0.0, 8.0, 15.0, None], pt_bin_counts=ptn, pt_bin_sumw=ptw, pt_bin_neff=neff,
        pt_bins_note="null upper edge of the last bin means [15,inf) GeV",
        binary_sha256=sha256_file(os.path.expanduser("~/t8a_work/t8a_fsr_v2_gen")) if os.path.exists(os.path.expanduser("~/t8a_work/t8a_fsr_v2_gen")) else "n/a",
        plan_sha256=sha256_file(os.path.join(ROOT, "D:/otus_program_data/otus_fastsim/priors/fsr_v2/plan.json")),
        validation=validation,
        source_columns=COLS,
        note="onia_* = 衰变中的玻色子（辐射前 μμ 对之和）；b*=辐射前 (iTopCopyId)，a*=辐射后末态 (iBotCopyId)；"
             "μ按电荷排序 (1=μ+, 2=μ-)；g1/g2=与 μ1/μ2 关联光子的四动量之和；y 为快度（CSV 原值），eta 由四动量算得",
    )
    safe = json_safe(manifest)
    d["manifest_json"] = np.array(json.dumps(safe, ensure_ascii=False, allow_nan=False))
    out = os.path.join(OUTDIR, name + "_fsr_v2.npz")
    np.savez_compressed(out, **d)
    with open(os.path.join(OUTDIR, "manifest_" + name + ".json"), "w", encoding="utf-8") as f:
        json.dump(safe, f, ensure_ascii=False, indent=1, allow_nan=False)
    return dict(name=name, ok=True, n=n, out=out, size=os.path.getsize(out), manifest=manifest)

if __name__ == "__main__":
    want = sys.argv[1:] or [s["name"] for s in PLAN["samples"]]
    res = []
    for s in PLAN["samples"]:
        if s["name"] not in want: continue
        t0 = time.time()
        r = merge_sample(s)
        res.append(r)
        if r["ok"]:
            print("MERGED %-11s n=%d npz=%.1f MB wall=%.0fs bins=%s" % (r["name"], r["n"], r["size"] / 1e6, time.time() - t0, r["manifest"]["pt_bin_counts"]), flush=True)
        else:
            print("INCOMPLETE %-11s %d/%d batches missing=%s" % (r["name"], r["n_batches_done"], r["n_batches"], r["missing"][:2]), flush=True)
    print(json.dumps([{k: v for k, v in r.items() if k != "manifest"} for r in res], default=str)[:2000])
