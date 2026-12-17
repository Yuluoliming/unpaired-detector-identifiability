"""T4c K4: merge raw biased-onia batch CSVs into one npz per (state, FSR setting).

Input : work/priors/biased_v1/raw/<state>_<nofsr|fsr>/<tag>.csv  (16 columns)
Output: work/priors/biased_v1/<state>_<nofsr|fsr>_biased_v1.npz
        work/priors/biased_v1/<state>_<nofsr|fsr>_biased_v1_manifest.json
        work/priors/biased_v1/<state>_<nofsr|fsr>_biased_v1_batches.json

The generator already applied the K4 storage filter (both final-state muons with
pT > 2.5 GeV and |eta| < 2.5); no further row-level cut is applied here.  Per-cell
N_eff is reported inside the anchor acceptance + resonance mass window.
"""
import argparse, difflib, glob, hashlib, json, os, re, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from t4c_k3_analyze import (ETA_EDGES, PT_EDGES, MU_PT_MIN, MU_ETA_MAX, WINDOW, cells)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "D:/otus_program_data/otus_fastsim/priors/biased_v1")
COLS = ["m", "pt", "y", "pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2",
        "m_onium", "n_fsr_gamma", "e_fsr_gamma_sum", "weight"]
STATE_ID = {"jpsi": 443, "psi2s": 100443, "ups1s": 553}
NCOL = 16


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_csv_tolerant(path):
    rows, skipped = [], 0
    with open(path, "r", newline="") as f:
        header = f.readline().rstrip("\n").split(",")
        if len(header) != NCOL or header[0] != "source":
            raise ValueError(f"unexpected header in {path}: {header[:4]}")
        for line in f:
            parts = line.rstrip("\n").split(",")
            if len(parts) != NCOL:
                skipped += 1
                continue
            try:
                rows.append([float(x) for x in parts[1:]])
            except ValueError:
                skipped += 1
    return rows, skipped


def parse_batch_line(logpath):
    if not os.path.isfile(logpath):
        return None
    txt = open(logpath, errors="replace").read()
    m = re.search(r"^BATCH (\S+) seed=(\d+) events=(\d+) state=(\d+) qed=(\d+) has=(\d+) "
                  r"two_mu=(\d+) stored=(\d+) ngamma_tot=(\d+) sumw=(\S+) sumw2=(\S+) "
                  r"sumw_stored=(\S+) sumw2_stored=(\S+) sigmaGen=(\S+) sigmaErr=(\S+)$", txt, re.M)
    if not m:
        return None
    keys = ["tag", "seed", "events", "state", "qed", "has", "two_mu", "stored", "ngamma_tot",
            "sumw", "sumw2", "sumw_stored", "sumw2_stored", "sigmaGen", "sigmaErr"]
    d = {}
    for i, k in enumerate(keys):
        v = m.group(i + 1)
        d[k] = v if k == "tag" else float(v) if k in ("sumw", "sumw2", "sumw_stored",
                                                      "sumw2_stored", "sigmaGen", "sigmaErr") else int(v)
    return d


def diff_vs_base():
    base = os.path.join(ROOT, "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4b_onia_fsr_gen.cc")
    new = os.path.join(ROOT, "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4c_onia_bias_gen.cc")
    a = open(base, encoding="utf-8").read().splitlines()
    b = open(new, encoding="utf-8").read().splitlines()
    return list(difflib.unified_diff(a, b, fromfile="C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4b_onia_fsr_gen.cc",
                                     tofile="C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4c_onia_bias_gen.cc", lineterm="", n=2))


def find_settings(state):
    hits = sorted(glob.glob(os.path.join(OUT, "settings", f"set_{STATE_ID[state]}_pow*_ref*.txt")))
    return hits[0] if hits else None


def merge(state, subset, settings_path, suffix="", complete_only=False, verbose=True):
    raw = os.path.join(OUT, "raw", f"{STATE_ID[state]}_{subset}")
    files = sorted(glob.glob(os.path.join(raw, "*.csv")))
    if not files:
        print(f"[{state}/{subset}] no raw CSV; skipped")
        return None
    # per-batch metadata first, so incomplete batches can be skipped
    timings = {}
    tp = os.path.join(OUT, "timings.txt")
    if os.path.isfile(tp):
        for line in open(tp):
            p = line.split()
            if len(p) == 8:   # <state> <subset> <chain> <seed> <n_events> <t0> <t1> <rc>
                timings[f"{p[0]}_{p[1]}_c{p[2]}_{p[3]}"] = {
                    "state": int(p[0]), "subset": p[1], "chain": int(p[2]), "seed": int(p[3]),
                    "n_events": int(p[4]), "t0": float(p[5]), "t1": float(p[6]), "rc": int(p[7])}

    def log_path(tag):
        chain, seed = tag.split("_c")[-1].split("_")
        return os.path.join(raw, "logs", f"c{chain}_{seed}.log")

    batches_meta = {}
    kept = []
    for fp in files:
        tag = os.path.basename(fp)[:-4]
        b = parse_batch_line(log_path(tag))
        if b is None:
            if complete_only:
                continue
        batches_meta[tag] = b
        kept.append(fp)
    files = kept
    if not files:
        print(f"[{state}/{subset}] no usable batch CSV; skipped")
        return None

    t0 = time.time()
    cols = {c: [] for c in COLS}
    n_skipped = 0
    for fp in files:
        rows, sk = read_csv_tolerant(fp)
        n_skipped += sk
        arr = np.asarray(rows, dtype=np.float64) if rows else np.zeros((0, len(COLS)))
        for j, c in enumerate(COLS):
            cols[c].append(arr[:, j])
    data = {c: np.concatenate(v).astype(np.float64) for c, v in cols.items()}
    n = data["m"].size
    if n == 0:
        print(f"[{state}/{subset}] zero rows; skipped")
        return None

    # per-cell N_eff inside the anchor acceptance and mass window
    sid = STATE_ID[state]
    lo, hi = WINDOW[sid]
    sel = ((data["pt1"] > MU_PT_MIN) & (np.abs(data["eta1"]) < MU_ETA_MAX) &
           (data["pt2"] > MU_PT_MIN) & (np.abs(data["eta2"]) < MU_ETA_MAX) &
           (data["m"] > lo) & (data["m"] < hi))
    w = data["weight"][sel]
    c = cells({k: v[sel] for k, v in data.items()})
    neff = np.zeros(20)
    ncell = np.zeros(20, dtype=int)
    for k in range(20):
        wk = w[c == k]
        if wk.size:
            ncell[k] = wk.size
            neff[k] = wk.sum() ** 2 / (wk ** 2).sum()
    # 16 anchor cells = ieta 0-3 x ipt 1-4 (pbarT 5-200 GeV); 12 training cells = ieta 0-3 x ipt 1-3
    # (5-40 GeV).  Same convention as code/t4c_k3_analyze.py; ipt=0 (3.5-5 GeV) is not an anchor cell.
    tr = [neff[i * 5 + j] for i in range(4) for j in (1, 2, 3, 4)]

    stem = f"{state}_{subset}_biased_v1{suffix}"
    out_npz = os.path.join(OUT, f"{stem}.npz")
    save = {}
    for col in COLS:
        save[col] = data[col]
        save[f"{state}__{col}"] = data[col]
    np.savez_compressed(out_npz, **save)
    npz_sha = sha256(out_npz)

    # per-batch metadata (parsed above from <raw>/logs/c<chain>_<seed>.log and timings.txt)
    batches = []
    for fp in files:
        tag = os.path.basename(fp)[:-4]
        b = batches_meta.get(tag)
        if b is None:
            continue
        t = timings.get(tag)
        b = dict(b)
        b.update({"csv": os.path.relpath(fp, ROOT).replace(os.sep, "/"),
                  "csv_rows": sum(1 for _ in open(fp)) - 1,
                  "csv_sha256": sha256(fp)})
        if t:
            b["wall_s"] = t["t1"] - t["t0"]
            b["chain"] = t["chain"]
        batches.append(b)
    batches.sort(key=lambda d: d["seed"])

    q = {str(p): float(np.percentile(data["m"], p)) for p in (0.1, 1, 50, 99, 99.9)}
    qc = {
        "n_rows": int(n), "n_incomplete_csv_lines_skipped": int(n_skipped),
        "m_min": float(data["m"].min()), "m_max": float(data["m"].max()),
        "m_percentiles": q,
        "m_onium_min": float(data["m_onium"].min()), "m_onium_max": float(data["m_onium"].max()),
        "mean_n_fsr_gamma": float(data["n_fsr_gamma"].mean()),
        "frac_events_with_photon": float(np.mean(data["n_fsr_gamma"] > 0)),
        "mean_e_fsr_gamma_sum": float(data["e_fsr_gamma_sum"].mean()),
        "q1_all_plus": bool(np.all(data["q1"] == 1)), "q2_all_minus": bool(np.all(data["q2"] == -1)),
        "weight_min": float(data["weight"].min()), "weight_max": float(data["weight"].max()),
        "weight_median": float(np.median(data["weight"])),
        "weight_sum": float(data["weight"].sum()), "weight_sum2": float((data["weight"] ** 2).sum()),
        "n_eff_total": float(data["weight"].sum() ** 2 / (data["weight"] ** 2).sum()),
        "max_abs_y": float(np.abs(data["y"]).max()),
        "max_abs_eta_muon": float(max(np.abs(data["eta1"]).max(), np.abs(data["eta2"]).max())),
        "min_pt_muon": float(min(data["pt1"].min(), data["pt2"].min())),
    }
    anchor = {
        "acceptance": {"mu_pt_min": MU_PT_MIN, "mu_abs_eta_max": MU_ETA_MAX,
                       "mass_window_GeV": [lo, hi],
                       "eta_edges": ETA_EDGES, "pt_edges": PT_EDGES},
        "n_rows_in_window": int(sel.sum()),
        "sum_w": float(w.sum()), "sum_w2": float((w ** 2).sum()),
        "n_eff_total": float(w.sum() ** 2 / (w ** 2).sum()) if w.size else 0.0,
        "neff_per_cell_16": [float(x) for x in tr],
        "neff_per_cell_20": [float(x) for x in neff],
        "n_per_cell_16": [int(x) for x in ncell[[i * 5 + j for i in range(4) for j in (1, 2, 3, 4)]]],
        "n_per_cell_20": [int(x) for x in ncell],
        "min_neff_16": float(min(tr)),
        "min_neff_12": float(min(neff[i * 5 + j] for i in range(4) for j in (1, 2, 3))),
        "n_cells_above_1e4": int(sum(1 for x in tr if x >= 1e4)),
    }
    settings_txt = open(settings_path).read() if os.path.isfile(settings_path) else None
    manifest = {
        "task": "T4c K4",
        "state": state, "state_pdg_id": sid, "fsr": ("on" if subset == "fsr" else "off"),
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pythia_version": "8.318", "pythia_install": "~/hep/pythia8 (WSL Ubuntu)",
        "generator": {
            "source": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4c_onia_bias_gen.cc",
            "source_sha256": sha256(os.path.join(ROOT, "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4c_onia_bias_gen.cc")),
            "base": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4b_onia_fsr_gen.cc",
            "base_sha256": sha256(os.path.join(ROOT, "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4b_onia_fsr_gen.cc")),
            "diff_vs_base": diff_vs_base(),
            "binary": "~/t4c_work/t4c_onia_bias_gen (WSL)",
            "compile": "g++ -O2 -std=c++17 -o ~/t4c_work/t4c_onia_bias_gen code/t4c_onia_bias_gen.cc -I~/hep/pythia8/include -L~/hep/pythia8/lib -lpythia8 -Wl,-rpath,~/hep/pythia8/lib",
        },
        "settings_file": {"path": os.path.relpath(settings_path, ROOT).replace(os.sep, "/"),
                          "sha256": sha256(settings_path) if os.path.isfile(settings_path) else None,
                          "lines": settings_txt.splitlines() if settings_txt else None},
        "columns": COLS,
        "npz_keys": sorted(save.keys()),
        "npz": {"path": os.path.relpath(out_npz, ROOT).replace(os.sep, "/"),
                "sha256": npz_sha, "size_bytes": os.path.getsize(out_npz)},
        "production": {
            "n_batches": len(batches),
            "seeds": [batches[0]["seed"], batches[-1]["seed"]] if batches else None,
            "n_events_total": int(sum(b["events"] for b in batches)),
            "n_has_state": int(sum(b["has"] for b in batches)),
            "n_two_mu": int(sum(b["two_mu"] for b in batches)),
            "n_stored": int(sum(b["stored"] for b in batches)),
            "sumw_total": float(sum(b["sumw"] for b in batches)),
            "sumw2_total": float(sum(b["sumw2"] for b in batches)),
            "sumw_stored": float(sum(b["sumw_stored"] for b in batches)),
            "sumw2_stored": float(sum(b["sumw2_stored"] for b in batches)),
            "sigma_gen_nb": [float(batch["sigmaGen"]) for batch in batches],
            "sigma_gen_nb_err": [float(batch["sigmaErr"]) for batch in batches],
            "wall_s_sum": float(sum(b["wall_s"] for b in batches)),
            "wall_s_max": float(max((b["wall_s"] for b in batches), default=0.0)),
        },
        "anchor_window": anchor,
        "qc": qc,
        "merge_options": {"suffix": suffix, "complete_batches_only": bool(complete_only)},
        "timing_merge_s": time.time() - t0,
    }
    mpath = os.path.join(OUT, f"{stem}_manifest.json")
    with open(mpath, "w") as f:
        json.dump(manifest, f, indent=2)
    with open(os.path.join(OUT, f"{stem}_batches.json"), "w") as f:
        json.dump({"task": "T4c K4", "state": state, "fsr": manifest["fsr"], "batches": batches}, f, indent=2)
    print(f"[{state}/{subset}] rows={n} npz={manifest['npz']['size_bytes']} B "
          f"batches={len(batches)} events={manifest['production']['n_events_total']} "
          f"min16={anchor['min_neff_16']:.1f} min12={anchor['min_neff_12']:.1f} "
          f"wall_s_sum={manifest['production']['wall_s_sum']:.0f}")
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", default="jpsi,psi2s,ups1s")
    ap.add_argument("--subsets", default="nofsr,fsr")
    ap.add_argument("--suffix", default="", help="appended after _biased_v1 in output names")
    ap.add_argument("--complete-only", action="store_true",
                    help="only merge batches whose log already carries a BATCH line")
    args = ap.parse_args()
    res = {}
    for s in [x.strip() for x in args.states.split(",") if x.strip()]:
        for sub in [x.strip() for x in args.subsets.split(",") if x.strip()]:
            sp = find_settings(s)
            m = merge(s, sub, sp, suffix=args.suffix, complete_only=args.complete_only)
            if m:
                res[f"{s}/{sub}"] = {"npz": m["npz"], "n_rows": m["qc"]["n_rows"],
                                     "min_neff_16": m["anchor_window"]["min_neff_16"],
                                     "min_neff_12": m["anchor_window"]["min_neff_12"],
                                     "npz_sha256": m["npz"]["sha256"],
                                     "batches": m["production"]["n_batches"]}
    print(json.dumps(res, indent=2))