# T4b G3: merge raw batch CSVs into one npz per onia state + manifest + batches.json.
# Input : work/priors/fsr_v1/raw/<sub>/<tag>.csv  (15 columns, header row)
# Output: work/priors/fsr_v1/<state>_fsr_v1.npz
#         work/priors/fsr_v1/<state>_fsr_v1_manifest.json
#         work/priors/fsr_v1/<state>_fsr_v1_batches.json
# No generation-level cut is applied here: every row the generator accepted is kept
# (G2/G3 requirement). Mass-window QC numbers are reported, not applied.
import argparse, glob, hashlib, json, os, re, statistics, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "D:/otus_program_data/otus_fastsim/priors/fsr_v1")
COLS = ["m", "pt", "y", "pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2"]
EXTRA = ["m_onium", "n_fsr_gamma", "e_fsr_gamma_sum"]
STATE_ID = {"jpsi": 443, "psi2s": 100443, "ups1s": 553}

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def read_csv_tolerant(path):
    # 15 columns: source + 14 numeric ones; the source label is dropped here.
    rows, skipped = [], 0
    with open(path, "r", newline="") as f:
        header = f.readline().rstrip("\n").split(",")
        if len(header) != 15 or header[0] != "source":
            raise ValueError(f"unexpected header in {path}: {header[:4]}")
        for line in f:
            parts = line.rstrip("\n").split(",")
            if len(parts) != 15:
                skipped += 1
                continue
            try:
                rows.append([float(x) for x in parts[1:]])
            except ValueError:
                skipped += 1
    return rows, skipped

def parse_batches(sub):
    logs = sorted(glob.glob(os.path.join(OUT, "logs", "*.log")))
    timings = {}
    tp = os.path.join(OUT, "timings.txt")
    if os.path.isfile(tp):
        for line in open(tp):
            p = line.split()
            if len(p) == 7:
                timings[p[0]] = {"seed": int(p[1]), "n_events": int(p[2]),
                                 "state": int(p[3]), "sub": p[4],
                                 "t0": float(p[5]), "t1": float(p[6])}
    out = []
    for lp in logs:
        tag = os.path.basename(lp)[:-4]
        txt = open(lp, errors="replace").read()
        m = re.search(r"^BATCH (\S+) seed=(\d+) events=(\d+) state=(\d+) qed=(\d+) has=(\d+) accepted=(\d+) ngamma_tot=(\d+)$", txt, re.M)
        if not m or m.group(1) != tag:
            continue
        if tag not in timings:
            continue
        t = timings[tag]
        if t["sub"] != sub:
            continue
        csvp = os.path.join(OUT, "raw", sub, tag + ".csv")
        out.append({
            "tag": tag, "seed": int(m.group(2)), "n_events": int(m.group(3)),
            "state": int(m.group(4)), "qed": int(m.group(5)),
            "has_state": int(m.group(6)), "accepted": int(m.group(7)),
            "ngamma_tot": int(m.group(8)),
            "wall_s": t["t1"] - t["t0"],
            "csv": os.path.relpath(csvp, ROOT).replace(os.sep, "/"),
            "csv_rows": (sum(1 for _ in open(csvp)) - 1) if os.path.isfile(csvp) else None,
            "csv_sha256": sha256(csvp) if os.path.isfile(csvp) else None,
        })
    out.sort(key=lambda d: d["seed"])
    return out

def diff_vs_base():
    import difflib
    base = os.path.join(ROOT, "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4_e5_ups1s_gen.cc")
    new = os.path.join(ROOT, "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4b_onia_fsr_gen.cc")
    a = open(base, encoding="utf-8").read().splitlines()
    b = open(new, encoding="utf-8").read().splitlines()
    return list(difflib.unified_diff(a, b, fromfile="C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4_e5_ups1s_gen.cc",
                                     tofile="C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4b_onia_fsr_gen.cc", lineterm="", n=2))

def merge_state(state):
    sub = state
    files = sorted(glob.glob(os.path.join(OUT, "raw", sub, "*.csv")))
    if not files:
        print(f"[{state}] no raw CSV; skipped")
        return None
    cols = {c: [] for c in COLS + EXTRA}
    n_skipped = 0
    t0 = time.time()
    for fp in files:
        rows, sk = read_csv_tolerant(fp)
        n_skipped += sk
        arr = np.asarray(rows, dtype=np.float64) if rows else np.zeros((0, 14))
        for j, c in enumerate(COLS + EXTRA):
            cols[c].append(arr[:, j])
    data = {c: np.concatenate(v) for c, v in cols.items()}
    for c in data:
        data[c] = data[c].astype(np.float64)
    n = data["m"].size
    if n == 0:
        print(f"[{state}] zero rows; skipped")
        return None
    out_npz = os.path.join(OUT, f"{state}_fsr_v1.npz")
    save = {}
    for c in COLS + EXTRA:
        save[c] = data[c]
        save[f"{state}__{c}"] = data[c]
    np.savez_compressed(out_npz, **save)
    npz_sha = sha256(out_npz)

    batches = parse_batches(sub)
    tot_events = sum(b["n_events"] for b in batches)
    tot_has = sum(b["has_state"] for b in batches)
    tot_acc = sum(b["accepted"] for b in batches)
    q = {p: float(np.percentile(data["m"], p)) for p in (0.1, 1, 50, 99, 99.9)}
    qc = {
        "n_rows": int(n),
        "m_min": float(data["m"].min()), "m_max": float(data["m"].max()),
        "m_percentiles": q,
        "frac_m_below_pdg_minus_100MeV": float(np.mean(data["m"] < ({"jpsi": 3.0, "psi2s": 3.6, "ups1s": 9.3}[state]))),
        "m_onium_min": float(data["m_onium"].min()), "m_onium_max": float(data["m_onium"].max()),
        "mean_n_fsr_gamma": float(data["n_fsr_gamma"].mean()),
        "frac_events_with_photon": float(np.mean(data["n_fsr_gamma"] > 0)),
        "mean_e_fsr_gamma_sum": float(data["e_fsr_gamma_sum"].mean()),
        "q1_all_plus": bool(np.all(data["q1"] == 1)), "q2_all_minus": bool(np.all(data["q2"] == -1)),
        "max_abs_y": float(np.abs(data["y"]).max()),
        "max_abs_eta_muon": float(max(np.abs(data["eta1"]).max(), np.abs(data["eta2"]).max())),
        "min_pt_muon": float(min(data["pt1"].min(), data["pt2"].min())),
        "n_incomplete_csv_lines_skipped": n_skipped,
    }
    manifest = {
        "task": "T4b G3",
        "state": state, "state_pdg_id": STATE_ID[state],
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pythia_version": "8.318",
        "pythia_install": "~/hep/pythia8 (WSL Ubuntu)",
        "generator": {
            "source": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4b_onia_fsr_gen.cc",
            "source_sha256": sha256(os.path.join(ROOT, "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4b_onia_fsr_gen.cc")),
            "base": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4_e5_ups1s_gen.cc",
            "base_sha256": sha256(os.path.join(ROOT, "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4_e5_ups1s_gen.cc")),
            "diff_vs_base": diff_vs_base(),
            "compile": "g++ -O2 -std=c++17 -o ~/t4b_work/t4b_onia_fsr_gen code/t4b_onia_fsr_gen.cc -I~/hep/pythia8/include -L~/hep/pythia8/lib -lpythia8 -Wl,-rpath,~/hep/pythia8/lib",
            "binary": "~/t4b_work/t4b_onia_fsr_gen (WSL)",
        },
        "settings": {
            "Onia:all(3S1)": "on",
            "443/100443/553/100553:onMode": "off",
            "443/100443/553/100553:onIfAny": 13,
            "HadronLevel:QED": "on",
            "TimeShower:gammaModeHad": 1,
            "TimeShower:QEDshowerByL": "on",
            "Random:setSeed": "on",
            "random_seed": "per batch, see batches json",
            "generation_level_cut": "none",
            "acceptance": "exactly two final-state muons with |pdgId| == 13",
        },
        "columns": COLS + EXTRA,
        "npz_keys": sorted(save.keys()),
        "npz": {
            "path": os.path.relpath(out_npz, ROOT).replace(os.sep, "/"),
            "sha256": npz_sha, "size_bytes": os.path.getsize(out_npz),
        },
        "production": {
            "n_batches": len(batches), "seeds": [batches[0]["seed"], batches[-1]["seed"]],
            "n_events_total": tot_events, "n_has_state": tot_has, "n_accepted": tot_acc,
            "acceptance_per_event": tot_acc / tot_events if tot_events else None,
            "acceptance_per_has_state": tot_acc / tot_has if tot_has else None,
            "wall_s_sum": sum(b["wall_s"] for b in batches),
        },
        "qc": qc,
        "timing_merge_s": time.time() - t0,
    }
    with open(os.path.join(OUT, f"{state}_fsr_v1_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    with open(os.path.join(OUT, f"{state}_fsr_v1_batches.json"), "w") as f:
        json.dump({"task": "T4b G3", "state": state, "batches": batches,
                   "totals": {"n_batches": len(batches), "n_events": tot_events,
                              "n_has_state": tot_has, "n_accepted": tot_acc,
                              "wall_s_sum": sum(b["wall_s"] for b in batches)}}, f, indent=2)
    print(f"[{state}] rows={n} npz={manifest['npz']['size_bytes']} B "
          f"batches={len(batches)} accepted={tot_acc} wall_s={manifest['production']['wall_s_sum']:.0f}")
    return manifest

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", default="jpsi,psi2s,ups1s")
    args = ap.parse_args()
    res = {}
    for s in [x.strip() for x in args.states.split(",") if x.strip()]:
        m = merge_state(s)
        if m:
            res[s] = {"npz": m["npz"], "n_rows": m["qc"]["n_rows"],
                      "n_batches": m["production"]["n_batches"],
                      "n_accepted": m["production"]["n_accepted"]}
    print(json.dumps(res, indent=2))
