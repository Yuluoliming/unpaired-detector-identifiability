"""T4 / E5: merge Pythia Upsilon(1S) batch CSVs into work/priors/ups1s_v1.npz.

Provenance
  generator : code/t4_e5_ups1s_gen.cc (sha256 32b740f2b3881290e7f5a6895be1b64920709ee1cb0b3926898057900e3f910d)
  batches   : /home/ahrixmarin/t4_work/batch_<i>.csv, copied to work/priors/raw/
  Pythia    : 8.318 (~/hep/pythia8), settings identical to dimuon_anchor zprior_v2.cc
              except Random:setSeed/Random:seed (per-batch seeds 20261106..20261123)

Downstream step replicated from dimuon_anchor/code/mc/build_zprior_npz.py:
  MASS_WINDOW["ups1s"] = (9.00, 9.90); columns m,pt,y,pt1,eta1,phi1,q1,pt2,eta2,phi2,q2,
  written as <src>__<col> too, all float64, np.savez_compressed.

Usage: py -3.10 code/t4_e5_merge.py [--raw-glob PATTERN] [--out PATH]
"""
import argparse, glob, hashlib, json, os, sys, time
import numpy as np

COLS = ("m", "pt", "y", "pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2")
MASS_WINDOW = (9.00, 9.90)
GEN_SHA = "32b740f2b3881290e7f5a6895be1b64920709ee1cb0b3926898057900e3f910d"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


HEADER = "source,m,pt,y,pt1,eta1,phi1,q1,pt2,eta2,phi2,q2"


def load_csv(path):
    """Tolerant parser: skips a trailing partial line (possible if the file was
    still being written when copied) and counts it."""
    rows, n_bad = [], 0
    with open(path, "r", encoding="utf-8") as f:
        header = f.readline().strip()
        if header != HEADER:
            raise SystemExit(f"unexpected header in {path}: {header}")
        for line in f:
            parts = line.rstrip("\n").split(",")
            if len(parts) != 12:
                n_bad += 1
                continue
            rows.append([float(x) for x in parts[1:]])
    d = np.array(rows, dtype=np.float64) if rows else np.zeros((0, 11), dtype=np.float64)
    return d, n_bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-glob", default=os.path.join("work", "priors", "raw", "batch_*.csv"))
    ap.add_argument("--out", default=os.path.join("work", "priors", "ups1s_v1.npz"))
    args = ap.parse_args()

    t0 = time.time()
    files = sorted(glob.glob(args.raw_glob))
    if not files:
        raise SystemExit(f"no files matched {args.raw_glob}")

    parts, per_file = [], []
    for p in files:
        d, n_bad = load_csv(p)
        parts.append(d)
        per_file.append({"file": os.path.basename(p), "n_rows": int(d.shape[0]),
                         "n_incomplete_lines_skipped": int(n_bad),
                         "sha256": sha256_file(p), "size_bytes": os.path.getsize(p)})
        if n_bad:
            print(f"  WARNING {os.path.basename(p)}: skipped {n_bad} incomplete line(s)")
        print(f"  {os.path.basename(p):>14s}  rows={d.shape[0]:>7d}  ({time.time()-t0:.1f}s)")

    raw = np.vstack(parts)
    n_raw = int(raw.shape[0])
    m = raw[:, COLS.index("m")]
    inwin = (m >= MASS_WINDOW[0]) & (m < MASS_WINDOW[1])
    sel = raw[inwin]

    arrays = {f"ups1s__{c}": sel[:, i].astype(np.float64) for i, c in enumerate(COLS)}
    for c in COLS:
        arrays[c] = arrays[f"ups1s__{c}"]

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(args.out, **arrays)
    sz = os.path.getsize(args.out)
    out_sha = sha256_file(args.out)
    wall = time.time() - t0

    print()
    print(f"raw rows (553 present + exactly 2 final muons) : {n_raw}")
    print(f"inside mass window {MASS_WINDOW}            : {int(sel.shape[0])}"
          f"  ({100.0*sel.shape[0]/max(n_raw,1):.4f}% of raw)")
    print(f"npz : {args.out}  {sz:,} B  sha256 {out_sha}")
    print(f"wall: {wall:.1f} s")

    meta = {
        "task": "T4 E5 Upsilon(1S) prior generation",
        "generator_source": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4_e5_ups1s_gen.cc",
        "generator_sha256": GEN_SHA,
        "generator_model": "Pythia 8.318 (WSL Ubuntu, ~/hep/pythia8)",
        "settings": {
            "Onia:all(3S1)": "on",
            "443:onMode/onIfAny": "off / 13",
            "100443:onMode/onIfAny": "off / 13",
            "553:onMode/onIfAny": "off / 13",
            "100553:onMode/onIfAny": "off / 13",
            "Random:setSeed": "on",
            "Random:seed": "per batch (see batches)",
            "Print:quiet": "on",
            "Next:numberShowEvent": 0,
            "qed_fsr": "Pythia defaults untouched (TimeShower:QEDshowerByL/ByQ/ByOther, SpaceShower:QEDshowerByL/ByQ, TimeShower:QEDshowerByGamma all on)",
            "muon_fsr_timing": "final-state muons (isFinal()), i.e. after QED FSR",
            "generation_level_selection": "none (same as zprior_v2.cc); only requirement is a 553 in the event and exactly 2 final muons"
        },
        "mass_window_GeV": list(MASS_WINDOW),
        "n_rows_raw": n_raw,
        "n_rows_in_window": int(sel.shape[0]),
        "columns": list(COLS),
        "dtype": "float64 (all columns incl. q1, q2)",
        "files": per_file,
        "out": args.out,
        "out_size_bytes": sz,
        "out_sha256": out_sha,
        "wall_seconds": wall,
        "environment": {"python": sys.version.split()[0], "numpy": np.__version__},
    }
    mpath = os.path.splitext(args.out)[0] + "_manifest.json"
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"manifest: {mpath}")


if __name__ == "__main__":
    main()
