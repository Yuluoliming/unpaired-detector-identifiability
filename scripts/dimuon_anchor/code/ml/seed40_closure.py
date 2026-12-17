import json, subprocess, sys, glob, os, argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

parser = argparse.ArgumentParser()
parser.add_argument("--jobs", type=int, default=1)
args = parser.parse_args()

ROOT = Path(".").resolve()
ckpts = sorted(glob.glob("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_seed40_*.pt"))


def run_one(ck):
    tag = Path(ck).stem.replace("neural_response_", "")
    out = ROOT / "results" / "ml" / f"closure_{tag}"
    if not (out / "hist_validation.json").exists():
        cmd = [sys.executable, "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_hist.py", "--ckpt", ck,
               "--kin-cap", "16000000", "--out", str(out)]
        r = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True)
        print(tag, "exit", r.returncode, flush=True)
        if r.returncode != 0:
            print(r.stdout[-1000:], flush=True)
            return None
    p = out / "hist_validation.json"
    if not p.exists():
        print(tag, "no json", flush=True)
        return None
    d = json.loads(p.read_text())
    n = d["overall_primary"]["n_bins"]
    k = d["overall_primary"]["n_pass"]
    return {"tag": tag, "n": n, "pass": k,
            "fraction": k / n if n else None}


rows = []
if args.jobs <= 1:
    for ck in ckpts:
        row = run_one(ck)
        if row:
            rows.append(row)
else:
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(run_one, ck): ck for ck in ckpts}
        for fut in as_completed(futs):
            row = fut.result()
            if row:
                rows.append(row)

rows.sort(key=lambda r: r["tag"])
out = {"n_seeds": len(rows), "rows": rows}
Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed40_closure_summary.json").write_text(
    json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
