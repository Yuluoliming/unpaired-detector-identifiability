"""Information budget, recomputed with the CORRECTED width estimator.

WHY THIS IS A RERUN
-------------------
The first budget ladder (J/psi -> Z extrapolation 22.0% -> 17.7% -> 6.8% -> 6.1%)
was produced while `soft_core_sigma` still had the fixed-point-at-zero bug
(docs/ml/01_simulator_validation.md sections 21-22). Those numbers must not be
quoted. This script retrains the same ladder with the corrected estimator and
scores every configuration on the anchor regions it did NOT see.

Design
  config A : train on J/psi only                  -> held out: psi(2S), Upsilon(1S)
  config B : train on J/psi + psi(2S)             -> held out: Upsilon(1S)
  config C : train on J/psi + psi(2S) + Upsilon(1S)-> held out: (none in primary)
  Z is always held out and reported separately; its width contains QED FSR,
  which belongs to the truth distribution, so it is a reference number only.

Output: results/ml/info_budget.json  + a printed table.

Run:  python code/ml/info_budget.py [--steps 400]
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml"
PY = sys.executable

CONFIGS = [
    ("A_jpsi", ["jpsi"]),
    ("B_jpsi_psi2s", ["jpsi", "psi2s"]),
    ("C_jpsi_psi2s_ups1s", ["jpsi", "psi2s", "ups1s"]),
]
PRIMARY = ("jpsi", "psi2s", "ups1s")


def run(cmd: list[str]) -> None:
    print("  $", " ".join(cmd[-6:]), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-2000:])
        print(r.stderr[-2000:])
        raise SystemExit(f"command failed: {cmd}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--n-pairs", type=int, default=200_000)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    ladder = []
    for tag, regions in CONFIGS:
        print(f"\n=== {tag}: training on {regions}", flush=True)
        run([PY, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code") / "ml" / "fit_anchors_v2.py"),
             "--regions", ",".join(regions), "--steps", str(args.steps),
             "--n-pairs", str(args.n_pairs), "--sig-hi-a", "0.06",
             "--tag", f"budget_{tag}"])
        ck = OUT / f"neural_response_budget_{tag}.pt"
        run([PY, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code") / "ml" / "validate_hist.py"),
             "--ckpt", str(ck), "--n-resample", "150000"])
        shutil.copy(OUT / "hist_validation.json",
                    OUT / f"hist_validation_budget_{tag}.json")
        rep = json.loads((OUT / f"hist_validation_budget_{tag}.json")
                         .read_text(encoding="utf-8"))
        entry = {"tag": tag, "trained_on": regions, "held_out": {}}
        for region, v in rep["regions"].items():
            if region in regions or not v.get("rows"):
                continue
            rows = v["rows"]
            ratios = np.array([x["ratio"] for x in rows])
            n_pass = int(sum(1 for x in rows if x["dev"] <= rep["tolerance"]))
            entry["held_out"][region] = {
                "n_bins": len(rows), "n_pass": n_pass,
                "median_ratio": float(np.median(ratios)),
                "rms_log_ratio": float(np.sqrt((np.log(ratios) ** 2).mean())),
                "criterion": v.get("criterion"),
            }
        ladder.append(entry)
        for region, e in entry["held_out"].items():
            print(f"    held-out {region:7s} bins={e['n_bins']:2d} "
                  f"pass={e['n_pass']:2d} median_ratio={e['median_ratio']:.3f} "
                  f"rms_log={e['rms_log_ratio']:.4f}", flush=True)

    print("\n" + "=" * 78)
    print("INFORMATION BUDGET (corrected estimator; sigma_sim/sigma_data, expect 1.000)")
    print(f"{'trained on':34s} {'held-out region':9s} {'bins':>5s} {'pass':>5s} "
          f"{'median':>7s} {'rms_log':>8s}")
    for e in ladder:
        for region, v in e["held_out"].items():
            print(f"{','.join(e['trained_on']):34s} {region:9s} {v['n_bins']:5d} "
                  f"{v['n_pass']:5d} {v['median_ratio']:7.3f} {v['rms_log_ratio']:8.4f}")

    (OUT / "info_budget.json").write_text(
        json.dumps({"steps": args.steps, "n_pairs": args.n_pairs,
                    "note": "recomputed after fixing the soft_core_sigma fixed-point bug; "
                            "the earlier 22.0/17.7/6.8/6.1 percent ladder is superseded",
                    "ladder": ladder, "wall_s": round(time.time() - t0, 1)},
                   indent=1), encoding="utf-8")
    print(f"\nwrote {OUT/'info_budget.json'}  wall={time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
