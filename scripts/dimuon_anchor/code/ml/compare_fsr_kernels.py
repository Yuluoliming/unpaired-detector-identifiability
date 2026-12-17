"""Cross-check the particle-gun FSR kernel against the T8a kernel.

The T8a file is the onia quantile summary extracted from
work/priors/fsr_v2/fsr_kernel_v1.npz (weighted fifth percentile of
x = |p*_after| / |p*_before|, x1 and x2 merged).  Its per_bin_p5 values refer
to onium pT bins [0,8), [8,15) and [15,inf) GeV.  The gun kernel stores p5 at
the generated onium pT points 2, 10 and 30 GeV, one point per fastsim bin.
This script reports both sides and their difference; it does not modify the
inputs.

Usage:
    py -3.10 code/ml/compare_fsr_kernels.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GUN = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "fsr_kernel_round8_nominal.json"
DEFAULT_FASTSIM = ROOT.joinpath("results", "external", "fastsim_t8a_kernel.json")
DEFAULT_OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "fsr_kernel_crosscheck_round9.json"

REGIONS = ("jpsi", "psi2s", "ups1s")
BIN_LABELS = ("[0,8)", "[8,15)", "[15,inf)")
GUN_PT = (2.0, 10.0, 30.0)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gun", default=str(DEFAULT_GUN))
    ap.add_argument("--fastsim", default=str(DEFAULT_FASTSIM))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    gun_path = Path(args.gun)
    fs_path = Path(args.fastsim)
    gun = json.loads(gun_path.read_text(encoding="utf-8"))
    fs = json.loads(fs_path.read_text(encoding="utf-8"))

    rows = []
    for region in REGIONS:
        gpts = {float(x["pt_in_GeV"]): float(x["p5"])
                for x in gun["regions"][region]["pt_points"]}
        per_bin = [float(v) for v in fs[region]["per_bin_p5"]]
        if len(per_bin) != len(BIN_LABELS):
            raise SystemExit(f"{region}: expected 3 per_bin_p5 values, got {len(per_bin)}")
        for i, label in enumerate(BIN_LABELS):
            gp5 = gpts[GUN_PT[i]]
            fp5 = per_bin[i]
            rows.append({
                "region": region,
                "pt_bin": label,
                "gun_pt_GeV": GUN_PT[i],
                "gun_p5": gp5,
                "fastsim_per_bin_p5": fp5,
                "difference_gun_minus_fastsim": gp5 - fp5,
                "abs_difference": abs(gp5 - fp5),
            })
        rows.append({
            "region": region,
            "pt_bin": "pooled",
            "gun_pt_GeV": None,
            "gun_p5": None,
            "fastsim_pooled_p5": float(fs[region]["pooled_p5"]),
            "difference_gun_minus_fastsim": None,
            "abs_difference": None,
        })

    per_bin_rows = [r for r in rows if r["pt_bin"] != "pooled"]
    max_row = max(per_bin_rows, key=lambda r: r["abs_difference"])
    payload = {
        "gun_kernel": {
            "path": str(gun_path),
            "sha256": _sha256(gun_path),
            "p5_definition": "unweighted fifth percentile of x over the gun sample, one point per generated onium pT",
        },
        "fastsim_kernel": {
            "path": str(fs_path),
            "sha256": _sha256(fs_path),
            "provenance": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/external/fastsim_t8a_kernel.provenance.json",
            "p5_definition": "weighted fifth percentile of x; per_bin_p5 for onium pT [0,8), [8,15), [15,inf) GeV",
        },
        "bin_matching": "fastsim bin i is compared with the gun pT point 2, 10, 30 GeV (i = 0, 1, 2); this is a representative-point comparison, not an integral over the fastsim bin",
        "rows": rows,
        "max_abs_difference": {
            "value": float(max_row["abs_difference"]),
            "region": max_row["region"],
            "pt_bin": max_row["pt_bin"],
        },
        "max_abs_difference_by_region": {
            region: float(max(r["abs_difference"] for r in per_bin_rows if r["region"] == region))
            for region in REGIONS
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1) + chr(10), encoding="utf-8")
    print("wrote", out)
    for region in REGIONS:
        print(region)
        for r in per_bin_rows:
            if r["region"] == region:
                print(f"  {r['pt_bin']:8s} gun {r['gun_p5']:.6f} fastsim {r['fastsim_per_bin_p5']:.6f} diff {r['difference_gun_minus_fastsim']:+.6f}")
        print(f"  fastsim pooled {fs[region]['pooled_p5']:.6f}")
    print(f"max abs diff {max_row['abs_difference']:.6f} ({max_row['region']} {max_row['pt_bin']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
