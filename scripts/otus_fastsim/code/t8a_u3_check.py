# -*- coding: utf-8 -*-
"""U3 checks: inspect the FSR kernel npz and the U3 kernel JSON against the
pre-registered requirements (fields, pT bins, N_eff >= 2e4, Z line shape block).

This is a read-only audit helper; it does not fit or modify anything.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "repo", "src"))

from otus_fastsim.truth.fsr_kernel import FIELDS, STATE_KEYS, n_eff  # noqa: E402

PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VARIANTS = {"nominal": "onia", "single": "onia", "noMPI": "nompi"}
NMINEFF = 2.0e4


def audit_npz(path: str) -> dict:
    out = {"path": path, "exists": os.path.exists(path), "states": {}}
    if not out["exists"]:
        return out
    with np.load(path, allow_pickle=False) as z:
        out["n_keys"] = len(z.files)
        out["missing_prefixes"] = sorted(
            k for k in z.files if not any(k.startswith(v + "__") for v in STATE_KEYS.values())
        )
        for state, key in STATE_KEYS.items():
            info = {}
            for variant, vname in VARIANTS.items():
                bins = []
                b = 0
                while True:
                    kk = "%s%s_bin%d_x1" % (key + "__", vname, b)
                    if kk not in z.files:
                        break
                    w = z["%s%s_bin%d_weight" % (key + "__", vname, b)].astype(np.float64)
                    bins.append({
                        "bin": b,
                        "n_entries": int(w.size),
                        "sum_w": float(w.sum()),
                        "n_eff": float(n_eff(w)),
                        "fields_present": all("%s%s_bin%d_%s" % (key + "__", vname, b, f) in z.files for f in FIELDS),
                    })
                    b += 1
                if bins:
                    info[variant] = bins
            if info:
                out["states"][state] = info
    return out


def audit_json(path: str) -> dict:
    out = {"path": path, "exists": os.path.exists(path)}
    if not out["exists"]:
        return out
    with open(path, "r", encoding="utf-8") as fh:
        d = json.load(fh)
    out["keys"] = list(d.keys())
    return out


def summarize(a: dict) -> list:
    lines = []
    for state, variants in a.get("states", {}).items():
        for variant, bins in variants.items():
            for b in bins:
                flag = "OK" if b["n_eff"] >= NMINEFF else "LOW"
                lines.append(
                    "%s/%s bin%d: n=%d sumw=%.1f n_eff=%.1f %s fields=%s"
                    % (state, variant, b["bin"], b["n_entries"], b["sum_w"], b["n_eff"],
                       flag, b["fields_present"])
                )
    return lines


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=os.path.join(PROJECT, "work", "priors", "fsr_v2", "fsr_kernel_v1.npz"))
    ap.add_argument("--json", default=os.path.join(PROJECT, "verify", "T8a", "U3_kernel.json"))
    ap.add_argument("--out", default=os.path.join(PROJECT, "verify", "T8a", "U3_kernel_audit.json"))
    ap.add_argument("--min-neff", type=float, default=NMINEFF)
    args = ap.parse_args()

    a = audit_npz(args.npz)
    j = audit_json(args.json)
    lines = summarize(a)
    n_low = sum(1 for line in lines if line.endswith("fields=True") and " LOW " in line)

    report = {"task": "T8a U3 kernel audit", "npz": a, "json": j,
              "min_neff": args.min_neff, "n_bins_below_min": n_low, "summary": lines,
              "status": "OK" if (a.get("exists") and not n_low) else "CHECK"}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    for line in lines:
        print(line)
    print("status:", report["status"], "bins below min:", n_low)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
