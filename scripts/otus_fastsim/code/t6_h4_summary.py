"""Summarise verify/T6/H4_b0_val_metrics.json into a compact, report-ready digest."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T6" / "H4_b0_val_metrics.json"


def fmt(x, nd=4):
    if x is None:
        return "None"
    try:
        return format(float(x), "." + str(nd) + "g")
    except (TypeError, ValueError):
        return str(x)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=str(DEFAULT))
    args = ap.parse_args(argv)
    d = json.load(open(args.json, encoding="utf-8"))
    print("keys:", list(d))
    print("task", d.get("task"), d.get("generated_at_utc"), "seeds", d.get("seeds"))

    s = d.get("sample", {})
    print()
    print("[sample] rows", s.get("n_rows_val"), "pass_b", s.get("n_rows_pass_dxy"),
          "pairs", s.get("n_pairs"), "seconds", s.get("sample_seconds"))
    for k in ("truth_stats", "model_stats"):
        st = s.get(k) or {}
        print(k, {kk: st.get(kk) for kk in ("N", "med", "sigma68", "f3", "f5")})

    z = d.get("zero_reference", {})
    halves = z.get("halves", {})
    print()
    print("[zero halves] keys", list(halves))
    a2b = halves.get("a_to_b", {}).get("summary", {})
    print("a_to_b offset", a2b.get("offset"), "width", a2b.get("width"))
    print("a_to_b mmd2", a2b.get("mmd2"), "ks_mean", a2b.get("ks_mean"))
    b = z.get("bootstrap", {}).get("per_metric", {})
    print("[zero per_metric]")
    for k, v in b.items():
        if isinstance(v, dict):
            print("  ", k, "mean", fmt(v.get("mean")), "std", fmt(v.get("std")))

    cmp = d.get("compare", {}).get("summary", {})
    print()
    print("[compare summary]")
    for k, v in cmp.items():
        print("  ", k, v)

    cells = d.get("cell_table", [])
    print()
    print("[cell table] n", len(cells))
    if cells:
        print("keys:", list(cells[0]))
        rows = sorted(cells, key=lambda c: -abs(c.get("z_offset") or 0))[:8]
        print("top |z_offset|:")
        for c in rows:
            print("  cell", c["cell"], c.get("label"), "N", c.get("N_truth"),
                  "off", fmt(c.get("offset")), "z", fmt(c.get("z_offset")),
                  "ratio", fmt(c.get("ratio_offset")), "w", fmt(c.get("width")),
                  "z_w", fmt(c.get("z_width")), "df3", fmt(c.get("d_f3")),
                  "df5", fmt(c.get("d_f5")))

    rb = d.get("robust_mmd", {})
    print()
    print("[robust mmd] keys", list(rb)[:10])
    prof = d.get("profiles", {})
    print("[profiles] keys", list(prof))
    pr = prof.get("phi") or []
    print("phi entries", len(pr), "first", pr[0] if pr else None)

    pair = d.get("pair", {})
    print()
    print("[pair] n_pairs", pair.get("n_pairs"), "used", pair.get("n_pairs_used"))
    print("truth", pair.get("truth"))
    print("model", pair.get("model"))
    print("bootstrap", pair.get("bootstrap"))
    print("halves", pair.get("halves"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
