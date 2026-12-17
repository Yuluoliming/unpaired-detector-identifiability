"""Compare a closure rerun with the archived delivered closure, leaf by leaf.

R3 of the follow-up book: rerun the delivered checkpoint/config and record whether
the archived hist_validation.json is reproduced. Only numeric leaves are compared
(JSON integers and floats); NaN is treated as equal to NaN because the archived
gated-out rows carry NaN for missing anchors.

Usage: py -3.10 code/ml/compare_closure_repro.py [ARCHIVED] [RERUN] [OUT]
"""
from __future__ import annotations
import json, math, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def walk(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, f"{prefix}.{k}" if prefix else k)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from walk(v, f"{prefix}[{i}]")
    elif isinstance(obj, bool):
        return
    elif isinstance(obj, (int, float)):
        yield prefix, obj


def isnan(x):
    return isinstance(x, float) and math.isnan(x)


def same(a, b):
    return True if (isnan(a) and isnan(b)) else a == b


def main():
    old_p = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json"
    new_p = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/r3_closure_repro16m/hist_validation.json"
    out_p = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/closure_reproducibility.json"
    old = json.loads(old_p.read_text(encoding="utf-8"))
    new = json.loads(new_p.read_text(encoding="utf-8"))
    o = dict(walk(old)); n = dict(walk(new))
    common = [k for k in o if k in n]
    diffs = []
    for k in common:
        if not same(o[k], n[k]):
            numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (o[k], n[k]))
            diffs.append({
                "path": k, "archived": o[k], "rerun": n[k],
                "abs_diff": abs(float(n[k]) - float(o[k]))
                if numeric and not isnan(o[k]) and not isnan(n[k]) else None,
            })
    rep = {
        "purpose": "R3: does the delivered checkpoint/config reproduce the archived closure?",
        "archived": str(old_p),
        "rerun": str(new_p),
        "definition": "numeric leaves = JSON int/float values anywhere in the tree; NaN equals NaN",
        "n_numeric_leaves_archived": len(o),
        "n_numeric_leaves_rerun": len(n),
        "n_common_paths": len(common),
        "n_identical": len(common) - len(diffs),
        "n_differing": len(diffs),
        "n_only_archived": len([k for k in o if k not in n]),
        "n_only_rerun": len([k for k in n if k not in o]),
        "diffs": diffs,
        "diffs_first20": diffs[:20],
        "metadata": {
            "checkpoint": old.get("checkpoint"),
            "ckpt_sha256": old.get("ckpt_sha256"),
            "n_resample": old.get("n_resample"),
            "simulator_seed": old.get("simulator_seed"),
            "rng_seed": old.get("rng_seed"),
            "tolerance": old.get("tolerance"),
            "reco_binning": old.get("reco_binning"),
            "old_generated_utc": old.get("generated_utc"),
            "new_generated_utc": new.get("generated_utc"),
        },
        "overall_primary": {"archived": old.get("overall_primary"),
                            "rerun": new.get("overall_primary")},
    }
    out_p.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps({k: rep[k] for k in rep if k not in ("diffs", "diffs_first20")}, indent=1))
    for d in diffs[:20]:
        print(d)


if __name__ == "__main__":
    main()
