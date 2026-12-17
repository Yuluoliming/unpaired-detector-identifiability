r"""Frozen evaluation on the one narrow resonance that never entered a decision.

WHY UPSILON(2S)
    Every other region in this study was exposed to a modelling choice: the
    12 $J/\\psi$ cells are the training set, the remaining $J/\\psi$ cells,
    $\psi(2S)$ and $\Upsilon(1S)$ took part in the tail-fraction selection, and
    the $Z$ fails the width criterion. $\Upsilon(2S)$ never entered the loss,
    the truth mixture or any hyper-parameter choice -- it is the only narrow
    resonance left. It is also the weakest possible test: only the slices whose
    own anchor fit reproduces the anchor table (the data gate) are usable, and
    that leaves very few of them (see the report).

THE FREEZE
    The script writes results/ml/frozen_manifest.json *before* it evaluates:
    the checkpoint and its SHA256, the slice list derived from the anchor table,
    the tolerance, the resample count and both seeds. It then refuses to run a
    second time: a frozen test is reported after one look, whatever the result.
    Pass --force only if the manifest itself has changed, and say why in the
    commit message; re-running until the answer is convenient is exactly what
    the freeze exists to prevent.

NOT FROZEN YET
    An event-level 20% split (the protocol the review asked for) is not
    available at pair level: the shards store `m, pt, y, pt1, eta1, phi1, q1,
    pt2, eta2, phi2, q2` and no event identifier, so a hash split would require
    regenerating the pair dataset from the ROOT files. That remains open; this
    script does not claim it.

Run:  python code/ml/frozen_eval.py [--force] [--n-resample N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from otus_core import RESONANCES  # noqa: E402
from ml.fastsim import FastSimulator  # noqa: E402
from ml.validate_hist import (  # noqa: E402
    ANCHOR_FIT, HISTS, MIN_DATA, RNG_SEED, SIM_SEED, load_kinematics,
    simulate_slice,
)
from ml.validate_perbin import ETA_EDGES, PT_EDGES, TOLERANCE, fit_peak  # noqa: E402

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml"
MANIFEST = OUT / "frozen_manifest.json"
REPORT = OUT / "frozen_eval_ups2s.json"
REGION = "ups2s"
CKPT = OUT / "neural_response_v7.pt"
CLOSURE_WINDOW = ANCHOR_FIT[REGION]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def anchor_cells() -> list[dict]:
    """Usable Upsilon(2S) anchor slices -> (ieta, ipt) of the validation binning."""
    summ = json.loads((Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "anchoring" / "summary.json")
                      .read_text(encoding="utf-8"))
    cells = []
    for s in summ["regions"][REGION]["slices"]:
        if not s.get("usable"):
            continue
        f = s.get("fit")
        if not f or "sigma" not in f:
            continue
        ie = int(np.clip(np.searchsorted(ETA_EDGES, 0.5 * sum(s["abseta"]), side="right") - 1,
                         0, len(ETA_EDGES) - 2))
        ip = int(np.clip(np.searchsorted(PT_EDGES, 0.5 * sum(s["apt"]), side="right") - 1,
                         0, len(PT_EDGES) - 2))
        cells.append({"ieta": ie, "ipt": ip, "anchor_sigma_MeV": float(f["sigma"]) * 1000.0,
                      "abseta": s["abseta"], "apt": s["apt"]})
    return cells


def build_manifest(n_resample: int) -> dict:
    return {
        "freeze_level": "model + protocol + truth reference; the region is never-used, "
                        "but the number of usable slices is small",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": {"checkpoint": CKPT.name, "sha256": sha256(CKPT)},
        "protocol": {"region": REGION, "tolerance": TOLERANCE,
                     "n_resample": n_resample, "simulator_seed": SIM_SEED,
                     "rng_seed": RNG_SEED,
                     "data_gate": "|sigma_data/anchor - 1| <= 0.10"},
        "declared_slices": anchor_cells(),
        "rationale": "Upsilon(2S) never entered the loss, the truth mixture or the "
                     "tail-fraction selection; it is the only narrow resonance left "
                     "in this data set that has not been used in a modelling choice.",
        "not_frozen": [
            "an event-level 20% hash split is not available at pair level: the shards "
            "carry no event identifier, so the split needs the pair dataset regenerated "
            "from ROOT",
            "the declared slices are few; this test can catch a gross failure but cannot "
            "establish 10% closure on its own",
        ],
        "run_once": True,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true",
                    help="re-run even though a frozen report exists")
    ap.add_argument("--n-resample", type=int, default=150_000)
    args = ap.parse_args()

    if MANIFEST.exists():
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        if manifest["model"]["sha256"] != sha256(CKPT):
            print("ABORT: the checkpoint does not match the frozen manifest; "
                  "a new model needs a new manifest, not a silent overwrite.")
            return 2
        if manifest["protocol"]["n_resample"] != args.n_resample:
            print(f"ABORT: manifest froze n_resample={manifest['protocol']['n_resample']}, "
                  f"got {args.n_resample}.")
            return 2
        print(f"manifest OK: {CKPT.name} sha256 {manifest['model']['sha256'][:12]}...")
    else:
        manifest = build_manifest(args.n_resample)
        MANIFEST.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        print(f"wrote {MANIFEST} (freeze precedes the evaluation)")

    if REPORT.exists() and not args.force:
        print(f"ABORT: {REPORT.name} already exists. A frozen test is reported after "
              f"one look; use --force only if the manifest changed.")
        return 3

    sim = FastSimulator(str(CKPT), device="cpu", seed=SIM_SEED)
    hz = np.load(HISTS)
    h = hz[f"h_{REGION}"]
    edges = hz[f"m_edges_{REGION}"]
    centers = 0.5 * (edges[:-1] + edges[1:])
    m0 = RESONANCES[REGION].mass
    kin = load_kinematics(float(edges[0]), float(edges[-1]))
    abseta = 0.5 * (np.abs(kin["eta1"]) + np.abs(kin["eta2"]))
    apt = 0.5 * (kin["pt1"] + kin["pt2"])
    rng = np.random.default_rng(RNG_SEED)

    rows = []
    for cell in manifest["declared_slices"]:
        ie, ip = cell["ieta"], cell["ipt"]
        hd = h[:, ie, ip].astype(np.float64)
        n_data = int(hd.sum())
        idx = np.flatnonzero((abseta >= ETA_EDGES[ie]) & (abseta < ETA_EDGES[ie + 1])
                             & (apt >= PT_EDGES[ip]) & (apt < PT_EDGES[ip + 1]))
        if n_data < MIN_DATA or idx.size < 200:
            rows.append({**cell, "n_data": n_data, "n_kin": int(idx.size),
                         "status": "skipped (statistics)"})
            print(f"  slice eta[{ETA_EDGES[ie]},{ETA_EDGES[ie+1]}) pt[{PT_EDGES[ip]},{PT_EDGES[ip+1]})"
                  f" skipped: n_data={n_data}, n_kin={idx.size}")
            continue
        fd = fit_peak(hd, centers, *CLOSURE_WINDOW, m0)
        if fd is None:
            rows.append({**cell, "n_data": n_data, "n_kin": int(idx.size),
                         "status": "skipped (data fit failed)"})
            continue
        gate = abs(fd["sigma"] / (cell["anchor_sigma_MeV"] / 1000.0) - 1.0)
        if gate > 0.10:
            rows.append({**cell, "n_data": n_data, "n_kin": int(idx.size),
                         "status": f"gated out (|sigma_data/anchor-1| = {gate:.3f})"})
            print(f"  slice eta[{ETA_EDGES[ie]},{ETA_EDGES[ie+1]}) pt[{PT_EDGES[ip]},{PT_EDGES[ip+1]})"
                  f" gated out: {gate:.3f}")
            continue
        r = simulate_slice(sim, kin, idx, m0, args.n_resample, rng)
        hs = np.histogram(r["m"], bins=edges)[0].astype(np.float64)
        kk = max(3, int(0.15 * hd.size))
        bkg = float(np.median(np.r_[hd[:kk], hd[-kk:]]))
        signal = fd["A"] * fd["sigma"] * np.sqrt(2 * np.pi) / fd["binw"]
        hs = hs * (signal / max(hs.sum(), 1.0)) + bkg
        fs = fit_peak(hs, centers, *CLOSURE_WINDOW, m0)
        if fs is None:
            rows.append({**cell, "n_data": n_data, "n_kin": int(idx.size),
                         "status": "skipped (sim fit failed)"})
            continue
        ratio = fs["sigma"] / fd["sigma"]
        rows.append({**cell, "n_data": n_data, "n_kin": int(idx.size),
                     "sigma_data_MeV": float(fd["sigma"]) * 1000.0,
                     "sigma_sim_MeV": float(fs["sigma"]) * 1000.0,
                     "ratio": float(ratio), "dev": float(abs(ratio - 1.0)),
                     "pass": bool(abs(np.log(ratio)) <= TOLERANCE),
                     "status": "evaluated"})
        print(f"  slice eta[{ETA_EDGES[ie]},{ETA_EDGES[ie+1]}) pt[{PT_EDGES[ip]},{PT_EDGES[ip+1]})"
              f" ratio {ratio:.3f} -> {'PASS' if rows[-1]['pass'] else 'FAIL'}")

    evaluated = [r for r in rows if r["status"] == "evaluated"]
    n_pass = sum(1 for r in evaluated if r["pass"])
    verdict = (f"{n_pass}/{len(evaluated)} frozen Upsilon(2S) slices within 10%"
               if evaluated else "no usable frozen slice: the data gate left none")
    print(f"\nFROZEN VERDICT: {verdict}")

    report = {"manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
              "evaluated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "model": manifest["model"], "protocol": manifest["protocol"],
              "n_declared": len(rows), "n_evaluated": len(evaluated),
              "n_pass": n_pass, "verdict": verdict, "slices": rows,
              "caveats": manifest["not_frozen"]}
    REPORT.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"wrote {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
