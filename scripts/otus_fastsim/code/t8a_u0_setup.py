# -*- coding: utf-8 -*-
"""T8a U0: environment record, R1 code copy audit, U0.3 dataset field audit,
U0.4 B0 placeholder check.  Writes verify/T8a/U0_setup.json.

Run with repo/.venv/Scripts/python.exe (torch is needed for U0.4).
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

OUT = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify", "T8a", "U0_setup.json")

sys.path.insert(0, os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\src"))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def run(cmd, **kw):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=120, **kw)
        return (p.stdout or "").strip()
    except Exception as exc:  # pragma: no cover - environment probe
        return f"<failed: {exc}>"


def git(*args):
    return run(["git", *args], cwd=r"C:\Users\AhrixMarin\Desktop\otus_program")


def env_block():
    import scipy
    import torch

    try:
        import onnxruntime
        ort = onnxruntime.__version__
    except Exception as exc:  # pragma: no cover
        ort = f"<missing: {exc}>"
    pythia = run(["wsl", "-e", "bash", "-lc",
                  "grep -m1 'define PYTHIA_VERSION' ~/hep/pythia8/include/Pythia8/Pythia.h; "
                  "ls -d ~/hep/pythia8; nproc; free -g | head -2 | tail -1"])
    return {
        "git_head": git("rev-parse", "HEAD"),
        "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_status_porcelain": git("status", "--porcelain").splitlines(),
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
        "torch_cuda": bool(torch.cuda.is_available()),
        "onnxruntime": ort,
        "platform": platform.platform(),
        "pythia_probe": pythia,
        "pythia_expected": "8.318 at ~/hep/pythia8",
    }


def r1_code_copies():
    files = {
        "physics_py": os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code", "otus_core", "physics.py"),
        "fit_anchors_v2_py": os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code", "ml", "fit_anchors_v2.py"),
        "make_pairs_py": os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code", "make_pairs.py"),
        "measure_anchor_py": os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code", "measure_anchor.py"),
        "t4_anchorfit_py": os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code", "t4_anchorfit.py"),
        "t4c_onia_bias_gen_cc": os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code", "t4c_onia_bias_gen.cc"),
        "t4c_settings_py": os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code", "t4c_settings.py"),
    }
    out = {}
    for key, path in files.items():
        out[key] = {
            "path": path,
            "exists": os.path.exists(path),
            "size": os.path.getsize(path) if os.path.exists(path) else None,
            "sha256": sha256(path) if os.path.exists(path) else None,
        }
    out["copied_into_repo"] = {
        "src/otus_fastsim/truth/rebuild.py": os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\src", "otus_fastsim", "truth", "rebuild.py"),
        "src/otus_fastsim/anchors/cells.py": os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\src", "otus_fastsim", "anchors", "cells.py"),
    }
    for key, path in out["copied_into_repo"].items():
        out[key] = {"path": path, "sha256": sha256(path) if os.path.exists(path) else None}
    out["note"] = ("R1: upstream files are read once and hashed here; from here on only the "
                   "copies under repo/src/otus_fastsim are imported.")
    return out


def u03_pair_dataset():
    dset = os.path.join(r"D:\otus_program_data\dimuon_anchor\datasets", "dimuon_pairs_v1")
    man_path = os.path.join(dset, "manifest.json")
    man = json.load(open(man_path, encoding="utf-8")) if os.path.exists(man_path) else {}
    shards = sorted(f for f in os.listdir(dset) if f.endswith(".npz")) if os.path.isdir(dset) else []
    first = os.path.join(dset, shards[0]) if shards else None
    fields, dtypes, n_rows = {}, {}, None
    if first and os.path.exists(first):
        with np.load(first) as z:
            for k in z.files:
                fields[k] = True
                dtypes[k] = str(z[k].dtype)
            n_rows = int(z[z.files[0]].shape[0])
    required_muon = ["pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2"]
    required_meta = ["run", "lumi", "lum", "luminosityBlock", "event"]
    have_muon = [k for k in required_muon if k in fields]
    missing_muon = [k for k in required_muon if k not in fields]
    have_meta = [k for k in required_meta if k in fields]
    branch_ev = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify", "T8a", "U0_data_source_branches.json")
    branch_audit = json.load(open(branch_ev, encoding="utf-8")) if os.path.exists(branch_ev) else {}
    return {
        "dataset": dset,
        "manifest": {"path": man_path, "sha256": sha256(man_path) if os.path.exists(man_path) else None,
                     "n_events": man.get("n_events"), "n_pairs": man.get("n_pairs"),
                     "n_shards": man.get("n_shards")},
        "n_shards_present": len(shards),
        "shard0": {"name": shards[0] if shards else None,
                   "size": os.path.getsize(first) if first else None,
                   "sha256": sha256(first) if first else None,
                   "n_rows": n_rows},
        "fields": {k: dtypes[k] for k in sorted(fields)},
        "required_pair_fields_present": have_muon,
        "required_pair_fields_missing": missing_muon,
        "provenance_fields_present": have_meta,
        "provenance_fields_missing": [k for k in ("run", "lumi", "event") if k not in fields],
        "source_root_branch_audit": branch_ev if os.path.exists(branch_ev) else None,
        "source_root_verdict": branch_audit.get("verdict"),
        "verdict": ("U0.3 FAILS: the pair dataset has the per-muon (pt, eta, phi, q) of both "
                    "muons but no run/luminosityBlock/event column, and the only data source "
                    "on disk (the slimmed DoubleMuParked ROOT, 61,540,413 entries) does not "
                    "carry them either -- it exposes six branches: nMuon, Muon_pt, Muon_eta, "
                    "Muon_phi, Muon_mass, Muon_charge.  No other copy of the original "
                    "NanoAOD exists on C:/D:/E: (code/t8a_probe_u0.py searched for *.root "
                    "> 100 MB).  The missing provenance is not recoverable from local data, "
                    "so U5 and U7 are BLOCKED under the U0.3 rule."),
        "event_id_meaning": ("event_id in the pair dataset is the global event index of the "
                             "slim file (make_pairs.py: base_id + ev_idx), i.e. a 0-based "
                             "ordinal, not a CMS run/lumi/event triple."),
    }


def u04_b0_placeholder():
    import torch
    from otus_fastsim.models.b0_gauss import B0Gauss

    params = os.path.join(r"D:\otus_program_data\otus_fastsim\artifacts", "b0_gauss_params_v2.json")
    onnx = os.path.join(r"D:\otus_program_data\otus_fastsim\artifacts", "b0_gauss_io_v2.onnx")
    model = B0Gauss.from_params_json(params, schema=None) if False else B0Gauss.from_params_json(params)
    meta = json.load(open(params, encoding="utf-8"))
    rng = np.random.default_rng(20261107)
    n = 20000
    pt = torch.as_tensor(rng.uniform(3.5, 60.0, n), dtype=torch.float32)
    eta = torch.as_tensor(rng.uniform(-2.4, 2.4, n), dtype=torch.float32)
    phi = torch.as_tensor(rng.uniform(-np.pi, np.pi, n), dtype=torch.float32)
    q = torch.as_tensor(rng.choice([-1.0, 1.0], n), dtype=torch.float32)
    z = torch.as_tensor(rng.standard_normal((n, 3)), dtype=torch.float32)

    def run_once(zz):
        with torch.no_grad():
            return model(q=q, pt=pt, eta=eta, phi=phi, z=zz)

    a = run_once(z)
    b = run_once(z.clone())
    c = run_once(torch.as_tensor(rng.standard_normal((n, 3)), dtype=torch.float32))
    same = all(torch.equal(a[k], b[k]) for k in a)
    differ = not torch.equal(a["pt_reco"], c["pt_reco"])
    keys = sorted(a)
    return {
        "params_path": params,
        "params_sha256": sha256(params),
        "params_model_id": meta.get("model_id"),
        "params_version": meta.get("params_version"),
        "params_dataset": meta.get("dataset"),
        "params_cut": meta.get("cut"),
        "params_git_commit": meta.get("git_commit"),
        "params_seeds": meta.get("seeds"),
        "onnx_path": onnx,
        "onnx_sha256": sha256(onnx) if os.path.exists(onnx) else None,
        "n_cells": getattr(model, "n_cells", None) if hasattr(model, "n_cells") else None,
        "output_names": list(getattr(B0Gauss, "OUTPUT_NAMES", ())),
        "sampling": {
            "n": n, "seed": 20261107,
            "deterministic_given_z": bool(same),
            "different_z_gives_different_output": bool(differ),
            "output_keys": keys,
            "pt_reco_median": float(np.median(a["pt_reco"].numpy())),
            "eta_reco_abs_max": float(np.max(np.abs(a["eta_reco"].numpy()))),
            "n_flagged": int(np.count_nonzero(a["flags"].numpy())),
        },
        "note": ("B0 v2 is the T7b stage-1 S3 placeholder fitted under caliber Bprime; the "
                 "noise draw z is the only stochastic input, so a controlled seed fully "
                 "fixes the output."),
    }


def cells_block():
    from otus_fastsim.anchors import cells

    return cells.describe_grid()


def main():
    t0 = time.time()
    payload = {
        "task": "T8a U0",
        "generated_at_local": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "environment": env_block(),
        "r1_code_copies": r1_code_copies(),
        "u02_rebuild_module": {
            "module": "C:/Users/AhrixMarin/Desktop/otus_program/src/otus_fastsim/truth/rebuild.py",
            "copied_from": ["dimuon_anchor/code/otus_core/physics.py",
                            "dimuon_anchor/code/ml/fit_anchors_v2.py (TruthMixture, rebuild part only)"],
            "not_copied": ["load_kinematics mass range", "KIN_SPLIT", "KIN_CAP"],
            "invariant": "pair velocity (hence y, phi) and rest-frame decay angles; pair pT scales by m0/m",
            "tests": "C:/Users/AhrixMarin/Desktop/otus_program/tests/otus_fastsim/test_truth_rebuild.py (15 tests)",
            "tolerances": {"mass_gev": 1e-9, "beta": 1e-12, "rest_frame_direction": 1e-12},
        },
        "u03_pair_dataset": u03_pair_dataset(),
        "u04_b0_placeholder": u04_b0_placeholder(),
        "u05_12353": {
            "root": r"D:\cms_opendata\12353\DYJetsToLL.root",
            "check": os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify", "T8a", "U0_root_12353.json"),
        },
        "grid": cells_block(),
        "wall_s": round(time.time() - t0, 1),
    }
    u5 = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify", "T8a", "U0_root_12353.json")
    if os.path.exists(u5):
        payload["u05_12353"]["result"] = json.load(open(u5, encoding="utf-8"))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1, ensure_ascii=False)
    print(json.dumps({"env": payload["environment"], "u03_verdict": payload["u03_pair_dataset"]["verdict"],
                      "u04": payload["u04_b0_placeholder"]["params_sha256"],
                      "sampling": payload["u04_b0_placeholder"]["sampling"]}, indent=1, ensure_ascii=False))
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
