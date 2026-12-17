#!/usr/bin/env python3.10
"""Regenerate docs/paper_numbers/checkpoint_arch_v26.json from the delivered checkpoint."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
CKPT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "neural_response_v26_meanlim.pt"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\dimuon_anchor\docs") / "paper_numbers" / "checkpoint_arch_v26.json"
BUFFERS = {"mu_max", "sig_lo", "sig_hi", "scale_ladder", "sig_init", "f_tail_max"}


def main() -> int:
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    arch = ck["arch"]
    n_params = int(sum(v.numel() for v in sd.values() if hasattr(v, "numel")))
    n_trainable = int(sum(v.numel() for k, v in sd.items() if hasattr(v, "numel") and k not in BUFFERS))
    arms = json.loads((Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "frozen_testset_replay.json").read_text(encoding="utf-8"))["arms"]
    tail_low_arm = min(float(k) for k in arms)
    out = {
        "checkpoint": str(CKPT.relative_to(ROOT)).replace("\\", "/"),
        "sha256": hashlib.sha256(CKPT.read_bytes()).hexdigest(),
        "n_trainable": n_trainable,
        "n_parameters_including_buffers": n_params,
        "n_parameters": n_params,
        "n_parameters_note": ("n_parameters includes the 15 fixed bound-buffer entries "
                              "(mu_max, sig_lo, sig_hi, scale_ladder, sig_init, f_tail_max); "
                              "the network has n_trainable trainable parameters"),
        "arch_metadata": {
            "n_components": int(arch["n_components"]),
            "hidden": int(arch["hidden"]),
            "n_layers": int(arch["n_layers"]),
            "sig_hi": [float(x) for x in arch["sig_hi"]],
        },
        "effective_buffers": {
            "mu_max": [float(x) for x in sd["mu_max"].tolist()],
            "sig_lo": [float(x) for x in sd["sig_lo"].tolist()],
            "sig_hi": [float(x) for x in sd["sig_hi"].tolist()],
            "f_tail_max": float(sd["f_tail_max"].item()),
        },
        "scale_ladder": [float(x) for x in sd["scale_ladder"].tolist()],
        "scale_ladder_source": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/neural_response.py default 1.0+0.5*i for n_components=2",
        "note": "arch metadata sig_hi [0.06,0.35,0.35] is stale; state_dict buffers sig_hi [0.06,0.01,0.01] are the effective values used by the delivered response",
        "logpt_divisor": 5.0,
        "logpt_divisor_source": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/neural_response.py condition(): log_pt / 5.0",
        "n_inputs": int(sd["trunk.0.weight"].shape[1]),
        "tail_low_arm": tail_low_arm,
        "tail_low_arm_source": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/frozen_testset_replay.json arms key %.2f" % tail_low_arm,
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
    print(json.dumps({"out": str(OUT), "sha256": out["sha256"],
                      "n_trainable": n_trainable,
                      "n_parameters_including_buffers": n_params}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
