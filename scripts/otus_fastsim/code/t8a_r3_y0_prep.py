# -*- coding: utf-8 -*-
"""T8a-r3 Y0: record repository state and input-artifact hashes."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8")

PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(PROJECT, "verify", "T8a-r3")
os.makedirs(OUT, exist_ok=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git(*args):
    return subprocess.run(["git", "-C", os.path.join(PROJECT, "repo")] + list(args),
                          capture_output=True, text=True, check=False).stdout.strip()


def one(path, note=""):
    full = path if os.path.isabs(path) else os.path.join(PROJECT, path)
    return {
        "path": os.path.relpath(full, PROJECT).replace(os.sep, "/"),
        "size": os.path.getsize(full),
        "sha256": sha256(full),
        "note": note,
    }


def group(paths, note=""):
    rows = []
    for p in paths:
        full = p if os.path.isabs(p) else os.path.join(PROJECT, p)
        if os.path.exists(full):
            rows.append(one(full, note))
        else:
            rows.append({"path": p, "missing": True})
    return rows


def main():
    head = git("rev-parse", "HEAD")
    parent_ok = git("merge-base", "--is-ancestor", "67fa904", head)
    commits = git("log", "--oneline", "-n", "8").splitlines()
    diff = git("diff", "--stat", "67fa904..HEAD").splitlines()
    status = git("status", "--porcelain").splitlines()

    embed_dir = os.path.join(PROJECT, "work", "truth", "embed_v1")
    embed = []
    for name in sorted(os.listdir(embed_dir)):
        full = os.path.join(embed_dir, name)
        if os.path.isdir(full):
            for sub in sorted(os.listdir(full)):
                p = os.path.join(full, sub)
                if os.path.isfile(p):
                    embed.append(p)
        elif os.path.isfile(full):
            embed.append(full)

    payload = {
        "task": "T8a-r3",
        "step": "Y0",
        "repo": {
            "head": head,
            "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "t8a_r_start_commit": "67fa904",
            "is_67fa904_ancestor": parent_ok == "" and True or False,
            "commits_since": commits,
            "diff_stat_67fa904_head": diff,
            "untracked_or_modified": status,
        },
        "inputs": {
            "embed_truth": {
                "dir": "D:/otus_program_data/otus_fastsim/truth/embed_v1",
                "n_files": len(embed),
                "total_bytes": int(sum(os.path.getsize(p) for p in embed)),
                "sha256_index": {os.path.relpath(p, PROJECT).replace(os.sep, "/"): sha256(p)
                                 for p in embed},
            },
            "fsr_kernel_v1": one("D:/otus_program_data/otus_fastsim/priors/fsr_v2/fsr_kernel_v1.npz"),
            "z_qedoff_5k": one("D:/otus_program_data/otus_fastsim/priors/fsr_v2/z_qedoff_5k.npz"),
            "biased_v1": group([
                "D:/otus_program_data/otus_fastsim/priors/biased_v1/jpsi_fsr_biased_v1.npz",
                "D:/otus_program_data/otus_fastsim/priors/biased_v1/jpsi_nofsr_biased_v1.npz",
                "D:/otus_program_data/otus_fastsim/priors/biased_v1/psi2s_fsr_biased_v1.npz",
                "D:/otus_program_data/otus_fastsim/priors/biased_v1/psi2s_nofsr_biased_v1.npz",
                "D:/otus_program_data/otus_fastsim/priors/biased_v1/ups1s_fsr_biased_v1.npz",
                "D:/otus_program_data/otus_fastsim/priors/biased_v1/ups1s_nofsr_biased_v1.npz",
            ]),
            "cz_pseudo": one("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/cz_pseudo_val.npz"),
            "conia_pseudo": group([
                "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/conia_pseudo_jpsi.npz",
                "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/conia_pseudo_psi2s.npz",
                "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/conia_pseudo_ups1s.npz",
            ]),
            "tables": group([
                "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V2_alpha_n.json",
                "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U4_shape_ups1s.json",
                "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U4_anchor_fits.json",
                "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V3_z_errors.json",
                "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/W5_z_fsr.json",
                "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r2/W5_z_fsr.json",
                "D:/otus_program_data/otus_fastsim/artifacts/b0_gauss_params_v2.json",
            ]),
            "data_pair_dataset": {
                "note": "dimuon_pairs_v1 (read-only upstream; only needed for V6 truth already built)",
            },
        },
        "pythia": {"version": "8.318", "note": "no new generation in this task (R12''' )"},
        "notes": [
            "R7''' default seed 20261110 unless the task book names a seed.",
            "R18: every chain random draw is keyed by (source event id, repetition, purpose).",
            "No new Pythia events are generated in T8a-r3.",
        ],
    }
    with open(os.path.join(OUT, "Y0_prep.json"), "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(json.dumps({"head": head, "n_embed": len(embed),
                      "kernel_sha": payload["inputs"]["fsr_kernel_v1"]["sha256"],
                      "z_qedoff_sha": payload["inputs"]["z_qedoff_5k"]["sha256"],
                      "untracked": status[:4]}, indent=2))


if __name__ == "__main__":
    main()
