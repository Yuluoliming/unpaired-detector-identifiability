# -*- coding: utf-8 -*-
"""FND6c port -- S1 and smoke of FND6c written on top of the task kit (pilot of task CLEAN1).

Run only as: "<PY>" -B fnd6c_port.py --step <S1 | smoke>
The functions of section 2.1 are in fnd6c_core.py (imported as K).
"""
import gc
import os
import sys
import time

import numpy as np
import torch

ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
P_PORT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src", "otus_analysis", "taskkit"))
sys.path.insert(0, P_PORT)

import taskkit as T  # noqa: E402
import fnd6c_core as K  # noqa: E402

P_FS0 = os.path.join(ROOT, "otus_fastsim")
P_REPO = os.path.join(P_FS0, "repo")
P_SRC = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\src")
P_BPY = os.path.join(ROOT, "_audit", "FND5b", "fnd5b.py")
P_F6B = os.path.join(ROOT, "_audit", "FND6b", "fnd6b.py")
P_CURVES = os.path.join(ROOT, "_audit", "FND6b", "model_curves.npz")
P_HFSN = os.path.join(ROOT, "_audit", "FND5q", "h_FSn.npz")
P_KMOD = os.path.join(P_SRC, "otus_fastsim", "models", "b0s_contwidth.py")
P_KNPZ = os.path.join(r"D:\otus_program_data\otus_fastsim\artifacts", "b0s_contwidth_v1.npz")
P_KJSON = os.path.join(r"D:\otus_program_data\otus_fastsim\artifacts", "b0s_contwidth_v1.json")
P_CMOD = os.path.join(P_SRC, "otus_fastsim", "models", "b0s_correction.py")
P_CELLPY = os.path.join(P_SRC, "otus_fastsim", "anchors", "cells.py")
P_CZ = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure", "cz_pseudo_val.npz")
P_SIM = os.path.join(r"D:\otus_program_data\otus_fastsim\datasets", "sim12353_muons_v1")
P_MANIFEST = os.path.join(P_SIM, "manifest.json")

P_INPUTS = (
    ("BPY", P_BPY, "fae9eedd6a3125b1d11fba07c65e3726790f6081966eba9dffbb901176951bbc"),
    ("F6B", P_F6B, "c5f2dd93ea8ae633b8dfe01edf0abafde5e09b7c51c8ba384e6c7f0f469bf584"),
    ("CURVES", P_CURVES, "f9d5be85ca3b5639b23349a455ea6e732f516b58dcb1f8a49f00289c2b4a3b4d"),
    ("HFSN", P_HFSN, "c7bc08a9896828739fd8e3e0a0539cc4446aa523de302111f2f5ee2de4cb4210"),
    ("KMOD", P_KMOD, "21ea9a809f9a038589e53c706d8fe995074f5c855ec28ba797196939ab3481f2"),
    ("KNPZ", P_KNPZ, "edcf095c49ea6a1cfd1e5335980155f8f3df2412f86397da728cab4056e8b5aa"),
    ("KJSON", P_KJSON, "6e028f748b9dbedc0af720eeaca7b4642b4aa6202aaae63cba30ef73cc3693de"),
    ("CMOD", P_CMOD, "63f3c2dc19ef94400b263b1a0b75b208e30cc53c07b0091dd4fbaec62a8f09c1"),
    ("CELLPY", P_CELLPY, "d5261609f9e50bd586e880c5df12d475aaeb53bb934a99da5090a96059e113fc"),
    ("CZ", P_CZ, "30121b7cdedf2fabd26f31b75a8fd4fc2b684e0243194d9af5a4e11538bde327"),
    ("SIM", P_MANIFEST, "85e623cde8d5ea22e0433d28fcaed90d469db259c26255d58fff32e2877eb323"),
)

N_WORLD_F = 438168
N2_WORLD_F = 385185
PER_CELL_F = [61499, 88867, 71185, 72747, 61450, 29437]
SUM_FILL_F = 359442.0

TASK = T.Task("FND6c_PORT", os.path.join(P_PORT, "out"),
              [os.path.abspath(__file__), os.path.join(P_PORT, "fnd6c_core.py")])
P_S1 = TASK.path("S1_checks.json")
P_SMOKE = TASK.path("S2_smoke.json")
STACK = {}


def stack():
    """Frozen modules, repo modules and the kernel, loaded once: (F, B, FIT, grid, MC, kernel)."""
    if not STACK:
        sys.path.insert(0, P_SRC)
        sha = {row[0]: row[2] for row in P_INPUTS}
        mod_b = T.load_frozen("fnd5b_mod", P_BPY, sha["BPY"])
        mod_f = T.load_frozen("fnd6b_mod", P_F6B, sha["F6B"])
        fit = mod_b.load_fit()
        from otus_fastsim.anchors import cells as grid_mod
        from otus_fastsim.models.b0s_contwidth import from_artifacts
        from otus_fastsim.models import b0s_correction as mc_mod
        STACK.update({"F": mod_f, "B": mod_b, "FIT": fit, "grid": grid_mod, "MC": mc_mod,
                      "kernel": from_artifacts().eval()})
    return tuple(STACK[k] for k in ("F", "B", "FIT", "grid", "MC", "kernel"))


def max_abs(a, b):
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


# >>> BEGIN: functions written by the executor (task book section 3.3) >>>

# <<< END <<<

EXPECT = {
    "S1": "十一项 sha256 相符；K2 世界 438168 / N2 385185 / 电荷不同 0 / 重建 pt 无效 0；K3 pt 相对差 <= 1e-12、直方图差 0、合计 359442；K4 <= 1e-5；K5 <= 1e-9 与 <= 1e-6；K6 通过；all_pass 为真",
    "smoke": "退出码 0；S2_smoke.json 的 eval 有八个键、response 十二项",
}

if __name__ == "__main__":
    sys.exit(T.run_steps(TASK, {"S1": run_s1, "smoke": run_smoke}, EXPECT))
