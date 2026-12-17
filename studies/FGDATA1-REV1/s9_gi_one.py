# -*- coding: utf-8 -*-
"""FGDATA1-REV1: one model template of a held-out line (8.7) built by interp/gi_model.py unchanged, with its two outputs
redirected into this folder (templates/).  The environment (GI_LINE, GI_MODE, GI_TAG, GI_FIELDS, GI_KEY) is set by
s9_templates.py.  usage: python -B s9_gi_one.py"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "templates")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "probes", "2026-12-09_global_track_rule", "interp"))
sys.stdout.reconfigure(encoding="utf-8")
if os.environ.get("REV_CPU") == "1":            # wiring smoke on the CPU only (the base modules write device("cuda"))
    import torch
    _dev = torch.device
    torch.device = lambda *a, **k: _dev("cpu") if (a and a[0] == "cuda") else _dev(*a, **k)
import gi_model as GM  # noqa: E402

GM.CACHE = OUT          # npz: gi_<line><tag>.npz
GM.HERE = OUT           # json: gi_model_<line><tag>.json
os.makedirs(OUT, exist_ok=True)
GM.main()
