#!/usr/bin/env python
"""Dump the structure of the model-on-bench artifact."""

from __future__ import annotations

import json
from pathlib import Path

PATH = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes\paired\model_on_bench.json")


def walk(node, prefix=""):
    if isinstance(node, dict):
        for key, value in node.items():
            walk(value, f"{prefix}/{key}")
    elif isinstance(node, list):
        print(f"{prefix} = list[{len(node)}]")
        if node:
            walk(node[0], prefix + "[0]")
    else:
        print(f"{prefix} = {node}")


payload = json.loads(PATH.read_text(encoding="utf-8"))
walk(payload)
