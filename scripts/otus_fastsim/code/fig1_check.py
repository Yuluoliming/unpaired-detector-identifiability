#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Mechanical checks for every figure/table in the FIG1 progress pack.

Checks (no model, no data reprocessing):
  * file exists and opens;
  * PNG pixel size equals the declared canvas at 300 dpi;
  * no ink touches the canvas border (a proxy for clipped text);
  * PDF partner exists; PNG/PDF size reported;
  * table CSV/Markdown exist and are non-empty.
Results are merged into docs/figures/progress_2026-11-07/_check.json.
Visual review findings are added by hand into the "manual" field.
"""
from __future__ import annotations

import json
import os

import numpy as np
from PIL import Image

import fig1_common as f1

CHECK = os.path.join(f1.FIG_DIR, "_check.json")
MARGIN = 3.0          # inches -> pixels at 300 dpi
DPI = 300.0


def load_items():
    items = {}
    for fn in sorted(os.listdir(f1.FIG_DIR)):
        if not (fn.startswith("_sources_fig1_") and fn.endswith(".json")):
            continue
        if fn == "_sources_fig1_index.json":
            continue
        with open(os.path.join(f1.FIG_DIR, fn), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        for iid, rec in data.get("items", {}).items():
            if iid.startswith("0_9"):
                continue
            items[iid] = rec
    return items


def check_png(path):
    probs = []
    im = Image.open(path)
    im.load()
    w, h = im.size
    size_in = (round(w / DPI, 2), round(h / DPI, 2))
    canvas = (10.0, 5.6) if size_in[0] > 7 else (5.0, 4.2)
    if abs(size_in[0] - canvas[0]) > 0.02 or abs(size_in[1] - canvas[1]) > 0.02:
        probs.append("尺寸 %s in 与声明 %s in 不符" % (size_in, canvas))
    arr = np.asarray(im.convert("L"))
    ink = arr < 245
    ys, xs = np.where(ink)
    if len(xs) == 0:
        probs.append("画布全白")
        return probs, size_in
    mL = MARGIN
    if xs.min() < mL:
        probs.append("左侧有内容触及画布边缘（x=%d px）" % xs.min())
    if xs.max() > w - 1 - mL:
        probs.append("右侧有内容触及画布边缘（x=%d px，宽 %d）" % (xs.max(), w))
    if ys.min() < mL:
        probs.append("顶部有内容触及画布边缘（y=%d px）" % ys.min())
    if ys.max() > h - 1 - mL:
        probs.append("底部有内容触及画布边缘（y=%d px，高 %d）" % (ys.max(), h))
    return probs, size_in


def main():
    f1.limit_threads(1)
    items = load_items()
    old = {}
    if os.path.exists(CHECK):
        with open(CHECK, "r", encoding="utf-8") as fh:
            old = json.load(fh)
    manual = old.get("manual", {})
    fixed = old.get("fixed", [])

    out = {}
    for iid, rec in sorted(items.items()):
        st = rec.get("status", "done")
        probs = []
        info = {"status": st, "auto": True, "manual": manual.get(iid, ""), "problems": []}
        for path in rec.get("files", []):
            full = os.path.join(f1.ROOT, path) if not os.path.isabs(path) else path
            if not os.path.exists(full):
                probs.append("缺少文件 %s" % path)
                continue
            if full.endswith(".png"):
                if rec.get("kind") == "fig":
                    p, size_in = check_png(full)
                    probs.extend(p)
                    info["size_in"] = list(size_in)
                    info["png_bytes"] = os.path.getsize(full)
                pdf = full[:-4] + ".pdf"
                if rec.get("kind") == "fig" and not os.path.exists(pdf):
                    probs.append("缺少 PDF 矢量版")
                elif rec.get("kind") == "fig":
                    info["pdf_bytes"] = os.path.getsize(pdf)
        if rec.get("kind") == "tab":
            for path in rec.get("files", []):
                for ext in (".csv", ".md"):
                    if path.endswith(ext):
                        full = os.path.join(f1.ROOT, path)
                        if os.path.exists(full) and os.path.getsize(full) < 40:
                            probs.append("%s 内容过短" % path)
        info["problems"] = probs
        info["ok"] = (not probs) and st in ("done", "skip", "skipped")
        if info["manual"]:
            info["ok"] = info["ok"] and "问题" not in info["manual"]
        out[iid] = info

    payload = {
        "checked": sorted(out.keys()),
        "items": out,
        "manual": manual,
        "fixed": fixed,
    }
    with open(CHECK, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1)

    bad = {k: v["problems"] for k, v in out.items() if v["problems"]}
    print("checked %d items; auto problems in %d" % (len(out), len(bad)))
    for k, v in bad.items():
        print(" ", k, "|", "; ".join(v))


if __name__ == "__main__":
    main()
