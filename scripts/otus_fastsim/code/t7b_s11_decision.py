#!/usr/bin/env python
"""T7b S11: PREREG_G2 v1.2 section 5/6 selection on val, in two passes.

Pass 1 runs the frozen decision logic with val C1-C4 and C6 only (no C5): the
cross-process records are shared by every candidate, so their absence cannot
change the family ranking - it only makes the first-layer C5 condition fail for
all candidates, which is reported, not papered over.  Pass 1 yields K_sim and
the first configuration of the other family.

Pass 2 reruns the same logic after the cross-process C1-C4 of K_sim and of the
other family have been measured, which is what PREREG section 6.1 C5 needs.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "repo"
PYTHON = REPO / ".venv" / "Scripts" / "python.exe"
G2_EVAL = REPO / "tools" / "g2_eval.py"

BASELINES = ("B0", "B0phi", "B0e", "B5")
CONFIGS = tuple(f"N{i}" for i in range(1, 9)) + tuple(f"F{i}" for i in range(1, 5))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _speed_map(s10_path: Path, s7b_path: Path | None) -> dict[str, dict]:
    models: dict[str, dict] = {}
    if s7b_path is not None and s7b_path.is_file():
        obj = _load(s7b_path)
        for name, devices in (obj.get("models") or {}).items():
            entry: dict[str, float] = {}
            for device, payload in (devices or {}).items():
                result = ((payload or {}).get("result") or {})
                value = result.get("c6_mu_per_s")
                if value is not None:
                    entry[f"{device}_mu_per_s"] = float(value)
            if entry:
                models[name] = entry
    if s10_path.is_file():
        obj = _load(s10_path)
        for name, devices in (obj.get("models") or {}).items():
            entry = models.setdefault(name, {})
            for device, payload in (devices or {}).items():
                if isinstance(payload, dict):
                    block = payload or {}
                    result = block.get("result") or {}
                    value = result.get("c6_mu_per_s")
                    if value is None:
                        # already flattened by code/t7b_s10_speed_for_decision.py
                        value = block.get(f"{device}_mu_per_s")
                else:
                    value = payload
                if value is not None:
                    entry[f"{device}_mu_per_s"] = float(value)
    return models


def _run_decision(inputs: list[str], out: Path, speed: Path, family_map: Path) -> dict:
    cmd = [
        str(PYTHON), str(G2_EVAL), "decision",
        "--inputs", *inputs,
        "--out", str(out.relative_to(ROOT)),
        "--cut", "Bprime",
        "--speed", str(speed.relative_to(ROOT)),
        "--family-map", str(family_map.relative_to(ROOT)),
    ]
    print("[s11-decision] " + " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True)
    seconds = time.perf_counter() - t0
    if proc.returncode != 0:
        print(f"[s11-decision] FAIL rc={proc.returncode}\n{proc.stdout[-2000:]}\n{proc.stderr[-4000:]}", flush=True)
        raise SystemExit(proc.returncode)
    print(f"[s11-decision] ok in {seconds:.1f} s -> {out}", flush=True)
    return _load(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-dir", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S11_eval")
    parser.add_argument("--baseline-val-dir", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S6_eval")
    parser.add_argument("--crossproc-dir", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S11_eval_crossproc")
    parser.add_argument("--baseline-crossproc-dir", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S6_eval")
    parser.add_argument("--speed-s10", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S10_speed_for_decision.json")
    parser.add_argument("--speed-s7b", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S7b_baseline_speed_v12.json")
    parser.add_argument("--family-map", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S11_family_map.json")
    parser.add_argument("--out-dir", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S11_decision")
    parser.add_argument("--aggregate", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S11_val_selection.json")
    parser.add_argument("--records", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S11_records.json")
    parser.add_argument("--pass", dest="which", choices=("1", "2"), default="1")
    args = parser.parse_args(argv)

    val_dir = (ROOT / args.val_dir).resolve()
    base_val_dir = (ROOT / args.baseline_val_dir).resolve()
    cross_dir = (ROOT / args.crossproc_dir).resolve()
    base_cross_dir = (ROOT / args.baseline_crossproc_dir).resolve()
    out_dir = (ROOT / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    speeds = _speed_map((ROOT / args.speed_s10).resolve(), (ROOT / args.speed_s7b).resolve())
    speed_path = out_dir / "speed_for_decision.json"
    speed_path.write_text(json.dumps({"models": speeds}, indent=2), encoding="utf-8")
    family_map = (ROOT / args.family_map).resolve()

    val_inputs: list[str] = []
    for name in CONFIGS:
        path = val_dir / f"{name}__val.json"
        if not path.is_file():
            print(f"[s11-decision] missing val eval {path}", file=sys.stderr)
            return 2
        val_inputs.append(str(path.relative_to(ROOT)))
    for name in BASELINES:
        path = base_val_dir / f"{name}__val.json"
        if not path.is_file():
            print(f"[s11-decision] missing baseline val eval {path}", file=sys.stderr)
            return 2
        val_inputs.append(str(path.relative_to(ROOT)))

    inputs = list(val_inputs)
    if args.which == "2":
        pass1_summary = _load(out_dir / "pass1.summary.json")
        for name in [x for x in pass1_summary["entities"] if x not in BASELINES]:
            for dataset in ("12354", "12355", "12356", "12357"):
                path = cross_dir / f"{name}__{dataset}.json"
                if not path.is_file():
                    print(f"[s11-decision] missing crossproc eval {path}", file=sys.stderr)
                    return 2
                inputs.append(str(path.relative_to(ROOT)))
        for name in BASELINES:
            for dataset in ("12354", "12355", "12356", "12357"):
                path = base_cross_dir / f"{name}__{dataset}.json"
                if path.is_file():
                    inputs.append(str(path.relative_to(ROOT)))

    dest = out_dir / f"pass{args.which}.json"
    decision = _run_decision(inputs, dest, speed_path, family_map)

    best = decision.get("best_baselines") or {}
    families = decision.get("families") or {}
    selection = decision.get("selection") or {}
    k_sim = decision.get("k_sim")
    other = (selection.get("other_family") if isinstance(selection, dict) else None)
    if other is None and isinstance(families, dict):
        for family, payload in families.items():
            ranked = payload.get("ranking") if isinstance(payload, dict) else []
            non_selected = [item.get("name") for item in ranked if item.get("name") != k_sim]
            if non_selected and other is None:
                other = non_selected[0]

    payload = {
        "schema": "t7b_s11_decision_pass/v1",
        "task": "T7b S11: PREREG_G2 v1.2 sections 5/6 on val (pass %s)" % args.which,
        "created_utc": _now(),
        "pass": int(args.which),
        "inputs": inputs,
        "decision_path": str(dest.relative_to(ROOT)).replace("\\", "/"),
        "best_baselines": best,
        "families": families,
        "selection": selection,
        "k_sim": k_sim,
        "other_family": other,
        "entities": [k_sim, other] if args.which == "1" else [k_sim],
        "problems": decision.get("problems"),
        "notes": decision.get("notes"),
    }
    if args.which == "1":
        payload["entities"] = [x for x in (k_sim, other) if x]
    (out_dir / f"pass{args.which}.summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    agg_path = (ROOT / args.aggregate).resolve()
    agg = {"schema": "t7b_s11_val_selection/v1", "task": "T7b S11 val selection",
           "created_utc": _now(), "pass2": None}
    if agg_path.is_file():
        try:
            previous = _load(agg_path)
            if isinstance(previous, dict):
                agg.update({k: v for k, v in previous.items() if k not in ("created_utc", "pass2")})
        except json.JSONDecodeError:
            pass
    agg["pass%s" % args.which] = payload
    agg_path.write_text(json.dumps(agg, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"pass": args.which, "k_sim": k_sim, "other_family": other,
                      "entities": payload.get("entities")}, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
